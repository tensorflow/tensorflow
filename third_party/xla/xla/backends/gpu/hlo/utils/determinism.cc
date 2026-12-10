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

#include "xla/backends/gpu/hlo/utils/determinism.h"

#include "xla/service/hlo_module_config.h"

namespace xla {
namespace gpu {

bool RequireDeterminism(const HloModuleConfig& config) {
  return config.debug_options().xla_gpu_deterministic_ops() ||
         config.debug_options().xla_gpu_exclude_nondeterministic_ops();
}

}  // namespace gpu
}  // namespace xla
