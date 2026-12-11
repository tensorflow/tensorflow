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

#include <memory>

#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiler.h"

namespace xla {
namespace gpu {

/*static*/ std::unique_ptr<HloOpProfiler::KernelTracer>
HloOpProfiler::GetKernelTracer() {
  return nullptr;
}

}  // namespace gpu
}  // namespace xla
