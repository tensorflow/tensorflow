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

#ifndef XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_MATMUL_H_
#define XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_MATMUL_H_

#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/backends/cpu/libraries/onednn/onednn_memory_util.h"
#include "xla/backends/cpu/libraries/onednn/onednn_util.h"

namespace xla {
namespace cpu {

constexpr auto kOnednnMatmulConfig =
    BackendConfigOneofCase::kOnednnMatmulConfig;

void ExecuteOneDnnMatMul(OneDnnMatMulConfig matmul_config,
                         const dnnl::engine& cpu_engine,
                         dnnl::stream& onednn_stream,
                         OneDnnPrimResources& resources);

template <>
struct PrimitiveTrait<kOnednnMatmulConfig> {
  using pointer_type = xla::cpu::OneDnnMatMulConfig*;
  using primitive_desc = dnnl::matmul::primitive_desc;
  static const BackendConfigOneofCase kConfigVal = kOnednnMatmulConfig;
};

}  // namespace cpu
}  // namespace xla

#endif  // XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_MATMUL_H_
