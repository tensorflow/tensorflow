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

#ifndef XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_UTIL_H_
#define XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_UTIL_H_

#define EIGEN_USE_THREADS

#include <memory>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_common.hpp"
#include "oneapi/dnnl/dnnl_threadpool_iface.hpp"
#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/backends/cpu/libraries/onednn/onednn_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/cpu_info.h"

namespace xla {
namespace cpu {

inline bool IsSupportedType(xla::PrimitiveType dtype) {
  using tsl::port::CPUFeature;
  // TODO(intel-tf): Enable more types.
  switch (dtype) {
    case F32:
      return true;
    case BF16:
      return TestCPUFeature(CPUFeature::AVX512F) ||
             TestCPUFeature(CPUFeature::AVX_NE_CONVERT) ||
             TestCPUFeature(CPUFeature::AMX_BF16);
    case F16:
      return (TestCPUFeature(CPUFeature::AVX512BW) &&
              (TestCPUFeature(CPUFeature::AVX512_FP16) ||
               TestCPUFeature(CPUFeature::AMX_FP16))) ||
             TestCPUFeature(CPUFeature::AVX_NE_CONVERT);
    case F8E5M2:
    case F8E4M3FN:
    case F8E4M3:
      if (TestCPUFeature(CPUFeature::AMX_FP8)) {
        return true;
      }
      if (TestCPUFeature(CPUFeature::AVX512BW) &&
          TestCPUFeature(CPUFeature::AMX_FP16)) {
        LOG_FIRST_N(INFO, 1) << "XLA:CPU FP8 dispatched via oneDNN AMX-FP16 "
                                "emulation path (no native AMX-FP8 on host).";
        return true;
      }
      return false;
    default:
      return false;
  }
  return false;
}

inline bool HasAMXTile() {
  return TestCPUFeature(tsl::port::CPUFeature::AMX_TILE);
}

struct FusedOperandsRef {
  const std::vector<void*>& bufs;
  std::vector<std::pair<int, dnnl::memory>>& postop_args;
};

typedef BackendConfig::BackendConfigOneofCase BackendConfigOneofCase;

// These template functions must have explicit specialization at the definition
// site.
template <BackendConfigOneofCase config>
dnnl::memory::desc GetSrcWeightMemDesc(HloInstruction*, const Shape&);

template <BackendConfigOneofCase config, typename TransformationType = void>
struct PrimitiveTrait;

template <BackendConfigOneofCase config>
std::unique_ptr<typename PrimitiveTrait<config>::primitive_desc>
CreateOneDnnPrimDesc(HloInstruction*);

template <BackendConfigOneofCase config>
typename PrimitiveTrait<config>::pointer_type GetKernelConfig(
    absl::StatusOr<BackendConfig>*);

dnnl::post_ops PopulateOneDnnPostOps(
    const dnnl::engine& cpu_engine,
    const std::vector<dnnl::memory::desc>& fused_mds,
    const OneDnnFusionConfig* fusion_config,
    FusedOperandsRef* fused_operands_ref = nullptr,
    dnnl::memory::desc* bias_md = nullptr);

}  // namespace cpu
}  // namespace xla

#endif  // XLA_BACKENDS_CPU_LIBRARIES_ONEDNN_ONEDNN_UTIL_H_
