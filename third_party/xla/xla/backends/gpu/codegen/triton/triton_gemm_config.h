/* Copyright 2022 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_GEMM_CONFIG_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_GEMM_CONFIG_H_

#include <compare>
#include <string>
#include <tuple>
#include <utility>

#include "absl/status/statusor.h"
#include "xla/autotuning.pb.h"

namespace xla::gpu {

// We should use this in code instead of AutotuneResult::TritonGemmKey.
// This has some advantages, for example it can be used in hashmaps.
struct TritonGemmConfig {
  constexpr TritonGemmConfig() = default;
  constexpr TritonGemmConfig(int block_m, int block_n, int block_k,
                             int num_stages, int num_warps, int num_ctas = 1,
                             bool is_tma_allowed = false,
                             bool is_warp_specialization_allowed = false,
                             int waves_per_eu = 0, int group_size = 1,
                             int mfma_size = 0, int kpack = 1)
      : block_m(block_m),
        block_n(block_n),
        block_k(block_k),
        num_stages(num_stages),
        num_warps(num_warps),
        num_ctas(num_ctas),
        is_tma_allowed(is_tma_allowed),
        is_warp_specialization_allowed(is_warp_specialization_allowed),
        waves_per_eu(waves_per_eu),
        group_size(group_size),
        mfma_size(mfma_size),
        kpack(kpack) {}
  // LINT.IfChange
  int block_m = 0;
  int block_n = 0;
  int block_k = 0;
  int num_stages = 0;
  int num_warps = 0;
  // Number of blocks in a block cluster.
  int num_ctas = 0;
  // Allow/disallow TMA usage for all arguments of the kernel (where possible).
  bool is_tma_allowed = false;
  // Allow/disallow automatic warp specialization.
  bool is_warp_specialization_allowed = false;
  // Number of waves per execution unit (0 = no restriction).
  int waves_per_eu = 0;
  // Tile reordering group size for L2 locality (1 = no reordering).
  // Only applicable to ragged-dot (group-GEMM) fusions.
  int group_size = 1;
  // AMD MFMA MN instruction size, 0 = auto or 16. Ignored on WMMA and on
  // non-ROCm targets.
  int mfma_size = 0;
  // AMD MFMA K packing factor, 1 or 2. Ignored on WMMA, gfx950 and non-ROCm
  // targets.
  int kpack = 1;
  // LINT.ThenChange(//tensorflow/compiler/xla/autotuning.proto)

  // When adding new members, please update all methods, such as ToTuple,
  // FromProto, ToProto, ToString, etc. Updating ToTuple is not enough.
  // Please also add new members to AutotuneResult::TritonGemmKey in
  // autotuning.proto. When the change is not backward compatible, kVersion has
  // to be incremented in autotuner_util.cc and all the autotuning results
  // stored in tests, repos, etc. will have to be updated.

 private:
  auto ToTuple() const {
    return std::make_tuple(block_m, block_n, block_k, num_stages, num_warps,
                           num_ctas, is_tma_allowed,
                           is_warp_specialization_allowed, waves_per_eu,
                           group_size, mfma_size, kpack);
  }

 public:
  // Creates a TritonGemmConfig from the supplied proto, doing a simple sanity
  // check.
  static absl::StatusOr<TritonGemmConfig> FromProto(
      const AutotuneResult::TritonGemmKey& proto);
  AutotuneResult::TritonGemmKey ToProto() const;

  std::string ToString() const;

  std::strong_ordering operator<=>(const TritonGemmConfig& other) const =
      default;

  template <typename H>
  friend H AbslHashValue(H h, const TritonGemmConfig& config) {
    return H::combine(std::move(h), config.ToTuple());
  }
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_GEMM_CONFIG_H_
