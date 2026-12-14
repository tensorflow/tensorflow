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

#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"

#include <algorithm>
#include <cstdint>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/autotuning.pb.h"
#include "xla/status_macros.h"

namespace xla::gpu {

/*static*/ absl::StatusOr<TritonGemmConfig> TritonGemmConfig::FromProto(
    const AutotuneResult::TritonGemmKey& proto) {
  // Sanity check to avoid loading incomplete data.
  TF_RET_CHECK(proto.block_m() > 0);
  TF_RET_CHECK(proto.block_n() > 0);
  TF_RET_CHECK(proto.block_k() > 0);
  TF_RET_CHECK(proto.num_stages() > 0);
  TF_RET_CHECK(proto.num_warps() > 0);
  TF_RET_CHECK(proto.num_ctas() > 0);
  TF_RET_CHECK(proto.waves_per_eu() >= 0);
  // group_size == 0 in old protos (field absent) is treated as 1 (no reorder)
  TF_RET_CHECK(proto.group_size() >= 0);
  // Triton silently falls back to FMA on sizes with no MFMA, and skips its
  // divisibility check on a forced size.
  TF_RET_CHECK(proto.mfma_size() == 0 || proto.mfma_size() == 16)
      << "mfma_size must be 0 or 16, got " << proto.mfma_size();
  TF_RET_CHECK(proto.mfma_size() <= std::min(proto.block_m(), proto.block_n()))
      << "mfma_size " << proto.mfma_size() << " exceeds the " << proto.block_m()
      << "x" << proto.block_n() << " tile";
  // kpack == 0 in old protos (field absent) is treated as 1.
  TF_RET_CHECK(proto.kpack() >= 0 && proto.kpack() <= 2)
      << "kpack must be 0, 1 or 2, got " << proto.kpack();

  return TritonGemmConfig(
      proto.block_m(), proto.block_n(), proto.block_k(), proto.num_stages(),
      proto.num_warps(), proto.num_ctas(), proto.is_tma_allowed(),
      proto.is_warp_specialization_allowed(), proto.waves_per_eu(),
      /*group_size=*/std::max(static_cast<int64_t>(1), proto.group_size()),
      proto.mfma_size(),
      /*kpack=*/std::max(static_cast<int64_t>(1), proto.kpack()));
}

AutotuneResult::TritonGemmKey TritonGemmConfig::ToProto() const {
  AutotuneResult::TritonGemmKey key;
  key.set_block_m(block_m);
  key.set_block_n(block_n);
  key.set_block_k(block_k);
  key.set_num_stages(num_stages);
  key.set_num_warps(num_warps);
  key.set_num_ctas(num_ctas);
  key.set_is_tma_allowed(is_tma_allowed);
  key.set_is_warp_specialization_allowed(is_warp_specialization_allowed);
  key.set_waves_per_eu(waves_per_eu);
  key.set_group_size(group_size);
  key.set_mfma_size(mfma_size);
  // Leave the default unset so non-ROCm and kpack-1 keys stay unchanged.
  if (kpack != 1) {
    key.set_kpack(kpack);
  }
  return key;
}

std::string TritonGemmConfig::ToString() const {
  return absl::StrCat(
      "{block_m:", block_m, ",block_n:", block_n, ",block_k:", block_k,
      ",num_stages:", num_stages, ",num_warps:", num_warps,
      ",num_ctas:", num_ctas, ",is_tma_allowed:", is_tma_allowed,
      ",is_warp_specialization_allowed:", is_warp_specialization_allowed,
      ",waves_per_eu:", waves_per_eu, ",group_size:", group_size,
      ",mfma_size:", mfma_size, ",kpack:", kpack, "}");
}

}  // namespace xla::gpu
