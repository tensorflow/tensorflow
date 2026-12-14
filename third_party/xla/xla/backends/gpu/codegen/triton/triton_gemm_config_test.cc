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

#include <cstdint>
#include <string>

#include <gtest/gtest.h>
#include "xla/autotuning.pb.h"
#include "xla/hlo/testlib/test.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesWavesPerEu) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/4);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.waves_per_eu(), 4);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.block_m, 64);
  EXPECT_EQ(restored.block_n, 128);
  EXPECT_EQ(restored.block_k, 32);

  EXPECT_EQ(restored.num_stages, 2);
  EXPECT_EQ(restored.num_warps, 4);
  EXPECT_EQ(restored.num_ctas, 1);
  EXPECT_EQ(restored.is_tma_allowed, false);
  EXPECT_EQ(restored.is_warp_specialization_allowed, false);
  EXPECT_EQ(restored.waves_per_eu, 4);
}

TEST(TritonGemmConfigTest, ToStringIncludesWavesPerEu) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/4);
  std::string str = config.ToString();
  EXPECT_NE(str.find("waves_per_eu:4"), std::string::npos);
}

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesMfmaSize) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/16);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.mfma_size(), 16);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.mfma_size, 16);
}

TEST(TritonGemmConfigTest, FromProtoRejectsInvalidMfmaSize) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();

  key.set_mfma_size(16);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_mfma_size(32);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_mfma_size(7);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_mfma_size((int64_t{1} << 32) | 16);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());

  // A forced size wider than the tile.
  key.set_block_n(8);
  key.set_mfma_size(16);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
}

TEST(TritonGemmConfigTest, ToStringIncludesMfmaSize) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/16);
  std::string str = config.ToString();
  EXPECT_NE(str.find("mfma_size:16"), std::string::npos);
}

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesKpack) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/0, /*kpack=*/2);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.kpack(), 2);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.kpack, 2);
  EXPECT_EQ(restored, config);
}

TEST(TritonGemmConfigTest, DefaultKpackIsNotSetInProto) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.kpack(), 0);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.kpack, 1);
  EXPECT_EQ(restored, config);
}

TEST(TritonGemmConfigTest, FromProtoRejectsInvalidKpack) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();

  key.set_kpack(1);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_kpack(2);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_kpack(3);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_kpack(4);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_kpack(-1);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
}

TEST(TritonGemmConfigTest, ToStringIncludesKpack) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/0, /*kpack=*/2);
  std::string str = config.ToString();
  EXPECT_NE(str.find("kpack:2"), std::string::npos);
}

}  // namespace
}  // namespace xla::gpu
