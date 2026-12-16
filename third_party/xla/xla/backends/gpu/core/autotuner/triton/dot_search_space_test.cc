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

#include "xla/backends/gpu/core/autotuner/triton/dot_search_space.h"

#include <memory>
#include <ostream>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

// Prints a TritonGemmConfig for test messages.
void PrintTo(const TritonGemmConfig& config, std::ostream* os) {
  *os << config.ToString();
}

namespace {

using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Field;
using ::testing::Ge;
using ::testing::IsEmpty;
using ::testing::Le;
using ::testing::Lt;

// Returns a matcher that verifies that each container element that matches
// `filter` also matches `matcher`, and that there is at least one such element.
template <typename FilterMatcher, typename Matcher>
auto WhenFilteredBy(FilterMatcher filter, Matcher matcher) {
  // We check the negation: there is no element that matches `filter` and does
  // not match `matcher`.
  return AllOf(Contains(filter), Not(Contains(AllOf(filter, Not(matcher)))));
}

template <typename MatcherType>
auto BlockMIs(MatcherType matcher) {
  return Field("block_m", &TritonGemmConfig::block_m, matcher);
}
template <typename MatcherType>
auto BlockNIs(MatcherType matcher) {
  return Field("block_n", &TritonGemmConfig::block_n, matcher);
}
template <typename MatcherType>
auto BlockKIs(MatcherType matcher) {
  return Field("block_k", &TritonGemmConfig::block_k, matcher);
}

template <typename MatcherType>
auto NumStagesIs(MatcherType matcher) {
  return Field("num_stages", &TritonGemmConfig::num_stages, matcher);
}
template <typename MatcherType>
auto NumWarpsIs(MatcherType matcher) {
  return Field("num_warps", &TritonGemmConfig::num_warps, matcher);
}
template <typename MatcherType>
auto NumCtasIs(MatcherType matcher) {
  return Field("num_ctas", &TritonGemmConfig::num_ctas, matcher);
}
template <typename MatcherType>
auto WavesPerEuIs(MatcherType matcher) {
  return Field("waves_per_eu", &TritonGemmConfig::waves_per_eu, matcher);
}
template <typename MatcherType>
auto MfmaSizeIs(MatcherType matcher) {
  return Field("mfma_size", &TritonGemmConfig::mfma_size, matcher);
}
template <typename MatcherType>
auto KpackIs(MatcherType matcher) {
  return Field("kpack", &TritonGemmConfig::kpack, matcher);
}

auto IsValidConfig() {
  return AllOf(BlockMIs(Ge(1)), BlockNIs(Ge(1)), BlockKIs(Ge(1)),
               NumStagesIs(Ge(1)), NumWarpsIs(Ge(1)), NumCtasIs(Ge(1)));
};

class DefaultDeviceDotSearchSpaceTest : public HloHardwareIndependentTestBase {
 protected:
  se::DeviceDescription device_description_ = []() {
    auto device_description_ = se::DeviceDescription::FromProto(
        se::GpuDeviceInfoProto::default_instance());
    CHECK_OK(device_description_.status());
    return *device_description_;
  }();

  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> GetDefaultDotModule(
      int lhs_parallel_dim = 1024, int rhs_parallel_dim = 1024,
      int contracting_dim = 1024, absl::string_view type = "f16") {
    constexpr const char* kModuleTextFormat = R"(
ENTRY e {
  p0 = %s[%d,%d] parameter(0)
  p1 = %s[%d,%d] parameter(1)
  ROOT r = %s[%d,%d] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
    return ParseAndReturnVerifiedModule(absl::StrFormat(
        kModuleTextFormat, type, lhs_parallel_dim, contracting_dim, type,
        contracting_dim, rhs_parallel_dim, type, lhs_parallel_dim,
        rhs_parallel_dim));
  }

  HloDotInstruction* GetDot(VerifiedHloModule* module) {
    return Cast<HloDotInstruction>(
        module->entry_computation()->root_instruction());
  }

  TritonDotFusionSearchSpace MakeSearchSpace(VerifiedHloModule* module) {
    return TritonDotFusionSearchSpace(device_description_, GetDot(module));
  }
};

TEST_F(DefaultDeviceDotSearchSpaceTest, ReturnsValidConfigList) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(), Not(IsEmpty()));
}

class DotSearchSpaceTest : public DefaultDeviceDotSearchSpaceTest {
 protected:
  DotSearchSpaceTest() {
    // Using H100 numbers as the most relevant example here.
    // https://docs.nvidia.com/cuda/cuda-c-programming-guide/#features-and-technical-specifications-technical-specifications-per-compute-capability
    // https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/#nvidia_h100_gpu_architecture_in-depth
    device_description_.set_registers_per_block_limit(64 * 1024);
    device_description_.set_core_count(132);
    device_description_.set_threads_per_block_limit(1024);
    device_description_.set_threads_per_warp(32);
    device_description_.set_shared_memory_per_block_optin(227 * 1024);
    device_description_.set_gpu_compute_capability(
        se::CudaComputeCapability::H100Accelerated());
  }
};

TEST_F(DotSearchSpaceTest, ExhaustiveSearchSpaceIsLargerThanDefault) {
  constexpr const char* kModuleText = R"(
    ENTRY e {
      p0 = bf16[16,4096] parameter(0)
      p1 = bf16[16,4096] parameter(1)
      p2 = bf16[16,16] parameter(2)
      p2_broadcast = bf16[16,16,256] broadcast(p2), dimensions={0,1}
      p2_reshape = bf16[16,4096] reshape(p2_broadcast)
      p0_scaled = bf16[16,4096] multiply(p0, p2_reshape)
      ROOT r = bf16[16,16] dot(p0_scaled, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={1}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleText));
  auto default_search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> default_configs =
      default_search_space.GenerateConfigs();

  auto debug_options = module->config().debug_options();
  debug_options.set_xla_gpu_exhaustive_tiling_search(true);
  module->mutable_config().set_debug_options(debug_options);
  auto exhaustive_search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> exhaustive_configs =
      exhaustive_search_space.GenerateConfigs();

  EXPECT_THAT(exhaustive_configs.size(), Ge(default_configs.size()));
}

TEST_F(DotSearchSpaceTest, SerializesSearchSpace) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/1024,
                          /*contracting_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_EQ(search_space.ToString(),
            "problem_size_BxMxNxKxE: 1x1024x1024x1024x(16->16) "
            "tile_range_MxNxK: [16-256]x[8-512]x[16-?] "
            "desired_total_warps: 1056 occupancy_optimization: 1 "
            "warps_per_cta: [2-?]");
}

TEST_F(DotSearchSpaceTest, ScalesDesiredWarpsWithArithmeticIntensity) {
  // Memory-bound (128x128x128, AI ~ 42.7 FLOP/B): 5 warps/scheduler -> 2640.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> mem_bound_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/128, /*rhs_parallel_dim=*/128,
                          /*contracting_dim=*/128));
  EXPECT_THAT(MakeSearchSpace(mem_bound_module.get()).ToString(),
              ::testing::HasSubstr("desired_total_warps: 2640"));

  // Intermediate (512x512x512, AI ~ 170.7 FLOP/B): 3 warps/scheduler -> 1584.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> mid_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/512, /*rhs_parallel_dim=*/512,
                          /*contracting_dim=*/512));
  EXPECT_THAT(MakeSearchSpace(mid_module.get()).ToString(),
              ::testing::HasSubstr("desired_total_warps: 1584"));

  // Compute-bound (1024x1024x1024, AI ~ 341.3 FLOP/B): 2 warps/scheduler ->
  // 1056.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> compute_bound_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/1024,
                          /*contracting_dim=*/1024));
  EXPECT_THAT(MakeSearchSpace(compute_bound_module.get()).ToString(),
              ::testing::HasSubstr("desired_total_warps: 1056"));
}

TEST_F(DotSearchSpaceTest, ScalesDesiredWarpsWithHardwareDerivedRidgePoint) {
  // Use a fully-populated H100 device description containing matrix unit and
  // memory bandwidth specifications.
  se::DeviceDescription h100_device = TestGpuDeviceInfo::H100SXMDeviceInfo();

  // Memory-bound (128x128x128, AI ~ 42.7 FLOP/B): 5 warps/scheduler -> 2640.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> mem_bound_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/128, /*rhs_parallel_dim=*/128,
                          /*contracting_dim=*/128));
  TritonDotFusionSearchSpace mem_space(h100_device,
                                       GetDot(mem_bound_module.get()));
  EXPECT_THAT(mem_space.ToString(),
              ::testing::HasSubstr("desired_total_warps: 2640"));

  // Intermediate (512x512x512, AI ~ 170.7 FLOP/B): 3 warps/scheduler -> 1584.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> mid_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/512, /*rhs_parallel_dim=*/512,
                          /*contracting_dim=*/512));
  TritonDotFusionSearchSpace mid_space(h100_device, GetDot(mid_module.get()));
  EXPECT_THAT(mid_space.ToString(),
              ::testing::HasSubstr("desired_total_warps: 1584"));

  // Compute-bound (1024x1024x1024, AI ~ 341.3 FLOP/B): 2 warps/scheduler ->
  // 1056.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> compute_bound_module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/1024,
                          /*contracting_dim=*/1024));
  TritonDotFusionSearchSpace compute_space(h100_device,
                                           GetDot(compute_bound_module.get()));
  EXPECT_THAT(compute_space.ToString(),
              ::testing::HasSubstr("desired_total_warps: 1056"));
}

TEST_F(DotSearchSpaceTest, KeepsLowOccupancyTilesForMemoryBoundProblem) {
  // Memory-bound: tilings with >= 14 result tiles (of 132 cores) are kept.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/6144, /*rhs_parallel_dim=*/32,
                          /*contracting_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Contains(AllOf(BlockMIs(Eq(128)), BlockNIs(Eq(32)))),
                    Not(Contains(BlockMIs(Ge(2048))))));
}

TEST_F(DotSearchSpaceTest, EliminatesLowOccupancyTilesForComputeBoundProblem) {
  // Compute-bound. The expensive LHS gives enough tilings for the pruning.
  constexpr const char* kModuleText = R"hlo(
ENTRY e {
  p0 = f16[1024,1024] parameter(0)
  e0 = f16[1024,1024] exponential(p0)
  p1 = f16[1024,1024] parameter(1)
  ROOT r = f16[1024,1024] dot(e0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleText));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      AllOf(Not(IsEmpty()),
            Not(Contains(AllOf(BlockMIs(Ge(128)), BlockNIs(Ge(128)))))));
}

TEST_F(DotSearchSpaceTest,
       KeepsLowOccupancyTilesForMemoryBoundProblemWithHardwareDerivedRidge) {
  // Memory-bound on MI350: tilings with >= 26 result tiles (of 256) are kept.
  constexpr const char* kModuleText = R"hlo(
ENTRY e {
  p0 = bf16[4,6144,1024] parameter(0)
  p1 = bf16[4,1024,32] parameter(1)
  ROOT r = f32[4,6144,32] dot(p0, p1),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1}
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleText));
  TritonDotFusionSearchSpace search_space(
      TestGpuDeviceInfo::AMDMI350DeviceInfo(), GetDot(module.get()));

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      AllOf(Contains(AllOf(BlockMIs(Eq(128)), BlockNIs(Eq(32)))),
            Not(Contains(AllOf(BlockMIs(Ge(1024)), BlockNIs(Eq(32)))))));
}

TEST_F(DotSearchSpaceTest, ReturnsValidConfigList) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(IsValidConfig())));
}

TEST_F(DotSearchSpaceTest, FindsGoodDataReuseOutputTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/1024,
                                           /*rhs_parallel_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              Contains(AllOf(BlockMIs(Ge(32)), BlockNIs(Ge(32)))).Times(Ge(2)));
}

TEST_F(DotSearchSpaceTest, RestrictsOutputToSquareishTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/1024,
                                           /*rhs_parallel_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      WhenFilteredBy(BlockMIs(Eq(64)), BlockNIs(AllOf(Ge(32), Le(128)))));
}

TEST_F(DotSearchSpaceTest, AllowsLargerRhsForExpensiveLhs) {
  constexpr const char* kModuleText = R"(
ENTRY e {
  p0 = f16[4096,4096] parameter(0)
  e0 = f16[4096,4096] exponential(p0)
  p1 = f16[4096,4096] parameter(1)
  ROOT r = f16[4096,4096] dot(e0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleText));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              Contains(AllOf(BlockMIs(Eq(32)), BlockNIs(Ge(128)))));
}

TEST_F(DotSearchSpaceTest, AllowsLargerLhsForExpensiveRhs) {
  constexpr const char* kModuleText = R"(
ENTRY e {
  p0 = f16[4096,4096] parameter(0)
  p1 = f16[4096,4096] parameter(1)
  e1 = f16[4096,4096] exponential(p1)
  ROOT r = f16[4096,4096] dot(p0, e1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleText));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              Contains(AllOf(BlockMIs(Ge(128)), BlockNIs(Eq(32)))));
}

TEST_F(DotSearchSpaceTest, PadsTilesForSmallParallelDimension) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/1024,
                                           /*rhs_parallel_dim=*/15,
                                           /*contracting_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(), Contains(BlockNIs(Eq(16))));
}

TEST_F(DotSearchSpaceTest, HonorsMinimumOutputTileSizeForTinyProblem) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/12,
                                           /*rhs_parallel_dim=*/8,
                                           /*contracting_dim=*/16));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      AllOf(Not(IsEmpty()), Each(BlockMIs(Ge(16))), Each(BlockNIs(Ge(8)))));
}

TEST_F(DotSearchSpaceTest, HonorsMinimumContractingTileSizeFor8BitDots) {
  constexpr absl::string_view kInt8DotHlo = R"(
ENTRY e {
  p0 = s8[80,16] parameter(0)
  p1 = s8[16,36] parameter(1)
  ROOT r = s32[80,36] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> int8_module,
                       ParseAndReturnVerifiedModule(kInt8DotHlo));
  TritonDotFusionSearchSpace int8_space = MakeSearchSpace(int8_module.get());

  EXPECT_THAT(int8_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(BlockKIs(Ge(32)))));

  TritonGemmConfig small_k_hint = {
      /*block_m=*/64,   /*block_n=*/32,  /*block_k=*/16,
      /*num_stages=*/1, /*num_warps=*/2,
      /*num_ctas=*/1};
  EXPECT_THAT(int8_space.GenerateAndOptimizeConfigs({small_k_hint}),
              ElementsAre(BlockKIs(Eq(32))));

  constexpr absl::string_view kFp8DotHlo = R"(
ENTRY e {
  p0 = f8e4m3fn[80,16] parameter(0)
  p1 = f8e4m3fn[16,36] parameter(1)
  ROOT r = f32[80,36] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> fp8_module,
                       ParseAndReturnVerifiedModule(kFp8DotHlo));
  TritonDotFusionSearchSpace fp8_space = MakeSearchSpace(fp8_module.get());

  EXPECT_THAT(fp8_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(BlockKIs(Ge(32)))));
}

TEST_F(DotSearchSpaceTest, DoesNotBreakCtaSizeLimits) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/1024 * 16,
                                           /*rhs_parallel_dim=*/1024 * 16));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(NumWarpsIs(Le(32)))));
}

TEST_F(DotSearchSpaceTest, ConsidersAppropriateCtaSizeForTileSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/4096,
                                           /*rhs_parallel_dim=*/4096));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Contains(AllOf(BlockMIs(Eq(64)), BlockNIs(Eq(32)),
                                   NumWarpsIs(Eq(4)))),
                    Contains(AllOf(BlockMIs(Eq(64)), BlockNIs(Eq(64)),
                                   NumWarpsIs(Eq(8))))));
}

// TODO: b/422419331 - Remove this once Triton properly handles 32-bit dots.
TEST_F(DotSearchSpaceTest, ConsidersSmallCtasFor32BitDot) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/8 * 1024,
                          /*rhs_parallel_dim=*/8 * 1024,
                          /*contracting_dim=*/1024, /*type=*/"f32"));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      Contains(AllOf(BlockMIs(Eq(64)), BlockNIs(Eq(32)), NumWarpsIs(Eq(2)))));
}

TEST_F(DotSearchSpaceTest, FindsFullCacheLineContractingTileSize) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/1024,
                          /*contracting_dim=*/1024));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(), Contains(BlockKIs(Ge(64))));
}

TEST_F(DotSearchSpaceTest, HonorsSharedMemoryLimit) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/4096, /*rhs_parallel_dim=*/4096,
                          /*contracting_dim=*/4096));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  // We pick the 128x128 output tiling and only verify that configs with these
  // properties honor the memory limit. This simplifies the test logic and makes
  // the calculation easier to verify by hand, while not reducing the coverage
  // of the test.
  // 2B * (128 + 128) * block_k < 227 KB =>
  // block_k <= 227 KB / (2B * (128 + 128)) = 454
  EXPECT_THAT(search_space.GenerateConfigs(),
              WhenFilteredBy(AllOf(BlockMIs(Eq(128)), BlockNIs(Eq(128))),
                             BlockKIs(Le(256))));
}

TEST_F(DotSearchSpaceTest, EnsuresContractingTileSizeFitsInstructonShape) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/1024,
                          /*contracting_dim=*/4));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(BlockKIs(Ge(8)))));
}

TEST_F(DotSearchSpaceTest, FindReasonablePipeliningStageCount) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Contains(NumStagesIs(Ge(2))).Times(Ge(2)),
                    Contains(NumStagesIs(Eq(1))), Each(NumStagesIs(Le(5)))));
}

TEST_F(DotSearchSpaceTest, ConsidersFewWarpsPerCtaAndMmaForSmallProblem) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/128, /*rhs_parallel_dim=*/128,
                          /*contracting_dim=*/128));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      Contains(AllOf(NumWarpsIs(Eq(2)), BlockMIs(Eq(16)), BlockNIs(Eq(16)))));
}

TEST_F(DotSearchSpaceTest, EnsuresWgmmaShapeForLargeProblem) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/16 * 1024,
                                           /*rhs_parallel_dim=*/16 * 1024,
                                           /*contracting_dim=*/4096));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(
      search_space.GenerateConfigs(),
      AllOf(Not(IsEmpty()), Each(AllOf(NumWarpsIs(Ge(4)), BlockMIs(Ge(64)),
                                       BlockNIs(Ge(16))))));
}

TEST_F(DotSearchSpaceTest, ReturnsAllConfigsIfNoHints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> configs = search_space.GenerateConfigs();

  EXPECT_THAT(search_space.OptimizeConfigSet(configs, {}),
              ElementsAreArray(configs));
}

TEST_F(DotSearchSpaceTest, OptimizesEmptyConfigSet) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  TritonGemmConfig hint = {/*block_m=*/32,   /*block_n=*/32,
                           /*block_k=*/32,
                           /*num_stages=*/1, /*num_warps=*/4,
                           /*num_ctas=*/1};

  EXPECT_THAT(search_space.OptimizeConfigSet({}, {hint}), IsEmpty());
}

TEST_F(DotSearchSpaceTest, RestrictsConfigsToHints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  TritonGemmConfig matching_hint = {
      /*block_m=*/32,   /*block_n=*/32,  /*block_k=*/32,
      /*num_stages=*/1, /*num_warps=*/4,
      /* num_ctas=*/1};
  TritonGemmConfig non_matching_hint = {
      /*block_m=*/64,   /*block_n=*/32,  /*block_k=*/32,
      /*num_stages=*/1, /*num_warps=*/4,
      /*num_ctas=*/1};
  TritonGemmConfig other_config = {
      /*block_m=*/32,   /*block_n=*/64,  /*block_k=*/32,
      /*num_stages=*/1, /*num_warps=*/4,
      /*num_ctas=*/1};

  EXPECT_THAT(
      search_space.OptimizeConfigSet({other_config, matching_hint},
                                     {matching_hint, non_matching_hint}),
      ElementsAre(matching_hint));
}

TEST_F(DotSearchSpaceTest, ReturnsNonEmptySetForUnusualHints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule(/*lhs_parallel_dim=*/4096,
                                           /*rhs_parallel_dim=*/4096));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  TritonGemmConfig hint = {/*block_m=*/1024, /*block_n=*/1024,
                           /*block_k=*/32,
                           /*num_stages=*/1, /*num_warps=*/4,
                           /*num_ctas=*/1};

  EXPECT_THAT(
      search_space.OptimizeConfigSet(search_space.GenerateConfigs(), {hint}),
      Not(IsEmpty()));
}

TEST_F(DotSearchSpaceTest, GenerateAndOptimizeConfigsFiltersConfigsByHints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> all_configs = search_space.GenerateConfigs();
  ASSERT_FALSE(all_configs.empty());

  TritonGemmConfig hint = all_configs.front();
  std::vector<TritonGemmConfig> candidate_configs =
      search_space.GenerateAndOptimizeConfigs({hint});
  EXPECT_THAT(candidate_configs, ElementsAre(hint));
}

TEST_F(DotSearchSpaceTest,
       GenerateAndOptimizeConfigsWithEmptyDefaultConfigsReturnsAllConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> all_configs = search_space.GenerateConfigs();
  ASSERT_FALSE(all_configs.empty());

  std::vector<TritonGemmConfig> candidate_configs =
      search_space.GenerateAndOptimizeConfigs({});
  EXPECT_THAT(candidate_configs, ElementsAreArray(all_configs));
}

TEST_F(DotSearchSpaceTest,
       GenerateAndOptimizeConfigsWithNonMatchingHintsFallsBackToHints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  TritonGemmConfig non_matching_hint = {
      /*block_m=*/9999, /*block_n=*/9999,
      /*block_k=*/9999, /*num_stages=*/99,
      /*num_warps=*/99, /*num_ctas=*/1};
  std::vector<TritonGemmConfig> candidate_configs =
      search_space.GenerateAndOptimizeConfigs({non_matching_hint});
  EXPECT_THAT(candidate_configs, ElementsAre(non_matching_hint));
}

TEST_F(DotSearchSpaceTest,
       GenerateAndOptimizeConfigsWithWarpSpecializationPassesFlag) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> no_ws_configs =
      search_space.GenerateAndOptimizeConfigs(
          {}, /*autotune_warp_specialization=*/false);
  std::vector<TritonGemmConfig> ws_configs =
      search_space.GenerateAndOptimizeConfigs(
          {}, /*autotune_warp_specialization=*/true);
  EXPECT_GT(ws_configs.size(), no_ws_configs.size());
  EXPECT_THAT(
      ws_configs,
      Contains(Field(&TritonGemmConfig::is_warp_specialization_allowed, true)));

  TritonGemmConfig tma_hint(/*block_m=*/128, /*block_n=*/128, /*block_k=*/64,
                            /*num_stages=*/3, /*num_warps=*/4, /*num_ctas=*/1,
                            /*is_tma_allowed=*/true);
  std::vector<TritonGemmConfig> hinted_ws_configs =
      search_space.GenerateAndOptimizeConfigs(
          {tma_hint}, /*autotune_warp_specialization=*/true);
  EXPECT_THAT(
      hinted_ws_configs,
      AllOf(Contains(Field(&TritonGemmConfig::is_warp_specialization_allowed,
                           false)),
            Contains(Field(&TritonGemmConfig::is_warp_specialization_allowed,
                           true))));

  // When `autotune_warp_specialization` is false, `OptimizeConfigSet` filters
  // out warp-specialized configs even when `configs` contains them.
  EXPECT_THAT(
      search_space.OptimizeConfigSet(ws_configs, {tma_hint},
                                     /*autotune_warp_specialization=*/false),
      AllOf(Not(IsEmpty()),
            Each(Field(&TritonGemmConfig::is_warp_specialization_allowed,
                       false))));

  // Hints incompatible with warp specialization (non-TMA or `num_stages == 2`)
  // do not pick up warp-specialized variants in `OptimizeConfigSet`.
  TritonGemmConfig non_tma_hint(/*block_m=*/128, /*block_n=*/128,
                                /*block_k=*/64, /*num_stages=*/3,
                                /*num_warps=*/4, /*num_ctas=*/1,
                                /*is_tma_allowed=*/false);
  TritonGemmConfig non_tma_ws = non_tma_hint;
  non_tma_ws.is_warp_specialization_allowed = true;
  TritonGemmConfig two_stage_hint(/*block_m=*/128, /*block_n=*/128,
                                  /*block_k=*/64, /*num_stages=*/2,
                                  /*num_warps=*/4, /*num_ctas=*/1,
                                  /*is_tma_allowed=*/true);
  TritonGemmConfig two_stage_ws = two_stage_hint;
  two_stage_ws.is_warp_specialization_allowed = true;
  EXPECT_THAT(search_space.OptimizeConfigSet(
                  {non_tma_hint, non_tma_ws, two_stage_hint, two_stage_ws},
                  {non_tma_hint, two_stage_hint},
                  /*autotune_warp_specialization=*/true),
              ElementsAre(Eq(non_tma_hint), Eq(two_stage_hint)));
}

TEST_F(DotSearchSpaceTest, CudaDoesNotGenerateWavesPerEuConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(WavesPerEuIs(Eq(0)))));
}

TEST_F(DotSearchSpaceTest, CudaDoesNotGenerateMfmaSizeConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(MfmaSizeIs(Eq(0)))));
}

TEST_F(DotSearchSpaceTest, CudaDoesNotGenerateKpackConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(KpackIs(Eq(1)))));
}

class RocmDotSearchSpaceTest : public DefaultDeviceDotSearchSpaceTest {
 protected:
  RocmDotSearchSpaceTest() {
    // MI300X-like parameters.
    device_description_.set_registers_per_block_limit(64 * 1024);
    device_description_.set_core_count(304);
    device_description_.set_threads_per_block_limit(1024);
    device_description_.set_threads_per_warp(64);
    device_description_.set_shared_memory_per_block_optin(64 * 1024);
    device_description_.set_gpu_compute_capability(
        se::GpuComputeCapability(se::RocmComputeCapability("gfx942")));
  }
};

TEST_F(RocmDotSearchSpaceTest, GeneratesWavesPerEuConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> configs = search_space.GenerateConfigs();

  EXPECT_THAT(configs, AllOf(Not(IsEmpty()), Contains(WavesPerEuIs(Ge(1))),
                             Each(WavesPerEuIs(AnyOf(0, 1, 2, 4)))));
}

TEST_F(RocmDotSearchSpaceTest, GeneratesMfmaSizeConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> configs = search_space.GenerateConfigs();

  EXPECT_THAT(configs, AllOf(Not(IsEmpty()), Contains(MfmaSizeIs(Eq(16))),
                             Contains(MfmaSizeIs(Eq(0))),
                             Each(MfmaSizeIs(AnyOf(0, 16)))));
  EXPECT_THAT(configs,
              Not(Contains(AllOf(MfmaSizeIs(Eq(16)),
                                 AnyOf(BlockMIs(Lt(32)), BlockNIs(Lt(32)))))));
}

TEST_F(RocmDotSearchSpaceTest, NarrowDotDoesNotGetMfmaSizeConfigs) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      GetDefaultDotModule(/*lhs_parallel_dim=*/1024, /*rhs_parallel_dim=*/16));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(MfmaSizeIs(Eq(0)))));
}

TEST_F(RocmDotSearchSpaceTest, GeneratesKpackConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());
  std::vector<TritonGemmConfig> configs = search_space.GenerateConfigs();

  EXPECT_THAT(configs,
              AllOf(Not(IsEmpty()), Contains(KpackIs(Eq(2))),
                    Contains(KpackIs(Eq(1))), Each(KpackIs(AnyOf(1, 2)))));
  // f16 packs only with block_k >= 16 on 32x32 MFMAs and >= 32 on 16x16.
  EXPECT_THAT(configs, Not(Contains(AllOf(KpackIs(Eq(2)), BlockKIs(Lt(16))))));
  EXPECT_THAT(configs, Not(Contains(AllOf(KpackIs(Eq(2)), MfmaSizeIs(Eq(16)),
                                          BlockKIs(Lt(32))))));
  EXPECT_THAT(configs,
              Not(Contains(AllOf(KpackIs(Eq(2)),
                                 AnyOf(BlockMIs(Lt(16)), BlockNIs(Lt(16)))))));
}

TEST_F(RocmDotSearchSpaceTest, Gfx950DoesNotGenerateKpackConfigs) {
  device_description_.set_gpu_compute_capability(
      se::GpuComputeCapability(se::RocmComputeCapability("gfx950")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       GetDefaultDotModule());
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Each(KpackIs(Eq(1)))));
}

TEST_F(RocmDotSearchSpaceTest, AllowsBlockK16For8BitDot) {
  constexpr absl::string_view kInt8DotHlo = R"(
ENTRY e {
  p0 = s8[80,16] parameter(0)
  p1 = s8[16,36] parameter(1)
  ROOT r = s32[80,36] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt8DotHlo));
  TritonDotFusionSearchSpace search_space = MakeSearchSpace(module.get());

  EXPECT_THAT(search_space.GenerateConfigs(),
              AllOf(Not(IsEmpty()), Contains(BlockKIs(Eq(16)))));
}

}  // namespace
}  // namespace xla::gpu
