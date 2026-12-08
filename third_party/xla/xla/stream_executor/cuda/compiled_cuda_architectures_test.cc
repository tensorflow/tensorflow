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

#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"

#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::Field;
using ::testing::Ge;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Truly;
using FeatureExtension = CudaComputeCapability::FeatureExtension;

TEST(CompiledCudaArchitecturesTest, ParseValidEntries) {
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_80"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(8, 0),
                                                    /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_86"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(8, 6),
                                                    /*includes_ptx=*/false}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("sm_90a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_100f"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  CudaComputeCapability(
                      10, 0, FeatureExtension::kFamilyCompatibleFeatures),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("sm_103a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_90"),
              IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(9, 0),
                                                    /*includes_ptx=*/true}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("compute_120"),
      IsOkAndHolds(CompiledCudaArchitecture{CudaComputeCapability(12, 0),
                                            /*includes_ptx=*/true}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("compute_100a"),
      IsOkAndHolds(CompiledCudaArchitecture{
          CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
          /*includes_ptx=*/true}));
}

TEST(CompiledCudaArchitecturesTest, ParseInvalidEntries) {
  EXPECT_THAT(ParseCompiledCudaArchitecture(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("gfx942"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_8"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_09"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_1000"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_100x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_ab"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_-80"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_9"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CompiledCudaArchitecturesTest, HasCompiledCubinForMatchesCompatibility) {
  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(8, 0), {}));

  const std::vector<CompiledCudaArchitecture> archs = {
      {CudaComputeCapability(8, 0), /*includes_ptx=*/false},
      {CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
      {CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
  };

  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(7, 5), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 0), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 6), archs));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 9), archs));
  EXPECT_FALSE(HasCompiledCubinFor(
      CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_FALSE(HasCompiledCubinFor(
      CudaComputeCapability(10, 1, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
      archs));
  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(12, 0), archs));

  // Same-major lower-minor target is not covered by a higher-minor CUBIN.
  const std::vector<CompiledCudaArchitecture> sm86_only = {
      {CudaComputeCapability(8, 6), /*includes_ptx=*/false},
  };
  EXPECT_FALSE(HasCompiledCubinFor(CudaComputeCapability(8, 0), sm86_only));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 6), sm86_only));
  EXPECT_TRUE(HasCompiledCubinFor(CudaComputeCapability(8, 9), sm86_only));

  // Non-accelerated sm_100 (OSS style) covers later minor Blackwell targets.
  const std::vector<CompiledCudaArchitecture> oss_blackwell = {
      {CudaComputeCapability(10, 0), /*includes_ptx=*/false},
  };
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
      oss_blackwell));
  EXPECT_FALSE(
      HasCompiledCubinFor(CudaComputeCapability(12, 0), oss_blackwell));

  // Family-compatible sm_100f covers same-major >= minor targets only.
  const std::vector<CompiledCudaArchitecture> family_blackwell = {
      {CudaComputeCapability(10, 0,
                             FeatureExtension::kFamilyCompatibleFeatures),
       /*includes_ptx=*/false},
  };
  EXPECT_TRUE(
      HasCompiledCubinFor(CudaComputeCapability(10, 0), family_blackwell));
  EXPECT_TRUE(HasCompiledCubinFor(
      CudaComputeCapability(10, 3, FeatureExtension::kAcceleratedFeatures),
      family_blackwell));
  EXPECT_FALSE(HasCompiledCubinFor(
      CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
      family_blackwell));
  EXPECT_FALSE(
      HasCompiledCubinFor(CudaComputeCapability(12, 0), family_blackwell));
}

TEST(CompiledCudaArchitecturesTest,
     BestCompiledPtxForSelectsHighestCompatible) {
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 0), {}), std::nullopt);

  const std::vector<CompiledCudaArchitecture> archs = {
      {CudaComputeCapability(8, 0), /*includes_ptx=*/true},
      {CudaComputeCapability(8, 6), /*includes_ptx=*/true},
      {CudaComputeCapability(9, 0), /*includes_ptx=*/true},
      {CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
       /*includes_ptx=*/false},
  };

  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(7, 5), archs),
            std::nullopt);
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 0), archs),
            CudaComputeCapability(8, 0));
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 6), archs),
            CudaComputeCapability(8, 6));
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 9), archs),
            CudaComputeCapability(8, 6));
  EXPECT_EQ(
      BestCompiledPtxFor(
          CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures),
          archs),
      CudaComputeCapability(9, 0));
  EXPECT_EQ(
      BestCompiledPtxFor(
          CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
          archs),
      CudaComputeCapability(9, 0));

  // Descending input order selects the same highest compatible PTX.
  const std::vector<CompiledCudaArchitecture> descending = {
      {CudaComputeCapability(9, 0), /*includes_ptx=*/true},
      {CudaComputeCapability(8, 0), /*includes_ptx=*/true},
  };
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(8, 6), descending),
            CudaComputeCapability(8, 0));
  EXPECT_EQ(
      BestCompiledPtxFor(
          CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
          descending),
      CudaComputeCapability(9, 0));

  // Ties on (major, minor) prefer kAcceleratedFeatures >
  // kFamilyCompatibleFeatures > kNone regardless of input order.
  const CudaComputeCapability sm100_base(10, 0, FeatureExtension::kNone);
  const CudaComputeCapability sm100_family(
      10, 0, FeatureExtension::kFamilyCompatibleFeatures);
  const CudaComputeCapability sm100_accel(
      10, 0, FeatureExtension::kAcceleratedFeatures);
  const std::vector<CompiledCudaArchitecture> ext_asc = {
      {sm100_base, /*includes_ptx=*/true},
      {sm100_family, /*includes_ptx=*/true},
      {sm100_accel, /*includes_ptx=*/true},
  };
  const std::vector<CompiledCudaArchitecture> ext_desc = {
      {sm100_accel, /*includes_ptx=*/true},
      {sm100_family, /*includes_ptx=*/true},
      {sm100_base, /*includes_ptx=*/true},
  };
  const CudaComputeCapability target_100a(
      10, 0, FeatureExtension::kAcceleratedFeatures);
  const CudaComputeCapability target_103a(
      10, 3, FeatureExtension::kAcceleratedFeatures);
  EXPECT_EQ(BestCompiledPtxFor(target_100a, ext_asc), sm100_accel);
  EXPECT_EQ(BestCompiledPtxFor(target_100a, ext_desc), sm100_accel);
  EXPECT_EQ(BestCompiledPtxFor(target_103a, ext_asc), sm100_family);
  EXPECT_EQ(BestCompiledPtxFor(target_103a, ext_desc), sm100_family);
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(12, 0), ext_asc),
            sm100_base);
  EXPECT_EQ(BestCompiledPtxFor(CudaComputeCapability(12, 0), ext_desc),
            sm100_base);
}

TEST(CompiledCudaArchitecturesTest, BuildConfiguredArchitecturesAreConsistent) {
  constexpr bool kExpectCudaArchitectures =
      XLA_TEST_EXPECT_CUDA_ARCHITECTURES != 0;
  const absl::Span<const CompiledCudaArchitecture> archs =
      CompiledCudaArchitectures();
  if (kExpectCudaArchitectures) {
    EXPECT_THAT(archs, Not(IsEmpty()));
  } else {
    EXPECT_THAT(archs, IsEmpty());
  }
  EXPECT_THAT(
      archs,
      Each(AllOf(Field("compute_capability",
                       &CompiledCudaArchitecture::compute_capability,
                       Field("major", &CudaComputeCapability::major, Ge(3))),
                 Truly([](const CompiledCudaArchitecture& arch) {
                   return HasCompiledCubinFor(arch.compute_capability);
                 }),
                 Truly([](const CompiledCudaArchitecture& arch) {
                   const std::optional<CudaComputeCapability> ptx =
                       BestCompiledPtxFor(arch.compute_capability);
                   if (ptx.has_value()) {
                     return arch.compute_capability.SupportsAllFeaturesOf(*ptx);
                   }
                   return !arch.includes_ptx;
                 }))));
}

}  // namespace
}  // namespace stream_executor::cuda
