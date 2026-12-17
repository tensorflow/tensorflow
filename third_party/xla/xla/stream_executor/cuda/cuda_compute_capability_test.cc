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

#include "xla/stream_executor/cuda/cuda_compute_capability.h"

#include <type_traits>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.pb.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor {
namespace {
using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;

TEST(CudaComputeCapabilityTest, ToString) {
  EXPECT_EQ(CudaComputeCapability(
                100, 52, CudaComputeCapability::FeatureExtension::kNone)
                .ToString(),
            "100.52");
  // For all compute capabilities of at least 9.x we expect an accelerated
  // feature set to exist
  EXPECT_EQ(CudaComputeCapability(100, 52).ToString(), "100.52");
  EXPECT_EQ(CudaComputeCapability(
                100, 52,
                CudaComputeCapability::FeatureExtension::kAcceleratedFeatures)
                .ToString(),
            "100.52a");
  EXPECT_EQ(
      CudaComputeCapability(
          100, 52,
          CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures)
          .ToString(),
      "100.52f");
}

TEST(CudaComputeCapabilityTest, FromString) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  EXPECT_THAT(CudaComputeCapability::FromString("100.52"),
              IsOkAndHolds(CudaComputeCapability(100, 52)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52a"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kAcceleratedFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52A"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kAcceleratedFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52 a"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kAcceleratedFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52f"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kFamilyCompatibleFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52F"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kFamilyCompatibleFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("100.52 f"),
              IsOkAndHolds(CudaComputeCapability(
                  100, 52, FeatureExtension::kFamilyCompatibleFeatures)));
  EXPECT_THAT(CudaComputeCapability::FromString("1"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CudaComputeCapability::FromString("12"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CudaComputeCapability::FromString("x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CudaComputeCapability::FromString("1."),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CudaComputeCapability::FromString("1.x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CudaComputeCapabilityTest, ToProto) {
  CudaComputeCapabilityProto proto0 =
      CudaComputeCapability(100, 5,
                            CudaComputeCapability::FeatureExtension::kNone)
          .ToProto();
  EXPECT_EQ(proto0.major(), 100);
  EXPECT_EQ(proto0.minor(), 5);
  EXPECT_EQ(proto0.feature_extension(), CudaComputeCapabilityProto::NONE);
  CudaComputeCapabilityProto proto1 =
      CudaComputeCapability(
          100, 5, CudaComputeCapability::FeatureExtension::kAcceleratedFeatures)
          .ToProto();
  EXPECT_EQ(proto1.major(), 100);
  EXPECT_EQ(proto1.minor(), 5);
  EXPECT_EQ(proto1.feature_extension(),
            CudaComputeCapabilityProto::ACCELERATED_FEATURES);
  CudaComputeCapabilityProto proto2 =
      CudaComputeCapability(
          100, 5,
          CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures)
          .ToProto();
  EXPECT_EQ(proto2.major(), 100);
  EXPECT_EQ(proto2.minor(), 5);
  EXPECT_EQ(proto2.feature_extension(),
            CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
}

TEST(CudaComputeCapabilityTest, FromProtoWithFeatureExtensionUnspecified) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  // An unspecified feature extension field should be interpreted as NONE - no
  // feature extension enabled.
  CudaComputeCapabilityProto proto;
  proto.set_major(100);
  proto.set_minor(5);
  ASSERT_OK_AND_ASSIGN(auto cc, CudaComputeCapability::FromProto(proto));
  EXPECT_EQ(cc.major, 100);
  EXPECT_EQ(cc.minor, 5);
  EXPECT_EQ(cc.feature_extension, FeatureExtension::kNone);

  // On Hopper we expect accelerated features to be the default as this is how
  // XLA treated Hopper GPUs before we could handle feature extensions
  // explicitly.
  proto.set_major(9);
  proto.set_minor(5);
  ASSERT_OK_AND_ASSIGN(cc, CudaComputeCapability::FromProto(proto));
  EXPECT_EQ(cc.major, 9);
  EXPECT_EQ(cc.minor, 5);
  EXPECT_EQ(cc.feature_extension, FeatureExtension::kAcceleratedFeatures);

  // On Blackwell we expect accelerated features to be the default as this is
  // how XLA treated Blackwell GPUs before we could handle feature extensions
  // explicitly.
  proto.set_major(10);
  proto.set_minor(2);
  ASSERT_OK_AND_ASSIGN(cc, CudaComputeCapability::FromProto(proto));
  EXPECT_EQ(cc.major, 10);
  EXPECT_EQ(cc.minor, 2);
  EXPECT_EQ(cc.feature_extension, FeatureExtension::kAcceleratedFeatures);

  proto.set_major(12);
  proto.set_minor(0);
  ASSERT_OK_AND_ASSIGN(cc, CudaComputeCapability::FromProto(proto));
  EXPECT_EQ(cc.major, 12);
  EXPECT_EQ(cc.minor, 0);
  EXPECT_NE(cc.feature_extension, FeatureExtension::kAcceleratedFeatures);
}

TEST(CudaComputeCapabilityTest, IsAtLeastMethods) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  // IsAtLeastVolta (sm_75)
  EXPECT_TRUE(CudaComputeCapability(7, 0).IsAtLeastVolta());
  EXPECT_TRUE(CudaComputeCapability(7, 4).IsAtLeastVolta());
  EXPECT_TRUE(CudaComputeCapability(7, 5).IsAtLeastVolta());
  EXPECT_TRUE(
      CudaComputeCapability(7, 5, FeatureExtension::kAcceleratedFeatures)
          .IsAtLeastVolta());
  EXPECT_TRUE(CudaComputeCapability(8, 0).IsAtLeastVolta());

  // IsAtLeastAmpere (sm_80)
  EXPECT_FALSE(CudaComputeCapability(7, 5).IsAtLeastAmpere());
  EXPECT_FALSE(
      CudaComputeCapability(7, 5, FeatureExtension::kFamilyCompatibleFeatures)
          .IsAtLeastAmpere());
  EXPECT_TRUE(CudaComputeCapability(8, 0).IsAtLeastAmpere());
  EXPECT_TRUE(
      CudaComputeCapability(8, 0, FeatureExtension::kAcceleratedFeatures)
          .IsAtLeastAmpere());
  EXPECT_TRUE(CudaComputeCapability(8, 6).IsAtLeastAmpere());
  EXPECT_TRUE(CudaComputeCapability(9, 0).IsAtLeastAmpere());

  // IsAtLeastHopper (sm_90)
  EXPECT_FALSE(CudaComputeCapability(8, 9).IsAtLeastHopper());
  EXPECT_TRUE(CudaComputeCapability(9, 0).IsAtLeastHopper());
  EXPECT_TRUE(
      CudaComputeCapability(9, 0, FeatureExtension::kAcceleratedFeatures)
          .IsAtLeastHopper());
  EXPECT_TRUE(CudaComputeCapability(9, 1).IsAtLeastHopper());
  EXPECT_TRUE(CudaComputeCapability(10, 0).IsAtLeastHopper());

  // IsAtLeastBlackwell (sm_100)
  EXPECT_FALSE(CudaComputeCapability(9, 0).IsAtLeastBlackwell());
  EXPECT_FALSE(
      CudaComputeCapability(9, 0, FeatureExtension::kFamilyCompatibleFeatures)
          .IsAtLeastBlackwell());
  EXPECT_TRUE(CudaComputeCapability(10, 0).IsAtLeastBlackwell());
  EXPECT_TRUE(
      CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures)
          .IsAtLeastBlackwell());
  EXPECT_TRUE(CudaComputeCapability(10, 1).IsAtLeastBlackwell());
}

TEST(CudaComputeCapabilityTest, HasTcgen05) {
  // Hopper and earlier: no tcgen05.
  EXPECT_FALSE(CudaComputeCapability(9, 0).HasTcgen05());

  // SM 10.0 (B200): tcgen05 supported.
  EXPECT_TRUE(CudaComputeCapability(10, 0).HasTcgen05());
  // SM 10.3 (B300): tcgen05 supported.
  EXPECT_TRUE(CudaComputeCapability(10, 3).HasTcgen05());

  // SM 11.0: tcgen05 supported.
  EXPECT_TRUE(CudaComputeCapability(11, 0).HasTcgen05());

  // SM 12.0 (consumer Blackwell) and 12.1 (DGX Spark): no tcgen05.
  EXPECT_FALSE(CudaComputeCapability(12, 0).HasTcgen05());
  EXPECT_FALSE(CudaComputeCapability(12, 1).HasTcgen05());
}

TEST(CudaComputeCapabilityTest, FromProtoWithFeatureExtensionSpecified) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  CudaComputeCapabilityProto proto;
  proto.set_major(100);
  proto.set_minor(5);
  proto.set_feature_extension(CudaComputeCapabilityProto::ACCELERATED_FEATURES);
  ASSERT_OK_AND_ASSIGN(auto cc, CudaComputeCapability::FromProto(proto));
  EXPECT_EQ(cc.major, 100);
  EXPECT_EQ(cc.minor, 5);
  EXPECT_EQ(cc.feature_extension, FeatureExtension::kAcceleratedFeatures);
}

TEST(CudaComputeCapabilityTest, Hash) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      CudaComputeCapability(0, 0),
      CudaComputeCapability(0, 0, FeatureExtension::kAcceleratedFeatures),
      CudaComputeCapability(0, 0, FeatureExtension::kFamilyCompatibleFeatures),
      CudaComputeCapability(0, 1),
      CudaComputeCapability(0, 1, FeatureExtension::kAcceleratedFeatures),
      CudaComputeCapability(0, 1, FeatureExtension::kFamilyCompatibleFeatures),
      CudaComputeCapability(1, 0),
      CudaComputeCapability(1, 0, FeatureExtension::kAcceleratedFeatures),
      CudaComputeCapability(1, 0, FeatureExtension::kFamilyCompatibleFeatures),
      CudaComputeCapability(1, 1),
      CudaComputeCapability(1, 1, FeatureExtension::kAcceleratedFeatures),
      CudaComputeCapability(1, 1, FeatureExtension::kFamilyCompatibleFeatures),
  }));
}

TEST(CudaComputeCapabilityTest, GenerationNumericTest) {
  EXPECT_TRUE(CudaComputeCapability(7, 5).IsAtLeastVolta());
  EXPECT_TRUE(CudaComputeCapability(8, 0).IsAtLeastAmpere());
}

TEST(CudaComputeCapabilityTest, Rubin) {
  EXPECT_TRUE(CudaComputeCapability::Rubin().IsRubin());
  EXPECT_FALSE(CudaComputeCapability::Blackwell().IsRubin());
  CudaComputeCapability accelerated = CudaComputeCapability::Rubin();
  accelerated.feature_extension =
      CudaComputeCapability::FeatureExtension::kAcceleratedFeatures;
  EXPECT_TRUE(accelerated.IsRubin());
  EXPECT_EQ(CudaComputeCapability::Rubin(), CudaComputeCapability(10, 7));
  EXPECT_EQ(CudaComputeCapability::Rubin().GetPtxAsTargetName(), "sm_107");
}

TEST(CudaComputeCapabilityTest, ComparisonTest) {
  using FeatureExtension = CudaComputeCapability::FeatureExtension;

  CudaComputeCapability base{1, 0};
  CudaComputeCapability base_but_accelerated{
      1, 0, FeatureExtension::kAcceleratedFeatures};
  CudaComputeCapability base_but_forward_compatible{
      1, 0, FeatureExtension::kFamilyCompatibleFeatures};
  CudaComputeCapability newer_but_same_generation{1, 1};
  CudaComputeCapability newer_but_same_generation_accelerated{
      1, 1, FeatureExtension::kAcceleratedFeatures};
  CudaComputeCapability newer_but_same_generation_compatible{
      1, 1, FeatureExtension::kFamilyCompatibleFeatures};
  CudaComputeCapability next_generation{2, 0};

  EXPECT_TRUE(base == base);
  EXPECT_TRUE(base_but_accelerated == base_but_accelerated);
  EXPECT_FALSE(base == base_but_accelerated);
  EXPECT_FALSE(base == newer_but_same_generation);
  EXPECT_FALSE(base == next_generation);

  // sm_10 kernels can run sm_10, sm_11, and sm_20 GPUs.
  // But sm_10a kernels can only run on sm_10 GPUs.
  // sm_10f kernels can run on any sm_10 and sm_11 GPUs.
  EXPECT_TRUE(base.CanRunOn(base));
  EXPECT_TRUE(base.SupportsAllFeaturesOf(base));
  EXPECT_TRUE(base.CanRunOn(newer_but_same_generation));
  EXPECT_TRUE(base.CanRunOn(newer_but_same_generation_accelerated));
  EXPECT_TRUE(base.CanRunOn(newer_but_same_generation_compatible));
  EXPECT_FALSE(base.SupportsAllFeaturesOf(newer_but_same_generation));
  EXPECT_FALSE(
      base.SupportsAllFeaturesOf(newer_but_same_generation_accelerated));
  EXPECT_FALSE(
      base.SupportsAllFeaturesOf(newer_but_same_generation_compatible));
  EXPECT_TRUE(base.CanRunOn(next_generation));
  EXPECT_FALSE(base.SupportsAllFeaturesOf(next_generation));

  EXPECT_TRUE(base_but_accelerated.CanRunOn(base));
  EXPECT_TRUE(base_but_accelerated.SupportsAllFeaturesOf(base));
  EXPECT_FALSE(base_but_accelerated.CanRunOn(newer_but_same_generation));
  EXPECT_FALSE(
      base_but_accelerated.SupportsAllFeaturesOf(newer_but_same_generation));
  EXPECT_FALSE(
      base_but_accelerated.CanRunOn(newer_but_same_generation_accelerated));
  EXPECT_FALSE(base_but_accelerated.SupportsAllFeaturesOf(
      newer_but_same_generation_accelerated));
  EXPECT_FALSE(
      base_but_accelerated.CanRunOn(newer_but_same_generation_compatible));
  EXPECT_FALSE(base_but_accelerated.SupportsAllFeaturesOf(
      newer_but_same_generation_compatible));
  EXPECT_FALSE(base_but_accelerated.CanRunOn(next_generation));
  EXPECT_FALSE(base_but_accelerated.SupportsAllFeaturesOf(next_generation));

  EXPECT_TRUE(base_but_forward_compatible.CanRunOn(base));
  EXPECT_TRUE(base_but_forward_compatible.SupportsAllFeaturesOf(base));
  EXPECT_TRUE(base_but_forward_compatible.CanRunOn(newer_but_same_generation));
  EXPECT_FALSE(base_but_forward_compatible.SupportsAllFeaturesOf(
      newer_but_same_generation));
  EXPECT_TRUE(base_but_forward_compatible.CanRunOn(
      newer_but_same_generation_accelerated));
  EXPECT_FALSE(base_but_forward_compatible.SupportsAllFeaturesOf(
      newer_but_same_generation_accelerated));
  EXPECT_TRUE(base_but_forward_compatible.CanRunOn(
      newer_but_same_generation_compatible));
  EXPECT_FALSE(base_but_forward_compatible.SupportsAllFeaturesOf(
      newer_but_same_generation_compatible));
  EXPECT_FALSE(base_but_forward_compatible.CanRunOn(next_generation));
  EXPECT_FALSE(
      base_but_forward_compatible.SupportsAllFeaturesOf(next_generation));
}

TEST(CudaComputeCapabilityTest, GetPtxAsTargetName) {
  EXPECT_EQ(CudaComputeCapability::Ampere().GetPtxAsTargetName(
                CudaComputeCapability::CompileMode::kPtx),
            "compute_80");
  EXPECT_EQ(CudaComputeCapability::Ampere().GetPtxAsTargetName(
                CudaComputeCapability::CompileMode::kLto),
            "lto_80");
  EXPECT_EQ(CudaComputeCapability::Ampere().GetPtxAsTargetName(
                CudaComputeCapability::CompileMode::kSass),
            "sm_80");

  EXPECT_EQ(CudaComputeCapability::Hopper().GetPtxAsTargetName(), "sm_90");
  EXPECT_EQ(
      CudaComputeCapability(
          9, 0, CudaComputeCapability::FeatureExtension::kAcceleratedFeatures)
          .GetPtxAsTargetName(),
      "sm_90a");
  EXPECT_EQ(
      CudaComputeCapability(
          10, 0,
          CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures)
          .GetPtxAsTargetName(),
      "sm_100f");
}

TEST(CudaComputeCapabilityTest, WithoutAnyFeatureExtension) {
  EXPECT_EQ(CudaComputeCapability(
                100, 52, CudaComputeCapability::FeatureExtension::kNone)
                .WithoutAnyFeatureExtension(),
            CudaComputeCapability(100, 52));
  EXPECT_EQ(CudaComputeCapability(
                100, 52,
                CudaComputeCapability::FeatureExtension::kAcceleratedFeatures)
                .WithoutAnyFeatureExtension(),
            CudaComputeCapability(100, 52));
  EXPECT_EQ(
      CudaComputeCapability(
          100, 52,
          CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures)
          .WithoutAnyFeatureExtension(),
      CudaComputeCapability(100, 52));
}

template <typename T>
constexpr bool kHasLessThan = requires(T a, T b) { a < b; };

// Device identity and compilation targets must not convert implicitly:
// Device -> Target must name an extension policy (for example DefaultForDevice
// or an explicit FeatureExtension), and Target -> Device would silently drop
// feature_extension instead of calling device_capability().
static_assert(!std::is_convertible_v<DeviceCudaComputeCapability,
                                     TargetCudaComputeCapability>);
static_assert(!std::is_convertible_v<TargetCudaComputeCapability,
                                     DeviceCudaComputeCapability>);

// Relational ordering operators (such as operator<) are intentionally omitted:
// TargetCudaComputeCapability is not totally ordered due to 'a'/'f' feature
// extensions, and DeviceCudaComputeCapability avoids ambiguous ordering
// comparisons (higher SM versions are not strict feature supersets, for
// example SM 12.0 vs. SM 10.0 tcgen05) in favor of explicit IsAtLeast() or
// CanRunPtxOn()/CanRunSassOn() checks.
static_assert(!kHasLessThan<DeviceCudaComputeCapability>);
static_assert(!kHasLessThan<TargetCudaComputeCapability>);

// Parameterized construction must go through Create() / named factories so the
// class invariant cannot be bypassed.
static_assert(!std::is_constructible_v<TargetCudaComputeCapability, int, int>);
static_assert(
    !std::is_constructible_v<TargetCudaComputeCapability, int, int,
                             TargetCudaComputeCapability::FeatureExtension>);
static_assert(!std::is_constructible_v<TargetCudaComputeCapability,
                                       DeviceCudaComputeCapability>);
static_assert(std::is_trivially_copyable_v<TargetCudaComputeCapability>);

TEST(TargetCudaComputeCapabilityTest, CreateAndInvariantValidation) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  const TargetCudaComputeCapability default_cc;
  EXPECT_EQ(default_cc.major_version(), 0);
  EXPECT_EQ(default_cc.minor_version(), 0);
  EXPECT_EQ(default_cc.feature_extension(), FeatureExtension::kNone);

  constexpr TargetCudaComputeCapability kSm103f =
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kFamilyCompatibleFeatures>();
  EXPECT_EQ(kSm103f.major_version(), 10);
  EXPECT_EQ(kSm103f.minor_version(), 3);
  EXPECT_EQ(kSm103f.feature_extension(),
            FeatureExtension::kFamilyCompatibleFeatures);

  EXPECT_THAT(TargetCudaComputeCapability::Create(0, 0),
              IsOkAndHolds(default_cc));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  9, 0, FeatureExtension::kAcceleratedFeatures),
              IsOkAndHolds(TargetCudaComputeCapability::H100Accelerated()));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  10, 0, FeatureExtension::kFamilyCompatibleFeatures),
              IsOkAndHolds(TargetCudaComputeCapability::BlackwellFamily()));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  100, 52, FeatureExtension::kAcceleratedFeatures),
              IsOkAndHolds(TargetCudaComputeCapability::Create<
                           100, 52, FeatureExtension::kAcceleratedFeatures>()));
  EXPECT_THAT(
      TargetCudaComputeCapability::Create(
          100, 52, FeatureExtension::kFamilyCompatibleFeatures),
      IsOkAndHolds(TargetCudaComputeCapability::Create<
                   100, 52, FeatureExtension::kFamilyCompatibleFeatures>()));

  // Create(Device, ext) ignores legacy device.feature_extension.
  const DeviceCudaComputeCapability legacy_device(
      10, 0, FeatureExtension::kAcceleratedFeatures);
  EXPECT_THAT(TargetCudaComputeCapability::Create(legacy_device,
                                                  FeatureExtension::kNone),
              IsOkAndHolds(TargetCudaComputeCapability::Blackwell()));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  legacy_device, FeatureExtension::kFamilyCompatibleFeatures),
              IsOkAndHolds(TargetCudaComputeCapability::BlackwellFamily()));

  // Negative major/minor values are rejected.
  EXPECT_FALSE(TargetCudaComputeCapability::IsValid(-1, 0));
  EXPECT_FALSE(TargetCudaComputeCapability::IsValid(8, -1));
  EXPECT_THAT(TargetCudaComputeCapability::Create(-1, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::Create(8, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  DeviceCudaComputeCapability(-1, -1), FeatureExtension::kNone),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TargetCudaComputeCapability::FromLegacy(CudaComputeCapability(-1, -1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("-1.0"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("8.-1"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 'a' requires SM 9.0+; 'f' requires SM 10.0+.
  EXPECT_FALSE(TargetCudaComputeCapability::IsValid(
      8, 9, FeatureExtension::kAcceleratedFeatures));
  EXPECT_FALSE(TargetCudaComputeCapability::IsValid(
      9, 0, FeatureExtension::kFamilyCompatibleFeatures));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  8, 9, FeatureExtension::kAcceleratedFeatures),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::Create(
                  9, 0, FeatureExtension::kFamilyCompatibleFeatures),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromLegacy(CudaComputeCapability(
                  8, 9, FeatureExtension::kAcceleratedFeatures)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("8.9a"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("9.0f"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  CudaComputeCapabilityProto invalid_proto;
  invalid_proto.set_major(8);
  invalid_proto.set_minor(9);
  invalid_proto.set_feature_extension(
      CudaComputeCapabilityProto::ACCELERATED_FEATURES);
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(invalid_proto),
              StatusIs(absl::StatusCode::kInvalidArgument));

  invalid_proto.set_major(9);
  invalid_proto.set_minor(0);
  invalid_proto.set_feature_extension(
      CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(invalid_proto),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unknown enum values are rejected.
  const auto invalid_ext = static_cast<FeatureExtension>(99);
  EXPECT_FALSE(TargetCudaComputeCapability::IsValid(10, 0, invalid_ext));
  EXPECT_THAT(TargetCudaComputeCapability::Create(10, 0, invalid_ext),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Legacy sentinel (-1, -1) remains formattable and serializable on
  // CudaComputeCapability (used for non-CUDA DeviceDescription).
  const CudaComputeCapability legacy_sentinel(-1, -1);
  EXPECT_EQ(legacy_sentinel.ToString(), "-1.-1");
  EXPECT_EQ(legacy_sentinel.GetPtxAsTargetName(), "sm_-1-1");
  const CudaComputeCapabilityProto sentinel_proto = legacy_sentinel.ToProto();
  EXPECT_EQ(sentinel_proto.major(), -1);
  EXPECT_EQ(sentinel_proto.minor(), -1);
}

TEST(TargetCudaComputeCapabilityTest, ToStringAndFromString) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  EXPECT_EQ((TargetCudaComputeCapability::Create<8, 6>()).ToString(), "8.6");
  EXPECT_EQ(TargetCudaComputeCapability::H100Accelerated().ToString(), "9.0a");
  EXPECT_EQ(TargetCudaComputeCapability::BlackwellFamily().ToString(), "10.0f");
  EXPECT_EQ(absl::StrCat(TargetCudaComputeCapability::H100Accelerated()),
            "9.0a");

  EXPECT_THAT(TargetCudaComputeCapability::FromString("100.52"),
              IsOkAndHolds(TargetCudaComputeCapability::Create<100, 52>()));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("100.52a"),
              IsOkAndHolds(TargetCudaComputeCapability::Create<
                           100, 52, FeatureExtension::kAcceleratedFeatures>()));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("100.52A"),
              IsOkAndHolds(TargetCudaComputeCapability::Create<
                           100, 52, FeatureExtension::kAcceleratedFeatures>()));
  EXPECT_THAT(
      TargetCudaComputeCapability::FromString("100.52f"),
      IsOkAndHolds(TargetCudaComputeCapability::Create<
                   100, 52, FeatureExtension::kFamilyCompatibleFeatures>()));
  EXPECT_THAT(
      TargetCudaComputeCapability::FromString("100.52F"),
      IsOkAndHolds(TargetCudaComputeCapability::Create<
                   100, 52, FeatureExtension::kFamilyCompatibleFeatures>()));

  // Reject malformed strings and double feature-extension suffixes.
  EXPECT_THAT(TargetCudaComputeCapability::FromString("9.0fa"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("9.0af"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("9.0aa"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("9.0ff"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("12"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TargetCudaComputeCapability::FromString("1.x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TargetCudaComputeCapabilityTest, ProtoRoundTripAndUnspecifiedFallback) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  CudaComputeCapabilityProto proto =
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kFamilyCompatibleFeatures>()
          .ToProto();
  EXPECT_EQ(proto.major(), 10);
  EXPECT_EQ(proto.minor(), 3);
  EXPECT_EQ(proto.feature_extension(),
            CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
  EXPECT_THAT(
      TargetCudaComputeCapability::FromProto(proto),
      IsOkAndHolds(TargetCudaComputeCapability::Create<
                   10, 3, FeatureExtension::kFamilyCompatibleFeatures>()));

  // Legacy UNSPECIFIED fallback: major 9 and 10 default to accelerated
  // features, while pre-Hopper and SM 12 default to kNone.
  CudaComputeCapabilityProto unspecified;
  unspecified.set_major(9);
  unspecified.set_minor(0);
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(unspecified),
              IsOkAndHolds(TargetCudaComputeCapability::H100Accelerated()));

  unspecified.set_major(10);
  unspecified.set_minor(3);
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(unspecified),
              IsOkAndHolds(TargetCudaComputeCapability::Create<
                           10, 3, FeatureExtension::kAcceleratedFeatures>()));

  unspecified.set_major(12);
  unspecified.set_minor(0);
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(unspecified),
              IsOkAndHolds(TargetCudaComputeCapability::Create<12, 0>()));

  CudaComputeCapabilityProto invalid;
  invalid.set_major(9);
  invalid.set_minor(0);
  invalid.set_feature_extension(
      static_cast<CudaComputeCapabilityProto::FeatureExtension>(99));
  EXPECT_THAT(TargetCudaComputeCapability::FromProto(invalid),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TargetCudaComputeCapabilityTest, DefaultForDevice) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({8, 0}),
            TargetCudaComputeCapability::Ampere());
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({8, 9}),
            (TargetCudaComputeCapability::Create<8, 9>()));
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({9, 0}),
            TargetCudaComputeCapability::H100Accelerated());
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({10, 0}),
            TargetCudaComputeCapability::B200Accelerated());
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({10, 3}),
            (TargetCudaComputeCapability::Create<
                10, 3, FeatureExtension::kAcceleratedFeatures>()));
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({10, 7}),
            (TargetCudaComputeCapability::Create<
                10, 7, FeatureExtension::kAcceleratedFeatures>()));
  // SM 11.0 (Thor) supports tcgen05 and requires accelerated features.
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({11, 0}),
            (TargetCudaComputeCapability::Create<
                11, 0, FeatureExtension::kAcceleratedFeatures>()));
  // SM 12.0 / 12.1 match legacy CudaExecutor (major >= 9 -> 'a').
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({12, 0}),
            (TargetCudaComputeCapability::Create<
                12, 0, FeatureExtension::kAcceleratedFeatures>()));
  EXPECT_EQ(TargetCudaComputeCapability::DefaultForDevice({12, 1}),
            (TargetCudaComputeCapability::Create<
                12, 1, FeatureExtension::kAcceleratedFeatures>()));
}

TEST(TargetCudaComputeCapabilityTest, CanRunPtxAndSassOnTruthTable) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  const TargetCudaComputeCapability sm_100 =
      TargetCudaComputeCapability::Blackwell();
  const TargetCudaComputeCapability sm_100a =
      TargetCudaComputeCapability::B200Accelerated();
  const TargetCudaComputeCapability sm_100f =
      TargetCudaComputeCapability::BlackwellFamily();

  const DeviceCudaComputeCapability dev_90{9, 0};
  const DeviceCudaComputeCapability dev_100{10, 0};
  // Verify Phase 1-2 alias safety: a legacy device carrying
  // kAcceleratedFeatures must still match (10, 0) cleanly.
  const DeviceCudaComputeCapability dev_100_legacy_accel{
      10, 0, FeatureExtension::kAcceleratedFeatures};
  const DeviceCudaComputeCapability dev_103{10, 3};
  const DeviceCudaComputeCapability dev_120{12, 0};

  // PTX: kNone is cross-major compatible, kFamilyCompatibleFeatures is
  // same-major >= minor, kAcceleratedFeatures is exact (major, minor).
  EXPECT_FALSE(sm_100.CanRunPtxOn(dev_90));
  EXPECT_TRUE(sm_100.CanRunPtxOn(dev_100));
  EXPECT_TRUE(sm_100.CanRunPtxOn(dev_100_legacy_accel));
  EXPECT_TRUE(sm_100.CanRunPtxOn(dev_103));
  EXPECT_TRUE(sm_100.CanRunPtxOn(dev_120));

  EXPECT_FALSE(sm_100a.CanRunPtxOn(dev_90));
  EXPECT_TRUE(sm_100a.CanRunPtxOn(dev_100));
  EXPECT_TRUE(sm_100a.CanRunPtxOn(dev_100_legacy_accel));
  EXPECT_FALSE(sm_100a.CanRunPtxOn(dev_103));
  EXPECT_FALSE(sm_100a.CanRunPtxOn(dev_120));

  EXPECT_FALSE(sm_100f.CanRunPtxOn(dev_90));
  EXPECT_TRUE(sm_100f.CanRunPtxOn(dev_100));
  EXPECT_TRUE(sm_100f.CanRunPtxOn(dev_100_legacy_accel));
  EXPECT_TRUE(sm_100f.CanRunPtxOn(dev_103));
  EXPECT_FALSE(sm_100f.CanRunPtxOn(dev_120));

  // Native SASS: never cross-major compatible, even for kNone.
  EXPECT_FALSE(sm_100.CanRunSassOn(dev_90));
  EXPECT_TRUE(sm_100.CanRunSassOn(dev_100));
  EXPECT_TRUE(sm_100.CanRunSassOn(dev_100_legacy_accel));
  EXPECT_TRUE(sm_100.CanRunSassOn(dev_103));
  EXPECT_FALSE(sm_100.CanRunSassOn(dev_120));

  EXPECT_FALSE(sm_100a.CanRunSassOn(dev_90));
  EXPECT_TRUE(sm_100a.CanRunSassOn(dev_100));
  EXPECT_TRUE(sm_100a.CanRunSassOn(dev_100_legacy_accel));
  EXPECT_FALSE(sm_100a.CanRunSassOn(dev_103));
  EXPECT_FALSE(sm_100a.CanRunSassOn(dev_120));

  EXPECT_FALSE(sm_100f.CanRunSassOn(dev_90));
  EXPECT_TRUE(sm_100f.CanRunSassOn(dev_100));
  EXPECT_TRUE(sm_100f.CanRunSassOn(dev_100_legacy_accel));
  EXPECT_TRUE(sm_100f.CanRunSassOn(dev_103));
  EXPECT_FALSE(sm_100f.CanRunSassOn(dev_120));

  // Verify symmetric Device::CanRunPtx / CanRunSass helpers.
  EXPECT_TRUE(dev_103.CanRunSass(sm_100f));
  EXPECT_FALSE(dev_103.CanRunSass(sm_100a));
  EXPECT_TRUE(dev_120.CanRunPtx(sm_100));
  EXPECT_FALSE(dev_120.CanRunSass(sm_100));
}

TEST(TargetCudaComputeCapabilityTest, IsSassCompatibleWithTarget) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  const TargetCudaComputeCapability sm_100 =
      TargetCudaComputeCapability::Blackwell();
  const TargetCudaComputeCapability sm_100a =
      TargetCudaComputeCapability::B200Accelerated();
  const TargetCudaComputeCapability sm_100f =
      TargetCudaComputeCapability::BlackwellFamily();
  const TargetCudaComputeCapability sm_103 =
      TargetCudaComputeCapability::Create<10, 3>();
  const TargetCudaComputeCapability sm_103a =
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kAcceleratedFeatures>();
  const TargetCudaComputeCapability sm_103f =
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kFamilyCompatibleFeatures>();
  const TargetCudaComputeCapability sm_120 =
      TargetCudaComputeCapability::Create<12, 0>();

  // Exhaustive 9-cell matrix at the same (10, 0).
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_100));
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_100a));
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_100f));

  EXPECT_FALSE(sm_100a.IsSassCompatibleWithTarget(sm_100));
  EXPECT_TRUE(sm_100a.IsSassCompatibleWithTarget(sm_100a));
  EXPECT_FALSE(sm_100a.IsSassCompatibleWithTarget(sm_100f));

  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_100));
  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_100a));
  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_100f));

  // Same major, different minor.
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_103));
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_103a));
  EXPECT_TRUE(sm_100.IsSassCompatibleWithTarget(sm_103f));
  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_103));
  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_103a));
  EXPECT_TRUE(sm_100f.IsSassCompatibleWithTarget(sm_103f));
  EXPECT_FALSE(sm_100a.IsSassCompatibleWithTarget(sm_103));
  EXPECT_FALSE(sm_100a.IsSassCompatibleWithTarget(sm_103a));
  EXPECT_FALSE(sm_100a.IsSassCompatibleWithTarget(sm_103f));

  EXPECT_FALSE(sm_103.IsSassCompatibleWithTarget(sm_100));
  EXPECT_FALSE(sm_103.IsSassCompatibleWithTarget(sm_100a));
  EXPECT_FALSE(sm_103.IsSassCompatibleWithTarget(sm_100f));
  EXPECT_FALSE(sm_103f.IsSassCompatibleWithTarget(sm_100f));
  EXPECT_FALSE(sm_103a.IsSassCompatibleWithTarget(sm_100a));

  // Cross-major is never SASS-compatible.
  EXPECT_FALSE(sm_100.IsSassCompatibleWithTarget(sm_120));
  EXPECT_FALSE(sm_120.IsSassCompatibleWithTarget(sm_100));
}

TEST(TargetCudaComputeCapabilityTest, GetPtxAsTargetNameAndHelpers) {
  using CompileMode = TargetCudaComputeCapability::CompileMode;
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  EXPECT_EQ(TargetCudaComputeCapability::Ampere().GetPtxAsTargetName(
                CompileMode::kPtx),
            "compute_80");
  EXPECT_EQ(TargetCudaComputeCapability::Ampere().GetPtxAsTargetName(
                CompileMode::kLto),
            "lto_80");
  EXPECT_EQ(TargetCudaComputeCapability::Ampere().GetPtxAsTargetName(
                CompileMode::kSass),
            "sm_80");
  EXPECT_EQ(TargetCudaComputeCapability::H100Accelerated().GetPtxAsTargetName(),
            "sm_90a");
  EXPECT_EQ(TargetCudaComputeCapability::BlackwellFamily().GetPtxAsTargetName(),
            "sm_100f");
  EXPECT_EQ(TargetCudaComputeCapability::B200Accelerated().device_capability(),
            DeviceCudaComputeCapability(10, 0));
  EXPECT_EQ(
      TargetCudaComputeCapability::H100Accelerated().WithoutFeatureExtension(),
      TargetCudaComputeCapability::Hopper());
  EXPECT_EQ(TargetCudaComputeCapability::Rubin().GetPtxAsTargetName(),
            "sm_107");

  const CudaComputeCapability legacy(10, 0,
                                     FeatureExtension::kAcceleratedFeatures);
  EXPECT_THAT(TargetCudaComputeCapability::FromLegacy(legacy),
              IsOkAndHolds(TargetCudaComputeCapability::B200Accelerated()));
  EXPECT_EQ(TargetCudaComputeCapability::B200Accelerated().ToLegacy(), legacy);
  EXPECT_TRUE(DeviceCudaComputeCapability(9, 0).IsAtLeast(
      DeviceCudaComputeCapability::Hopper()));
  EXPECT_FALSE(DeviceCudaComputeCapability(8, 9).IsAtLeast(
      DeviceCudaComputeCapability::Hopper()));
}

TEST(TargetCudaComputeCapabilityTest, Hash) {
  using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      TargetCudaComputeCapability(),
      TargetCudaComputeCapability::Create<0, 1>(),
      TargetCudaComputeCapability::Create<1, 0>(),
      TargetCudaComputeCapability::Hopper(),
      TargetCudaComputeCapability::H100Accelerated(),
      TargetCudaComputeCapability::Create<9, 1>(),
      TargetCudaComputeCapability::Create<
          9, 1, FeatureExtension::kAcceleratedFeatures>(),
      TargetCudaComputeCapability::Blackwell(),
      TargetCudaComputeCapability::B200Accelerated(),
      TargetCudaComputeCapability::BlackwellFamily(),
      TargetCudaComputeCapability::Create<10, 3>(),
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kAcceleratedFeatures>(),
      TargetCudaComputeCapability::Create<
          10, 3, FeatureExtension::kFamilyCompatibleFeatures>(),
  }));
}

}  // namespace
}  // namespace stream_executor
