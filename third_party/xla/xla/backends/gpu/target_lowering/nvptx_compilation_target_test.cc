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

#include "xla/backends/gpu/target_lowering/nvptx_compilation_target.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"

namespace xla {
namespace gpu {
namespace {
namespace se = ::stream_executor;

TEST(UtilsTest, LlvmSupportsMinimumPtxVersionForSm107a) {
  EXPECT_THAT(nvptx::GetMaxPtxVersionSupportedByLlvm(
                  llvm::Triple("nvptx64-unknown-unknown")),
              ::absl_testing::IsOkAndHolds(::testing::Ge(94)));
}

TEST(UtilsTest, TestGetSmName) {
  using FeatureExtension = se::CudaComputeCapability::FeatureExtension;
  ASSERT_EQ(nvptx::GetSmName(
                se::CudaComputeCapability{9, 0, FeatureExtension::kNone}),
            "sm_90");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                9, 0, FeatureExtension::kAcceleratedFeatures}),
            "sm_90a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 0, FeatureExtension::kAcceleratedFeatures}),
            "sm_100a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 0, FeatureExtension::kFamilyCompatibleFeatures}),
            "sm_100f");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 3, FeatureExtension::kAcceleratedFeatures}),
            "sm_103a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability::Rubin()), "sm_107");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 7, FeatureExtension::kAcceleratedFeatures}),
            "sm_107a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 7, FeatureExtension::kFamilyCompatibleFeatures}),
            "sm_107f");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                11, 0, FeatureExtension::kAcceleratedFeatures}),
            "sm_110a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                12, 0, FeatureExtension::kAcceleratedFeatures}),
            "sm_120a");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                12, 1, FeatureExtension::kAcceleratedFeatures}),
            "sm_121a");
  // Do not use the extension for a yet-unknown compute capability.
  // https://docs.nvidia.com/cuda/parallel-thread-execution/#release-notes-ptx-release-history
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{10, 9}), "sm_107f");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{
                10, 9, FeatureExtension::kAcceleratedFeatures}),
            "sm_107f");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{12, 9}), "sm_121f");
  ASSERT_EQ(nvptx::GetSmName(se::CudaComputeCapability{13, 0}), "sm_121");
}

TEST(UtilsTest, UnknownCapabilityFallsBackToFamilyCompatible) {
  using FeatureExtension = se::CudaComputeCapability::FeatureExtension;
  // Directly supported compute capabilities keep their feature extension.
  EXPECT_EQ(nvptx::ResolveSupportedComputeCapability(se::CudaComputeCapability{
                10, 0, FeatureExtension::kAcceleratedFeatures}),
            (se::CudaComputeCapability{
                10, 0, FeatureExtension::kAcceleratedFeatures}));
  // An unknown compute capability within a known major version falls back to
  // the latest supported minor version with the family compatible extension.
  // This mirrors a yet-unreleased device (e.g. sm_1099a) where ptxas only knows
  // about sm_107f.
  EXPECT_EQ(nvptx::ResolveSupportedComputeCapability(se::CudaComputeCapability{
                10, 99, FeatureExtension::kAcceleratedFeatures}),
            (se::CudaComputeCapability{
                10, 7, FeatureExtension::kFamilyCompatibleFeatures}));
  // When no family-compatible extension is available, don't use any.
  EXPECT_EQ(nvptx::ResolveSupportedComputeCapability(se::CudaComputeCapability{
                9, 99, FeatureExtension::kAcceleratedFeatures}),
            (se::CudaComputeCapability{9, 0, FeatureExtension::kNone}));
}

TEST(UtilsTest, SM107FallsBackWhenPtxVersionTooLow) {
  using FeatureExtension = se::CudaComputeCapability::FeatureExtension;
  // SM107 requires PTX 9.4. With PTX 8.8 (e.g. CUDA 12.9), it falls back to
  // sm_103f.
  EXPECT_EQ(nvptx::ResolveSupportedComputeCapability(
                se::CudaComputeCapability{
                    10, 7, FeatureExtension::kAcceleratedFeatures},
                se::SemanticVersion{8, 8, 0}),
            (se::CudaComputeCapability{
                10, 3, FeatureExtension::kFamilyCompatibleFeatures}));
  // With PTX 9.4, SM107 remains sm_107a.
  EXPECT_EQ(nvptx::ResolveSupportedComputeCapability(
                se::CudaComputeCapability{
                    10, 7, FeatureExtension::kAcceleratedFeatures},
                se::SemanticVersion{9, 4, 0}),
            (se::CudaComputeCapability{
                10, 7, FeatureExtension::kAcceleratedFeatures}));

  EXPECT_EQ(nvptx::GetSmName(
                se::CudaComputeCapability{
                    10, 7, FeatureExtension::kAcceleratedFeatures},
                se::SemanticVersion{8, 8, 0}),
            "sm_103f");
  EXPECT_EQ(nvptx::GetSmName(
                se::CudaComputeCapability{
                    10, 7, FeatureExtension::kAcceleratedFeatures},
                se::SemanticVersion{9, 4, 0}),
            "sm_107a");
}

}  // namespace
}  // namespace gpu
}  // namespace xla
