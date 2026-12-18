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

#include "xla/stream_executor/gpu_compute_capability.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace stream_executor {
namespace {

using ::absl_testing::IsOkAndHolds;

TEST(GpuComputeCapability, SupportsClusterLaunch) {
  EXPECT_FALSE(GpuComputeCapability(CudaComputeCapability::Ampere())
                   .SupportsClusterLaunch());
  EXPECT_TRUE(GpuComputeCapability(CudaComputeCapability::Hopper())
                  .SupportsClusterLaunch());
  EXPECT_TRUE(GpuComputeCapability(CudaComputeCapability::Blackwell())
                  .SupportsClusterLaunch());
  EXPECT_FALSE(GpuComputeCapability(RocmComputeCapability("gfx950"))
                   .SupportsClusterLaunch());
  EXPECT_TRUE(GpuComputeCapability(RocmComputeCapability("gfx1250"))
                  .SupportsClusterLaunch());
  EXPECT_TRUE(GpuComputeCapability(RocmComputeCapability("gfx1250-strict"))
                  .SupportsClusterLaunch());
}

TEST(GpuComputeCapability, ProtoConversion) {
  EXPECT_THAT(
      GpuComputeCapability::FromProto(
          GpuComputeCapability(CudaComputeCapability::Volta()).ToProto()),
      IsOkAndHolds(GpuComputeCapability(CudaComputeCapability::Volta())));
  EXPECT_THAT(
      GpuComputeCapability::FromProto(
          GpuComputeCapability(RocmComputeCapability("gfx908")).ToProto()),
      IsOkAndHolds(GpuComputeCapability(RocmComputeCapability("gfx908"))));
}

}  // namespace
}  // namespace stream_executor
