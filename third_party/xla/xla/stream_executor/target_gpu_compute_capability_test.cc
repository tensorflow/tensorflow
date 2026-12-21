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

#include "xla/stream_executor/target_gpu_compute_capability.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace stream_executor {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

TEST(TargetGpuComputeCapability, ProtoConversionAndHelpers) {
  const TargetGpuComputeCapability h100_target(
      TargetCudaComputeCapability::H100Accelerated());
  EXPECT_TRUE(h100_target.IsCuda());
  EXPECT_FALSE(h100_target.IsRocm());
  EXPECT_FALSE(h100_target.IsOneAPI());
  EXPECT_EQ(h100_target.ToString(), "9.0a");
  EXPECT_EQ(absl::StrCat(h100_target), "9.0a");
  EXPECT_THAT(TargetGpuComputeCapability::FromProto(h100_target.ToProto()),
              IsOkAndHolds(h100_target));
  EXPECT_EQ(h100_target.device_capability(),
            DeviceGpuComputeCapability(DeviceCudaComputeCapability::Hopper()));

  const TargetGpuComputeCapability rocm_target(RocmComputeCapability("gfx942"));
  EXPECT_TRUE(rocm_target.IsRocm());
  EXPECT_EQ(rocm_target.ToString(), "gfx942");
  EXPECT_EQ(absl::StrCat(rocm_target), "gfx942");
  EXPECT_THAT(TargetGpuComputeCapability::FromProto(rocm_target.ToProto()),
              IsOkAndHolds(rocm_target));
  EXPECT_EQ(rocm_target.device_capability(),
            DeviceGpuComputeCapability(RocmComputeCapability("gfx942")));

  const TargetGpuComputeCapability oneapi_target(
      OneAPIComputeCapability::PVC());
  EXPECT_TRUE(oneapi_target.IsOneAPI());
  EXPECT_THAT(TargetGpuComputeCapability::FromProto(oneapi_target.ToProto()),
              IsOkAndHolds(oneapi_target));
  EXPECT_EQ(oneapi_target.device_capability(),
            DeviceGpuComputeCapability(OneAPIComputeCapability::PVC()));

  EXPECT_EQ(TargetGpuComputeCapability::DefaultForDevice(
                DeviceGpuComputeCapability(DeviceCudaComputeCapability(9, 0))),
            h100_target);
  EXPECT_EQ(
      TargetGpuComputeCapability::DefaultForDevice(
          DeviceGpuComputeCapability(DeviceCudaComputeCapability(11, 0))),
      TargetGpuComputeCapability(TargetCudaComputeCapability::Create<
                                 11, 0,
                                 TargetCudaComputeCapability::FeatureExtension::
                                     kAcceleratedFeatures>()));
  EXPECT_EQ(
      TargetGpuComputeCapability::DefaultForDevice(
          DeviceGpuComputeCapability(DeviceCudaComputeCapability(12, 0))),
      TargetGpuComputeCapability(TargetCudaComputeCapability::Create<
                                 12, 0,
                                 TargetCudaComputeCapability::FeatureExtension::
                                     kAcceleratedFeatures>()));
  EXPECT_EQ(TargetGpuComputeCapability::DefaultForDevice(
                DeviceGpuComputeCapability(RocmComputeCapability("gfx942"))),
            rocm_target);

  EXPECT_THAT(TargetGpuComputeCapability::FromLegacy(h100_target.ToLegacy()),
              IsOkAndHolds(h100_target));
  EXPECT_THAT(
      TargetGpuComputeCapability::FromLegacy(
          GpuComputeCapability(CudaComputeCapability(
              8, 9,
              CudaComputeCapability::FeatureExtension::kAcceleratedFeatures))),
      StatusIs(absl::StatusCode::kInvalidArgument));

  GpuComputeCapabilityProto empty_proto;
  EXPECT_THAT(TargetGpuComputeCapability::FromProto(empty_proto),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace stream_executor
