/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/delegates/gpu/common/gpu_info.h"

#include <string>

#include <gtest/gtest.h>

namespace tflite {
namespace gpu {
namespace {

AppleInfo GetAppleInfo(const std::string& description) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, GpuApi::kMetal, &gpu_info);
  EXPECT_TRUE(gpu_info.IsApple());
  return gpu_info.apple_info;
}

TEST(AppleInfoTest, DetectsA19AndA20ProFamilyAndComputeUnits) {
  const AppleInfo a19 = GetAppleInfo("Apple A19 GPU");
  EXPECT_EQ(a19.gpu_type, AppleGpu::kA19);
  EXPECT_TRUE(a19.IsFamilyApple10());
  EXPECT_EQ(a19.GetComputeUnitsCount(), 5);

  const AppleInfo a19_pro = GetAppleInfo("Apple A19 Pro GPU");
  EXPECT_EQ(a19_pro.gpu_type, AppleGpu::kA19Pro);
  EXPECT_TRUE(a19_pro.IsFamilyApple10());
  EXPECT_EQ(a19_pro.GetComputeUnitsCount(), 6);

  const AppleInfo a20_pro = GetAppleInfo("Apple A20 Pro GPU");
  EXPECT_EQ(a20_pro.gpu_type, AppleGpu::kA20Pro);
  EXPECT_EQ(a20_pro.gpu_family, AppleInfo::Family::kApple10);
  EXPECT_TRUE(a20_pro.IsFamilyApple10());
  EXPECT_FALSE(a20_pro.IsFamilyOrLower(AppleInfo::Family::kApple2));
  EXPECT_FALSE(a20_pro.IsLocalMemoryPreferredOverGlobal());
  EXPECT_TRUE(a20_pro.IsBionic());
  EXPECT_TRUE(a20_pro.IsRoundToNearestSupported());
  EXPECT_TRUE(a20_pro.IsSIMDMatMulSupported());
  EXPECT_EQ(a20_pro.GetComputeUnitsCount(), 7);
}

TEST(AppleInfoTest, DefaultsUnrecognizedAppleGpusToApple4) {
  const GpuInfo default_info{};
  EXPECT_EQ(default_info.apple_info.gpu_type, AppleGpu::kUnknown);
  EXPECT_EQ(default_info.apple_info.gpu_family, AppleInfo::Family::kApple1);

  EXPECT_EQ(GetAppleInfo("Apple A7 GPU").gpu_family,
            AppleInfo::Family::kApple1);
  EXPECT_EQ(GetAppleInfo("Apple A8 GPU").gpu_family,
            AppleInfo::Family::kApple2);
  EXPECT_EQ(GetAppleInfo("Apple A8X GPU").gpu_type, AppleGpu::kA8X);
  EXPECT_EQ(GetAppleInfo("Apple M4 Pro").gpu_family,
            AppleInfo::Family::kApple9);

  for (const std::string& description :
       {"Apple A20 GPU", "Apple A21 Pro GPU", "Apple A70 GPU", "Apple M5 Max",
        "Apple M10", "Apple M10 Pro"}) {
    const AppleInfo info = GetAppleInfo(description);
    EXPECT_EQ(info.gpu_type, AppleGpu::kUnknown) << description;
    EXPECT_EQ(info.gpu_family, AppleInfo::Family::kApple4) << description;
    EXPECT_FALSE(info.IsLocalMemoryPreferredOverGlobal()) << description;
    EXPECT_TRUE(info.IsRoundToNearestSupported()) << description;
    EXPECT_FALSE(info.IsSIMDMatMulSupported()) << description;
  }
}

}  // namespace
}  // namespace gpu
}  // namespace tflite
