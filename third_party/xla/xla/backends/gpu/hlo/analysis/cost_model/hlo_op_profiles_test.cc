/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"

#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles_data.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

constexpr char kDeviceHloOpProfilesTest[] = R"pb(
  entries {
    key: "sm_90"
    value {
      entries {
        instruction {
          opcode: "divide"
          shape { element_type: F32 }
        }
        clock_cycles: 32
      }
    }
  }

  entries {
    key: "sm_80"
    value {
      entries {
        instruction {
          opcode: "multiply"
          shape { element_type: F32 }
        }
        clock_cycles: 64
      }
    }
  }

  entries {
    key: "gfx90a"
    value {
      entries {
        instruction {
          opcode: "multiply"
          shape { element_type: F32 }
        }
        clock_cycles: 123
      }
    }
  }
)pb";

using HloOpProfilesTest = ::testing::Test;

TEST_F(HloOpProfilesTest, GetProfile) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfilesTest,
                                             /*default_profile_name=*/"sm_80");
  auto device_info_sm_90 = TestGpuDeviceInfo::RTXA6000DeviceInfo(
      stream_executor::CudaComputeCapability(9, 0));

  const auto& op_profile = hlo_op_profiles->GetProfile(device_info_sm_90);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kDivide, PrimitiveType::F32)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kDivide, PrimitiveType::F32)),
      32);
}

TEST_F(HloOpProfilesTest, GetProfileDefault) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfilesTest,
                                             /*default_profile_name=*/"sm_80");
  auto device_info_sm_85 = TestGpuDeviceInfo::RTXA6000DeviceInfo(
      stream_executor::CudaComputeCapability(8, 5));

  // hlo_op_profiles only has sm_80 and sm_90, should return the default sm_80.
  const auto& op_profile = hlo_op_profiles->GetProfile(device_info_sm_85);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kMultiply, PrimitiveType::F32)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kMultiply, PrimitiveType::F32)),
      64);
}

TEST_F(HloOpProfilesTest, GetProfileA6000) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfiles,
                                             /*default_profile_name=*/"sm_80");
  auto device_info_sm_85 = TestGpuDeviceInfo::RTXA6000DeviceInfo(
      stream_executor::CudaComputeCapability(8, 5));
  const auto& op_profile = hlo_op_profiles->GetProfile(device_info_sm_85);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kDivide, PrimitiveType::F64)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kDivide, PrimitiveType::F64)),
      831);
}

TEST_F(HloOpProfilesTest, GetProfileH100) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfiles,
                                             /*default_profile_name=*/"sm_100");
  auto device_info_sm_85 = TestGpuDeviceInfo::H100SXMDeviceInfo(
      stream_executor::CudaComputeCapability(9, 0));

  const auto& op_profile = hlo_op_profiles->GetProfile(device_info_sm_85);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kMultiply, PrimitiveType::F32)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kMultiply, PrimitiveType::F32)),
      3);
}

TEST_F(HloOpProfilesTest, GetProfileSm103) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfiles,
                                             /*default_profile_name=*/"sm_80");
  stream_executor::DeviceDescription device_info;
  device_info.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::CudaComputeCapability(10, 3)));

  EXPECT_EQ(HloOpProfiles::GetProfileName(device_info), "sm_103");
  const auto& op_profile = hlo_op_profiles->GetProfile(device_info);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)),
      372);
}

TEST_F(HloOpProfilesTest, GetProfileSm107) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfiles,
                                             /*default_profile_name=*/"sm_80");
  auto device_info = TestGpuDeviceInfo::VRNVL72DeviceInfo();

  EXPECT_EQ(HloOpProfiles::GetProfileName(device_info), "sm_107");
  const auto& op_profile = hlo_op_profiles->GetProfile(device_info);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)),
      392);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kPower, PrimitiveType::F32)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kPower, PrimitiveType::F32)),
      669);
}

TEST_F(HloOpProfilesTest, GetProfileSm100) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfiles,
                                             /*default_profile_name=*/"sm_80");
  stream_executor::DeviceDescription b200_device_info;
  b200_device_info.set_name("NVIDIA B200");
  b200_device_info.set_gpu_compute_capability(
      stream_executor::GpuComputeCapability(
          stream_executor::CudaComputeCapability(10, 0)));
  stream_executor::DeviceDescription gb200_device_info;
  gb200_device_info.set_name("NVIDIA GB200");
  gb200_device_info.set_gpu_compute_capability(
      stream_executor::GpuComputeCapability(
          stream_executor::CudaComputeCapability(10, 0)));

  EXPECT_EQ(HloOpProfiles::GetProfileName(b200_device_info), "sm_100");
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(b200_device_info),
            "sm_100_B200");
  EXPECT_EQ(HloOpProfiles::GetProfileName(gb200_device_info), "sm_100");
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(gb200_device_info),
            "sm_100_GB200");
  const auto& op_profile = hlo_op_profiles->GetProfile(b200_device_info);
  ASSERT_TRUE(op_profile.contains(
      std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)));
  EXPECT_EQ(
      op_profile.at(std::make_pair(HloOpcode::kDivide, PrimitiveType::S8)),
      373);
}

TEST_F(HloOpProfilesTest, GetDeviceSpecificBlackwellProfiles) {
  struct TestCase {
    const char* device_name;
    int minor;
    const char* expected_profile;
  };
  const TestCase test_cases[] = {
      {"NVIDIA B200", 0, "sm_100_B200"},
      {"NVIDIA GB200", 0, "sm_100_GB200"},
      {"NVIDIA B300 SXM6 AC", 3, "sm_103_B300"},
      {"NVIDIA GB300", 3, "sm_103_GB300"},
      {"NVIDIA B200 MIG 1g.23gb", 0, "sm_100_B200_1g.23gb"},
  };
  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.device_name);
    stream_executor::DeviceDescription device_info;
    device_info.set_name(test_case.device_name);
    device_info.set_gpu_compute_capability(
        stream_executor::GpuComputeCapability(
            stream_executor::CudaComputeCapability(10, test_case.minor)));
    EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(device_info),
              test_case.expected_profile);
  }
}

TEST_F(HloOpProfilesTest, FallsBackForUnrecognizedBlackwellDeviceName) {
  stream_executor::DeviceDescription device_info;
  device_info.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::CudaComputeCapability(10, 0)));
  device_info.set_name("NVIDIA Graphics Device");
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(device_info), "sm_100");
  device_info.set_name("NVIDIA GB300");  // wrong device for compute capability
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(device_info), "sm_100");

  device_info.set_gpu_compute_capability(stream_executor::GpuComputeCapability(
      stream_executor::CudaComputeCapability(10, 3)));
  device_info.set_name("NVIDIA Graphics Device");
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(device_info), "sm_103");
  device_info.set_name("NVIDIA GB200");  // wrong device for compute capability
  EXPECT_EQ(HloOpProfiles::GetDeviceSpecificProfileName(device_info), "sm_103");
}

TEST_F(HloOpProfilesTest, GetProfileMI210) {
  auto hlo_op_profiles = HloOpProfiles::Load(kDeviceHloOpProfilesTest,
                                             /*default_profile_name=*/"sm_80");
  auto device_info_mi210 = TestGpuDeviceInfo::AMDMI210DeviceInfo();

  const auto& op_profile = hlo_op_profiles->GetProfile(device_info_mi210);
  EXPECT_THAT(
      op_profile,
      ::testing::Contains(::testing::Pair(
          std::make_pair(HloOpcode::kMultiply, PrimitiveType::F32), 123)));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
