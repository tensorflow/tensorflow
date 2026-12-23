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

#include "xla/backends/gpu/target_config/target_config.h"

#include <cstdint>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "google/protobuf/text_format.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/status_matchers.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {

using ::testing::HasSubstr;
using ::tsl::testing::IsOk;
using ::tsl::testing::StatusIs;

struct GpuTargetConfigTestCase {
  std::string test_name;
  GpuModel gpu_model;
  bool expect_ok;
};

using GetGpuTargetConfigTest =
    ::testing::TestWithParam<GpuTargetConfigTestCase>;

TEST_P(GetGpuTargetConfigTest, TestProtoRetrieval) {
  const GpuTargetConfigTestCase& test_case = GetParam();
  auto config = GetGpuTargetConfig(test_case.gpu_model);

  if (test_case.expect_ok) {
    ASSERT_THAT(config, absl_testing::IsOk());
    EXPECT_TRUE(config->has_gpu_device_info());
    EXPECT_GT(config->gpu_device_info().threads_per_block_limit(), 0);
  } else {
    EXPECT_THAT(config,
                absl_testing::StatusIs(absl::StatusCode::kNotFound,
                                       HasSubstr("Embedded file not found")));
  }
}

INSTANTIATE_TEST_SUITE_P(
    GetGpuTargetConfigTests, GetGpuTargetConfigTest,
    ::testing::ValuesIn<GpuTargetConfigTestCase>({
        {"A100_PCIE_80", GpuModel::A100_PCIE_80, true},
        {"A100_SXM_40", GpuModel::A100_SXM_40, true},
        {"A100_SXM_80", GpuModel::A100_SXM_80, true},
        {"A6000", GpuModel::A6000, true},
        {"B200", GpuModel::B200, true},
        {"B200_MIG", GpuModel::B200_MIG, true},
        {"B300", GpuModel::B300, true},
        {"BMG_G21", GpuModel::BMG_G21, true},
        {"H100_PCIE", GpuModel::H100_PCIE, true},
        {"H100_SXM", GpuModel::H100_SXM, true},
        {"H100_SXM_MIG", GpuModel::H100_SXM_MIG, true},
        {"H200", GpuModel::H200, true},
        {"MI200", GpuModel::MI200, true},
        {"MI300", GpuModel::MI300, true},
        {"MI350", GpuModel::MI350, true},
        {"MI450", GpuModel::MI450, true},
        {"GFX1250_STRICT", GpuModel::GFX1250_STRICT, true},
        {"P100", GpuModel::P100, true},
        {"PVC", GpuModel::PVC, true},
        {"VR_NVL72", GpuModel::VR_NVL72, true},
        {"V100", GpuModel::V100, true},
        {"GB200", GpuModel::GB200, true},
        {"GB300", GpuModel::GB300, true},
        {"RTX6000PRO", GpuModel::RTX6000PRO, true},
    }),
    [](const ::testing::TestParamInfo<GetGpuTargetConfigTest::ParamType>&
           info) { return info.param.test_name; });

TEST(TargetConfigTest, CompareEqualFromSameProto) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "platform"
        runtime_version { major: 12 }
        gpu_device_info { threads_per_block_limit: 5 }
        device_description_str: "foo"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(auto config1, GpuTargetConfig::FromProto(config_proto));
  ASSERT_OK_AND_ASSIGN(auto config2, GpuTargetConfig::FromProto(config_proto));
  EXPECT_THAT(config1, ::testing::Eq(config2));
}

TEST(TargetConfigTest, MatchesTargetConfigMemoryBusWidth) {
  const struct {
    std::optional<int64_t> local_width;
    std::optional<int64_t> target_width;
    bool matches;
  } cases[] = {
      {std::nullopt, std::nullopt, true},
      {5120, std::nullopt, true},
      {0, std::nullopt, true},
      {std::nullopt, 5120, false},
      {std::nullopt, 0, false},
      {5120, 5120, true},
      {5120, 4096, false},
      {5120, 0, false},
      {0, 5120, false},
      {0, 0, true},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "local=" << ::testing::PrintToString(test_case.local_width)
                 << ", target="
                 << ::testing::PrintToString(test_case.target_width));
    ASSERT_OK_AND_ASSIGN(auto local, GpuTargetConfig::FromProto({}));
    local.device_description.set_memory_bus_width(test_case.local_width);
    auto target = local;
    target.device_description.set_memory_bus_width(test_case.target_width);
    const auto local_before = local;
    const auto target_before = target;

    EXPECT_EQ(local.MatchesTargetConfig(target), test_case.matches);
    EXPECT_EQ(local, local_before);
    EXPECT_EQ(target, target_before);
    EXPECT_EQ(local == target, test_case.local_width == test_case.target_width);
  }
}

TEST(TargetConfigTest, LegacyTargetStillRequiresOtherFieldsToMatch) {
  ASSERT_OK_AND_ASSIGN(auto local, GpuTargetConfig::FromProto({}));
  local.device_description.set_memory_bus_width(5120);
  local.device_description.set_core_count(80);
  local.platform_name = "CUDA";
  local.device_description_str = "test GPU";
  auto target = local;
  target.device_description.set_memory_bus_width(std::nullopt);
  ASSERT_TRUE(local.MatchesTargetConfig(target));

  target.device_description.set_core_count(81);
  EXPECT_FALSE(local.MatchesTargetConfig(target));
  target.device_description.set_core_count(80);
  target.platform_name = "ROCM";
  EXPECT_FALSE(local.MatchesTargetConfig(target));
  target.platform_name = "CUDA";
  target.device_description_str = "different GPU";
  EXPECT_FALSE(local.MatchesTargetConfig(target));
}

TEST(TargetConfigTest, GetTargetConfigFromFile) {
  std::string filename =
      tsl::io::JoinPath(testing::TempDir(), "target_config.textproto");
  std::string proto_content = R"pb(
    platform_name: "platform"
    gpu_device_info { threads_per_block_limit: 5 }
  )pb";
  ASSERT_OK(
      tsl::WriteStringToFile(tsl::Env::Default(), filename, proto_content));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GetTargetConfigFromFile(filename));
  EXPECT_EQ(config.platform_name, "platform");
  EXPECT_EQ(config.device_description.threads_per_block_limit(), 5);
}

TEST(TargetConfigTest, FromProtoPreservesExplicitDeviceName) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { name: "NVIDIA B300 SXM6 AC" }
        device_description_str: "NVIDIA B300"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA B300 SXM6 AC");
  EXPECT_EQ(config.device_description_str, "NVIDIA B300");

  stream_executor::GpuTargetConfigProto round_trip = config.ToProto();
  EXPECT_EQ(round_trip.gpu_device_info().name(), "NVIDIA B300 SXM6 AC");
  EXPECT_EQ(round_trip.device_description_str(), "NVIDIA B300");
}

TEST(TargetConfigTest, EmbeddedB300SpecPreservesGpuDeviceInfoName) {
  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto config_proto,
                       GetGpuTargetConfig(GpuModel::B300));
  ASSERT_FALSE(config_proto.gpu_device_info().name().empty());
  ASSERT_NE(config_proto.gpu_device_info().name(), "<undefined>");

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(),
            config_proto.gpu_device_info().name());
  EXPECT_EQ(config.device_description_str,
            config_proto.device_description_str());
}

TEST(TargetConfigTest, FromProtoFallsBackToDeviceDescriptionStrWhenNameEmpty) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { threads_per_block_limit: 1024 }
        device_description_str: "NVIDIA A100 80GB PCIe"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA A100 80GB PCIe");
  EXPECT_EQ(config.device_description_str, "NVIDIA A100 80GB PCIe");
}

TEST(TargetConfigTest,
     FromProtoFallsBackToDeviceDescriptionStrWhenNameUndefined) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { name: "<undefined>" }
        device_description_str: "NVIDIA H100 80GB HBM3"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA H100 80GB HBM3");
  EXPECT_EQ(config.device_description_str, "NVIDIA H100 80GB HBM3");
}

TEST(TargetConfigTest, ExplicitTargetComputeCapabilityAndDualWrite) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { cuda_compute_capability { major: 10 minor: 3 } }
        target_compute_capability {
          cuda_compute_capability {
            major: 10
            minor: 0
            feature_extension: FAMILY_COMPATIBLE_FEATURES
          }
        }
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(
      config.target_compute_capability,
      stream_executor::TargetGpuComputeCapability(
          stream_executor::TargetCudaComputeCapability::BlackwellFamily()));

  stream_executor::GpuTargetConfigProto round_trip = config.ToProto();
  EXPECT_EQ(
      round_trip.target_compute_capability()
          .cuda_compute_capability()
          .feature_extension(),
      stream_executor::CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
  // Verify 2-week forward-compat dual-write onto gpu_device_info.
  EXPECT_EQ(
      round_trip.gpu_device_info()
          .cuda_compute_capability()
          .feature_extension(),
      stream_executor::CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
}

TEST(TargetConfigTest, LegacyFallbackReadsDeviceFeatureExtension) {
  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto h100_proto,
                       GetGpuTargetConfig(GpuModel::H100_SXM));
  ASSERT_FALSE(h100_proto.has_target_compute_capability());
  ASSERT_OK_AND_ASSIGN(GpuTargetConfig h100_config,
                       GpuTargetConfig::FromProto(h100_proto));
  EXPECT_EQ(
      h100_config.target_compute_capability,
      stream_executor::TargetGpuComputeCapability(
          stream_executor::TargetCudaComputeCapability::H100Accelerated()));

  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto rtx_proto,
                       GetGpuTargetConfig(GpuModel::RTX6000PRO));
  ASSERT_OK_AND_ASSIGN(GpuTargetConfig rtx_config,
                       GpuTargetConfig::FromProto(rtx_proto));
  EXPECT_EQ(rtx_config.target_compute_capability,
            stream_executor::TargetGpuComputeCapability(
                stream_executor::TargetCudaComputeCapability::Create<12, 0>()));

  // Legacy UNSPECIFIED on SM 9 defaults to accelerated features.
  stream_executor::GpuTargetConfigProto legacy_unspecified;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { cuda_compute_capability { major: 9 minor: 0 } }
      )pb",
      &legacy_unspecified));
  ASSERT_OK_AND_ASSIGN(GpuTargetConfig legacy_config,
                       GpuTargetConfig::FromProto(legacy_unspecified));
  EXPECT_EQ(
      legacy_config.target_compute_capability,
      stream_executor::TargetGpuComputeCapability(
          stream_executor::TargetCudaComputeCapability::H100Accelerated()));
}

TEST(TargetConfigTest, RejectsIncompatibleOrMismatchedTargetComputeCapability) {
  // Cross-major SASS target (sm_80 on sm_100 device) must be rejected.
  stream_executor::GpuTargetConfigProto cross_major;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { cuda_compute_capability { major: 10 minor: 0 } }
        target_compute_capability {
          cuda_compute_capability { major: 8 minor: 0 feature_extension: NONE }
        }
      )pb",
      &cross_major));
  EXPECT_THAT(GpuTargetConfig::FromProto(cross_major),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Accelerated target for a different minor (sm_100a on sm_103 device).
  stream_executor::GpuTargetConfigProto wrong_minor_accel;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { cuda_compute_capability { major: 10 minor: 3 } }
        target_compute_capability {
          cuda_compute_capability {
            major: 10
            minor: 0
            feature_extension: ACCELERATED_FEATURES
          }
        }
      )pb",
      &wrong_minor_accel));
  EXPECT_THAT(GpuTargetConfig::FromProto(wrong_minor_accel),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Vendor mismatch (CUDA target on ROCm device).
  stream_executor::GpuTargetConfigProto vendor_mismatch;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "ROCM"
        gpu_device_info { rocm_compute_capability { gcn_arch_name: "gfx942" } }
        target_compute_capability {
          cuda_compute_capability {
            major: 9
            minor: 0
            feature_extension: ACCELERATED_FEATURES
          }
        }
      )pb",
      &vendor_mismatch));
  EXPECT_THAT(GpuTargetConfig::FromProto(vendor_mismatch),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Target compute capability set without gpu_device_info compute capability.
  stream_executor::GpuTargetConfigProto unset_device;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        target_compute_capability {
          cuda_compute_capability {
            major: 9
            minor: 0
            feature_extension: ACCELERATED_FEATURES
          }
        }
      )pb",
      &unset_device));
  EXPECT_THAT(GpuTargetConfig::FromProto(unset_device),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::gpu
