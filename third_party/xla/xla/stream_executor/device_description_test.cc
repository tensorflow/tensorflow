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
#include "xla/stream_executor/device_description.h"

#include <cstdint>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla_data.pb.h"

namespace stream_executor {
namespace {
using ::absl_testing::IsOkAndHolds;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Pointee;

TEST(DeviceDescription, DefaultConstruction) {
  DeviceDescription desc;
  EXPECT_EQ(desc.device_address_bits(), -1);
  EXPECT_EQ(desc.device_memory_size(), -1);
  EXPECT_EQ(desc.clock_rate_ghz(), -1);
  EXPECT_EQ(desc.name(), "<undefined>");
  EXPECT_EQ(desc.platform_version(), "<undefined>");
  constexpr SemanticVersion kZeroVersion = {0, 0, 0};
  EXPECT_EQ(desc.driver_version(), kZeroVersion);
  EXPECT_EQ(desc.runtime_version(), kZeroVersion);
  EXPECT_EQ(desc.pci_bus_id(), "<undefined>");
  EXPECT_EQ(desc.scalar_unit_description(), nullptr);
  EXPECT_EQ(desc.matrix_unit_description(), nullptr);
}

///////////////////////////////////////////////////////////////////////////////
// class RocmComputeCapability tests. To be moved to a separate file once the
// class is refactored out of device_description.h

TEST(RocmComputeCapability, GfxVersion) {
  RocmComputeCapability rcc0;  // default constructed
  auto default_gcn_arch_name = RocmComputeCapability::kInvalidGfx;
  // failure is serious enough to not expect the rest could pass
  ASSERT_EQ(default_gcn_arch_name, rcc0.gfx_version());

  const std::string gfx{"some_string"};
  std::string gcn_arch{gfx};
  ASSERT_EQ(gfx, RocmComputeCapability{gcn_arch}.gfx_version());

  gcn_arch.append(":tail");
  ASSERT_EQ(gfx, RocmComputeCapability{gcn_arch}.gfx_version());

  gcn_arch.append(":even_longer");
  ASSERT_EQ(gfx, RocmComputeCapability{gcn_arch}.gfx_version());
}

TEST(RocmComputeCapability, IsSupportedGfxVersion) {
  ASSERT_FALSE(RocmComputeCapability{"gfx900"}.is_supported_gfx_version());
  ASSERT_FALSE(RocmComputeCapability{"gfx906"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx1201"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx942"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx1250"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx1102"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx1152"}.is_supported_gfx_version());
  ASSERT_TRUE(RocmComputeCapability{"gfx1153"}.is_supported_gfx_version());
  ASSERT_TRUE(
      RocmComputeCapability{"gfx1152:xnack-"}.is_supported_gfx_version());
  ASSERT_TRUE(
      RocmComputeCapability{"gfx1250-strict"}.is_supported_gfx_version());
  ASSERT_FALSE(RocmComputeCapability{"some_string"}.is_supported_gfx_version());
}

TEST(RocmComputeCapability, Accessors) {
  // there's not much point in testing individual trivial implementations as
  // this require to put here the whole knowledge of RocmComputeCapability.
  // This will make maintanance of the class unnecessary more painful.
  // Testing only the most complicated methods, basically IsThisGfxInAnyList().
  EXPECT_TRUE(RocmComputeCapability{"gfx942"}.gfx9_mi300_series());
  EXPECT_FALSE(RocmComputeCapability{"gfx942x"}.gfx9_mi300_series());
  EXPECT_TRUE(RocmComputeCapability{"gfx950"}.gfx9_mi300_series());
  EXPECT_FALSE(RocmComputeCapability{"gfx951"}.gfx9_mi300_series());

  EXPECT_TRUE(RocmComputeCapability{"gfx942"}.gfx9_mi200_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx942x"}.gfx9_mi200_or_later());
  EXPECT_TRUE(RocmComputeCapability{"gfx950"}.gfx9_mi200_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx951"}.gfx9_mi200_or_later());
  EXPECT_TRUE(RocmComputeCapability{"gfx90a"}.gfx9_mi200_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx90x"}.gfx9_mi200_or_later());

  EXPECT_TRUE(RocmComputeCapability{"gfx942"}.gfx9_mi100_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx942x"}.gfx9_mi100_or_later());
  EXPECT_TRUE(RocmComputeCapability{"gfx950"}.gfx9_mi100_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx951"}.gfx9_mi100_or_later());
  EXPECT_TRUE(RocmComputeCapability{"gfx90a"}.gfx9_mi100_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx90x"}.gfx9_mi100_or_later());
  EXPECT_TRUE(RocmComputeCapability{"gfx908"}.gfx9_mi100_or_later());
  EXPECT_FALSE(RocmComputeCapability{"gfx907"}.gfx9_mi100_or_later());

  EXPECT_TRUE(RocmComputeCapability{"gfx11"}.gfx11());
  EXPECT_FALSE(RocmComputeCapability{"gfx10"}.gfx11());
  EXPECT_FALSE(RocmComputeCapability{"gfx12"}.gfx11());
  EXPECT_TRUE(RocmComputeCapability{"gfx1100"}.gfx11());
  EXPECT_TRUE(RocmComputeCapability{"gfx11xx"}.gfx11());
  EXPECT_TRUE(RocmComputeCapability{"gfx11xxblabla"}.gfx11());

  EXPECT_TRUE(RocmComputeCapability{"gfx12"}.gfx12());
  EXPECT_FALSE(RocmComputeCapability{"gfx11"}.gfx12());
  EXPECT_FALSE(RocmComputeCapability{"gfx13"}.gfx12());
  EXPECT_TRUE(RocmComputeCapability{"gfx1200"}.gfx12());
  EXPECT_TRUE(RocmComputeCapability{"gfx12xx"}.gfx12());
  EXPECT_TRUE(RocmComputeCapability{"gfx12xxblabla"}.gfx12());

  EXPECT_TRUE(RocmComputeCapability{"gfx942"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx90a"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1200"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1100"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1103"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1102"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1152"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1153"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1102"}.gfx11_discrete());
  EXPECT_TRUE(RocmComputeCapability{"gfx1152"}.gfx11_apu());
  EXPECT_TRUE(RocmComputeCapability{"gfx1153"}.gfx11_apu());
  EXPECT_FALSE(RocmComputeCapability{"gfx1152"}.gfx11_discrete());

  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_hipblaslt());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_hipblaslt());
  EXPECT_FALSE(RocmComputeCapability{"gfx1250"}.has_nhwc_layout_support());
  EXPECT_FALSE(
      RocmComputeCapability{"gfx1250-strict"}.has_nhwc_layout_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_fast_fp16_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_fast_fp16_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx1250"}.has_mfma_instr_support());
  EXPECT_FALSE(
      RocmComputeCapability{"gfx1250-strict"}.has_mfma_instr_support());
  EXPECT_TRUE(
      RocmComputeCapability{"gfx1250"}.has_packed_fp16_atomics_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}
                  .has_packed_fp16_atomics_support());
  EXPECT_TRUE(
      RocmComputeCapability{"gfx1250"}.has_packed_bf16_atomics_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}
                  .has_packed_bf16_atomics_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_ocp_fp8_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_ocp_fp8_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_mx_type_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_mx_type_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_tdm_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_tdm_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx942"}.has_tdm_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx1201"}.has_tdm_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_cluster_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250-strict"}.has_cluster_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx950"}.has_cluster_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx1201"}.has_cluster_support());
  EXPECT_TRUE(RocmComputeCapability{"gfx1250"}.has_cluster_multicast_support());
  EXPECT_TRUE(
      RocmComputeCapability{"gfx1250:xnack-"}.has_cluster_multicast_support());
  EXPECT_FALSE(
      RocmComputeCapability{"gfx1250-strict"}.has_cluster_multicast_support());
  EXPECT_FALSE(RocmComputeCapability{"gfx950"}.has_cluster_multicast_support());
  EXPECT_EQ(RocmComputeCapability{"gfx1250"}.max_cluster_size(), 16);
  EXPECT_EQ(RocmComputeCapability{"gfx1250-strict"}.max_cluster_size(), 16);
  EXPECT_EQ(RocmComputeCapability{"gfx950"}.max_cluster_size(), 1);

  EXPECT_TRUE(RocmComputeCapability{"gfx942"}.has_peer_visible_atomics());
  EXPECT_TRUE(RocmComputeCapability{"gfx950"}.has_peer_visible_atomics());
  EXPECT_FALSE(RocmComputeCapability{"gfx90a"}.has_peer_visible_atomics());
  EXPECT_FALSE(RocmComputeCapability{"gfx908"}.has_peer_visible_atomics());
  EXPECT_FALSE(RocmComputeCapability{"gfx1201"}.has_peer_visible_atomics());
  EXPECT_FALSE(RocmComputeCapability{"gfx1250"}.has_peer_visible_atomics());
  EXPECT_FALSE(
      RocmComputeCapability{"gfx1250-strict"}.has_peer_visible_atomics());
}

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

TEST(ExecutionUnitDescription, ProtoConversion) {
  ExecutionUnitDescription desc;
  desc.SetRateInfo(xla::F32, ExecutionUnitDescription::RateInfo{128, 1.5f, 2});
  desc.SetRateInfo(xla::F16, ExecutionUnitDescription::RateInfo{256, 1.5f, 4});

  EXPECT_THAT(ExecutionUnitDescription::FromProto(desc.ToProto()),
              IsOkAndHolds(desc));
}

TEST(DeviceDescription, ExecutionUnitDescriptionProtoConversion) {
  DeviceDescription desc;
  ExecutionUnitDescription scalar_unit_desc;
  scalar_unit_desc.SetRateInfo(xla::F32,
                               ExecutionUnitDescription::RateInfo{64, 1.2f, 1});
  desc.set_scalar_unit_description(scalar_unit_desc);

  ExecutionUnitDescription matrix_unit_desc;
  matrix_unit_desc.SetRateInfo(
      xla::F16, ExecutionUnitDescription::RateInfo{128, 1.2f, 8});
  desc.set_matrix_unit_description(matrix_unit_desc);

  ASSERT_OK_AND_ASSIGN(DeviceDescription from_proto,
                       DeviceDescription::FromProto(desc.ToProto()));

  EXPECT_THAT(from_proto.scalar_unit_description(),
              Pointee(Eq(*desc.scalar_unit_description())));
  EXPECT_THAT(from_proto.matrix_unit_description(),
              Pointee(Eq(*desc.matrix_unit_description())));
}

TEST(DeviceDescription, OversizedSharedMemoryPerBlockProtoConversion) {
  DeviceDescription desc;
  desc.set_oversized_shared_memory_per_block(123456);

  ASSERT_OK_AND_ASSIGN(DeviceDescription from_proto,
                       DeviceDescription::FromProto(desc.ToProto()));

  EXPECT_EQ(from_proto.oversized_shared_memory_per_block(),
            desc.oversized_shared_memory_per_block());
}

TEST(DeviceDescription, MemoryBusWidthPresenceAndProtoConversion) {
  for (std::optional<int64_t> width :
       {std::optional<int64_t>(), std::optional<int64_t>(0),
        std::optional<int64_t>(5120)}) {
    DeviceDescription desc;
    desc.set_memory_bus_width(width);
    GpuDeviceInfoProto proto = desc.ToProto();
    EXPECT_EQ(proto.has_memory_bus_width(), width.has_value());
    ASSERT_OK_AND_ASSIGN(DeviceDescription decoded,
                         DeviceDescription::FromProto(proto));
    EXPECT_EQ(decoded.memory_bus_width(), width);
    EXPECT_EQ(decoded, desc);
    EXPECT_EQ(desc.DeviceSpecificFieldsCleared().memory_bus_width(), width);
  }
}

TEST(DeviceDescription, MemoryBusWidthEqualityIsExact) {
  DeviceDescription absent;
  DeviceDescription zero;
  zero.set_memory_bus_width(0);
  DeviceDescription known;
  known.set_memory_bus_width(5120);
  EXPECT_NE(absent, zero);
  EXPECT_NE(absent, known);
  EXPECT_NE(zero, known);
  EXPECT_EQ(known, known);
}

TEST(DeviceDescription, ProtoConversion) {
  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      xla::gpu::GetGpuTargetConfig(xla::gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription device_description,
      DeviceDescription::FromProto(gpu_target_config_proto.gpu_device_info()));
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription from_proto,
      DeviceDescription::FromProto(device_description.ToProto()));
  EXPECT_THAT(from_proto, Eq(device_description));
}

TEST(DeviceDescription, LocalityDomainCountProtoAndEquality) {
  DeviceDescription device_description;
  device_description.set_locality_domain_count(2);
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription from_proto,
      DeviceDescription::FromProto(device_description.ToProto()));
  EXPECT_EQ(from_proto.locality_domain_count(), 2);
  EXPECT_EQ(from_proto, device_description);

  DeviceDescription other = device_description;
  other.set_locality_domain_count(3);
  EXPECT_NE(other, device_description);
  EXPECT_FALSE(other.EqualsTo(device_description,
                              {DeviceDescription::CompareOptions::kPortable}));
}

TEST(DeviceDescription, EqualsToIgnoringVersionNumbers) {
  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      xla::gpu::GetGpuTargetConfig(xla::gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription device_description,
      DeviceDescription::FromProto(gpu_target_config_proto.gpu_device_info()));
  DeviceDescription other = device_description;
  other.set_runtime_version({1, 2, 3});
  other.set_driver_version({4, 5, 6});
  other.set_compile_time_toolkit_version({7, 8, 9});
  other.set_dnn_version({10, 11, 12});
  other.set_cub_version({13, 14, 15});
  EXPECT_FALSE(device_description.EqualsTo(other, {}));
  EXPECT_FALSE(device_description.EqualsTo(
      other, {DeviceDescription::CompareOptions::kPortable}));
  EXPECT_TRUE(device_description.EqualsTo(
      other, {DeviceDescription::CompareOptions::kIgnoreVersionNumbers}));
  EXPECT_NE(device_description, other);
}

TEST(DeviceDescription, EqualsToPortable) {
  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      xla::gpu::GetGpuTargetConfig(xla::gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription device_description,
      DeviceDescription::FromProto(gpu_target_config_proto.gpu_device_info()));
  DeviceDescription other = device_description;
  other.set_pci_bus_id("1234:03:08.0");
  other.set_numa_node(32);
  other.set_device_interconnect_info(DeviceInterconnectInfo{
      /*active_links=*/4, /*cluster_uuid=*/"cluster_uuid",
      /*clique_id=*/"clique_id"});

  EXPECT_FALSE(device_description.EqualsTo(other, {}));

  // The number of active links is not ignored in kPortable.
  EXPECT_FALSE(device_description.EqualsTo(
      other, {DeviceDescription::CompareOptions::kPortable}));
  EXPECT_FALSE(device_description.EqualsTo(
      other, {DeviceDescription::CompareOptions::kIgnoreVersionNumbers}));
  EXPECT_NE(device_description, other);

  other.set_device_interconnect_info(DeviceInterconnectInfo{
      /*active_links=*/18, /*cluster_uuid=*/"cluster_uuid",
      /*clique_id=*/"clique_id"});
  EXPECT_TRUE(device_description.EqualsTo(
      other, {DeviceDescription::CompareOptions::kPortable}));
}

TEST(DeviceInterconnectInfo, ProtoConversion) {
  DeviceInterconnectInfo info;
  info.active_links = 4;
  info.cluster_uuid = "cluster_uuid";
  info.clique_id = "clique_id";

  EXPECT_THAT(DeviceInterconnectInfo::FromProto(info.ToProto()),
              IsOkAndHolds(Eq(info)));
}

TEST(DeviceDescription, DeviceSpecificFieldsCleared) {
  ASSERT_OK_AND_ASSIGN(
      stream_executor::GpuTargetConfigProto gpu_target_config_proto,
      xla::gpu::GetGpuTargetConfig(xla::gpu::GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(
      DeviceDescription device_description,
      DeviceDescription::FromProto(gpu_target_config_proto.gpu_device_info()));
  DeviceDescription cleared = device_description.DeviceSpecificFieldsCleared();
  EXPECT_NE(cleared, device_description);
  EXPECT_TRUE(cleared.EqualsTo(device_description,
                               {DeviceDescription::CompareOptions::kPortable}));
  EXPECT_EQ(cleared.pci_bus_id(), "<undefined>");
  EXPECT_EQ(cleared.numa_node(), -1);
  EXPECT_THAT(cleared.device_interconnect_info().cluster_uuid, IsEmpty());
  EXPECT_THAT(cleared.device_interconnect_info().clique_id, IsEmpty());
}

}  // namespace
}  // namespace stream_executor
