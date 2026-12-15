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

#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Ne;

TEST(CpuTopologyDescriptionTest, ToProto) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {{0, 0}, {0, 1}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"+avx2");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));

  TF_ASSERT_OK_AND_ASSIGN(PjRtTopologyDescriptionProto proto,
                          topology.ToProto());

  EXPECT_EQ(proto.platform_id(), xla::CpuId());
  EXPECT_EQ(proto.platform_name(), "cpu");
  EXPECT_EQ(proto.platform_version(), "1.0");

  CpuTopologyProto cpu_topology_proto;
  ASSERT_TRUE(proto.platform_specific_topology().UnpackTo(&cpu_topology_proto));

  for (int i = 0; i < cpu_devices.size(); ++i) {
    const auto& cpu_device = cpu_devices[i];
    EXPECT_EQ(cpu_device.process_id,
              cpu_topology_proto.cpu_devices(i).process_index());
    EXPECT_EQ(cpu_device.local_device_id,
              cpu_topology_proto.cpu_devices(i).local_hardware_id());
  }

  auto target_machine_options_proto =
      cpu_topology_proto.target_machine_options();
  EXPECT_EQ(target_machine_options_proto.triple(), "triple");
  EXPECT_EQ(target_machine_options_proto.cpu(), "cpu");
  EXPECT_EQ(target_machine_options_proto.features(), "+avx2");
}

TEST(CpuTopologyDescriptionTest, FromProto) {
  PjRtTopologyDescriptionProto proto;
  proto.set_platform_id(xla::CpuId());
  proto.set_platform_name("cpu");
  proto.set_platform_version("2.0");

  CpuTopologyProto cpu_topology_proto;
  auto* device1 = cpu_topology_proto.add_cpu_devices();
  device1->set_process_index(0);
  device1->set_local_hardware_id(0);
  auto* device2 = cpu_topology_proto.add_cpu_devices();
  device2->set_process_index(1);
  device2->set_local_hardware_id(1);

  auto* target_machine_options_proto =
      cpu_topology_proto.mutable_target_machine_options();
  target_machine_options_proto->set_triple("triple");
  target_machine_options_proto->set_cpu("cpu");
  target_machine_options_proto->set_features("+featureA,+featureB");

  proto.mutable_platform_specific_topology()->PackFrom(cpu_topology_proto);

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtTopologyDescription> topology_desc,
      CpuTopologyDescription::FromProto(proto));

  CpuTopologyDescription* cpu_topology =
      dynamic_cast<CpuTopologyDescription*>(topology_desc.get());
  ASSERT_NE(cpu_topology, nullptr);

  EXPECT_EQ(cpu_topology->platform_id(), xla::CpuId());
  EXPECT_EQ(cpu_topology->platform_name(), "cpu");
  EXPECT_EQ(cpu_topology->platform_version(), "2.0");

  const auto& devices = cpu_topology->cpu_topology().devices();
  ASSERT_EQ(devices.size(), 2);
  EXPECT_EQ(devices[0].process_id, 0);
  EXPECT_EQ(devices[0].local_device_id, 0);
  EXPECT_EQ(devices[1].process_id, 1);
  EXPECT_EQ(devices[1].local_device_id, 1);

  EXPECT_EQ(cpu_topology->cpu_topology().target_machine_options().triple(),
            "triple");
  EXPECT_EQ(cpu_topology->cpu_topology().target_machine_options().cpu(), "cpu");
  EXPECT_THAT(
      cpu_topology->cpu_topology().target_machine_options().enabled_features(),
      ElementsAre("featureA", "featureB"));
}

TEST(CpuTopologyDescriptionTest,
     ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {{0, 0}, {0, 1}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"+avx2");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));
  TF_ASSERT_OK_AND_ASSIGN(
      auto device_core,
      topology.ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType(
          GlobalDeviceId(1)));
  auto [device_coords, core_id] = std::move(device_core);
  ASSERT_EQ(device_coords, (PjRtDeviceDimensions{0, 0, 1}));
  ASSERT_EQ(core_id, 0);
}

TEST(CpuTopologyDescriptionTest, KindIdToKind) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {{0, 0}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));

  TF_ASSERT_OK_AND_ASSIGN(
      absl::string_view pinned_host_kind,
      topology.KindIdToKind(PinnedHostMemorySpace::kKindId));
  EXPECT_EQ(pinned_host_kind, "pinned_host");

  TF_ASSERT_OK_AND_ASSIGN(absl::string_view device_kind,
                          topology.KindIdToKind(CpuDeviceMemorySpace::kKindId));
  EXPECT_EQ(device_kind, "device");

  TF_ASSERT_OK_AND_ASSIGN(absl::string_view swap_kind,
                          topology.KindIdToKind(SwapMemorySpace::kKindId));
  EXPECT_EQ(swap_kind, "swap");

  EXPECT_TRUE(topology.IsMemorySpaceOnCpu(CpuDeviceMemorySpace::kKindId));
  EXPECT_TRUE(topology.IsMemorySpaceOnCpu(PinnedHostMemorySpace::kKindId));
  EXPECT_TRUE(topology.IsMemorySpaceOnCpu(UnpinnedHostMemorySpace::kKindId));
  EXPECT_FALSE(topology.IsMemorySpaceOnCpu(SwapMemorySpace::kKindId));

  EXPECT_FALSE(topology.KindIdToKind(-1).ok());
}

TEST(CpuTopologyDescriptionTest, MemorySpaceKindIds) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {{0, 0}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));

  EXPECT_THAT(
      topology.GetMemorySpaceKindIds(),
      ElementsAre(CpuDeviceMemorySpace::kKindId, PinnedHostMemorySpace::kKindId,
                  UnpinnedHostMemorySpace::kKindId));
  EXPECT_EQ(topology.GetDefaultMemorySpaceKindId(),
            CpuDeviceMemorySpace::kKindId);

  CpuTopologyDescription swap_topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options),
      /*enable_swap_memory_space=*/true);
  EXPECT_THAT(
      swap_topology.GetMemorySpaceKindIds(),
      ElementsAre(CpuDeviceMemorySpace::kKindId, PinnedHostMemorySpace::kKindId,
                  UnpinnedHostMemorySpace::kKindId, SwapMemorySpace::kKindId));
  EXPECT_NE(topology, swap_topology);
}

TEST(CpuTopologyDescriptionTest, ProcessIdAndIndexOnProcess) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {
      {0, 0}, {0, 1}, {1, 0}, {1, 1}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));

  TF_ASSERT_OK_AND_ASSIGN(
      auto process_and_index,
      topology.ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
          GlobalDeviceId(2)));
  EXPECT_EQ(process_and_index.first, ProcessId(1));
  EXPECT_EQ(process_and_index.second, 0);

  EXPECT_FALSE(topology
                   .ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
                       GlobalDeviceId(10))
                   .ok());
}

TEST(CpuTopologyDescriptionTest, GetDefaultLayout) {
  std::vector<CpuTopology::CpuDevice> cpu_devices = {{0, 0}};
  xla::cpu::TargetMachineOptions target_machine_options(
      /*triple=*/"triple", /*cpu=*/"cpu", /*features=*/"");
  CpuTopologyDescription topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology(cpu_devices, target_machine_options));

  for (PrimitiveType element_type : {S4, S32}) {
    const Shape shape = ShapeUtil::MakeShape(element_type, {2, 3});
    ASSERT_OK_AND_ASSIGN(
        Layout default_layout,
        topology.GetDefaultLayout(shape.element_type(), shape.dimensions()));
    ASSERT_OK_AND_ASSIGN(
        Shape canonical_shape,
        topology.MakeCanonicalShapeForMemorySpace(CpuDeviceMemorySpace::kKindId,
                                                  shape, /*layout=*/nullptr));
    EXPECT_EQ(default_layout, canonical_shape.layout());

    Layout untiled_layout = LayoutUtil::MakeDescendingLayout(2);
    ASSERT_OK_AND_ASSIGN(
        Shape canonical_from_untiled,
        topology.MakeCanonicalShapeForMemorySpace(CpuDeviceMemorySpace::kKindId,
                                                  shape, &untiled_layout));
    EXPECT_EQ(default_layout, canonical_from_untiled.layout());
  }

  const Shape s4_shape = ShapeUtil::MakeShape(S4, {2, 3});
  Layout bad_s4_layout = LayoutUtil::MakeDescendingLayout(2);
  bad_s4_layout.set_element_size_in_bits(8);
  EXPECT_FALSE(topology
                   .MakeCanonicalShapeForMemorySpace(
                       CpuDeviceMemorySpace::kKindId, s4_shape, &bad_s4_layout)
                   .ok());
}

TEST(CpuTopologyDescriptionTest, FingerprintIgnoresProcessId) {
  xla::cpu::TargetMachineOptions avx2_options(
      /*triple=*/"x86_64-unknown-linux-gnu", /*cpu=*/"skylake",
      /*features=*/"+avx2");
  CpuTopologyDescription topology_p0(
      xla::CpuId(), "cpu", "1.0", CpuTopology({{0, 0}, {0, 1}}, avx2_options));
  CpuTopologyDescription topology_p1(
      xla::CpuId(), "cpu", "1.0", CpuTopology({{1, 0}, {1, 1}}, avx2_options));

  ASSERT_OK_AND_ASSIGN(uint64_t fp_p0, topology_p0.Fingerprint());
  EXPECT_THAT(topology_p1.Fingerprint(), IsOkAndHolds(fp_p0));

  CpuTopologyDescription single_device_topology(
      xla::CpuId(), "cpu", "1.0", CpuTopology({{0, 0}}, avx2_options));
  EXPECT_THAT(single_device_topology.Fingerprint(), IsOkAndHolds(Ne(fp_p0)));

  xla::cpu::TargetMachineOptions avx512_options(
      /*triple=*/"x86_64-unknown-linux-gnu", /*cpu=*/"skylake-avx512",
      /*features=*/"+avx512f");
  CpuTopologyDescription avx512_topology(
      xla::CpuId(), "cpu", "1.0",
      CpuTopology({{0, 0}, {0, 1}}, avx512_options));
  EXPECT_THAT(avx512_topology.Fingerprint(), IsOkAndHolds(Ne(fp_p0)));
}

}  // namespace
}  // namespace xla
