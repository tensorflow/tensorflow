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

#include "xla/tests/aot_compatibility/cpu/cpu_aot_test_lib.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tests/aot_interception_pjrt_client.h"
#include "xla/tsl/platform/test.h"

namespace xla::aot_compatibility {
namespace {

constexpr int kCpuDeviceCount = 4;
constexpr int kProcessId = 0;
constexpr absl::string_view kPinnedTargetTriple = "x86_64-unknown-linux-gnu";
constexpr absl::string_view kPinnedTargetCpu = "haswell";

std::unique_ptr<PjRtClient> CreatePinnedCpuPjRtClient() {
  std::vector<CpuTopology::CpuDevice> devices;
  devices.reserve(kCpuDeviceCount);
  for (int i = 0; i < kCpuDeviceCount; ++i) {
    devices.push_back(CpuTopology::CpuDevice{kProcessId, i});
  }
  CpuTopologyDescription topology(
      CpuPlatformId(), CpuPlatformName(), CpuPlatformVersion(),
      CpuTopology(std::move(devices), cpu::TargetMachineOptions(
                                          kPinnedTargetTriple, kPinnedTargetCpu,
                                          /*features=*/"")));
  CpuClientOptions options;
  options.cpu_device_count = kCpuDeviceCount;
  options.topology = &topology;
  absl::StatusOr<std::unique_ptr<PjRtClient>> client =
      GetXlaPjrtCpuClient(std::move(options));
  CHECK_OK(client.status())
      << "Failed to create pinned x86_64 Haswell CPU PjRt client.";
  return *std::move(client);
}

std::string CpuGoldenTarget(absl::string_view target_base) {
  return absl::StrCat(target_base, "_cpu");
}

// INSTANTIATE_TEST_SUITE_P cannot propagate errors, so crash on them.
std::vector<AotTestParam> ParamsOrDie(
    absl::StatusOr<std::vector<AotTestParam>> params) {
  CHECK_OK(params.status());
  return *std::move(params);
}

}  // namespace

CpuAotCompatibilityTest::CpuAotCompatibilityTest(AotTestParam param)
    : AotCompatibilityTest(std::move(param), CreatePinnedCpuPjRtClient()) {}

std::vector<AotTestParam> CpuBackwardsCompatibilityParams(
    absl::string_view target_base) {
  return ParamsOrDie(GetAotTestParamsForBackwardsCompatibility(
      CpuGoldenTarget(target_base), AOTTestPlatform::kCpu));
}

std::vector<AotTestParam> CpuGoldenFileVerificationParams(
    absl::string_view target_base) {
  return ParamsOrDie(GetAotTestParamsForGoldenFileVerification(
      CpuGoldenTarget(target_base), AOTTestPlatform::kCpu));
}

std::string AotTestParamName(
    const ::testing::TestParamInfo<AotTestParam>& info) {
  return absl::StrCat("v", info.param.version);
}

}  // namespace xla::aot_compatibility
