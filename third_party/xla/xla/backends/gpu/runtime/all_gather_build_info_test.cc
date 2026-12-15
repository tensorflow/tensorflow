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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/all_gather.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::Property;

class BuildAllGatherInfoTest : public HloHardwareIndependentTestBase {
 protected:
  // Builds an all-gather HLO module and invokes BuildAllGatherInfo.
  //
  // `num_elements` is the number of elements in the input operand (per
  // replica). The all-gather is 1-D along dimension 0.
  //
  // `replica_groups` is a flat list of device IDs forming a single replica
  // group. An empty list means replica_groups={} (empty) in the HLO, which
  // will trigger the "replica groups must be provided" error path.
  absl::StatusOr<AllGatherInfo> BuildInfo(PrimitiveType element_type,
                                          std::vector<int64_t> input_dims,
                                          std::vector<int32_t> replica_groups,
                                          int num_partitions = 1,
                                          int active_links = 18) {
    const int num_replicas =
        replica_groups.empty() ? 1 : static_cast<int>(replica_groups.size());
    const std::string element_type_str =
        primitive_util::LowercasePrimitiveTypeName(element_type);
    std::vector<int64_t> output_dims = input_dims;
    output_dims[0] *= num_replicas;
    const std::string input_shape_str = absl::StrJoin(input_dims, ",");
    const std::string output_shape_str = absl::StrJoin(output_dims, ",");
    const std::string replica_groups_str =
        replica_groups.empty()
            ? ""
            : absl::StrFormat("{%s}", absl::StrJoin(replica_groups, ","));

    // The all-gather gathers along dimension 0: output_dim0 = num_replicas *
    // input_dim0.
    constexpr absl::string_view kModuleStr = R"(
    HloModule test
    ENTRY test_computation {
      param_0 = %1$s[%2$s] parameter(0)
      ROOT all-gather = %1$s[%3$s] all-gather(param_0),
          dimensions={0}, replica_groups={%4$s}
    }
    )";
    const std::string module_str =
        absl::StrFormat(kModuleStr, element_type_str, input_shape_str,
                        output_shape_str, replica_groups_str);

    SCOPED_TRACE(testing::Message() << "module_str: " << module_str);

    se::DeviceDescription device_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
    stream_executor::GpuTargetConfigProto target_config_proto;
    *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
    target_config_proto.mutable_gpu_device_info()
        ->mutable_device_interconnect_info()
        ->set_active_links(active_links);
    target_config_proto.set_platform_name("CUDA");
    ABSL_ASSIGN_OR_RETURN(gpu::GpuTargetConfig target_config,
                     gpu::GpuTargetConfig::FromProto(target_config_proto));

    // Each partition is a single host (i.e. a separate NVLink domain) with
    // num_devices_per_host = num_replicas / num_partitions (for single group).
    const int num_devices_per_host =
        num_replicas > 0 ? num_replicas / num_partitions : 1;
    GpuTopology gpu_topology("platform_version", num_partitions,
                             /*num_hosts_per_partition=*/1,
                             /*num_devices_per_host=*/num_devices_per_host,
                             target_config);

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(module_str, num_replicas));

    const HloInstruction* hlo_instr =
        HloHardwareIndependentTestBase::FindInstruction(module.get(),
                                                        HloOpcode::kAllGather);
    return BuildAllGatherInfo(gpu_topology,
                              Cast<HloAllGatherInstruction>(hlo_instr),
                              /*device_assignment=*/nullptr);
  }

  absl::StatusOr<AllGatherInfo> BuildInfo(PrimitiveType element_type,
                                          int64_t num_elements,
                                          std::vector<int32_t> replica_groups,
                                          int num_partitions = 1,
                                          int active_links = 18) {
    return BuildInfo(element_type, std::vector<int64_t>{num_elements},
                     std::move(replica_groups), num_partitions, active_links);
  }
};

TEST_F(BuildAllGatherInfoTest, SucceedsForSupportedF32) {
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 1024))));
}

TEST_F(BuildAllGatherInfoTest, SucceedsForSupportedBF16) {
  EXPECT_THAT(
      BuildInfo(BF16, /*num_elements=*/512, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 1024))));
}

TEST_F(BuildAllGatherInfoTest, SucceedsForFourDevices) {
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0, 1, 2, 3}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 4),
                         Field(&AllGatherInfo::max_output_elements, 2048))));
}

TEST_F(BuildAllGatherInfoTest, FailsForSingleDevicePerReplicaGroup) {
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Degenerate collectives with a single device")));
}

TEST_F(BuildAllGatherInfoTest, FailsForNonPowerOfTwoDevices) {
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0, 1, 2}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("only supported for power of 2")));
}

TEST_F(BuildAllGatherInfoTest, SucceedsForSupportedF8E4M3FN) {
  EXPECT_THAT(
      BuildInfo(F8E4M3FN, /*num_elements=*/512, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 1024))));
}

TEST_F(BuildAllGatherInfoTest, FailsForUnsupportedType) {
  // Sub-byte types such as S4 are not supported by the Triton all-gather
  // kernel.
  EXPECT_THAT(
      BuildInfo(S4, /*num_elements=*/512, /*replica_groups=*/{0, 1}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("is not supported for the all-gather kernel")));
}

TEST_F(BuildAllGatherInfoTest, FailsForNonPowerOfTwoGatherDimSize) {
  EXPECT_THAT(BuildInfo(F32, /*num_elements=*/7, /*replica_groups=*/{0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("per-rank size along the gather dimension to "
                                 "be a power of 2")));
  EXPECT_THAT(BuildInfo(S32, /*input_dims=*/{3, 4}, /*replica_groups=*/{0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("per-rank size along the gather dimension to "
                                 "be a power of 2")));
}

TEST_F(BuildAllGatherInfoTest,
       SucceedsForSubTransactionAndUnalignedNonGatherDim) {
  // s32[2] = 8 bytes (< 16-byte transaction).
  EXPECT_THAT(
      BuildInfo(S32, /*num_elements=*/2, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 4))));
  // s32[2, 7] = 56 bytes (gather dim = 2, non-gather dim = 7).
  EXPECT_THAT(
      BuildInfo(S32, /*input_dims=*/{2, 7}, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 28))));
  // s32[2, 529] = 4,232 bytes (gather dim = 2, non-gather dim = 529).
  EXPECT_THAT(
      BuildInfo(S32, /*input_dims=*/{2, 529}, /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(Field(&AllGatherInfo::num_devices, 2),
                         Field(&AllGatherInfo::max_output_elements, 2116))));
}

TEST_F(BuildAllGatherInfoTest, FailsIfReplicaGroupsEmpty) {
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Replica groups must be explicitly provided")));
}

TEST_F(BuildAllGatherInfoTest, FailsForCrossHostCollective) {
  // 2 replicas split across 2 partitions → not local → should be rejected.
  EXPECT_THAT(BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0, 1},
                        /*num_partitions=*/2),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Cross-host symmetric memory collectives")));
}

TEST_F(BuildAllGatherInfoTest, FailsWithoutNvlink) {
  // Devices with no active NVLink/UALink connections cannot use symmetric
  // memory collectives.
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/512, /*replica_groups=*/{0, 1},
                /*num_partitions=*/1, /*active_links=*/0),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("NVLink/UALink")));
}

TEST_F(BuildAllGatherInfoTest, FailsForLargeOutputs) {
  // 32 * 1024 * 1024 F32 elements * 2 devices = 256 MiB > 128 MiB limit ->
  // unimplemented.
  EXPECT_THAT(BuildInfo(F32, /*num_elements=*/32 * 1024 * 1024,
                        /*replica_groups=*/{0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("only supported for outputs up to 128 MiB")));
  // 2 * (16 * 1024 * 1024 + 1) S32 elements = 128 MiB + 8 B > 128 MiB limit ->
  // unimplemented.
  EXPECT_THAT(BuildInfo(S32, /*input_dims=*/{1, 16 * 1024 * 1024 + 1},
                        /*replica_groups=*/{0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("only supported for outputs up to 128 MiB")));
}

TEST_F(BuildAllGatherInfoTest, SucceedsFor128MBOutput) {
  // 16 * 1024 * 1024 F32 elements * 2 devices = 128 MB == 128 MB limit -> ok.
  EXPECT_THAT(BuildInfo(F32, /*num_elements=*/16 * 1024 * 1024,
                        /*replica_groups=*/{0, 1}),
              IsOkAndHolds(AllOf(
                  Field(&AllGatherInfo::num_devices, 2),
                  Field(&AllGatherInfo::max_output_elements, 32 * 1024 * 1024),
                  Field(&AllGatherInfo::all_gather_strategy,
                        AllGatherStrategy::kTwoShot))));
  // 64 * 1024 * 1024 U8 elements * 2 devices = 128 MB (1,048,576 elements per
  // block == kMaxTensorNumElements) -> ok.
  EXPECT_THAT(BuildInfo(U8, /*num_elements=*/64 * 1024 * 1024,
                        /*replica_groups=*/{0, 1}),
              IsOkAndHolds(AllOf(
                  Field(&AllGatherInfo::num_devices, 2),
                  Field(&AllGatherInfo::max_output_elements, 128 * 1024 * 1024),
                  Field(&AllGatherInfo::all_gather_strategy,
                        AllGatherStrategy::kTwoShot))));
}

TEST_F(BuildAllGatherInfoTest, SucceedsFor32MBOutput) {
  // 4 * 1024 * 1024 F32 elements * 2 devices = 32 MB == 32 MB one-shot limit ->
  // ok.
  EXPECT_THAT(
      BuildInfo(F32, /*num_elements=*/4 * 1024 * 1024,
                /*replica_groups=*/{0, 1}),
      IsOkAndHolds(AllOf(
          Field(&AllGatherInfo::num_devices, 2),
          Field(&AllGatherInfo::max_output_elements, 8 * 1024 * 1024),
          Field(&AllGatherInfo::num_warps, 16),
          Field(&AllGatherInfo::output_tiles, ElementsAre(ElementsAre(65536))),
          Field(&AllGatherInfo::all_gather_strategy,
                AllGatherStrategy::kOneShot))));
}

TEST_F(BuildAllGatherInfoTest, SelectsTwoShotAbove32MB) {
  // 8 * 1024 * 1024 F32 elements * 2 devices = 64 MB > 32 MB -> kTwoShot.
  EXPECT_THAT(BuildInfo(F32, /*num_elements=*/8 * 1024 * 1024,
                        /*replica_groups=*/{0, 1}),
              IsOkAndHolds(Field(&AllGatherInfo::all_gather_strategy,
                                 AllGatherStrategy::kTwoShot)));
}

TEST_F(BuildAllGatherInfoTest, NonLsaTopologyRejectsOutputsAbove32MB) {
  se::DeviceDescription device_info = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  stream_executor::GpuTargetConfigProto target_config_proto;
  *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
  target_config_proto.mutable_gpu_device_info()
      ->mutable_device_interconnect_info()
      ->set_active_links(7);
  target_config_proto.set_platform_name("ROCM");
  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       gpu::GpuTargetConfig::FromProto(target_config_proto));
  GpuTopology gpu_topology("platform_version", /*num_partitions=*/1,
                           /*num_hosts_per_partition=*/1,
                           /*num_devices_per_host=*/2, target_config);

  auto build_rocm_info =
      [&](int64_t num_elements) -> absl::StatusOr<AllGatherInfo> {
    const std::string module_str = absl::StrFormat(
        R"(
    HloModule test
    ENTRY test_computation {
      param_0 = f32[%1$d] parameter(0)
      ROOT all-gather = f32[%2$d] all-gather(param_0),
          dimensions={0}, replica_groups={{0,1}}
    }
    )",
        num_elements, num_elements * 2);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(module_str, 2));
    const HloInstruction* hlo_instr =
        HloHardwareIndependentTestBase::FindInstruction(module.get(),
                                                        HloOpcode::kAllGather);
    return BuildAllGatherInfo(gpu_topology,
                              Cast<HloAllGatherInstruction>(hlo_instr),
                              /*device_assignment=*/nullptr);
  };

  // 4 * 1024 * 1024 F32 elements * 2 devices = 32 MB -> kOneShot.
  EXPECT_THAT(build_rocm_info(4 * 1024 * 1024),
              IsOkAndHolds(Field(&AllGatherInfo::all_gather_strategy,
                                 AllGatherStrategy::kOneShot)));
  // 8 * 1024 * 1024 F32 elements * 2 devices = 64 MiB > 32 MiB ->
  // unimplemented.
  EXPECT_THAT(build_rocm_info(8 * 1024 * 1024),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("only supported up to 32 MiB")));
}

TEST_F(BuildAllGatherInfoTest, FailsWhenPaddedTileExceedsMaxTritonElements) {
  auto expect_exceeded_limit = [](const absl::StatusOr<AllGatherInfo>& result) {
    EXPECT_THAT(result, StatusIs(absl::StatusCode::kUnimplemented,
                                 HasSubstr("1048576-element limit")));
    if (!result.ok()) {
      EXPECT_THAT(result.status().GetSourceLocations(),
                  ElementsAre(Property(&absl::SourceLocation::file_name,
                                       EndsWith("all_gather.cc"))));
    }
  };
  // 8-GPU u8[1,17,5,5,8193] -> u8[8,17,5,5,8193] (26.57 MiB <= 32 MiB):
  // blocks_per_rank = 16, GreedyPowerOfTwoTiles produces [1, 2, 8, 8, 16384]
  // = 2,097,152 > kMaxTensorNumElements (1,048,576).
  expect_exceeded_limit(BuildInfo(U8, /*input_dims=*/{1, 17, 5, 5, 8193},
                                  /*replica_groups=*/{0, 1, 2, 3, 4, 5, 6, 7}));
  // 2-GPU u8[2,129,131073] -> u8[4,129,131073] (64.5 MiB in (32 MiB, 128 MiB]):
  // blocks_per_rank = 64, GreedyPowerOfTwoTiles produces [1, 8, 262144] =
  // 2,097,152 > kMaxTensorNumElements (1,048,576).
  expect_exceeded_limit(BuildInfo(U8, /*input_dims=*/{2, 129, 131073},
                                  /*replica_groups=*/{0, 1}));
  // 8-GPU bf16[1,17,3,131073] -> bf16[8,17,3,131073] (102 MiB <= 128 MiB):
  // blocks_per_rank = 16, GreedyPowerOfTwoTiles produces [1, 2, 4, 262144] =
  // 2,097,152 > kMaxTensorNumElements (1,048,576).
  expect_exceeded_limit(BuildInfo(BF16, /*input_dims=*/{1, 17, 3, 131073},
                                  /*replica_groups=*/{0, 1, 2, 3, 4, 5, 6, 7}));
  // Power-of-two dims u8[1,16,4,4,8192] -> u8[8,16,4,4,8192] (16 MiB) tile to
  // [1, 1, 4, 4, 8192] = 131,072 <= 1,048,576 -> ok.
  EXPECT_THAT(BuildInfo(U8, /*input_dims=*/{1, 16, 4, 4, 8192},
                        /*replica_groups=*/{0, 1, 2, 3, 4, 5, 6, 7}),
              IsOkAndHolds(Field(&AllGatherInfo::all_gather_strategy,
                                 AllGatherStrategy::kOneShot)));
}

TEST_F(BuildAllGatherInfoTest, FailsForZeroElementOperand) {
  // Zero-element non-gather dimension must be rejected cleanly.
  EXPECT_THAT(BuildInfo(F32, /*input_dims=*/{2, 0}, /*replica_groups=*/{0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Zero-element operands")));
}

TEST_F(BuildAllGatherInfoTest, VariadicChecksSizePerOperandAndUsesMaxElements) {
  // Each operand's output is <= 16 MB (16 MB and 8 MB), while the combined
  // output is 24 MB. Since each operand tile is processed sequentially, the
  // byte limit applies per operand and `max_output_elements` is the maximum
  // across operands.
  constexpr absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    param_0 = f32[2097152] parameter(0)
    param_1 = f32[1048576] parameter(1)
    ROOT all-gather = (f32[4194304], f32[2097152]) all-gather(param_0, param_1),
        dimensions={0}, replica_groups={{0,1}}
  }
  )";
  se::DeviceDescription device_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
  stream_executor::GpuTargetConfigProto target_config_proto;
  *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
  target_config_proto.mutable_gpu_device_info()
      ->mutable_device_interconnect_info()
      ->set_active_links(18);
  target_config_proto.set_platform_name("CUDA");
  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       gpu::GpuTargetConfig::FromProto(target_config_proto));
  GpuTopology gpu_topology("platform_version", /*num_partitions=*/1,
                           /*num_hosts_per_partition=*/1,
                           /*num_devices_per_host=*/2, target_config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr, 2));
  const HloInstruction* hlo_instr =
      HloHardwareIndependentTestBase::FindInstruction(module.get(),
                                                      HloOpcode::kAllGather);
  EXPECT_THAT(
      BuildAllGatherInfo(gpu_topology, Cast<HloAllGatherInstruction>(hlo_instr),
                         /*device_assignment=*/nullptr),
      IsOkAndHolds(
          AllOf(Field(&AllGatherInfo::num_devices, 2),
                Field(&AllGatherInfo::max_output_elements, 4 * 1024 * 1024),
                Field(&AllGatherInfo::num_warps, 16),
                Field(&AllGatherInfo::output_tiles,
                      ElementsAre(ElementsAre(32768), ElementsAre(16384))))));
}

TEST_F(BuildAllGatherInfoTest, FailsForMoreThanMaxOperands) {
  std::vector<std::string> params;
  std::vector<std::string> param_names;
  std::vector<std::string> output_shapes;
  for (int i = 0; i <= kAllGatherMaxNumOperands; ++i) {
    params.push_back(absl::StrFormat("param_%d = f32[8] parameter(%d)", i, i));
    param_names.push_back(absl::StrFormat("param_%d", i));
    output_shapes.push_back("f32[16]");
  }
  const std::string module_str = absl::StrFormat(
      R"(
  HloModule test
  ENTRY test_computation {
    %s
    ROOT all-gather = (%s) all-gather(%s),
        dimensions={0}, replica_groups={{0,1}}
  }
  )",
      absl::StrJoin(params, "\n"), absl::StrJoin(output_shapes, ", "),
      absl::StrJoin(param_names, ", "));
  se::DeviceDescription device_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
  stream_executor::GpuTargetConfigProto target_config_proto;
  *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
  target_config_proto.mutable_gpu_device_info()
      ->mutable_device_interconnect_info()
      ->set_active_links(18);
  target_config_proto.set_platform_name("CUDA");
  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       gpu::GpuTargetConfig::FromProto(target_config_proto));
  GpuTopology gpu_topology("platform_version", /*num_partitions=*/1,
                           /*num_hosts_per_partition=*/1,
                           /*num_devices_per_host=*/2, target_config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_str, 2));
  const HloInstruction* hlo_instr =
      HloHardwareIndependentTestBase::FindInstruction(module.get(),
                                                      HloOpcode::kAllGather);
  EXPECT_THAT(
      BuildAllGatherInfo(gpu_topology, Cast<HloAllGatherInstruction>(hlo_instr),
                         /*device_assignment=*/nullptr),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("supports at most 16 operands")));
}

TEST_F(BuildAllGatherInfoTest,
       CreateAllGatherKernelSpecMatchesAllReduceArgumentLayout) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    param_0 = f32[512] parameter(0)
    ROOT all-gather = f32[1024] all-gather(param_0),
        dimensions={0}, replica_groups={{0,1}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr, 2));
  const HloInstruction* instr = HloHardwareIndependentTestBase::FindInstruction(
      module.get(), HloOpcode::kAllGather);
  ASSERT_OK_AND_ASSIGN(
      CollectiveKernelSpec spec,
      CreateAllGatherKernelSpec(instr, LaunchDimensions(4, 128),
                                SymmetricMemoryType::kXlaRendezvous));
  EXPECT_FALSE(spec.codegen_config.copy_input_to_scratch);
  ASSERT_EQ(spec.codegen_config.argument_descriptors.size(), 5);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[0].type,
            KernelArgType::kInputBuffer);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[0].index, 0);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[1].type,
            KernelArgType::kOutputBuffer);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[1].index, 0);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[2].type,
            KernelArgType::kScratchBuffer);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[2].index, 1);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[3].type,
            KernelArgType::kScratchBuffer);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[3].index, 0);
  EXPECT_EQ(spec.codegen_config.argument_descriptors[4].type,
            KernelArgType::kRuntimeRank);
  EXPECT_EQ(spec.codegen_config.sync_count_increment, 1u);
  ASSERT_EQ(spec.scratch_buffers.size(), 2);
  EXPECT_TRUE(spec.scratch_buffers[1].should_double_buffer);
  EXPECT_EQ(spec.scratch_buffers[1].size_bytes, 1024 * sizeof(float));
}

TEST_F(BuildAllGatherInfoTest,
       CreateAllGatherKernelSpecTwoShotUsesSymmetricOutputAndNoDataScratch) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    param_0 = f32[524288] parameter(0)
    ROOT all-gather = f32[1048576] all-gather(param_0),
        dimensions={0}, replica_groups={{0,1}},
        backend_config={"collective_backend_config":{
          "kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"
        }}
  }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr, 2));
  const HloInstruction* instr = HloHardwareIndependentTestBase::FindInstruction(
      module.get(), HloOpcode::kAllGather);
  ASSERT_OK_AND_ASSIGN(
      CollectiveKernelSpec spec,
      CreateAllGatherKernelSpec(instr, LaunchDimensions(64, 512),
                                SymmetricMemoryType::kLoadStoreAccessible));
  EXPECT_FALSE(spec.codegen_config.copy_input_to_scratch);
  EXPECT_EQ(spec.codegen_config.sync_count_increment, 2u);
  EXPECT_THAT(spec.codegen_config.input_buffer_specs,
              ElementsAre(Field(&IoBufferSpec::symmetric_memory_type,
                                SymmetricMemoryType::kNone)));
  EXPECT_THAT(spec.codegen_config.output_buffer_specs,
              ElementsAre(Field(&IoBufferSpec::symmetric_memory_type,
                                SymmetricMemoryType::kLoadStoreAccessible)));
  EXPECT_THAT(
      spec.codegen_config.argument_descriptors,
      ElementsAre(
          Field(&KernelArgDescriptor::type, KernelArgType::kInputBuffer),
          Field(&KernelArgDescriptor::type, KernelArgType::kOutputBuffer),
          AllOf(
              Field(&KernelArgDescriptor::type, KernelArgType::kScratchBuffer),
              Field(&KernelArgDescriptor::index, 0)),
          Field(&KernelArgDescriptor::type, KernelArgType::kRuntimeRank)));
  ASSERT_EQ(spec.scratch_buffers.size(), 1);
  // 2 ranks + 1 per-block epoch slot, across 64 blocks.
  EXPECT_EQ(spec.scratch_buffers[0].size_bytes, 3 * 64 * sizeof(int32_t));

  EXPECT_THAT(CreateAllGatherKernelSpec(instr, LaunchDimensions(64, 512),
                                        SymmetricMemoryType::kXlaRendezvous),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("load/store accessible")));
}

}  // namespace
}  // namespace xla::gpu
