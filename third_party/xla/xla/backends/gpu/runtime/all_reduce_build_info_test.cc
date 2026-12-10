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
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/all_reduce.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu/all_reduce_kernel.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/lib/gtl/int_type.h"
#include "xla/tsl/platform/test.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::stream_executor::gpu::AllReduceStrategy;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;

TSL_LIB_GTL_DEFINE_INT_TYPE(MultimemEnabled, bool);

// Number of devices per host in the test topology. Large enough for all replica
// groups used in these tests to be local, including groups that exceed the
// maximum number of ranks supported by the all-reduce kernel.
constexpr int32_t kNumDevicesPerHost = 2 * se::gpu::kMaxNumAllReduceInputPtrs;

// Returns a replica group containing replicas [0, num_replicas).
std::vector<int32_t> IotaReplicaGroup(int64_t num_replicas) {
  std::vector<int32_t> replica_group(num_replicas);
  absl::c_iota(replica_group, 0);
  return replica_group;
}

class BuildAllReduceInfoTest : public HloHardwareIndependentTestBase {
 protected:
  // Helper to reduce boilerplate while keeping tests independent. Supports
  // multiple (possibly non-uniform) replica groups.
  absl::StatusOr<AllReduceInfo> BuildInfoWithGroups(
      MultimemEnabled multimem_enabled, PrimitiveType element_type,
      std::vector<int64_t> shape, HloOpcode hlo_opcode,
      std::vector<std::vector<int64_t>> replica_groups,
      absl::string_view backend_config = "") {
    constexpr absl::string_view kModuleStr = R"(
    HloModule test
     apply_op {
       x = %1$s[] parameter(0)
       y = %1$s[] parameter(1)
       ROOT apply_op = %1$s[] %3$s(x, y)
     }
     ENTRY test_computation {
       param_0 = %1$s[%2$s] parameter(0)
       ROOT all-reduce = %1$s[%2$s] all-reduce(param_0), to_apply=apply_op,
           replica_groups={%4$s}%5$s
     }
    )";
    se::DeviceDescription device_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
    stream_executor::GpuTargetConfigProto target_config_proto;
    *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
    target_config_proto.mutable_gpu_device_info()
        ->mutable_device_interconnect_info()
        ->set_active_links(18);
    target_config_proto.set_platform_name("CUDA");
    ABSL_ASSIGN_OR_RETURN(gpu::GpuTargetConfig target_config,
                     gpu::GpuTargetConfig::FromProto(target_config_proto));
    GpuTopology gpu_topology("platform_version", /*num_partitions=*/1,
                             /*num_hosts_per_partition=*/1,
                             /*num_devices_per_host=*/kNumDevicesPerHost,
                             target_config);
    int64_t num_replicas = 0;
    std::vector<std::string> group_strs;
    group_strs.reserve(replica_groups.size());
    for (const std::vector<int64_t>& group : replica_groups) {
      num_replicas += group.size();
      group_strs.push_back(absl::StrFormat("{%s}", absl::StrJoin(group, ",")));
    }
    const std::string module_str = absl::StrFormat(
        kModuleStr, primitive_util::LowercasePrimitiveTypeName(element_type),
        absl::StrJoin(shape, ","), HloOpcodeString(hlo_opcode),
        absl::StrJoin(group_strs, ","), backend_config);

    SCOPED_TRACE(testing::Message() << "module_str: " << module_str);

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(
                         module_str, num_replicas == 0 ? 1 : num_replicas));
    const HloInstruction* hlo_instr =
        HloHardwareIndependentTestBase::FindInstruction(module.get(),
                                                        HloOpcode::kAllReduce);
    return BuildAllReduceInfo(multimem_enabled.value(), gpu_topology,
                              Cast<HloAllReduceInstruction>(hlo_instr),
                              /*device_assignment=*/nullptr);
  }

  // Single-group convenience wrapper.
  absl::StatusOr<AllReduceInfo> BuildInfo(
      MultimemEnabled multimem_enabled, PrimitiveType element_type,
      std::vector<int64_t> shape, HloOpcode hlo_opcode,
      std::vector<int32_t> replica_groups,
      absl::string_view backend_config = "") {
    std::vector<std::vector<int64_t>> groups;
    if (!replica_groups.empty()) {
      groups.emplace_back(replica_groups.begin(), replica_groups.end());
    }
    return BuildInfoWithGroups(multimem_enabled, element_type, std::move(shape),
                               hlo_opcode, std::move(groups), backend_config);
  }
};

TEST_F(BuildAllReduceInfoTest, ReturnsOneShotStrategyForSmallS32) {
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), S32, {1024, 8},
                        HloOpcode::kMaximum, {0, 1}),
              IsOkAndHolds(AllOf(
                  Field(&AllReduceInfo::reduction_kind, ReductionKind::MAX),
                  Field(&AllReduceInfo::all_reduce_strategy,
                        AllReduceStrategy::kOneShot))));
}

TEST_F(BuildAllReduceInfoTest, ReturnsTwoShotStrategyForLargerF32) {
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {1024, 1024},
                        HloOpcode::kAdd, {0, 1}),
              IsOkAndHolds(AllOf(
                  Field(&AllReduceInfo::reduction_kind, ReductionKind::SUM),
                  Field(&AllReduceInfo::all_reduce_strategy,
                        AllReduceStrategy::kTwoShot))));
}

TEST_F(BuildAllReduceInfoTest, StrategyDependsOnReadSizeBytes) {
  // 512 KiB input (128K F32 elements) on 8 devices:
  // read_size_bytes = 4 MiB <= 4 MiB -> kOneShot.
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {128, 1024},
                        HloOpcode::kAdd, {0, 1, 2, 3, 4, 5, 6, 7}),
              IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                                 AllReduceStrategy::kOneShot)));
  // 1 MiB input (256K F32 elements):
  // - On 2 devices: read_size_bytes = 2 MiB <= 4 MiB -> kOneShot.
  // - On 8 devices: read_size_bytes = 8 MiB > 4 MiB -> kTwoShot.
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {256, 1024},
                        HloOpcode::kAdd, {0, 1}),
              IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                                 AllReduceStrategy::kOneShot)));
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {256, 1024},
                        HloOpcode::kAdd, {0, 1, 2, 3, 4, 5, 6, 7}),
              IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                                 AllReduceStrategy::kTwoShot)));
}

TEST_F(BuildAllReduceInfoTest, BackendConfigStrategyOverridesHeuristic) {
  // 512 KB F32 on 8 devices is two-shot by the size heuristic.
  EXPECT_THAT(
      BuildInfo(
          MultimemEnabled(false), F32, {128, 1024}, HloOpcode::kAdd,
          {0, 1, 2, 3, 4, 5, 6, 7},
          R"(, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_ONE_SHOT"}})"),
      IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                         AllReduceStrategy::kOneShot)));
  // 4 KB S32 on 2 devices is one-shot by the size heuristic.
  EXPECT_THAT(
      BuildInfo(
          MultimemEnabled(false), S32, {1024}, HloOpcode::kAdd, {0, 1},
          R"(, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}})"),
      IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                         AllReduceStrategy::kTwoShot)));
}

TEST_F(BuildAllReduceInfoTest, ReturnsMultimemStrategy) {
  EXPECT_THAT(
      BuildInfo(MultimemEnabled(true), F32, {1024}, HloOpcode::kAdd, {0, 1}),
      IsOkAndHolds(
          AllOf(Field(&AllReduceInfo::reduction_kind, ReductionKind::SUM),
                Field(&AllReduceInfo::all_reduce_strategy,
                      AllReduceStrategy::kMultimem))));
}

TEST_F(BuildAllReduceInfoTest, FailsForSingleDevicePerReplicaGroup) {
  EXPECT_THAT(
      BuildInfo(MultimemEnabled(false), F32, {1024}, HloOpcode::kAdd, {0}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Degenerate collectives with a single device")));
}

TEST_F(BuildAllReduceInfoTest, FailsForNonPowerOfTwoDevices) {
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {1024}, HloOpcode::kAdd,
                        {0, 1, 2}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("only supported for power of 2")));
}

TEST_F(BuildAllReduceInfoTest, SupportsMaxNumDevices) {
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {1024}, HloOpcode::kAdd,
                        IotaReplicaGroup(se::gpu::kMaxNumAllReduceInputPtrs)),
              IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                                 AllReduceStrategy::kOneShot)));
}

TEST_F(BuildAllReduceInfoTest, FailsForTooManyDevices) {
  EXPECT_THAT(
      BuildInfo(MultimemEnabled(false), F32, {1024}, HloOpcode::kAdd,
                IotaReplicaGroup(2 * se::gpu::kMaxNumAllReduceInputPtrs)),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr(absl::StrCat("does not support more than ",
                                      se::gpu::kMaxNumAllReduceInputPtrs,
                                      " ranks"))));
}

TEST_F(BuildAllReduceInfoTest, FailsForUnsupportedTypeCombination) {
  EXPECT_THAT(
      BuildInfo(MultimemEnabled(false), PRED, {1024}, HloOpcode::kAdd, {0, 1}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("combination is not supported")));
}

TEST_F(BuildAllReduceInfoTest, FailsForLargeInputs) {
  EXPECT_THAT(BuildInfo(MultimemEnabled(false), F32, {8, 1024, 1024},
                        HloOpcode::kAdd, {0, 1}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("only supported for small inputs")));
}

TEST_F(BuildAllReduceInfoTest, FailsIfReplicaGroupsEmpty) {
  EXPECT_THAT(
      BuildInfo(MultimemEnabled(false), F32, {1024}, HloOpcode::kAdd, {}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("Replica groups must be explicitly provided")));
}

TEST_F(BuildAllReduceInfoTest, FailsForNonUniformReplicaGroups) {
  EXPECT_THAT(BuildInfoWithGroups(MultimemEnabled(false), F32, {1024},
                                  HloOpcode::kAdd, {{0, 1}, {2, 3, 4, 5}}),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("all replica groups to have the same size")));
}

TEST_F(BuildAllReduceInfoTest, SupportsUniformMultiGroup) {
  EXPECT_THAT(BuildInfoWithGroups(MultimemEnabled(false), F32, {1024},
                                  HloOpcode::kAdd, {{0, 1}, {2, 3}}),
              IsOkAndHolds(Field(&AllReduceInfo::all_reduce_strategy,
                                 AllReduceStrategy::kOneShot)));
}

TEST_F(BuildAllReduceInfoTest, CreateAllReduceKernelSpecScratchSizes) {
  ASSERT_OK_AND_ASSIGN(GpuTopology topology,
                       GetGpuTopologyForPlatform("nvidia_h100", 1, 1, 8));
  auto create_spec = [&](absl::string_view type, absl::string_view shape,
                         absl::string_view backend_config =
                             "") -> absl::StatusOr<CollectiveKernelSpec> {
    constexpr absl::string_view kModuleStr = R"(
    HloModule test
    apply_op {
      x = %1$s[] parameter(0)
      y = %1$s[] parameter(1)
      ROOT apply_op = %1$s[] add(x, y)
    }
    ENTRY test_computation {
      param_0 = %1$s[%2$s] parameter(0)
      ROOT all-reduce = %1$s[%2$s] all-reduce(param_0), to_apply=apply_op,
          replica_groups={{0,1,2,3,4,5,6,7}}%3$s
    })";
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(
            absl::StrFormat(kModuleStr, type, shape, backend_config), 8));
    const auto* ar = Cast<HloAllReduceInstruction>(
        FindInstruction(module.get(), HloOpcode::kAllReduce));
    return CreateAllReduceKernelSpec(topology, ar, LaunchDimensions(64, 512),
                                     SymmetricMemoryType::kLoadStoreAccessible,
                                     /*device_assignment=*/nullptr);
  };
  auto has_remote_buffer = [](int64_t size_bytes, uint32_t sync_increment) {
    return IsOkAndHolds(AllOf(
        Field(&CollectiveKernelSpec::codegen_config,
              Field(&CollectiveCodegenConfig::sync_count_increment,
                    sync_increment)),
        Field(
            &CollectiveKernelSpec::scratch_buffers,
            ElementsAre(
                // 8 ranks + 1 per-block epoch slot, across 64 blocks.
                Field(&ScratchBufferSpec::size_bytes, 9 * 64 * sizeof(int32_t)),
                AllOf(
                    Field(&ScratchBufferSpec::size_bytes, size_bytes),
                    Field(&ScratchBufferSpec::should_double_buffer, true))))));
  };
  // One-shot (unaligned): 4 B F32 across 8 devices -> 8 aligned 256 B slots.
  EXPECT_THAT(create_spec("f32", "1"),
              has_remote_buffer(8 * kXlaAllocatedBufferAlignBytes, 1));
  // One-shot: 256 KiB BF16 across 8 devices -> 8 aligned slots = 2 MiB.
  EXPECT_THAT(create_spec("bf16", "131072"),
              has_remote_buffer(2 * 1024 * 1024, 1));
  // One-shot: 512 KiB F32 across 8 devices -> 8 aligned slots = 4 MiB.
  EXPECT_THAT(create_spec("f32", "131072"),
              has_remote_buffer(4 * 1024 * 1024, 1));
  // Two-shot: 1 MiB F32 across 8 devices -> 1 aligned slot = 1 MiB.
  EXPECT_THAT(create_spec("f32", "262144"), has_remote_buffer(1024 * 1024, 2));
  // Explicit backend_config strategy overrides size heuristic.
  EXPECT_THAT(
      create_spec(
          "f32", "262144",
          R"(, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_ONE_SHOT"}})"),
      has_remote_buffer(8 * 1024 * 1024, 1));
  EXPECT_THAT(
      create_spec(
          "bf16", "131072",
          R"(, backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}})"),
      has_remote_buffer(256 * 1024, 2));
}

TEST(GetAllReduceStrategyTest, FallsBackToTwoShotWhenOneShotScratchIsTooLarge) {
  // 1-byte inputs stay far below the one-shot read limit, but one-shot needs
  // one 256 B aligned slot per rank, double buffered: 2^18 ranks need exactly
  // 128 MiB (allowed), 2^19 ranks need 256 MiB (too large).
  EXPECT_EQ(GetAllReduceStrategy(/*input_size_bytes=*/1,
                                 /*world_size=*/1 << 18,
                                 /*is_multimem_enabled=*/false),
            AllReduceStrategy::kOneShot);
  EXPECT_EQ(GetAllReduceStrategy(/*input_size_bytes=*/1,
                                 /*world_size=*/1 << 19,
                                 /*is_multimem_enabled=*/false),
            AllReduceStrategy::kTwoShot);
}

}  // namespace
}  // namespace xla::gpu
