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

#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::IsTrue;
using ::testing::Not;
using ::testing::NotNull;
using ::testing::SizeIs;

class GpuMemorySpaceAssignmentTest : public HloHardwareIndependentTestBase {};

TEST_F(GpuMemorySpaceAssignmentTest, TestDefaultColorAssignment) {
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      ROOT parameter0 = f32[] parameter(0)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  EXPECT_EQ(alias_analysis->buffers().size(), 1);
  EXPECT_EQ(alias_analysis->buffers()[0].values().size(), 1);
  EXPECT_EQ(alias_analysis->buffers()[0].values()[0]->has_color(), true);
  EXPECT_EQ(alias_analysis->buffers()[0].values()[0]->color(),
            (int)MemorySpaceColor::kDefault);
}

struct CollectiveMemorySpaceAssignmentTestParams {
  bool use_nccl_user_buffers;
  bool use_nccl_symmetric_buffers;
};

class GpuCollectiveMemorySpaceAssignmentTest
    : public GpuMemorySpaceAssignmentTest,
      public ::testing::WithParamInterface<
          CollectiveMemorySpaceAssignmentTestParams> {
 public:
  bool UseNcclUserBuffers() const { return GetParam().use_nccl_user_buffers; }
  bool UseNcclSymmetricBuffers() const {
    return GetParam().use_nccl_symmetric_buffers;
  }
};

TEST_P(GpuCollectiveMemorySpaceAssignmentTest,
       TestCollectiveMemorySpaceAssignment) {
  absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    region_0.2 {
      Arg_0.3 = f32[] parameter(0)
      Arg_1.4 = f32[] parameter(1)
      ROOT add.5 = f32[] add(Arg_0.3, Arg_1.4)
    }

    ENTRY main {
      Arg_0.1 = f32[8]{0} parameter(0)
      ROOT all-reduce.6 = f32[8]{0} all-reduce(Arg_0.1), replica_groups={}, to_apply=region_0.2
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();
  debug_options.set_xla_gpu_enable_nccl_user_buffers(UseNcclUserBuffers());
  if (UseNcclSymmetricBuffers()) {
    auto* filter =
        debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLCOLLECTIVES);
  }
  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  const int kExpectedBuffersCount = 5;
  const int kExpectedDefaultBuffersCount = 3;
  EXPECT_EQ(alias_analysis->buffers().size(), kExpectedBuffersCount);

  int expected_number_default_buffers =
      (UseNcclUserBuffers() || UseNcclSymmetricBuffers())
          ? kExpectedDefaultBuffersCount
          : kExpectedBuffersCount;

  // Temporary buffers.
  for (int i = 0; i < expected_number_default_buffers; ++i) {
    EXPECT_EQ(alias_analysis->buffers()[i].values().size(), 1);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->has_color(), true);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->color(),
              (int)MemorySpaceColor::kDefault);
  }

  for (int i = expected_number_default_buffers; i < kExpectedBuffersCount;
       ++i) {
    EXPECT_EQ(alias_analysis->buffers()[i].values().size(), 1);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->has_color(), true);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->color(),
              (int)MemorySpaceColor::kCollective);
  }
}

INSTANTIATE_TEST_SUITE_P(
    GpuCollectiveMemorySpaceAssignmentTestSuiteInstantiation,
    GpuCollectiveMemorySpaceAssignmentTest,
    ::testing::ValuesIn<CollectiveMemorySpaceAssignmentTestParams>(
        {{false, false}, {true, false}, {false, true}, {true, true}}),
    [](const ::testing::TestParamInfo<
        GpuCollectiveMemorySpaceAssignmentTest::ParamType>& info) {
      return absl::StrCat(info.param.use_nccl_user_buffers
                              ? "with_nccl_user_buffers"
                              : "without_nccl_user_buffers",
                          "_",
                          info.param.use_nccl_symmetric_buffers
                              ? "with_nccl_symmetric_buffers"
                              : "without_nccl_symmetric_buffers");
    });

TEST_F(GpuMemorySpaceAssignmentTest,
       TestCollectiveMemorySpaceAssignmentFilters) {
  absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    add_f32 {
      Arg_0 = f32[] parameter(0)
      Arg_1 = f32[] parameter(1)
      ROOT add = f32[] add(Arg_0, Arg_1)
    }

    add_s32 {
      Arg_0 = s32[] parameter(0)
      Arg_1 = s32[] parameter(1)
      ROOT add = s32[] add(Arg_0, Arg_1)
    }

    ENTRY main {
      p_f32_1024 = f32[1024]{0} parameter(0)
      p_s32_1024 = s32[1024]{0} parameter(1)
      p_f32_2048 = f32[2048]{0} parameter(2)

      ar_f32 = f32[1024]{0} all-reduce(p_f32_1024), replica_groups={}, to_apply=add_f32
      ar_s32 = s32[1024]{0} all-reduce(p_s32_1024), replica_groups={}, to_apply=add_s32
      ar_f32_large = f32[2048]{0} all-reduce(p_f32_2048), replica_groups={}, to_apply=add_f32

      ROOT tuple = (f32[1024]{0}, s32[1024]{0}, f32[2048]{0}) tuple(ar_f32, ar_s32, ar_f32_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();

  // Enable symmetric buffers only for AllReduce F32 up to 4096 bytes.
  auto* filter =
      debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
  filter->set_collective(DebugOptions::ALLREDUCE);
  filter->set_max_size_bytes(4096);
  filter->set_op_type(xla::F32);

  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  auto get_color = [&](absl::string_view name) {
    const HloInstruction* instr =
        module->entry_computation()->GetInstructionWithName(name);
    const HloBuffer& buffer = alias_analysis->GetUniqueBufferAt(instr);
    EXPECT_EQ(buffer.values().size(), 1);
    EXPECT_TRUE(buffer.values()[0]->has_color());
    return buffer.values()[0]->color();
  };

  // ar_f32 (F32, 4096 bytes) -> should be colored as Collective
  EXPECT_EQ(get_color("ar_f32"), (int)MemorySpaceColor::kCollective);

  // ar_s32 (S32, 4096 bytes) -> should be colored as Default (wrong type)
  EXPECT_EQ(get_color("ar_s32"), (int)MemorySpaceColor::kDefault);

  // ar_f32_large (F32, 8192 bytes) -> should be colored as Default (too large)
  EXPECT_EQ(get_color("ar_f32_large"), (int)MemorySpaceColor::kDefault);
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TestCollectiveMemorySpaceAssignmentMultipleCollectives) {
  absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    add_f32 {
      Arg_0 = f32[] parameter(0)
      Arg_1 = f32[] parameter(1)
      ROOT add = f32[] add(Arg_0, Arg_1)
    }

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      p_ag = f32[512]{0} parameter(1)
      p1 = f32[2048]{0} parameter(2)

      ar = f32[1024]{0} all-reduce(p0), replica_groups={}, to_apply=add_f32
      ag = f32[1024]{0} all-gather(p_ag), replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true, channel_id=1
      ar_large = f32[2048]{0} all-reduce(p1), replica_groups={}, to_apply=add_f32

      ROOT tuple = (f32[1024]{0}, f32[1024]{0}, f32[2048]{0}) tuple(ar, ag, ar_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();

  // Enable symmetric buffers for ALL collectives F32 up to 4096 bytes.
  auto* filter =
      debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
  filter->set_collective(DebugOptions::ALLCOLLECTIVES);
  filter->set_max_size_bytes(4096);
  filter->set_op_type(xla::F32);

  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  auto get_color = [&](absl::string_view name) {
    const HloInstruction* instr =
        module->entry_computation()->GetInstructionWithName(name);
    const HloBuffer& buffer = alias_analysis->GetUniqueBufferAt(instr);
    EXPECT_EQ(buffer.values().size(), 1);
    EXPECT_TRUE(buffer.values()[0]->has_color());
    return buffer.values()[0]->color();
  };

  // ar (F32, 4096 bytes) -> should be colored as Collective
  EXPECT_EQ(get_color("ar"), (int)MemorySpaceColor::kCollective);

  // ag (F32, 4096 bytes output) -> should be colored as Collective
  EXPECT_EQ(get_color("ag"), (int)MemorySpaceColor::kCollective);

  // ar_large (F32, 8192 bytes) -> should be colored as Default (too large)
  EXPECT_EQ(get_color("ar_large"), (int)MemorySpaceColor::kDefault);
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TestCollectiveMemorySpaceAssignmentSeveralFilters) {
  absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    add_f32 {
      Arg_0 = f32[] parameter(0)
      Arg_1 = f32[] parameter(1)
      ROOT add = f32[] add(Arg_0, Arg_1)
    }

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      p1 = s32[1024]{0} parameter(1)

      ar = f32[1024]{0} all-reduce(p0), replica_groups={}, to_apply=add_f32
      ag = s32[2048]{0} all-gather(p1), replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true, channel_id=1

      ROOT tuple = (f32[1024]{0}, s32[2048]{0}) tuple(ar, ag)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();

  // Filter 1: AllReduce F32
  {
    auto* filter =
        debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_op_type(xla::F32);
  }
  // Filter 2: AllGather S32
  {
    auto* filter =
        debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLGATHER);
    filter->set_op_type(xla::S32);
  }

  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  auto get_color = [&](absl::string_view name) {
    const HloInstruction* instr =
        module->entry_computation()->GetInstructionWithName(name);
    const HloBuffer& buffer = alias_analysis->GetUniqueBufferAt(instr);
    EXPECT_EQ(buffer.values().size(), 1);
    EXPECT_TRUE(buffer.values()[0]->has_color());
    return buffer.values()[0]->color();
  };

  EXPECT_EQ(get_color("ar"), (int)MemorySpaceColor::kCollective);
  EXPECT_EQ(get_color("ag"), (int)MemorySpaceColor::kCollective);
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TestCollectiveMemorySpaceAssignmentOverlappingFilters) {
  absl::string_view kHloModule = R"(
    HloModule m

    add_f32 {
      Arg_0 = f32[] parameter(0)
      Arg_1 = f32[] parameter(1)
      ROOT add = f32[] add(Arg_0, Arg_1)
    }

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      p1 = f32[2048]{0} parameter(1)

      ar_small = f32[1024]{0} all-reduce(p0), replica_groups={}, to_apply=add_f32
      ar_large = f32[2048]{0} all-reduce(p1), replica_groups={}, to_apply=add_f32

      ROOT tuple = (f32[1024]{0}, f32[2048]{0}) tuple(ar_small, ar_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();

  // Filter 1: AllReduce F32 up to 4096 bytes
  {
    auto* filter =
        debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_max_size_bytes(4096);
    filter->set_op_type(xla::F32);
  }
  // Filter 2: AllReduce F32 up to 8192 bytes
  {
    auto* filter =
        debug_options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_max_size_bytes(8192);
    filter->set_op_type(xla::F32);
  }

  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  auto get_color = [&](absl::string_view name) {
    const HloInstruction* instr =
        module->entry_computation()->GetInstructionWithName(name);
    const HloBuffer& buffer = alias_analysis->GetUniqueBufferAt(instr);
    EXPECT_EQ(buffer.values().size(), 1);
    EXPECT_TRUE(buffer.values()[0]->has_color());
    return buffer.values()[0]->color();
  };

  EXPECT_EQ(get_color("ar_small"), (int)MemorySpaceColor::kCollective);
  EXPECT_EQ(get_color("ar_large"), (int)MemorySpaceColor::kCollective);
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TestSymmetricalMemoryMosaicMemorySpaceAssignment) {
  // Mosaic requests collective memory for the buffers that have to be
  // symmetric through the `results_memory_spaces` frontend attribute. Here
  // only the first result is symmetric, so the second one must stay in the
  // default memory space.
  constexpr absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      ROOT %custom-call.9 = (f16[8], f16[8]) custom-call(), custom_call_target="mosaic_gpu_v2", frontend_attributes={results_memory_spaces="{0:7}"}
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  const DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  const int kExpectedBuffersCount = 3;
  ASSERT_THAT(alias_analysis->buffers(), SizeIs(kExpectedBuffersCount));

  for (int i = 0; i < kExpectedBuffersCount; ++i) {
    ASSERT_THAT(alias_analysis->buffers()[i].values(), SizeIs(1));
    const HloValue* value = alias_analysis->buffers()[i].values()[0];
    ASSERT_THAT(value, NotNull());
    ASSERT_THAT(value->has_color(), IsTrue());
    // Only the first (non-tuple) result was requested to be symmetric.
    const bool is_symmetric = value->defining_index() == ShapeIndex({0});
    const int expected_color =
        (int)(is_symmetric ? MemorySpaceColor::kCollective
                           : MemorySpaceColor::kDefault);
    ASSERT_THAT(value->color(), Eq(expected_color));
  }
}

TEST(ParseIndexMemorySpacePairsTest, SinglePair) {
  ASSERT_OK_AND_ASSIGN(auto pairs, ParseIndexMemorySpacePairs("{0:7}"));
  ASSERT_EQ(pairs.size(), 1);
  EXPECT_EQ(pairs[0].first, 0);
  EXPECT_EQ(pairs[0].second, MemorySpaceColor::kCollective);
}

TEST(ParseIndexMemorySpacePairsTest, MultiplePairs) {
  ASSERT_OK_AND_ASSIGN(auto pairs, ParseIndexMemorySpacePairs("{0:7,2:2}"));
  ASSERT_EQ(pairs.size(), 2);
  EXPECT_EQ(pairs[0].first, 0);
  EXPECT_EQ(pairs[0].second, MemorySpaceColor::kCollective);
  EXPECT_EQ(pairs[1].first, 2);
  EXPECT_EQ(pairs[1].second, MemorySpaceColor::kTempBuffer);
}

TEST(ParseIndexMemorySpacePairsTest, EmptyBraces) {
  ASSERT_OK_AND_ASSIGN(auto pairs, ParseIndexMemorySpacePairs("{}"));
  EXPECT_TRUE(pairs.empty());
}

TEST(ParseIndexMemorySpacePairsTest, WhitespaceHandling) {
  ASSERT_OK_AND_ASSIGN(auto pairs,
                       ParseIndexMemorySpacePairs("{ 0 : 7 , 2 : 0 }"));
  ASSERT_EQ(pairs.size(), 2);
  EXPECT_EQ(pairs[0].first, 0);
  EXPECT_EQ(pairs[0].second, MemorySpaceColor::kCollective);
  EXPECT_EQ(pairs[1].first, 2);
  EXPECT_EQ(pairs[1].second, MemorySpaceColor::kDefault);
}

TEST(ParseIndexMemorySpacePairsTest, MissingBraces) {
  EXPECT_FALSE(ParseIndexMemorySpacePairs("0:7").ok());
}

TEST(ParseIndexMemorySpacePairsTest, InvalidPairFormat) {
  EXPECT_FALSE(ParseIndexMemorySpacePairs("{0}").ok());
}

TEST(ParseIndexMemorySpacePairsTest, NonIntegerValues) {
  EXPECT_FALSE(ParseIndexMemorySpacePairs("{a:b}").ok());
}

TEST(ParseIndexMemorySpacePairsTest, InvalidMemorySpace) {
  EXPECT_FALSE(ParseIndexMemorySpacePairs("{0:99}").ok());
}

// Helper to find the HloValue color for a given instruction name.
static int FindColorByName(const HloAliasAnalysis& alias_analysis,
                           absl::string_view name,
                           const ShapeIndex& index = {}) {
  for (const auto& buffer : alias_analysis.buffers()) {
    for (const HloValue* value : buffer.values()) {
      if (value->instruction()->name() == name &&
          value->defining_index() == index) {
        return value->color();
      }
    }
  }
  return -1;
}

TEST_F(GpuMemorySpaceAssignmentTest, CustomCallOperandMemorySpace) {
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      p1 = f32[1024]{0} parameter(1)
      ROOT custom-call = f32[1024]{0} custom-call(p0, p1),
        custom_call_target="my_custom_call",
        frontend_attributes={operands_memory_spaces="{0:7}"}
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  // Operand 0 (p0) should be colored with memory space kCollective.
  EXPECT_EQ(FindColorByName(*alias_analysis, "p0"),
            (int)MemorySpaceColor::kCollective);
  // Operand 1 (p1) should remain in default memory space.
  EXPECT_EQ(FindColorByName(*alias_analysis, "p1"),
            (int)MemorySpaceColor::kDefault);
}

TEST_F(GpuMemorySpaceAssignmentTest, CustomCallResultMemorySpace) {
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      ROOT custom-call = f32[1024]{0} custom-call(p0),
        custom_call_target="my_custom_call",
        frontend_attributes={results_memory_spaces="{0:7}"}
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  // The custom call result should be colored with memory space kCollective.
  EXPECT_EQ(FindColorByName(*alias_analysis, "custom-call"),
            (int)MemorySpaceColor::kCollective);
}

TEST_F(GpuMemorySpaceAssignmentTest, CustomCallTupleResultMemorySpace) {
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      custom-call = (f32[1024]{0}, f32[512]{0}) custom-call(p0),
        custom_call_target="my_custom_call",
        frontend_attributes={results_memory_spaces="{0:7,1:7}"}
      ROOT gte = f32[1024]{0} get-tuple-element(custom-call), index=0
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  // Find values defined by the custom call at tuple indices 0 and 1.
  for (const auto& buffer : alias_analysis->buffers()) {
    for (const HloValue* value : buffer.values()) {
      if (value->instruction()->name() != "custom-call") continue;
      const ShapeIndex& idx = value->defining_index();
      if (idx.size() == 1 && (idx[0] == 0 || idx[0] == 1)) {
        EXPECT_EQ(value->color(), (int)MemorySpaceColor::kCollective)
            << "Tuple element " << idx[0] << " should have color kCollective";
      }
    }
  }
}

TEST_F(GpuMemorySpaceAssignmentTest,
       DynamicSliceFusionOperandAndResultMemorySpaces) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m

    fused {
      p0 = f32[1024]{0} parameter(0)
      p1 = f32[1024]{0} parameter(1)
      ROOT call = f32[1024]{0} custom-call(p0, p1),
        custom_call_target="my_custom_call"
    }

    ENTRY main {
      input = f32[1024]{0} parameter(0)
      weights = f32[1024]{0} parameter(1)
      ROOT fusion = f32[1024]{0} fusion(input, weights), kind=kCustom, calls=fused,
        backend_config={"fusion_backend_config":{"kind":"__custom_fusion","custom_fusion_config":{"name":"dynamic_slice_fusion"}}},
        frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:7}"}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  ASSERT_OK(CreateColorer(module->config().debug_options())(
      alias_analysis.get(), ordering));

  EXPECT_EQ(FindColorByName(*alias_analysis, "input"),
            static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(FindColorByName(*alias_analysis, "weights"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "fusion"),
            static_cast<int>(MemorySpaceColor::kCollective));

  HloInstruction* fusion = module->entry_computation()->root_instruction();
  const DebugOptions& options = module->config().debug_options();
  EXPECT_TRUE(RequiresCollectiveInput(HloUse(fusion, 0), options));
  EXPECT_FALSE(RequiresCollectiveInput(HloUse(fusion, 1), options));
  EXPECT_TRUE(RequiresCollectiveOutput(
      alias_analysis->dataflow_analysis().GetUniqueValueAt(fusion, {}),
      options));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       DynamicSliceFusionTupleResultMemorySpaces) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m

    fused {
      ROOT call = (f32[1024]{0}, f32[512]{0}) custom-call(),
        custom_call_target="my_custom_call"
    }

    ENTRY main {
      ROOT fusion = (f32[1024]{0}, f32[512]{0}) fusion(), kind=kCustom, calls=fused,
        backend_config={"fusion_backend_config":{"kind":"__custom_fusion","custom_fusion_config":{"name":"dynamic_slice_fusion"}}},
        frontend_attributes={results_memory_spaces="{1:7}"}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  ASSERT_OK(CreateColorer(module->config().debug_options())(
      alias_analysis.get(), ordering));

  EXPECT_EQ(FindColorByName(*alias_analysis, "fusion"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "fusion", {0}),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "fusion", {1}),
            static_cast<int>(MemorySpaceColor::kCollective));
}

TEST_F(GpuMemorySpaceAssignmentTest, UnrelatedFusionMemorySpacesIgnored) {
  constexpr absl::string_view kFusionConfigs[] = {
      "kind=kLoop",
      "kind=kCustom",
      R"(kind=kCustom, backend_config={"fusion_backend_config":{"kind":"__custom_fusion","custom_fusion_config":{"name":"unrelated_fusion"}}})",
  };
  for (absl::string_view fusion_config : kFusionConfigs) {
    SCOPED_TRACE(fusion_config);
    std::string hlo = absl::StrCat(R"(
      HloModule m

      fused {
        p = f32[1024]{0} parameter(0)
        ROOT neg = f32[1024]{0} negate(p)
      }

      ENTRY main {
        input = f32[1024]{0} parameter(0)
        ROOT fusion = f32[1024]{0} fusion(input), calls=fused,
    )",
                                   fusion_config, R"(,
          frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:7}"}
      }
    )");
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    AliasInfo alias_info;
    ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                         HloAliasAnalysis::Run(module.get(), &alias_info));
    DependencyHloOrdering ordering(module.get());
    ASSERT_OK(CreateColorer(module->config().debug_options())(
        alias_analysis.get(), ordering));

    EXPECT_EQ(FindColorByName(*alias_analysis, "input"),
              static_cast<int>(MemorySpaceColor::kDefault));
    EXPECT_EQ(FindColorByName(*alias_analysis, "fusion"),
              static_cast<int>(MemorySpaceColor::kDefault));

    HloInstruction* fusion = module->entry_computation()->root_instruction();
    const DebugOptions& options = module->config().debug_options();
    EXPECT_FALSE(RequiresCollectiveInput(HloUse(fusion, 0), options));
    EXPECT_FALSE(RequiresCollectiveOutput(
        alias_analysis->dataflow_analysis().GetUniqueValueAt(fusion, {}),
        options));
  }
}

class GpuMosaicCollectiveMemorySpaceAssignmentTest
    : public GpuMemorySpaceAssignmentTest,
      public ::testing::WithParamInterface<bool> {
 public:
  bool IsMosaicWithCollectiveMetadata() const { return GetParam(); }
};

TEST_P(GpuMosaicCollectiveMemorySpaceAssignmentTest,
       MosaicCollectiveMemorySpaceAssignment) {
  const std::string kMosaicModule = absl::StrCat(
      R"(
    HloModule m
    ENTRY main {
      ROOT %custom-call.9 = (f16[8])",
      IsMosaicWithCollectiveMetadata() ? "{0:S(7)}" : "", R"(, f16[8])",
      IsMosaicWithCollectiveMetadata() ? "{0:S(7)}" : "",
      R"() custom-call(), custom_call_target="mosaic_gpu_v2"
    }
  )");

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();
  config.set_debug_options(debug_options);

  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kMosaicModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  EXPECT_EQ(alias_analysis->buffers().size(), 3);

  // First buffer is a tuple-shaped value, so it should not be colored.
  for (int i = 1; i < alias_analysis->buffers().size(); ++i) {
    EXPECT_EQ(alias_analysis->buffers()[i].values().size(), 1);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->has_color(), true);

    int expected_color = static_cast<int>(IsMosaicWithCollectiveMetadata()
                                              ? MemorySpaceColor::kCollective
                                              : MemorySpaceColor::kDefault);
    EXPECT_EQ(alias_analysis->buffers()[i].values()[0]->color(), expected_color)
        << "Buffer " << alias_analysis->buffers()[i].ToString()
        << " should have color " << expected_color;
  }
}

INSTANTIATE_TEST_SUITE_P(
    GpuMosaicCollectiveMemorySpaceAssignmentTestSuiteInstantiation,
    GpuMosaicCollectiveMemorySpaceAssignmentTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<
        GpuMosaicCollectiveMemorySpaceAssignmentTest::ParamType>& info) {
      return info.param ? "mosaic_uses_collective_metadata"
                        : "mosaic_does_not_use_collective_metadata";
    });

TEST_F(GpuMemorySpaceAssignmentTest,
       SymmetricMemoryCollectivesModeColorsInputsAndOutputs) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    async_comp {
      param_0 = f32[512]{0} parameter(0)
      ROOT ag = f32[1024]{0} all-gather(param_0),
        dimensions={0},
        replica_groups={{0,1}},
        backend_config={"collective_backend_config":{
          "collectives_mode":"COLLECTIVES_SYMMETRIC_MEMORY"
        }}
    }

    ENTRY main {
      p0 = f32[512]{0} parameter(0)
      ag_start = ((f32[512]{0}), f32[1024]{0}) async-start(p0),
        calls=async_comp,
        backend_config={"collective_backend_config":{
          "collectives_mode":"COLLECTIVES_SYMMETRIC_MEMORY"
        }}
      ROOT ag_done = f32[1024]{0} async-done(ag_start),
        backend_config={"collective_backend_config":{
          "collectives_mode":"COLLECTIVES_SYMMETRIC_MEMORY"
        }}
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  auto get_color = [&](absl::string_view name) {
    const HloInstruction* instr =
        module->entry_computation()->GetInstructionWithName(name);
    const HloBuffer& buffer = alias_analysis->GetUniqueBufferAt(instr);
    EXPECT_EQ(buffer.values().size(), 1);
    EXPECT_TRUE(buffer.values()[0]->has_color());
    return buffer.values()[0]->color();
  };

  EXPECT_EQ(get_color("p0"), static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(get_color("ag_done"),
            static_cast<int>(MemorySpaceColor::kCollective));

  const HloInstruction* p0 =
      module->entry_computation()->GetInstructionWithName("p0");
  const HloInstruction* ag_done =
      module->entry_computation()->GetInstructionWithName("ag_done");
  const HloValue& p0_val =
      *alias_analysis->GetUniqueBufferAt(p0).values().front();
  const HloValue& ag_done_val =
      *alias_analysis->GetUniqueBufferAt(ag_done).values().front();
  ASSERT_THAT(p0_val.GetUses(), Not(IsEmpty()));
  for (const HloUse& use : p0_val.GetUses()) {
    EXPECT_TRUE(RequiresCollectiveInput(use, config.debug_options()));
  }
  EXPECT_FALSE(RequiresCollectiveOutput(p0_val, config.debug_options()));
  EXPECT_TRUE(RequiresCollectiveOutput(ag_done_val, config.debug_options()));

  // Tuple-shaped pointer containers on ag_start must remain in kDefault.
  const HloInstruction* ag_start =
      module->entry_computation()->GetInstructionWithName("ag_start");
  const HloBuffer& tuple_buffer =
      alias_analysis->GetUniqueBufferAt(ag_start, /*index=*/{});
  const HloValue& tuple_val = *tuple_buffer.values()[0];
  EXPECT_EQ(tuple_val.color(), static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_FALSE(RequiresCollectiveOutput(tuple_val, config.debug_options()));
  ASSERT_THAT(tuple_val.GetUses(), SizeIs(1));
  EXPECT_FALSE(
      RequiresCollectiveInput(tuple_val.GetUses()[0], config.debug_options()));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       OneShotRaggedAllToAllWithNcclColorsOnlyOperand1AndOutput) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    ENTRY main {
      input = f32[16]{0} parameter(0)
      output = f32[16]{0} parameter(1)
      input_offsets = s64[2]{0} parameter(2)
      send_sizes = s64[2]{0} parameter(3)
      output_offsets = s64[2]{0} parameter(4)
      recv_sizes = s64[2]{0} parameter(5)
      ROOT ra2a = f32[16]{0} ragged-all-to-all(
          input, output, input_offsets, send_sizes, output_offsets, recv_sizes),
        replica_groups={{0,1}}
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions debug_options = config.debug_options();
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  config.set_debug_options(debug_options);
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  EXPECT_EQ(FindColorByName(*alias_analysis, "input"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "output"),
            static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(FindColorByName(*alias_analysis, "input_offsets"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "send_sizes"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "output_offsets"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "recv_sizes"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "ra2a"),
            static_cast<int>(MemorySpaceColor::kCollective));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       RequiresCollectiveInputAndOutputDistinguishesColorsAndTuples) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[16]{0} parameter(0)
      p1 = f32[16]{0} parameter(1)
      ROOT cc = (f32[16]{0}, f32[16]{0}) custom-call(p0, p1),
        custom_call_target="my_custom_call",
        frontend_attributes={
          operands_memory_spaces="{0:7,1:2}",
          results_memory_spaces="{0:7,1:2}"
        }
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  const HloInstruction* p0 =
      module->entry_computation()->GetInstructionWithName("p0");
  const HloInstruction* p1 =
      module->entry_computation()->GetInstructionWithName("p1");
  const HloInstruction* cc =
      module->entry_computation()->GetInstructionWithName("cc");

  const HloValue& p0_val =
      *alias_analysis->GetUniqueBufferAt(p0).values().front();
  const HloValue& p1_val =
      *alias_analysis->GetUniqueBufferAt(p1).values().front();
  ASSERT_THAT(p0_val.GetUses(), SizeIs(1));
  ASSERT_THAT(p1_val.GetUses(), SizeIs(1));

  EXPECT_TRUE(
      RequiresCollectiveInput(p0_val.GetUses()[0], config.debug_options()));
  EXPECT_FALSE(
      RequiresCollectiveInput(p1_val.GetUses()[0], config.debug_options()));
  EXPECT_EQ(p0_val.color(), static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(p1_val.color(), static_cast<int>(MemorySpaceColor::kTempBuffer));

  const HloValue& cc_tuple_val =
      *alias_analysis->GetUniqueBufferAt(cc, /*index=*/{}).values().front();
  const HloValue& cc_out0_val =
      *alias_analysis->GetUniqueBufferAt(cc, /*index=*/{0}).values().front();
  const HloValue& cc_out1_val =
      *alias_analysis->GetUniqueBufferAt(cc, /*index=*/{1}).values().front();

  EXPECT_FALSE(RequiresCollectiveOutput(cc_tuple_val, config.debug_options()));
  EXPECT_TRUE(RequiresCollectiveOutput(cc_out0_val, config.debug_options()));
  EXPECT_FALSE(RequiresCollectiveOutput(cc_out1_val, config.debug_options()));
  EXPECT_EQ(cc_tuple_val.color(), static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(cc_out0_val.color(),
            static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(cc_out1_val.color(),
            static_cast<int>(MemorySpaceColor::kTempBuffer));
}

DebugOptions WithCollectiveCommandBuffers(
    DebugOptions debug_options,
    DebugOptions::CommandBufferUpdateMode update_mode) {
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.set_xla_gpu_command_buffer_update_mode(update_mode);
  // The keep-collectives-out-of-outputs flag is left as is (unset by default,
  // which means automatic).
  return debug_options;
}

absl::StatusOr<std::unique_ptr<BufferAssignment>> RunGpuBufferAssignment(
    HloModule* module, const DebugOptions& debug_options) {
  AliasInfo alias_info;
  BufferAssigner::Options opts = CreateBufferAssignerOptions(debug_options);
  opts.allocate_buffers_for_constants = true;
  return BufferAssigner::Run(
      module, std::make_unique<SequentialHloOrdering>(module->schedule()),
      [](const BufferValue& buffer) {
        return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
      },
      &alias_info, [](BufferValue::Color) { return 1; }, std::move(opts));
}

absl::StatusOr<bool> IsInMaybeLiveOutAllocation(
    const BufferAssignment& assignment, const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice slice,
                   assignment.GetUniqueTopLevelSlice(instruction));
  return slice.allocation()->maybe_live_out();
}

TEST_F(GpuMemorySpaceAssignmentTest,
       MustNotLiveOutRequiresCollectiveCommandBuffersAndVaRemapping) {
  DebugOptions debug_options = GetModuleConfigForTest().debug_options();
  // The flag is unset by default, which means automatic.
  EXPECT_FALSE(
      debug_options
          .has_xla_gpu_command_buffer_keep_collectives_out_of_outputs());
  EXPECT_FALSE(CreateMustNotLiveOut(debug_options).has_value());
  EXPECT_FALSE(
      CreateMustNotLiveOut(WithCollectiveCommandBuffers(
                               debug_options, DebugOptions::ALWAYS_UPDATE))
          .has_value());
  EXPECT_TRUE(CreateMustNotLiveOut(WithCollectiveCommandBuffers(
                                       debug_options, DebugOptions::SKIP_TEMP))
                  .has_value());
  EXPECT_TRUE(
      CreateMustNotLiveOut(WithCollectiveCommandBuffers(
                               debug_options, DebugOptions::SKIP_PROFILED))
          .has_value());

  debug_options.set_xla_gpu_command_buffer_update_mode(DebugOptions::SKIP_TEMP);
  EXPECT_FALSE(CreateMustNotLiveOut(debug_options).has_value());
  EXPECT_FALSE(
      CreateBufferAssignerOptions(debug_options).must_not_live_out.has_value());
  EXPECT_TRUE(
      CreateBufferAssignerOptions(
          WithCollectiveCommandBuffers(debug_options, DebugOptions::SKIP_TEMP))
          .must_not_live_out.has_value());

  DebugOptions flag_off =
      WithCollectiveCommandBuffers(debug_options, DebugOptions::SKIP_TEMP);
  flag_off.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(false);
  EXPECT_FALSE(CreateMustNotLiveOut(flag_off).has_value());
  EXPECT_FALSE(
      CreateBufferAssignerOptions(flag_off).must_not_live_out.has_value());
}

TEST_F(GpuMemorySpaceAssignmentTest,
       MustNotLiveOutExplicitFlagAlwaysTakesPriority) {
  const DebugOptions base = GetModuleConfigForTest().debug_options();
  const DebugOptions::CommandBufferUpdateMode kModes[] = {
      DebugOptions::SKIP_TEMP, DebugOptions::SKIP_PROFILED,
      DebugOptions::ALWAYS_UPDATE};
  for (DebugOptions::CommandBufferUpdateMode mode : kModes) {
    for (bool with_collectives : {true, false}) {
      DebugOptions options = WithCollectiveCommandBuffers(base, mode);
      if (!with_collectives) {
        options.clear_xla_gpu_enable_command_buffer();
        options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
      }
      SCOPED_TRACE(absl::StrCat(
          "update_mode=", DebugOptions::CommandBufferUpdateMode_Name(mode),
          " with_collectives=", with_collectives));
      options.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(true);
      EXPECT_TRUE(CreateMustNotLiveOut(options).has_value());
      options.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(false);
      EXPECT_FALSE(CreateMustNotLiveOut(options).has_value());
    }
  }
}

TEST_F(GpuMemorySpaceAssignmentTest,
       CollectiveResultAvoidsOutputAllocationWithVaRemapping) {
  constexpr absl::string_view kHlo = R"(
    HloModule m, replica_count=2, is_scheduled=true

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      ar = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add
      e = f32[1024] exponential(ar)
      ROOT n = f32[1024] negate(e)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  // Test collective-specific isolation without general temp isolation.
  DebugOptions debug_options = module->config().debug_options();
  debug_options.set_xla_gpu_experimental_temp_buffer_mode(
      DebugOptions::TEMPS_MAY_SHARE_OUTPUTS);
  const HloInstruction* ar = FindInstruction(module.get(), "ar");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> always_update,
      RunGpuBufferAssignment(module.get(),
                             WithCollectiveCommandBuffers(
                                 debug_options, DebugOptions::ALWAYS_UPDATE)));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*always_update, ar),
              IsOkAndHolds(true));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> skip_temp,
      RunGpuBufferAssignment(
          module.get(), WithCollectiveCommandBuffers(debug_options,
                                                     DebugOptions::SKIP_TEMP)));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*skip_temp, ar), IsOkAndHolds(false));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*skip_temp,
                                         FindInstruction(module.get(), "n")),
              IsOkAndHolds(true));

  DebugOptions flag_off =
      WithCollectiveCommandBuffers(debug_options, DebugOptions::SKIP_TEMP);
  flag_off.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> skip_temp_flag_off,
                       RunGpuBufferAssignment(module.get(), flag_off));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*skip_temp_flag_off, ar),
              IsOkAndHolds(true));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       CollectiveGroupOperandAvoidsOutputAllocationWithVaRemapping) {
  constexpr absl::string_view kHlo = R"(
    HloModule m, replica_count=2, is_scheduled=true

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    group {
      a = f32[1024] parameter(0)
      b = f32[1024] parameter(1)
      ar0 = f32[1024] all-reduce(a), replica_groups={}, to_apply=add
      ar1 = f32[1024] all-reduce(b), replica_groups={}, to_apply=add
      ROOT t = (f32[1024], f32[1024]) tuple(ar0, ar1)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      e0 = f32[1024] exponential(p0)
      e1 = f32[1024] negate(p0)
      start = ((f32[1024], f32[1024]), (f32[1024], f32[1024])) async-start(e0, e1),
        calls=group, frontend_attributes={_collectives_group=""}
      done = (f32[1024], f32[1024]) async-done(start),
        frontend_attributes={_collectives_group=""}
      g0 = f32[1024] get-tuple-element(done), index=0
      g1 = f32[1024] get-tuple-element(done), index=1
      x0 = f32[1024] exponential(g0)
      x1 = f32[1024] exponential(g1)
      ROOT r = f32[1024] add(x0, x1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  // Test collective-specific isolation without general temp isolation.
  DebugOptions debug_options = module->config().debug_options();
  debug_options.set_xla_gpu_experimental_temp_buffer_mode(
      DebugOptions::TEMPS_MAY_SHARE_OUTPUTS);
  const HloInstruction* e0 = FindInstruction(module.get(), "e0");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> always_update,
      RunGpuBufferAssignment(module.get(),
                             WithCollectiveCommandBuffers(
                                 debug_options, DebugOptions::ALWAYS_UPDATE)));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*always_update, e0),
              IsOkAndHolds(true));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> skip_temp,
      RunGpuBufferAssignment(
          module.get(), WithCollectiveCommandBuffers(debug_options,
                                                     DebugOptions::SKIP_TEMP)));
  for (absl::string_view name : {"e0", "e1", "g0", "g1"}) {
    EXPECT_THAT(IsInMaybeLiveOutAllocation(*skip_temp,
                                           FindInstruction(module.get(), name)),
                IsOkAndHolds(false))
        << name;
  }
}

TEST_F(GpuMemorySpaceAssignmentTest, MustNotLiveOutHonorsCollectivesFilter) {
  constexpr absl::string_view kHlo = R"(
    HloModule m, replica_count=2

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      a = f32[1024] exponential(p0)
      ar = f32[1024] all-reduce(a), replica_groups={}, to_apply=add
      b = f32[1024] negate(p0)
      ag = f32[2048] all-gather(b), replica_groups={}, dimensions={0}
      ROOT t = (f32[1024], f32[2048]) tuple(ar, ag)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  auto matches = [&](const DebugOptions& debug_options,
                     absl::string_view name) {
    std::optional<BufferAssigner::MustNotLiveOut> must_not_live_out =
        CreateMustNotLiveOut(debug_options);
    return must_not_live_out.has_value() &&
           (*must_not_live_out)(*alias_analysis,
                                FindInstruction(module.get(), name), {});
  };

  DebugOptions all_collectives = WithCollectiveCommandBuffers(
      module->config().debug_options(), DebugOptions::SKIP_TEMP);
  EXPECT_TRUE(matches(all_collectives, "a"));
  EXPECT_TRUE(matches(all_collectives, "b"));

  DebugOptions all_reduce_only = all_collectives;
  all_reduce_only.clear_xla_gpu_enable_collectives_command_buffer_filter();
  all_reduce_only.add_xla_gpu_enable_collectives_command_buffer_filter(
      DebugOptions::ALLREDUCE);
  EXPECT_TRUE(matches(all_reduce_only, "a"));
  EXPECT_FALSE(matches(all_reduce_only, "b"));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       MustNotLiveOutMatchesValuesOfRecordedCollectives) {
  constexpr absl::string_view kHlo = R"(
    HloModule m, replica_count=2

    ENTRY main {
      p0 = f32[1024] parameter(0)
      e = f32[1024] exponential(p0)
      cb = f32[1024] collective-broadcast(e), replica_groups={{0,1}}
      tok = token[] after-all()
      recv = (f32[1024], u32[], token[]) recv(tok), channel_id=1,
        frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
      send = (f32[1024], u32[], token[]) send(cb, tok), channel_id=1,
        frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
      recv-done = (f32[1024], token[]) recv-done(recv), channel_id=1,
        frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
      send-done = token[] send-done(send), channel_id=1,
        frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
      r = f32[1024] get-tuple-element(recv-done), index=0
      bc = f32[32,32] bitcast(r)
      n = f32[32,32] negate(bc)
      ROOT out = f32[32,32] exponential(n)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::optional<BufferAssigner::MustNotLiveOut> must_not_live_out =
      CreateMustNotLiveOut(WithCollectiveCommandBuffers(
          module->config().debug_options(), DebugOptions::SKIP_TEMP));
  ASSERT_TRUE(must_not_live_out.has_value());
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  auto matches = [&](absl::string_view name, const ShapeIndex& index = {}) {
    return (*must_not_live_out)(*alias_analysis,
                                FindInstruction(module.get(), name), index);
  };

  EXPECT_TRUE(matches("e"));
  EXPECT_TRUE(matches("cb"));
  EXPECT_TRUE(matches("recv", {0}));
  EXPECT_TRUE(matches("r"));
  EXPECT_TRUE(matches("bc"));
  EXPECT_FALSE(matches("recv", {}));
  EXPECT_FALSE(matches("p0"));
  EXPECT_FALSE(matches("n"));
}

TEST_F(GpuMemorySpaceAssignmentTest, MustNotLiveOutSkipsHostTransfers) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1024] parameter(0)
      e = f32[1024] exponential(p0)
      tok = token[] after-all()
      send = (f32[1024], u32[], token[]) send(e, tok), channel_id=1,
        is_host_transfer=true
      send-done = token[] send-done(send), channel_id=1, is_host_transfer=true
      recv = (f32[1024], u32[], token[]) recv(send-done), channel_id=2,
        is_host_transfer=true
      recv-done = (f32[1024], token[]) recv-done(recv), channel_id=2,
        is_host_transfer=true
      r = f32[1024] get-tuple-element(recv-done), index=0
      ROOT n = f32[1024] negate(r)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::optional<BufferAssigner::MustNotLiveOut> must_not_live_out =
      CreateMustNotLiveOut(WithCollectiveCommandBuffers(
          module->config().debug_options(), DebugOptions::SKIP_TEMP));
  ASSERT_TRUE(must_not_live_out.has_value());
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  auto matches = [&](absl::string_view name, const ShapeIndex& index = {}) {
    return (*must_not_live_out)(*alias_analysis,
                                FindInstruction(module.get(), name), index);
  };

  EXPECT_FALSE(matches("e"));
  EXPECT_FALSE(matches("recv", {0}));
  EXPECT_FALSE(matches("r"));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       CollectiveResultThatIsLiveOutKeepsOutputAllocation) {
  constexpr absl::string_view kHlo = R"(
    HloModule m, replica_count=2, is_scheduled=true

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      e = f32[1024] exponential(p0)
      ROOT ar = f32[1024] all-reduce(e), replica_groups={}, to_apply=add
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  DebugOptions debug_options = WithCollectiveCommandBuffers(
      module->config().debug_options(), DebugOptions::SKIP_TEMP);
  const HloInstruction* ar = FindInstruction(module.get(), "ar");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> assignment,
                       RunGpuBufferAssignment(module.get(), debug_options));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(*assignment, ar), IsOkAndHolds(true));

  std::optional<BufferAssigner::MustNotLiveOut> must_not_live_out =
      CreateMustNotLiveOut(debug_options);
  ASSERT_TRUE(must_not_live_out.has_value());
  EXPECT_FALSE((*must_not_live_out)(assignment->alias_analysis(), ar, {}));
  EXPECT_TRUE((*must_not_live_out)(assignment->alias_analysis(),
                                   FindInstruction(module.get(), "e"), {}));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TwoShotAllGatherFusionColorsOnlyOutputsInCollectiveMemory) {
  constexpr absl::string_view kHloModule = R"(
    HloModule m, replica_count=2

    ag_comp {
      param_0 = f32[524288]{0} parameter(0)
      ROOT ag = f32[1048576]{0} all-gather(param_0),
        dimensions={0},
        replica_groups={{0,1}},
        backend_config={"collective_backend_config":{
          "kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"
        }}
    }

    async_comp {
      param_0 = f32[524288]{0} parameter(0)
      ROOT ag_fusion = f32[1048576]{0} fusion(param_0),
        kind=kCustom, calls=ag_comp,
        backend_config={"fusion_backend_config":{"kind":"__triton_collective"}}
    }

    ENTRY main {
      p0 = f32[524288]{0} parameter(0)
      ag_start = ((f32[524288]{0}), f32[1048576]{0}) async-start(p0),
        calls=async_comp
      ROOT ag_done = f32[1048576]{0} async-done(ag_start)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  BufferAssigner::Colorer colorer = CreateColorer(config.debug_options());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info));
  DependencyHloOrdering ordering(module.get());
  EXPECT_OK(colorer(alias_analysis.get(), ordering));

  HloInstruction* ag_fusion = module->GetComputationWithName("async_comp")
                                  ->GetInstructionWithName("ag_fusion");
  const HloInstruction* ag_done =
      module->entry_computation()->GetInstructionWithName("ag_done");
  const DebugOptions& options = module->config().debug_options();
  EXPECT_FALSE(RequiresCollectiveInput(HloUse(ag_fusion, 0), options));
  EXPECT_TRUE(RequiresCollectiveOutput(
      alias_analysis->dataflow_analysis().GetUniqueValueAt(ag_fusion, {}),
      options));
  EXPECT_EQ(FindColorByName(*alias_analysis, "p0"),
            static_cast<int>(MemorySpaceColor::kDefault));
  EXPECT_EQ(FindColorByName(*alias_analysis, "ag_fusion"),
            static_cast<int>(MemorySpaceColor::kCollective));
  EXPECT_EQ(alias_analysis->GetUniqueBufferAt(ag_done),
            alias_analysis->GetUniqueBufferAt(ag_fusion));
}

TEST_F(GpuMemorySpaceAssignmentTest,
       TempBufferModeDefaultsToIsolateTempsFromNonDonatedOutputs) {
  EXPECT_EQ(GetModuleConfigForTest()
                .debug_options()
                .xla_gpu_experimental_temp_buffer_mode(),
            DebugOptions::ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS);
}

struct TempBufferModeTestParam {
  DebugOptions::TempBufferMode mode;
  bool fresh_temp_shares_output;
  bool donated_temp_shares_output;
};

class TempBufferModeTest
    : public GpuMemorySpaceAssignmentTest,
      public ::testing::WithParamInterface<TempBufferModeTestParam> {};

TEST_P(TempBufferModeTest, FreshAndAliasedModules) {
  constexpr absl::string_view kFreshHlo = R"(
    HloModule fresh, is_scheduled=true

    ENTRY main {
      p0 = f32[1024] parameter(0)
      temp = f32[1024] negate(p0)
      ROOT out = f32[1024] exponential(temp)
    }
  )";
  constexpr absl::string_view kAliasedHlo = R"(
    HloModule aliased, is_scheduled=true,
      input_output_alias={ {}: (0, {}) }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      temp = f32[1024] negate(p0)
      ROOT out = f32[1024] exponential(temp)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> fresh_module,
                       ParseAndReturnVerifiedModule(kFreshHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> aliased_module,
                       ParseAndReturnVerifiedModule(kAliasedHlo));
  DebugOptions options = fresh_module->config().debug_options();
  options.set_xla_gpu_experimental_temp_buffer_mode(GetParam().mode);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> fresh,
                       RunGpuBufferAssignment(fresh_module.get(), options));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(
                  *fresh, FindInstruction(fresh_module.get(), "temp")),
              IsOkAndHolds(GetParam().fresh_temp_shares_output));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> aliased,
                       RunGpuBufferAssignment(aliased_module.get(), options));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(
                  *aliased, FindInstruction(aliased_module.get(), "temp")),
              IsOkAndHolds(GetParam().donated_temp_shares_output));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice p0_slice,
                       aliased->GetUniqueTopLevelSlice(
                           FindInstruction(aliased_module.get(), "p0")));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       aliased->GetUniqueTopLevelSlice(
                           FindInstruction(aliased_module.get(), "out")));
  EXPECT_EQ(out_slice.allocation(), p0_slice.allocation());
  EXPECT_TRUE(out_slice.allocation()->is_parameter_aliased_with_output());
}

TEST_P(TempBufferModeTest, MixedDonatedAndNonDonatedOutputs) {
  constexpr absl::string_view kMixedHlo = R"(
    HloModule mixed, is_scheduled=true,
      input_output_alias={ {0}: (0, {}) }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      temp_donated = f32[1024] negate(p0)
      out_donated = f32[1024] exponential(temp_donated)
      temp_fresh = f32[1024] negate(p1)
      out_fresh = f32[1024] exponential(temp_fresh)
      ROOT root = (f32[1024], f32[1024]) tuple(out_donated, out_fresh)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kMixedHlo));
  DebugOptions options = module->config().debug_options();
  options.set_xla_gpu_experimental_temp_buffer_mode(GetParam().mode);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> assignment,
                       RunGpuBufferAssignment(module.get(), options));
  ASSERT_OK_AND_ASSIGN(
      BufferAllocation::Slice p0_slice,
      assignment->GetUniqueTopLevelSlice(FindInstruction(module.get(), "p0")));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_donated_slice,
                       assignment->GetUniqueTopLevelSlice(
                           FindInstruction(module.get(), "out_donated")));
  EXPECT_EQ(out_donated_slice.allocation(), p0_slice.allocation());
  EXPECT_TRUE(
      out_donated_slice.allocation()->is_parameter_aliased_with_output());

  EXPECT_THAT(IsInMaybeLiveOutAllocation(
                  *assignment, FindInstruction(module.get(), "temp_fresh")),
              IsOkAndHolds(GetParam().fresh_temp_shares_output));
  EXPECT_THAT(IsInMaybeLiveOutAllocation(
                  *assignment, FindInstruction(module.get(), "temp_donated")),
              IsOkAndHolds(GetParam().donated_temp_shares_output));
}

INSTANTIATE_TEST_SUITE_P(
    GpuMemorySpaceAssignmentTest, TempBufferModeTest,
    ::testing::Values(
        TempBufferModeTestParam{DebugOptions::TEMP_BUFFER_MODE_UNSPECIFIED,
                                true, true},
        TempBufferModeTestParam{DebugOptions::TEMPS_MAY_SHARE_OUTPUTS, true,
                                true},
        TempBufferModeTestParam{
            DebugOptions::ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS, false, true},
        TempBufferModeTestParam{DebugOptions::ISOLATE_TEMPS_FROM_ALL_OUTPUTS,
                                false, false}),
    [](const ::testing::TestParamInfo<TempBufferModeTestParam>& info) {
      return DebugOptions::TempBufferMode_Name(info.param.mode);
    });

TEST_F(GpuMemorySpaceAssignmentTest,
       CreateBufferAssignerOptionsPreservesKeepCollectivesOutOfOutputs) {
  DebugOptions options = GetModuleConfigForTest().debug_options();
  options.set_xla_gpu_experimental_temp_buffer_mode(
      DebugOptions::ISOLATE_TEMPS_FROM_ALL_OUTPUTS);
  options.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(true);
  EXPECT_TRUE(
      CreateBufferAssignerOptions(options).must_not_live_out.has_value());

  options.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(false);
  EXPECT_FALSE(
      CreateBufferAssignerOptions(options).must_not_live_out.has_value());
}

}  // namespace
}  // namespace xla::gpu
