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

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/sharding_propagation.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/spmd/sharding_format_picker.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/side_effect_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {
namespace {

using ::testing::HasSubstr;
using ::xla::test_only::ShardingFormatPicker;

namespace op = xla::testing::opcode_matchers;

class DotHandlerTest
    : public HloHardwareIndependentTestBase,
      public ::testing::WithParamInterface<ShardingFormatPicker::ShardingType> {
 public:
  absl::StatusOr<std::unique_ptr<HloModule>> PartitionComputation(
      absl::string_view hlo_module, int64_t num_partitions,
      int64_t max_windowed_einsum_iteration = 32,
      int64_t threshold_for_windowed_einsum_mib = 256,
      bool disable_ag_rewrite_for_multiple_consumers = false,
      std::optional<int64_t> total_bytes_windowed_einsum_threshold =
          std::nullopt,
      bool bidirectional_windowed_einsum = false,
      bool choose_faster_windowed_einsum_over_mem = false,
      bool partial_windowed_einsum = false,
      bool enable_windowed_einsum_for_all_gather = true,
      bool enable_windowed_einsum_for_reduce_scatter = true) {
    HloModuleConfig config = GetModuleConfigForTest(1, num_partitions);
    config.set_use_spmd_partitioning(true);

    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_threshold_for_windowed_einsum_mib(
        threshold_for_windowed_einsum_mib);
    debug_options.set_xla_gpu_multi_streamed_windowed_einsum(true);
    debug_options.set_xla_enable_hlo_sharding_v3(
        GetParam() == ShardingFormatPicker::ShardingType::kNamed);
    config.set_debug_options(debug_options);

    ABSL_ASSIGN_OR_RETURN(auto module,
                     ParseAndReturnVerifiedModule(hlo_module, config));

    ShardingFormatPicker format_picker(GetParam());
    ABSL_RETURN_IF_ERROR(format_picker.Run(module.get()).status());

    SpmdPartitionerOptions options;
    options.threshold_for_windowed_einsum_mib =
        threshold_for_windowed_einsum_mib;
    options.unroll_windowed_einsum =
        !bidirectional_windowed_einsum && !partial_windowed_einsum &&
        debug_options.xla_gpu_multi_streamed_windowed_einsum();
    options.bidirectional_windowed_einsum = bidirectional_windowed_einsum;
    options.choose_faster_windowed_einsum_over_mem =
        choose_faster_windowed_einsum_over_mem;
    options.partial_windowed_einsum = partial_windowed_einsum;
    options.enable_windowed_einsum_for_all_gather =
        enable_windowed_einsum_for_all_gather;
    options.enable_windowed_einsum_for_reduce_scatter =
        enable_windowed_einsum_for_reduce_scatter;
    options.skip_checking_windowed_einsum_users = true;
    options.disable_ag_rewrite_for_multiple_consumers =
        disable_ag_rewrite_for_multiple_consumers;
    options.total_bytes_windowed_einsum_threshold =
        total_bytes_windowed_einsum_threshold;
    options.max_windowed_einsum_iteration = max_windowed_einsum_iteration;

    HloPassPipeline pass("partitioning");
    pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/false);
    pass.AddPass<ShardingPropagation>(/*is_spmd=*/true);
    pass.AddPass<SpmdPartitioner>(num_partitions, /*num_replicas=*/1,
                                  std::move(options));
    pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/false);

    ABSL_RETURN_IF_ERROR(pass.Run(module.get()).status());
    return absl::StatusOr<std::unique_ptr<HloModule>>(std::move(module));
  }

  int64_t CountInstructions(const HloComputation& computation,
                            HloOpcode opcode) {
    int64_t count = 0;
    for (const auto& instruction : computation.instructions()) {
      if (instruction->opcode() == opcode) {
        count++;
      }
    }
    return count;
  }

  std::set<int64_t> CollectChannelIds(const HloModule& module) {
    std::set<int64_t> channel_ids;
    for (const HloComputation* comp : module.computations()) {
      for (const HloInstruction* inst : comp->instructions()) {
        if (const auto* ch = DynCast<HloChannelInstruction>(inst);
            ch != nullptr && ch->channel_id().has_value()) {
          channel_ids.insert(*ch->channel_id());
        }
      }
    }
    return channel_ids;
  }

  void ExpectContiguousChannelIds(const HloModule& module,
                                  int64_t max_leading_unused_ids = 0) {
    std::set<int64_t> channel_ids = CollectChannelIds(module);
    ASSERT_FALSE(channel_ids.empty());
    EXPECT_LE(*channel_ids.begin(), 1 + max_leading_unused_ids);
    EXPECT_EQ(*channel_ids.rbegin() - *channel_ids.begin() + 1,
              static_cast<int64_t>(channel_ids.size()));
  }
};

TEST_P(DotHandlerTest, MaxWindowedEinsumIterationWithContractingDims) {
  // Test with contracting dimension sharding pattern
  // This pattern should trigger reduce-scatter windowed einsum
  absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[2048,24576]{1,0} parameter(0), sharding={devices=[1,4]<=[4]}
  Arg_1 = bf16[24576,98304]{1,0} parameter(1), sharding={devices=[4,1]<=[4]}
  ROOT dot = bf16[2048,98304]{1,0} dot(Arg_0, Arg_1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,4]<=[4]}
}
)";

  // With contracting dims sharded and matching, windowed einsum for
  // reduce-scatter pattern should respect max_windowed_einsum_iteration
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/4,
                             /*max_windowed_einsum_iteration=*/2,
                             /*threshold_for_windowed_einsum_mib=*/0));

    // Should not create windowed einsum loop
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0)
        << "Expected no While loops for contracting dims when max_iterations "
           "too low";
  }

  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/4,
                             /*max_windowed_einsum_iteration=*/4,
                             /*threshold_for_windowed_einsum_mib=*/0));

    // Should create windowed einsum loop
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 1)
        << "Expected While loop for contracting dims when max_iterations "
           "allows";
  }
}

TEST_P(DotHandlerTest, ReduceScatterWindowedEinsumPermutedContractingSharding) {
  struct TestCase {
    absl::string_view name;
    int64_t num_partitions;
    bool expect_lhs_cp;
    bool expect_rhs_cp;
    bool check_rhs_pairs;
    absl::string_view hlo;
  };
  static constexpr TestCase kCases[] = {
      {"1d_permuted_rhs_smaller_f32", 4, false, true, true, R"hlo(
HloModule test
ENTRY main {
  lhs = f32[32,16]{1,0} parameter(0), sharding={devices=[1,4]<=[2,2]T(0,1)}
  rhs = f32[16,16]{1,0} parameter(1), sharding={devices=[4,1]<=[2,2]T(1,0)}
  ROOT dot = f32[32,16]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[4,1]<=[2,2]T(0,1)}
})hlo"},
      {"1d_permuted_lhs_smaller_bf16", 4, true, false, false, R"hlo(
HloModule test
ENTRY main {
  lhs = bf16[16,16]{1,0} parameter(0), sharding={devices=[1,4]<=[2,2]T(0,1)}
  rhs = bf16[16,32]{1,0} parameter(1), sharding={devices=[4,1]<=[2,2]T(1,0)}
  ROOT dot = bf16[16,32]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,4]<=[2,2]T(0,1)}
})hlo"},
      {"2d_contracting_permuted_axes_f32", 4, false, true, false, R"hlo(
HloModule test
ENTRY main {
  lhs = f32[32,4,4]{2,1,0} parameter(0), sharding={devices=[1,2,2]<=[2,2]T(0,1)}
  rhs = f32[4,4,16]{2,1,0} parameter(1), sharding={devices=[2,2,1]<=[2,2]T(1,0)}
  ROOT dot = f32[32,16]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1,2}, rhs_contracting_dims={0,1},
    sharding={devices=[4,1]<=[2,2]T(0,1)}
})hlo"},
      {"batched_and_permuted_contracting_bf16", 8, false, true, false, R"hlo(
HloModule test
ENTRY main {
  lhs = bf16[2,32,16]{2,1,0} parameter(0), sharding={devices=[2,1,4]<=[2,2,2]T(0,1,2)}
  rhs = bf16[2,16,16]{2,1,0} parameter(1), sharding={devices=[2,4,1]<=[2,2,2]T(0,2,1)}
  ROOT dot = bf16[2,32,16]{2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1},
    sharding={devices=[2,4,1]<=[2,2,2]T(0,1,2)}
})hlo"},
      {"matching_permuted_contracting_no_pre_reshard_bf16", 4, false, false,
       false, R"hlo(
HloModule test
ENTRY main {
  lhs = bf16[32,16]{1,0} parameter(0), sharding={devices=[1,4]<=[2,2]T(1,0)}
  rhs = bf16[16,16]{1,0} parameter(1), sharding={devices=[4,1]<=[2,2]T(1,0)}
  ROOT dot = bf16[32,16]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[4,1]<=[2,2]T(1,0)}
})hlo"},
  };

  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(tc.hlo, tc.num_partitions,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    if (tc.expect_lhs_cp) {
      EXPECT_THAT(while_inst->operand(0)->operand(0),
                  op::CollectivePermute(op::Parameter(0)));
    } else {
      EXPECT_THAT(while_inst->operand(0)->operand(0), op::Parameter(0));
    }
    if (tc.expect_rhs_cp) {
      ASSERT_THAT(while_inst->operand(0)->operand(1),
                  op::CollectivePermute(op::Parameter(1)));
      if (tc.check_rhs_pairs) {
        EXPECT_THAT(
            while_inst->operand(0)->operand(1)->source_target_pairs(),
            ::testing::UnorderedElementsAre(std::pair<int64_t, int64_t>{0, 0},
                                            std::pair<int64_t, int64_t>{2, 1},
                                            std::pair<int64_t, int64_t>{1, 2},
                                            std::pair<int64_t, int64_t>{3, 3}));
      }
    } else {
      EXPECT_THAT(while_inst->operand(0)->operand(1), op::Parameter(1));
    }
  }
}

TEST_P(DotHandlerTest, MaxWindowedEinsumIterationBatchDims) {
  // Test with batch dimension sharding
  absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[8,2048,256]{2,1,0} parameter(0), sharding={devices=[4,1,1]<=[4]}
  Arg_1 = bf16[8,256,512]{2,1,0} parameter(1), sharding={devices=[4,1,1]<=[4]}
  ROOT dot = bf16[8,2048,512]{2,1,0} dot(Arg_0, Arg_1),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1},
    sharding={devices=[4,1,1]<=[4]}
}
)";

  // Batch dims with windowed einsum should also respect max_iterations
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/4,
                             /*max_windowed_einsum_iteration=*/3,
                             /*threshold_for_windowed_einsum_mib=*/0));

    // With batch dims matching and partitioned, and max_iterations <
    // num_partitions, windowed einsum should be disabled
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0)
        << "Expected no While loops for batch dims when max_iterations too low";
  }
}

TEST_P(DotHandlerTest, DefaultMaxWindowedEinsumIterationWithReduceScatter) {
  // Test that the default max_windowed_einsum_iteration (32) works correctly
  // for reduce-scatter pattern

  // Pattern with 16 partitions (should work with default)
  {
    absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[128,256]{1,0} parameter(0), sharding={devices=[1,16]<=[16]}
  Arg_1 = bf16[256,512]{1,0} parameter(1), sharding={devices=[16,1]<=[16]}
  ROOT dot = bf16[128,512]{1,0} dot(Arg_0, Arg_1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,16]<=[16]}
}
)";

    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/16,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 1)
        << "Default should enable RS windowed einsum for 16 partitions";
  }

  // Pattern with exactly 32 partitions (at the limit)
  {
    absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[128,256]{1,0} parameter(0), sharding={devices=[1,32]<=[32]}
  Arg_1 = bf16[256,512]{1,0} parameter(1), sharding={devices=[32,1]<=[32]}
  ROOT dot = bf16[128,512]{1,0} dot(Arg_0, Arg_1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,32]<=[32]}
}
)";

    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/32,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 1)
        << "Default should enable RS windowed einsum for exactly 32 partitions "
           "(at limit)";
  }

  // Pattern with 64 partitions (should exceed default limit)
  {
    absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[128,256]{1,0} parameter(0), sharding={devices=[1,64]<=[64]}
  Arg_1 = bf16[256,512]{1,0} parameter(1), sharding={devices=[64,1]<=[64]}
  ROOT dot = bf16[128,512]{1,0} dot(Arg_0, Arg_1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,64]<=[64]}
}
)";

    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/64,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0)
        << "Default should disable windowed einsum for 64 partitions (exceeds "
           "default limit)";
  }
}

TEST_P(DotHandlerTest,
       WindowedEinsumClearsStaleWindowBoundsOnLoopComputations) {
  struct Case {
    absl::string_view name;
    int64_t num_partitions;
    bool expect_cond;
    bool expect_cfg;
    absl::string_view hlo;
  };
  static constexpr Case kCases[] = {
      {"ag_nested_conditional", 3, true, true, R"hlo(
HloModule ag_windowed_dot
ENTRY main {
  lhs = f32[192,2]{1,0} parameter(0), sharding={devices=[3,1]<=[3]}
  rhs = f32[2,384]{1,0} parameter(1), sharding={devices=[1,3]<=[3]}
  ROOT dot = f32[192,384]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[1,3]<=[3]},
    frontend_attributes={output_window_bounds="24,3",kernel_window_bounds="1,3",allow_excess_precision="false"},
    backend_config={"operation_queue_id":"1"}
})hlo"},
      {"rs_unrolled", 4, false, false, R"hlo(
HloModule rs_windowed_dot
ENTRY main {
  lhs = bf16[128,256]{1,0} parameter(0), sharding={devices=[1,4]<=[4]}
  rhs = bf16[256,512]{1,0} parameter(1), sharding={devices=[4,1]<=[4]}
  ROOT dot = bf16[128,512]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[1,4]<=[4]},
    frontend_attributes={output_window_bounds="16,4",kernel_window_bounds="2,4",allow_excess_precision="false"}
})hlo"},
  };
  for (const Case& tc : kCases) {
    SCOPED_TRACE(tc.name);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(tc.hlo, tc.num_partitions, 32, 0));
    const HloInstruction* while_loop =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_loop, nullptr);
    EXPECT_EQ(
        CountInstructions(*while_loop->while_body(), HloOpcode::kConditional),
        tc.expect_cond ? 1 : 0);
    int inner_dots = 0;
    for (const HloComputation* comp : module->computations()) {
      for (const HloInstruction* inst : comp->instructions()) {
        EXPECT_FALSE(inst->has_any_frontend_attribute(
            {kOutputWindowBoundsAttr, kKernelWindowBoundsAttr}))
            << inst->ToString();
        if (inst->opcode() == HloOpcode::kDot) {
          ++inner_dots;
          EXPECT_EQ(inst->get_frontend_attribute("allow_excess_precision"),
                    "false");
          EXPECT_EQ(inst->has_backend_config(), tc.expect_cfg);
          if (tc.expect_cfg) {
            EXPECT_THAT(inst->raw_backend_config_string(),
                        ::testing::HasSubstr("operation_queue_id"));
          }
        }
      }
    }
    EXPECT_GE(inner_dots, 1);
  }
}

TEST_P(DotHandlerTest, MaxWindowedEinsumIterationEdgeCases) {
  // Test edge cases for max_windowed_einsum_iteration
  absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0 = bf16[128,256]{1,0} parameter(0), sharding={devices=[1,8]<=[8]}
  Arg_1 = bf16[256,512]{1,0} parameter(1), sharding={devices=[8,1]<=[8]}
  ROOT dot = bf16[128,512]{1,0} dot(Arg_0, Arg_1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sharding={devices=[1,8]<=[8]}
}
)";

  // Test with max_windowed_einsum_iteration = 0 (should disable)
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/8,
                             /*max_windowed_einsum_iteration=*/0,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0)
        << "max_windowed_einsum_iteration=0 should disable windowed einsum";
  }

  // Test with max_windowed_einsum_iteration = 1 (should disable for 8
  // partitions)
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/8,
                             /*max_windowed_einsum_iteration=*/1,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0)
        << "max_windowed_einsum_iteration=1 should disable windowed einsum for "
           "8 partitions";
  }

  // Test with max_windowed_einsum_iteration = INT64_MAX (should enable)
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/8,
                             /*max_windowed_einsum_iteration=*/INT64_MAX,
                             /*threshold_for_windowed_einsum_mib=*/0));

    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 1)
        << "max_windowed_einsum_iteration=INT64_MAX should enable windowed "
           "einsum";
  }
}

TEST_P(DotHandlerTest,
       BidirectionalWindowedEinsumPreservesUnsortedDimensionNumbers) {
  auto partition_bidirectional = [this](absl::string_view hlo_string)
      -> absl::StatusOr<std::unique_ptr<HloModule>> {
    HloModuleConfig config = GetModuleConfigForTest(1, /*num_partitions=*/4);
    config.set_use_spmd_partitioning(true);
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_enable_hlo_sharding_v3(
        GetParam() == ShardingFormatPicker::ShardingType::kNamed);
    config.set_debug_options(debug_options);

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_string, config));
    ShardingFormatPicker format_picker(GetParam());
    ABSL_RETURN_IF_ERROR(format_picker.Run(module.get()).status());

    SpmdPartitionerOptions options;
    options.threshold_for_windowed_einsum_mib = 0;
    options.bidirectional_windowed_einsum = true;
    options.skip_checking_windowed_einsum_users = true;

    HloPassPipeline pass("partitioning");
    pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/false);
    pass.AddPass<ShardingPropagation>(/*is_spmd=*/true);
    pass.AddPass<SpmdPartitioner>(/*num_partitions=*/4, /*num_replicas=*/1,
                                  std::move(options));
    pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/false);
    ABSL_RETURN_IF_ERROR(pass.Run(module.get()).status());
    return module;
  };

  {
    SCOPED_TRACE("unsorted_contracting_dims");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test, num_partitions=4

ENTRY main {
  lhs = f32[16,2,8]{2,1,0} parameter(0), sharding={devices=[4,1,1]<=[4]}
  rhs = f32[8,2,16]{2,1,0} parameter(1), sharding={devices=[4,1,1]<=[4]}
  ROOT dot = f32[16,16]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={2,1}, rhs_contracting_dims={0,1},
    sharding={devices=[4,1]<=[4]}
}
)hlo";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         partition_bidirectional(kHlo));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    int64_t live_dot_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kDot && inst->user_count() > 0) {
        ++live_dot_count;
        const DotDimensionNumbers& dnums = inst->dot_dimension_numbers();
        EXPECT_THAT(dnums.lhs_contracting_dimensions(),
                    ::testing::ElementsAre(2, 3, 1));
        EXPECT_THAT(dnums.rhs_contracting_dimensions(),
                    ::testing::ElementsAre(0, 1, 2));
      }
    }
    EXPECT_EQ(live_dot_count, 2);
  }

  {
    SCOPED_TRACE("unsorted_batch_dims");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test, num_partitions=4

ENTRY main {
  lhs = f32[8,2,16,4]{3,2,1,0} parameter(0), sharding={devices=[1,1,4,1]<=[4]}
  rhs = f32[2,8,4,16]{3,2,1,0} parameter(1), sharding={devices=[1,4,1,1]<=[4]}
  ROOT dot = f32[2,8,16,16]{3,2,1,0} dot(lhs, rhs),
    lhs_batch_dims={1,0}, rhs_batch_dims={0,1},
    lhs_contracting_dims={3}, rhs_contracting_dims={2},
    sharding={devices=[1,1,4,1]<=[4]}
}
)hlo";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         partition_bidirectional(kHlo));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    int64_t live_dot_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kDot && inst->user_count() > 0) {
        ++live_dot_count;
        const DotDimensionNumbers& dnums = inst->dot_dimension_numbers();
        EXPECT_THAT(dnums.lhs_batch_dimensions(),
                    ::testing::ElementsAre(2, 0, 1));
        EXPECT_THAT(dnums.rhs_batch_dimensions(),
                    ::testing::ElementsAre(0, 1, 2));
        EXPECT_THAT(dnums.lhs_contracting_dimensions(),
                    ::testing::ElementsAre(4));
        EXPECT_THAT(dnums.rhs_contracting_dimensions(),
                    ::testing::ElementsAre(3));
      }
    }
    EXPECT_EQ(live_dot_count, 2);
  }
}

TEST_P(DotHandlerTest, ContractingGroupBatchParallelOverlappingSliceDim) {
  struct Case {
    absl::string_view name;
    absl::string_view hlo;
    int64_t expected_dot_batch_size;
    HloOpcode expected_all_reduce_user_opcode;
    HloOpcode expected_root_opcode;
    int64_t expected_root_operand_batch_size;
  };
  static constexpr Case kCases[] = {
      {"lhs_nc_b8",
       R"(
HloModule lhs_nc_b8
ENTRY entry {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[4,1,2]<=[2,4]T(1,0)}
  rhs = f32[8,8,8]{2,1,0} parameter(1), sharding={devices=[4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[2,4,1]<=[8]}
})",
       /*expected_dot_batch_size=*/2,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kReshape,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/8},
      {"rhs_nc_b8",
       R"(
HloModule rhs_nc_b8
ENTRY entry {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[4,1,2]<=[2,4]T(1,0)}
  rhs = f32[8,8,8]{2,1,0} parameter(1), sharding={devices=[4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[2,1,4]<=[8]}
})",
       /*expected_dot_batch_size=*/2,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kReshape,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/8},
      {"small_b4",
       R"(
HloModule small_b4
ENTRY entry {
  lhs = f32[4,8,8]{2,1,0} parameter(0), sharding={devices=[4,1,2]<=[2,4]T(1,0)}
  rhs = f32[4,8,8]{2,1,0} parameter(1), sharding={devices=[4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[4,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[2,4,1]<=[8]}
})",
       /*expected_dot_batch_size=*/1,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kReshape,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/4},
      {"uneven_b6",
       R"(
HloModule uneven_b6
ENTRY entry {
  lhs = f32[6,8,8]{2,1,0} parameter(0), sharding={devices=[4,1,2]<=[2,4]T(1,0)}
  rhs = f32[6,8,8]{2,1,0} parameter(1), sharding={devices=[4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[6,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[2,4,1]<=[8]}
})",
       /*expected_dot_batch_size=*/2,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kReshape,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/6},
      {"multi_batch_4x2",
       R"(
HloModule multi_batch_4x2
ENTRY entry {
  lhs = f32[4,2,8,8]{3,2,1,0} parameter(0), sharding={devices=[2,2,1,2]<=[2,4]T(1,0)}
  rhs = f32[4,2,8,8]{3,2,1,0} parameter(1), sharding={devices=[2,2,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[4,2,8,8]{3,2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0,1}, lhs_contracting_dims={3},
      rhs_batch_dims={0,1}, rhs_contracting_dims={2},
      sharding={devices=[2,1,4,1]<=[8]}
})",
       /*expected_dot_batch_size=*/2,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kAllGather,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/4},
      {"two_batch_group_on_batch",
       R"(
HloModule two_batch_group_on_batch
ENTRY entry {
  lhs = f32[8,8,8,8]{3,2,1,0} parameter(0), sharding={devices=[4,1,1,2]<=[2,4]T(1,0)}
  rhs = f32[8,8,8,8]{3,2,1,0} parameter(1), sharding={devices=[4,1,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[8,8,8,8]{3,2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0,1}, lhs_contracting_dims={3},
      rhs_batch_dims={0,1}, rhs_contracting_dims={2},
      sharding={devices=[2,4,1,1]<=[8]}
})",
       /*expected_dot_batch_size=*/2,
       /*expected_all_reduce_user_opcode=*/HloOpcode::kReshape,
       /*expected_root_opcode=*/HloOpcode::kDynamicSlice,
       /*expected_root_operand_batch_size=*/8},
  };
  for (const Case& test_case : kCases) {
    SCOPED_TRACE(test_case.name);
    ASSERT_OK_AND_ASSIGN(
        auto module, PartitionComputation(test_case.hlo, /*num_partitions=*/8));
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    EXPECT_EQ(root->opcode(), test_case.expected_root_opcode);
    EXPECT_EQ(root->operand(0)->shape().dimensions(0),
              test_case.expected_root_operand_batch_size);
    const HloInstruction* dot = FindInstruction(module.get(), HloOpcode::kDot);
    ASSERT_NE(dot, nullptr);
    EXPECT_EQ(dot->shape().dimensions(0), test_case.expected_dot_batch_size);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    const HloInstruction* all_reduce =
        FindInstruction(module.get(), HloOpcode::kAllReduce);
    ASSERT_NE(all_reduce, nullptr);
    ASSERT_EQ(all_reduce->user_count(), 1);
    EXPECT_EQ(all_reduce->users()[0]->opcode(),
              test_case.expected_all_reduce_user_opcode);
  }
}

TEST_P(DotHandlerTest,
       ContractingGroupBatchParallelOneSidedBatchInferOtherOperand) {
  // Only lhs shards batch dim 0 inside the contracting group; rhs inherits it
  // via InferDotOperandSharding inside PartitionDotGroupOnNonContractingImpl.
  absl::string_view hlo = R"(
HloModule one_sided_batch_infer_other
ENTRY entry {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[2,2,4]0,4,8,12,2,6,10,14,1,5,9,13,3,7,11,15}
  rhs = f32[8,8,8]{2,1,0} parameter(1), sharding={devices=[1,4,4]<=[16]}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[4,2,1,2]0,1,2,3,4,5,6,7,8,10,9,11,12,14,13,15 last_tile_dim_replicate}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo, /*num_partitions=*/16));
  const HloInstruction* dot = FindInstruction(module.get(), HloOpcode::kDot);
  ASSERT_NE(dot, nullptr);
  EXPECT_EQ(dot->shape().dimensions(0), 4);
  const HloInstruction* all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(all_reduce, nullptr);
  ASSERT_EQ(all_reduce->user_count(), 1);
  EXPECT_EQ(all_reduce->users()[0]->opcode(), HloOpcode::kAllGather);
  EXPECT_EQ(all_reduce->users()[0]->shape().dimensions(0), 8);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCollectivePermute);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(root->operand(0)->operand(0), all_reduce->users()[0]);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
      1);
}

TEST_P(DotHandlerTest, ContractingGroupBatchParallelDisjointSliceDimPreserved) {
  absl::string_view hlo = R"(
HloModule disjoint_slice
ENTRY entry {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[4,1,2]<=[2,4]T(1,0)}
  rhs = f32[8,8,8]{2,1,0} parameter(1), sharding={devices=[4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={1},
      sharding={devices=[1,2,4]<=[8]}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo, /*num_partitions=*/8));
  const HloInstruction* dot = FindInstruction(module.get(), HloOpcode::kDot);
  ASSERT_NE(dot, nullptr);
  EXPECT_EQ(dot->shape().dimensions(0), 2);
  const HloInstruction* all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(all_reduce, nullptr);
  ASSERT_EQ(all_reduce->user_count(), 1);
  EXPECT_EQ(all_reduce->users()[0]->opcode(), HloOpcode::kDynamicSlice);
}

TEST_P(DotHandlerTest,
       ContractingGroupBatchParallelSingleShardFallbackBatchDimPreserved) {
  absl::string_view hlo = R"(
HloModule single_shard_batch_fallback
ENTRY entry {
  lhs = f32[8,8,8,8]{3,2,1,0} parameter(0), sharding={devices=[1,4,1,2]<=[2,4]T(1,0)}
  rhs = f32[8,8,8,8]{3,2,1,0} parameter(1), sharding={devices=[1,4,2,1]<=[2,4]T(1,0)}
  ROOT dot = f32[8,8,8,8]{3,2,1,0} dot(lhs, rhs),
      lhs_batch_dims={0,1}, lhs_contracting_dims={3},
      rhs_batch_dims={0,1}, rhs_contracting_dims={2},
      sharding={devices=[2,1,4,1]0,1,4,5,2,3,6,7}
})";
  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo, /*num_partitions=*/8));
  const HloInstruction* dot = FindInstruction(module.get(), HloOpcode::kDot);
  ASSERT_NE(dot, nullptr);
  EXPECT_EQ(dot->shape().dimensions(1), 2);
  const HloInstruction* all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(all_reduce, nullptr);
  ASSERT_EQ(all_reduce->user_count(), 1);
  EXPECT_EQ(all_reduce->users()[0]->opcode(), HloOpcode::kDynamicSlice);
  EXPECT_EQ(all_reduce->shape().dimensions(0), 8);
  EXPECT_EQ(all_reduce->users()[0]->shape().dimensions(0), 4);
}

TEST_P(DotHandlerTest, MXCustomCall_BatchAndBatch) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[8,128,512]{2,1,0} parameter(0), sharding={devices=[8,1,1]<=[8]}
  lhs_scale = f8e8m0fnu[8,128,16] parameter(1), sharding={devices=[8,1,1]<=[8]}
  rhs = f8e4m3fn[8,1024,512]{2,1,0} parameter(2), sharding={devices=[8,1,1]<=[8]}
  rhs_scale = f8e8m0fnu[8,1024,16] parameter(3), sharding={devices=[8,1,1]<=[8]}
  ROOT block_scaled_dot = f32[8,128,1024]{2,1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[1,8,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(op::Transpose(op::AllToAll(
                  op::Reshape(op::CustomCall({"__op$block_scaled_dot"}))))));
}

TEST_P(DotHandlerTest, MXCustomCall_BatchAndNonContracting) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[8,128,512]{2,1,0} parameter(0), sharding={devices=[8,1,1]<=[8]}
  lhs_scale = f8e8m0fnu[8,128,16]{2,1,0} parameter(1), sharding={devices=[8,1,1]<=[8]}
  rhs = f8e4m3fn[8,1024,512]{2,1,0} parameter(2), sharding={devices=[1,8,1]<=[8]}
  rhs_scale = f8e8m0fnu[8,32,512]{2,1,0} parameter(3), sharding={devices=[1,8,1]<=[8]}
  ROOT block_scaled_dot = f32[8,128,1024]{2,1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[8,1,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CustomCall({"__op$block_scaled_dot"}, op::Parameter(0),
                             op::Reshape(op::Transpose(op::AllToAll())),
                             op::Parameter(1),
                             op::Reshape(op::Transpose(op::AllToAll()))));
}

TEST_P(DotHandlerTest, MXCustomCall_ContractingAndContracting) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[128,512]{1,0} parameter(0), sharding={devices=[1,8]<=[8]}
  lhs_scale = f8e8m0fnu[128,16]{1,0} parameter(1), sharding={devices=[1,8]<=[8]}
  rhs = f8e4m3fn[1024,512]{1,0} parameter(2), sharding={devices=[1,8]<=[8]}
  rhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(3), sharding={devices=[1,8]<=[8]}
  ROOT block_scaled_dot = f32[128,1024]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[8,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::DynamicSlice(
          op::AllReduce(op::CustomCall({"__op$block_scaled_dot"})),
          op::Reshape(op::DynamicSlice(op::Constant(LiteralUtil::CreateR1<int>(
                                           {0, 16, 32, 48, 64, 80, 96, 112})),
                                       op::PartitionId())),
          op::Constant(LiteralUtil::CreateR0<int>(0))));
}

TEST_P(DotHandlerTest, MXCustomCall_NonContractingAndContracting) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[128,512]{1,0} parameter(0), sharding={devices=[8,1]<=[8]}
  lhs_scale = f8e8m0fnu[128,16]{1,0} parameter(1), sharding={devices=[8,1]<=[8]}
  rhs = f8e4m3fn[1024,512]{1,0} parameter(2), sharding={devices=[1,8]<=[8]}
  rhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(3), sharding={devices=[1,8]<=[8]}
  ROOT block_scaled_dot = f32[128,1024]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[8,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::Parameter(0),
                     op::AllGather(), op::Parameter(1), op::AllGather()));
}

TEST_P(DotHandlerTest, MXCustomCall_ContractingAndReplicated) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={devices=[1,8]<=[8]}
  lhs_scale = f8e4m3fn[1024,16]{1,0} parameter(1), sharding={devices=[1,8]<=[8]}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[128,16]{1,0} parameter(3), sharding={replicated}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={replicated}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllReduce(op::CustomCall({"__op$block_scaled_dot"})));
}

TEST_P(DotHandlerTest, MXCustomCall_Unreduced) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={devices=[1,8]<=[8]}
  lhs_scale = f8e4m3fn[1024,16]{1,0} parameter(1), sharding={devices=[1,8]<=[8]}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[128,16]{1,0} parameter(3), sharding={replicated}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={unreduced}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CustomCall({"__op$block_scaled_dot"}));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kAllReduce), nullptr);
}

TEST_P(DotHandlerTest, MXCustomCall_BatchNonContractingAndBatchNonContracting) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[8,1024,512]{2,1,0} parameter(0), sharding={devices=[4,2,1]7,6,5,4,3,2,1,0}
  lhs_scale = f8e8m0fnu[8,1024,16]{2,1,0} parameter(1), sharding={devices=[4,2,1]7,6,5,4,3,2,1,0}
  rhs = f8e4m3fn[8,128,512]{2,1,0} parameter(2), sharding={devices=[4,2,1]<=[8]}
  rhs_scale = f8e8m0fnu[8,128,16]{2,1,0} parameter(3), sharding={devices=[4,2,1]<=[8]}
  ROOT block_scaled_dot = f32[8,1024,128]{2,1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[4,2,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CollectivePermute(op::CustomCall({"__op$block_scaled_dot"})));
}

TEST_P(DotHandlerTest,
       MXCustomCall_ContractingNonContractingAndContractingNonContracting0) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={devices=[4,2]<=[8]}
  lhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(1), sharding={devices=[4,2]<=[8]}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={devices=[2,4]<=[8]}
  rhs_scale = f8e8m0fnu[128,16] parameter(3), sharding={devices=[2,4]<=[8]}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[4,2]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::AllGather(),
                     op::AllGather(), op::AllGather(), op::AllGather()));
}

TEST_P(DotHandlerTest,
       MXCustomCall_ContractingNonContractingAndContractingNonContracting1) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={devices=[4,2]<=[8]}
  lhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(1), sharding={devices=[4,2]<=[8]}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={devices=[4,2]<=[8]}
  rhs_scale = f8e8m0fnu[128,16]{1,0} parameter(3), sharding={devices=[4,2]<=[8]}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={replicated}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllReduce(op::CustomCall({"__op$block_scaled_dot"})));
}

TEST_P(DotHandlerTest, MXCustomCall_ReplicatedAndReplicated0) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={replicated}
  lhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(1), sharding={replicated}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[128,16]{1,0} parameter(3), sharding={replicated}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[2,1,4]<=[8] last_tile_dim_replicate}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::DynamicSlice(),
                     op::Parameter(2), op::DynamicSlice(), op::Parameter(3)));
}

TEST_P(DotHandlerTest, MXCustomCall_ReplicatedAndReplicated1) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f8e4m3fn[1024,512]{1,0} parameter(0), sharding={replicated}
  lhs_scale = f8e8m0fnu[1024,16]{1,0} parameter(1), sharding={replicated}
  rhs = f8e4m3fn[128,512]{1,0} parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[128,16]{1,0} parameter(3), sharding={replicated}
  ROOT block_scaled_dot = f32[1024,128]{1,0} custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={devices=[8,1]<=[8]}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/8));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::DynamicSlice(),
                     op::Parameter(2), op::DynamicSlice(), op::Parameter(3)));
}

TEST_P(DotHandlerTest, MXCustomCall_MismatchedOperandAndScaleShardings) {
  absl::string_view hlo_string = R"(
HloModule m, num_partitions=2

ENTRY e {
  lhs = f8e4m3fn[16,64] parameter(0), sharding={devices=[1,2]<=[2]}
  lhs_scale = f8e8m0fnu[16,2] parameter(1), sharding={replicated}
  rhs = f8e4m3fn[4,64] parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[4,2] parameter(3), sharding={replicated}
  ROOT d = f32[16,4] custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={replicated}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/2));
  VLOG(1) << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllReduce(op::CustomCall(
                  {"__op$block_scaled_dot"}, op::Parameter(0),
                  op::DynamicSlice(), op::DynamicSlice(), op::DynamicSlice())));
}

TEST_P(DotHandlerTest, MXCustomCall_ContractingShardNotMultipleOfBlockSize) {
  // Each 16-wide lhs shard is smaller than the block size of 32, so the
  // contracting dimension must be replicated.
  absl::string_view hlo_string = R"(
HloModule m, num_partitions=4

ENTRY e {
  lhs = f8e4m3fn[16,64] parameter(0), sharding={devices=[1,4]<=[4]}
  lhs_scale = f8e8m0fnu[16,2] parameter(1), sharding={replicated}
  rhs = f8e4m3fn[4,64] parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[4,2] parameter(3), sharding={replicated}
  ROOT d = f32[16,4] custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={replicated}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/4));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::AllGather(op::Parameter(0)),
                     op::Parameter(2), op::Parameter(1), op::Parameter(3)));
}

TEST_P(DotHandlerTest,
       MXCustomCall_ContractingShardNotMultipleOfOtherBlockSize) {
  // The lhs shards hold whole blocks of 16, but resharding rhs to match would
  // split its blocks of 32, so the contracting dimension must be replicated.
  absl::string_view hlo_string = R"(
HloModule m, num_partitions=4

ENTRY e {
  lhs = f8e4m3fn[16,64] parameter(0), sharding={devices=[1,4]<=[4]}
  lhs_scale = f8e8m0fnu[16,4] parameter(1), sharding={devices=[1,4]<=[4]}
  rhs = f8e4m3fn[4,64] parameter(2), sharding={replicated}
  rhs_scale = f8e8m0fnu[4,2] parameter(3), sharding={replicated}
  ROOT d = f32[16,4] custom-call(lhs, rhs, lhs_scale, rhs_scale), custom_call_target="__op$block_scaled_dot", sharding={replicated}
})";

  ASSERT_OK_AND_ASSIGN(auto module,
                       PartitionComputation(hlo_string, /*num_partitions=*/4));
  VLOG(1) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::CustomCall({"__op$block_scaled_dot"}, op::AllGather(op::Parameter(0)),
                     op::Parameter(2), op::AllGather(op::Parameter(1)),
                     op::Parameter(3)));
}

TEST_P(DotHandlerTest, EinsumDisableRewriteForAgWithMultipleConsumers) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(bf16[2,2048,24576]{2,1,0}, bf16[24576,98304]{1,0}, bf16[24576,98304]{1,0})->bf16[2,2048,98304]{2,1,0}}, num_partitions=4

ENTRY main {
  Arg_0.1 = bf16[2,2048,24576]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  Arg_1.2 = bf16[24576,98304]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  dot.5 = bf16[2,2048,98304]{2,1,0} dot(Arg_0.1, Arg_1.2), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[1,1,4]<=[4]}
  Arg_2.3 = bf16[24576,98304]{1,0} parameter(2), sharding={devices=[1,4]<=[4]}
  dot.6 = bf16[2,2048,98304]{2,1,0} dot(Arg_0.1, Arg_2.3), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[1,1,4]<=[4]}
  ROOT add.8 = bf16[2,2048,98304]{2,1,0} add(dot.5, dot.6), sharding={devices=[1,1,4]<=[4]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module,
      PartitionComputation(hlo_string, /*num_partitions=*/4,
                           /*max_windowed_einsum_iteration=*/32,
                           /*threshold_for_windowed_einsum_mib=*/0,
                           /*disable_ag_rewrite_for_multiple_consumers=*/true));
  EXPECT_EQ(CountInstructions(*module->entry_computation(), HloOpcode::kWhile),
            1);
  EXPECT_EQ(CountInstructions(*module->entry_computation(), HloOpcode::kDot),
            1);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      1);
}

TEST_P(DotHandlerTest, MaxWindowedEinsumIterationPreventsWindowing) {
  absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  Arg_0.1 = bf16[2,2048,24576]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  Arg_1.2 = bf16[24576,98304]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  ROOT dot.5 = bf16[2,2048,98304]{2,1,0} dot(Arg_0.1, Arg_1.2),
    lhs_contracting_dims={2}, rhs_contracting_dims={0},
    sharding={devices=[1,4,1]<=[4]}
}
)";
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/4,
                             /*max_windowed_einsum_iteration=*/2,
                             /*threshold_for_windowed_einsum_mib=*/0));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_GE(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
        1);
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(hlo_string, /*num_partitions=*/4,
                             /*max_windowed_einsum_iteration=*/4,
                             /*threshold_for_windowed_einsum_mib=*/0));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 1);
  }
}

TEST_P(DotHandlerTest, TotalBytesThresholdOverridesOperandThreshold) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(bf16[2,128,256]{2,1,0}, bf16[256,512]{1,0})->bf16[2,128,512]{2,1,0}}, num_partitions=4

ENTRY main {
  Arg_0.1 = bf16[2,128,256]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  Arg_1.2 = bf16[256,512]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  ROOT dot.5 = bf16[2,128,512]{2,1,0} dot(Arg_0.1, Arg_1.2), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[1,1,4]<=[4]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module,
      PartitionComputation(hlo_string, /*num_partitions=*/4,
                           /*max_windowed_einsum_iteration=*/32,
                           /*threshold_for_windowed_einsum_mib=*/0,
                           /*disable_ag_rewrite_for_multiple_consumers=*/true,
                           /*total_bytes_windowed_einsum_threshold=*/1 << 20));
  EXPECT_EQ(CountInstructions(*module->entry_computation(), HloOpcode::kWhile),
            0);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      1);
}

TEST_P(DotHandlerTest, TotalBytesThresholdEnablesWindowedEinsum) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(bf16[2,128,256]{2,1,0}, bf16[256,512]{1,0})->bf16[2,128,512]{2,1,0}}, num_partitions=4

ENTRY main {
  Arg_0.1 = bf16[2,128,256]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  Arg_1.2 = bf16[256,512]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  ROOT dot.5 = bf16[2,128,512]{2,1,0} dot(Arg_0.1, Arg_1.2), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[1,1,4]<=[4]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module,
      PartitionComputation(hlo_string, /*num_partitions=*/4,
                           /*max_windowed_einsum_iteration=*/32,
                           /*threshold_for_windowed_einsum_mib=*/1000000,
                           /*disable_ag_rewrite_for_multiple_consumers=*/true,
                           /*total_bytes_windowed_einsum_threshold=*/1 << 8));
  EXPECT_EQ(CountInstructions(*module->entry_computation(), HloOpcode::kWhile),
            1);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      0);
}

TEST_P(DotHandlerTest,
       ContractingGroupKeepsBidirectionalWindowedEinsumWhenNoSliceDims) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8]{1,0}, f32[8,8]{1,0})->f32[8,8]{1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8]{1,0} parameter(0), sharding={devices=[4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[4,1,2]<=[8] last_tile_dim_replicate}
}
)";
  for (bool choose_faster : {false, true}) {
    SCOPED_TRACE(choose_faster);
    ASSERT_OK_AND_ASSIGN(
        auto module,
        PartitionComputation(
            hlo_string, /*num_partitions=*/8,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/0,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true,
            /*choose_faster_windowed_einsum_over_mem=*/choose_faster));
    const HloInstruction* while_op =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_op, nullptr) << module->ToString();
    EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 2);
    EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
              0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    // GetWindowedEinsumConfiguration's cost probe consumes at most 1 channel id
    // before emitting the loop; no second PartitionDot may run after the loop.
    ExpectContiguousChannelIds(*module, /*max_leading_unused_ids=*/1);
  }
}

TEST_P(DotHandlerTest,
       ContractingGroupDisablesBidirectionalForDisjointOutputSliceDim) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8,8]{2,1,0}, f32[8,8]{1,0})->f32[8,8,8]{2,1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[1,4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[2,4,1]0,1,2,3,7,6,5,4}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, PartitionComputation(
                       hlo_string, /*num_partitions=*/8,
                       /*max_windowed_einsum_iteration=*/32,
                       /*threshold_for_windowed_einsum_mib=*/0,
                       /*disable_ag_rewrite_for_multiple_consumers=*/false,
                       /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                       /*bidirectional_windowed_einsum=*/true,
                       /*choose_faster_windowed_einsum_over_mem=*/false));
  const HloInstruction* while_op =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 1);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
            1);
  EXPECT_GE(
      CountInstructions(*while_op->while_body(), HloOpcode::kDynamicSlice), 1);
}

TEST_P(DotHandlerTest,
       ContractingGroupKeepsWindowedEinsumForSingleShardOutputSliceDim) {
  // Multi dim LHS non contracting dims {0, 1}: output shards dim 0 by 2 and
  // leaves dim 1 single shard, so fallback grouping pushes both {0, 1} into
  // output_slice_dims. Dim 1 is not actually sliced, so windowing LHS along
  // dim 1 must stay enabled.
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8,8]{2,1,0}, f32[8,8]{1,0})->f32[8,8,8]{2,1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[1,4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[2,1,4]<=[4,2]T(1,0)}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, PartitionComputation(
                       hlo_string, /*num_partitions=*/8,
                       /*max_windowed_einsum_iteration=*/32,
                       /*threshold_for_windowed_einsum_mib=*/0,
                       /*disable_ag_rewrite_for_multiple_consumers=*/false,
                       /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                       /*bidirectional_windowed_einsum=*/true,
                       /*choose_faster_windowed_einsum_over_mem=*/false));
  const HloInstruction* while_op =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 1);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
            1);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      0);
}

TEST_P(DotHandlerTest,
       ContractingGroupKeepsContractingDimWindowedEinsumWithOutputSliceDim) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8,8,8]{3,2,1,0}, f32[8,8,8]{2,1,0})->f32[8,8,8]{2,1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8,8,8]{3,2,1,0} parameter(0), sharding={devices=[1,4,2,1]<=[2,4]T(1,0)}
  rhs = f32[8,8,8]{2,1,0} parameter(1), sharding={devices=[2,4,1]<=[8]}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={2,3}, rhs_contracting_dims={0,1}, sharding={devices=[2,4,1]0,1,2,3,7,6,5,4}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, PartitionComputation(
                       hlo_string, /*num_partitions=*/8,
                       /*max_windowed_einsum_iteration=*/32,
                       /*threshold_for_windowed_einsum_mib=*/0,
                       /*disable_ag_rewrite_for_multiple_consumers=*/false,
                       /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                       /*bidirectional_windowed_einsum=*/true,
                       /*choose_faster_windowed_einsum_over_mem=*/false));
  const HloInstruction* while_op =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 1);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
            1);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      0);
}

TEST_P(DotHandlerTest,
       ContractingGroupKeepsReduceScatterWindowedEinsumForDisjointSliceDim) {
  // Outer contracting group matches only contracting dim k0 (size 2) and slices
  // output dim 0 (m) by 2. Inner 8 device call groups rhs non contracting dim
  // n0 (size 2) and replicates lhs dim k1a, leaving a 4 device inner dot with
  // both operands sharded on contracting dims (k1b/k1c) and output sharded on
  // disjoint dim n1 (size 4), entering reduce scatter windowed einsum with
  // bidirectional disabled due to custom creator.
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[4,4,4,4,4]{4,3,2,1,0}, f32[4,4,4,4,4,4]{5,4,3,2,1,0})->f32[4,4,4]{2,1,0}}, num_partitions=16

ENTRY main {
  lhs = f32[4,4,4,4,4]{4,3,2,1,0} parameter(0), sharding={devices=[1,2,2,4,1]<=[16]}
  rhs = f32[4,4,4,4,4,4]{5,4,3,2,1,0} parameter(1), sharding={devices=[2,1,1,4,2,1]<=[2,2,4]T(0,2,1)}
  ROOT dot = f32[4,4,4]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={1,2,3,4}, rhs_contracting_dims={0,1,2,3}, sharding={devices=[2,2,4]0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, PartitionComputation(
                       hlo_string, /*num_partitions=*/16,
                       /*max_windowed_einsum_iteration=*/32,
                       /*threshold_for_windowed_einsum_mib=*/0,
                       /*disable_ag_rewrite_for_multiple_consumers=*/false,
                       /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                       /*bidirectional_windowed_einsum=*/true,
                       /*choose_faster_windowed_einsum_over_mem=*/false));
  const HloInstruction* while_op =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_THAT(while_op->while_body()->name(), HasSubstr("_rs"));
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 1);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
            1);
  EXPECT_GE(
      CountInstructions(*while_op->while_body(), HloOpcode::kDynamicSlice), 1);
}

TEST_P(DotHandlerTest,
       ContractingGroupSkipsWindowedEinsumOnOverlappingOutputSliceDim) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8]{1,0}, f32[8,8]{1,0})->f32[8,8]{1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8]{1,0} parameter(0), sharding={devices=[4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[4,2]<=[8]}
}
)";
  for (bool bidirectional : {true, false}) {
    ASSERT_OK_AND_ASSIGN(
        auto module, PartitionComputation(
                         hlo_string, /*num_partitions=*/8,
                         /*max_windowed_einsum_iteration=*/32,
                         /*threshold_for_windowed_einsum_mib=*/0,
                         /*disable_ag_rewrite_for_multiple_consumers=*/false,
                         /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                         /*bidirectional_windowed_einsum=*/bidirectional,
                         /*choose_faster_windowed_einsum_over_mem=*/false));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
        1);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    ExpectContiguousChannelIds(*module);
  }
}

TEST_P(DotHandlerTest,
       ContractingGroupSkipsPartialWindowedEinsumOnOverlappingOutputSliceDim) {
  absl::string_view hlo_string = R"(
HloModule test, entry_computation_layout={(f32[8,8,8]{2,1,0}, f32[8,8]{1,0})->f32[8,8,8]{2,1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[2,2,2]0,4,1,5,2,6,3,7}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,2,2]0,3,1,2,4,7,5,6 last_tile_dim_replicate}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[2,2,2]0,2,3,1,4,6,7,5}
}
)";
  ASSERT_OK_AND_ASSIGN(
      auto module, PartitionComputation(
                       hlo_string, /*num_partitions=*/8,
                       /*max_windowed_einsum_iteration=*/32,
                       /*threshold_for_windowed_einsum_mib=*/0,
                       /*disable_ag_rewrite_for_multiple_consumers=*/false,
                       /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
                       /*bidirectional_windowed_einsum=*/false,
                       /*choose_faster_windowed_einsum_over_mem=*/false,
                       /*partial_windowed_einsum=*/true));
  EXPECT_EQ(CountInstructions(*module->entry_computation(), HloOpcode::kWhile),
            0);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
      1);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
      1);
}

TEST_P(DotHandlerTest,
       ContractingGroupSkipsSecondPartitionDotWhenFasterWindowedEinsumFires) {
  constexpr absl::string_view kHlo = R"(
HloModule test, entry_computation_layout={(f32[8,8,8]{2,1,0}, f32[8,8]{1,0})->f32[8,8,8]{2,1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8,8]{2,1,0} parameter(0), sharding={devices=[1,4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8,8]{2,1,0} dot(lhs, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}, sharding={devices=[2,4,1]0,1,2,3,7,6,5,4}
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      PartitionComputation(
          kHlo, /*num_partitions=*/8,
          /*max_windowed_einsum_iteration=*/32,
          /*threshold_for_windowed_einsum_mib=*/0,
          /*disable_ag_rewrite_for_multiple_consumers=*/false,
          /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
          /*bidirectional_windowed_einsum=*/true,
          /*choose_faster_windowed_einsum_over_mem=*/true));
  const HloInstruction* while_op =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kDot), 2);
  EXPECT_EQ(CountInstructions(*while_op->while_body(), HloOpcode::kAllReduce),
            0);
  EXPECT_EQ(
      CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
      1);
  ExpectContiguousChannelIds(*module, /*max_leading_unused_ids=*/1);
}

TEST_P(DotHandlerTest,
       ContractingGroupSkipsSpeculativePartitionDotWhenWindowedImpossible) {
  constexpr absl::string_view kReplicatedOutputHlo = R"(
HloModule test, entry_computation_layout={(f32[8,8]{1,0}, f32[8,8]{1,0})->f32[8,8]{1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8]{1,0} parameter(0), sharding={devices=[4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={replicated}
}
)";
  for (bool choose_faster : {false, true}) {
    SCOPED_TRACE(choose_faster);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(
            kReplicatedOutputHlo, /*num_partitions=*/8,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/0,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true,
            /*choose_faster_windowed_einsum_over_mem=*/choose_faster));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    ExpectContiguousChannelIds(*module);
  }

  constexpr absl::string_view kTiledNoSliceHlo = R"(
HloModule test, entry_computation_layout={(f32[8,8]{1,0}, f32[8,8]{1,0})->f32[8,8]{1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8]{1,0} parameter(0), sharding={devices=[4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[4,1,2]<=[8] last_tile_dim_replicate}
}
)";
  {
    SCOPED_TRACE("windowed_einsum_disabled");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(
            kTiledNoSliceHlo, /*num_partitions=*/8,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/0,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true,
            /*choose_faster_windowed_einsum_over_mem=*/false,
            /*partial_windowed_einsum=*/false,
            /*enable_windowed_einsum_for_all_gather=*/false,
            /*enable_windowed_einsum_for_reduce_scatter=*/false));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
        1);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    // Only the single PartitionDot runs (GetWindowedEinsumConfiguration's cost
    // probe runs once before checking enable_windowed_einsum_for_all_gather,
    // leaving at most 1 unused channel id instead of a full duplicate attempt).
    std::set<int64_t> channel_ids = CollectChannelIds(*module);
    ASSERT_FALSE(channel_ids.empty());
    EXPECT_LE(*channel_ids.rbegin() - static_cast<int64_t>(channel_ids.size()),
              1);
  }
  {
    SCOPED_TRACE("below_threshold");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(
            kTiledNoSliceHlo, /*num_partitions=*/8,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/256,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true,
            /*choose_faster_windowed_einsum_over_mem=*/false));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
        1);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    ExpectContiguousChannelIds(*module);
  }

  constexpr absl::string_view kFrontendAttrNoneHlo = R"(
HloModule test, entry_computation_layout={(f32[8,8]{1,0}, f32[8,8]{1,0})->f32[8,8]{1,0}}, num_partitions=8

ENTRY main {
  lhs = f32[8,8]{1,0} parameter(0), sharding={devices=[4,2]<=[2,4]T(1,0)}
  rhs = f32[8,8]{1,0} parameter(1), sharding={devices=[2,4]<=[8]}
  ROOT dot = f32[8,8]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[4,1,2]<=[8] last_tile_dim_replicate}, frontend_attributes={_xla_collective_matmul="none"}
}
)";
  {
    SCOPED_TRACE("frontend_attr_none");
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(
            kFrontendAttrNoneHlo, /*num_partitions=*/8,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/0,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true,
            /*choose_faster_windowed_einsum_over_mem=*/false));
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kWhile), 0);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllGather),
        1);
    EXPECT_EQ(
        CountInstructions(*module->entry_computation(), HloOpcode::kAllReduce),
        1);
    ExpectContiguousChannelIds(*module);
  }
}

TEST_P(DotHandlerTest,
       WindowedDotGeneralMoveUsersReduceUsesIdentityInsideLoop) {
  auto find_loop_accumulator_init =
      [](const HloInstruction* while_inst) -> const HloInstruction* {
    const HloInstruction* init_tuple = while_inst->operand(0);
    for (int64_t i = init_tuple->operand_count() - 1; i >= 0; --i) {
      if (init_tuple->operand(i)->opcode() == HloOpcode::kBroadcast) {
        return init_tuple->operand(i)->operand(0);
      }
    }
    return nullptr;
  };
  // TODO(samginzburg):
  // MoveUsersIntoWindowedDotGeneralLoopOnNonContractingDimensions currently
  // reuses the outer non identity reduction init for every inner kReduce and
  // uneven padding kSelect mask, and sinks non associative reductions such as
  // subtract into the while loop. If these characterization expectations fail,
  // that bug may now be fixed.
  constexpr absl::string_view kTodoMsg =
      "TODO(samginzburg): characterization test pinning pre fix behavior; "
      "inner kReduce and kSelect should use the algebraic reduction identity "
      "and non associative subtract should remain outside the loop.";

  {
    SCOPED_TRACE("add_non_identity_init_bidirectional_4dev");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test
sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] add(a, b)
}
ENTRY entry {
  lhs = f32[16,8] parameter(0), sharding={devices=[4,1]<=[4]}
  rhs = f32[8,16] parameter(1), sharding={devices=[1,4]<=[4]}
  dot = f32[16,16] dot(lhs, rhs), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, sharding={devices=[4,1]<=[4]}
  init = f32[] constant(5)
  ROOT out = f32[16] reduce(dot, init), dimensions={1}, to_apply=sum,
    sharding={devices=[4]<=[4]}
})hlo";
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(
            kHlo, /*num_partitions=*/4,
            /*max_windowed_einsum_iteration=*/32,
            /*threshold_for_windowed_einsum_mib=*/0,
            /*disable_ag_rewrite_for_multiple_consumers=*/false,
            /*total_bytes_windowed_einsum_threshold=*/std::nullopt,
            /*bidirectional_windowed_einsum=*/true));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    const HloInstruction* acc_init = find_loop_accumulator_init(while_inst);
    ASSERT_NE(acc_init, nullptr);
    ASSERT_EQ(acc_init->opcode(), HloOpcode::kConstant);
    EXPECT_EQ(acc_init->literal(), LiteralUtil::CreateR0<float>(5.0f));
    int64_t reduce_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kReduce) {
        ++reduce_count;
        EXPECT_THAT(inst->operand(1), op::GetTupleElement(op::Parameter(0)))
            << kTodoMsg;
      }
    }
    EXPECT_GT(reduce_count, 0);
  }

  {
    SCOPED_TRACE("mul_non_identity_init_and_uneven_mask");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test
prod {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] multiply(a, b)
}
ENTRY entry {
  lhs = f32[8,4] parameter(0), sharding={devices=[2,1]<=[2]}
  rhs = f32[4,7] parameter(1), sharding={devices=[1,2]<=[2]}
  dot = f32[8,7] dot(lhs, rhs), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, sharding={devices=[2,1]<=[2]}
  init = f32[] constant(2)
  ROOT out = f32[8] reduce(dot, init), dimensions={1}, to_apply=prod,
    sharding={devices=[2]<=[2]}
})hlo";
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(kHlo, /*num_partitions=*/2,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    const HloInstruction* acc_init = find_loop_accumulator_init(while_inst);
    ASSERT_NE(acc_init, nullptr);
    ASSERT_EQ(acc_init->opcode(), HloOpcode::kConstant);
    EXPECT_EQ(acc_init->literal(), LiteralUtil::CreateR0<float>(2.0f));
    int64_t reduce_count = 0;
    int64_t select_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kReduce) {
        ++reduce_count;
        EXPECT_THAT(inst->operand(1), op::GetTupleElement(op::Parameter(0)))
            << kTodoMsg;
      }
      if (inst->opcode() == HloOpcode::kSelect) {
        ++select_count;
        EXPECT_THAT(inst->operand(2),
                    op::Broadcast(op::GetTupleElement(op::Parameter(0))))
            << kTodoMsg;
      }
    }
    EXPECT_GT(reduce_count, 0);
    EXPECT_GT(select_count, 0);
  }

  {
    SCOPED_TRACE("dynamic_scalar_init_param");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test
sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] add(a, b)
}
ENTRY entry {
  lhs = f32[8,4] parameter(0), sharding={devices=[2,1]<=[2]}
  rhs = f32[4,8] parameter(1), sharding={devices=[1,2]<=[2]}
  init = f32[] parameter(2), sharding={replicated}
  dot = f32[8,8] dot(lhs, rhs), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, sharding={devices=[2,1]<=[2]}
  ROOT out = f32[8] reduce(dot, init), dimensions={1}, to_apply=sum,
    sharding={devices=[2]<=[2]}
})hlo";
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(kHlo, /*num_partitions=*/2,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    const HloInstruction* acc_init = find_loop_accumulator_init(while_inst);
    ASSERT_NE(acc_init, nullptr);
    EXPECT_THAT(acc_init, op::Parameter(2));
    int64_t reduce_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kReduce) {
        ++reduce_count;
        EXPECT_THAT(inst->operand(1), op::GetTupleElement(op::Parameter(0)))
            << kTodoMsg;
      }
    }
    EXPECT_GT(reduce_count, 0);
  }

  {
    SCOPED_TRACE("non_associative_subtract_stays_outside_loop");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test
sub {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] subtract(a, b)
}
ENTRY entry {
  lhs = f32[8,4] parameter(0), sharding={devices=[2,1]<=[2]}
  rhs = f32[4,8] parameter(1), sharding={devices=[1,2]<=[2]}
  dot = f32[8,8] dot(lhs, rhs), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, sharding={devices=[2,1]<=[2]}
  init = f32[] constant(5)
  ROOT out = f32[8] reduce(dot, init), dimensions={1}, to_apply=sub,
    sharding={devices=[2]<=[2]}
})hlo";
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(kHlo, /*num_partitions=*/2,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                op::GetTupleElement(op::While()))
        << kTodoMsg;
  }

  {
    SCOPED_TRACE("non_windowed_reduce_keeps_non_identity_init");
    constexpr absl::string_view kHlo = R"hlo(
HloModule test
sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] add(a, b)
}
ENTRY entry {
  lhs = f32[2,8,4] parameter(0), sharding={devices=[1,2,1]<=[2]}
  rhs = f32[4,8] parameter(1), sharding={devices=[1,2]<=[2]}
  dot = f32[2,8,8] dot(lhs, rhs), lhs_contracting_dims={2},
    rhs_contracting_dims={0}, sharding={devices=[1,2,1]<=[2]}
  init = f32[] constant(5)
  ROOT out = f32[8,8] reduce(dot, init), dimensions={0}, to_apply=sum,
    sharding={devices=[2,1]<=[2]}
})hlo";
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        PartitionComputation(kHlo, /*num_partitions=*/2,
                             /*max_windowed_einsum_iteration=*/32,
                             /*threshold_for_windowed_einsum_mib=*/0));
    const HloInstruction* while_inst =
        FindInstruction(module.get(), HloOpcode::kWhile);
    ASSERT_NE(while_inst, nullptr);
    int64_t reduce_count = 0;
    for (const HloInstruction* inst :
         while_inst->while_body()->instructions()) {
      if (inst->opcode() == HloOpcode::kReduce) {
        ++reduce_count;
        EXPECT_THAT(inst->operand(1), op::GetTupleElement(op::Parameter(0)));
      }
    }
    EXPECT_GT(reduce_count, 0);
  }
}

std::string TestParamToString(
    const ::testing::TestParamInfo<ShardingFormatPicker::ShardingType>& data) {
  switch (data.param) {
    case ShardingFormatPicker::ShardingType::kBestEffortV2:
      return "BestEffortV2";
    case ShardingFormatPicker::ShardingType::kNamed:
      return "Named";
    default:
      return "Unknown";
  }
}

INSTANTIATE_TEST_SUITE_P(
    DotHandlerTestInstantiation, DotHandlerTest,
    ::testing::Values(ShardingFormatPicker::ShardingType::kBestEffortV2,
                      ShardingFormatPicker::ShardingType::kNamed),
    TestParamToString);

}  // namespace
}  // namespace spmd
}  // namespace xla
