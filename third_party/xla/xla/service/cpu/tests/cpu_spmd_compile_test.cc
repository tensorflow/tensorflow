/* Copyright 2022 The OpenXLA Authors.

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

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/array3d.h"
#include "xla/array4d.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {
namespace {

class CpuSpmdCompileTest : public HloTestBase {
 protected:
  struct MultiCallSiteResult {
    std::unique_ptr<HloModule> optimized_module;
    std::vector<Literal> outputs;
  };

  HloModuleConfig GetShardySpmdConfig(int64_t num_partitions) const {
    HloModuleConfig config =
        GetModuleConfigForTest(/*replica_count=*/1, num_partitions);
    config.set_use_spmd_partitioning(true);
    config.set_use_shardy_partitioner(true);
    return config;
  }

  absl::StatusOr<MultiCallSiteResult> RunMultiCallSiteAndManualComputation(
      DebugOptions::CpuOptPreset opt_preset) {
    constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_multi_call_site

scale_and_shift {
  %arg = f32[4] parameter(0)
  %two = f32[] constant(2.0)
  %two_bcast = f32[4] broadcast(%two), dimensions={}
  %one = f32[] constant(1.0)
  %one_bcast = f32[4] broadcast(%one), dimensions={}
  %scaled = f32[4] multiply(%arg, %two_bcast)
  ROOT %shifted = f32[4] add(%scaled, %one_bcast)
}

xla.sdy.manual_computation_body {
  %arg = f32[2] parameter(0)
  %ten = f32[] constant(10.0)
  %ten_bcast = f32[2] broadcast(%ten), dimensions={}
  ROOT %added = f32[2] add(%arg, %ten_bcast)
}

ENTRY main {
  %p0 = f32[4] parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %c1 = f32[4] call(%p0), to_apply=scale_and_shift
  %c2 = f32[4] call(%c1), to_apply=scale_and_shift
  %c2_sharding = f32[4] custom-call(%c2),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{'x'}]}
  %g2l = f32[2] custom-call(%c2_sharding),
    custom_call_target="xla.sdy.GlobalToLocalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], manual}
  %manual = f32[2] call(%g2l), to_apply=xla.sdy.manual_computation_body,
    sharding={mesh['x'=2], manual},
    frontend_attributes={inlineable="xla_late"}
  %l2g = f32[4] custom-call(%manual),
    custom_call_target="xla.sdy.LocalToGlobalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{'x'}]}
  %rep_p0 = f32[4] custom-call(%p0), custom_call_target="Sharding",
    sharding={mesh['x'=2], [{}]}
  %c3 = f32[4] call(%rep_p0), to_apply=scale_and_shift
  ROOT %out = f32[4] add(%l2g, %c3), sharding={mesh['x'=2], [{}]}
}
)hlo";

    HloModuleConfig config = GetShardySpmdConfig(2);
    config.mutable_debug_options().set_xla_cpu_opt_preset(opt_preset);
    absl::StatusOr<
        std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>>
        module_and_executable = GetOptimizedModuleForExecutable(kHlo, config);
    if (!module_and_executable.ok()) {
      return module_and_executable.status();
    }
    const auto& [optimized_module, executable] = *module_and_executable;
    Literal shard0 = LiteralUtil::CreateR1<float>({1.0f, 2.0f});
    Literal shard1 = LiteralUtil::CreateR1<float>({3.0f, 4.0f});
    std::vector<const Literal*> shards = {&shard0, &shard1};
    absl::StatusOr<std::vector<Literal>> outputs = ExecuteReplicated(
        /*executable_provider=*/[&](int64_t) { return executable.get(); },
        /*argument_count_provider=*/[](int64_t) { return 1; },
        /*argument_provider=*/
        [&](int64_t replica_idx, int64_t) { return shards[replica_idx]; },
        /*num_devices=*/2, /*run_hlo_passes=*/true);
    if (!outputs.ok()) {
      return outputs.status();
    }
    return MultiCallSiteResult{
        .optimized_module = optimized_module->Clone(),
        .outputs = *std::move(outputs),
    };
  }
};

TEST_F(CpuSpmdCompileTest, SinglePartition) {
  // Module with "Sharding" custom call and use_spmd_partitioning enabled.
  const char* const hlo_string = R"(
HloModule module

ENTRY entry {
 %parameter.3379 = f32[1,1]{1,0} parameter(0)
 %custom-call.3380 = f32[1,1]{1,0} custom-call(f32[1,1]{1,0} %parameter.3379),
   custom_call_target="Sharding", sharding={replicated}
 ROOT %reshape.6032 = f32[] reshape(f32[1,1]{1,0} %custom-call.3380)
})";

  HloModuleConfig config;
  config.set_use_spmd_partitioning(true);
  auto hlo_module = ParseAndReturnVerifiedModule(hlo_string, config);
  ASSERT_OK(hlo_module.status());

  // Verify that compilation succeeded.
  absl::StatusOr<std::unique_ptr<OpaqueExecutable>> executable =
      CreateExecutable(std::move(hlo_module.value()),
                       /*run_hlo_passes=*/true);
  EXPECT_OK(executable.status());
}

TEST_F(CpuSpmdCompileTest, SpatialHaloCompactConvolutionMasksOutOfBounds) {
  ASSERT_GE(test_runner().device_count(), 4);
  constexpr absl::string_view kHlo = R"(
HloModule conv_compact_halo_4p

ENTRY entry {
  %lhs = f32[1,1,24] parameter(0)
  %lhs.copy = f32[1,1,24] copy(%lhs), sharding={devices=[1,1,4]<=[4]}
  %rhs = f32[1,1,12] parameter(1)
  %rhs.copy = f32[1,1,12] copy(%rhs), sharding={devices=[1,1,4]<=[4]}
  %conv = f32[1,1,1] convolution(%lhs.copy, %rhs.copy),
    window={size=12 pad=0_21 rhs_dilate=4}, dim_labels=bf0_oi0->bf0,
    sharding={replicated}
  ROOT %out = f32[1,1,1] copy(%conv), sharding={replicated}
})";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/1, /*num_partitions=*/4);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));

  Array3D<float> lhs_arr(1, 1, 24);
  lhs_arr.FillIota(1.0f);
  Array3D<float> rhs_arr(1, 1, 12);
  rhs_arr.FillIota(1.0f);
  Literal lhs_lit = LiteralUtil::CreateR3FromArray3D(lhs_arr);
  Literal rhs_lit = LiteralUtil::CreateR3FromArray3D(rhs_arr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(module), {&lhs_lit, &rhs_lit},
                        /*num_devices=*/4, /*use_threads=*/true,
                        /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 4);
  Literal expected = LiteralUtil::CreateR3<float>({{{301.0f}}});
  for (int64_t i = 0; i < 4; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-4, 1e-4}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardedFftBeforeNonMajorAllGather) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kShardedHlo = R"(
HloModule sharded_fft_all_gather

ENTRY entry {
  %p = c128[4,4,2,4] parameter(0)
  %sharded = c128[4,4,2,4] copy(%p), sharding={devices=[1,1,1,2]<=[2]}
  %transpose = c128[2,4,4,4] transpose(%sharded), dimensions={2,3,1,0},
      sharding={devices=[1,2,1,1]<=[2]}
  %fft = c128[2,4,4,4] fft(%transpose), fft_type=FFT, fft_length={4,4},
      sharding={devices=[1,2,1,1]<=[2]}
  %reshape = c128[128] reshape(%fft), sharding={replicated}
  ROOT %out = c128[128] copy(%reshape), sharding={replicated}
})";

  constexpr absl::string_view kUnshardedHlo = R"(
HloModule unsharded_fft

ENTRY entry {
  %p = c128[4,4,2,4] parameter(0)
  %transpose = c128[2,4,4,4] transpose(%p), dimensions={2,3,1,0}
  %fft = c128[2,4,4,4] fft(%transpose), fft_type=FFT, fft_length={4,4}
  ROOT %reshape = c128[128] reshape(%fft)
})";

  Array4D<complex128> input_arr(4, 4, 2, 4);
  int64_t val = 0;
  input_arr.Each([&val](absl::Span<const int64_t>, complex128* elem) {
    *elem = complex128(static_cast<double>(val), static_cast<double>(-val));
    ++val;
  });
  Literal input_lit = LiteralUtil::CreateR4FromArray4D(input_arr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unsharded_module,
                       ParseAndReturnVerifiedModule(kUnshardedHlo));
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       Execute(std::move(unsharded_module), {&input_lit},
                               /*run_hlo_passes=*/true));

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/1, /*num_partitions=*/2);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sharded_module,
                       ParseAndReturnVerifiedModule(kShardedHlo, config));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(sharded_module), {&input_lit},
                        /*num_devices=*/2, /*use_threads=*/true,
                        /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-10, 1e-10}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyNonTupleConditional) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_non_tuple_conditional

true_branch {
  %arg = f32[4] parameter(0)
  %ten = f32[] constant(10.0)
  %ten_bcast = f32[4] broadcast(%ten), dimensions={}
  ROOT %added = f32[4] add(%arg, %ten_bcast)
}

false_branch {
  %arg = f32[4] parameter(0)
  %two = f32[] constant(2.0)
  %two_bcast = f32[4] broadcast(%two), dimensions={}
  ROOT %mul = f32[4] multiply(%arg, %two_bcast)
}

ENTRY main {
  %cond_pred = pred[] parameter(0), sharding={mesh['x'=2], replicated}
  %x = f32[4] parameter(1), sharding={mesh['x'=2], [{'x'}]}
  ROOT %cond = f32[4] conditional(%cond_pred, %x, %x),
    true_computation=true_branch, false_computation=false_branch,
    sharding={mesh['x'=2], [{}]}
}
)hlo";

  Literal shard0 = LiteralUtil::CreateR1<float>({1.0f, 2.0f});
  Literal shard1 = LiteralUtil::CreateR1<float>({3.0f, 4.0f});

  {
    Literal pred_true = LiteralUtil::CreateR0<bool>(true);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
    ASSERT_OK_AND_ASSIGN(
        std::vector<Literal> results,
        ExecuteReplicated(std::move(module),
                          {{&pred_true, &shard0}, {&pred_true, &shard1}},
                          /*num_devices=*/2, /*run_hlo_passes=*/true));
    ASSERT_EQ(results.size(), 2);
    Literal expected =
        LiteralUtil::CreateR1<float>({11.0f, 12.0f, 13.0f, 14.0f});
    for (int64_t i = 0; i < 2; ++i) {
      SCOPED_TRACE(i);
      EXPECT_TRUE(
          LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
    }
  }

  {
    Literal pred_false = LiteralUtil::CreateR0<bool>(false);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
    ASSERT_OK_AND_ASSIGN(
        std::vector<Literal> results,
        ExecuteReplicated(std::move(module),
                          {{&pred_false, &shard0}, {&pred_false, &shard1}},
                          /*num_devices=*/2, /*run_hlo_passes=*/true));
    ASSERT_EQ(results.size(), 2);
    Literal expected = LiteralUtil::CreateR1<float>({2.0f, 4.0f, 6.0f, 8.0f});
    for (int64_t i = 0; i < 2; ++i) {
      SCOPED_TRACE(i);
      EXPECT_TRUE(
          LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
    }
  }
}

TEST_F(CpuSpmdCompileTest, GspmdNonTupleConditional) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule gspmd_non_tuple_conditional

true_branch {
  %arg = f32[4] parameter(0)
  %ten = f32[] constant(10.0)
  %ten_bcast = f32[4] broadcast(%ten), dimensions={}
  ROOT %added = f32[4] add(%arg, %ten_bcast)
}

false_branch {
  %arg = f32[4] parameter(0)
  %two = f32[] constant(2.0)
  %two_bcast = f32[4] broadcast(%two), dimensions={}
  ROOT %mul = f32[4] multiply(%arg, %two_bcast)
}

ENTRY main {
  %cond_pred = pred[] parameter(0), sharding={replicated}
  %x = f32[4] parameter(1), sharding={devices=[2]<=[2]}
  ROOT %cond = f32[4] conditional(%cond_pred, %x, %x),
    true_computation=true_branch, false_computation=false_branch,
    sharding={replicated}
}
)hlo";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/1, /*num_partitions=*/2);
  config.set_use_spmd_partitioning(true);
  config.set_use_shardy_partitioner(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, config));

  // Verify the conditional honors its explicit replicated sharding rather than
  // losing it to pre-SPMD ConditionalCanonicalizer and partitioning as f32[2].
  const HloInstruction* conditional =
      FindInstruction(optimized_module.get(), HloOpcode::kConditional);
  ASSERT_NE(conditional, nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(
      conditional->shape(),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4})})))
      << conditional->ToString();
}

TEST_F(CpuSpmdCompileTest, ShardyZeroSizedParameterAndManualComputation) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_zero_sized_param

xla.sdy.manual_computation_body {
  %zero_arg = f32[0,2] parameter(0)
  %data_arg = f32[2,2] parameter(1)
  ROOT %cat = f32[2,2] concatenate(%zero_arg, %data_arg), dimensions={0}
}

ENTRY main {
  %zero_param = f32[0,4] parameter(0), sharding={mesh['x'=2], [{}, {'x'}]}
  %data_param = f32[2,4] parameter(1), sharding={mesh['x'=2], [{}, {'x'}]}
  %zero_sharding = f32[0,4] custom-call(%zero_param),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}, {'x'}]}
  %data_sharding = f32[2,4] custom-call(%data_param),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}, {'x'}]}
  %g2l = (f32[0,2], f32[2,2]) custom-call(%zero_sharding, %data_sharding),
    custom_call_target="xla.sdy.GlobalToLocalShape",
    custom_call_has_side_effect=true,
    sharding={{mesh['x'=2], manual}, {mesh['x'=2], manual}}
  %g2l_zero = f32[0,2] get-tuple-element(%g2l), index=0
  %g2l_data = f32[2,2] get-tuple-element(%g2l), index=1
  %manual = f32[2,2] call(%g2l_zero, %g2l_data),
    to_apply=xla.sdy.manual_computation_body,
    sharding={mesh['x'=2], manual},
    frontend_attributes={inlineable="xla_late"}
  %l2g = f32[2,4] custom-call(%manual),
    custom_call_target="xla.sdy.LocalToGlobalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}, {'x'}]}
  ROOT %cat = f32[2,4] concatenate(%zero_param, %l2g), dimensions={0},
    sharding={mesh['x'=2], [{}, {}]}
}
)hlo";

  Literal empty_shard =
      Literal::CreateFromShape(ShapeUtil::MakeShape(F32, {0, 2}));
  Literal data_shard0 =
      LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {5.0f, 6.0f}});
  Literal data_shard1 =
      LiteralUtil::CreateR2<float>({{3.0f, 4.0f}, {7.0f, 8.0f}});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(
          std::move(module),
          {{&empty_shard, &data_shard0}, {&empty_shard, &data_shard1}},
          /*num_devices=*/2, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  Literal expected = LiteralUtil::CreateR2<float>(
      {{1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}});
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyZeroSizedManualComputationOutput) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_zero_sized_manual_output

xla.sdy.manual_computation_body {
  %arg = f32[2,2] parameter(0)
  ROOT %zero = f32[0,2] slice(%arg), slice={[0:0], [0:2]}
}

ENTRY main {
  %p0 = f32[2,4] parameter(0), sharding={mesh['x'=2], [{}, {'x'}]}
  %p0_sharding = f32[2,4] custom-call(%p0),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}, {'x'}]}
  %g2l = f32[2,2] custom-call(%p0_sharding),
    custom_call_target="xla.sdy.GlobalToLocalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], manual}
  %manual = f32[0,2] call(%g2l),
    to_apply=xla.sdy.manual_computation_body,
    sharding={mesh['x'=2], manual},
    frontend_attributes={inlineable="xla_late"}
  ROOT %l2g = f32[0,4] custom-call(%manual),
    custom_call_target="xla.sdy.LocalToGlobalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}, {'x'}]}
}
)hlo";

  Literal shard0 = LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {5.0f, 6.0f}});
  Literal shard1 = LiteralUtil::CreateR2<float>({{3.0f, 4.0f}, {7.0f, 8.0f}});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(
          std::move(module),
          std::vector<std::vector<Literal*>>{{&shard0}, {&shard1}},
          /*num_devices=*/2, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  Literal expected =
      Literal::CreateFromShape(ShapeUtil::MakeShape(F32, {0, 2}));
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, results[i]));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyMemoryPlacementAnnotationsWithRootReshard) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_memory_placement

ENTRY main {
  %p0 = f32[4] parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %to_host = f32[4] custom-call(%p0), custom_call_target="MoveToHost"
  %to_device = f32[4] custom-call(%to_host), custom_call_target="MoveToDevice"
  %added = f32[4] add(%to_device, %to_device)
  ROOT %annotated = f32[4] custom-call(%added),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"},
    sharding={mesh['x'=2], [{}]}
}
)hlo";

  Literal shard0 = LiteralUtil::CreateR1<float>({1.0f, 2.0f});
  Literal shard1 = LiteralUtil::CreateR1<float>({3.0f, 4.0f});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(
          std::move(module),
          std::vector<std::vector<Literal*>>{{&shard0}, {&shard1}},
          /*num_devices=*/2, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  Literal expected = LiteralUtil::CreateR1<float>({2.0f, 4.0f, 6.0f, 8.0f});
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
  }
}

TEST_F(CpuSpmdCompileTest,
       ShardyZeroSizedMemoryPlacementAnnotationWithReshard) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_zero_sized_memory_placement

ENTRY main {
  %p0 = f32[0,4] parameter(0), sharding={mesh['x'=2], [{}, {'x'}]}
  ROOT %annotated = f32[0,4] custom-call(%p0),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"},
    sharding={mesh['x'=2], [{}, {}]}
}
)hlo";

  using ModuleAndExecutable =
      std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>;
  ASSERT_OK_AND_ASSIGN(
      ModuleAndExecutable module_and_executable,
      GetOptimizedModuleForExecutable(kHlo, GetShardySpmdConfig(2)));
  const auto& [optimized_module, executable] = module_and_executable;
  EXPECT_EQ(FindInstruction(optimized_module, HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(optimized_module, HloOpcode::kAllGather), nullptr);
  const HloInstruction* root =
      optimized_module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kConstant);
  EXPECT_EQ(optimized_module->entry_computation()
                ->parameter_instruction(0)
                ->user_count(),
            0);

  Literal empty_input =
      Literal::CreateFromShape(ShapeUtil::MakeShape(F32, {0, 2}));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(
          /*executable_provider=*/[&](int64_t) { return executable.get(); },
          /*argument_count_provider=*/[](int64_t) { return 1; },
          /*argument_provider=*/
          [&](int64_t, int64_t) { return &empty_input; },
          /*num_devices=*/2, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  Literal expected =
      Literal::CreateFromShape(ShapeUtil::MakeShape(F32, {0, 4}));
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, results[i]));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyMultiCallSiteAndManualComputation) {
  ASSERT_GE(test_runner().device_count(), 2);
  ASSERT_OK_AND_ASSIGN(MultiCallSiteResult result,
                       RunMultiCallSiteAndManualComputation(
                           DebugOptions::CPU_OPT_PRESET_DEFAULT));
  EXPECT_EQ(FindInstruction(result.optimized_module.get(), HloOpcode::kCall),
            nullptr);
  ASSERT_EQ(result.outputs.size(), 2);
  // Two sharded scale_and_shift calls + 10 give 4x + 13; adding a replicated
  // scale_and_shift call (2x + 1) yields 6x + 14.
  Literal expected = LiteralUtil::CreateR1<float>({20.0f, 26.0f, 32.0f, 38.0f});
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(LiteralTestUtil::Near(expected, result.outputs[i],
                                      ErrorSpec{1e-5, 1e-5}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyMultiCallSiteAndManualComputationFastCompile) {
  ASSERT_GE(test_runner().device_count(), 2);
  ASSERT_OK_AND_ASSIGN(MultiCallSiteResult result,
                       RunMultiCallSiteAndManualComputation(
                           DebugOptions::CPU_OPT_PRESET_FAST_COMPILE));
  EXPECT_EQ(FindInstruction(result.optimized_module.get(), HloOpcode::kCall),
            nullptr);
  ASSERT_EQ(result.outputs.size(), 2);
  // Two sharded scale_and_shift calls + 10 give 4x + 13; adding a replicated
  // scale_and_shift call (2x + 1) yields 6x + 14.
  Literal expected = LiteralUtil::CreateR1<float>({20.0f, 26.0f, 32.0f, 38.0f});
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(LiteralTestUtil::Near(expected, result.outputs[i],
                                      ErrorSpec{1e-5, 1e-5}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardySinglePartitionManualComputation) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_single_partition_manual_comp

xla.sdy.manual_computation_body {
  %a = f32[4] parameter(0)
  %b = f32[4] parameter(1)
  ROOT %added = f32[4] add(%a, %b)
}

ENTRY main {
  %p0 = f32[4] parameter(0)
  %p1 = f32[4] parameter(1)
  %sharded = f32[4] custom-call(%p0), custom_call_target="Sharding",
    sharding={replicated}
  %annotated = f32[4] custom-call(%p1),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"}
  ROOT %call = f32[4] call(%sharded, %annotated),
    to_apply=xla.sdy.manual_computation_body,
    frontend_attributes={inlineable="xla_late"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, GetShardySpmdConfig(1)));
  EXPECT_EQ(FindInstruction(optimized_module.get(), HloOpcode::kCall), nullptr);

  Literal arg0 = LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  Literal arg1 = LiteralUtil::CreateR1<float>({10.0f, 20.0f, 30.0f, 40.0f});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(1)));
  ASSERT_OK_AND_ASSIGN(
      Literal result,
      Execute(std::move(module), {&arg0, &arg1}, /*run_hlo_passes=*/true));
  Literal expected = LiteralUtil::CreateR1<float>({11.0f, 22.0f, 33.0f, 44.0f});
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(CpuSpmdCompileTest,
       ShardySinglePartitionUseTupleArgsAndManualComputation) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_single_partition_tuple_args,
  frontend_attributes={xla.sdy.use_tuple_args="t"}

xla.sdy.manual_computation_body {
  %a = f32[4] parameter(0)
  %b = f32[4] parameter(1)
  ROOT %added = f32[4] add(%a, %b)
}

ENTRY main {
  %p0 = f32[4] parameter(0)
  %p1 = f32[4] parameter(1)
  %sharded = f32[4] custom-call(%p0), custom_call_target="Sharding",
    sharding={replicated}
  %annotated = f32[4] custom-call(%p1),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"}
  ROOT %call = f32[4] call(%sharded, %annotated),
    to_apply=xla.sdy.manual_computation_body,
    frontend_attributes={inlineable="xla_late"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, GetShardySpmdConfig(1)));
  ASSERT_EQ(optimized_module->entry_computation()->num_parameters(), 1);
  EXPECT_TRUE(ShapeUtil::Compatible(
      optimized_module->entry_computation()->parameter_instruction(0)->shape(),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(F32, {4}), ShapeUtil::MakeShape(F32, {4})})));
  EXPECT_FALSE(optimized_module->frontend_attributes().map().contains(
      "xla.sdy.use_tuple_args"));
  EXPECT_EQ(FindInstruction(optimized_module.get(), HloOpcode::kCustomCall),
            nullptr);
  EXPECT_EQ(FindInstruction(optimized_module.get(), HloOpcode::kCall), nullptr);
}

TEST_F(CpuSpmdCompileTest, ShardyManualComputationAsyncCollectives) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_manual_async_collectives

add_f32 {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

xla.sdy.manual_computation_body {
  %arg = f32[2] parameter(0)
  %ar_start = f32[2] custom-call(%arg),
    custom_call_target="all-reduce-start",
    called_computations={add_f32},
    frontend_attributes={async_collective_config="{\"channel_id\":1,\"replica_groups\":[[0,1]],\"use_global_device_ids\":true}"}
  %ar_done = f32[2] custom-call(%ar_start),
    custom_call_target="all-reduce-done"
  %ag_start = f32[4] custom-call(%ar_done),
    custom_call_target="all-gather-start",
    frontend_attributes={async_collective_config="{\"all_gather_dimension\":0,\"channel_id\":2,\"replica_groups\":[[0,1]],\"use_global_device_ids\":true}"}
  ROOT %ag_done = f32[4] custom-call(%ag_start),
    custom_call_target="all-gather-done"
}

ENTRY main {
  %p0 = f32[4] parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %p0_sharding = f32[4] custom-call(%p0),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{'x'}]}
  %g2l = f32[2] custom-call(%p0_sharding),
    custom_call_target="xla.sdy.GlobalToLocalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], manual}
  %manual = f32[4] call(%g2l), to_apply=xla.sdy.manual_computation_body,
    sharding={mesh['x'=2], manual},
    frontend_attributes={inlineable="xla_late"}
  ROOT %l2g = f32[4] custom-call(%manual),
    custom_call_target="xla.sdy.LocalToGlobalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2], [{}]}
}
)hlo";

  Literal shard0 = LiteralUtil::CreateR1<float>({1.0f, 2.0f});
  Literal shard1 = LiteralUtil::CreateR1<float>({3.0f, 4.0f});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(2)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(
          std::move(module),
          std::vector<std::vector<Literal*>>{{&shard0}, {&shard1}},
          /*num_devices=*/2, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  Literal expected = LiteralUtil::CreateR1<float>({4.0f, 6.0f, 4.0f, 6.0f});
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardyPartialManualAsyncCollectives) {
  ASSERT_GE(test_runner().device_count(), 4);
  constexpr absl::string_view kHlo = R"hlo(
HloModule shardy_partial_manual_async_collectives

add_f32 {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

xla.sdy.manual_computation_body {
  %arg = f32[1,4] parameter(0)
  %ar_start = f32[1,4] custom-call(%arg),
    custom_call_target="all-reduce-start",
    called_computations={add_f32},
    frontend_attributes={async_collective_config="{\"channel_id\":1,\"replica_groups\":[[0,2],[1,3]],\"use_global_device_ids\":true}"}
  ROOT %ar_done = f32[1,4] custom-call(%ar_start),
    custom_call_target="all-reduce-done"
}

ENTRY main {
  %p0 = f32[2,4] parameter(0), sharding={mesh['x'=2,'y'=2], [{'x'}, {'y'}]}
  %p0_sharding = f32[2,4] custom-call(%p0),
    custom_call_target="Sharding",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2,'y'=2], [{'x'}, {'y'}]}
  %g2l = f32[1,4] custom-call(%p0_sharding),
    custom_call_target="xla.sdy.GlobalToLocalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2,'y'=2], [{}, {'y'}], manual={'x'}}
  %manual = f32[1,4] call(%g2l), to_apply=xla.sdy.manual_computation_body,
    sharding={mesh['x'=2,'y'=2], [{}, {'y'}], manual={'x'}},
    frontend_attributes={inlineable="xla_late"}
  %l2g = f32[1,4] custom-call(%manual),
    custom_call_target="xla.sdy.LocalToGlobalShape",
    custom_call_has_side_effect=true,
    sharding={mesh['x'=2,'y'=2], [{}, {'y'}]}
  ROOT %out = f32[1,4] copy(%l2g), sharding={mesh['x'=2,'y'=2], [{}, {}]}
}
)hlo";

  // Mesh ["x"=2, "y"=2]:
  // dev 0 = (x=0, y=0), dev 1 = (x=0, y=1),
  // dev 2 = (x=1, y=0), dev 3 = (x=1, y=1).
  // All-reduce over "x" sums (dev 0 + dev 2) for y=0 and (dev 1 + dev 3) for
  // y=1.
  Literal dev0 = LiteralUtil::CreateR2<float>({{1.0f, 2.0f}});
  Literal dev1 = LiteralUtil::CreateR2<float>({{3.0f, 4.0f}});
  Literal dev2 = LiteralUtil::CreateR2<float>({{10.0f, 20.0f}});
  Literal dev3 = LiteralUtil::CreateR2<float>({{30.0f, 40.0f}});

  // Verify axis "y" stays sharded across the all-reduce (local shape f32[1,2]
  // rather than replicated f32[1,4]).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, GetShardySpmdConfig(4)));
  const HloInstruction* all_reduce =
      FindInstruction(optimized_module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(all_reduce, nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(all_reduce->shape(),
                                    ShapeUtil::MakeShape(F32, {1, 2})))
      << all_reduce->ToString();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetShardySpmdConfig(4)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(module),
                        std::vector<std::vector<Literal*>>{
                            {&dev0}, {&dev1}, {&dev2}, {&dev3}},
                        /*num_devices=*/4, /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 4);
  Literal expected =
      LiteralUtil::CreateR2<float>({{11.0f, 22.0f, 33.0f, 44.0f}});
  for (int64_t i = 0; i < 4; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-5, 1e-5}));
  }
}

}  // namespace
}  // namespace cpu
}  // namespace xla
