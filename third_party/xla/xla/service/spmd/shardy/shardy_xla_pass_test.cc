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

#include "xla/service/spmd/shardy/shardy_xla_pass.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/c/pjrt_c_api_custom_partitioner_extension.h"
#include "xla/python/custom_partition_callback.h"
#include "xla/python/inspect_sharding.h"
#include "xla/service/computation_layout.h"
#include "xla/service/custom_call_sharding_helper.h"
#include "xla/service/spmd/sharding_format_picker.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

namespace op = xla::testing::opcode_matchers;

namespace xla {
namespace sdy {

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnitTest;
using ::testing::ValuesIn;

class ShardyXLATestBase : public HloHardwareIndependentTestBase {
 protected:
  void runShardyBase(
      VerifiedHloModule* module, bool stablehloImport, bool enableV3,
      xla::test_only::ShardingFormatPicker::ShardingType formatType,
      bool runSdyShardingPropagation = true, bool expectChanged = true,
      mlir::sdy::PropagationOptions propagationOptions = {}) {
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_enable_hlo_sharding_v3(enableV3);
    if (stablehloImport) {
      module->add_frontend_attribute(
          std::string(xla::sdy::kImportMhloShardings), "t");
    }
    xla::test_only::ShardingFormatPicker formatPicker(formatType);
    ASSERT_OK_AND_ASSIGN(bool formatChanged, formatPicker.Run(module));
    (void)formatChanged;
    ASSERT_OK_AND_ASSIGN(
        bool changed,
        ShardyXLA(runSdyShardingPropagation, propagationOptions).Run(module));
    EXPECT_EQ(changed, expectChanged);
  }
};

class ShardyXLATestV2Only : public ShardyXLATestBase {
 protected:
  void runShardy(VerifiedHloModule* module, bool stablehloImport,
                 bool runSdyShardingPropagation = true,
                 bool expectChanged = true) {
    runShardyBase(
        module, stablehloImport, /*enableV3=*/false,
        xla::test_only::ShardingFormatPicker::ShardingType::kBestEffortV2,
        runSdyShardingPropagation, expectChanged);
  }

  void runShardyWithStablehloImport(VerifiedHloModule* module,
                                    bool runSdyShardingPropagation = true,
                                    bool expectChanged = true) {
    runShardy(module, /*stablehloImport=*/true, runSdyShardingPropagation,
              expectChanged);
  }

  void runShardyWithSdyImport(VerifiedHloModule* module) {
    runShardy(module, /*stablehloImport=*/false);
  }
};

class ShardyXLATest : public ShardyXLATestBase,
                      public ::testing::WithParamInterface<
                          xla::test_only::ShardingFormatPicker::ShardingType> {
 protected:
  void runShardy(VerifiedHloModule* module, bool stablehloImport,
                 bool runSdyShardingPropagation = true,
                 bool expectChanged = true,
                 mlir::sdy::PropagationOptions propagationOptions = {}) {
    bool enableV3 = GetParam() ==
                    xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
    runShardyBase(module, stablehloImport, enableV3, GetParam(),
                  runSdyShardingPropagation, expectChanged, propagationOptions);
  }

  void runShardyWithStablehloImport(
      VerifiedHloModule* module, bool runSdyShardingPropagation = true,
      bool expectChanged = true,
      mlir::sdy::PropagationOptions propagationOptions = {}) {
    runShardy(module, /*stablehloImport=*/true, runSdyShardingPropagation,
              expectChanged, propagationOptions);
  }

  void runShardyWithSdyImport(VerifiedHloModule* module) {
    runShardy(module, /*stablehloImport=*/false);
  }
};

// NOLINTBEGIN(misc-override-with-different-visibility)

TEST_F(ShardyXLATestV2Only,
       AllowSpmdShardingPropagationParametersOutputRespected) {
  const char* const hloString = R"(
    HloModule module, allow_spmd_sharding_propagation_to_parameters={false,true}, allow_spmd_sharding_propagation_to_output={true}
    ENTRY %conv {
      %p0 = f32[8,256,512] parameter(0), sharding={replicated}
      %p1 = f32[8,128,512] parameter(1), sharding={devices=[2,1,1,4]<=[8] last_tile_dim_replicate}
      %dot = f32[8,256,128] dot(%p0, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={2}, sharding={devices=[2,2,2]<=[8]}
      ROOT %tuple = (f32[8,256,128]) tuple(%dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{replicated}"));
  EXPECT_THAT(
      module->entry_computation()->parameter_instruction(1),
      op::Sharding(
          "{devices=[2,2,1,2]<=[2,2,2]T(0,2,1) last_tile_dim_replicate}"));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,2,2]<=[8]}"));
}

TEST_F(ShardyXLATestV2Only, RejectsInvalidCrossProgramPrefetch) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %main {
      %p0 = f32[8,256] parameter(0)
      ROOT %neg = f32[8,256] negate(%p0)
    })";

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnUnverifiedModule(hloString));
    module->AddCrossProgramPrefetch(1337, ShapeIndex{}, 0);
    EXPECT_THAT(verifier().Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
    EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true).Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnUnverifiedModule(hloString));
    module->AddCrossProgramPrefetch(-1, ShapeIndex{}, 0);
    EXPECT_THAT(verifier().Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
    EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true).Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnUnverifiedModule(hloString));
    module->AddCrossProgramPrefetch(1, ShapeIndex{}, 0);
    EXPECT_THAT(verifier().Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
    EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true).Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnUnverifiedModule(hloString));
    module->AddCrossProgramPrefetch(0, ShapeIndex{0}, 0);
    EXPECT_THAT(verifier().Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true).Run(module.get()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("not a valid leaf shape index")));
  }
}

namespace {

TEST_P(ShardyXLATest, SdyReduceScatterManualComputationExport) {
  const char* const hloString = R"(
    HloModule sdy_rs_export

    region_add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }

    xla.sdy.manual_computation_body.11 {
      Arg_0.12 = f32[4,8] parameter(0)
      ROOT rs = f32[4,4] reduce-scatter(Arg_0.12), dimensions={1}, replica_groups={{0,1},{2,3}}, channel_id=1, use_global_device_ids=true, to_apply=region_add
    }

    ENTRY main {
      p0 = f32[8,8] parameter(0), sharding={devices=[2,1]<=[2]}
      %custom-call.2 = (f32[4,8]) custom-call(p0), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<mesh<[\"a\"=2, \"b\"=2]>, [{\"a\"}, {}], replicated={\"b\"}>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\", \"b\"}>"
        }
      %local_param = f32[4,8] get-tuple-element(%custom-call.2), index=0
      %call.1 = f32[4,4] call(%local_param), to_apply=xla.sdy.manual_computation_body.11
      ROOT %custom-call.3 = f32[8,8] custom-call(%call.1), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\", \"b\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<mesh<[\"a\"=2, \"b\"=2]>, [{\"a\"}, {\"b\"}]>]>"
        }
    })";

  // Verify that a manual computation containing a reduce-scatter,
  // (represented by `xla.sdy.GlobalToLocalShape` and
  // `xla.sdy.LocalToGlobalShape` custom calls), is correctly exported to XLA
  // SPMD compatible `SPMDFullToShardShape` and `SPMDShardToFullShape` custom
  // calls.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  runShardyWithSdyImport(module.get());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(root->IsCustomCall("SPMDShardToFullShape"));

  HloInstruction* rs =
      FindInstruction(module.get(), xla::HloOpcode::kReduceScatter);
  EXPECT_NE(rs, nullptr);

  const HloComputation* rs_comp = rs->parent();
  const HloInstruction* call = nullptr;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCall && inst->to_apply() == rs_comp) {
      call = inst;
      break;
    }
  }

  EXPECT_NE(call, nullptr);
  EXPECT_TRUE(call->operand(0)->IsCustomCall("SPMDFullToShardShape"));
}

}  // namespace

TEST_P(ShardyXLATest, ElementWise) {
  const char* const hloString = R"(
    HloModule module

    ENTRY %entry {
      p0 = f32[6,3] parameter(0)
      p1 = f32[6,3] parameter(1)
      copy.p0 = f32[6,3] copy(p0)
      copy.p1 = f32[6,3] copy(p1)
      add = f32[6,3] add(copy.p0, copy.p1), sharding={devices=[2,1]<=[2]}, metadata={op_name="simple_example/add" source_file="source.txt" source_line=42}
      ROOT result = f32[6,3] copy(add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  HloInstruction* add = FindInstruction(module.get(), xla::HloOpcode::kAdd);
  EXPECT_NE(add, nullptr);
  EXPECT_THAT(add, op::Sharding("{devices=[2,1]<=[2]}"));
  EXPECT_EQ(add->metadata().op_name(), "simple_example/add");
  EXPECT_EQ(add->metadata().source_file(), "source.txt");
  EXPECT_EQ(add->metadata().source_line(), 42);

  for (HloInstruction* param :
       module->entry_computation()->parameter_instructions()) {
    EXPECT_THAT(param, op::Sharding("{devices=[2,1]<=[2]}"));
  }

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,1]<=[2]}"));
}

TEST_P(ShardyXLATest, NonFlatGraph) {
  const char* const hloString = R"(
    HloModule module

    %bar {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] multiply(arg, arg)
      ROOT result = f32[6,3] copy(%multiply)
    }

    %foo {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] call(%arg), to_apply=%bar
      %add = f32[6,3] add(multiply, multiply)
      ROOT result = f32[6,3] copy(%add)
    }

    ENTRY %entry {
      %p0 = f32[6,3] parameter(0), sharding={devices=[2,1]<=[2]}
      %foores = f32[6,3] call(%p0), to_apply=%foo
      %barres = f32[6,3] call(%foores), to_apply=%bar
      ROOT result = f32[6,3] copy(%barres)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());
  // Computations refer to: %foo, %bar (x1), %entry.
  EXPECT_EQ(module->computation_count(), 3);
}

TEST_P(ShardyXLATest, NonFlatGraphForcedDifferentShardingsOnSharedFunc) {
  const char* const hloString = R"(
    HloModule module

    %bar {
      %arg = f32[6,4] parameter(0)
      %multiply = f32[6,4] multiply(arg, arg)
      ROOT result = f32[6,4] copy(%multiply)
    }

    %foo {
      %arg = f32[6,4] parameter(0)
      %multiply = f32[6,4] call(%arg), to_apply=%bar
      %add = f32[6,4] add(multiply, multiply)
      ROOT result = f32[6,4] copy(%add)
    }

    ENTRY %entry {
      %p0 = f32[6,4] parameter(0), sharding={devices=[2,1]<=[2]}
      %foores = f32[6,4] call(%p0), to_apply=%foo
      %absres = abs(%foores), sharding={devices=[1,2]<=[2]}
      %barres = f32[6,4] call(%absres), to_apply=%bar
      ROOT result = f32[6,4] copy(%barres)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());
  VLOG(10) << "module: " << module->ToString();
  // Computations refer to: %foo, %bar (x2), %entry.
  EXPECT_EQ(module->computation_count(), 4);
}

TEST_P(ShardyXLATest, NonFlatWhileComputation) {
  const char* const hloString = R"(
    HloModule module

    %foo {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] multiply(arg, arg)
      ROOT result = f32[6,3] copy(%multiply)
    }

    %cond1 {
      %arg = f32[6,3] parameter(0)
      %dot = f32[] dot(%arg, %arg),
        lhs_contracting_dims={0,1}, rhs_contracting_dims={0,1}
      ROOT %compare = pred[] compare(%dot, %dot), direction=LT
    }

    %cond2 {
      %arg = f32[6,3] parameter(0)
      %dot = f32[] dot(%arg, %arg),
        lhs_contracting_dims={0,1}, rhs_contracting_dims={0,1}
      ROOT %compare = pred[] compare(%dot, %dot), direction=LT
    }

    %loop1 {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] call(%arg), to_apply=%foo
      %add = f32[6,3] add(multiply, multiply)
      ROOT result = f32[6,3] copy(%add)
    }

    %loop2 {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] call(%arg), to_apply=%foo
      %negate = f32[6,3] negate(multiply)
      ROOT result = f32[6,3] copy(%negate)
    }

    ENTRY %entry {
      %p0 = f32[6,3] parameter(0), sharding={devices=[2,1]<=[2]}
      %foores = f32[6,3] call(%p0), to_apply=%foo
      %while.1 = f32[6,3] while(%foores), body=%loop1, condition=%cond1
      ROOT %while.2 = f32[6,3] while(%while.1), body=%loop2, condition=%cond2
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());
  // Computations refer to: %foo (x1), %cond1, %cond2, %loop1, %loop2, %entry.
  EXPECT_EQ(module->computation_count(), 6);
}

TEST_P(ShardyXLATest, SharedWhileComputation) {
  const char* const hloString = R"(
    HloModule module

    %foo {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] multiply(arg, arg)
      ROOT result = f32[6,3] copy(%multiply)
    }

    %cond {
      %arg = f32[6,3] parameter(0)
      %dot = f32[] dot(%arg, %arg),
        lhs_contracting_dims={0,1}, rhs_contracting_dims={0,1}
      ROOT %compare = pred[] compare(%dot, %dot), direction=LT
    }

    %loop {
      %arg = f32[6,3] parameter(0)
      %multiply = f32[6,3] call(%arg), to_apply=%foo
      %add = f32[6,3] add(multiply, multiply)
      ROOT result = f32[6,3] copy(%add)
    }

    ENTRY %entry {
      %p0 = f32[6,3] parameter(0), sharding={devices=[2,1]<=[2]}
      %while.1 = f32[6,3] while(%p0), body=%loop, condition=%cond
      ROOT %while.2 = f32[6,3] while(%while.1), body=%loop, condition=%cond
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());
  // Computations refer to: %foo (x1), %cond (x2), %loop (x2), %entry.
  EXPECT_EQ(module->computation_count(), 6);
}

TEST_P(ShardyXLATest, CostantSplitter) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %constant_splitter {
      %p0 = f32[8,8] parameter(0), sharding={devices=[2,2]<=[4]}
      %constant = f32[] constant(3.14)
      %broadcast = f32[8,16] broadcast(%constant), dimensions={}
      %dot = f32[8,8] dot(%broadcast, %broadcast),
        lhs_contracting_dims={1}, rhs_contracting_dims={1}
      ROOT %add = f32[8,8] add(%p0, %dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  HloInstruction* dot = FindInstruction(module.get(), xla::HloOpcode::kDot);

  // The two operands of the dot are different constant expressions (constant
  // and broadcast).
  EXPECT_EQ(dot->operand_count(), 2);
  EXPECT_EQ(dot->operand(0)->opcode(), HloOpcode::kBroadcast);
  EXPECT_EQ(dot->operand(1)->opcode(), HloOpcode::kBroadcast);
  EXPECT_NE(dot->operand(0), dot->operand(1));
  EXPECT_THAT(dot->operand(0),
              op::Sharding("{devices=[2,1,2]<=[4] last_tile_dim_replicate}"));
  EXPECT_THAT(
      dot->operand(1),
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));

  EXPECT_EQ(dot->operand(0)->operand(0)->opcode(), HloOpcode::kConstant);
  EXPECT_EQ(dot->operand(1)->operand(0)->opcode(), HloOpcode::kConstant);

  // Constants with identical shardings are expected to be merged.
  // TODO(tomnatan): Uncomment this test once sdy pun bumped (3/31/25).
  // EXPECT_EQ(dot->operand(0)->operand(0), dot->operand(1)->operand(0));
}

TEST_P(ShardyXLATest, Dot) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[8,256,128] parameter(0)
      %p1 = f32[8,128,512] parameter(1)
      %p2 = f32[8,128] parameter(2)

      %dot0 = f32[8,512,256] dot(%p1, %p0),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={1}, rhs_contracting_dims={2}
      %dot1 = f32[8,256,512] dot(%p0, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
      %dot2 = f32[8,256] dot(%p0, %p2),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
      %dot3 = f32[8,256,512] dot(%p0, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1},
        sharding={devices=[2,2,2]<=[8]}

      ROOT %tuple = (f32[8,512,256], f32[8,256,512], f32[8,256], f32[8,256,512])
        tuple(%dot0, %dot1, %dot2, %dot3)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,2,1,2]<=[8] last_tile_dim_replicate}"));
  EXPECT_THAT(
      module->entry_computation()->parameter_instruction(1),
      op::Sharding(
          "{devices=[2,1,2,2]<=[2,2,2]T(0,2,1) last_tile_dim_replicate}"));
  EXPECT_THAT(module->entry_computation()->parameter_instruction(2),
              op::Sharding("{devices=[2,1,4]<=[8] last_tile_dim_replicate}"));

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Sharding("{{devices=[2,2,2]<=[2,2,2]T(0,2,1)}, "
                   "{devices=[2,2,2]<=[8]}, {devices=[2,2,2]<=[8] "
                   "last_tile_dim_replicate}, {devices=[2,2,2]<=[8]}}"));
}

TEST_P(ShardyXLATest, DotTiledBatchDim) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[8,256,512] parameter(0)
      %p1 = f32[8,512,128] parameter(1)

      %add = f32[8,256,512] add(%p0, %p0)
      %dot = f32[8,256,128] dot(%add, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
      %res = f32[8,32768] reshape(%dot), sharding={devices=[2,2]<=[4]}

      ROOT %tuple = (f32[8,32768]) tuple(%res)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,2,1]<=[4]}"));
  EXPECT_THAT(module->entry_computation()->parameter_instruction(1),
              op::Sharding("{devices=[2,1,1,2]<=[4] last_tile_dim_replicate}"));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,2]<=[4]}"));
}

TEST_P(ShardyXLATest, DotMergeOperands1) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[8,256,512] parameter(0),
        sharding={devices=[2,2,1,2]<=[8] last_tile_dim_replicate}
      %p1 = f32[8,128,512] parameter(1),
        sharding={devices=[2,2,1,2]<=[2,2,2]T(0,2,1) last_tile_dim_replicate}
      %dot = f32[8,256,128] dot(%p0, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={2}
      ROOT %copy = f32[8,256,128] copy(%dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,2,1,2]<=[8] last_tile_dim_replicate}"));
  EXPECT_THAT(
      module->entry_computation()->parameter_instruction(1),
      op::Sharding(
          "{devices=[2,2,1,2]<=[2,2,2]T(0,2,1) last_tile_dim_replicate}"));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,2,2]<=[8]}"));
}

TEST_P(ShardyXLATest, DotMergeOperands2) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[8,256,512] parameter(0), sharding={devices=[2,2,2]<=[8]}
      %p1 = f32[8,128,512] parameter(1), sharding={devices=[2,2,2]<=[8]}
      %dot = f32[8,256,128] dot(%p0, %p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={2}
      ROOT %copy = f32[8,256,128] copy(%dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,2,2]<=[8]}"));
  EXPECT_THAT(module->entry_computation()->parameter_instruction(1),
              op::Sharding("{devices=[2,2,2]<=[8]}"));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,2,1,2]<=[8] last_tile_dim_replicate}"));
}

TEST_F(ShardyXLATestV2Only, DotMergeOperands3) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[256,512] parameter(0), sharding={devices=[2,4]<=[8]}
      %p1 = f32[128,512] parameter(1), sharding={devices=[4,2]<=[2,2,2]T(2,1,0)}
      %dot = f32[256,128] dot(%p0, %p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={1}
      ROOT %copy = f32[256,128] copy(%dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,4]<=[8]}"));
  EXPECT_THAT(module->entry_computation()->parameter_instruction(1),
              op::Sharding("{devices=[4,2]<=[2,2,2]T(2,1,0)}"));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,4]<=[2,2,2]T(0,2,1)}"));
}

TEST_P(ShardyXLATest, BackwardDotFromContracting) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %conv {
      %p0 = f32[8,256,512] parameter(0), sharding={devices=[2,2,2]<=[8]}
      %p1 = f32[8,128,512] parameter(1)
      %copy1 = f32[8,128,512] copy(%p1)
      %dot = f32[8,256,128] dot(%p0, %copy1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={2},
        sharding={devices=[2,1,2,2]<=[8] last_tile_dim_replicate}
      ROOT %copy = f32[8,256,128] copy(%dot)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,2,2]<=[8]}"));
  EXPECT_THAT(module->entry_computation()->parameter_instruction(1),
              op::Sharding("{devices=[2,2,2]<=[8]}"));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{devices=[2,1,2,2]<=[8] last_tile_dim_replicate}"));
}

TEST_P(ShardyXLATest, EntryComputationLayoutSingleResult) {
  const char* const hloString = R"(
    HloModule module, entry_computation_layout={(f32[3,8,32,4]{2,1,3,0:T(8,128)},f32[3,8,32,4]{2,1,3,0:T(8,128)})->f32[3,8,32,4]{2,1,3,0:T(8,128)}}

    ENTRY %entry {
      %p0 = f32[3,8,32,4] parameter(0)
      %p1 = f32[3,8,32,4] parameter(1)
      %copy.p0 = f32[3,8,32,4] copy(%p0)
      %copy.p1 = f32[3,8,32,4] copy(%p1)
      %add = f32[3,8,32,4] add(%copy.p0, %copy.p1), sharding={devices=[2,1,1,1]<=[2]}
      ROOT %result = f32[3,8,32,4] copy(%add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(
      module->entry_computation_layout().ToString(),
      "(f32[3,8,32,4]{2,1,3,0:T(8,128)}, "
      "f32[3,8,32,4]{2,1,3,0:T(8,128)})->f32[3,8,32,4]{2,1,3,0:T(8,128)}");
}

TEST_P(ShardyXLATest, EntryComputationLayoutNestedTuple) {
  const char* const hloString = R"(
    HloModule module, entry_computation_layout={((f32[4,2]{0,1:T(2,128)},(f32[4,2]{0,1:T(2,128)},f32[4,2]{0,1:T(2,128)})),f32[4,2]{0,1:T(2,128)})->((f32[4,2]{0,1:T(2,128)},(f32[4,2]{0,1:T(2,128)},f32[4,2]{0,1:T(2,128)})),f32[4,2]{0,1:T(2,128)})}

    ENTRY %main {
      %p0 = (f32[4,2], (f32[4,2], f32[4,2])) parameter(0)
      %p1 = f32[4,2] parameter(1)
      ROOT %result = ((f32[4,2], (f32[4,2], f32[4,2])), f32[4,2]) tuple(%p0, %p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(f32[4,2]{0,1:T(2,128)}, f32[4,2]{0,1:T(2,128)}, "
            "f32[4,2]{0,1:T(2,128)}, "
            "f32[4,2]{0,1:T(2,128)})->(f32[4,2]{0,1:T(2,128)}, "
            "f32[4,2]{0,1:T(2,128)}, f32[4,2]{0,1:T(2,128)}, "
            "f32[4,2]{0,1:T(2,128)})");
}

TEST_P(ShardyXLATest, EntryComputationLayoutMissingLayout) {
  const char* const hloString = R"(
    HloModule module, entry_computation_layout={(f32[3,8,32,4]{2,1,3,0:T(8,128)},f32[3,8,32,4])->f32[3,8,32,4]}

    ENTRY %entry {
      %p0 = f32[3,8,32,4] parameter(0)
      %p1 = f32[3,8,32,4] parameter(1)
      %copy.p0 = f32[3,8,32,4] copy(%p0)
      %copy.p1 = f32[3,8,32,4] copy(%p1)
      %add = f32[3,8,32,4] add(%copy.p0, %copy.p1), sharding={devices=[2,1,1,1]<=[2]}
      ROOT %result = f32[3,8,32,4] copy(%add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(f32[3,8,32,4]{2,1,3,0:T(8,128)}, "
            "f32[3,8,32,4]{3,2,1,0})->f32[3,8,32,4]{3,2,1,0}");
}

TEST_P(ShardyXLATest, InputOutputAliasConfigSingleResult) {
  const char* const hloString = R"(
    HloModule module, input_output_alias={ {}: (1, {}, may-alias) }

    ENTRY %entry {
      %p0 = f32[3,8,32,4] parameter(0)
      %p1 = f32[3,8,32,4] parameter(1)
      %add = f32[3,8,32,4] add(%p0, %p1)
      ROOT %result = f32[3,8,32,4] copy(%add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (1, {}, may-alias)");
}

TEST_P(ShardyXLATest, InputOutputAliasConfigSingleResultNestedParams) {
  const char* const hloString = R"(
    HloModule module, input_output_alias={ {}: (0, {1}, may-alias) }

    ENTRY %entry {
      %p0 = (f32[4,2], f32[4,2]) parameter(0)
      %get-tuple-element.0 = f32[4,2] get-tuple-element((f32[4,2], f32[4,2]) %p0), index=0
      %get-tuple-element.1 = f32[4,2] get-tuple-element((f32[4,2], f32[4,2]) %p0), index=1
      %add = f32[4,2] add(%get-tuple-element.0, %get-tuple-element.1)
      ROOT %result = f32[4,2] copy(%add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (1, {}, may-alias)");
}

TEST_P(ShardyXLATest, InputOutputAliasConfigNestedResultAndParams) {
  const char* const hloString = R"(
    HloModule module, input_output_alias={ {0, 1, 0}: (0, {1, 0}, may-alias), {1}: (1, {}, may-alias) }

    ENTRY %main {
      %p0 = (f32[4,2], (f32[4,2], f32[4,2])) parameter(0)
      %p1 = f32[4,2] parameter(1)
      ROOT %result = ((f32[4,2], (f32[4,2], f32[4,2])), f32[4,2]) tuple(%p0, %p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{1}: (1, {}, may-alias), {3}: (3, {}, may-alias)");
}

TEST_P(ShardyXLATest, BufferDonorConfigSingleResult) {
  const char* const hloString = R"(
    HloModule module, buffer_donor={ (1, {}) }

    ENTRY %entry {
      %p0 = f32[3,8,32,4] parameter(0)
      %p1 = f32[3,8,32,4] parameter(1)
      %add = f32[3,8,32,4] add(%p0, %p1)
      ROOT %result = f32[3,8,32,4] copy(%add)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(1, {})");
}

TEST_P(ShardyXLATest, BufferDonorConfigNestedTuple) {
  const char* const hloString = R"(
    HloModule module, buffer_donor={ (0, {0}), (0, {1, 1}) }

    ENTRY %main {
      %p0 = (f32[4,2], (f32[4,2], f32[4,2])) parameter(0)
      %p1 = f32[4,2] parameter(1)
      ROOT %result = ((f32[4,2], (f32[4,2], f32[4,2])), f32[4,2]) tuple(%p0, %p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(0, {}), (2, {})");
}

TEST_P(ShardyXLATest, ShardingCustomCall) {
  const char* const hloString = R"(
    HloModule module
    ENTRY %main {
      %p0 = f32[8,8] parameter(0), sharding={devices=[2,1]<=[2]}
      %annotate = f32[8,8] custom-call(%p0), custom_call_target="Sharding",
        sharding={devices=[1,2]<=[2]}
      ROOT %add = f32[8,8] add(%p0, %annotate)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->parameter_instruction(0),
              op::Sharding("{devices=[2,1]<=[2]}"));
  // Sharding custom-call is converted into copy instruction.
  EXPECT_THAT(module->entry_computation()->root_instruction()->operand(1),
              op::Copy());
}

TEST_F(ShardyXLATestV2Only, RngBitGenerator) {
  const char* const hloString = R"(
    HloModule module

    ENTRY main {
      state.1 = u64[8]{0} parameter(0), sharding={devices=[8,4]<=[32] last_tile_dim_replicate}
      state.2 = u64[8]{0} add(state.1, state.1), sharding={devices=[2,16]<=[32] last_tile_dim_replicate}
      rng.1 = u32[512,256] rng-bit-generator(state.1), algorithm=rng_default, sharding={devices=[16,2]<=[32]}
      rng.2 = (u64[8]{0}, u32[512,256]) rng-bit-generator(state.2), algorithm=rng_default, sharding={{devices=[4,8]<=[32] last_tile_dim_replicate}, {devices=[8,4]<=[32]}}
      gte = u32[512,256] get-tuple-element(rng.2), index=1
      ROOT tuple = (u32[512,256], u32[512,256]) tuple(rng.1, gte)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Sharding("{{devices=[16,2]<=[32]}, {devices=[8,4]<=[32]}}"));
}

TEST_P(ShardyXLATest, WhileWithFreeVariables) {
  const char* const hloString = R"(
    HloModule main, entry_computation_layout={(f32[32,96]{1,0}, f32[32,96]{1,0})->f32[32,96]{1,0}}

    %region_0.7 (arg_tuple.8: (f32[32,96], s32[], s32[], s32[], f32[32,96])) -> (f32[32,96], s32[], s32[], s32[], f32[32,96]) {
      %arg_tuple.8 = (f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) parameter(0)
      %get-tuple-element.9 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.8), index=0
      %get-tuple-element.13 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.8), index=4
      %add.15 = f32[32,96]{1,0} add(f32[32,96]{1,0} %get-tuple-element.9, f32[32,96]{1,0} %get-tuple-element.13)
      %get-tuple-element.10 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.8), index=1
      %get-tuple-element.12 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.8), index=3
      %add.14 = s32[] add(s32[] %get-tuple-element.10, s32[] %get-tuple-element.12)
      %get-tuple-element.11 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.8), index=2
      ROOT %tuple.16 = (f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) tuple(f32[32,96]{1,0} %add.15, s32[] %add.14, s32[] %get-tuple-element.11, s32[] %get-tuple-element.12, f32[32,96]{1,0} %get-tuple-element.13)
    }

    %region_1.17 (arg_tuple.18: (f32[32,96], s32[], s32[], s32[], f32[32,96])) -> pred[] {
      %arg_tuple.18 = (f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) parameter(0)
      %get-tuple-element.19 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.18), index=0
      %get-tuple-element.22 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.18), index=3
      %get-tuple-element.23 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.18), index=4
      %get-tuple-element.20 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.18), index=1
      %get-tuple-element.21 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %arg_tuple.18), index=2
      ROOT %compare.24 = pred[] compare(s32[] %get-tuple-element.20, s32[] %get-tuple-element.21), direction=LT
    }

    ENTRY %main.30 (Arg_0.1: f32[32,96], Arg_1.1: f32[32,96]) -> f32[32,96] {
      %Arg_0.1 = f32[32,96]{1,0} parameter(0), sharding={devices=[2,2]<=[4]}
      %constant.3 = s32[] constant(0)
      %constant.5 = s32[] constant(32)
      %constant.4 = s32[] constant(1)
      %Arg_1.1 = f32[32,96]{1,0} parameter(1), sharding={devices=[2,1,2]<=[4] last_tile_dim_replicate}
      %tuple.6 = (f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) tuple(f32[32,96]{1,0} %Arg_0.1, s32[] %constant.3, s32[] %constant.5, s32[] %constant.4, f32[32,96]{1,0} %Arg_1.1)
      %while.25 = (f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) while((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %tuple.6), condition=%region_1.17, body=%region_0.7
      %get-tuple-element.27 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %while.25), index=1
      %get-tuple-element.26 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], s32[], s32[], f32[32,96]{1,0}) %while.25), index=0
      %tuple.28 = (f32[32,96]{1,0}) tuple(f32[32,96]{1,0} %get-tuple-element.26)
      ROOT %get-tuple-element.29 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}) %tuple.28), index=0
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  HloInstruction* whileInst =
      FindInstruction(module.get(), xla::HloOpcode::kWhile);
  EXPECT_NE(whileInst, nullptr);
  // Verify that the sharding of parameter(1) hasn't changed.
  EXPECT_THAT(module->entry_computation()->parameter_instruction(1),
              op::Sharding("{devices=[2,1,2]<=[4] last_tile_dim_replicate}"));
  // Verify the sharding of the while, and specifically that the sharding of the
  // result that corresponds to parameter(1) is further sharded.
  EXPECT_THAT(whileInst, op::Sharding("{{devices=[2,2]<=[4]}, {replicated}, "
                                      "{devices=[2,2]<=[4]}}"));
}

TEST_P(ShardyXLATest, ShardMap) {
  const char* const hloString = R"(
    HloModule shard_map

    region_add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }

    xla.sdy.manual_computation_body.11 {
      Arg_0.12 = f32[2,8] parameter(0)
      add.14 = f32[2,8] add(Arg_0.12, Arg_0.12)
      Arg_1.13 = f32[8,32] parameter(1)
      dot.15 = f32[2,32] dot(add.14, Arg_1.13), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT all-reduce.16 = f32[2,32] all-reduce(dot.15), channel_id=1, replica_groups={{0,1},{2,3},{4,5},{6,7}}, use_global_device_ids=true, to_apply=region_add
    }

    ENTRY main {
      p0 = f32[8,16] parameter(0)
      p1 = f32[16,32] parameter(1)
      %custom-call.2 = (f32[2,8], f32[8,32]) custom-call(p0, p1), custom_call_target="xla.sdy.GlobalToLocalShape", frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<mesh<[\"a\"=4, \"b\"=2]>, [{\"a\"}, {\"b\"}]>, <mesh<[\"a\"=4, \"b\"=2]>, [{\"b\"}, {}], replicated={\"a\"}>]>",xla.sdy.manual_axes="#sdy<manual_axes{\"a\", \"b\"}>"}
      %get-tuple-element.2 = f32[2,8] get-tuple-element(%custom-call.2), index=0
      %get-tuple-element.3 = f32[8,32] get-tuple-element(%custom-call.2), index=1
      %call.1 = f32[2,32] call(%get-tuple-element.2, %get-tuple-element.3), to_apply=xla.sdy.manual_computation_body.11
      ROOT %custom-call.3 = f32[8,32] custom-call(%call.1), custom_call_target="xla.sdy.LocalToGlobalShape", frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"a\", \"b\"}>",xla.sdy.out_shardings="#sdy.sharding_per_value<[<mesh<[\"a\"=4, \"b\"=2]>, [{\"a\"}, {}], replicated={\"b\"}>]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  // The entry computation, the region_add for the all-reduce, and the
  // shmap_body.
  EXPECT_EQ(module->computation_count(), 3);
  EXPECT_TRUE(FindInstruction(module.get(), xla::HloOpcode::kCall));

  auto* dot = FindInstruction(module.get(), xla::HloOpcode::kDot);
  EXPECT_NE(dot, nullptr);
  EXPECT_TRUE(dot->has_sharding());
  EXPECT_TRUE(dot->sharding().IsManual());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(root->IsCustomCall("SPMDShardToFullShape"));
  EXPECT_THAT(root,
              op::Sharding("{devices=[4,1,2]<=[8] last_tile_dim_replicate}"));
}

TEST_P(ShardyXLATest, DeduplicateManualComputations) {
  const char* const hloString = R"(
    HloModule sdy_dedup_manual_comp,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2]>}}

    xla.sdy.manual_computation_body {
      %arg0 = f32[4,8] parameter(0)
      ROOT %add = f32[4,8] add(%arg0, %arg0)
    }

    xla.sdy.manual_computation_body.1 {
      %arg0 = f32[4,8] parameter(0)
      ROOT %mul = f32[4,8] multiply(%arg0, %arg0)
    }

    ENTRY %main {
      %p0 = f32[8,8] parameter(0),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %p1 = f32[8,8] parameter(1),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %p2 = f32[4,8] parameter(2),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{}, {}]>"}
      %p3 = f32[4,8] parameter(3),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{}, {}]>"}
      %p4 = f32[8,8] parameter(4),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}

      // Call 0: manual_axes={"a"}, propagated sharding=[{"a"}, {"b"}].
      %g2l.0 = (f32[4,8]) custom-call(%p0), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local.0 = f32[4,8] get-tuple-element(%g2l.0), index=0
      %call.0 = f32[4,8] call(%local.0), to_apply=xla.sdy.manual_computation_body
      %l2g.0 = f32[8,8] custom-call(%call.0), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>"
        }

      // Call 1: same manual_axes={"a"} and propagated sharding as Call 0 ->
      // deduplicated with Call 0.
      %g2l.1 = (f32[4,8]) custom-call(%p1), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local.1 = f32[4,8] get-tuple-element(%g2l.1), index=0
      %call.1 = f32[4,8] call(%local.1), to_apply=xla.sdy.manual_computation_body
      %l2g.1 = f32[8,8] custom-call(%call.1), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>"
        }

      // Call 2: same manual_axes={"a"}, different propagated sharding=[{}, {}]
      // -> not deduplicated.
      %g2l.2 = (f32[4,8]) custom-call(%p2), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{}, {?}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local.2 = f32[4,8] get-tuple-element(%g2l.2), index=0
      %call.2 = f32[4,8] call(%local.2), to_apply=xla.sdy.manual_computation_body
      %l2g.2 = f32[4,8] custom-call(%call.2), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{}, {?}]>]>"
        }

      // Call 3: different manual_axes={"b"} with same sharding=[{}, {}] as
      // Call 2 -> not deduplicated.
      %g2l.3 = (f32[4,8]) custom-call(%p3), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{}, {?}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"b\"}>"
        }
      %local.3 = f32[4,8] get-tuple-element(%g2l.3), index=0
      %call.3 = f32[4,8] call(%local.3), to_apply=xla.sdy.manual_computation_body
      %l2g.3 = f32[4,8] custom-call(%call.3), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"b\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{}, {?}]>]>"
        }

      // Call 4: different original body with same signature, manual_axes={"a"},
      // and propagated sharding as Call 0 -> not deduplicated.
      %g2l.4 = (f32[4,8]) custom-call(%p4), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local.4 = f32[4,8] get-tuple-element(%g2l.4), index=0
      %call.4 = f32[4,8] call(%local.4), to_apply=xla.sdy.manual_computation_body.1
      %l2g.4 = f32[8,8] custom-call(%call.4), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {?}]>]>"
        }

      ROOT %out = (f32[8,8], f32[8,8], f32[4,8], f32[4,8], f32[8,8]) tuple(%l2g.0, %l2g.1, %l2g.2, %l2g.3, %l2g.4)
    })";
  const char* const expected = R"(
  // CHECK: %[[BODY0:xla\.sdy\.inlinable_manual_computation_body[^ ]*]] (
  // CHECK-NEXT: %{{.*}} = f32[4,8] parameter(0), sharding={devices=[1,2,2]<=[2,2]T(1,0) last_tile_dims={manual}}
  // CHECK-NEXT: ROOT %{{.*}} = f32[4,8] add({{.*}}), sharding={devices=[1,2,2]<=[2,2]T(1,0) last_tile_dims={manual}}
  //
  // CHECK: %[[BODY1:xla\.sdy\.inlinable_manual_computation_body[^ ]*]] (
  // CHECK-NEXT: %{{.*}} = f32[4,8] parameter(0), sharding={devices=[1,1,2,2]<=[4] last_tile_dims={manual, replicated}}
  // CHECK-NEXT: ROOT %{{.*}} = f32[4,8] add({{.*}}), sharding={devices=[1,1,2,2]<=[4] last_tile_dims={manual, replicated}}
  //
  // CHECK: %[[BODY2:xla\.sdy\.inlinable_manual_computation_body[^ ]*]] (
  // CHECK-NEXT: %{{.*}} = f32[4,8] parameter(0), sharding={devices=[1,1,2,2]<=[2,2]T(1,0) last_tile_dims={manual, replicated}}
  // CHECK-NEXT: ROOT %{{.*}} = f32[4,8] add({{.*}}), sharding={devices=[1,1,2,2]<=[2,2]T(1,0) last_tile_dims={manual, replicated}}
  //
  // CHECK: %[[BODY3:xla\.sdy\.inlinable_manual_computation_body[^ ]*]] (
  // CHECK-NEXT: %{{.*}} = f32[4,8] parameter(0), sharding={devices=[1,2,2]<=[2,2]T(1,0) last_tile_dims={manual}}
  // CHECK-NEXT: ROOT %{{.*}} = f32[4,8] multiply({{.*}}), sharding={devices=[1,2,2]<=[2,2]T(1,0) last_tile_dims={manual}}
  //
  // CHECK-NOT: xla.sdy.inlinable_manual_computation_body
  // CHECK: ENTRY %main
  // CHECK: call({{.*}}), to_apply=%[[BODY0]]
  // CHECK: call({{.*}}), to_apply=%[[BODY0]]
  // CHECK: call({{.*}}), to_apply=%[[BODY1]]
  // CHECK: call({{.*}}), to_apply=%[[BODY2]]
  // CHECK: call({{.*}}), to_apply=%[[BODY3]]
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());
  // Computations: 4 deduplicated bodies (Call 0 & 1 share one) + ENTRY.
  EXPECT_EQ(module->computation_count(), 5);
  EXPECT_THAT(
      RunFileCheck(module->ToString(
                       HloPrintOptions{}.set_include_layout_in_shapes(false)),
                   expected),
      IsOkAndHolds(true));
}

// Be able to handle an empty computation layout and input_output_alias_config.
TEST_P(ShardyXLATest, EmptyModule) {
  const char* const hloString = R"(
    HloModule pjit_f, entry_computation_layout={()->()}, num_partitions=2

    ENTRY %main.2 () -> () {
      ROOT %tuple.1 = () tuple()
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->entry_computation_layout().ToString(), "()->()");
  EXPECT_EQ(module->input_output_alias_config().ToShortString(), "");
}

// Due to the module having `xla.sdy.use_tuple_args`, this means the output HLO
// has to have a single tuple param that wraps the flattened parameters. Check
// we can handle this. Specifically for:
// - input_output_alias
// - entry_computation_layout
// - buffer_donor
TEST_P(ShardyXLATest, TestUseTuplesTrue) {
  const char* const hloString = R"(
    HloModule pjit_f, buffer_donor={ (1, {}) }, input_output_alias={ {}: (2, {}, must-alias) }, entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, f32[8,32]{1,0:T(8,128)})->f32[8,32]{1,0:T(8,128)}}, allow_spmd_sharding_propagation_to_parameters={false,false,false}, num_partitions=8, frontend_attributes={xla.sdy.use_tuple_args="t"}

    ENTRY %main.7 (Arg_0.1: f32[8,16], Arg_1.1: f32[16,32], Arg_2.3: f32[8,32]) -> f32[8,32] {
      %Arg_0.1 = f32[8,16]{1,0} parameter(0)
      %Arg_1.1 = f32[16,32]{1,0} parameter(1)
      %dot.4 = f32[8,32]{1,0} dot(f32[8,16]{1,0} %Arg_0.1, f32[16,32]{1,0} %Arg_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %Arg_2.3 = f32[8,32]{1,0} parameter(2)
      ROOT %add.5 = f32[8,32]{1,0} add(f32[8,32]{1,0} %dot.4, f32[8,32]{1,0} %Arg_2.3)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->entry_computation()->parameter_instructions().size(), 1);
  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(0, {1})");
  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (0, {2}, must-alias)");
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "((f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, "
            "f32[8,32]{1,0:T(8,128)}))->f32[8,32]{1,0:T(8,128)}");
}

// Even with no layout set (just the shapes specified with no layout), we should
// still wrap the entry computation layout into a tuple.
TEST_P(ShardyXLATest, TestUseTuplesTrueNoSetLayout) {
  const char* const hloString = R"(
    HloModule pjit_f, allow_spmd_sharding_propagation_to_parameters={false,false,false}, num_partitions=8, frontend_attributes={xla.sdy.use_tuple_args="t"}

    ENTRY %main.7 (Arg_0.1: f32[8,16], Arg_1.1: f32[16,32], Arg_2.3: f32[8,32]) -> f32[8,32] {
      %Arg_0.1 = f32[8,16] parameter(0)
      %Arg_1.1 = f32[16,32] parameter(1)
      %dot.4 = f32[8,32] dot(f32[8,16]{1,0} %Arg_0.1, f32[16,32]{1,0} %Arg_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %Arg_2.3 = f32[8,32] parameter(2)
      ROOT %add.5 = f32[8,32] add(f32[8,32] %dot.4, f32[8,32] %Arg_2.3)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  // Parser sets a default layout, so we need to clear it.
  ProgramShape shape = module->entry_computation_layout().ComputeProgramShape();
  for (int i = 0; i < shape.parameters_size(); ++i) {
    shape.mutable_parameters(i)->clear_layout();
  }
  shape.mutable_result()->clear_layout();
  *module->mutable_entry_computation_layout() =
      ComputationLayout(shape, /*ignore_layouts=*/false);
  ASSERT_FALSE(module->entry_computation_layout().AnyLayoutSet());

  runShardyWithStablehloImport(module.get());

  EXPECT_EQ(module->entry_computation()->parameter_instructions().size(), 1);
  EXPECT_FALSE(module->entry_computation_layout().AnyLayoutSet());
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "((f32[8,16], f32[16,32], f32[8,32]))->f32[8,32]");
}

TEST_P(ShardyXLATest, TestRunShardingPropagationFalseUseTuplesFalse) {
  const char* const hloString = R"(
    HloModule pjit_f, buffer_donor={ (1, {}) }, input_output_alias={ {}: (2, {}, must-alias) }, entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, f32[8,32]{1,0:T(8,128)})->f32[8,32]{1,0:T(8,128)}}, allow_spmd_sharding_propagation_to_parameters={false,false,false}, num_partitions=8

    ENTRY %main.7 (Arg_0.1: f32[8,16], Arg_1.1: f32[16,32], Arg_2.3: f32[8,32]) -> f32[8,32] {
      %Arg_0.1 = f32[8,16]{1,0} parameter(0)
      %Arg_1.1 = f32[16,32]{1,0} parameter(1)
      %dot.4 = f32[8,32]{1,0} dot(f32[8,16]{1,0} %Arg_0.1, f32[16,32]{1,0} %Arg_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %Arg_2.3 = f32[8,32]{1,0} parameter(2)
      ROOT %add.5 = f32[8,32]{1,0} add(f32[8,32]{1,0} %dot.4, f32[8,32]{1,0} %Arg_2.3)
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/false,
                               /*expectChanged=*/false);

  EXPECT_EQ(module->entry_computation()->parameter_instructions().size(), 3);
  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(1, {})");
  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (2, {}, must-alias)");
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, "
            "f32[8,32]{1,0:T(8,128)})->f32[8,32]{1,0:T(8,128)}");
}

TEST_P(ShardyXLATest, TestRunShardingPropagationFalseUseTuplesTrue) {
  const char* const hloString = R"(
    HloModule pjit_f, buffer_donor={ (1, {}) }, input_output_alias={ {}: (2, {}, must-alias) }, entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, f32[8,32]{1,0:T(8,128)})->f32[8,32]{1,0:T(8,128)}}, allow_spmd_sharding_propagation_to_parameters={false,false,false}, num_partitions=8, frontend_attributes={xla.sdy.use_tuple_args="t"}

    ENTRY %main.7 (Arg_0.1: f32[8,16], Arg_1.1: f32[16,32], Arg_2.3: f32[8,32]) -> f32[8,32] {
      %Arg_0.1 = f32[8,16]{1,0} parameter(0)
      %Arg_1.1 = f32[16,32]{1,0} parameter(1)
      %dot.4 = f32[8,32]{1,0} dot(f32[8,16]{1,0} %Arg_0.1, f32[16,32]{1,0} %Arg_1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %Arg_2.3 = f32[8,32]{1,0} parameter(2)
      ROOT %add.5 = f32[8,32]{1,0} add(f32[8,32]{1,0} %dot.4, f32[8,32]{1,0} %Arg_2.3)
    })";
  const char* const expected = R"(
  // CHECK:       HloModule pjit_f,
  // CHECK-SAME:    input_output_alias={ {}: (0, {2}, must-alias) },
  // CHECK-SAME:    buffer_donor={ (0, {1}) },
  // CHECK-SAME:    entry_computation_layout={((f32[8,16]{1,0:T(8,128)}, f32[16,32]{1,0:T(8,128)}, f32[8,32]{1,0:T(8,128)}))->f32[8,32]{1,0:T(8,128)}},
  // CHECK-SAME:    allow_spmd_sharding_propagation_to_parameters={false,false,false}, num_partitions=8
  //
  // CHECK:       ENTRY %main.1 (arg_tuple.1: (f32[8,16], f32[16,32], f32[8,32])) -> f32[8,32] {
  // CHECK-NEXT:    %arg_tuple.1 = (f32[8,16], f32[16,32], f32[8,32]) parameter(0)
  // CHECK-NEXT:    %get-tuple-element.3 = f32[8,16] get-tuple-element(%arg_tuple.1), index=0
  // CHECK-NEXT:    %get-tuple-element.4 = f32[16,32] get-tuple-element(%arg_tuple.1), index=1
  // CHECK-NEXT:    %dot.1 = f32[8,32] dot(%get-tuple-element.3, %get-tuple-element.4), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  // CHECK-NEXT:    %get-tuple-element.5 = f32[8,32] get-tuple-element(%arg_tuple.1), index=2
  // CHECK-NEXT:    ROOT %add.1 = f32[8,32] add(%dot.1, %get-tuple-element.5)
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/false);
  EXPECT_TRUE(*RunFileCheck(
      module->ToString(HloPrintOptions{}.set_include_layout_in_shapes(false)),
      expected));
}

TEST_P(ShardyXLATest, ShardyGenerateDeviceLocalCodeNotUseTupleArgs) {
  const char* const hloString = R"(
    HloModule pjit_f, buffer_donor={ (1, {}) }, input_output_alias={ {}: (0, {}, must-alias) }, entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[8,16]{1,0:T(8,128)})->f32[8,16]{1,0:T(8,128)}}, num_partitions=8

    ENTRY %main (Arg_0: f32[8,16], Arg_1: f32[8,16]) -> f32[8,16] {
      %Arg_0 = f32[8,16]{1,0} parameter(0), sharding={devices=[2,4]<=[8]}
      %Arg_1 = f32[8,16]{1,0} parameter(1), sharding={devices=[2,1,4]<=[8] last_tile_dim_replicate}
      ROOT %add = f32[8,16]{1,0} add(%Arg_0, %Arg_1), sharding={devices=[2,4]<=[8]}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(module->entry_computation()->parameter_instructions().size(), 2);
  ASSERT_EQ(module->spmd_parameters_shardings().size(), 2);
  EXPECT_EQ(module->spmd_parameters_shardings()[0],
            HloSharding::IotaTile({2, 4}));
  EXPECT_EQ(module->spmd_parameters_shardings()[1],
            HloSharding::PartialTile(TileAssignment({2, 1, 4})));
  EXPECT_EQ(module->spmd_output_sharding(), HloSharding::IotaTile({2, 4}));
  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(1, {})");
  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (0, {}, must-alias)");
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(f32[4,4]{1,0:T(8,128)}, "
            "f32[4,16]{1,0:T(8,128)})->f32[4,4]{1,0:T(8,128)}");
}

TEST_P(ShardyXLATest, ShardyGenerateDeviceLocalCodeUseTupleArgs) {
  const char* const hloString = R"(
    HloModule pjit_f, buffer_donor={ (1, {}) }, input_output_alias={ {}: (0, {}, must-alias) }, entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[8,16]{1,0:T(8,128)})->f32[8,16]{1,0:T(8,128)}}, num_partitions=8, frontend_attributes={xla.sdy.use_tuple_args="t"}

    ENTRY %main (Arg_0: f32[8,16], Arg_1: f32[8,16]) -> f32[8,16] {
      %Arg_0 = f32[8,16]{1,0} parameter(0), sharding={devices=[2,4]<=[8]}
      %Arg_1 = f32[8,16]{1,0} parameter(1), sharding={devices=[2,1,4]<=[8] last_tile_dim_replicate}
      ROOT %add = f32[8,16]{1,0} add(%Arg_0, %Arg_1), sharding={devices=[2,4]<=[8]}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(module->entry_computation()->parameter_instructions().size(), 1);
  ASSERT_EQ(module->spmd_parameters_shardings().size(), 1);
  ASSERT_TRUE(module->spmd_parameters_shardings()[0].IsTuple());
  ASSERT_EQ(module->spmd_parameters_shardings()[0].tuple_elements().size(), 2);
  EXPECT_EQ(module->spmd_parameters_shardings()[0].tuple_elements()[0],
            HloSharding::IotaTile({2, 4}));
  EXPECT_EQ(module->spmd_parameters_shardings()[0].tuple_elements()[1],
            HloSharding::PartialTile(TileAssignment({2, 1, 4})));
  EXPECT_EQ(module->spmd_output_sharding(), HloSharding::IotaTile({2, 4}));
  EXPECT_EQ(module->buffer_donor_config().ToShortString(), "(0, {1})");
  EXPECT_EQ(module->input_output_alias_config().ToShortString(),
            "{}: (0, {0}, must-alias)");
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "((f32[4,4]{1,0:T(8,128)}, "
            "f32[4,16]{1,0:T(8,128)}))->f32[4,4]{1,0:T(8,128)}");
}

TEST_P(ShardyXLATest, ShardyGenerateDeviceLocalCodeCanonicalizeLayout) {
  const char* const hloString = R"(
    HloModule pjit_f,
      entry_computation_layout={(f32[8,16]{1,0:T(8,128)}, f32[8,16]{0,1:T(8,128)}, f32[8,16]{0,1:T(8,128)})->(f32[8,16]{1,0:T(8,128)}, f32[8,16]{0,1:T(8,128)})},
      allow_spmd_sharding_propagation_to_parameters={false,false,true},
      allow_spmd_sharding_propagation_to_output={false,false},
      num_partitions=8

    ENTRY %main (Arg_0: f32[8,16], Arg_1: f32[8,16], Arg_2: f32[8,16]) -> (f32[8,16], f32[8,16]) {
      %Arg_0 = f32[8,16]{1,0} parameter(0), sharding={devices=[2,4]<=[8]}
      %Arg_1 = f32[8,16]{0,1} parameter(1)
      %Arg_2 = f32[8,16]{0,1} parameter(2)
      %add_0 = f32[8,16]{1,0} add(%Arg_0, %Arg_2), sharding={devices=[2,4]<=[8]}
      ROOT %tuple = (f32[8,16]{1,0}, f32[8,16]{0,1}) tuple(%add_0, %Arg_1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  module->set_layout_canonicalization_callback(
      [](const HloModule& m)
          -> absl::StatusOr<std::pair<std::vector<Shape>, Shape>> {
        auto chooseCompactLayout = [](Shape shape) {
          *shape.mutable_layout() = LayoutUtil::MakeLayout(
              {1, 0}, {Tile({shape.dimensions(0), shape.dimensions(1)})});
          return shape;
        };
        std::vector<Shape> paramShapes;
        for (const HloInstruction* param :
             m.entry_computation()->parameter_instructions()) {
          paramShapes.push_back(chooseCompactLayout(param->shape()));
        }
        Shape resultShape = m.entry_computation()->root_instruction()->shape();
        for (Shape& subshape : *resultShape.mutable_tuple_shapes()) {
          subshape = chooseCompactLayout(subshape);
        }
        return std::make_pair(std::move(paramShapes), std::move(resultShape));
      });

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  // Arg_0, Arg_2 (via propagation), and output element 0 shapes changed from
  // f32[8,16] to f32[4,4], so their layouts are canonicalized to {1,0:T(4,4)}.
  // Arg_1 and output element 1 shapes did not change, so their preset
  // {0,1:T(8,128)} layouts are preserved.
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(f32[4,4]{1,0:T(4,4)}, f32[8,16]{0,1:T(8,128)}, "
            "f32[4,4]{1,0:T(4,4)})->(f32[4,4]{1,0:T(4,4)}, "
            "f32[8,16]{0,1:T(8,128)})");
}

void setCompactLeafLayouts(HloModule* module) {
  module->set_layout_canonicalization_callback(
      [](const HloModule& mod)
          -> absl::StatusOr<std::pair<std::vector<Shape>, Shape>> {
        auto setCompact = [](Shape* shape) {
          ShapeUtil::ForEachMutableLeafShape(
              shape, [](Shape* leaf, const ShapeIndex&) {
                *leaf->mutable_layout() = LayoutUtil::MakeLayout(
                    {1, 0}, {Tile({leaf->dimensions(0), leaf->dimensions(1)})});
              });
        };
        std::vector<Shape> paramShapes;
        for (const HloInstruction* param :
             mod.entry_computation()->parameter_instructions()) {
          Shape shape = param->shape();
          setCompact(&shape);
          paramShapes.push_back(std::move(shape));
        }
        Shape resultShape =
            mod.entry_computation()->root_instruction()->shape();
        setCompact(&resultShape);
        return std::make_pair(std::move(paramShapes), std::move(resultShape));
      });
}

TEST_P(ShardyXLATest,
       ShardyGenerateDeviceLocalCodeCanonicalizeReplicatedPropagationLayout) {
  const char* const hloString = R"(
    HloModule pjit_uneven,
      entry_computation_layout={(s32[5,9]{1,0:T(4,128)}, s32[5,9]{0,1:T(8,128)})->(s32[5,9]{1,0:T(4,128)}, s32[5,9]{0,1:T(8,128)})},
      allow_spmd_sharding_propagation_to_parameters={true,false},
      allow_spmd_sharding_propagation_to_output={true,false}, num_partitions=2
    ENTRY %main (arg_0: s32[5,9], arg_1: s32[5,9]) -> (s32[5,9], s32[5,9]) {
      %arg_0 = s32[5,9]{1,0} parameter(0), sharding={devices=[2,1]<=[2]}
      %arg_1 = s32[5,9]{0,1} parameter(1)
      %sc = s32[5,9]{1,0} custom-call(%arg_0), custom_call_target="Sharding", sharding={devices=[2,1]<=[2]}
      ROOT %tuple = (s32[5,9]{1,0}, s32[5,9]{0,1}) tuple(%sc, %arg_1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  setCompactLeafLayouts(module.get());
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(), /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(s32[5,9]{1,0:T(5,9)}, s32[5,9]{0,1:T(8,128)})->"
            "(s32[5,9]{1,0:T(5,9)}, s32[5,9]{0,1:T(8,128)})");
}

TEST_P(ShardyXLATest,
       ShardyGenerateDeviceLocalCodeCanonicalizeSingleOutputLayout) {
  const char* const hloString = R"(
    HloModule pjit_single,
      entry_computation_layout={(s32[3,1]{1,0:T(1,128)})->s32[3,1]{1,0:T(1,128)}},
      allow_spmd_sharding_propagation_to_parameters={false},
      allow_spmd_sharding_propagation_to_output={true}, num_partitions=4
    ENTRY %main (arg_0: s32[3,1]) -> s32[3,1] {
      %arg_0 = s32[3,1]{1,0} parameter(0)
      ROOT %sc = s32[3,1]{1,0} custom-call(%arg_0), custom_call_target="Sharding", sharding={devices=[4,1]<=[4]}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  setCompactLeafLayouts(module.get());
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(), /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);
  EXPECT_EQ(module->entry_computation_layout().ToString(),
            "(s32[3,1]{1,0:T(1,128)})->s32[3,1]{1,0:T(3,1)}");
}

TEST_P(ShardyXLATest,
       ShardyGenerateDeviceLocalCodeCanonicalizeTupleArgsPropagation) {
  const std::pair<const char*, const char*> cases[] = {
      {R"(
        HloModule pjit_tuple_replicated,
          entry_computation_layout={(s32[5,9]{1,0:T(4,128)}, s32[5,9]{0,1:T(8,128)})->s32[5,9]{0,1:T(8,128)}},
          allow_spmd_sharding_propagation_to_parameters={true},
          allow_spmd_sharding_propagation_to_output={false}, num_partitions=2, frontend_attributes={xla.sdy.use_tuple_args="t"}
        ENTRY %main (arg_0: s32[5,9], arg_1: s32[5,9]) -> s32[5,9] {
          %arg_0 = s32[5,9]{1,0} parameter(0), sharding={devices=[2,1]<=[2]}
          %arg_1 = s32[5,9]{0,1} parameter(1)
          ROOT %out = s32[5,9]{0,1} add(%arg_0, %arg_1)
        })",
       "((s32[5,9]{1,0:T(5,9)}, "
       "s32[5,9]{1,0:T(5,9)}))->s32[5,9]{0,1:T(8,128)}"},
      {R"(
        HloModule pjit_tuple_disallowed,
          entry_computation_layout={(s32[5,9]{0,1:T(8,128)}, s32[5,9]{0,1:T(8,128)})->s32[5,9]{0,1:T(8,128)}},
          allow_spmd_sharding_propagation_to_parameters={false},
          allow_spmd_sharding_propagation_to_output={false}, num_partitions=2, frontend_attributes={xla.sdy.use_tuple_args="t"}
        ENTRY %main (arg_0: s32[5,9], arg_1: s32[5,9]) -> s32[5,9] {
          %arg_0 = s32[5,9]{0,1} parameter(0)
          %arg_1 = s32[5,9]{0,1} parameter(1)
          ROOT %out = s32[5,9]{0,1} add(%arg_0, %arg_1)
        })",
       "((s32[5,9]{0,1:T(8,128)}, s32[5,9]{0,1:T(8,128)}))->"
       "s32[5,9]{0,1:T(8,128)}"},
  };
  for (const auto& [hlo, expectedLayout] : cases) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    setCompactLeafLayouts(module.get());
    mlir::sdy::PropagationOptions propagationOptions;
    propagationOptions.partitionerStage =
        mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
    runShardyWithStablehloImport(module.get(),
                                 /*runSdyShardingPropagation=*/true,
                                 /*expectChanged=*/true, propagationOptions);
    EXPECT_EQ(module->entry_computation_layout().ToString(), expectedLayout);
  }
}

TEST_P(ShardyXLATest, TestSingleDeviceShardingNoResults) {
  const char* const hloString = R"(
HloModule single_device_sharding_module, entry_computation_layout={(s64[2]{0})->s64[2]{0}},
    frontend_attributes={xla.sdy.meshes={single_device_0 = #sdy.mesh<[], device_ids=[0]>}}

ENTRY %main.0 (Arg_0.0: s64[2]) -> s64[2] {
  ROOT %Arg_0.0 = s64[2] parameter(0)
  %custom-call.0 = () custom-call(s64[2] %Arg_0.0), custom_call_target="xla_ffi_python_cpu_callback",
      operand_layout_constraints={s64[2]{0}}, custom_call_has_side_effect=true, api_version=API_VERSION_TYPED_FFI,
      frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@single_device_0, []>]>"},
      sharding={{maximal device=0}}
}
)";
  const char* const expected = R"(
  // CHECK:               ENTRY %main.1 (Arg_0.1: s64[2]) -> s64[2] {
  // CHECK-NEXT:            ROOT %Arg_0.1 = s64[2] parameter(0)
  // CHECK-NEXT{LITERAL}:   %custom-call.1 = () custom-call(%Arg_0.1), custom_call_target="xla_ffi_python_cpu_callback",
  // CHECK-SAME{LITERAL}:   operand_layout_constraints={s64[2]{0}}, custom_call_has_side_effect=true, api_version=API_VERSION_TYPED_FFI,
  // CHECK-SAME{LITERAL}:   sharding={{maximal device=0}}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());
  EXPECT_TRUE(*RunFileCheck(
      module->ToString(HloPrintOptions{}.set_include_layout_in_shapes(false)),
      expected));
}

TEST_P(ShardyXLATest, PythonCallbackWithoutSharding) {
  const char* const hloString = R"(
HloModule python_callback_no_sharding, entry_computation_layout={(f64[2]{0})->f64[2]{0}}

ENTRY %main.0 (Arg_0.0: f64[2]) -> f64[2] {
  %Arg_0.0 = f64[2] parameter(0)
  %constant.0 = s64[] constant(1)
  ROOT %custom-call.0 = f64[2] custom-call(s64[] %constant.0, f64[2] %Arg_0.0),
      custom_call_target="xla_ffi_python_cpu_callback",
      operand_layout_constraints={s64[], f64[2]{0}},
      api_version=API_VERSION_TYPED_FFI
}
)";
  const char* const expected = R"(
  // CHECK:               ENTRY %main.1 (Arg_0.1: f64[2]) -> f64[2] {
  // CHECK-NEXT:            %constant.1 = s64[] constant(1)
  // CHECK-NEXT:            %Arg_0.1 = f64[2] parameter(0), metadata={op_name="Arg_0.0"}
  // CHECK-NEXT:            %custom-call.2 = (f64[2]) custom-call(%constant.1, %Arg_0.1), custom_call_target="xla_ffi_python_cpu_callback", operand_layout_constraints={s64[], f64[2]{0}}, api_version=API_VERSION_TYPED_FFI, metadata={op_name="custom-call.0"}, backend_config={}
  // CHECK-NEXT:            ROOT %custom-call.3 = f64[2] get-tuple-element(%custom-call.2), index=0, metadata={op_name="custom-call.0"}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());
  EXPECT_THAT(
      RunFileCheck(module->ToString(
                       HloPrintOptions{}.set_include_layout_in_shapes(false)),
                   expected),
      IsOkAndHolds(true));
}

TEST_P(ShardyXLATest, WhileShardingOnlyOnFreeVariables) {
  const char* const hloString = R"(
    HloModule main, entry_computation_layout={(f32[32,96]{1,0}, f32[32,96]{1,0})->f32[32,96]{1,0}}, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=4]>}}

    %region_0.6 (arg_tuple.7: (f32[32,96], s32[], f32[32,96])) -> (f32[32,96], s32[], f32[32,96]) {
      %arg_tuple.7 = (f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) parameter(0)
      %get-tuple-element.8 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.7), index=0
      %sine.11 = f32[32,96]{1,0} sine(f32[32,96]{1,0} %get-tuple-element.8)
      %custom-call.12 = f32[32,96]{1,0} custom-call(f32[32,96]{1,0} %sine.11), custom_call_target="Sharding", sharding={replicated}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{}, {}]>]>"}
      %get-tuple-element.10 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.7), index=2
      %add.13 = f32[32,96]{1,0} add(f32[32,96]{1,0} %custom-call.12, f32[32,96]{1,0} %get-tuple-element.10)
      %custom-call.14 = f32[32,96]{1,0} custom-call(f32[32,96]{1,0} %add.13), custom_call_target="Sharding", sharding={replicated}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{}, {}]>]>"}
      %get-tuple-element.9 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.7), index=1
      %constant.15 = s32[] constant(1)
      %add.16 = s32[] add(s32[] %get-tuple-element.9, s32[] %constant.15)
      ROOT %tuple.17 = (f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) tuple(f32[32,96]{1,0} %custom-call.14, s32[] %add.16, f32[32,96]{1,0} %get-tuple-element.10)
    }

    %region_1.18 (arg_tuple.19: (f32[32,96], s32[], f32[32,96])) -> pred[] {
      %arg_tuple.19 = (f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) parameter(0)
      %get-tuple-element.20 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.19), index=0
      %get-tuple-element.22 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.19), index=2
      %get-tuple-element.21 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %arg_tuple.19), index=1
      %constant.23 = s32[] constant(32)
      ROOT %compare.24 = pred[] compare(s32[] %get-tuple-element.21, s32[] %constant.23), direction=LT
    }

    ENTRY %main.28 (Arg_0.1: f32[32,96], Arg_1.1: f32[32,96]) -> f32[32,96] {
      %Arg_0.1 = f32[32,96]{1,0} parameter(0)
      %constant.3 = s32[] constant(0)
      %Arg_1.1 = f32[32,96]{1,0} parameter(1), sharding={devices=[4,1]<=[4]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"x\", ?}, {?}]>"}
      %custom-call.4 = f32[32,96]{1,0} custom-call(f32[32,96]{1,0} %Arg_1.1), custom_call_target="Sharding", sharding={replicated}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>"}
      %tuple.5 = (f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) tuple(f32[32,96]{1,0} %Arg_0.1, s32[] %constant.3, f32[32,96]{1,0} %custom-call.4)
      %while.25 = (f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) while((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %tuple.5), condition=%region_1.18, body=%region_0.6
      ROOT %get-tuple-element.26 = f32[32,96]{1,0} get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %while.25), index=0
      %get-tuple-element.27 = s32[] get-tuple-element((f32[32,96]{1,0}, s32[], f32[32,96]{1,0}) %while.25), index=1
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloInstruction* whileInst =
      FindInstruction(module.get(), xla::HloOpcode::kWhile);
  EXPECT_NE(whileInst, nullptr);
  // Verify the sharding of the while, and specifically that the sharding of the
  // result that corresponds to parameter(1) is further sharded.
  EXPECT_THAT(whileInst, op::Sharding("{{replicated}, {replicated}, "
                                      "{devices=[4,1]<=[4]}}"));
}

TEST_P(ShardyXLATest, EmptyResultLayout) {
  const char* const hloString = R"(
    HloModule pjit_f_, entry_computation_layout={(s64[2,2,2]{2,1,0})->()}, num_partitions=2, frontend_attributes={xla.sdy.meshes={single_device_0 = #sdy.mesh<[], device_ids=[0]>, mesh = #sdy.mesh<["x"=2]>}}

    ENTRY %main.5 (Arg_0.1: s64[2,2,2]) -> () {
      %Arg_0.0 = s64[2,2,2]{2,1,0} parameter(0), sharding={devices=[2,1,1]<=[2]}, metadata={op_name="x"}
      ROOT %tuple.0 = () tuple()
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  EXPECT_EQ(module.get()->entry_computation_layout().ToString(),
            "(s64[2,2,2]{2,1,0})->()");
}

TEST_P(ShardyXLATest, EmptyOperandLayout) {
  const char* const hloString = R"(
    HloModule pjit_f_, entry_computation_layout={()->s64[2,2]{1,0}}, num_partitions=2, frontend_attributes={xla.sdy.meshes={single_device_0 = #sdy.mesh<[], device_ids=[0]>, mesh = #sdy.mesh<["x"=2]>}}

    ENTRY %main.5 () -> s64[2,2] {
      ROOT %constant = s64[2,2]{1,0} constant({{1,1},{1,1}})
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  EXPECT_EQ(module.get()->entry_computation_layout().ToString(),
            "()->s64[2,2]{1,0}");
}

TEST_P(ShardyXLATest, RaggedDotMode1) {
  const char* const hloString = R"(
  HloModule ragged_dot, allow_spmd_sharding_propagation_to_parameters={true,true,true}, allow_spmd_sharding_propagation_to_output={true}, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2, "c"=2]>}}
    ENTRY entry {
      p0 = f32[16,32,64] parameter(0), frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\", ?}, {\"b\", ?}, {\"c\", ?}]>"}
      p1 = f32[4,16,64,8] parameter(1)
      p2 = s32[16,4] parameter(2)
      ROOT ragged-dot = f32[16,32,8] ragged-dot(p0, p1, p2), lhs_batch_dims={0}, rhs_batch_dims={1}, lhs_contracting_dims={2}, rhs_contracting_dims={2}, lhs_ragged_dims={1}, rhs_group_dims={0}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloComputation* entry = module->entry_computation();
  EXPECT_THAT(
      entry->parameter_instruction(1),
      op::Sharding(
          "{devices=[1,2,2,1,2]<=[2,2,2]T(0,2,1) last_tile_dim_replicate}"));
  EXPECT_THAT(entry->parameter_instruction(2),
              op::Sharding("{devices=[2,1,4]<=[8] last_tile_dim_replicate}"));
  EXPECT_THAT(entry->root_instruction(),
              op::Sharding("{devices=[2,2,1,2]<=[8] last_tile_dim_replicate}"));
}

namespace {

// End-to-end check: an associative scan exposes its non-scan dims as
// pass-through factors and its scan dim as a permutation factor, so an input
// sharded along the non-scan dim propagates through Shardy and reaches the
// scan output. The scan-dim sharding is preserved as well (associative scans
// allow it via parallel-prefix evaluation). The scan tuple is exported back
// as an HLO `kScan` followed by `get-tuple-element`, which is what gets
// inspected here.
//
// The scan body sees per-iteration slices: input is `f32[16,32]` with scan
// dim 0, so the body input parameter is `f32[32]` and the carry init is
// `f32[32]`.
TEST_P(ShardyXLATest, ScanAssociative) {
  const char* const hloString = R"(
  HloModule scan_associative, allow_spmd_sharding_propagation_to_parameters={true,true}, allow_spmd_sharding_propagation_to_output={true}, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2]>}}
    %scan_combiner {
      %lhs = f32[32] parameter(0)
      %rhs = f32[32] parameter(1)
      %add = f32[32] add(%lhs, %rhs)
      ROOT %t = (f32[32], f32[32]) tuple(%add, %add)
    }
    ENTRY %entry {
      %p0 = f32[16,32] parameter(0), frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\", ?}, {\"b\", ?}]>"}
      %init_scalar = f32[] constant(0)
      %init = f32[32] broadcast(%init_scalar), dimensions={}
      %scan = (f32[16,32], f32[32]) scan(%p0, %init), dimensions={0}, num_carries=1, is_associative=true, to_apply=%scan_combiner
      ROOT %result = f32[16,32] get-tuple-element(%scan), index=0
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloComputation* entry = module->entry_computation();
  EXPECT_THAT(entry->parameter_instruction(0),
              op::Sharding("{devices=[2,2]<=[4]}"));
  EXPECT_THAT(entry->root_instruction(), op::Sharding("{devices=[2,2]<=[4]}"));
}

// Same as above, but non-associative: the scan-dim factor in the rule is
// `kNeedReplication` instead of `kPermutation`. With an open scan dim
// sharding (user only pins the non-scan dim to `b`), propagation must NOT
// introduce a sharding axis on the scan dim — the partitioner can't shard a
// non-associative scan dim. The non-scan dim's `b` axis still flows from
// input to output through the rule's pass-through factor.
TEST_P(ShardyXLATest, ScanNonAssociative) {
  const char* const hloString = R"(
  HloModule scan_non_associative, allow_spmd_sharding_propagation_to_parameters={true,true}, allow_spmd_sharding_propagation_to_output={true}, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2]>}}
    %scan_combiner {
      %lhs = f32[32] parameter(0)
      %rhs = f32[32] parameter(1)
      %add = f32[32] add(%lhs, %rhs)
      ROOT %t = (f32[32], f32[32]) tuple(%add, %add)
    }
    ENTRY %entry {
      %p0 = f32[16,32] parameter(0), frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{?}, {\"b\", ?}]>"}
      %init_scalar = f32[] constant(0)
      %init = f32[32] broadcast(%init_scalar), dimensions={}
      %scan = (f32[16,32], f32[32]) scan(%p0, %init), dimensions={0}, num_carries=1, is_associative=false, to_apply=%scan_combiner
      ROOT %result = f32[16,32] get-tuple-element(%scan), index=0
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloComputation* entry = module->entry_computation();
  EXPECT_THAT(
      entry->parameter_instruction(0),
      op::Sharding("{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
  EXPECT_THAT(
      entry->root_instruction(),
      op::Sharding("{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
}

}  // namespace

TEST_P(ShardyXLATest, PreserveOriginalValueRecoveryTable) {
  const char* const hloString = R"(
  HloModule test, entry_computation_layout={(f32[6,3], f32[6,3])->f32[6,3]}, origin_recovery_table={
    {"reshape.2341"} : {"placeholder_reshape.201"},
    "
      ENTRY %recovery_computation.1 (p.1: f32[192]) -> f32[1,192] {
      %p.1 = f32[192]{0} parameter(0)
      ROOT %reshape.2 = f32[1,192]{1,0} reshape(%p.1)
    }
    "
  }

  ENTRY %entry {
    p0 = f32[6,3] parameter(0)
    p1 = f32[6,3] parameter(1)
    copy.p0 = f32[6,3] copy(p0)
    copy.p1 = f32[6,3] copy(p1)
    add = f32[6,3] add(copy.p0, copy.p1), sharding={devices=[2,1]<=[2]}
    ROOT result = f32[6,3] copy(add)
  }
  )";

  const char* const expected = R"(
  // CHECK:       {"reshape.2341"} : {"placeholder_reshape.201"},
  // CHECK-NEXT:  "
  // CHECK:       ENTRY %recovery_computation.1 (p.1: f32[192]) -> f32[1,192] {
  // CHECK-NEXT:      %p.1 = f32[192]{0} parameter(0)
  // CHECK-NEXT:      ROOT %reshape.2 = f32[1,192]{1,0} reshape(%p.1)
  // CHECK-NEXT:    }
  // CHECK:       "
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());
  EXPECT_TRUE(*RunFileCheck(module->original_value_recovery_table().ToString(),
                            expected));
}

TEST_P(ShardyXLATest, ManualComputationInlineableFalseErasedAndRenamed) {
  const char* const hloString = R"(
    HloModule module

    xla.sdy.manual_computation_body {
      constant.0 = f32[1] constant({0})
      ROOT tuple.1 = () tuple()
    }

    ENTRY entry {
      ROOT call.2 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="false"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardy(module.get(), /*stablehloImport=*/false,
            /*runSdyShardingPropagation=*/false);

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCall);
  EXPECT_FALSE(root->has_frontend_attributes());
  EXPECT_EQ(root->to_apply()->name(), "inlineable_callee");
}

TEST_P(ShardyXLATest, ManualComputationInlineableXlaLateErasedAndRenamed) {
  const char* const hloString = R"(
    HloModule module

    xla.sdy.manual_computation_body {
      constant.0 = f32[1] constant({0})
      ROOT tuple.1 = () tuple()
    }

    ENTRY entry {
      ROOT call.2 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="xla_late"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardy(module.get(), /*stablehloImport=*/false,
            /*runSdyShardingPropagation=*/false);

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCall);
  EXPECT_FALSE(root->has_frontend_attributes());
  EXPECT_EQ(root->to_apply()->name(), "inlineable_callee");
}

TEST_F(ShardyXLATestBase,
       ManualComputationSharedCalleeInlineableErasedAndRenamed) {
  const char* const hloString = R"(
    HloModule module

    xla.sdy.manual_computation_body {
      constant.0 = f32[1] constant({0})
      ROOT tuple.1 = () tuple()
    }

    ENTRY entry {
      call.1 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="false"}
      call.2 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="xla_late"}
      ROOT tuple.2 = ((), ()) tuple(call.1, call.2)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/false).Run(module.get()),
              IsOkAndHolds(true));

  HloInstruction* call1 = FindInstruction(module.get(), "call.1");
  HloInstruction* call2 = FindInstruction(module.get(), "call.2");
  ASSERT_NE(call1, nullptr);
  ASSERT_NE(call2, nullptr);
  EXPECT_FALSE(call1->has_frontend_attributes());
  EXPECT_FALSE(call2->has_frontend_attributes());
  EXPECT_EQ(call1->to_apply(), call2->to_apply());
  EXPECT_EQ(call1->to_apply()->name(), "inlineable_callee");
}

TEST_F(ShardyXLATestBase,
       ManualComputationSharedCalleeRejectsUnexpectedInlineable) {
  const char* const hloString = R"(
    HloModule module

    xla.sdy.manual_computation_body {
      constant.0 = f32[1] constant({0})
      ROOT tuple.1 = () tuple()
    }

    ENTRY entry {
      call.1 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="false"}
      call.2 = () call(), to_apply=xla.sdy.manual_computation_body, frontend_attributes={inlineable="true"}
      ROOT tuple.2 = ((), ()) tuple(call.1, call.2)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/false).Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Unexpected inlineable attribute value: true")));
}

TEST_P(ShardyXLATest, ManualComputationCallOpWithToken) {
  const char* const hloString = R"(
    HloModule main, entry_computation_layout={(token[])->token[]}, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

    %xla.sdy.manual_computation_body.4 (Arg_0.3: token[]) -> token[] {
      ROOT %Arg_0.3 = token[] parameter(0)
    }

    ENTRY %main.7 (Arg_0.1: token[]) -> token[] {
      %Arg_0.1 = token[] parameter(0)
      %custom-call.2 = token[] custom-call(%Arg_0.1), custom_call_target="xla.sdy.GlobalToLocalShape", custom_call_has_side_effect=true, frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, []>]>",xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"}
      %call.5 = token[] call(%custom-call.2), to_apply=%xla.sdy.manual_computation_body.4, frontend_attributes={inlineable="false"}
      ROOT %custom-call.6 = token[] custom-call(%call.5), custom_call_target="xla.sdy.LocalToGlobalShape", custom_call_has_side_effect=true, frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, []>]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());
  HloInstruction* callInst =
      FindInstruction(module.get(), xla::HloOpcode::kCall);
  EXPECT_TRUE(callInst);
  // StableHLO->HLO conversion used to discard the sharding attribute, due to
  // MLIR TypeConversion on CallOps not preserving them. This test ensures that
  // the sharding attribute is preserved.
  EXPECT_EQ(callInst->sharding().ToString(), "{manual}");
}

// This test is to ensure that the stack frame index is fully copied.
TEST_P(ShardyXLATest, StackFrameMetadataFullyCopiedTest) {
  const char* const hloString = R"(
  HloModule main

  FileNames
  1 "file1.py"
  2 "file2.py"

  FunctionNames
  1 "foo"
  2 "bar"

  FileLocations
  1 {file_name_id=1 function_name_id=1 line=1 end_line=1 column=1 end_column=1}
  2 {file_name_id=2 function_name_id=2 line=2 end_line=2 column=2 end_column=2}

  StackFrames
  1 {file_location_id=1 parent_frame_id=1}
  2 {file_location_id=2 parent_frame_id=2}

  ENTRY %entry {
    p0 = f32[6,3] parameter(0)
    p1 = f32[6,3] parameter(1)
    add = f32[6,3] add(p0, p1), sharding={devices=[2,1]<=[2]}
    ROOT result = f32[6,3] copy(add), metadata={op_name="copy", stack_frame_id=2}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  // Verify the stack frame index is fully copied both frames.
  EXPECT_EQ(module->stack_frames().proto().stack_frames().size(), 2);
  const auto& frame1 = module->stack_frames().proto().stack_frames()[0];
  EXPECT_EQ(frame1.file_location_id(), 1);
  EXPECT_EQ(frame1.parent_frame_id(), 0);
  const auto& frame2 = module->stack_frames().proto().stack_frames()[1];
  EXPECT_EQ(frame2.file_location_id(), 2);
  EXPECT_EQ(frame2.parent_frame_id(), 1);

  EXPECT_EQ(module->stack_frames().proto().file_locations().size(), 2);

  HloInstruction* copy = FindInstruction(module.get(), xla::HloOpcode::kCopy);
  EXPECT_NE(copy, nullptr);
  EXPECT_EQ(copy->metadata().op_name(), "copy");
  EXPECT_EQ(copy->metadata().stack_frame_id(), 2);
}

// This test is to ensure that the stack frame index is replaced with a single
// frame, instead of being fully copied.
TEST_P(ShardyXLATest, StackFrameMetadataReplacedTest) {
  const char* const hloString = R"(
  HloModule main

  FileNames
  1 "file1.py"
  2 "file2.py"

  FunctionNames
  1 "foo"
  2 "bar"

  FileLocations
  1 {file_name_id=1 function_name_id=1 line=1 end_line=1 column=1 end_column=1}
  2 {file_name_id=2 function_name_id=2 line=2 end_line=2 column=2 end_column=2}

  StackFrames
  1 {file_location_id=1 parent_frame_id=1}
  2 {file_location_id=2 parent_frame_id=2}

  ENTRY %entry {
    p0 = f32[6,3] parameter(0)
    p1 = f32[6,3] parameter(1)
    add = f32[6,3] add(p0, p1), sharding={devices=[2,1]<=[2]}
    ROOT result = f32[6,3] copy(add), metadata={op_name="copy", stack_frame_id=1}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithStablehloImport(module.get());

  // Verify the stack frame index is replaced with a single frame.
  EXPECT_EQ(module->stack_frames().proto().stack_frames().size(), 1);
  const auto& frame = module->stack_frames().proto().stack_frames()[0];
  EXPECT_EQ(frame.file_location_id(), 1);
  EXPECT_EQ(frame.parent_frame_id(), 0);

  const auto& location = module->stack_frames().proto().file_locations()[0];
  EXPECT_EQ(location.file_name_id(), 1);
  EXPECT_EQ(location.function_name_id(), 1);
  EXPECT_EQ(location.line(), 1);
  EXPECT_EQ(location.column(), 1);

  HloInstruction* copy = FindInstruction(module.get(), xla::HloOpcode::kCopy);
  EXPECT_NE(copy, nullptr);
  EXPECT_EQ(copy->metadata().op_name(), "copy");
  EXPECT_EQ(copy->metadata().stack_frame_id(), 1);
}

// Verifies sharding propagation across async compute-on with a manual
// all-gather inside %compute_on.2.
TEST_P(ShardyXLATest, ComputeOnStartDoneShmapAg) {
  const char* const hloString = R"(
    HloModule shmap_ag, entry_computation_layout={(f32[256,128]{1,0})->f32[256,128]{1,0}}, num_partitions=4, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2, "y"=2]>}}

    %xla.sdy.manual_computation_body.1 (Arg_0.1: f32[256,64]) -> f32[256,128] {
      %Arg_0.1 = f32[256,64]{1,0} parameter(0)
      ROOT %all-gather.1 = f32[256,128]{1,0} all-gather(%Arg_0.1), channel_id=1, replica_groups={{0,2},{1,3}}, dimensions={1}, use_global_device_ids=true
    }

    %compute_on.2 (Arg_0.2: f32[256,128]) -> f32[256,128] {
      %Arg_0.2 = f32[256,128]{1,0} parameter(0)
      %custom-call.1 = f32[256,64]{1,0} custom-call(%Arg_0.2), custom_call_target="xla.sdy.GlobalToLocalShape", frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"y\"}, {\"x\"}]>]>",xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"}
      %call.1 = f32[256,128]{1,0} call(%custom-call.1), to_apply=%xla.sdy.manual_computation_body.1, frontend_attributes={_xla_compute_type="sparseoffload"}
      ROOT %custom-call.2 = f32[256,128]{1,0} custom-call(%call.1), custom_call_target="xla.sdy.LocalToGlobalShape", frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"y\"}, {}]>]>"}
    }

    %xla.sdy.manual_computation_body.3 (Arg_0.3: f32[256,128]) -> f32[256,128] {
      %Arg_0.3 = f32[256,128]{1,0} parameter(0)
      ROOT %custom-call.3 = f32[256,128]{1,0} custom-call(%Arg_0.3), custom_call_target="compute-on-done", api_version=API_VERSION_ORIGINAL
    }

    ENTRY %main (Arg_2.1: f32[256,128]) -> f32[256,128] {
      %Arg_2.1 = f32[256,128]{1,0} parameter(0)
      %start = f32[256,128]{1,0} custom-call(%Arg_2.1), custom_call_target="compute-on-start", called_computations={%compute_on.2}, api_version=API_VERSION_ORIGINAL, frontend_attributes={_xla_compute_type="sparseoffload",backend_config="{\"sparse_core_config\": {\"core_ids\": [0], \"core_id_mutability\": false}}"}
      %tuple.1 = (f32[256,128]{1,0}) tuple(%start)
      %opt-barrier.1 = (f32[256,128]{1,0}) opt-barrier(%tuple.1)
      %gte.1 = f32[256,128]{1,0} get-tuple-element(%opt-barrier.1), index=0
      %custom-call.4 = f32[256,128]{1,0} custom-call(%gte.1), custom_call_target="xla.sdy.GlobalToLocalShape", frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>",xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"}
      %call.2 = f32[256,128]{1,0} call(%custom-call.4), to_apply=%xla.sdy.manual_computation_body.3
      ROOT %custom-call.5 = f32[256,128]{1,0} custom-call(%call.2), custom_call_target="xla.sdy.LocalToGlobalShape", frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloComputation* entry = module->entry_computation();
  // Verify shardings propagated to the entry parameter and root.
  EXPECT_THAT(entry->parameter_instruction(0),
              op::Sharding("{devices=[2,2]<=[2,2]T(1,0)}"));
  EXPECT_THAT(
      entry->root_instruction(),
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));

  ASSERT_EQ(entry->parameter_instruction(0)->user_count(), 1);
  const HloInstruction* start = entry->parameter_instruction(0)->users()[0];
  ASSERT_TRUE(start->IsCustomCall("compute-on-start"));
  EXPECT_THAT(
      start,
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
  EXPECT_FALSE(start->has_frontend_attribute("xla.sdy.is_compute_on_start"));
  ASSERT_EQ(start->called_computations().size(), 1);
  const HloComputation* computeOn = start->called_computations()[0];
  // Verify %compute_on.2 parameter and root shardings.
  EXPECT_THAT(computeOn->parameter_instruction(0),
              op::Sharding("{devices=[2,2]<=[2,2]T(1,0)}"));
  EXPECT_THAT(
      computeOn->root_instruction(),
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
}

// Verifies sharding propagation across async compute-on with a sharding
// constraint inside %compute_on.1.
TEST_P(ShardyXLATest, ComputeOnStartDoneReshardAg) {
  const char* const hloString = R"(
    HloModule reshard_ag, entry_computation_layout={(f32[256,128]{1,0})->f32[256,128]{1,0}}, num_partitions=4, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2, "y"=2]>}}

    %compute_on.1 (Arg_0.1: f32[256,128]) -> f32[256,128] {
      %Arg_0.1 = f32[256,128]{1,0} parameter(0)
      ROOT %reshard.1 = f32[256,128]{1,0} custom-call(%Arg_0.1), custom_call_target="Sharding", sharding={devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"y\"}, {}]>]>"}
    }

    %xla.sdy.manual_computation_body.2 (Arg_0.2: f32[256,128]) -> f32[256,128] {
      %Arg_0.2 = f32[256,128]{1,0} parameter(0)
      ROOT %custom-call.2 = f32[256,128]{1,0} custom-call(%Arg_0.2), custom_call_target="compute-on-done", api_version=API_VERSION_ORIGINAL
    }

    ENTRY %main (Arg_2.1: f32[256,128]) -> f32[256,128] {
      %Arg_2.1 = f32[256,128]{1,0} parameter(0), sharding={devices=[2,2]<=[2,2]T(1,0)}, frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"y\"}, {\"x\"}]>"}
      %start = f32[256,128]{1,0} custom-call(%Arg_2.1), custom_call_target="compute-on-start", called_computations={%compute_on.1}, api_version=API_VERSION_ORIGINAL, frontend_attributes={_xla_compute_type="sparseoffload",backend_config="{\"sparse_core_config\": {\"core_ids\": [0], \"core_id_mutability\": false}}"}
      %tuple.1 = (f32[256,128]{1,0}) tuple(%start)
      %opt-barrier.1 = (f32[256,128]{1,0}) opt-barrier(%tuple.1)
      %gte.1 = f32[256,128]{1,0} get-tuple-element(%opt-barrier.1), index=0
      %custom-call.3 = f32[256,128]{1,0} custom-call(%gte.1), custom_call_target="xla.sdy.GlobalToLocalShape", frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>",xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"}
      %call.1 = f32[256,128]{1,0} call(%custom-call.3), to_apply=%xla.sdy.manual_computation_body.2
      ROOT %custom-call.4 = f32[256,128]{1,0} custom-call(%call.1), custom_call_target="xla.sdy.LocalToGlobalShape", frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  HloComputation* entry = module->entry_computation();
  // Verify shardings on the entry parameter and root.
  EXPECT_THAT(entry->parameter_instruction(0),
              op::Sharding("{devices=[2,2]<=[2,2]T(1,0)}"));
  EXPECT_THAT(
      entry->root_instruction(),
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));

  ASSERT_EQ(entry->parameter_instruction(0)->user_count(), 1);
  const HloInstruction* start = entry->parameter_instruction(0)->users()[0];
  ASSERT_TRUE(start->IsCustomCall("compute-on-start"));
  EXPECT_THAT(
      start,
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
  EXPECT_FALSE(start->has_frontend_attribute("xla.sdy.is_compute_on_start"));
  ASSERT_EQ(start->called_computations().size(), 1);
  const HloComputation* computeOn = start->called_computations()[0];
  // Verify %compute_on.1 parameter and root shardings across the reshard.
  EXPECT_THAT(computeOn->parameter_instruction(0),
              op::Sharding("{devices=[2,2]<=[2,2]T(1,0)}"));
  EXPECT_THAT(
      computeOn->root_instruction(),
      op::Sharding("{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
}

constexpr char kNestedComputationsOnSparseCoreHlo[] = R"(
    HloModule module

    %branch_0 (arg: f32[8]) -> f32[8] {
      %arg = f32[8] parameter(0)
      ROOT %negate = f32[8] negate(%arg)
    }, execution_thread="sparsecore"

    %branch_1 (arg: f32[8]) -> f32[8] {
      ROOT %arg = f32[8] parameter(0)
    }, execution_thread="sparsecore"

    %condition (arg: (s32[], f32[8])) -> pred[] {
      %arg = (s32[], f32[8]) parameter(0)
      %i = s32[] get-tuple-element(%arg), index=0
      %limit = s32[] constant(4)
      ROOT %lt = pred[] compare(%i, %limit), direction=LT
    }, execution_thread="sparsecore"

    %body (arg: (s32[], f32[8])) -> (s32[], f32[8]) {
      %arg = (s32[], f32[8]) parameter(0)
      %i = s32[] get-tuple-element(%arg), index=0
      %one = s32[] constant(1)
      %next = s32[] add(%i, %one)
      %x = f32[8] get-tuple-element(%arg), index=1
      %double = f32[8] add(%x, %x)
      ROOT %tuple = (s32[], f32[8]) tuple(%next, %double)
    }, execution_thread="sparsecore"

    %sparsecore (flag: pred[], x: f32[8]) -> f32[8] {
      %flag = pred[] parameter(0)
      %x = f32[8] parameter(1)
      %conditional = f32[8] conditional(%flag, %x, %x), true_computation=%branch_0, false_computation=%branch_1
      %zero = s32[] constant(0)
      %init = (s32[], f32[8]) tuple(%zero, %conditional)
      %while = (s32[], f32[8]) while(%init), condition=%condition, body=%body
      ROOT %result = f32[8] get-tuple-element(%while), index=1
    }, execution_thread="sparsecore"

    ENTRY %main (flag: pred[], x: f32[8]) -> f32[8] {
      %flag = pred[] parameter(0)
      %x = f32[8] parameter(1), sharding={devices=[2]<=[2]}
      ROOT %call = f32[8] call(%flag, %x), to_apply=%sparsecore
    })";

// Computations nested in a non-main thread stay there after the round trip.
TEST_P(ShardyXLATest, NestedComputationsKeepExecutionThread) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kNestedComputationsOnSparseCoreHlo));
  runShardyWithStablehloImport(module.get());

  const HloInstruction* conditional =
      FindInstruction(module.get(), HloOpcode::kConditional);
  ASSERT_NE(conditional, nullptr);
  EXPECT_EQ(conditional->parent()->execution_thread(), "sparsecore");
  for (const HloComputation* branch : conditional->branch_computations()) {
    EXPECT_EQ(branch->execution_thread(), "sparsecore") << branch->name();
  }
  const HloInstruction* xlaWhile =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(xlaWhile, nullptr);
  EXPECT_EQ(xlaWhile->parent()->execution_thread(), "sparsecore");
  EXPECT_EQ(xlaWhile->while_condition()->execution_thread(), "sparsecore");
  EXPECT_EQ(xlaWhile->while_body()->execution_thread(), "sparsecore");
}

// Without propagation, tuple args still trigger the MLIR round trip.
TEST_P(ShardyXLATest, NestedComputationsKeepExecutionThreadWithoutPropagation) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kNestedComputationsOnSparseCoreHlo));
  module->add_frontend_attribute(std::string(kUseTupleArgs), "t");
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/false);

  const HloInstruction* conditional =
      FindInstruction(module.get(), HloOpcode::kConditional);
  ASSERT_NE(conditional, nullptr);
  EXPECT_EQ(conditional->parent()->execution_thread(), "sparsecore");
  for (const HloComputation* branch : conditional->branch_computations()) {
    EXPECT_EQ(branch->execution_thread(), "sparsecore") << branch->name();
  }
  const HloInstruction* xlaWhile =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(xlaWhile, nullptr);
  EXPECT_EQ(xlaWhile->parent()->execution_thread(), "sparsecore");
  EXPECT_EQ(xlaWhile->while_condition()->execution_thread(), "sparsecore");
  EXPECT_EQ(xlaWhile->while_body()->execution_thread(), "sparsecore");
}

struct RecordedInspectSharding {
  int callCount = 0;
  std::optional<HloSharding> sharding;
};

void attachInspectShardingCallback(HloInstruction* inspect,
                                   RecordedInspectSharding* recorded,
                                   JAX_InspectSharding_Callback* cb) {
  CHECK_NE(inspect, nullptr);
  cb->data = recorded;
  cb->call = +[](void* data, JAX_InspectSharding_Callback_Args* args) {
    auto* state = static_cast<RecordedInspectSharding*>(data);
    ++state->callCount;
    state->sharding = jax::InspectShardingReadArgs(args);
  };
  inspect->set_raw_backend_config_string(
      std::string(reinterpret_cast<const char*>(cb), sizeof(*cb)));
}

// Verifies that an InspectSharding custom-call with live users invokes its
// callback once with the tiled sharding and is erased during local export.
TEST_P(ShardyXLATest, InspectShardingConvertGlobalToLocal) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      %inspect = f32[8,4] custom-call(%p0), custom_call_target="InspectSharding",
        custom_call_has_side_effect=true
      ROOT %out = f32[8,4] multiply(%inspect, %inspect)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  RecordedInspectSharding recorded;
  JAX_InspectSharding_Callback cb;
  attachInspectShardingCallback(FindInstruction(module.get(), "inspect"),
                                &recorded, &cb);

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(recorded.callCount, 1);
  ASSERT_TRUE(recorded.sharding.has_value());
  EXPECT_EQ(*recorded.sharding, HloSharding::IotaTile({2, 2}));

  EXPECT_EQ(FindInstruction(module.get(), "inspect"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Multiply(op::Parameter(0), op::Parameter(0)));
  EXPECT_TRUE(
      ShapeUtil::Compatible(root->shape(), ShapeUtil::MakeShape(F32, {4, 2})));
}

// Verifies that a dead-result InspectSharding custom-call on an unsharded
// operand reports replication and is erased during local export.
TEST_P(ShardyXLATest, InspectShardingReplicatedUnusedResult) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0)
      %inspect = f32[8,4] custom-call(%p0), custom_call_target="InspectSharding",
        custom_call_has_side_effect=true
      ROOT %out = f32[8,4] add(%p0, %p0)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  RecordedInspectSharding recorded;
  JAX_InspectSharding_Callback cb;
  attachInspectShardingCallback(FindInstruction(module.get(), "inspect"),
                                &recorded, &cb);

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(recorded.callCount, 1);
  ASSERT_TRUE(recorded.sharding.has_value());
  EXPECT_EQ(*recorded.sharding, HloSharding::Replicate());

  EXPECT_EQ(FindInstruction(module.get(), "inspect"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Add(op::Parameter(0), op::Parameter(0)));
  EXPECT_TRUE(
      ShapeUtil::Compatible(root->shape(), ShapeUtil::MakeShape(F32, {8, 4})));
}

// Verifies that an unused, unannotated InspectSharding custom-call inspects its
// operand's sharding (for both parameter block arguments and op results) rather
// than defaulting an unannotated result to replicated.
TEST_P(ShardyXLATest, InspectShardingUnannotatedResultUsesOperandSharding) {
  const char* const hloString = R"(
    HloModule main, num_partitions=2

    ENTRY %main {
      %p0 = f32[8] parameter(0), sharding={devices=[2]<=[2]}
      %inspect_param = f32[8] custom-call(%p0),
        custom_call_target="InspectSharding", custom_call_has_side_effect=true,
        frontend_attributes={xla.sdy.sharding_rule="#sdy.op_sharding_rule<([i])->([j]) {i=8, j=8}>"}
      %add = f32[8] add(%p0, %p0), sharding={devices=[2]<=[2]}
      %inspect_op = f32[8] custom-call(%add),
        custom_call_target="InspectSharding", custom_call_has_side_effect=true,
        frontend_attributes={xla.sdy.sharding_rule="#sdy.op_sharding_rule<([i])->([j]) {i=8, j=8}>"}
      ROOT %out = f32[8] multiply(%add, %add), sharding={devices=[2]<=[2]}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  RecordedInspectSharding recordedParam;
  JAX_InspectSharding_Callback cbParam;
  attachInspectShardingCallback(FindInstruction(module.get(), "inspect_param"),
                                &recordedParam, &cbParam);
  RecordedInspectSharding recordedOp;
  JAX_InspectSharding_Callback cbOp;
  attachInspectShardingCallback(FindInstruction(module.get(), "inspect_op"),
                                &recordedOp, &cbOp);

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(recordedParam.callCount, 1);
  ASSERT_TRUE(recordedParam.sharding.has_value());
  EXPECT_EQ(*recordedParam.sharding, HloSharding::IotaTile({2}));

  EXPECT_EQ(recordedOp.callCount, 1);
  ASSERT_TRUE(recordedOp.sharding.has_value());
  EXPECT_EQ(*recordedOp.sharding, HloSharding::IotaTile({2}));

  EXPECT_EQ(FindInstruction(module.get(), "inspect_param"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "inspect_op"), nullptr);
}

// Verifies that InspectSharding inside a partially manual computation reports
// sharding only along the remaining free mesh axes.
TEST_P(ShardyXLATest, InspectShardingManualComputationPartialManual) {
  const char* const hloString = R"(
    HloModule sdy_manual_partial, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2]>}}

    xla.sdy.manual_computation_body.0 {
      %arg0 = f32[4,8] parameter(0)
      %inspect = f32[4,8] custom-call(%arg0), custom_call_target="InspectSharding",
        custom_call_has_side_effect=true
      ROOT %mul = f32[4,8] multiply(%inspect, %inspect)
    }

    ENTRY %main {
      %p0 = f32[8,8] parameter(0), sharding={devices=[2,2]<=[4]},
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %g2l = (f32[4,8]) custom-call(%p0), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local_param = f32[4,8] get-tuple-element(%g2l), index=0
      %call = f32[4,8] call(%local_param), to_apply=xla.sdy.manual_computation_body.0
      ROOT %l2g = f32[8,8] custom-call(%call), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>"
        }
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  RecordedInspectSharding recorded;
  JAX_InspectSharding_Callback cb;
  attachInspectShardingCallback(FindInstruction(module.get(), "inspect"),
                                &recorded, &cb);

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardy(module.get(), /*stablehloImport=*/false,
            /*runSdyShardingPropagation=*/true, /*expectChanged=*/true,
            propagationOptions);

  // Axis "a" is manual, so only free axis "b" shards dim 1 (replicated on "a").
  EXPECT_EQ(recorded.callCount, 1);
  ASSERT_TRUE(recorded.sharding.has_value());
  EXPECT_FALSE(recorded.sharding->IsReplicated());
  EXPECT_EQ(*recorded.sharding, HloSharding::PartialTile(
                                    TileAssignment({1, 2, 2}, {2, 2}, {1, 0})));

  EXPECT_EQ(FindInstruction(module.get(), "inspect"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Multiply(op::Parameter(0), op::Parameter(0)));
  EXPECT_TRUE(
      ShapeUtil::Compatible(root->shape(), ShapeUtil::MakeShape(F32, {4, 4})));
}

TEST_P(ShardyXLATest, TopKBatchMajorSmallKConvertGlobalToLocal) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule main, num_partitions=4, allow_spmd_sharding_propagation_to_output={true}

    ENTRY %main {
      %p0 = s32[16,512]{1,0} parameter(0), sharding={devices=[1,4]<=[4]}
      ROOT %topk = s32[16,4]{1,0} custom-call(%p0),
        custom_call_target="TopKBatchMajorSmallK",
        operand_layout_constraints={s32[16,512]{1,0}}
    })"));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  const HloInstruction* allGather =
      FindInstruction(module.get(), xla::HloOpcode::kAllGather);
  ASSERT_NE(allGather, nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(allGather->shape(),
                                    ShapeUtil::MakeShape(S32, {16, 512})));
  const HloInstruction* topk =
      FindInstruction(module.get(), xla::HloOpcode::kCustomCall);
  ASSERT_NE(topk, nullptr);
  EXPECT_EQ(topk->custom_call_target(), "TopKBatchMajorSmallK");
  EXPECT_EQ(topk->operand(0), allGather);
  EXPECT_TRUE(
      ShapeUtil::Compatible(topk->shape(), ShapeUtil::MakeShape(S32, {16, 4})));
}

// Verifies that an error reported via InspectShardingSetError aborts ShardyXLA
// partitioning and propagates the callback error status.
TEST_P(ShardyXLATest, InspectShardingCallbackErrorPropagated) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      %inspect = f32[8,4] custom-call(%p0), custom_call_target="InspectSharding",
        custom_call_has_side_effect=true
      ROOT %out = f32[8,4] multiply(%inspect, %inspect)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  JAX_InspectSharding_Callback cb;
  cb.data = nullptr;
  cb.call = +[](void* /*data*/, JAX_InspectSharding_Callback_Args* args) {
    jax::InspectShardingSetError(args, "simulated inspect_sharding error");
  };
  HloInstruction* inspect = FindInstruction(module.get(), "inspect");
  ASSERT_NE(inspect, nullptr);
  inspect->set_raw_backend_config_string(
      std::string(reinterpret_cast<const char*>(&cb), sizeof(cb)));

  // Prepare sharding format directly so we can assert on ShardyXLA::Run status.
  bool enableV3 =
      GetParam() == xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  module->add_frontend_attribute(std::string(xla::sdy::kImportMhloShardings),
                                 "t");
  xla::test_only::ShardingFormatPicker formatPicker(GetParam());
  ASSERT_THAT(formatPicker.Run(module.get()), IsOk());

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true, propagationOptions)
                  .Run(module.get()),
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("simulated inspect_sharding error")));
}

// Verifies end-to-end `ShardyXLA` HLO round-trip (`HloModule -> StableHLO ->
// Shardy -> VerifiedHloModule`) for a 2D batch-and-database-sharded
// `@PartialReduce` under `kConvertGlobalToLocal`. Detailed lowering variants
// are covered in `test/partial_reduce_export.mlir`.
TEST_P(ShardyXLATest, PartialReduceConvertGlobalToLocal) {
  const char* const hloString = R"(
    HloModule main, num_partitions=8, allow_spmd_sharding_propagation_to_output={true}

    %gt_comparator (lhs_val: f32[], rhs_val: f32[], lhs_idx: s32[], rhs_idx: s32[]) -> pred[] {
      %lhs_val = f32[] parameter(0)
      %rhs_val = f32[] parameter(1)
      %lhs_idx = s32[] parameter(2)
      %rhs_idx = s32[] parameter(3)
      ROOT %cmp = pred[] compare(%lhs_val, %rhs_val), direction=GT
    }

    ENTRY %main {
      %scores = f32[8,10000] parameter(0), sharding={devices=[2,4]<=[8]}
      %iota = s32[8,10000] iota(), iota_dimension=1, sharding={devices=[2,4]<=[8]}
      %init_val = f32[] constant(-inf)
      %init_idx = s32[] constant(-1)
      ROOT %pr = (f32[8,384]{1,0:T(4,128)}, s32[8,384]{1,0:T(4,128)}) custom-call(%scores, %iota, %init_val, %init_idx),
        custom_call_target="PartialReduce",
        called_computations={%gt_comparator},
        backend_config="{\"log2_reduction\": 5, \"reduction_dim\": 1, \"to_apply_type\": \"comparator\", \"top_k\": 10, \"recall_target\": 0.95}"
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  const HloInstruction* stageOneCall =
      FindInstruction(module.get(), xla::HloOpcode::kCustomCall);
  ASSERT_NE(stageOneCall, nullptr);
  EXPECT_EQ(stageOneCall->custom_call_target(), "PartialReduce");
  EXPECT_TRUE(ShapeUtil::Compatible(
      stageOneCall->shape(),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 128}),
                                 ShapeUtil::MakeShape(S32, {4, 128})})));
  EXPECT_THAT(stageOneCall->raw_backend_config_string(),
              HasSubstr("\"log2_reduction\":5"));
  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kAllGather), nullptr);
  const HloInstruction* reduce =
      FindInstruction(module.get(), xla::HloOpcode::kReduce);
  ASSERT_NE(reduce, nullptr);
  const auto isPickLhs =
      op::And(op::Not(op::And(op::Eq(op::Parameter(0), op::Constant()),
                              op::Eq(op::Parameter(1), op::Constant()))),
              op::Or(op::And(op::Eq(op::Parameter(2), op::Constant()),
                             op::Eq(op::Parameter(3), op::Constant())),
                     op::Gt(op::Parameter(0), op::Parameter(2))));
  EXPECT_THAT(
      reduce->to_apply()->root_instruction(),
      op::Tuple(op::Select(isPickLhs, op::Parameter(0), op::Parameter(2)),
                op::Select(isPickLhs, op::Parameter(1), op::Parameter(3))));
  EXPECT_TRUE(ShapeUtil::Compatible(
      module->entry_computation()->root_instruction()->shape(),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 384}),
                                 ShapeUtil::MakeShape(S32, {4, 384})})));
}

TEST_P(ShardyXLATest, PartialReduceComparatorNanAndNonConstInit) {
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> nanModule,
                       ParseAndReturnVerifiedModule(R"(
    HloModule main, num_partitions=8, allow_spmd_sharding_propagation_to_output={true}

    %gt_comparator (lv: f32[], rv: f32[], li: s32[], ri: s32[]) -> pred[] {
      %lv = f32[] parameter(0)
      %rv = f32[] parameter(1)
      %li = s32[] parameter(2)
      %ri = s32[] parameter(3)
      ROOT %cmp = pred[] compare(%lv, %rv), direction=GT
    }

    ENTRY %main {
      %scores = f32[4,1000] parameter(0), sharding={devices=[1,8]<=[8]}
      %iota = s32[4,1000] iota(), iota_dimension=1, sharding={devices=[1,8]<=[8]}
      %init_val = f32[] constant(nan)
      %init_idx = s32[] constant(-1)
      ROOT %pr = (f32[4,256]{1,0:T(4,128)}, s32[4,256]{1,0:T(4,128)}) custom-call(%scores, %iota, %init_val, %init_idx),
        custom_call_target="PartialReduce",
        called_computations={%gt_comparator},
        backend_config="{\"log2_reduction\": 2, \"reduction_dim\": 1, \"to_apply_type\": \"comparator\", \"top_k\": 10, \"recall_target\": 0.95}"
    })"));
  runShardyWithStablehloImport(nanModule.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);
  const HloInstruction* nanReduce =
      FindInstruction(nanModule.get(), xla::HloOpcode::kReduce);
  ASSERT_NE(nanReduce, nullptr);
  const auto isNanPickLhs =
      op::And(op::Not(op::And(op::Ne(op::Parameter(0), op::Parameter(0)),
                              op::Eq(op::Parameter(1), op::Constant()))),
              op::Or(op::And(op::Ne(op::Parameter(2), op::Parameter(2)),
                             op::Eq(op::Parameter(3), op::Constant())),
                     op::Gt(op::Parameter(0), op::Parameter(2))));
  EXPECT_THAT(
      nanReduce->to_apply()->root_instruction(),
      op::Tuple(op::Select(isNanPickLhs, op::Parameter(0), op::Parameter(2)),
                op::Select(isNanPickLhs, op::Parameter(1), op::Parameter(3))));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> nonConstModule,
                       ParseAndReturnVerifiedModule(R"(
    HloModule main, num_partitions=8, allow_spmd_sharding_propagation_to_output={true}

    %gt_comparator (lv: f32[], rv: f32[], li: s32[], ri: s32[]) -> pred[] {
      %lv = f32[] parameter(0)
      %rv = f32[] parameter(1)
      %li = s32[] parameter(2)
      %ri = s32[] parameter(3)
      ROOT %cmp = pred[] compare(%lv, %rv), direction=GT
    }

    ENTRY %main {
      %scores = f32[4,1000] parameter(0), sharding={devices=[1,8]<=[8]}
      %init_val = f32[] parameter(1), sharding={replicated}
      %iota = s32[4,1000] iota(), iota_dimension=1, sharding={devices=[1,8]<=[8]}
      %init_idx = s32[] constant(-1)
      ROOT %pr = (f32[4,256]{1,0:T(4,128)}, s32[4,256]{1,0:T(4,128)}) custom-call(%scores, %iota, %init_val, %init_idx),
        custom_call_target="PartialReduce",
        called_computations={%gt_comparator},
        backend_config="{\"log2_reduction\": 2, \"reduction_dim\": 1, \"to_apply_type\": \"comparator\", \"top_k\": 10, \"recall_target\": 0.95}"
    })"));
  runShardyWithStablehloImport(nonConstModule.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);
  const HloInstruction* fallbackReduce =
      FindInstruction(nonConstModule.get(), xla::HloOpcode::kReduce);
  ASSERT_NE(fallbackReduce, nullptr);
  const auto rawCmp = op::Gt(op::Parameter(0), op::Parameter(2));
  EXPECT_THAT(
      fallbackReduce->to_apply()->root_instruction(),
      op::Tuple(op::Select(rawCmp, op::Parameter(0), op::Parameter(2)),
                op::Select(rawCmp, op::Parameter(1), op::Parameter(3))));
}

TEST_P(ShardyXLATest, InvertDiagBlocksAndCompactWyConvertGlobalToLocal) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule main, num_partitions=4, allow_spmd_sharding_propagation_to_output={true,true,true,true,true,true}

    ENTRY %main {
      %p0 = f32[8,8]{1,0} parameter(0), sharding={devices=[2,2]<=[4]}
      %lower = f32[8,8]{0,1} custom-call(%p0),
        custom_call_target="InvertDiagBlocksLowerTriangular",
        operand_layout_constraints={f32[8,8]{1,0}},
        sharding={devices=[2,2]<=[4]}
      %upper = f32[8,8]{0,1} custom-call(%p0),
        custom_call_target="InvertDiagBlocksUpperTriangular",
        operand_layout_constraints={f32[8,8]{1,0}},
        sharding={devices=[2,2]<=[4]}
      %p1 = f32[6,16,16]{1,2,0} parameter(1), sharding={devices=[2,1,2]<=[4]}
      %wy = f32[6,16,16]{2,1,0} custom-call(%p1),
        custom_call_target="CompactWyHelper",
        operand_layout_constraints={f32[6,16,16]{1,2,0}},
        sharding={devices=[2,1,2]<=[4]}
      %p2_re = f32[4,16,16]{1,2,0} parameter(2), sharding={devices=[2,1,2]<=[4]}
      %p2_im = f32[4,16,16]{1,2,0} parameter(3), sharding={devices=[2,1,2]<=[4]}
      %wy_c64 = (f32[4,16,16]{2,1,0}, f32[4,16,16]{2,1,0}) custom-call(%p2_re, %p2_im),
        custom_call_target="CompactWyHelper",
        operand_layout_constraints={f32[4,16,16]{1,2,0}, f32[4,16,16]{1,2,0}},
        sharding={{devices=[2,1,2]<=[4]}, {devices=[2,1,2]<=[4]}}
      %wy_re = f32[4,16,16]{2,1,0} get-tuple-element(%wy_c64), index=0
      %p3 = f32[64,1,16,16]{0,3,2,1} parameter(4), sharding={devices=[2,1,2,1]<=[2,2]T(1,0)}
      %lane_batched = f32[64,1,16,16]{0,2,3,1} custom-call(%p3),
        custom_call_target="InvertDiagBlocksLowerTriangular",
        operand_layout_constraints={f32[64,1,16,16]{0,3,2,1}},
        sharding={devices=[2,1,1,2]<=[4]}
      %p4_re = f32[4,16,8]{2,1,0} parameter(5), sharding={devices=[2,2,1]<=[2,2]T(1,0)}
      %p4_im = f32[4,16,8]{2,1,0} parameter(6), sharding={devices=[2,2,1]<=[2,2]T(1,0)}
      %qr_c64 = (f32[4,16,8]{2,1,0}, f32[4,16,8]{2,1,0}, f32[4,8]{1,0}, f32[4,8]{1,0}) custom-call(%p4_re, %p4_im),
        custom_call_target="QrDecompositionBlock",
        operand_layout_constraints={f32[4,16,8]{2,1,0}, f32[4,16,8]{2,1,0}},
        sharding={{devices=[2,1,2]<=[4]}, {devices=[2,1,2]<=[4]}, {devices=[2,2]<=[4]}, {devices=[2,2]<=[4]}}
      %qr_re = f32[4,16,8]{2,1,0} get-tuple-element(%qr_c64), index=0
      ROOT %out = (f32[8,8]{0,1}, f32[8,8]{0,1}, f32[6,16,16]{2,1,0}, f32[4,16,16]{2,1,0}, f32[64,1,16,16]{0,2,3,1}, f32[4,16,8]{2,1,0}) tuple(%lower, %upper, %wy, %wy_re, %lane_batched, %qr_re)
    })"));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kAllGather), nullptr);
  int customCallCount = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() != xla::HloOpcode::kCustomCall) {
      continue;
    }
    ++customCallCount;
    if (inst->custom_call_target() == "InvertDiagBlocksLowerTriangular" ||
        inst->custom_call_target() == "InvertDiagBlocksUpperTriangular") {
      if (inst->shape().dimensions().size() == 4) {
        EXPECT_EQ(inst->shape(), ShapeUtil::MakeShapeWithDenseLayout(
                                     F32, {16, 1, 16, 16}, {0, 2, 3, 1}));
      } else {
        EXPECT_TRUE(ShapeUtil::Compatible(inst->shape(),
                                          ShapeUtil::MakeShape(F32, {8, 8})));
      }
    } else if (inst->custom_call_target() == "QrDecompositionBlock") {
      EXPECT_TRUE(ShapeUtil::Compatible(
          inst->shape(),
          ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {2, 16, 8}),
                                     ShapeUtil::MakeShape(F32, {2, 16, 8}),
                                     ShapeUtil::MakeShape(F32, {2, 8}),
                                     ShapeUtil::MakeShape(F32, {2, 8})})));
    } else if (inst->custom_call_target() == "CompactWyHelper") {
      if (inst->shape().IsTuple()) {
        EXPECT_TRUE(ShapeUtil::Compatible(
            inst->shape(), ShapeUtil::MakeTupleShape(
                               {ShapeUtil::MakeShape(F32, {1, 16, 16}),
                                ShapeUtil::MakeShape(F32, {1, 16, 16})})));
      } else {
        EXPECT_TRUE(ShapeUtil::Compatible(
            inst->shape(), ShapeUtil::MakeShape(F32, {3, 16, 16})));
      }
    }
  }
  EXPECT_EQ(customCallCount, 6);
}

TEST_P(ShardyXLATest, EighTpuConvertGlobalToLocal) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule main, num_partitions=4, allow_spmd_sharding_propagation_to_output={true,true,true,true,true,true}

    ENTRY %main {
      %p0 = f32[8,8]{1,0} parameter(0), sharding={devices=[2,2]<=[4]}
      %eigh_2d = (f32[8]{0}, f32[8]{0}, f32[8,8]{1,0}, f32[8,8]{1,0}, f32[8,8]{1,0}, f32[8,8]{1,0}) custom-call(%p0, %p0, %p0, %p0),
        custom_call_target="EighTpu",
        operand_layout_constraints={f32[8,8]{1,0}, f32[8,8]{1,0}, f32[8,8]{1,0}, f32[8,8]{1,0}},
        sharding={{devices=[2,2]<=[4] last_tile_dim_replicate}, {devices=[2,2]<=[4] last_tile_dim_replicate}, {devices=[2,2]<=[2,2]T(1,0)}, {devices=[2,2]<=[2,2]T(1,0)}, {devices=[2,2]<=[2,2]T(1,0)}, {devices=[2,2]<=[2,2]T(1,0)}}
      %w_2d = f32[8]{0} get-tuple-element(%eigh_2d), index=0
      %v_2d = f32[8,8]{1,0} get-tuple-element(%eigh_2d), index=2
      %p1 = f32[6,8,8]{2,1,0} parameter(1), sharding={devices=[2,2,1]<=[4]}
      %eigh_xy_none = (f32[6,8]{1,0}, f32[6,8]{1,0}, f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}) custom-call(%p1, %p1, %p1, %p1),
        custom_call_target="EighTpu",
        operand_layout_constraints={f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}, f32[6,8,8]{2,1,0}}
      %w_xy_none = f32[6,8]{1,0} get-tuple-element(%eigh_xy_none), index=0
      %v_xy_none = f32[6,8,8]{2,1,0} get-tuple-element(%eigh_xy_none), index=2
      %p2 = f32[5,8,8]{2,1,0} parameter(2), sharding={devices=[1,2,2]<=[4]}
      %eigh_none_xy = (f32[5,8]{1,0}, f32[5,8]{1,0}, f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}) custom-call(%p2, %p2, %p2, %p2),
        custom_call_target="EighTpu",
        operand_layout_constraints={f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}, f32[5,8,8]{2,1,0}}
      %w_none_xy = f32[5,8]{1,0} get-tuple-element(%eigh_none_xy), index=0
      %v_none_xy = f32[5,8,8]{2,1,0} get-tuple-element(%eigh_none_xy), index=2
      ROOT %out = (f32[8]{0}, f32[8,8]{1,0}, f32[6,8]{1,0}, f32[6,8,8]{2,1,0}, f32[5,8]{1,0}, f32[5,8,8]{2,1,0}) tuple(%w_2d, %v_2d, %w_xy_none, %v_xy_none, %w_none_xy, %v_none_xy)
    })"));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kAllGather), nullptr);
  std::vector<Shape> customCallShapes;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == xla::HloOpcode::kCustomCall) {
      EXPECT_EQ(inst->custom_call_target(), "EighTpu");
      customCallShapes.push_back(inst->shape());
    }
  }
  ASSERT_EQ(customCallShapes.size(), 3);
  auto expectedTuple = [](const Shape& w, const Shape& v) {
    return ShapeUtil::MakeTupleShape({w, w, v, v, v, v});
  };
  EXPECT_TRUE(ShapeUtil::Compatible(
      customCallShapes[0], expectedTuple(ShapeUtil::MakeShape(F32, {8}),
                                         ShapeUtil::MakeShape(F32, {8, 8}))));
  EXPECT_TRUE(ShapeUtil::Compatible(
      customCallShapes[1],
      expectedTuple(ShapeUtil::MakeShape(F32, {3, 8}),
                    ShapeUtil::MakeShape(F32, {3, 8, 8}))));
  EXPECT_TRUE(ShapeUtil::Compatible(
      customCallShapes[2],
      expectedTuple(ShapeUtil::MakeShape(F32, {5, 8}),
                    ShapeUtil::MakeShape(F32, {5, 8, 8}))));
}

// End-to-end smoke test confirming valid cross-device-order reshard lowering
// succeeds under shardy-verbose (kShardyVerbose in xla_dump_hlo_pass_re) even
// when verifySingleMeshConsistency starts false. Because
// VerifySingleMeshConsistencyPass leaves valid IR unchanged, invalid-IR
// rejection and pass-level option wiring are covered in Shardy export tests.
TEST_P(ShardyXLATest, ShardyVerboseLowersCrossDeviceOrderReshardsSmokeTest) {
  const char* const hloString = R"(
    HloModule main, num_partitions=8

    ENTRY %main (Arg_0: f32[8,16], Arg_1: f32[8,16]) -> f32[8,16] {
      %Arg_0 = f32[8,16]{1,0} parameter(0), sharding={devices=[2,4]<=[8]}
      %Arg_1 = f32[8,16]{1,0} parameter(1), sharding={devices=[4,2]<=[2,4]T(1,0)}
      ROOT %add = f32[8,16]{1,0} add(%Arg_0, %Arg_1), sharding={devices=[4,2]<=[2,4]T(1,0)}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  module->mutable_config().mutable_debug_options().set_xla_dump_hlo_pass_re(
      std::string(kShardyVerbose));

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  propagationOptions.verifySingleMeshConsistency = false;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      ShapeUtil::Compatible(root->shape(), ShapeUtil::MakeShape(F32, {2, 8})));
}

struct ShardyXLADumpTestCase {
  std::string testName;
  std::string moduleName;
  std::string passRe;
  std::string moduleRe;
  bool enableDumping;
  bool expectDump;
};

class ShardyXLADumpTest
    : public ShardyXLATestV2Only,
      public ::testing::WithParamInterface<ShardyXLADumpTestCase> {};

TEST_P(ShardyXLADumpTest, RespectsDumpOptions) {
  const ShardyXLADumpTestCase& param = GetParam();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory tempDir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string hloString = absl::StrCat("HloModule ", param.moduleName, R"(
    ENTRY %entry {
      p0 = f32[6,3] parameter(0)
      p1 = f32[6,3] parameter(1)
      copy.p0 = f32[6,3] copy(p0)
      copy.p1 = f32[6,3] copy(p1)
      add = f32[6,3] add(copy.p0, copy.p1), sharding={devices=[2,1]<=[2]}
      ROOT result = f32[6,3] copy(add)
    })");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  DebugOptions& debugOptions = module->mutable_config().mutable_debug_options();
  debugOptions.set_xla_enable_dumping(param.enableDumping);
  debugOptions.set_xla_dump_to(tempDir.path());
  debugOptions.set_xla_dump_hlo_pass_re(param.passRe);
  debugOptions.set_xla_dump_hlo_module_re(param.moduleRe);

  runShardyWithStablehloImport(module.get());

  std::string shardyDir = tsl::io::JoinPath(tempDir.path(), "shardy");
  std::vector<std::string> dumpFiles;
  ASSERT_THAT(tsl::Env::Default()->GetMatchingPaths(
                  tsl::io::JoinPath(shardyDir, "*", "*.mlir"), &dumpFiles),
              IsOk());
  if (param.expectDump) {
    EXPECT_THAT(tsl::Env::Default()->IsDirectory(shardyDir), IsOk());
    EXPECT_THAT(dumpFiles, Not(IsEmpty()));
  } else {
    EXPECT_THAT(tsl::Env::Default()->IsDirectory(shardyDir), Not(IsOk()));
    EXPECT_THAT(dumpFiles, IsEmpty());
  }
}

TEST_F(ShardyXLATestV2Only, DumpToSpongeRespectsTestUndeclaredOutputsDir) {
  std::string savedOutputsDir;
  bool hadOutputsDir = tsl::io::GetTestUndeclaredOutputsDir(&savedOutputsDir);
  absl::Cleanup restoreEnv = [&] {
    if (hadOutputsDir) {
      tsl::setenv("TEST_UNDECLARED_OUTPUTS_DIR", savedOutputsDir.c_str(),
                  /*overwrite=*/true);
    } else {
      tsl::unsetenv("TEST_UNDECLARED_OUTPUTS_DIR");
    }
  };

  constexpr absl::string_view kHloString = R"(
    HloModule sponge_module
    ENTRY %entry {
      p0 = f32[6,3] parameter(0)
      p1 = f32[6,3] parameter(1)
      copy.p0 = f32[6,3] copy(p0)
      copy.p1 = f32[6,3] copy(p1)
      add = f32[6,3] add(copy.p0, copy.p1), sharding={devices=[2,1]<=[2]}
      ROOT result = f32[6,3] copy(add)
    })";

  // 1. Unset TEST_UNDECLARED_OUTPUTS_DIR: should not crash or dump.
  tsl::unsetenv("TEST_UNDECLARED_OUTPUTS_DIR");
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kHloString));
    DebugOptions& debugOptions =
        module->mutable_config().mutable_debug_options();
    debugOptions.set_xla_dump_to("sponge");
    debugOptions.set_xla_dump_hlo_pass_re(".*shardy.*");
    runShardyWithStablehloImport(module.get());
  }

  // 2. Empty TEST_UNDECLARED_OUTPUTS_DIR: should not dump into relative path.
  tsl::setenv("TEST_UNDECLARED_OUTPUTS_DIR", "", /*overwrite=*/true);
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kHloString));
    DebugOptions& debugOptions =
        module->mutable_config().mutable_debug_options();
    debugOptions.set_xla_dump_to("sponge");
    debugOptions.set_xla_dump_hlo_pass_re(".*shardy.*");
    runShardyWithStablehloImport(module.get());
  }

  // 3. Valid TEST_UNDECLARED_OUTPUTS_DIR: dumps into that directory.
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory tempDir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  tsl::setenv("TEST_UNDECLARED_OUTPUTS_DIR", tempDir.path().c_str(),
              /*overwrite=*/true);
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kHloString));
    DebugOptions& debugOptions =
        module->mutable_config().mutable_debug_options();
    debugOptions.set_xla_dump_to("sponge");
    debugOptions.set_xla_dump_hlo_pass_re(".*shardy.*");
    runShardyWithStablehloImport(module.get());
  }
  std::string shardyDir = tsl::io::JoinPath(tempDir.path(), "shardy");
  std::vector<std::string> dumpFiles;
  ASSERT_THAT(tsl::Env::Default()->GetMatchingPaths(
                  tsl::io::JoinPath(shardyDir, "*", "*.mlir"), &dumpFiles),
              IsOk());
  EXPECT_THAT(tsl::Env::Default()->IsDirectory(shardyDir), IsOk());
  EXPECT_THAT(dumpFiles, Not(IsEmpty()));
}

constexpr absl::string_view kTestCApiCustomPartitionTarget =
    "TestCApiCustomSPMDPartitioning";

// Registers one stateless C-API custom call partitioner once per test process
// to exercise `custom_partition_callback.cc` end-to-end.
void ensureTestCApiCustomPartitionerRegistered() {
  static const bool kRegistered = []() {
    static JAX_CustomCallPartitioner_Callbacks callbacks = {};
    callbacks.version = 0;
    callbacks.dtor = +[](JAX_CustomCallPartitioner_Callbacks*) {};
    callbacks.partition = +[](JAX_CustomCallPartitioner_Callbacks* /*data*/,
                              JAX_CustomCallPartitioner_Partition_Args* args) {
      auto parsed = jax::ReadArgs(args);
      if (!parsed.ok()) {
        jax::PopulateResults(parsed.status(), args);
        return;
      }
      auto& [argShapes, argShardings, resultShape, resultSharding,
             backendConfig] = *parsed;
      HloSharding expectedS0 = HloSharding::IotaTile({2, 2});
      HloSharding expectedS1 =
          HloSharding::PartialTile(TileAssignment({2, 2}, {2, 2}, {1, 0}));
      EXPECT_EQ(argShapes.size(), 2);
      EXPECT_TRUE(
          ShapeUtil::Equal(argShapes[0], ShapeUtil::MakeShape(F32, {8, 4})));
      EXPECT_TRUE(
          ShapeUtil::Equal(argShapes[1], ShapeUtil::MakeShape(F32, {4})));
      EXPECT_TRUE(ShapeUtil::Equal(
          resultShape,
          ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {8, 4}),
                                     ShapeUtil::MakeShape(F32, {4})})));
      EXPECT_EQ(argShardings[0], expectedS0);
      EXPECT_EQ(argShardings[1], expectedS1);
      EXPECT_TRUE(resultSharding.has_value() && resultSharding->IsTuple());

      const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<4x2xf32>, %arg1: tensor<2xf32>)
            -> (tensor<4x2xf32>, tensor<2xf32>) {
          %bcast = stablehlo.broadcast_in_dim %arg1, dims = [1]
              : (tensor<2xf32>) -> tensor<4x2xf32>
          %sum = stablehlo.add %arg0, %bcast : tensor<4x2xf32>
          %sq = stablehlo.multiply %arg1, %arg1 : tensor<2xf32>
          return %sum, %sq : tensor<4x2xf32>, tensor<2xf32>
        }
      })";
      jax::PopulateResults(
          std::make_tuple(std::string(mlirModule),
                          std::vector<HloSharding>{expectedS0, expectedS1},
                          *resultSharding),
          args);
    };
    RegisterCustomCallPartitioner(
        kTestCApiCustomPartitionTarget,
        jax::CreateCApiCustomCallPartitioner(&callbacks));
    return true;
  }();
  (void)kRegistered;
}

// Lightweight C++ `CustomCallPartitioner` backed by a test lambda.
class LambdaCustomCallPartitioner : public CustomCallPartitioner {
 public:
  using PartitionFn =
      std::function<absl::StatusOr<std::optional<CustomCallPartitionResult>>(
          absl::Span<const Shape> argShapes,
          absl::Span<const std::optional<HloSharding>> argShardings,
          const Shape& resultShape,
          const std::optional<HloSharding>& resultSharding,
          absl::string_view backendConfig)>;

  explicit LambdaCustomCallPartitioner(PartitionFn fn) : fn_(std::move(fn)) {}

  bool SupportsMlirPartitioning() const override { return true; }

  absl::StatusOr<std::optional<CustomCallPartitionResult>> PartitionToMlir(
      absl::Span<const Shape> argShapes,
      absl::Span<const std::optional<HloSharding>> argShardings,
      const Shape& resultShape,
      const std::optional<HloSharding>& resultSharding,
      absl::string_view backendConfig) const override {
    return fn_(argShapes, argShardings, resultShape, resultSharding,
               backendConfig);
  }

 private:
  PartitionFn fn_;
};

// Registers a unique `CustomCallPartitioner` for the active test instantiation
// and points every custom call in `insts` at its target name.
void registerTestCustomCallPartitioner(
    absl::Span<HloInstruction* const> insts,
    std::unique_ptr<CustomCallPartitioner> partitioner,
    absl::string_view suffix = "") {
  static std::atomic<int64_t> nextId{0};
  std::string target = absl::StrCat(
      "TestCustomSPMD_", UnitTest::GetInstance()->current_test_info()->name(),
      suffix, "_", nextId.fetch_add(1, std::memory_order_relaxed));
  RegisterCustomCallPartitioner(target, std::move(partitioner));
  for (HloInstruction* inst : insts) {
    inst->set_custom_call_target(target);
  }
}

void registerTestCustomCallPartitioner(
    absl::Span<HloInstruction* const> insts,
    LambdaCustomCallPartitioner::PartitionFn fn,
    absl::string_view suffix = "") {
  registerTestCustomCallPartitioner(
      insts, std::make_unique<LambdaCustomCallPartitioner>(std::move(fn)),
      suffix);
}

// Verifies multi-operand, multi-result tuple C-API custom call partitioning
// passes exact global shapes and V2 shardings and lowers @main cleanly without
// introducing boundary collectives when shardings already match.
TEST_P(ShardyXLATest, CustomSPMDPartitioningMultiResultTuple) {
  ensureTestCApiCustomPartitionerRegistered();
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      %p1 = f32[4] parameter(1), sharding={devices=[2,2]<=[2,2]T(1,0) last_tile_dim_replicate}
      ROOT %call = (f32[8,4], f32[4]) custom-call(%p0, %p1),
        custom_call_target="TestCApiCustomSPMDPartitioning",
        sharding={{devices=[2,2]<=[4]}, {devices=[2,2]<=[2,2]T(1,0) last_tile_dim_replicate}}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kAllGather), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCollectivePermute),
            nullptr);
  const HloComputation* entry = module->entry_computation();
  EXPECT_TRUE(ShapeUtil::Compatible(entry->parameter_instruction(0)->shape(),
                                    ShapeUtil::MakeShape(F32, {4, 2})));
  EXPECT_TRUE(ShapeUtil::Compatible(entry->parameter_instruction(1)->shape(),
                                    ShapeUtil::MakeShape(F32, {2})));
  EXPECT_TRUE(ShapeUtil::Compatible(
      entry->root_instruction()->shape(),
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 2}),
                                 ShapeUtil::MakeShape(F32, {2})})));
}

// Verifies that when the partition callback overrides operand and result
// shardings (e.g. forcing replication on sharded inputs/outputs), Shardy emits
// the required boundary collective reshards.
TEST_P(ShardyXLATest, CustomSPMDPartitioningShardingOverride) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      ROOT %call = f32[8,4] custom-call(%p0),
        custom_call_target="Placeholder",
        sharding={devices=[2,2]<=[4]},
        frontend_attributes={xla.sdy.sharding_rule="#sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=4}, custom>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call")},
      [](absl::Span<const Shape> /*argShapes*/,
         absl::Span<const std::optional<HloSharding>> argShardings,
         const Shape& /*resultShape*/,
         const std::optional<HloSharding>& resultSharding,
         absl::string_view /*backendConfig*/)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        EXPECT_EQ(argShardings[0], HloSharding::IotaTile({2, 2}));
        EXPECT_EQ(resultSharding, HloSharding::IotaTile({2, 2}));
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<8x4xf32>) -> tensor<8x4xf32> {
          %neg = stablehlo.negate %arg0 : tensor<8x4xf32>
          return %neg : tensor<8x4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {HloSharding::Replicate()},
            HloSharding::Replicate(),
        };
      });

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kAllGather), nullptr);
  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kDynamicSlice),
            nullptr);
  const HloInstruction* negate =
      FindInstruction(module.get(), xla::HloOpcode::kNegate);
  ASSERT_NE(negate, nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(negate->shape(),
                                    ShapeUtil::MakeShape(F32, {8, 4})));
  EXPECT_TRUE(ShapeUtil::Compatible(
      module->entry_computation()->root_instruction()->shape(),
      ShapeUtil::MakeShape(F32, {4, 2})));
}

// Verifies uneven global shape partitioning (`f32[14]` across 4 shards ->
// shard shape `f32[4]`) passes unpadded `f32[14]` to callbacks and inserts
// pad-to-16 before partitioning and slice-to-14 after gathering.
TEST_P(ShardyXLATest, CustomSPMDPartitioningUnevenPadding) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[14] parameter(0)
      %call0 = f32[14] custom-call(%p0),
        custom_call_target="Placeholder",
        sharding={devices=[4]<=[4]}
      %call1 = f32[14] custom-call(%call0),
        custom_call_target="Placeholder",
        sharding={devices=[4]<=[4]}
      ROOT %out = f32[14] add(%call1, %call1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  auto callCount = std::make_shared<int>(0);
  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call0"),
       FindInstruction(module.get(), "call1")},
      [callCount](absl::Span<const Shape> argShapes,
                  absl::Span<const std::optional<HloSharding>> /*argShardings*/,
                  const Shape& resultShape,
                  const std::optional<HloSharding>& /*resultSharding*/,
                  absl::string_view /*backendConfig*/)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        ++(*callCount);
        // Verify that the callback receives unpadded f32[14], not f32[16].
        EXPECT_TRUE(
            ShapeUtil::Equal(argShapes[0], ShapeUtil::MakeShape(F32, {14})));
        EXPECT_TRUE(
            ShapeUtil::Equal(resultShape, ShapeUtil::MakeShape(F32, {14})));
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
          %dbl = stablehlo.add %arg0, %arg0 : tensor<4xf32>
          return %dbl : tensor<4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {HloSharding::IotaTile({4})},
            HloSharding::IotaTile({4}),
        };
      });

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_EQ(*callCount, 2);
  EXPECT_EQ(FindInstruction(module.get(), xla::HloOpcode::kCustomCall),
            nullptr);
  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kPad), nullptr);
  EXPECT_NE(FindInstruction(module.get(), xla::HloOpcode::kSlice), nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(
      module->entry_computation()->root_instruction()->shape(),
      ShapeUtil::MakeShape(F32, {14})));
}

// Verifies callback module inlining across multiple custom calls and Stage 6
// outer collectives: helper calls are inlined and DCE'd, `xla.scaled_dot`
// composite decompositions and colliding RGV3 `sdy.mesh` symbols are renamed
// uniquely (while unused `sdy.mesh` symbols are dropped), and positive channel
// handles are shifted without breaking paired send/recv channels.
TEST_P(ShardyXLATest, CustomSPMDPartitioningInlineCallbackModule) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      %call0 = f32[8,4] custom-call(%p0),
        custom_call_target="Placeholder",
        sharding={devices=[2,2]<=[4]}
      ROOT %call1 = f32[8,4] custom-call(%call0),
        custom_call_target="Placeholder",
        sharding={devices=[2,1,2]<=[4] last_tile_dim_replicate}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call0")},
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const mlirModule = R"(
      module {
        func.func @helper(%x: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %neg = stablehlo.negate %x : tensor<4x2xf32>
          return %neg : tensor<4x2xf32>
        }
        func.func private @scaled_dot_decomp(%x: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %add = stablehlo.add %x, %x : tensor<4x2xf32>
          return %add : tensor<4x2xf32>
        }
        func.func @main(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %h = call @helper(%arg0) : (tensor<4x2xf32>) -> tensor<4x2xf32>
          %tok = stablehlo.after_all : !stablehlo.token
          %send_tok = "stablehlo.send"(%h, %tok) {
            channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
            is_host_transfer = false
          } : (tensor<4x2xf32>, !stablehlo.token) -> !stablehlo.token
          %recv:2 = "stablehlo.recv"(%send_tok) {
            channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
            is_host_transfer = false
          } : (!stablehlo.token) -> (tensor<4x2xf32>, !stablehlo.token)
          %ar = "stablehlo.all_reduce"(%recv#0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
          }) {
            channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
            replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
            use_global_device_ids
          } : (tensor<4x2xf32>) -> tensor<4x2xf32>
          %c = stablehlo.composite "xla.scaled_dot" %ar {
            decomposition = @scaled_dot_decomp
          } : (tensor<4x2xf32>) -> tensor<4x2xf32>
          return %c : tensor<4x2xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_0");
  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call1")},
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const mlirModule = R"(
      module {
        sdy.mesh @mesh = <["x"=2, "y"=2]>
        sdy.mesh @unused_mesh = <["u"=4]>
        func.func private @scaled_dot_decomp(%x: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %mul = stablehlo.multiply %x, %x : tensor<4x2xf32>
          return %mul : tensor<4x2xf32>
        }
        func.func @main(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %ar = "stablehlo.all_reduce"(%arg0) ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = stablehlo.add %lhs, %rhs : tensor<f32>
            stablehlo.return %sum : tensor<f32>
          }) {
            channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
            replica_groups = #stablehlo.replica_group_mesh_axes<
                mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>,
            use_global_device_ids
          } : (tensor<4x2xf32>) -> tensor<4x2xf32>
          %c = stablehlo.composite "xla.scaled_dot" %ar {
            decomposition = @scaled_dot_decomp
          } : (tensor<4x2xf32>) -> tensor<4x2xf32>
          return %c : tensor<4x2xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_1");

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  EXPECT_NE(FindInstruction(module.get(), HloOpcode::kNegate), nullptr);
  for (const HloComputation* comp : module->computations()) {
    EXPECT_THAT(comp->name(), ::testing::Not(HasSubstr("helper")));
  }

  std::vector<const HloInstruction*> compositeCalls;
  absl::flat_hash_set<int64_t> nonSendRecvChannels;
  int64_t sendChannel = -1;
  int64_t recvChannel = -1;
  for (const HloInstruction* inst :
       module->entry_computation()->MakeInstructionPostOrder()) {
    if (inst->opcode() == HloOpcode::kCall) {
      EXPECT_TRUE(inst->is_composite());
      compositeCalls.push_back(inst);
    }
    if (const auto* ch = DynCast<HloChannelInstruction>(inst);
        ch && ch->channel_id().has_value()) {
      EXPECT_GT(*ch->channel_id(), 0);
      if (inst->opcode() == HloOpcode::kSend) {
        sendChannel = *ch->channel_id();
      } else if (inst->opcode() == HloOpcode::kRecv) {
        recvChannel = *ch->channel_id();
      } else if (inst->opcode() != HloOpcode::kSendDone &&
                 inst->opcode() != HloOpcode::kRecvDone) {
        EXPECT_TRUE(nonSendRecvChannels.insert(*ch->channel_id()).second);
      }
    }
  }
  ASSERT_EQ(compositeCalls.size(), 2);
  EXPECT_EQ(compositeCalls[0]->to_apply()->root_instruction()->opcode(),
            HloOpcode::kAdd);
  EXPECT_EQ(compositeCalls[1]->to_apply()->root_instruction()->opcode(),
            HloOpcode::kMultiply);
  EXPECT_EQ(compositeCalls[1]->operand(0)->opcode(), HloOpcode::kAllReduce);
  EXPECT_EQ(
      compositeCalls[1]->operand(0)->device_list()->flattened_replica_groups(),
      (std::vector<std::vector<int64_t>>{{0, 2}, {1, 3}}));
  EXPECT_GT(sendChannel, 0);
  EXPECT_EQ(sendChannel, recvChannel);
  EXPECT_FALSE(nonSendRecvChannels.contains(sendChannel));
  EXPECT_GE(nonSendRecvChannels.size(), 3);
}

// Verifies custom call partitioning inside a partially manual computation on a
// non-iota mesh shards only along the remaining free mesh axes and remaps
// physical device IDs to logical mesh coordinates.
TEST_P(ShardyXLATest, CustomSPMDPartitioningManualComputationPartialManual) {
  const char* const hloString = R"(
    HloModule sdy_manual_partial, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2], device_ids=[2, 0, 3, 1]>}}

    xla.sdy.manual_computation_body.0 {
      %arg0 = f32[4,8] parameter(0)
      ROOT %call = f32[4,8] custom-call(%arg0),
        custom_call_target="Placeholder",
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{}, {\"b\"}]>"}
    }

    ENTRY %main {
      %p0 = f32[8,8] parameter(0), sharding={devices=[2,2]2,0,3,1},
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %g2l = (f32[4,8]) custom-call(%p0), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local_param = f32[4,8] get-tuple-element(%g2l), index=0
      %call = f32[4,8] call(%local_param), to_apply=xla.sdy.manual_computation_body.0
      ROOT %l2g = f32[8,8] custom-call(%call), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>"
        }
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call")},
      [](absl::Span<const Shape> argShapes,
         absl::Span<const std::optional<HloSharding>> argShardings,
         const Shape& /*resultShape*/,
         const std::optional<HloSharding>& resultSharding,
         absl::string_view /*backendConfig*/)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        EXPECT_TRUE(
            ShapeUtil::Equal(argShapes[0], ShapeUtil::MakeShape(F32, {4, 8})));
        if (!argShardings[0].has_value()) {
          return absl::InternalError("Expected argShardings[0]");
        }
        EXPECT_EQ(argShardings[0]->ToString(),
                  "{devices=[1,2,2]2,3,0,1 last_tile_dim_replicate}");
        EXPECT_EQ(resultSharding, argShardings[0]);
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
          %mul = stablehlo.multiply %arg0, %arg0 : tensor<4x4xf32>
          return %mul : tensor<4x4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {*argShardings[0]},
            *argShardings[0],
        };
      });

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardy(module.get(), /*stablehloImport=*/false,
            /*runSdyShardingPropagation=*/true, /*expectChanged=*/true,
            propagationOptions);

  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(
      module->entry_computation()->root_instruction()->shape(),
      ShapeUtil::MakeShape(F32, {4, 4})));
}

// Verifies V3 `NamedSharding` returns from C++ partitioners take the direct
// path when the mesh matches `resolvedMesh` (even with different axis names on
// a non-iota mesh) and fall back cleanly to V2 tile factorization when the
// callback uses a differently factored mesh.
TEST_P(ShardyXLATest, CustomSPMDPartitioningNamedShardingDirectAndFallback) {
  const char* const hloString = R"(
    HloModule sdy_named_sharding, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2], device_ids=[2, 0, 3, 1]>}}

    ENTRY %main {
      %p0 = f32[8,4] parameter(0),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %call0 = f32[8,4] custom-call(%p0),
        custom_call_target="Placeholder",
        frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>"}
      %call1 = f32[8,4] custom-call(%call0),
        custom_call_target="Placeholder",
        frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"a\", \"b\"}, {}]>]>"}
      ROOT %out = f32[8,4] custom-call(%call1),
        custom_call_target="xla.sdy.FuncResultSharding",
        frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"a\", \"b\"}, {}]>]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  // Matching non-iota mesh with different axis names -> direct NamedSharding
  // conversion path without V3ToV2Sharding.
  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call0")},
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        Mesh matchingMesh(Array<int64_t>({{2, 0}, {3, 1}}), {"x", "y"});
        HloSharding named(NamedSharding(
            matchingMesh,
            {NamedSharding::DimensionSharding({AxisRef(0)}, /*is_closed=*/true),
             NamedSharding::DimensionSharding({AxisRef(1)},
                                              /*is_closed=*/true)}));
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %neg = stablehlo.negate %arg0 : tensor<4x2xf32>
          return %neg : tensor<4x2xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {named},
            named,
        };
      },
      "_direct");

  // Differently factored 1D mesh -> V3ToV2Sharding + tile factorization
  // fallback across ["a"=2, "b"=2].
  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call1")},
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        Array<int64_t> flatDevices({4});
        flatDevices.SetValues({2, 0, 3, 1});
        Mesh flatMesh(std::move(flatDevices), {"flat"});
        HloSharding named(NamedSharding(
            flatMesh,
            {NamedSharding::DimensionSharding({AxisRef(0)}, /*is_closed=*/true),
             NamedSharding::DimensionSharding({}, /*is_closed=*/true)}));
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
          %add = stablehlo.add %arg0, %arg0 : tensor<2x4xf32>
          return %add : tensor<2x4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {named},
            named,
        };
      },
      "_fallback");

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardy(module.get(), /*stablehloImport=*/false,
            /*runSdyShardingPropagation=*/true, /*expectChanged=*/true,
            propagationOptions);

  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* negate =
      FindInstruction(module.get(), HloOpcode::kNegate);
  ASSERT_NE(negate, nullptr);
  EXPECT_TRUE(ShapeUtil::Compatible(negate->shape(),
                                    ShapeUtil::MakeShape(F32, {4, 2})));
  const HloInstruction* add = FindInstruction(module.get(), HloOpcode::kAdd);
  ASSERT_NE(add, nullptr);
  EXPECT_TRUE(
      ShapeUtil::Compatible(add->shape(), ShapeUtil::MakeShape(F32, {2, 4})));
  EXPECT_TRUE(ShapeUtil::Compatible(
      module->entry_computation()->root_instruction()->shape(),
      ShapeUtil::MakeShape(F32, {2, 4})));
}

// Verifies that GSPMD-only `CustomCallPartitioner` subclasses (which inherit
// `SupportsMlirPartitioning() == false`) are skipped by Shardy's MLIR custom
// call partitioner without invoking `PartitionToMlir`.
TEST_P(ShardyXLATest, CustomSPMDPartitioningSkipsGspmdOnlyPartitioner) {
  class GspmdOnlyCustomCallPartitioner : public CustomCallPartitioner {
   public:
    absl::StatusOr<std::optional<CustomCallPartitionResult>> PartitionToMlir(
        absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
        const Shape&, const std::optional<HloSharding>&,
        absl::string_view) const override {
      ADD_FAILURE() << "PartitionToMlir must not be called for GSPMD-only "
                       "CustomCallPartitioner";
      return absl::InternalError("unexpected PartitionToMlir call");
    }
  };

  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      ROOT %call = f32[8,4] custom-call(%p0),
        custom_call_target="Placeholder",
        sharding={devices=[2,2]<=[4]},
        frontend_attributes={xla.sdy.sharding_rule="#sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=4}>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));

  registerTestCustomCallPartitioner(
      {FindInstruction(module.get(), "call")},
      std::make_unique<GspmdOnlyCustomCallPartitioner>());

  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardyWithStablehloImport(module.get(),
                               /*runSdyShardingPropagation=*/true,
                               /*expectChanged=*/true, propagationOptions);

  const HloInstruction* call =
      FindInstruction(module.get(), HloOpcode::kCustomCall);
  ASSERT_NE(call, nullptr);
  EXPECT_TRUE(
      ShapeUtil::Compatible(call->shape(), ShapeUtil::MakeShape(F32, {4, 2})));
}

// Verifies that partition callback errors and invalid callback MLIR modules
// abort ShardyXLA cleanly and surface diagnostic messages.
TEST_P(ShardyXLATest, CustomSPMDPartitioningCallbackErrorPropagated) {
  const char* const hloString = R"(
    HloModule main, num_partitions=4

    ENTRY %main {
      %p0 = f32[8,4] parameter(0), sharding={devices=[2,2]<=[4]}
      ROOT %call = f32[8,4] custom-call(%p0),
        custom_call_target="Placeholder",
        sharding={devices=[2,2]<=[4]}
    })";
  auto runExpectingError = [&](LambdaCustomCallPartitioner::PartitionFn fn,
                               absl::string_view suffix,
                               const char* expectedSubstring) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hloString));
    registerTestCustomCallPartitioner({FindInstruction(module.get(), "call")},
                                      std::move(fn), suffix);
    bool enableV3 = GetParam() ==
                    xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_enable_hlo_sharding_v3(enableV3);
    module->add_frontend_attribute(std::string(xla::sdy::kImportMhloShardings),
                                   "t");
    xla::test_only::ShardingFormatPicker formatPicker(GetParam());
    ASSERT_THAT(formatPicker.Run(module.get()), IsOk());

    mlir::sdy::PropagationOptions propagationOptions;
    propagationOptions.partitionerStage =
        mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
    EXPECT_THAT(
        ShardyXLA(/*runSdyShardingPropagation=*/true, propagationOptions)
            .Run(module.get()),
        StatusIs(absl::StatusCode::kUnknown, HasSubstr(expectedSubstring)));
  };

  runExpectingError(
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        return absl::InvalidArgumentError("Mismatch in result shapes");
      },
      "_err", "Mismatch in result shapes");

  runExpectingError(
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        return CustomCallPartitionResult{
            std::string("not valid mlir {"),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_bad_mlir", "failed to parse custom call partitioner MLIR module");

  runExpectingError(
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const wrongTypeMlir = R"(
      module {
        func.func @main(%arg0: tensor<8x4xf32>) -> tensor<8x4xf32> {
          return %arg0 : tensor<8x4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(wrongTypeMlir),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_type_mismatch", "does not match tiled local type");

  runExpectingError(
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const recursiveMainMlir = R"(
      module {
        func.func @main(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
          %0 = call @main(%arg0) : (tensor<4x2xf32>) -> tensor<4x2xf32>
          return %0 : tensor<4x2xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(recursiveMainMlir),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_recursive_main", "@main cannot be referenced");

  runExpectingError(
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const topLevelSymMlir = R"(
      module {
        module @extra {}
        func.func @main(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
          return %arg0 : tensor<4x2xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(topLevelSymMlir),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_unexpected_top_level_op", "unexpected top-level op");

  // Also verify that binding an already-manual enclosing axis is rejected.
  const char* const manualHlo = R"(
    HloModule sdy_manual_overlap, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["a"=2, "b"=2]>}}

    xla.sdy.manual_computation_body.0 {
      %arg0 = f32[4,8] parameter(0)
      ROOT %call = f32[4,8] custom-call(%arg0),
        custom_call_target="Placeholder",
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{}, {\"b\"}]>"}
    }

    ENTRY %main {
      %p0 = f32[8,8] parameter(0),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"a\"}, {\"b\"}]>"}
      %g2l = (f32[4,8]) custom-call(%p0), custom_call_target="xla.sdy.GlobalToLocalShape",
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>"
        }
      %local_param = f32[4,8] get-tuple-element(%g2l), index=0
      %call = f32[4,8] call(%local_param), to_apply=xla.sdy.manual_computation_body.0
      ROOT %l2g = f32[8,8] custom-call(%call), custom_call_target="xla.sdy.LocalToGlobalShape",
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"a\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"a\"}, {\"b\"}]>]>"
        }
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> manualModule,
                       ParseAndReturnVerifiedModule(manualHlo));
  registerTestCustomCallPartitioner(
      {FindInstruction(manualModule.get(), "call")},
      [](absl::Span<const Shape>, absl::Span<const std::optional<HloSharding>>,
         const Shape&, const std::optional<HloSharding>&, absl::string_view)
          -> absl::StatusOr<std::optional<CustomCallPartitionResult>> {
        const char* const mlirModule = R"(
      module {
        func.func @main(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
          return %arg0 : tensor<2x4xf32>
        }
      })";
        return CustomCallPartitionResult{
            std::string(mlirModule),
            {HloSharding::IotaTile({2, 2})},
            HloSharding::IotaTile({2, 2}),
        };
      },
      "_manual_overlap");
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/true, propagationOptions)
          .Run(manualModule.get()),
      StatusIs(absl::StatusCode::kUnknown, HasSubstr("already manual")));
}

TEST_P(ShardyXLATest, ConvertGlobalToLocalComplexReduceScatterAndPredConvert) {
  const char* const hloString = R"(
    HloModule complex_spmd, num_partitions=4

    ENTRY %main {
      %lhs = c64[8,16] parameter(0), sharding={devices=[1,4]<=[4]}
      %rhs = c64[16,8] parameter(1), sharding={devices=[4,1]<=[4]}
      %dot = c64[8,8] dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, sharding={devices=[4,1]<=[4]}
      %c128_in = c128[8,8] parameter(2), sharding={devices=[4,1]<=[4]}
      %mask = pred[8,8] convert(%c128_in), sharding={devices=[4,1]<=[4]}
      ROOT %out = (c64[8,8], pred[8,8]) tuple(%dot, %mask)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  mlir::sdy::PropagationOptions propagationOptions;
  propagationOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  runShardy(module.get(), /*stablehloImport=*/true,
            /*runSdyShardingPropagation=*/true, /*expectChanged=*/true,
            propagationOptions);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_TRUE(root->shape().IsTuple());
  EXPECT_EQ(root->shape().tuple_shapes(0), ShapeUtil::MakeShape(C64, {2, 8}));
  EXPECT_EQ(root->shape().tuple_shapes(1), ShapeUtil::MakeShape(PRED, {2, 8}));
  EXPECT_THAT(root->operand(0), op::ReduceScatter());
  EXPECT_THAT(root->operand(1), op::Compare());
}

TEST_P(ShardyXLATest, DceSinkPreservesOperandShardingAndAttributes) {
  const char* const hloString = R"(
    HloModule dce_sink_module, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2, "y"=2]>}}

    ENTRY %main {
      %p0 = f32[8,4]{1,0} parameter(0),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"x\"}, {\"y\"}]>"}
      %add = f32[8,4]{1,0} add(%p0, %p0),
        frontend_attributes={_xla_other_attribute="keep_me"}
      %sink = () custom-call(%add), custom_call_target="dce_sink",
        operand_layout_constraints={f32[8,4]{0,1}},
        custom_call_has_side_effect=true,
        api_version=API_VERSION_TYPED_FFI
      ROOT %out = f32[8,4]{1,0} copy(%p0),
        frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"x\"}, {\"y\"}]>"}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  runShardyWithSdyImport(module.get());

  const HloInstruction* sink = nullptr;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->IsCustomCall("dce_sink")) {
      sink = inst;
    } else {
      EXPECT_FALSE(inst->IsCustomCall("Sharding")) << inst->ToString();
    }
  }
  ASSERT_NE(sink, nullptr);
  const HloInstruction* add = sink->operand(0);
  EXPECT_EQ(add->opcode(), HloOpcode::kAdd);
  EXPECT_TRUE(add->has_sharding());
  const HloInstruction* out = module->entry_computation()->root_instruction();
  EXPECT_TRUE(out->has_sharding());
  EXPECT_EQ(add->sharding(), out->sharding());
  EXPECT_EQ(add->get_frontend_attribute("_xla_other_attribute"), "keep_me");
}

TEST_P(ShardyXLATest, RejectsManualComputationWithoutPropagation) {
  bool enableV3 =
      GetParam() == xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
  const char* const hloString = enableV3 ? R"hlo(
    HloModule main, num_partitions=1

    %xla.sdy.manual_computation_body (arg: f32[4,16]) -> f32[4,16] {
      ROOT %arg = f32[4,16] parameter(0)
    }

    ENTRY %main (p0: f32[8,16]) -> f32[8,16] {
      %p0 = f32[8,16] parameter(0)
      %g2l = f32[4,16] custom-call(%p0),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], manual},
        metadata={op_name="jit(f)/shard_map(body)" source_file="model.py" source_line=42}
      %call = f32[4,16] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"},
        sharding={mesh['x'=2], manual}
      ROOT %l2g = f32[8,16] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], [{'x'}, {}]}
    })hlo"
                                         : R"hlo(
    HloModule main, num_partitions=1,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

    %xla.sdy.manual_computation_body (arg: f32[4,16]) -> f32[4,16] {
      ROOT %arg = f32[4,16] parameter(0)
    }

    ENTRY %main (p0: f32[8,16]) -> f32[8,16] {
      %p0 = f32[8,16] parameter(0)
      %g2l = f32[4,16] custom-call(%p0),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}, {}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"
        },
        metadata={op_name="jit(f)/shard_map(body)" source_file="model.py" source_line=42}
      %call = f32[4,16] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"}
      ROOT %l2g = f32[8,16] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}, {}]>]>"
        }
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);

  absl::StatusOr<bool> status =
      ShardyXLA(/*runSdyShardingPropagation=*/false).Run(module.get());
  EXPECT_THAT(
      status,
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("Shardy manual computation (shard_map)"),
                HasSubstr("Shardy sharding propagation is disabled"),
                HasSubstr("num_partitions=1"), HasSubstr("instruction %g2l"),
                HasSubstr("target xla.sdy.GlobalToLocalShape"),
                HasSubstr("global shape f32[8,16] -> local shape f32[4,16]"),
                HasSubstr("op_name=\"jit(f)/shard_map(body)\""),
                HasSubstr("source model.py:42"))));
  if (enableV3) {
    EXPECT_THAT(status.status().message(),
                HasSubstr("sharding={mesh['x'=2], manual}"));
  } else {
    EXPECT_THAT(
        status.status().message(),
        AllOf(HasSubstr("xla.sdy.in_shardings="
                        "#sdy.sharding_per_value<[<@mesh, [{\"x\"}, {}]>]>"),
              HasSubstr("xla.sdy.manual_axes=#sdy<manual_axes{\"x\"}>"),
              HasSubstr("xla.sdy.meshes={mesh = #sdy.mesh<[\"x\"=2]>}")));
  }
  // Also fails when `use_tuple_args` is set and reports `replica_count > 1`.
  module->add_frontend_attribute(std::string(kUseTupleArgs), "t");
  module->mutable_config().set_replica_count(2);
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/false).Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("num_partitions=1 and replica_count=2"),
                             HasSubstr("instruction %g2l"))));
}

TEST_P(ShardyXLATest,
       RejectsLocalToGlobalUnannotatedAndSpmdDisabledWithoutPropagation) {
  bool enableV3 =
      GetParam() == xla::test_only::ShardingFormatPicker::ShardingType::kNamed;

  // Zero-operand manual computation has only `LocalToGlobalShape`.
  const char* const localToGlobalOnlyHlo = enableV3 ? R"hlo(
    HloModule zero_operand, num_partitions=1

    %xla.sdy.manual_computation_body () -> f32[4] {
      ROOT %c = f32[4] constant({1, 2, 3, 4})
    }

    ENTRY %main () -> f32[8] {
      %call = f32[4] call(),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"},
        sharding={mesh['x'=2], manual}
      ROOT %l2g = f32[8] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], [{'x'}]}
    })hlo"
                                                    : R"hlo(
    HloModule zero_operand, num_partitions=1,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

    %xla.sdy.manual_computation_body () -> f32[4] {
      ROOT %c = f32[4] constant({1, 2, 3, 4})
    }

    ENTRY %main () -> f32[8] {
      %call = f32[4] call(),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"}
      ROOT %l2g = f32[8] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>"
        }
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> zeroOperandModule,
                       ParseAndReturnVerifiedModule(localToGlobalOnlyHlo));
  zeroOperandModule->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/false)
          .Run(zeroOperandModule.get()),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr(
                    enableV3 ? "sharding={mesh['x'=2], [{'x'}]}"
                             : "xla.sdy.out_shardings="
                               "#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>"),
                HasSubstr("target xla.sdy.LocalToGlobalShape"),
                HasSubstr("local shape f32[4] -> global shape f32[8]"))));

  // Unannotated multi-operand custom calls with identical global and local
  // shapes must also be rejected, and `stack_frame_id` resolves source info.
  constexpr absl::string_view kUnannotatedHlo = R"hlo(
    HloModule unannotated, num_partitions=1

    FileNames
    1 "train.py"

    FunctionNames
    1 "step"

    FileLocations
    1 {file_name_id=1 function_name_id=1 line=77 end_line=77 column=5 end_column=20}

    StackFrames
    1 {file_location_id=1 parent_frame_id=1}

    ENTRY %main (p0: f32[8], p1: f32[4]) -> (f32[8], f32[4]) {
      %p0 = f32[8] parameter(0)
      %p1 = f32[4] parameter(1)
      ROOT %g2l = (f32[8], f32[4]) custom-call(%p0, %p1),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        metadata={stack_frame_id=1}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> unannotatedModule,
                       ParseAndReturnVerifiedModule(kUnannotatedHlo));
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/false)
                  .Run(unannotatedModule.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("Shardy manual computation (shard_map)"),
                             HasSubstr("num_partitions=1"),
                             HasSubstr("target xla.sdy.GlobalToLocalShape"),
                             HasSubstr("global shape (f32[8], f32[4]) -> "
                                       "local shape (f32[8], f32[4])"),
                             HasSubstr("source train.py:77:5 [step]"))));

  // Shape custom calls in computations unreachable from the entry computation
  // are ignored because HloDCE removes dead computations later.
  constexpr absl::string_view kDeadComputationHlo = R"hlo(
    HloModule dead_comp, num_partitions=1

    %dead_callee (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      ROOT %g2l = f32[4] custom-call(%arg),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true
    }

    %dead_caller (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      ROOT %c = f32[4] call(%arg), to_apply=%dead_callee
    }

    ENTRY %main (p0: f32[8]) -> f32[8] {
      ROOT %p0 = f32[8] parameter(0)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> deadModule,
                       ParseAndReturnVerifiedModule(kDeadComputationHlo));
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/false).Run(deadModule.get()),
      IsOkAndHolds(false));

  // `num_partitions > 1` with propagation and SPMD disabled reports both and
  // advises enabling SPMD partitioning.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> spmdDisabledModule,
                       ParseAndReturnVerifiedModule(localToGlobalOnlyHlo));
  spmdDisabledModule->mutable_config().set_num_partitions(2);
  spmdDisabledModule->mutable_config().set_use_spmd_partitioning(false);
  spmdDisabledModule->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/false)
          .Run(spmdDisabledModule.get()),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("Shardy sharding propagation is disabled"),
                HasSubstr("num_partitions=2 and use_spmd_partitioning=false"),
                HasSubstr("Enable SPMD partitioning"))));
}

TEST_P(ShardyXLATest, RejectsManualComputationMeshMismatchWithPropagation) {
  bool enableV3 =
      GetParam() == xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
  const char* const hloString = enableV3 ? R"hlo(
    HloModule mismatch, num_partitions=4

    %xla.sdy.manual_computation_body (arg: f32[8]) -> f32[8] {
      ROOT %arg = f32[8] parameter(0)
    }

    ENTRY %main (p0: f32[8]) -> f32[8] {
      %p0 = f32[8] parameter(0)
      %sharding = f32[8] custom-call(%p0),
        custom_call_target="Sharding",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], [{}]}
      %g2l = f32[8] custom-call(%sharding),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], manual}
      %call = f32[8] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"},
        sharding={mesh['x'=2], manual},
        metadata={op_name="jit(f)/shard_map(body)" source_file="model.py" source_line=42}
      ROOT %l2g = f32[8] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], [{}]}
    })hlo"
                                         : R"hlo(
    HloModule mismatch, num_partitions=4,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

    %xla.sdy.manual_computation_body (arg: f32[8]) -> f32[8] {
      ROOT %arg = f32[8] parameter(0)
    }

    ENTRY %main (p0: f32[8]) -> f32[8] {
      %p0 = f32[8] parameter(0)
      %g2l = f32[8] custom-call(%p0),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"
        }
      %call = f32[8] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body,
        frontend_attributes={inlineable="xla_late"},
        metadata={op_name="jit(f)/shard_map(body)" source_file="model.py" source_line=42}
      ROOT %l2g = f32[8] custom-call(%call),
        custom_call_target="xla.sdy.LocalToGlobalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>",
          xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{}]>]>"
        }
    })hlo";

  // Mismatched `num_partitions=4` vs 2-device mesh fails with default
  // propagation options.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true).Run(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("mesh #sdy.mesh<[\"x\"=2]> with 2 "
                                       "devices"),
                             HasSubstr("manual_axes=#sdy<manual_axes{\"x\"}>"),
                             HasSubstr("num_partitions=4"),
                             HasSubstr("jit(f)/shard_map(body)"),
                             HasSubstr("\"model.py\":42"))));

  // `num_partitions=1` with `use_spmd_partitioning=false` still validates and
  // rejects a 2-device mesh when `shardyGeneratesDeviceCode` is enabled via
  // `kConvertGlobalToLocal`.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> deviceCodeModule,
                       ParseAndReturnVerifiedModule(hloString));
  deviceCodeModule->mutable_config().set_num_partitions(1);
  deviceCodeModule->mutable_config().set_use_spmd_partitioning(false);
  deviceCodeModule->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  mlir::sdy::PropagationOptions deviceCodeOptions;
  deviceCodeOptions.partitionerStage =
      mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true, deviceCodeOptions)
                  .Run(deviceCodeModule.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("mesh #sdy.mesh<[\"x\"=2]> with 2 "
                                       "devices"),
                             HasSubstr("manual_axes=#sdy<manual_axes{\"x\"}>"),
                             HasSubstr("num_partitions=1"))));

  // With `kConvertGlobalToLocal`, `num_partitions=1`, and `replica_count > 1`,
  // Shardy partitions over `replica_count` instead of `num_partitions`.
  deviceCodeModule->mutable_config().set_replica_count(4);
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/true, deviceCodeOptions)
          .Run(deviceCodeModule.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("mesh #sdy.mesh<[\"x\"=2]> with 2 devices"),
                     HasSubstr("num_partitions=1 and replica_count=4"),
                     HasSubstr("replica count"))));
  deviceCodeModule->mutable_config().set_replica_count(2);
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/true, deviceCodeOptions)
                  .Run(deviceCodeModule.get()),
              IsOk());

  // `num_partitions=1` with SPMD enabled and `replica_count=2` also rejects a
  // 2-device manual computation when propagation is requested directly.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> singlePartitionModule,
                       ParseAndReturnVerifiedModule(hloString));
  singlePartitionModule->mutable_config().set_num_partitions(1);
  singlePartitionModule->mutable_config().set_replica_count(2);
  singlePartitionModule->mutable_config().set_use_spmd_partitioning(true);
  singlePartitionModule->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/true)
          .Run(singlePartitionModule.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("mesh #sdy.mesh<[\"x\"=2]> with 2 devices"),
                     HasSubstr("num_partitions=1 and replica_count=2"))));
}

TEST_P(ShardyXLATest, RespectsExecutionThreadsForManualComputationHandling) {
  bool enableV3 =
      GetParam() == xla::test_only::ShardingFormatPicker::ShardingType::kNamed;
  const char* const hloString = enableV3 ? R"hlo(
    HloModule execution_threads, num_partitions=1

    %xla.sdy.manual_computation_body.main (arg: f32[8]) -> f32[8] {
      ROOT %arg = f32[8] parameter(0)
    }

    %xla.sdy.manual_computation_body.host (arg: f32[4]) -> f32[4] {
      ROOT %arg = f32[4] parameter(0)
    }, execution_thread="host"

    %host_comp (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      %g2l = f32[4] custom-call(%arg),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        sharding={mesh['x'=2], manual}
      ROOT %host_call = f32[4] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body.host,
        frontend_attributes={inlineable="xla_late"}
    }, execution_thread="host"

    %async_wrapped (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      ROOT %r = f32[4] call(%arg), to_apply=%host_comp
    }, execution_thread="host"

    ENTRY %main (p0: f32[8]) -> f32[4] {
      %p0 = f32[8] parameter(0)
      %main_call = f32[8] call(%p0),
        to_apply=%xla.sdy.manual_computation_body.main,
        frontend_attributes={inlineable="xla_late"}
      %start = ((f32[8]), f32[4], u32[]) async-start(%main_call),
        async_execution_thread="host", calls=%async_wrapped
      ROOT %done = f32[4] async-done(%start)
    })hlo"
                                         : R"hlo(
    HloModule execution_threads, num_partitions=1,
      frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

    %xla.sdy.manual_computation_body.main (arg: f32[8]) -> f32[8] {
      ROOT %arg = f32[8] parameter(0)
    }

    %xla.sdy.manual_computation_body.host (arg: f32[4]) -> f32[4] {
      ROOT %arg = f32[4] parameter(0)
    }, execution_thread="host"

    %host_comp (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      %g2l = f32[4] custom-call(%arg),
        custom_call_target="xla.sdy.GlobalToLocalShape",
        custom_call_has_side_effect=true,
        frontend_attributes={
          xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>",
          xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"
        }
      ROOT %host_call = f32[4] call(%g2l),
        to_apply=%xla.sdy.manual_computation_body.host,
        frontend_attributes={inlineable="xla_late"}
    }, execution_thread="host"

    %async_wrapped (arg: f32[8]) -> f32[4] {
      %arg = f32[8] parameter(0)
      ROOT %r = f32[4] call(%arg), to_apply=%host_comp
    }, execution_thread="host"

    ENTRY %main (p0: f32[8]) -> f32[4] {
      %p0 = f32[8] parameter(0)
      %main_call = f32[8] call(%p0),
        to_apply=%xla.sdy.manual_computation_body.main,
        frontend_attributes={inlineable="xla_late"}
      %start = ((f32[8]), f32[4], u32[]) async-start(%main_call),
        async_execution_thread="host", calls=%async_wrapped
      ROOT %done = f32[4] async-done(%start)
    })hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hloString));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_enable_hlo_sharding_v3(enableV3);

  // Running only on the main thread clears `inlineable` on `%main_call` while
  // ignoring the host thread's `inlineable` call and unlowered shape call.
  EXPECT_THAT(ShardyXLA(/*runSdyShardingPropagation=*/false)
                  .Run(module.get(), {HloInstruction::kMainExecutionThread}),
              IsOkAndHolds(true));
  const HloInstruction* mainCall = FindInstruction(module.get(), "main_call");
  const HloInstruction* hostCall = FindInstruction(module.get(), "host_call");
  ASSERT_NE(mainCall, nullptr);
  ASSERT_NE(hostCall, nullptr);
  EXPECT_FALSE(mainCall->has_frontend_attributes());
  EXPECT_THAT(mainCall->to_apply()->name(), HasSubstr("inlineable_callee"));
  EXPECT_EQ(hostCall->get_frontend_attribute("inlineable"), "xla_late");
  EXPECT_THAT(hostCall->to_apply()->name(),
              HasSubstr("xla.sdy.manual_computation_body.host"));

  // Running on the host thread rejects its unlowered shape custom call.
  EXPECT_THAT(
      ShardyXLA(/*runSdyShardingPropagation=*/false)
          .Run(module.get(), {"host"}),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr(enableV3
                              ? "sharding={mesh['x'=2], manual}"
                              : "xla.sdy.meshes={mesh = #sdy.mesh<[\"x\"=2]>}"),
                HasSubstr("instruction %g2l"), HasSubstr("num_partitions=1"))));
}

// NOLINTEND(misc-override-with-different-visibility)

INSTANTIATE_TEST_SUITE_P(
    ShardyXLADumpTests, ShardyXLADumpTest,
    ValuesIn<ShardyXLADumpTestCase>({
        {/*testName=*/"HloModuleRegexMatching",
         /*moduleName=*/"matching_module",
         /*passRe=*/".*shardy.*",
         /*moduleRe=*/"matching_module",
         /*enableDumping=*/true,
         /*expectDump=*/true},
        {/*testName=*/"HloModuleRegexNonMatching",
         /*moduleName=*/"other_module",
         /*passRe=*/".*shardy.*",
         /*moduleRe=*/"matching_module",
         /*enableDumping=*/true,
         /*expectDump=*/false},
        {/*testName=*/"VerboseHloModuleRegexMatching",
         /*moduleName=*/"matching_module",
         /*passRe=*/"shardy-verbose",
         /*moduleRe=*/"matching_module",
         /*enableDumping=*/true,
         /*expectDump=*/true},
        {/*testName=*/"VerboseHloModuleRegexNonMatching",
         /*moduleName=*/"other_module",
         /*passRe=*/"shardy-verbose",
         /*moduleRe=*/"matching_module",
         /*enableDumping=*/true,
         /*expectDump=*/false},
        {/*testName=*/"EmptyModuleRegexDumpsAllModules",
         /*moduleName=*/"any_module",
         /*passRe=*/".*shardy.*",
         /*moduleRe=*/"",
         /*enableDumping=*/true,
         /*expectDump=*/true},
        {/*testName=*/"DisabledWhenXlaEnableDumpingIsFalse",
         /*moduleName=*/"matching_module",
         /*passRe=*/".*shardy.*",
         /*moduleRe=*/"matching_module",
         /*enableDumping=*/false,
         /*expectDump=*/false},
    }),
    [](const ::testing::TestParamInfo<ShardyXLADumpTestCase>& info) {
      return info.param.testName;
    });

INSTANTIATE_TEST_SUITE_P(
    ShardyXLATestInstantiation, ShardyXLATest,
    ::testing::Values(
        xla::test_only::ShardingFormatPicker::ShardingType::kBestEffortV2,
        xla::test_only::ShardingFormatPicker::ShardingType::kNamed));

}  // namespace

}  // namespace sdy
}  // namespace xla
