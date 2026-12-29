/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/collective_pipeliner.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/array3d.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/collectives/collective_pipeliner_utils.h"
#include "xla/hlo/transforms/legalize_scheduling_annotations.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/host_offload_utils.h"
#include "xla/service/memory_annotations.h"
#include "xla/service/scheduling_annotations_util.h"
#include "xla/side_effect_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::_;
using ::testing::UnorderedElementsAre;
namespace op = xla::testing::opcode_matchers;

class CollectivePipelinerTest : public HloHardwareIndependentTestBase {
 public:
  CollectivePipelinerTest() {
    const int64_t kNumReplicas = 4;
    const int64_t kNumPartitions = 2;
    config_ = GetModuleConfigForTest(/*replica_count=*/kNumReplicas,
                                     /*num_partitions=*/kNumPartitions);
  }

  static bool IsAllGatherExplicitPipeliningAnnotation(
      const HloInstruction* instr,
      collective_pipeliner_utils::PipeliningDirection direction) {
    std::optional<AnnotationIterationId> iteration_id =
        GetSchedulingAnnotationIterationId(instr).value();
    return IsAllGather(instr) && iteration_id &&
           IsIterationIdConstentWithPipeliningDirection(*iteration_id,
                                                        direction);
  }

 protected:
  static const HloPredicate IsAllGather;
  HloModuleConfig config_;
};

const HloPredicate CollectivePipelinerTest::IsAllGather =
    HloPredicateIsOp<HloOpcode::kAllGather>;

absl::StatusOr<bool> RunPipeliner(HloModule* module,
                                  const CollectivePipeliner::Config& config) {
  HloPassPipeline pass("optimizer");
  pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                            /*allow_mixed_precision=*/false);
  pass.AddPass<CollectivePipeliner>(config);
  pass.AddPass<HloVerifier>(/*layout_sensitive=*/false,
                            /*allow_mixed_precision=*/false);
  return pass.Run(module);
}

absl::StatusOr<bool> RunOptimizer(
    HloModule* module, bool last_run, int64_t level_to_operate_on = 0,
    bool pipeline_use_tree = false, bool process_different_sized_ops = true,
    collective_pipeliner_utils::PipeliningDirection direction =
        collective_pipeliner_utils::PipeliningDirection::kForward,
    HloPredicate should_process = HloPredicateIsOp<HloOpcode::kAllReduce>,
    HloPredicate acceptable_formatting = HloPredicateTrue,
    HloPredicate reuse_pipelined_op_buffer = HloPredicateTrue,
    HloPredicate should_allow_loop_variant_parameter_in_chain =
        HloPredicateFalse,
    CollectivePipeliner::HloPostprocessor postprocess_backward_peeled = {},
    CollectivePipeliner::HloPostprocessor postprocess_backward_rotated = {},
    CollectivePipeliner::HloPostprocessor postprocess_backward_peeled_trailing =
        {},
    bool should_add_loop_invariant_op_in_chain = false,
    int64_t collective_size_threshold_to_delay_sinking = INT64_MAX,
    bool unique_channel_id = true,
    CollectivePipeliner::WhileLoopPostprocessor
        postprocess_transformed_while_loop = {}) {
  CollectivePipeliner::Config config = {
      /*level_to_operate_on=*/level_to_operate_on,
      /*max_pipelining_per_loop=*/INT64_MAX,
      /*last_run=*/last_run,
      /*pipeline_use_tree=*/pipeline_use_tree,
      /*process_different_sized_ops=*/process_different_sized_ops,
      /*direction=*/
      direction,
      /*should_process=*/should_process,
      /*acceptable_formatting=*/acceptable_formatting,
      /*reuse_pipelined_op_buffer=*/reuse_pipelined_op_buffer,
      should_allow_loop_variant_parameter_in_chain,
      /*should_allow_control_dependencies=*/false,
      /*additional_chain_start_op_finder=*/nullptr, postprocess_backward_peeled,
      postprocess_backward_rotated, postprocess_backward_peeled_trailing,
      should_add_loop_invariant_op_in_chain,
      /*postprocess_pipelined_ops=*/{},
      collective_size_threshold_to_delay_sinking,
      /*delay_sinking_large_collectives=*/true, unique_channel_id,
      postprocess_transformed_while_loop};
  return RunPipeliner(module, config);
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOne) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(_, op::AllReduce(), _, _, _));
  const HloInstruction* sliced = root->operand(1)->operand(0);
  EXPECT_EQ(sliced->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* index = sliced->operand(1);
  EXPECT_EQ(index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(index->tuple_index(), 3);
  const HloInstruction* while_inst = index->operand(0);
  EXPECT_EQ(while_inst->opcode(), HloOpcode::kWhile);
  const HloInstruction* while_root =
      while_inst->while_body()->root_instruction();
  EXPECT_EQ(while_root->opcode(), HloOpcode::kTuple);
  const HloInstruction* dyn_upd = while_root->operand(1);
  EXPECT_EQ(dyn_upd->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* dyn_upd2 = dyn_upd->operand(0);
  EXPECT_EQ(dyn_upd2->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* prev_ar = dyn_upd2->operand(1);
  EXPECT_EQ(prev_ar->opcode(), HloOpcode::kAllReduce);
  const HloInstruction* dyn_slice_top = prev_ar->operand(0);
  EXPECT_EQ(dyn_slice_top->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* get_tuple_value = dyn_slice_top->operand(0);
  const HloInstruction* get_tuple_index = dyn_slice_top->operand(1);
  EXPECT_EQ(get_tuple_value->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_value->tuple_index(), 1);
  EXPECT_EQ(get_tuple_index->tuple_index(), 3);
}

TEST_F(CollectivePipelinerTest, TransformedWhileKeepsFrontendAttributes) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body, frontend_attributes={test_attr="test_value"}
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(hlo_string, config_));
  EXPECT_THAT(RunOptimizer(module.get(), /*last_run=*/true),
              absl_testing::IsOkAndHolds(true));
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_inst = hlo_query::GetFirstInstructionWithOpcode(
      *module->entry_computation(), HloOpcode::kWhile);
  ASSERT_NE(while_inst, nullptr);
  // The pipelined loop carries extra state, so this is the new loop.
  EXPECT_EQ(while_inst->shape().tuple_shapes().size(), 4);
  EXPECT_THAT(while_inst->frontend_attributes().map(),
              ::testing::Contains(::testing::Pair("test_attr", "test_value")));
}

TEST_F(CollectivePipelinerTest, SinkableFrontendAttributeBypassesCheck) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  constant.broadcast.value = bf16[] constant(0)
  constant.395 = bf16[3,8,128] broadcast(constant.broadcast.value), dimensions={}
  ar.1.annotated = bf16[1,8,128] custom-call(ar.1), custom_call_target="annotate"
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(constant.395, ar.1.annotated, select.1348, constant.2561, constant.2561), frontend_attributes={always_sink="1"}
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
}

TEST_F(CollectivePipelinerTest, MinimalCaseWithoutDefaultLayouts) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    add {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT add = bf16[] add(lhs, rhs)
    }

    while_cond {
      param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(i, c3), direction=LT
    }

    while_body {
      param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      dst_data = bf16[3,8,128] get-tuple-element(param), index=1
      src_data = bf16[3,8,128] get-tuple-element(param), index=2
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      i_plus_one = s32[] add(i, c1)
      src_data_slice = bf16[1,8,128] dynamic-slice(src_data, i, c0, c0),
          dynamic_slice_sizes={1,8,128}
      ar = bf16[1,8,128] all-reduce(src_data_slice), replica_groups={},
          to_apply=add, channel_id=1
      updated_buffer = bf16[3,8,128] dynamic-update-slice(dst_data, ar, i, c0,
          c0)
      ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(i_plus_one,
          updated_buffer, src_data)
    }

    ENTRY entry {
      c0 = s32[] constant(0)
      p0 = bf16[3,8,128] parameter(0)
      tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
      while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple),
          condition=while_cond, body=while_body
      ROOT dst_data = bf16[3,8,128] get-tuple-element(while), index=1
    }
  )";
  HloParserOptions parser_config;
  parser_config.set_fill_missing_layouts(false);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_string, config_, parser_config));
  EXPECT_THAT(RunOptimizer(module.get(), /*last_run=*/true),
              absl_testing::IsOkAndHolds(true));

  XLA_VLOG_LINES(1, module->ToString());

  // Match root.
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_THAT(
      root, op::DynamicUpdateSlice(
                op::GetTupleElement(while_instr, /*tuple_index=*/1),
                op::AllReduce(op::DynamicSlice(
                    op::GetTupleElement(while_instr, /*tuple_index=*/1),
                    op::GetTupleElement(while_instr, /*tuple_index=*/3), _, _)),
                op::GetTupleElement(while_instr, /*tuple_index=*/3), _, _));

  // Match while instruction.
  auto match_c0 = op::Constant(LiteralUtil::CreateR0<int32_t>(0));
  auto match_c1 = op::Constant(LiteralUtil::CreateR0<int32_t>(1));
  EXPECT_THAT(
      while_instr,
      op::While(op::Tuple(
          op::Add(op::GetTupleElement(op::Tuple(match_c0, _, _),
                                      /*tuple_index=*/0),
                  match_c1),
          op::DynamicUpdateSlice(
              op::GetTupleElement(op::Tuple(_, op::Parameter(0), _),
                                  /*tuple_index=*/1),
              op::DynamicSlice(
                  op::GetTupleElement(op::Tuple(_, _, op::Parameter(0)),
                                      /*tuple_index=*/2),
                  op::GetTupleElement(op::Tuple(match_c0, _, _),
                                      /*tuple_index=*/0),
                  _, _),
              op::GetTupleElement(op::Tuple(match_c0, _, _),
                                  /*tuple_index=*/0),
              _, _),
          op::GetTupleElement(op::Tuple(_, _, op::Parameter(0)),
                              /*tuple_index=*/2),
          op::GetTupleElement(op::Tuple(match_c0, _, _), /*tuple_index=*/0))));

  // Match while body.
  const HloInstruction* while_body_root =
      while_instr->while_body()->root_instruction();
  EXPECT_THAT(
      while_body_root,
      op::Tuple(
          op::Add(op::GetTupleElement(op::Parameter(0), /*tuple_index=*/0),
                  match_c1),
          op::DynamicUpdateSlice(
              op::DynamicUpdateSlice(
                  op::GetTupleElement(op::Parameter(0), /*tuple_index=*/1),
                  op::AllReduce(op::DynamicSlice(
                      op::GetTupleElement(op::Parameter(0), /*tuple_index=*/1),
                      op::GetTupleElement(op::Parameter(0), /*tuple_index=*/3),
                      _, _)),
                  op::GetTupleElement(op::Parameter(0), /*tuple_index=*/3), _,
                  _),
              op::DynamicSlice(
                  op::GetTupleElement(op::Parameter(0), /*tuple_index=*/2),
                  op::GetTupleElement(op::Parameter(0), /*tuple_index=*/0), _,
                  _),
              op::GetTupleElement(op::Parameter(0), /*tuple_index=*/0), _, _),
          _, _));
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOneCollectivePermute) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  cp = bf16[3,8,128] collective-permute(get-tuple-element.5), channel_id=1, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,0}}
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(14)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(13)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(cp, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=2
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_num_partitions(8);
  config_.set_replica_count(1);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    // CHECK: HloModule
    // CHECK: %while_body
    // CHECK:   %[[cp:.+]] = {{.+}} collective-permute({{.+}})
    // CHECK:   %[[dus:.+]] = {{.+}} dynamic-slice({{.*}}%[[cp]], {{.*}})
    // CHECK:   %[[mul:.+]] = {{.+}} multiply({{.*}}%[[dus]], {{.*}}%[[dus]])
    // CHECK:   %[[dus2:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[mul]], {{.*}})
    // CHECK:   ROOT {{.+}} = {{.+}} tuple({{.*}}%[[dus2]], {{.*}})
    // CHECK: }
    // CHECK: ENTRY %entry
    // CHECK:   %[[cp:.+]] = {{.+}} collective-permute({{.+}})
    // CHECK:   %[[ds:.+]] = {{.+}} dynamic-slice({{.*}}%[[cp]], {{.*}})
    // CHECK:   %[[mul:.+]] = {{.+}} multiply({{.*}}%[[ds]], {{.*}}%[[ds]])
    // CHECK:   %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[mul]], {{.*}})
    // CHECK:   %[[tuple:.+]] = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
    // CHECK:   {{.+}} = {{.+}} while({{.*}}%[[tuple]])
    // CHECK: }
  )"));
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneCollectivePermuteBackwardCycle) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  cp = bf16[3,8,128] collective-permute(get-tuple-element.5), channel_id=1, source_target_pairs={{0,7},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6}}
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(14)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(13)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(cp, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=2
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_num_partitions(8);
  config_.set_replica_count(1);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    // CHECK: HloModule
    // CHECK: %while_body
    // CHECK:   %[[cp:.+]] = {{.+}} collective-permute({{.+}})
    // CHECK:   %[[dus:.+]] = {{.+}} dynamic-slice({{.*}}%[[cp]], {{.*}})
    // CHECK:   %[[mul:.+]] = {{.+}} multiply({{.*}}%[[dus]], {{.*}}%[[dus]])
    // CHECK:   %[[dus2:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[mul]], {{.*}})
    // CHECK:   ROOT {{.+}} = {{.+}} tuple({{.*}}%[[dus2]], {{.*}})
    // CHECK: }
    // CHECK: ENTRY %entry
    // CHECK:   %[[cp:.+]] = {{.+}} collective-permute({{.+}})
    // CHECK:   %[[ds:.+]] = {{.+}} dynamic-slice({{.*}}%[[cp]], {{.*}})
    // CHECK:   %[[mul:.+]] = {{.+}} multiply({{.*}}%[[ds]], {{.*}}%[[ds]])
    // CHECK:   %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[mul]], {{.*}})
    // CHECK:   %[[tuple:.+]] = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
    // CHECK:   {{.+}} = {{.+}} while({{.*}}%[[tuple]])
    // CHECK: }
  )"));
}

TEST_F(CollectivePipelinerTest, UpdateSendRecvChannelIdForHostTransfers) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  after-all = after-all()
  send.88 = (s32[], u32[], token[]) send(
      add.232, after-all), channel_id=2, is_host_transfer=true
  send-done.88 = token[] send-done(send.88), channel_id=2, is_host_transfer=true
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* entry_comp = module->entry_computation();
  auto* unrolled_send_done = entry_comp->GetInstructionWithName("send-done.0");
  ASSERT_THAT(unrolled_send_done, ::testing::NotNull());
  auto* unrolled_send = unrolled_send_done->operand(0);
  auto channel_id = [](const HloInstruction* instr) {
    return DynCast<HloChannelInstruction>(instr)->channel_id();
  };
  EXPECT_EQ(channel_id(unrolled_send), channel_id(unrolled_send_done));
}

TEST_F(CollectivePipelinerTest,
       MatchingSendRecvChannelIdForHostTransfersNoUpdate) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  after-all = after-all()
  send.88 = (s32[], u32[], token[]) send(
      add.232, after-all), channel_id=2, is_host_transfer=true
  send-done.88 = token[] send-done(send.88), channel_id=2, is_host_transfer=true
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/true,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kForward,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateTrue,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false,
          /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
          /*unique_channel_id=*/false)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* entry_comp = module->entry_computation();
  auto* unrolled_send_done = entry_comp->GetInstructionWithName("send-done.0");
  ASSERT_THAT(unrolled_send_done, ::testing::NotNull());
  auto* unrolled_send = unrolled_send_done->operand(0);
  auto channel_id = [](const HloInstruction* instr) {
    return DynCast<HloChannelInstruction>(instr)->channel_id();
  };
  EXPECT_EQ(channel_id(unrolled_send), channel_id(unrolled_send_done));
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOneNoReuse) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true, 0, false, true,
                  collective_pipeliner_utils::PipeliningDirection::kForward,
                  HloPredicateIsOp<HloOpcode::kAllReduce>,
                  /*acceptable_formatting=*/
                  [](const HloInstruction* i) { return true; },
                  /*reuse_pipelined_op_buffer=*/
                  [](const HloInstruction* i) { return false; })
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_EQ(while_instr->shape().tuple_shapes().size(), 5);
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneNoReuseNoChannelIdUpdate) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0, false, true,
          collective_pipeliner_utils::PipeliningDirection::kForward,
          HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/
          [](const HloInstruction* i) { return true; },
          /*reuse_pipelined_op_buffer=*/
          [](const HloInstruction* i) { return false; },
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false,
          /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
          /*unique_channel_id=*/false)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_EQ(while_instr->shape().tuple_shapes().size(), 5);
  auto all_reduce_instrs =
      FindInstructions(module.get(), HloOpcode::kAllReduce);
  EXPECT_EQ(all_reduce_instrs.size(), 3);
  for (auto* all_reduce : all_reduce_instrs) {
    auto channel_id = DynCast<HloChannelInstruction>(all_reduce)->channel_id();
    EXPECT_EQ(channel_id, 1);
  }
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOneNotFirstIdx) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[8,3,128], bf16[8,3,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[8,3,128], bf16[8,3,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[8,3,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[8,3,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[8,1,128] dynamic-slice(get-tuple-element.5, constant.2561, select.1348, constant.2561), dynamic_slice_sizes={8,1,128}
  mul = bf16[8,1,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[8,1,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[8,3,128] dynamic-update-slice(get-tuple-element.395, ar.1, constant.2561, select.1348, constant.2561)
  ROOT tuple = (s32[], bf16[8,3,128], bf16[8,3,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[8,3,128] parameter(0)
  tuple = (s32[], bf16[8,3,128], bf16[8,3,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[8,3,128], bf16[8,3,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[8,3,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(_, op::AllReduce(), _, _, _));
  const HloInstruction* sliced = root->operand(1)->operand(0);
  EXPECT_EQ(sliced->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* index = sliced->operand(2);
  EXPECT_EQ(index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(index->tuple_index(), 3);
  const HloInstruction* while_inst = index->operand(0);
  EXPECT_EQ(while_inst->opcode(), HloOpcode::kWhile);
  const HloInstruction* while_root =
      while_inst->while_body()->root_instruction();
  EXPECT_EQ(while_root->opcode(), HloOpcode::kTuple);
  const HloInstruction* dyn_upd = while_root->operand(1);
  EXPECT_EQ(dyn_upd->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* dyn_upd2 = dyn_upd->operand(0);
  EXPECT_EQ(dyn_upd2->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* prev_ar = dyn_upd2->operand(1);
  EXPECT_EQ(prev_ar->opcode(), HloOpcode::kAllReduce);
  const HloInstruction* dyn_slice_top = prev_ar->operand(0);
  EXPECT_EQ(dyn_slice_top->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* get_tuple_value = dyn_slice_top->operand(0);
  const HloInstruction* get_tuple_index = dyn_slice_top->operand(2);
  EXPECT_EQ(get_tuple_value->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_value->tuple_index(), 1);
  EXPECT_EQ(get_tuple_index->tuple_index(), 3);
}

TEST_F(CollectivePipelinerTest, TransformIncrementByTwo) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(2)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)

  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(_, op::AllReduce(), _, _, _));
  const HloInstruction* sliced = root->operand(1)->operand(0);
  EXPECT_EQ(sliced->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* index = sliced->operand(1);
  EXPECT_EQ(index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(index->tuple_index(), 3);
  const HloInstruction* while_inst = index->operand(0);
  EXPECT_EQ(while_inst->opcode(), HloOpcode::kWhile);
  const HloInstruction* while_root =
      while_inst->while_body()->root_instruction();
  EXPECT_EQ(while_root->opcode(), HloOpcode::kTuple);
  const HloInstruction* dyn_upd = while_root->operand(1);
  EXPECT_EQ(dyn_upd->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* dyn_upd2 = dyn_upd->operand(0);
  EXPECT_EQ(dyn_upd2->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* prev_ar = dyn_upd2->operand(1);
  EXPECT_EQ(prev_ar->opcode(), HloOpcode::kAllReduce);
  const HloInstruction* dyn_slice_top = prev_ar->operand(0);
  EXPECT_EQ(dyn_slice_top->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* get_tuple_value = dyn_slice_top->operand(0);
  const HloInstruction* get_tuple_index = dyn_slice_top->operand(1);
  EXPECT_EQ(get_tuple_value->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_value->tuple_index(), 1);
  EXPECT_EQ(get_tuple_index->tuple_index(), 3);
}

TEST_F(CollectivePipelinerTest, NoTransformCantProveIndexDoesntWrap) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-1)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, TransformNegativeIndexIterationToZero) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/false).value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(
                        _,
                        op::CustomCall(op::AllReduce(op::DynamicSlice(
                                           op::GetTupleElement(op::While()),
                                           op::GetTupleElement(),
                                           op::Constant(), op::Constant())),
                                       op::Constant()),
                        op::GetTupleElement(), op::Constant(), op::Constant()));
}

TEST_F(CollectivePipelinerTest, EscapedInputNoTransform) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[1,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[1,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.911 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[1,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-slice.911, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,8,128] parameter(0)
  cc = bf16[] constant(0)
  c1 = bf16[1,8,128] broadcast(cc), dimensions={}
  c2 = bf16[3,8,128] broadcast(cc), dimensions={}
  tuple = (s32[], bf16[3,8,128], bf16[1,8,128], bf16[3,8,128]) tuple(c0, p0, c1, c2)
  while = (s32[], bf16[3,8,128], bf16[1,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_FALSE(RunOptimizer(module.get(), /*last_run=*/true).value());
}

TEST_F(CollectivePipelinerTest, TransformWithAg) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  ag.1 = bf16[1,8,128] all-gather(rs.1), replica_groups={}, channel_id=2, dimensions={1}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,8,128] parameter(0)
  cc = bf16[] constant(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(
                        _, op::AllGather(op::GetTupleElement(op::While())),
                        op::GetTupleElement(), op::Constant(), op::Constant()));
}

TEST_F(CollectivePipelinerTest, TransformWithAgWithFormatting) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,9,128], bf16[3,9,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,9,128], bf16[3,9,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,9,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,9,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,9,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,9,128}
  mul = bf16[1,9,128] multiply(dynamic-slice.99, dynamic-slice.99)
  cpd = bf16[] constant(0)
  %pd = bf16[1,16,128] pad(mul, cpd), padding=0_0x0_7x0_0
  rs.1 = bf16[1,2,128] reduce-scatter(pd), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  ag.1 = bf16[1,16,128] all-gather(rs.1), replica_groups={}, channel_id=2, dimensions={1}
  slc = bf16[1,9,128] slice(ag.1), slice={[0:1], [0:9], [0:128]}
  dynamic-update-slice.35 = bf16[3,9,128] dynamic-update-slice(get-tuple-element.395, slc, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,9,128], bf16[3,9,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,9,128] parameter(0)
  cc = bf16[] constant(0)
  tuple = (s32[], bf16[3,9,128], bf16[3,9,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,9,128], bf16[3,9,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,9,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              op::DynamicUpdateSlice(
                  _, op::Slice(op::AllGather(op::GetTupleElement(op::While()))),
                  op::GetTupleElement(), op::Constant(), op::Constant()));
}

TEST_F(CollectivePipelinerTest, TransformWithAgInsertCustomCall) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  constant.2561 = s32[] constant(0)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, get-tuple-element.394, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  ag.1 = bf16[1,8,128] all-gather(rs.1), replica_groups={}, channel_id=2, dimensions={1}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, get-tuple-element.394, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-8)
  p0 = bf16[3,8,128] parameter(0)
  cc = bf16[] constant(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/false, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  RunOptimizer(module.get(), /*last_run=*/true, 1).value();
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  // Matching the pattern we expect for the output of the loop when an
  // all-gather is pipelined through the loop. We dynamic-slice the stacked
  // data, perform the all-gather and then put it in the stacked data again.
  EXPECT_THAT(root, op::DynamicUpdateSlice(
                        _, op::AllGather(op::GetTupleElement(op::While())),
                        op::GetTupleElement(), op::Constant(), op::Constant()));
}

TEST_F(CollectivePipelinerTest, PushAgOver) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[3,8,128]{2,1,0})->bf16[3,8,128]{2,1,0}}

%add (lhs: bf16[], rhs: bf16[]) -> bf16[] {
  %lhs = bf16[] parameter(0)
  %rhs = bf16[] parameter(1)
  ROOT %add = bf16[] add(bf16[] %lhs, bf16[] %rhs)
}

%while_body.clone (loop_peel_param: (s32[], bf16[3,8,128], s32[])) -> (s32[], bf16[3,8,128], s32[]) {
  %loop_peel_param = (s32[], bf16[3,8,128]{2,1,0}, s32[]) parameter(0)
  %get-tuple-element.2 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=0
  %constant.7 = s32[] constant(1)
  %add.4 = s32[] add(s32[] %get-tuple-element.2, s32[] %constant.7)
  %get-tuple-element.3 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=1
  %get-tuple-element.4 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=2
  %constant.12 = s64[] constant(1)
  %custom-call = s32[] custom-call(s32[] %get-tuple-element.4, s64[] %constant.12), custom_call_target="InsertedByPreviousStep"
  %constant.13 = s32[] constant(0)
  %constant.10 = s32[] constant(0)
  %dynamic-slice.2 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, s32[] %custom-call, s32[] %constant.13, s32[] %constant.13), dynamic_slice_sizes={1,8,128}
  %ar.2 = bf16[1,1,128]{2,1,0} reduce-scatter(bf16[1,8,128]{2,1,0} %dynamic-slice.2), channel_id=2, replica_groups={}, to_apply=%add, dimensions={1}
  %ag.2 = bf16[1,8,128]{2,1,0} all-gather(bf16[1,1,128]{2,1,0} %ar.2), channel_id=32, replica_groups={}, dimensions={1}
  %dynamic-update-slice.2 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, bf16[1,8,128]{2,1,0} %ag.2, s32[] %custom-call, s32[] %constant.13, s32[] %constant.13)
  %dynamic-slice.1 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, s32[] %get-tuple-element.2, s32[] %constant.10, s32[] %constant.10), dynamic_slice_sizes={1,8,128}
  %mul.2 = bf16[1,8,128]{2,1,0} multiply(bf16[1,8,128]{2,1,0} %dynamic-slice.1, bf16[1,8,128]{2,1,0} %dynamic-slice.1)
  %constant.15 = s32[] constant(0)
  %dynamic-update-slice.4 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %dynamic-update-slice.2, bf16[1,8,128]{2,1,0} %mul.2, s32[] %get-tuple-element.2, s32[] %constant.15, s32[] %constant.15)
  ROOT %tuple.3 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) tuple(s32[] %add.4, bf16[3,8,128]{2,1,0} %dynamic-update-slice.4, s32[] %get-tuple-element.2)
}

%while_cond.clone (loop_peel_cond_param: (s32[], bf16[3,8,128], s32[])) -> pred[] {
  %loop_peel_cond_param = (s32[], bf16[3,8,128]{2,1,0}, s32[]) parameter(0)
  %gte.1 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_cond_param), index=0
  %constant.6 = s32[] constant(0)
  ROOT %cmp.1 = pred[] compare(s32[] %gte.1, s32[] %constant.6), direction=LT
}

ENTRY %entry (p0: bf16[3,8,128]) -> bf16[3,8,128] {
  %c0 = s32[] constant(-3)
  %p0 = bf16[3,8,128]{2,1,0} parameter(0)
  %tuple.1 = (s32[], bf16[3,8,128]{2,1,0}) tuple(s32[] %c0, bf16[3,8,128]{2,1,0} %p0)
  %get-tuple-element.0 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}) %tuple.1), index=0
  %constant.0 = s32[] constant(1)
  %constant.4 = s32[] constant(0)
  %add.1 = s32[] add(s32[] %get-tuple-element.0, s32[] %constant.0)
  %get-tuple-element.1 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}) %tuple.1), index=1
  %dynamic-slice.0 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.1, s32[] %get-tuple-element.0, s32[] %constant.4, s32[] %constant.4), dynamic_slice_sizes={1,8,128}
  %mul.1 = bf16[1,8,128]{2,1,0} multiply(bf16[1,8,128]{2,1,0} %dynamic-slice.0, bf16[1,8,128]{2,1,0} %dynamic-slice.0)
  %dynamic-update-slice.0 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.1, bf16[1,8,128]{2,1,0} %mul.1, s32[] %get-tuple-element.0, s32[] %constant.4, s32[] %constant.4)
  %tuple.4 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) tuple(s32[] %add.1, bf16[3,8,128]{2,1,0} %dynamic-update-slice.0, s32[] %get-tuple-element.0)
  %while.1 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) while((s32[], bf16[3,8,128]{2,1,0}, s32[]) %tuple.4), condition=%while_cond.clone, body=%while_body.clone
  %get-tuple-element.6 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %while.1), index=1
  %get-tuple-element.5 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %while.1), index=2
  %constant.14 = s32[] constant(0)
  %dynamic-slice.3 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.6, s32[] %get-tuple-element.5, s32[] %constant.14, s32[] %constant.14), dynamic_slice_sizes={1,8,128}
  %ar.3 = bf16[1,8,128]{2,1,0} all-reduce(bf16[1,8,128]{2,1,0} %dynamic-slice.3), channel_id=3, replica_groups={}, to_apply=%add
  ROOT %dynamic-update-slice.3 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.6, bf16[1,8,128]{2,1,0} %ar.3, s32[] %get-tuple-element.5, s32[] %constant.14, s32[] %constant.14)
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 1,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  // Check that the all-gather can be pipelined after we had already a previous
  // round of pipelining performed previously for another op. (in this case
  // AllReduce).
  EXPECT_THAT(
      root,
      op::DynamicUpdateSlice(
          op::DynamicUpdateSlice(_, op::AllGather(), _, _, _),
          op::AllReduce(op::DynamicSlice(op::DynamicUpdateSlice(), _, _, _)),
          op::GetTupleElement(), op::Constant(), op::Constant()));
}

TEST_F(CollectivePipelinerTest, NoPushAgOverBecauseDifferentSize) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[3,8,128]{2,1,0})->bf16[3,8,128]{2,1,0}}

%add (lhs: bf16[], rhs: bf16[]) -> bf16[] {
  %lhs = bf16[] parameter(0)
  %rhs = bf16[] parameter(1)
  ROOT %add = bf16[] add(bf16[] %lhs, bf16[] %rhs)
}

%while_body.clone (loop_peel_param: (s32[], bf16[3,8,128], s32[])) -> (s32[], bf16[3,8,128], s32[]) {
  %loop_peel_param = (s32[], bf16[3,8,128]{2,1,0}, s32[]) parameter(0)
  %get-tuple-element.2 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=0
  %constant.7 = s32[] constant(1)
  %add.4 = s32[] add(s32[] %get-tuple-element.2, s32[] %constant.7)
  %get-tuple-element.3 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=1
  %get-tuple-element.4 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_param), index=2
  %constant.12 = s64[] constant(1)
  %custom-call = s32[] custom-call(s32[] %get-tuple-element.4, s64[] %constant.12), custom_call_target="InsertedByPreviousStep"
  %constant.13 = s32[] constant(0)
  %constant.10 = s32[] constant(0)
  %dynamic-slice.2 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, s32[] %custom-call, s32[] %constant.13, s32[] %constant.13), dynamic_slice_sizes={1,8,128}
  %ar.2 = bf16[1,1,128]{2,1,0} reduce-scatter(bf16[1,8,128]{2,1,0} %dynamic-slice.2), channel_id=2, replica_groups={}, to_apply=%add, dimensions={1}
  %ag.2 = bf16[1,8,128]{2,1,0} all-gather(bf16[1,1,128]{2,1,0} %ar.2), channel_id=32, replica_groups={}, dimensions={1}
  %dynamic-update-slice.2 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, bf16[1,8,128]{2,1,0} %ag.2, s32[] %custom-call, s32[] %constant.13, s32[] %constant.13)
  %dynamic-slice.1 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.3, s32[] %get-tuple-element.2, s32[] %constant.10, s32[] %constant.10), dynamic_slice_sizes={1,8,128}
  %mul.2 = bf16[1,8,128]{2,1,0} multiply(bf16[1,8,128]{2,1,0} %dynamic-slice.1, bf16[1,8,128]{2,1,0} %dynamic-slice.1)
  %constant.15 = s32[] constant(0)
  %dynamic-update-slice.4 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %dynamic-update-slice.2, bf16[1,8,128]{2,1,0} %mul.2, s32[] %get-tuple-element.2, s32[] %constant.15, s32[] %constant.15)
  ROOT %tuple.3 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) tuple(s32[] %add.4, bf16[3,8,128]{2,1,0} %dynamic-update-slice.4, s32[] %get-tuple-element.2)
}

%while_cond.clone (loop_peel_cond_param: (s32[], bf16[3,8,128], s32[])) -> pred[] {
  %loop_peel_cond_param = (s32[], bf16[3,8,128]{2,1,0}, s32[]) parameter(0)
  %gte.1 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %loop_peel_cond_param), index=0
  %constant.6 = s32[] constant(0)
  ROOT %cmp.1 = pred[] compare(s32[] %gte.1, s32[] %constant.6), direction=LT
}

ENTRY %entry (p0: bf16[3,8,128]) -> bf16[3,8,128] {
  %c0 = s32[] constant(-3)
  %p0 = bf16[3,8,128]{2,1,0} parameter(0)
  %tuple.1 = (s32[], bf16[3,8,128]{2,1,0}) tuple(s32[] %c0, bf16[3,8,128]{2,1,0} %p0)
  %get-tuple-element.0 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}) %tuple.1), index=0
  %constant.0 = s32[] constant(1)
  %constant.4 = s32[] constant(0)
  %add.1 = s32[] add(s32[] %get-tuple-element.0, s32[] %constant.0)
  %get-tuple-element.1 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}) %tuple.1), index=1
  %dynamic-slice.0 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.1, s32[] %get-tuple-element.0, s32[] %constant.4, s32[] %constant.4), dynamic_slice_sizes={1,8,128}
  %mul.1 = bf16[1,8,128]{2,1,0} multiply(bf16[1,8,128]{2,1,0} %dynamic-slice.0, bf16[1,8,128]{2,1,0} %dynamic-slice.0)
  %dynamic-update-slice.0 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.1, bf16[1,8,128]{2,1,0} %mul.1, s32[] %get-tuple-element.0, s32[] %constant.4, s32[] %constant.4)
  %tuple.4 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) tuple(s32[] %add.1, bf16[3,8,128]{2,1,0} %dynamic-update-slice.0, s32[] %get-tuple-element.0)
  %while.1 = (s32[], bf16[3,8,128]{2,1,0}, s32[]) while((s32[], bf16[3,8,128]{2,1,0}, s32[]) %tuple.4), condition=%while_cond.clone, body=%while_body.clone
  %get-tuple-element.6 = bf16[3,8,128]{2,1,0} get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %while.1), index=1
  %get-tuple-element.5 = s32[] get-tuple-element((s32[], bf16[3,8,128]{2,1,0}, s32[]) %while.1), index=2
  %constant.14 = s32[] constant(0)
  %dynamic-slice.3 = bf16[1,8,128]{2,1,0} dynamic-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.6, s32[] %get-tuple-element.5, s32[] %constant.14, s32[] %constant.14), dynamic_slice_sizes={1,8,128}
  %ar.3 = bf16[1,8,128]{2,1,0} all-reduce(bf16[1,8,128]{2,1,0} %dynamic-slice.3), channel_id=3, replica_groups={}, to_apply=%add
  ROOT %dynamic-update-slice.3 = bf16[3,8,128]{2,1,0} dynamic-update-slice(bf16[3,8,128]{2,1,0} %get-tuple-element.6, bf16[1,8,128]{2,1,0} %ar.3, s32[] %get-tuple-element.5, s32[] %constant.14, s32[] %constant.14)
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(module.get(), /*last_run=*/false, 1,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, TransformIncrementByTwoFormat) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,16,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,16,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,16,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(2)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,16,128] dynamic-slice(get-tuple-element.396, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,16,128}
  mul = bf16[1,16,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,16,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  ds.1 = bf16[1,8,128] dynamic-slice(ar.1, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ds.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,16,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.396)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,16,128] parameter(0)
  c1 = bf16[] constant(0)
  b1 = bf16[3,8,128] broadcast(c1), dimensions={}
  tuple = (s32[], bf16[3,8,128], bf16[3,16,128]) tuple(c0, b1, p0)
  while = (s32[], bf16[3,8,128], bf16[3,16,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      op::DynamicUpdateSlice(
          _, op::DynamicSlice(op::AllReduce(op::GetTupleElement()), _, _, _), _,
          _, _));
}

TEST_F(CollectivePipelinerTest, TransformIncrementByTwoFormatTranspose) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,16,128], bf16[3,16,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,16,128], bf16[3,16,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,16,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,16,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(2)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,16,128] dynamic-slice(get-tuple-element.396, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,16,128}
  mul = bf16[1,16,128] multiply(dynamic-slice.99, dynamic-slice.99)
  reshape.1 = bf16[2,16,64] reshape(mul)
  ar.1 = bf16[2,16,64] all-reduce(reshape.1), replica_groups={}, to_apply=add, channel_id=1
  transpose.1 = bf16[64,2,16] transpose(ar.1), dimensions={2,0,1}
  reshape.2 = bf16[1,16,128] reshape(transpose.1)
  dynamic-update-slice.35 = bf16[3,16,128] dynamic-update-slice(get-tuple-element.395, reshape.2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,16,128], bf16[3,16,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.396)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,16,128] parameter(0)
  c1 = bf16[] constant(0)
  b1 = bf16[3,16,128] broadcast(c1), dimensions={}
  tuple.1 = (s32[], bf16[3,16,128], bf16[3,16,128]) tuple(c0, b1, p0)
  while = (s32[], bf16[3,16,128], bf16[3,16,128]) while(tuple.1), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,16,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      op::DynamicUpdateSlice(
          _, op::Reshape(op::Transpose(op::AllReduce(op::GetTupleElement()))),
          _, _, _));
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOneBackwards) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r), control-predecessors={constant.2559}
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  const int64_t while_count = absl::c_count_if(
      module->entry_computation()->instructions(),
      [](const HloInstruction* instruction) {
        return HloPredicateIsOp<HloOpcode::kWhile>(instruction);
      });
  EXPECT_EQ(while_count, 1);
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloInstruction* tuple = while_instr->operand(0);
  EXPECT_TRUE(tuple->HasControlDependencies());
  EXPECT_EQ(tuple->control_predecessors().size(), 1);
  const HloInstruction* add_instr = tuple->control_predecessors()[0];
  EXPECT_EQ(add_instr->opcode(), HloOpcode::kAdd);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* add_instr_loop = root_loop->control_predecessors()[0];
  EXPECT_EQ(add_instr_loop->opcode(), HloOpcode::kAdd);
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneStartFromOneBackwards) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

while_cond {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(loop_index, c4), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,8,128] get-tuple-element(param), index=1
  slice_input = bf16[5,1,2,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  c3 = s32[] constant(3)
  three_minus_loop_index = s32[] subtract(c3, loop_index)
  dynamic_slice = bf16[1,1,2,128] dynamic-slice(slice_input, three_minus_loop_index, c0, c0, c0), dynamic_slice_sizes={1,1,2,128}
  dynamic_slice_reshape = bf16[1,2,128] reshape(dynamic_slice)
  add = bf16[1,2,128] add(dynamic_slice_reshape, dynamic_slice_reshape), control-predecessors={c3}
  all_gather = bf16[1,8,128] all-gather(add), dimensions={1}, replica_groups={}
  updated_partial_output = bf16[5,8,128] dynamic-update-slice(partial_output, all_gather, three_minus_loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(next_loop_index, updated_partial_output, slice_input), control-predecessors={add}
}

ENTRY entry {
  c1 = s32[] constant(1)
  p0 = bf16[5,8,128] parameter(0)
  p1 = bf16[5,1,2,128] parameter(1)
  tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(c1, p0, p1)
  while = (s32[], bf16[5,8,128], bf16[5,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();

  const HloInstruction* shifted_loop_counter = root_loop->operand(4);
  EXPECT_EQ(shifted_loop_counter->opcode(), HloOpcode::kAdd);
  const HloInstruction* loop_increment = shifted_loop_counter->operand(1);
  EXPECT_EQ(loop_increment->opcode(), HloOpcode::kConstant);
  EXPECT_TRUE(loop_increment->literal().IsEqualAt({}, 1));
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsWithTwoDependentClones) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  // To be peeled.
  custom-call = bf16[1,2,128] custom-call(r), custom_call_target="MoveToDevice"
  a = bf16[1,2,128] add(custom-call, custom-call), control-predecessors={constant.2559}
  // To be peeled.
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto is_all_gather_or_offloading = [](const HloInstruction* instruction) {
    return instruction->opcode() == HloOpcode::kAllGather ||
           instruction->IsCustomCall(
               memory_annotations::kMoveToDeviceCustomCallTarget);
  };
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   is_all_gather_or_offloading)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  const int64_t while_count = absl::c_count_if(
      module->entry_computation()->instructions(),
      [](const HloInstruction* instruction) {
        return HloPredicateIsOp<HloOpcode::kWhile>(instruction);
      });
  EXPECT_EQ(while_count, 1);
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloInstruction* tuple = while_instr->operand(0);
  EXPECT_TRUE(tuple->HasControlDependencies());
  EXPECT_EQ(tuple->control_predecessors().size(), 1);
  const HloInstruction* add_instr = tuple->control_predecessors()[0];
  EXPECT_EQ(add_instr->opcode(), HloOpcode::kAdd);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* add_instr_loop = root_loop->control_predecessors()[0];
  EXPECT_EQ(add_instr_loop->opcode(), HloOpcode::kAdd);

  EXPECT_NE(FindInstruction(module.get(), "custom-call.1"), nullptr);
  EXPECT_NE(FindInstruction(module.get(), "custom-call.2"), nullptr);
  EXPECT_NE(FindInstruction(module.get(), "ag.1"), nullptr);
  EXPECT_NE(FindInstruction(module.get(), "ag.2"), nullptr);
}

TEST_F(CollectivePipelinerTest, LoopVariantAppearingInRootTupleMultipleTimes) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], s32[], s32[]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], s32[], s32[]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  add.233 = s32[] add(add.232, constant.2557)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  // To be peeled.
  custom-call = bf16[1,2,128] custom-call(r), custom_call_target="MoveToDevice"
  a = bf16[1,2,128] add(custom-call, custom-call), control-predecessors={constant.2559}
  // To be peeled.
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], s32[], s32[]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k, add.233, add.233), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  p2 = s32[] parameter(2)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], s32[], s32[]) tuple(c0, p0, p1, p2, p2)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128], s32[], s32[]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto is_all_gather_or_offloading = [](const HloInstruction* instruction) {
    return instruction->opcode() == HloOpcode::kAllGather ||
           instruction->IsCustomCall(
               memory_annotations::kMoveToDeviceCustomCallTarget);
  };
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   is_all_gather_or_offloading)
          .value());
}

TEST_F(CollectivePipelinerTest, TwoIterations) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(2)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  param3 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, get-tuple-element.394, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  // To be peeled.
  custom-call = bf16[1,2,128] custom-call(r), custom_call_target="MoveToDevice"
  a = bf16[1,2,128] add(custom-call, custom-call), control-predecessors={constant.2559}
  // To be peeled.
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, get-tuple-element.394, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, get-tuple-element.394, constant.2561, constant.2561)
  ar.2 = bf16[1,8,128] custom-call(ar.1), custom_call_target="MoveToHost"
  hmm = bf16[3,8,128] dynamic-update-slice(param3, ar.2, get-tuple-element.394, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k, hmm), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  p2 = bf16[3,8,128] parameter(2)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(c0, p0, p1, p2)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto is_all_gather_or_offloading = [](const HloInstruction* instruction) {
    return instruction->opcode() == HloOpcode::kAllGather ||
           instruction->IsCustomCall(
               memory_annotations::kMoveToDeviceCustomCallTarget) ||
           instruction->IsCustomCall(
               memory_annotations::kMoveToHostCustomCallTarget);
  };
  bool changed =
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   is_all_gather_or_offloading)
          .value();
  ASSERT_TRUE(changed);
  XLA_VLOG_LINES(1, module->ToString());
  changed =
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   is_all_gather_or_offloading)
          .value();
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_FALSE(changed);
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsCollectivePermute) {
  constexpr absl::string_view hlo_string = R"(
HloModule module
add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}
while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  cp = bf16[3,8,128] collective-permute(get-tuple-element.395), channel_id=1, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,0}}
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(14)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(13)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r), control-predecessors={constant.2559}
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(cp, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=2
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(cp, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k), control-predecessors={a}
}
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_num_partitions(8);
  config_.set_replica_count(4);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   /*direction=*/
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   /*should_process=*/IsAllGather)
          .value());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
  // CHECK: %while_body
  // CHECK: %[[cp:.+]] = {{.+}} collective-permute({{.+}})
  // CHECK: %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[cp]], {{.*}})
  // CHECK: ROOT {{.+}} = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
  // CHECK: ENTRY %entry
  // CHECK: %[[while:.+]] = {{.+}} while({{.*}})
  // CHECK: %[[cp2:.+]] = {{.+}} collective-permute({{.*}}%[[while]]#1)
  // CHECK: %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[cp2]], {{.*}})
  // CHECK: %[[tuple:.+]] = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
  // CHECK: ROOT {{.+}} = {{.+}} get-tuple-element({{.*}}%[[tuple]]), index=1
  )"));
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsCollectivePermuteBackwardCycle) {
  constexpr absl::string_view hlo_string = R"(
HloModule module
add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}
while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  cp = bf16[3,8,128] collective-permute(get-tuple-element.395), channel_id=1, source_target_pairs={{0,7},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6}}
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(14)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(13)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r), control-predecessors={constant.2559}
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(cp, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=2
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(cp, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k), control-predecessors={a}
}
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_num_partitions(8);
  config_.set_replica_count(4);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   /*direction=*/
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   /*should_process=*/IsAllGather)
          .value());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
  // CHECK: %while_body
  // CHECK: %[[cp:.+]] = {{.+}} collective-permute({{.+}})
  // CHECK: %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[cp]], {{.*}})
  // CHECK: ROOT {{.+}} = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
  // CHECK: ENTRY %entry
  // CHECK: %[[while:.+]] = {{.+}} while({{.+}})
  // CHECK: %[[cp2:.+]] = {{.+}} collective-permute({{.*}}%[[while]]#1)
  // CHECK: %[[dus:.+]] = {{.+}} dynamic-update-slice({{.*}}%[[cp2]], {{.*}})
  // CHECK: %[[tuple:.+]] = {{.+}} tuple({{.*}}%[[dus]], {{.*}})
  // CHECK: ROOT {{.+}} = {{.+}} get-tuple-element({{.*}}%[[tuple]]), index=1
  )"));
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsModifyOut) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r)
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  constant.10 = bf16[] constant(0)
  b = bf16[3,1,2,128] broadcast(constant.10), dimensions={}
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, b)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsPlusForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r)
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(c0, p0, p1, p0)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/false, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneBackwardsPlusForwardConvertOutput) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], f32[3,8,128], bf16[3,1,2,128], f32[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], f32[3,8,128], bf16[3,1,2,128], f32[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = f32[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  get-tuple-element.5 = f32[3,8,128] get-tuple-element(param), index=3
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r)
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = f32[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  cvt.0 = bf16[1,8,128] convert(dynamic-slice.99)
  mul = bf16[1,8,128] multiply(cvt.0, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  cvt.1 = f32[1,8,128] convert(ar.1)
  dynamic-update-slice.35 = f32[3,8,128] dynamic-update-slice(get-tuple-element.395, cvt.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], f32[3,8,128], bf16[3,1,2,128], f32[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], f32[3,8,128], bf16[3,1,2,128], f32[3,8,128]) tuple(c0, p0, p1, p0)
  while = (s32[], f32[3,8,128], bf16[3,1,2,128], f32[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = f32[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/false, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, MultiUsesElementwise) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, MultiUsesElementwiseSortFormattingOps) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  negate.1 = bf16[1,8,128] negate(ar.1)
  negate.2 = bf16[1,8,128] negate(ar.1)
  add = bf16[1,8,128] multiply(negate.1, negate.2)
  mul3 = bf16[1,8,128] multiply(add, add)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, ElementWiseUser) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  mul2 = bf16[1,8,128] multiply(ar.1, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, TransformIncrementIndexByOneNotFirstIdxSink) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  t2 = bf16[1,128,8] transpose(mul), dimensions={0,2,1}
  ar.1 = bf16[1,128,8] all-reduce(t2), replica_groups={}, to_apply=add, channel_id=1
  %c = bf16[] custom-call(), custom_call_target="Boh"
  %b = bf16[1,128,8] broadcast(c), dimensions={}
  %a = bf16[1,128,8] add(ar.1, b)
  %t = bf16[1,8,128] transpose(a), dimensions={0,2,1}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, t, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* select_instr_loop =
      root_loop->control_predecessors()[0];
  const HloInstruction* transpose_instr_loop =
      FindInstruction(module.get(), HloOpcode::kTranspose);
  EXPECT_EQ(transpose_instr_loop->dimensions(),
            std::vector<int64_t>({0, 1, 3, 2}));
  EXPECT_EQ(select_instr_loop->opcode(), HloOpcode::kSelect);
}

TEST_F(CollectivePipelinerTest, ForwardSinkAllReduceFeedingAllGather) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  t2 = bf16[1,128,8] transpose(mul), dimensions={0,2,1}
  rs.1 = bf16[1,128,2] reduce-scatter(t2), replica_groups={{0,1,2,3}}, dimensions={2}, to_apply=add
  ar.1 = bf16[1,128,2] all-reduce(rs.1), replica_groups={{0,1,2,3}}, to_apply=add
  ag.1 = bf16[1,128,8] all-gather(ar.1), replica_groups={{0,1,2,3}}, dimensions={2}
  %c = bf16[] custom-call(), custom_call_target="Boh"
  %b = bf16[1,128,8] broadcast(c), dimensions={}
  %a = bf16[1,128,8] add(ag.1, b)
  %t = bf16[1,8,128] transpose(a), dimensions={0,2,1}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, t, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* select_instr_loop =
      root_loop->control_predecessors()[0];
  const HloInstruction* transpose_instr =
      FindInstruction(module.get(), HloOpcode::kTranspose);
  EXPECT_EQ(transpose_instr->dimensions(), std::vector<int64_t>({0, 1, 3, 2}));
  EXPECT_EQ(select_instr_loop->opcode(), HloOpcode::kSelect);
  // All-reduce is sunk outside the loop with all-gather consumer.
  const HloInstruction* all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  EXPECT_EQ(all_reduce->users().size(), 1);
  EXPECT_EQ(all_reduce->users()[0]->opcode(), HloOpcode::kAllGather);
}

TEST_F(CollectivePipelinerTest, ForwardSinkLinearShape4097) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,4097], bf16[3,4097]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,4097], bf16[3,4097]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,4097] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,4097] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,4097] dynamic-slice(get-tuple-element.35, select.1348, constant.2561), dynamic_slice_sizes={1,4097}
  mul = bf16[1,4097] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,4097] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  c = bf16[] custom-call(), custom_call_target="Boh"
  b = bf16[1,4097] broadcast(c), dimensions={}
  a = bf16[1,4097] add(ar.1, b)
  dynamic-update-slice.35 = bf16[3,4097] dynamic-update-slice(get-tuple-element.395, a, select.1348, constant.2561)
  ROOT tuple = (s32[], bf16[3,4097], bf16[3,4097]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,4097] parameter(0)
  tuple = (s32[], bf16[3,4097], bf16[3,4097]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,4097], bf16[3,4097]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,4097] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/false,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* select_instr_loop =
      root_loop->control_predecessors()[0];
  EXPECT_EQ(select_instr_loop->opcode(), HloOpcode::kSelect);
}

TEST_F(CollectivePipelinerTest,
       TransformIncrementIndexByOneNotFirstIdxSinkCustomCall) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  %c = bf16[] custom-call(), custom_call_target="Boh"
  %b = bf16[1,8,128] broadcast(c), dimensions={}
  %a = bf16[1,8,128] add(ar.1, b)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, a, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/false,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* all_reduce = module->entry_computation()
                                         ->root_instruction()
                                         ->operand(0)
                                         ->operand(1)
                                         ->operand(0)
                                         ->operand(0);
  EXPECT_EQ(all_reduce->opcode(), HloOpcode::kAllReduce);
  EXPECT_EQ(all_reduce->shape().dimensions(0), 3);
}

// Checks that we shouldn't pipeline Send/Recv by accident while pipelining
// other collective, such as all-gather. In the test, the chain leading to
// all-gather contains Recv/Recv-done, which prevents us from pipelining the
// all-gather backward.
TEST_F(CollectivePipelinerTest, NotTransformAllGatherWithRecvInChainBackwards) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)

  after-all = token[] after-all()
  recv = (bf16[1,1,2,128], u32[], token[]) recv(after-all), channel_id=2, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}, {1, 2}, {2, 3}, {3, 4}}"
    }
  send = (bf16[1,1,2,128], u32[], token[]) send(get-tuple-element.k, after-all), channel_id=2, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}, {1, 2}, {2, 3}, {3, 4}}"
    }
  send-done = token[] send-done(send), channel_id=2
  recv-done = (bf16[1,1,2,128], token[]) recv-done(recv), channel_id=2
  recv-data = bf16[1,1,2,128] get-tuple-element(recv-done), index=0

  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(recv-data, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r)
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
}

TEST_F(CollectivePipelinerTest, TransformRecvSendBackwards) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  cond {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    ub = u32[] constant(25)
    ROOT result = pred[] compare(count, ub), direction=LT
  }

  body {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    p = get-tuple-element(%param), index=1
    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)

    after-all = token[] after-all()
    recv = (f32[1, 1024, 1024], u32[], token[]) recv(after-all), channel_id=1, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}, {1, 2}, {2, 3}, {3, 4}}",
      _xla_send_recv_pipeline="0"
    }
    send = (f32[1, 1024, 1024], u32[], token[]) send(p, after-all), channel_id=1, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}, {1, 2}, {2, 3}, {3, 4}}",
      _xla_send_recv_pipeline="0"
    }
    recv-done = (f32[1, 1024, 1024], token[]) recv-done(recv), channel_id=1, frontend_attributes={
       _xla_send_recv_pipeline="0"
    }
    recv-data = f32[1, 1024, 1024] get-tuple-element(recv-done), index=0

    replica = u32[] replica-id()
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    b = f32[1, 1024, 1024] add(p, recv-data)
    c = f32[1, 1024, 1024] multiply(b, b)
    d = f32[1, 1024, 1024] tan(c)
    s = f32[1, 1024, 1024] dot(c, d), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}

    send-done = token[] send-done(send), channel_id=1, frontend_attributes={
       _xla_send_recv_pipeline="0"
    }
    ROOT result = (u32[], f32[1, 1024, 1024]) tuple(new_count, s)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}
    while_init = (u32[], f32[1, 1024, 1024]) tuple(c0, init)
    while_result = (u32[], f32[1, 1024, 1024]) while(while_init), body=body, condition=cond, backend_config="{\"known_trip_count\":{\"n\":\"25\"}}"
    ROOT result = f32[1, 1024, 1024] get-tuple-element(while_result), index=1
  }
  )";

  auto should_pipeline = [](const HloInstruction* instruction) {
    if (!HloPredicateIsOp<HloOpcode::kRecvDone>(instruction)) {
      return false;
    }
    const HloRecvDoneInstruction* recv_done =
        DynCast<const HloRecvDoneInstruction>(instruction);
    if (recv_done->is_host_transfer()) {
      return false;
    }
    // Check that the recv-done is used for non-trivial computation, which can
    // also help avoid repeatedly pipelining a loop.
    return (recv_done->user_count() == 1 && recv_done->parent() != nullptr &&
            recv_done->users()[0] != recv_done->parent()->root_instruction());
  };
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   should_pipeline)
          .value());
  XLA_VLOG_LINES(10, module->ToString());
  auto recv1 =
      DynCast<HloRecvInstruction>(FindInstruction(module.get(), "recv.1"));
  EXPECT_NE(recv1, nullptr);
  auto recv2 =
      DynCast<HloRecvInstruction>(FindInstruction(module.get(), "recv.2"));
  EXPECT_NE(recv2, nullptr);
  EXPECT_EQ(recv1->channel_id(), recv2->channel_id());

  auto send1 =
      DynCast<HloSendInstruction>(FindInstruction(module.get(), "send.1"));
  EXPECT_NE(send1, nullptr);
  auto send2 =
      DynCast<HloSendInstruction>(FindInstruction(module.get(), "send.2"));
  EXPECT_NE(send2, nullptr);
  EXPECT_EQ(send1->channel_id(), send2->channel_id());

  EXPECT_EQ(recv1->channel_id(), send1->channel_id());
}

TEST_F(CollectivePipelinerTest,
       TransformRecvSendBackwardsWithLoopVariantParameter) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  cond {
    param = (u32[], u32[2]) parameter(0)
    count = get-tuple-element(param), index=0
    ub = u32[] constant(2)
    ROOT result = pred[] compare(count, ub), direction=LT
  }

  body {
    param = (u32[], u32[2]) parameter(0)
    count = get-tuple-element(param), index=0
    send-data = get-tuple-element(param), index=1

    after-all.0 = token[] after-all()
    recv.0 = (u32[2], u32[], token[]) recv(after-all.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{3,0}}",
        _xla_other_attr="0"
      }
    after-all.0.s = token[] after-all()
    send.0 = (u32[2], u32[], token[]) send(send-data, after-all.0.s),
      channel_id=1, frontend_attributes={
        _xla_send_recv_source_target_pairs="{{3,0}}",
        _xla_other_attr="0"
      }
    recv-done.0 = (u32[2], token[]) recv-done(recv.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    recv-data = u32[2] get-tuple-element(recv-done.0), index=0

    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)

    r = u32[2] broadcast(c1), dimensions={}
    s = u32[2] add(r, recv-data)

    send-done.0 = token[] send-done(send.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    ROOT result = (u32[], u32[2]) tuple(new_count, s)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    c1 = u32[] constant(1)
    r = u32[] replica-id()
    a = u32[] add(c1, r)
    init = u32[2] broadcast(a), dimensions={}
    while_init = (u32[], u32[2]) tuple(c0, init)
    while_result = (u32[], u32[2]) while(while_init), body=body, condition=cond
    ROOT result = u32[2] get-tuple-element(while_result), index=1
  })";

  auto should_pipeline = [](const HloInstruction* instr) {
    if (!HloPredicateIsOp<HloOpcode::kRecv>(instr) &&
        !HloPredicateIsOp<HloOpcode::kSend>(instr)) {
      return false;
    }
    const HloSendRecvInstruction* send_recv =
        DynCast<const HloSendRecvInstruction>(instr);
    // Check that the Send or Recv is used for non-trivial computation, which
    // also help avoid repeatedly pipelining a loop.
    return (send_recv->user_count() == 1 && send_recv->parent() != nullptr &&
            send_recv->users()[0] != send_recv->parent()->root_instruction());
  };
  auto should_allow_loop_variant_parameter = [](const HloInstruction* instr) {
    CHECK(instr->opcode() == HloOpcode::kGetTupleElement &&
          instr->operand(0)->opcode() == HloOpcode::kParameter);
    return true;
  };
  const char* kAttr = "_xla_other_attr";
  // Mutate an existing attribute.
  auto postprocess_peeled = [&](HloInstruction* instr,
                                HloInstruction* new_while_instr) {
    instr->set_frontend_attribute(kAttr, "1");
    return absl::OkStatus();
  };
  auto postprocess_rotated = [&](HloInstruction* instr,
                                 HloInstruction* new_while_instr) {
    instr->set_frontend_attribute(kAttr, "2");
    return absl::OkStatus();
  };
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   should_pipeline,
                   /*acceptable_formatting=*/HloPredicateTrue,
                   /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
                   should_allow_loop_variant_parameter, postprocess_peeled,
                   postprocess_rotated)
          .value());
  XLA_VLOG_LINES(10, module->ToString());
  auto while_op = FindInstruction(module.get(), "while");
  EXPECT_EQ(while_op->opcode(), HloOpcode::kWhile);
  EXPECT_EQ(while_op->shape().tuple_shapes().size(), 5);
  auto recv1 =
      DynCast<HloRecvInstruction>(FindInstruction(module.get(), "recv.1"));
  EXPECT_NE(recv1, nullptr);
  auto recv2 =
      DynCast<HloRecvInstruction>(FindInstruction(module.get(), "recv.2"));
  EXPECT_NE(recv2, nullptr);
  EXPECT_EQ(recv1->channel_id(), recv2->channel_id());

  auto send1 =
      DynCast<HloSendInstruction>(FindInstruction(module.get(), "send.1"));
  EXPECT_NE(send1, nullptr);
  auto send2 =
      DynCast<HloSendInstruction>(FindInstruction(module.get(), "send.2"));
  EXPECT_NE(send2, nullptr);
  EXPECT_EQ(send1->channel_id(), send2->channel_id());

  EXPECT_EQ(recv1->channel_id(), send1->channel_id());

  const char* kSourceTarget = "_xla_send_recv_source_target_pairs={{3,0}}";
  const char* kPeeledAttr = "_xla_other_attr=\"1\"";
  const char* kRotatedAttr = "_xla_other_attr=\"2\"";
  EXPECT_THAT(send1->ToString(), ::testing::HasSubstr(kSourceTarget));
  EXPECT_THAT(recv1->ToString(), ::testing::HasSubstr(kSourceTarget));
  EXPECT_THAT(send2->ToString(), ::testing::HasSubstr(kSourceTarget));
  EXPECT_THAT(recv2->ToString(), ::testing::HasSubstr(kSourceTarget));
  EXPECT_THAT(send1->ToString(), ::testing::HasSubstr(kPeeledAttr));
  EXPECT_THAT(recv1->ToString(), ::testing::HasSubstr(kPeeledAttr));
  EXPECT_THAT(send2->ToString(), ::testing::HasSubstr(kRotatedAttr));
  EXPECT_THAT(recv2->ToString(), ::testing::HasSubstr(kRotatedAttr));
}

TEST_F(CollectivePipelinerTest, MultiUsesElementwiseMerge) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  ar.2 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.2)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, MultiUsesElementwiseFeedTwo) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  ar.2 = bf16[1,8,128] all-reduce(ar.1), replica_groups={}, to_apply=add, channel_id=1
  mul2 = bf16[1,8,128] multiply(ar.1, bc), control-predecessors={ar.1}
  mul3 = bf16[1,8,128] multiply(mul2, ar.2)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5), control-predecessors={ar.1}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, MultiUsesElementwiseFeedTwoWithReduce) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.2 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  bm = bf16[1,1,8,128] broadcast(mul), dimensions={1,2,3}
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  ar.1 = bf16[1,1,8,128] all-reduce(bm), replica_groups={}, to_apply=add, channel_id=1
  ar.2 = bf16[1,1,8,128] all-reduce(ar.1), replica_groups={}, to_apply=add, channel_id=2
  red.1 = bf16[1,8,128] reduce(ar.1, c2), to_apply=add.1, dimensions={0}
  red.2 = bf16[1,8,128] reduce(ar.2, c2), to_apply=add.2, dimensions={0}
  mul2 = bf16[1,8,128] multiply(red.1, bc), control-predecessors={ar.1}
  mul3 = bf16[1,8,128] multiply(mul2, red.2)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5), control-predecessors={ar.1}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, PipelinedReduceScatterCanPassVerifier) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

to_apply0 {
  Arg_0.732 = bf16[] parameter(0)
  Arg_1.733 = bf16[] parameter(1)
  ROOT add.734 = bf16[] add(Arg_0.732, Arg_1.733)
}

body {
  p2 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) parameter(0)
  gte2 = bf16[3,4096,4096]{2,1,0} get-tuple-element(p2), index=1
  gte3 = bf16[10,512,3,4096]{3,2,1,0} get-tuple-element(p2), index=2
  c2 = s32[] constant(9)
  gte4 = s32[] get-tuple-element(p2), index=0
  sub0 = s32[] subtract(c2, gte4)
  c3 = s32[] constant(0)
  comp1 = pred[] compare(sub0, c3), direction=LT
  c4 = s32[] constant(19)
  sub2 = s32[] subtract(c4, gte4)
  sel0 = s32[] select(comp1, sub2, sub0)

  rsp0 = bf16[3,4096,4096]{2,1,0} reshape(gte2)
  rs0 = bf16[3,4096,512]{2,1,0} reduce-scatter(rsp0), channel_id=75, replica_groups={{0,1,2,3}}, dimensions={2}, to_apply=to_apply0
  tran0 = bf16[512,3,4096]{0,2,1} transpose(rs0), dimensions={2,0,1}
  rsp1 = bf16[1,512,3,4096]{3,2,1,0} reshape(tran0)
  dus0 = bf16[10,512,3,4096]{3,2,1,0} dynamic-update-slice(gte3, rsp1, sel0, c3, c3, /*index=5*/c3)
  c5 = s32[] constant(1)
  add0 = s32[] add(gte4, c5)
  ROOT t1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) tuple(add0, rsp0, dus0)
} // body

condition {
  cond_p1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) parameter(0)
  gte1 = s32[] get-tuple-element(cond_p1), index=0
  c1 = s32[] constant(9)
  ROOT comp0 = pred[] compare(gte1, c1), direction=LT
}

ENTRY main.3813_spmd {
  p0 = bf16[3,4096,4096]{2,1,0} parameter(0)
  p1 = bf16[10,512,3,4096]{3,2,1,0} parameter(1)
  c0 = s32[] constant(0)

  t0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) tuple(c0, p0, p1)
  w0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) while(t0), condition=condition, body=body
  ROOT gte0 = bf16[3,4096,4096]{2,1,0} get-tuple-element(w0), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kReduceScatter>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision*/ true);
  ASSERT_IS_OK(verifier.Run(module.get()).status());
}

TEST_F(CollectivePipelinerTest, ClonedWhileLoopHasUniqueBodyAndCondition) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

to_apply0 {
  Arg_0.732 = bf16[] parameter(0)
  Arg_1.733 = bf16[] parameter(1)
  ROOT add.734 = bf16[] add(Arg_0.732, Arg_1.733)
}

body_inner {
 p2 = (s32[], bf16[3,4096,4096]{2,1,0}) parameter(0)
 gte1 = s32[] get-tuple-element(p2), index=0
  gte2 = bf16[3,4096,4096]{2,1,0} get-tuple-element(p2), index=1
  add = bf16[3,4096,4096]{2,1,0} add(gte2, gte2)
  ROOT tuple = (s32[], bf16[3,4096,4096]{2,1,0}) tuple(gte1, gte2)

}

condition_inner {
  cond_p1 = (s32[], bf16[3,4096,4096]{2,1,0}) parameter(0)
  gte1 = s32[] get-tuple-element(cond_p1), index=0
  c1 = s32[] constant(9)
  ROOT comp0 = pred[] compare(gte1, c1), direction=LT
}

body {
  p2 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) parameter(0)
  gte2 = bf16[3,4096,4096]{2,1,0} get-tuple-element(p2), index=1
  gte3 = bf16[10,512,3,4096]{3,2,1,0} get-tuple-element(p2), index=2
  c2 = s32[] constant(9)
  gte4 = s32[] get-tuple-element(p2), index=0
  sub0 = s32[] subtract(c2, gte4)
  c3 = s32[] constant(0)
  comp1 = pred[] compare(sub0, c3), direction=LT
  c4 = s32[] constant(19)
  sub2 = s32[] subtract(c4, gte4)
  sel0 = s32[] select(comp1, sub2, sub0)

  rsp0 = bf16[3,4096,4096]{2,1,0} reshape(gte2)
  t = (s32[], bf16[3,4096,4096]{2,1,0}) tuple(c3, rsp0)
  w0 = (s32[], bf16[3,4096,4096]{2,1,0}) while(t), condition=condition_inner, body=body_inner
  rsp0_postwhile = bf16[3,4096,4096]{2,1,0} get-tuple-element(w0), index=1
  rs0 = bf16[3,4096,512]{2,1,0} reduce-scatter(rsp0_postwhile), channel_id=75, replica_groups={{0,1,2,3}}, dimensions={2}, to_apply=to_apply0
  tran0 = bf16[512,3,4096]{0,2,1} transpose(rs0), dimensions={2,0,1}
  rsp1 = bf16[1,512,3,4096]{3,2,1,0} bitcast(tran0)
  dus0 = bf16[10,512,3,4096]{3,2,1,0} dynamic-update-slice(gte3, rsp1, sel0, c3, c3, /*index=5*/c3)
  c5 = s32[] constant(1)
  add0 = s32[] add(gte4, c5)
  ROOT t1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) tuple(add0, rsp0, dus0)
} // body

condition {
  cond_p1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) parameter(0)
  gte1 = s32[] get-tuple-element(cond_p1), index=0
  c1 = s32[] constant(9)
  ROOT comp0 = pred[] compare(gte1, c1), direction=LT
}

ENTRY main.3813_spmd {
  p0 = bf16[3,4096,4096]{2,1,0} parameter(0)
  p1 = bf16[10,512,3,4096]{3,2,1,0} parameter(1)
  c0 = s32[] constant(0)

  t0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) tuple(c0, p0, p1)
  w0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}) while(t0), condition=condition, body=body
  ROOT gte0 = bf16[3,4096,4096]{2,1,0} get-tuple-element(w0), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  XLA_VLOG_LINES(1, absl::StrCat("Before: ", module->ToString()));
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kReduceScatter>)
          .value());
  XLA_VLOG_LINES(1, absl::StrCat("After: ", module->ToString()));
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision*/ true);
  ASSERT_IS_OK(verifier.Run(module.get()).status());
  absl::flat_hash_set<HloComputation*> body_computations_seen;
  absl::flat_hash_set<HloComputation*> condition_computations_seen;
  for (auto* computation : module->computations()) {
    for (auto* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kWhile) {
        ASSERT_TRUE(
            !body_computations_seen.contains(instruction->while_body()));
        ASSERT_TRUE(!condition_computations_seen.contains(
            instruction->while_condition()));
        body_computations_seen.insert(instruction->while_body());
        condition_computations_seen.insert(instruction->while_condition());
      }
    }
  }
}

TEST_F(CollectivePipelinerTest,
       PipelineBackwardIncludeInvariantMultiConsumerInChain) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

while_cond {
  param = (s32[], bf16[1,8,2048,32768]{3,2,1,0}, bf16[1,8,2048,32768]{3,2,1,0}) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[1,8,2048,32768]{3,2,1,0}, bf16[1,8,2048,32768]{3,2,1,0}) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[1,8,2048,32768]{3,2,1,0} get-tuple-element(param), index=1
  get-tuple-element.397 = bf16[1,8,2048,32768]{3,2,1,0} get-tuple-element(param), index=2

  constant.1 = bf16[] constant(2)
  broadcast.3593 = bf16[1,8,2048,32768]{3,2,1,0} broadcast(constant.1), dimensions={}

  add.2 = bf16[1,8,2048,32768]{3,2,1,0} add(broadcast.3593, get-tuple-element.395)

  all-gather.1 = bf16[1,64,2048,32768]{3,2,1,0} all-gather(broadcast.3593), channel_id=1, dimensions={1}, replica_groups={}

  slice.2 = bf16[1,8,2048,32768]{3,2,1,0} slice(all-gather.1), slice={[0:1], [8:16], [0:2048], [0:32768]}
  constant.2 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2)

  ROOT tuple = (s32[], bf16[1,8,2048,32768]{3,2,1,0}, bf16[1,8,2048,32768]{3,2,1,0}) tuple(add.230, add.2, slice.2)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[1,8,2048,32768]{3,2,1,0} parameter(0)
  p1 = bf16[1,8,2048,32768]{3,2,1,0} parameter(1)

  tuple = (s32[], bf16[1,8,2048,32768]{3,2,1,0}, bf16[1,8,2048,32768]{3,2,1,0}) tuple(c0, p0, p1)
  while = (s32[], bf16[1,8,2048,32768]{3,2,1,0}, bf16[1,8,2048,32768]{3,2,1,0}) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[1,8,2048,32768]{3,2,1,0} get-tuple-element(while), index=1
}
)";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();

  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/false,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kBackward,
          /*should_process=*/IsAllGather,
          /*acceptable_formatting=*/HloPredicateTrue,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateTrue,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/true)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  // Expect the while instruction input tuple to have 5 operands instead of 3
  // operands. 4th operand should be the peeled allgather in the main
  // computation.
  EXPECT_THAT(while_instr, op::While(op::Tuple(_, _, _, op::AllGather(), _)));

  HloInstruction* root = while_instr->while_body()->root_instruction();
  // Expect the while loop now to have 5 operands at the root instead of 3
  // operands. 4th operands should be the pipelined allgather.
  EXPECT_THAT(root, op::Tuple(_, _, _, op::AllGather(), _));

  // Now we turn should_add_loop_invariant_op_in_chain off, the hlo shouldn't
  // change at all.
  auto ref_module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(
          ref_module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/false,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kBackward,
          /*should_process=*/IsAllGather,
          /*acceptable_formatting=*/HloPredicateTrue,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateTrue,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false)
          .value());
}

TEST_F(CollectivePipelinerTest, BroadcastAsFormattingOp) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  slice = bf16[1,8,120] slice(ar.1), slice={[0:1], [0:8], [0:120]}
  constant.2563 = bf16[] constant(5.0)
  pad = bf16[1,8,128] pad(slice, constant.2563), padding=0_0x0_0x0_8
  b.1 = bf16[1,8,128,32] broadcast(pad), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_GE(while_instr->users().size(), 2);
  EXPECT_TRUE(
      absl::c_any_of(while_instr->users(), [](const HloInstruction* user) {
        return absl::c_any_of(
            user->users(), [](const HloInstruction* user_user) {
              return user_user->opcode() == HloOpcode::kAllReduce;
            });
      }));
}

TEST_F(CollectivePipelinerTest, ForwardSinkDependentPipelineableCollectives) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  ar.2 = bf16[1,8,128] all-reduce(reduce), replica_groups={}, to_apply=add, channel_id=2
  c1 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c1)
  mul1 = bf16[1,8,128] multiply(ar.2, bc)
  mul3 = bf16[1,8,128] multiply(mul1, ar.2)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul3, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_use_spmd_partitioning(true);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  // Return the closest all-reduce in the user subtree rooted at instruction i.
  std::function<const HloInstruction*(const HloInstruction*)> find_all_reduce =
      [&](const HloInstruction* i) -> const HloInstruction* {
    std::queue<const HloInstruction*> queue;
    queue.push(i);
    absl::flat_hash_set<HloInstruction*> visited;
    while (!queue.empty()) {
      const HloInstruction* curr_inst = queue.front();
      queue.pop();
      for (HloInstruction* operand : curr_inst->operands()) {
        if (operand->opcode() == HloOpcode::kAllReduce) {
          return operand;
        }
        if (visited.insert(operand).second) {
          queue.push(operand);
        }
      }
    }
    return nullptr;
  };
  // Check if root has the two all-reduces in the operand subtree where one is
  // an ancestor of the other.
  const HloInstruction* all_reduce1 =
      find_all_reduce(module->entry_computation()->root_instruction());
  EXPECT_NE(all_reduce1, nullptr);
  const HloInstruction* all_reduce2 = find_all_reduce(all_reduce1);
  EXPECT_NE(all_reduce2, nullptr);
  EXPECT_THAT(all_reduce2, op::AllReduce(op::GetTupleElement(op::While())));
}

TEST_F(CollectivePipelinerTest,
       ForwardSinkDependentPipelineableCollectivesNotLastRun) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  ar.2 = bf16[1,8,128] all-reduce(reduce), replica_groups={}, to_apply=add, channel_id=2
  c1 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c1)
  mul1 = bf16[1,8,128] multiply(ar.2, bc)
  mul3 = bf16[1,8,128] multiply(mul1, ar.2)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul3, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_use_spmd_partitioning(true);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/false,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  // Return the closest all-reduce in the user subtree rooted at instruction i.
  std::function<const HloInstruction*(const HloInstruction*)> find_all_reduce =
      [&](const HloInstruction* i) -> const HloInstruction* {
    std::queue<const HloInstruction*> queue;
    queue.push(i);
    absl::flat_hash_set<HloInstruction*> visited;
    while (!queue.empty()) {
      const HloInstruction* curr_inst = queue.front();
      queue.pop();
      for (HloInstruction* operand : curr_inst->operands()) {
        if (operand->opcode() == HloOpcode::kAllReduce) {
          return operand;
        }
        if (visited.insert(operand).second) {
          queue.push(operand);
        }
      }
    }
    return nullptr;
  };
  // Check if root has the two all-reduces in the operand subtree where one is
  // an ancestor of the other.
  const HloInstruction* all_reduce1 =
      find_all_reduce(module->entry_computation()->root_instruction());
  EXPECT_NE(all_reduce1, nullptr);
  const HloInstruction* all_reduce2 = find_all_reduce(all_reduce1);
  EXPECT_NE(all_reduce2, nullptr);
  EXPECT_THAT(all_reduce2, op::AllReduce(op::GetTupleElement(op::While())));
  // The root of while body should have a dynamic-update-slice operand which has
  // a custom call at operand index 1.
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  CHECK_NE(while_instr, nullptr);
  const HloInstruction* dynamic_update_slice =
      while_instr->while_body()->root_instruction()->operands().back();
  CHECK_EQ(dynamic_update_slice->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* custom_call = dynamic_update_slice->operand(1);
  CHECK(custom_call->IsCustomCall("SunkByPreviousStep"));
}

TEST_F(CollectivePipelinerTest,
       ForwardSinkDoNotStopPipeliningAfterLargeCollectives) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,128,128], bf16[3,128,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,128,128], bf16[3,128,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  ar.2 = bf16[1,8,128] all-reduce(reduce), replica_groups={}, to_apply=add, channel_id=2
  c1 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c1)
  mul1 = bf16[1,8,128] multiply(ar.2, bc)
  mul3 = bf16[1,8,128] multiply(mul1, ar.2)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul3, select.1348, constant.2561, constant.2561)
  get-tuple-element.396 = bf16[3,128,128] get-tuple-element(param), index=3
  get-tuple-element.36 = bf16[3,128,128] get-tuple-element(param), index=4
  dynamic-slice.100 = bf16[1,128,128] dynamic-slice(get-tuple-element.36, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,128,128}
  large-ar = bf16[1,128,128] all-reduce(dynamic-slice.100), replica_groups={}, to_apply=add, channel_id=3
  dynamic-update-slice.36 = bf16[3,128,128] dynamic-update-slice(get-tuple-element.396, large-ar, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,128,128], bf16[3,128,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35, dynamic-update-slice.36, get-tuple-element.36)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,128,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,128,128], bf16[3,128,128]) tuple(c0, p0, p0, p1, p1)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,128,128], bf16[3,128,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_use_spmd_partitioning(true);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/false,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false,
          /*collective_size_threshold_to_delay_sinking=*/2048)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_TRUE(absl::c_none_of(while_instr->while_body()->instructions(),
                              [](const HloInstruction* instr) {
                                return instr->opcode() == HloOpcode::kAllReduce;
                              }));
}

TEST_F(CollectivePipelinerTest, ForwardSinkFirstDimNotMatchingLoopCount) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[5,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[5,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  c = bf16[] custom-call(), custom_call_target="Boh"
  b = bf16[1,8,128] broadcast(c), dimensions={}
  a = bf16[1,8,128] add(ar.1, b)
  dynamic-update-slice.35 = bf16[5,8,128] dynamic-update-slice(get-tuple-element.395, a, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[5,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[5,8,128] parameter(0)
  p1 = bf16[3,8,128] parameter(1)
  tuple = (s32[], bf16[5,8,128], bf16[3,8,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[5,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[5,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink)
          .value());
}

TEST_F(CollectivePipelinerTest, ForwardSinkNotFirstDim) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  %c = bf16[] custom-call(), custom_call_target="Boh"
  %b = bf16[1,8,128] broadcast(c), dimensions={}
  %a = bf16[1,8,128] add(ar.1, b)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, a, constant.2561, select.1348, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink)
          .value());
}

TEST_F(CollectivePipelinerTest, CollectiveWithMultipleDUS) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  EXPECT_TRUE(
      absl::c_any_of(while_instr->users(), [](const HloInstruction* user) {
        return absl::c_any_of(
            user->users(), [](const HloInstruction* user_user) {
              return user_user->opcode() == HloOpcode::kAllReduce;
            });
      }));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kGetTupleElement);
  const HloInstruction* new_tuple =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(new_tuple->opcode(), HloOpcode::kTuple);
  // There should be two reshapes in this tuple (replacing the two
  // dynamic-update-slices).
  EXPECT_EQ(absl::c_count_if(new_tuple->operands(),
                             [](const HloInstruction* operand) {
                               return operand->opcode() == HloOpcode::kReshape;
                             }),
            2);
}

TEST_F(CollectivePipelinerTest, CollectiveWithMultipleDUSNotLastRun) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/false,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  CHECK_NE(while_instr, nullptr);
  EXPECT_TRUE(
      absl::c_any_of(while_instr->users(), [](const HloInstruction* user) {
        return absl::c_any_of(
            user->users(), [](const HloInstruction* user_user) {
              return user_user->opcode() == HloOpcode::kAllReduce;
            });
      }));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kGetTupleElement);
  const HloInstruction* new_tuple =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(new_tuple->opcode(), HloOpcode::kTuple);
  // There should be two reshapes in this tuple (replacing the two
  // dynamic-update-slices).
  EXPECT_EQ(absl::c_count_if(new_tuple->operands(),
                             [](const HloInstruction* operand) {
                               return operand->opcode() == HloOpcode::kReshape;
                             }),
            2);
  // The root of while body should have a dynamic-update-slice operand which has
  // a custom call at operand index 1.
  const HloInstruction* dynamic_update_slice =
      while_instr->while_body()->root_instruction()->operand(4);
  CHECK_EQ(dynamic_update_slice->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* custom_call = dynamic_update_slice->operand(1);
  CHECK(custom_call->IsCustomCall("SunkByPreviousStep"));
}

TEST_F(CollectivePipelinerTest, CollectiveWithMultipleDUSSameBuffer) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul4, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_FALSE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink)
          .value());
}

TEST_F(CollectivePipelinerTest, MergeTwoCollectivesEachWithTwoDUS) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.397 = bf16[3,8,128] get-tuple-element(param), index=3
  get-tuple-element.398 = bf16[3,8,128] get-tuple-element(param), index=4
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=5
  get-tuple-element.36 = bf16[3,8,128] get-tuple-element(param), index=6
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)

  // ar.1 is used by dynamic-update-slice.35 and dynamic-update-slice.36
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, mul4, select.1348, constant.2561, constant.2561)

  // ar.1 is used by dynamic-update-slice.37 and dynamic-update-slice.38
  // dynamic-update-slice.37 actually uses both ar.1 and ar.2
  dynamic-slice.100 = bf16[1,8,128] dynamic-slice(get-tuple-element.36, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul.1 = bf16[1,8,128] multiply(dynamic-slice.100, dynamic-slice.99)
  ar.2 = bf16[1,8,128] all-reduce(mul.1), replica_groups={}, to_apply=add, channel_id=1
  divide = bf16[1,8,128] divide(ar.1, ar.2)
  dynamic-update-slice.37 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.397, divide, select.1348, constant.2561, constant.2561)
  mul.2 = bf16[1,8,128] multiply(ar.2, ar.2)
  abs = bf16[1,8,128] abs(mul.2)
  dynamic-update-slice.38 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.398, abs, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, dynamic-update-slice.37, dynamic-update-slice.38, get-tuple-element.35, get-tuple-element.36)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,8,128] parameter(1)
  p2 = bf16[3,8,128] parameter(2)
  p3 = bf16[3,8,128] parameter(3)
  p4 = bf16[3,8,128] parameter(4)
  p5 = bf16[3,8,128] parameter(5)

  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p1, p2, p3, p4, p5)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::GetTupleElement(op::Tuple(
                  op::GetTupleElement(op::While()), op::Reshape(op::Reduce()),
                  op::Reshape(op::Multiply()), op::Reshape(op::Divide()),
                  op::Reshape(op::Abs()), op::GetTupleElement(op::While()),
                  op::GetTupleElement(op::While()))));
}

TEST_F(CollectivePipelinerTest, MergeTwoCollectivesEachWithTwoDUSNotLastRun) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.397 = bf16[3,8,128] get-tuple-element(param), index=3
  get-tuple-element.398 = bf16[3,8,128] get-tuple-element(param), index=4
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=5
  get-tuple-element.36 = bf16[3,8,128] get-tuple-element(param), index=6
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)

  // ar.1 is used by dynamic-update-slice.35 and dynamic-update-slice.36
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  b.1 = bf16[1,8,128,32] broadcast(ar.1), dimensions={0,1,2}
  constant = bf16[] constant(0)
  reduce = bf16[1,8,128] reduce(b.1, constant), dimensions={3}, to_apply=add.1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, reduce, select.1348, constant.2561, constant.2561)
  c2 = bf16[] constant(2.0)
  bc = bf16[1,8,128] broadcast(c2)
  mul2 = bf16[1,8,128] multiply(ar.1, bc)
  mul3 = bf16[1,8,128] multiply(mul2, ar.1)
  mul4 = bf16[1,8,128] multiply(mul3, mul)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, mul4, select.1348, constant.2561, constant.2561)

  // ar.1 is used by dynamic-update-slice.37 and dynamic-update-slice.38
  // dynamic-update-slice.37 actually uses both ar.1 and ar.2
  dynamic-slice.100 = bf16[1,8,128] dynamic-slice(get-tuple-element.36, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul.1 = bf16[1,8,128] multiply(dynamic-slice.100, dynamic-slice.99)
  ar.2 = bf16[1,8,128] all-reduce(mul.1), replica_groups={}, to_apply=add, channel_id=1
  divide = bf16[1,8,128] divide(ar.1, ar.2)
  dynamic-update-slice.37 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.397, divide, select.1348, constant.2561, constant.2561)
  mul.2 = bf16[1,8,128] multiply(ar.2, ar.2)
  abs = bf16[1,8,128] abs(mul.2)
  dynamic-update-slice.38 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.398, abs, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, dynamic-update-slice.37, dynamic-update-slice.38, get-tuple-element.35, get-tuple-element.36)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,8,128] parameter(1)
  p2 = bf16[3,8,128] parameter(2)
  p3 = bf16[3,8,128] parameter(3)
  p4 = bf16[3,8,128] parameter(4)
  p5 = bf16[3,8,128] parameter(5)

  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p1, p2, p3, p4, p5)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/false,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::GetTupleElement(op::Tuple(
                  op::GetTupleElement(op::While()), op::Reshape(op::Reduce()),
                  op::Reshape(op::Multiply()), op::Reshape(op::Divide()),
                  op::Reshape(op::Abs()), op::GetTupleElement(op::While()),
                  op::GetTupleElement(op::While()))));
  // The root of while body should have two dynamic-update-slice operands each
  // of which has a custom call at operand index 1.
  std::function<bool(const HloInstruction*)> is_dus_with_custom_call =
      [&](const HloInstruction* inst) -> bool {
    if (inst->opcode() != HloOpcode::kDynamicUpdateSlice) {
      return false;
    }
    return inst->operand(1)->IsCustomCall("SunkByPreviousStep");
  };
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  CHECK_NE(while_instr, nullptr);
  CHECK(is_dus_with_custom_call(
      while_instr->while_body()->root_instruction()->operand(7)));
  CHECK(is_dus_with_custom_call(
      while_instr->while_body()->root_instruction()->operand(8)));
}

// There is only one group of collectives in the following graph. The algorithm
// - first creates two individual groups: one for ar.1 and one for ar.2,
// - and then merges the two groups into one group because of ar.3
// - and then adds ar.4 into the existing group.
//  ar.1      ar.3      ar.2      ar.4
//      \    /    \    /    \    /
//       add.1     add.2     add.3
//         |         |         |
//      dus.35    dus.36    dus.37
TEST_F(CollectivePipelinerTest, MergeFourCollectives) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=3
  get-tuple-element.397 = bf16[3,8,128] get-tuple-element(param), index=4

  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)

  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  ar.2 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=2
  ar.3 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=3
  ar.4 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=4

  add.1 = bf16[1,8,128] add(ar.1, ar.3)
  add.2 = bf16[1,8,128] add(ar.2, ar.3)
  add.3 = bf16[1,8,128] add(ar.2, ar.4)

  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, add.1, select.1348, constant.2561, constant.2561)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, add.2, select.1348, constant.2561, constant.2561)
  dynamic-update-slice.37 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.397, add.3, select.1348, constant.2561, constant.2561)

  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, get-tuple-element, dynamic-update-slice.35, dynamic-update-slice.36, dynamic-update-slice.37), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             [](const HloInstruction* instr) {
                               return instr->opcode() == HloOpcode::kAllReduce;
                             }),
            4);
}

TEST_F(CollectivePipelinerTest, NoRedundantBroadcastsInFormattingOps) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

add.1 {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.396 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  convert = bf16[] convert(add.232)
  broadcast = bf16[1,8,128] broadcast(convert)
  add.1 = bf16[1,8,128] add(ar.1, broadcast)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, add.1, select.1348, constant.2561, constant.2561)
  ar.2 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add.1, channel_id=2
  add.2 = bf16[1,8,128] add(ar.2, broadcast)
  dynamic-update-slice.36 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.396, add.2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, dynamic-update-slice.36, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  // There should be only one broadcast instruction using a get-tuple-element
  // from the while instruction.
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             [](const HloInstruction* instr) {
                               return instr->opcode() ==
                                          HloOpcode::kBroadcast &&
                                      instr->operand(0)->opcode() ==
                                          HloOpcode::kGetTupleElement &&
                                      instr->operand(0)->operand(0)->opcode() ==
                                          HloOpcode::kWhile;
                             }),
            1);
}

TEST_F(CollectivePipelinerTest, AllGatherAsFormattingOp) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, dimensions={1}, to_apply=add, channel_id=2
  ar.1 = bf16[1,1,128] all-reduce(rs.1), replica_groups={}, to_apply=add, channel_id=1
  ag.1 = bf16[1,8,128] all-gather(ar.1), replica_groups={},
    dimensions={1}, channel_id=3,
    frontend_attributes={collective_group_key="g0"}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0, false, true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kAllReduce>,
                   /*acceptable_formatting=*/HloPredicateTrue,
                   /*reuse_pipelined_op_buffer=*/HloPredicateTrue)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::DynamicUpdateSlice(op::GetTupleElement(op::While()),
                                     op::AllGather(op::AllReduce()),
                                     op::GetTupleElement(op::While()),
                                     op::Constant(), op::Constant()));
  const HloInstruction* all_gather =
      module->entry_computation()->root_instruction()->operand(1);
  EXPECT_EQ(all_gather->get_frontend_attribute(kCollectiveGroupKeyAttr), "g0");
}

TEST_F(CollectivePipelinerTest, PipelinedSchedulingAnnotationsForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99), frontend_attributes={_scheduling_group_id="1"}
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, dimensions={1}, to_apply=add, channel_id=2
  ar.1 = bf16[1,1,128] all-reduce(rs.1), replica_groups={}, to_apply=add, channel_id=1, frontend_attributes={_scheduling_group_id="2"}
  ag.1 = bf16[1,8,128] all-gather(ar.1), replica_groups={}, dimensions={1}, channel_id=3, frontend_attributes={_scheduling_group_id="3"}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0, false, true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kAllReduce>,
                   /*acceptable_formatting=*/HloPredicateTrue,
                   /*reuse_pipelined_op_buffer=*/HloPredicateTrue)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  // Pipelined instructions are cleared. Cloned instructions are updated.
  for (HloInstruction* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kMultiply) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_EQ(id, 4);
    } else if (instr->opcode() == HloOpcode::kAllReduce) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_FALSE(id.has_value());
    } else if (instr->opcode() == HloOpcode::kAllGather) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_FALSE(id.has_value());
    }
  }
}

TEST_F(CollectivePipelinerTest, PipelinedSchedulingAnnotationsBackward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k), frontend_attributes={_scheduling_group_id="1"}
  a = bf16[1,2,128] add(r, r), control-predecessors={constant.2559}
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}, frontend_attributes={_scheduling_group_id="2"}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.395, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1, frontend_attributes={_scheduling_group_id="3"}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  for (HloInstruction* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kReshape) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_TRUE(!id.has_value() || id.value() == 4);
    } else if (instr->opcode() == HloOpcode::kAllGather) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_FALSE(id.has_value());
    } else if (instr->opcode() == HloOpcode::kAllReduce) {
      ASSERT_OK_AND_ASSIGN(std::optional<int64_t> id,
                           GetSchedulingAnnotationGroupId(instr));
      EXPECT_EQ(id, 5);
    }
  }
}

TEST_F(CollectivePipelinerTest,
       TransformForwardWithInconsistentSchedulingAnnotations) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  ag.1 = bf16[1,8,128] all-gather(rs.1), replica_groups={}, channel_id=2, dimensions={1}, frontend_attributes={_scheduling_group_id="123:-1"}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,8,128] parameter(0)
  cc = bf16[] constant(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto direction = collective_pipeliner_utils::PipeliningDirection::kForward;
  EXPECT_FALSE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/true, direction,
          [direction, is_all_gather = IsAllGatherExplicitPipeliningAnnotation](
              const HloInstruction* instr) {
            return is_all_gather(instr, direction);
          })
          .value());
  HloInstruction* ag = FindInstruction(module.get(), "ag.1");
  std::optional<Annotation> annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_TRUE(annotation->iteration_id);
  EXPECT_EQ(annotation->iteration_id->iteration_id, -1);

  LegalizeSchedulingAnnotations::Config config;
  config.remove_loop_iteration_annotation_only = true;
  EXPECT_TRUE(LegalizeSchedulingAnnotations(config).Run(module.get()).value());
  annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_FALSE(annotation->iteration_id);
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       TransformForwardWithConsistentSchedulingAnnotations) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(0)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  ag.1 = bf16[1,8,128] all-gather(rs.1), replica_groups={}, channel_id=2, dimensions={1}, frontend_attributes={_scheduling_group_id="123:1"}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ag.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
  }

  ENTRY entry {
  c0 = s32[] constant(-3)
  p0 = bf16[3,8,128] parameter(0)
  cc = bf16[] constant(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto direction = collective_pipeliner_utils::PipeliningDirection::kForward;
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/true, direction,
          [direction, is_all_gather = IsAllGatherExplicitPipeliningAnnotation](
              const HloInstruction* instr) {
            return is_all_gather(instr, direction);
          })
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(
                        _, op::AllGather(op::GetTupleElement(op::While())),
                        op::GetTupleElement(), op::Constant(), op::Constant()));

  HloInstruction* ag = FindInstruction(module.get(), "ag.2");
  std::optional<Annotation> annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_TRUE(annotation->iteration_id);
  EXPECT_EQ(annotation->iteration_id->iteration_id, 1);

  LegalizeSchedulingAnnotations::Config config;
  config.remove_loop_iteration_annotation_only = true;
  EXPECT_TRUE(LegalizeSchedulingAnnotations(config).Run(module.get()).value());
  annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_FALSE(annotation->iteration_id);
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       TransformBackwardWithInconsistentSchedulingAnnotations) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

while_cond {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(loop_index, c4), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,8,128] get-tuple-element(param), index=1
  slice_input = bf16[5,1,2,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  c3 = s32[] constant(3)
  three_minus_loop_index = s32[] subtract(c3, loop_index)
  dynamic_slice = bf16[1,1,2,128] dynamic-slice(slice_input, three_minus_loop_index, c0, c0, c0), dynamic_slice_sizes={1,1,2,128}
  dynamic_slice_reshape = bf16[1,2,128] reshape(dynamic_slice)
  add = bf16[1,2,128] add(dynamic_slice_reshape, dynamic_slice_reshape), control-predecessors={c3}
  all_gather = bf16[1,8,128] all-gather(add), dimensions={1}, replica_groups={}, frontend_attributes={_scheduling_group_id="123:1"}
  updated_partial_output = bf16[5,8,128] dynamic-update-slice(partial_output, all_gather, three_minus_loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(next_loop_index, updated_partial_output, slice_input), control-predecessors={add}
}

ENTRY entry {
  c1 = s32[] constant(1)
  p0 = bf16[5,8,128] parameter(0)
  p1 = bf16[5,1,2,128] parameter(1)
  tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(c1, p0, p1)
  while = (s32[], bf16[5,8,128], bf16[5,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto direction = collective_pipeliner_utils::PipeliningDirection::kBackward;
  EXPECT_FALSE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/false, direction,
          [direction, is_all_gather = IsAllGatherExplicitPipeliningAnnotation](
              const HloInstruction* instr) {
            return is_all_gather(instr, direction);
          })
          .value());

  HloInstruction* ag = FindInstruction(module.get(), "all_gather");
  std::optional<Annotation> annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_TRUE(annotation->iteration_id);
  EXPECT_EQ(annotation->iteration_id->iteration_id, 1);

  LegalizeSchedulingAnnotations::Config config;
  config.remove_loop_iteration_annotation_only = true;
  EXPECT_TRUE(LegalizeSchedulingAnnotations(config).Run(module.get()).value());
  annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_FALSE(annotation->iteration_id);
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       TransformBackwardWithConsistentSchedulingAnnotations) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

while_cond {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(loop_index, c4), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,128], bf16[5,1,2,128]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,8,128] get-tuple-element(param), index=1
  slice_input = bf16[5,1,2,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  c3 = s32[] constant(3)
  three_minus_loop_index = s32[] subtract(c3, loop_index)
  dynamic_slice = bf16[1,1,2,128] dynamic-slice(slice_input, three_minus_loop_index, c0, c0, c0), dynamic_slice_sizes={1,1,2,128}
  dynamic_slice_reshape = bf16[1,2,128] reshape(dynamic_slice)
  add = bf16[1,2,128] add(dynamic_slice_reshape, dynamic_slice_reshape), control-predecessors={c3}
  all_gather = bf16[1,8,128] all-gather(add), dimensions={1}, replica_groups={}, frontend_attributes={_scheduling_group_id="123:-1"}
  updated_partial_output = bf16[5,8,128] dynamic-update-slice(partial_output, all_gather, three_minus_loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(next_loop_index, updated_partial_output, slice_input), control-predecessors={add}
}

ENTRY entry {
  c1 = s32[] constant(1)
  p0 = bf16[5,8,128] parameter(0)
  p1 = bf16[5,1,2,128] parameter(1)
  tuple = (s32[], bf16[5,8,128], bf16[5,1,2,128]) tuple(c1, p0, p1)
  while = (s32[], bf16[5,8,128], bf16[5,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto direction = collective_pipeliner_utils::PipeliningDirection::kBackward;
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/false,
          /*process_different_sized_ops=*/false, direction,
          [direction, is_all_gather = IsAllGatherExplicitPipeliningAnnotation](
              const HloInstruction* instr) {
            return is_all_gather(instr, direction);
          })
          .value());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();

  const HloInstruction* shifted_loop_counter = root_loop->operand(4);
  EXPECT_EQ(shifted_loop_counter->opcode(), HloOpcode::kAdd);
  const HloInstruction* loop_increment = shifted_loop_counter->operand(1);
  EXPECT_EQ(loop_increment->opcode(), HloOpcode::kConstant);
  EXPECT_TRUE(loop_increment->literal().IsEqualAt({}, 1));

  HloInstruction* ag = FindInstruction(module.get(), "all_gather.2");
  std::optional<Annotation> annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_TRUE(annotation->iteration_id);
  EXPECT_EQ(annotation->iteration_id->iteration_id, -1);

  LegalizeSchedulingAnnotations::Config config;
  config.remove_loop_iteration_annotation_only = true;
  EXPECT_TRUE(LegalizeSchedulingAnnotations(config).Run(module.get()).value());
  annotation = GetSchedulingAnnotation(ag).value();
  EXPECT_TRUE(annotation);
  EXPECT_TRUE(annotation->group_id);
  EXPECT_EQ(annotation->group_id.value(), 123);
  EXPECT_FALSE(annotation->iteration_id);
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest, TransformBackwardThenForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) parameter(0)
  after-all.36 = token[] after-all()
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.k = bf16[3,1,2,128] get-tuple-element(param), index=2
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=3
  constant.2561 = s32[] constant(0)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.k = bf16[1,1,2,128] dynamic-slice(get-tuple-element.k, select.1348, constant.2561, constant.2561, constant.2561), dynamic_slice_sizes={1,1,2,128}
  r = bf16[1,2,128] reshape(dynamic-slice.k)
  a = bf16[1,2,128] add(r, r), control-predecessors={constant.2559}
  ag = bf16[1,8,128] all-gather(a), dimensions={1}, replica_groups={}
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, ag)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  %send.121 = (s32[1,8,128]{2,1,0:T(1,128)}, u32[]{:S(2)}, token[]) send(%ag, %after-all.36), channel_id=954, is_host_transfer=true, frontend_attributes={_xla_host_transfer_handler_name="xla_megascale_runtime",_xla_host_transfer_rendezvous="all-reduce.1203_954",_xla_megascale_reduce_operation="SUM",_xla_megascale_target="{1,2}x{0:127}",_xla_megascale_transfer_type="ALL_REDUCE"}, backend_config={"flag_configs":[],"scoped_memory_configs":[],"aggregated_send_recv_config":{"status":"AGGREGATE_STATUS_ISSUE"}  ,"used_scoped_memory_configs":[]}
  %send-done.121 = token[] send-done(%send.121), channel_id=954, is_host_transfer=true
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.k, get-tuple-element.5), control-predecessors={a}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  p2 = bf16[3,8,128] parameter(2)
  tuple = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) tuple(c0, p0, p1, p2)
  while = (s32[], bf16[3,8,128], bf16[3,1,2,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/false,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather)
          .value());
  XLA_VLOG_LINES(1, "After backward pipelining:");
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true, 0, false, true,
                  collective_pipeliner_utils::PipeliningDirection::kForward,
                  HloPredicateIsOp<HloOpcode::kAllReduce>,
                  /*acceptable_formatting=*/
                  [](const HloInstruction* i) { return true; },
                  /*reuse_pipelined_op_buffer=*/
                  [](const HloInstruction* i) { return false; })
                  .value());
  XLA_VLOG_LINES(1, "After forward pipelining:");
  XLA_VLOG_LINES(1, module->ToString());
  // Check that due to the two loop rotations, we end up with two send ops with
  // the same identifier (xla_host_transfer_rendezvous) in the entry
  // computation.
  auto* entry = module->entry_computation();
  auto* send1 = entry->GetInstructionWithName("send.1");
  auto* send2 = entry->GetInstructionWithName("send.2");
  EXPECT_NE(send1, nullptr);
  EXPECT_NE(send2, nullptr);
  EXPECT_EQ(
      send1->frontend_attributes().map().at("_xla_host_transfer_rendezvous"),
      "all-reduce.1203_954");
  EXPECT_EQ(
      send2->frontend_attributes().map().at("_xla_host_transfer_rendezvous"),
      "all-reduce.1203_954");
}

TEST_F(CollectivePipelinerTest, ForwardSinkConsecutiveARSink) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,4097], bf16[3,4097]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,4097], bf16[3,4097]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,4097] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,4097] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,4097] dynamic-slice(get-tuple-element.35, select.1348, constant.2561), dynamic_slice_sizes={1,4097}
  mul = bf16[1,4097] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,4097] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  ar.2 = bf16[1,4097] all-reduce(ar.1), replica_groups={}, to_apply=add, channel_id=2
  c = bf16[] custom-call(), custom_call_target="Boh"
  b = bf16[1,4097] broadcast(c), dimensions={}
  a = bf16[1,4097] add(ar.2, b)
  dynamic-update-slice.35 = bf16[3,4097] dynamic-update-slice(get-tuple-element.395, a, select.1348, constant.2561)
  ROOT tuple = (s32[], bf16[3,4097], bf16[3,4097]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35), control-predecessors={select.1348}
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,4097] parameter(0)
  tuple = (s32[], bf16[3,4097], bf16[3,4097]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,4097], bf16[3,4097]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,4097] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/false,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  EXPECT_TRUE(HloPassFix<HloDCE>(/*remove_cross_partition_collective_ops=*/true)
                  .Run(module.get())
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloComputation* comp = while_instr->while_body();
  const HloInstruction* root_loop = comp->root_instruction();
  const HloInstruction* ar_in_loop = hlo_query::FindInstruction(
      while_instr->while_body(), HloOpcode::kAllReduce);
  EXPECT_EQ(ar_in_loop, nullptr);
  EXPECT_TRUE(root_loop->HasControlDependencies());
  EXPECT_EQ(root_loop->control_predecessors().size(), 1);
  const HloInstruction* select_instr_loop =
      root_loop->control_predecessors()[0];
  EXPECT_EQ(select_instr_loop->opcode(), HloOpcode::kSelect);
}

TEST_F(CollectivePipelinerTest, PipelineSinkInstructions) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

%region_335.17058.clone {
  %Arg_0.8638 = s32[] parameter(0)
  %Arg_1.7151 = s32[] parameter(1)
  ROOT %add.137899 = s32[] add(%Arg_0.8638, %Arg_1.7151)
}


while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], token[], token[]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(8)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

%fusion_stuff {
  %stuff_param.2498 = bf16[1,128]{1,0} parameter(0)
  %all-reduce.5832 = bf16[1,128] {1,0} all-reduce(%stuff_param.2498), channel_id=3718, replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%region_335.17058.clone
  %stuff_param.2499 = token[] parameter(1)
  %constant.109206 = s32[] constant(0)
  ROOT %custom-call.45422 = token[] custom-call(%all-reduce.5832, %stuff_param.2499, %constant.109206), custom_call_target="kstuff"
}

%fusion_stuff.1 {
  %stuff_param.2498 = bf16[1,8,128]{2,1,0} parameter(0)
  %all-reduce.5832 = bf16[1,8,128] {2,1,0} all-reduce(%stuff_param.2498), channel_id=3718, replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%region_335.17058.clone
  %stuff_param.2499 = token[] parameter(1)
  %constant.109206 = s32[] constant(0)
  ROOT %custom-call.45422 = token[] custom-call(%all-reduce.5832, %stuff_param.2499, %constant.109206), custom_call_target="kstuff"
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128], token[], token[]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.7 = bf16[3,8,128] get-tuple-element(param), index=2
  get-tuple-element.6 = token[] get-tuple-element(param), index=3
  get-tuple-element.8 = token[] get-tuple-element(param), index=4
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  dynamic-slice.100 = bf16[1,8,128] dynamic-slice(get-tuple-element.7, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  rs.1 = bf16[1,1,128] reduce-scatter(mul), replica_groups={}, to_apply=add, channel_id=1, dimensions={1}
  cc0 = bf16[1,1,128] custom-call(rs.1), custom_call_target="kSinkAnchor"
  cc1 = bf16[1,1,128] custom-call(cc0), custom_call_target="kSinkThisPlease2"
  cc2 = bf16[1,8,128] custom-call(dynamic-slice.100), custom_call_target="kSinkAnchor"
  rsh = bf16[1,128] reshape(cc1)
  %fusion.1730 = token[] fusion(rsh, %get-tuple-element.6), kind=kCustom, calls=%fusion_stuff
  %fusion.1731 = token[] fusion(cc2, %get-tuple-element.6), kind=kCustom, calls=%fusion_stuff.1
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128], token[], token[]) tuple(add.230, get-tuple-element.5, get-tuple-element.7, fusion.1730, fusion.1731)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[3,8,128] parameter(1)
  cc = bf16[] constant(0)
  tok = token[] after-all()
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128], token[], token[]) tuple(c0, p0, p1, tok, tok)
  while = (s32[], bf16[3,8,128], bf16[3,8,128], token[], token[]) while(tuple), condition=while_cond, body=while_body
  gte1 = bf16[3,8,128] get-tuple-element(while), index=1
  gte2 = token[] get-tuple-element(while), index=3
  gte3 = token[] get-tuple-element(while), index=4
  ad = bf16[3,8,128] add(gte1, gte1)
  ROOT t = (bf16[3,8,128], token[], token[]) tuple(ad, gte2, gte3)
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  auto direction = collective_pipeliner_utils::PipeliningDirection::kForward;
  ASSERT_OK_AND_ASSIGN(auto changed,
                       RunOptimizer(module.get(), /*last_run=*/true, 0,
                                    /*pipeline_use_tree=*/true,
                                    /*process_different_sized_ops=*/true,
                                    direction, [](const HloInstruction* instr) {
                                      return instr->IsCustomCall("kSinkAnchor");
                                    }));
  EXPECT_TRUE(changed);
  int64_t fusion_count = 0;
  for (auto* comp : module->computations()) {
    for (auto* instr : comp->instructions()) {
      if (instr->opcode() == HloOpcode::kFusion) {
        fusion_count++;
      }
    }
  }
  EXPECT_EQ(fusion_count, 4);
}

TEST_F(CollectivePipelinerTest, HostOffloadingForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule jit_scanned

%region_0.40 (arg_tuple.13: (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000])) -> (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) {
  %arg_tuple.13 = (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) parameter(0)
  %get-tuple-element.14 = s32[] get-tuple-element(%arg_tuple.13), index=0
  %constant.19 = s32[] constant(1)
  %add.38 = s32[] add(%get-tuple-element.14, %constant.19)
  %get-tuple-element.15 = f32[1000,1000] get-tuple-element(%arg_tuple.13), index=1
  %get-tuple-element.17 = f32[10,1000,8000] get-tuple-element(%arg_tuple.13), index=3
  %constant.20 = s32[] constant(0)
  %dynamic-slice.21 = f32[1,1000,8000] dynamic-slice(%get-tuple-element.17, %get-tuple-element.14, %constant.20, %constant.20), dynamic_slice_sizes={1,1000,8000}
  %reshape.22 = f32[1000,8000] reshape(%dynamic-slice.21)
  %dot.0 = f32[1000,8000] dot(%get-tuple-element.15, %reshape.22), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %get-tuple-element.18 = f32[10,8000,1000] get-tuple-element(%arg_tuple.13), index=4
  %dynamic-slice.23 = f32[1,8000,1000] dynamic-slice(%get-tuple-element.18, %get-tuple-element.14, %constant.20, %constant.20), dynamic_slice_sizes={1,8000,1000}
  %reshape.24 = f32[8000,1000] reshape(%dynamic-slice.23)
  %dot.1 = f32[1000,1000] dot(%dot.0, %reshape.24), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %get-tuple-element.16 = f32[10,1000,1000] get-tuple-element(%arg_tuple.13), index=2
  %custom-call.2 = f32[1000,1000] custom-call(%dot.1), custom_call_target="MoveToHost"
  %reshape.36 = f32[1,1000,1000] reshape(%custom-call.2)
  %dynamic-update-slice.37 = f32[10,1000,1000] dynamic-update-slice(%get-tuple-element.16, %reshape.36, %get-tuple-element.14, %constant.20, %constant.20)
  ROOT %tuple.39 = (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) tuple(%add.38, %dot.1, %dynamic-update-slice.37, %get-tuple-element.17, %get-tuple-element.18)
}

%region_1.49 (arg_tuple.41: (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000])) -> pred[] {
  %arg_tuple.41 = (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) parameter(0)
  %get-tuple-element.42 = s32[] get-tuple-element(%arg_tuple.41), index=0
  %constant.47 = s32[] constant(10)
  ROOT %compare.48 = pred[] compare(%get-tuple-element.42, %constant.47), direction=LT
}

ENTRY %main.117 (Arg_0.1: f32[10,1000,8000], Arg_1.2: f32[10,8000,1000], Arg_2.3: f32[1000,1000]) -> (f32[10,1000,8000], f32[10,8000,1000]) {
  %constant.10 = s32[] constant(0)
  %constant.4 = f32[] constant(0)
  %Arg_2.3 = f32[1000,1000] parameter(2)
  %broadcast.12 = f32[10,1000,1000] broadcast(%constant.4), dimensions={}
  %Arg_0.1 = f32[10,1000,8000] parameter(0)
  %Arg_1.2 = f32[10,8000,1000] parameter(1)
  %tuple.50 = (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) tuple(%constant.10, %Arg_2.3, %broadcast.12, %Arg_0.1, %Arg_1.2)
  %while.51 = (s32[], f32[1000,1000], f32[10,1000,1000], f32[10,1000,8000], f32[10,8000,1000]) while(%tuple.50), condition=%region_1.49, body=%region_0.40
  %get-tuple-element.52 = f32[10,1000,8000] get-tuple-element(%while.51), index=3
  %get-tuple-element.53 = f32[10,8000,1000] get-tuple-element(%while.51), index=4
  ROOT %tuple.116 = (f32[10,1000,8000], f32[10,8000,1000]) tuple(%get-tuple-element.52, %get-tuple-element.53)
}
)";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();

  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kForward,
          /*should_process=*/
          host_offload_utils::IsMoveToHostWithDynamicUpdateSlice,
          /*acceptable_formatting=*/HloPredicateTrue,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false,
          /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
          /*unique_channel_id=*/true)
          .value());

  std::vector<HloInstruction*> while_loops;
  for (auto* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kWhile) {
      while_loops.push_back(instr);
    }
  }
  ASSERT_EQ(while_loops.size(), 1) << "Expected 1 while loop in the module";

  XLA_VLOG_LINES(1, "Transformed while body:\n" +
                        while_loops[0]->while_body()->ToString());

  ASSERT_OK_AND_ASSIGN(
      WhileLoopBackendConfig config,
      while_loops[0]->backend_config<WhileLoopBackendConfig>());
  EXPECT_EQ(config.dynamic_variables_size(), 0)
      << "CollectivePipeliner must not write dynamic_variables.";

  EXPECT_THAT(
      host_offload_utils::CollectDynamicVariableTupleIndices(while_loops[0]),
      UnorderedElementsAre(0, 5));
}

TEST_F(CollectivePipelinerTest, HostOffloadingBackward) {
  constexpr absl::string_view hlo_string = R"(
HloModule jit_scanned

%region_2.98 (arg_tuple.55: (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000])) -> (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) {
  %arg_tuple.55 = (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) parameter(0)
  %get-tuple-element.56 = s32[] get-tuple-element(%arg_tuple.55), index=0
  %constant.64 = s32[] constant(1)
  %add.96 = s32[] add(%get-tuple-element.56, %constant.64)
  %get-tuple-element.57 = f32[1000,1000] get-tuple-element(%arg_tuple.55), index=1
  %get-tuple-element.62 = f32[10,8000,1000] get-tuple-element(%arg_tuple.55), index=6
  %constant.1 = s32[] constant(9)
  %subtract = s32[] subtract(%constant.1, %get-tuple-element.56)
  %constant.63 = s32[] constant(0)
  %dynamic-slice.72 = f32[1,8000,1000] dynamic-slice(%get-tuple-element.62, %subtract, %constant.63, %constant.63), dynamic_slice_sizes={1,8000,1000}
  %reshape.73 = f32[8000,1000] reshape(%dynamic-slice.72)
  %dot.2 = f32[1000,8000] dot(%get-tuple-element.57, %reshape.73), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  %get-tuple-element.61 = f32[10,1000,8000] get-tuple-element(%arg_tuple.55), index=5
  %dynamic-slice.70 = f32[1,1000,8000] dynamic-slice(%get-tuple-element.61, %subtract, %constant.63, %constant.63), dynamic_slice_sizes={1,1000,8000}
  %reshape.71 = f32[1000,8000] reshape(%dynamic-slice.70)
  %dot.3 = f32[1000,1000] dot(%dot.2, %reshape.71), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  %get-tuple-element.58 = f32[10,1000,8000] get-tuple-element(%arg_tuple.55), index=2
  %get-tuple-element.60 = f32[10,1000,1000] get-tuple-element(%arg_tuple.55), index=4
  %dynamic-slice.68 = f32[1,1000,1000] dynamic-slice(%get-tuple-element.60, %subtract, %constant.63, %constant.63), dynamic_slice_sizes={1,1000,1000}
  %reshape.69 = f32[1000,1000] reshape(%dynamic-slice.68)
  %custom-call.3 = f32[1000,1000] custom-call(%reshape.69), custom_call_target="MoveToDevice"
  %dot.7 = f32[1000,8000] dot(%custom-call.3, %dot.2), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  %reshape.92 = f32[1,1000,8000] reshape(%dot.7)
  %dynamic-update-slice.93 = f32[10,1000,8000] dynamic-update-slice(%get-tuple-element.58, %reshape.92, %subtract, %constant.63, %constant.63)
  %get-tuple-element.59 = f32[10,8000,1000] get-tuple-element(%arg_tuple.55), index=3
  %dot.5 = f32[1000,8000] dot(%custom-call.3, %reshape.71), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %dot.8 = f32[8000,1000] dot(%dot.5, %get-tuple-element.57), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  %reshape.94 = f32[1,8000,1000] reshape(%dot.8)
  %dynamic-update-slice.95 = f32[10,8000,1000] dynamic-update-slice(%get-tuple-element.59, %reshape.94, %subtract, %constant.63, %constant.63)
  ROOT %tuple.97 = (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) tuple(%add.96, %dot.3, %dynamic-update-slice.93, %dynamic-update-slice.95, %get-tuple-element.60, /*index=5*/%get-tuple-element.61, %get-tuple-element.62)
}

%region_3.109 (arg_tuple.99: (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000])) -> pred[] {
  %arg_tuple.99 = (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) parameter(0)
  %get-tuple-element.100 = s32[] get-tuple-element(%arg_tuple.99), index=0
  %constant.107 = s32[] constant(10)
  ROOT %compare.108 = pred[] compare(%get-tuple-element.100, %constant.107), direction=LT
}

ENTRY %main.117 (Arg_0.1: f32[10,1000,8000], Arg_1.2: f32[10,8000,1000], Arg_2.3: f32[10,1000,1000]) -> (f32[10,1000,8000], f32[10,8000,1000]) {
  %constant.10 = s32[] constant(0)
  %constant.8 = f32[] constant(1)
  %broadcast.9 = f32[1000,1000] broadcast(%constant.8), dimensions={}
  %constant.4 = f32[] constant(0)
  %broadcast.7 = f32[10,1000,8000] broadcast(%constant.4), dimensions={}
  %broadcast.5 = f32[10,8000,1000] broadcast(%constant.4), dimensions={}
  %Arg_2.3 = f32[10,1000,1000] parameter(2)
  %Arg_0.1 = f32[10,1000,8000] parameter(0)
  %Arg_1.2 = f32[10,8000,1000] parameter(1)
  %tuple.110 = (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) tuple(%constant.10, %broadcast.9, %broadcast.7, %broadcast.5, %Arg_2.3, /*index=5*/%Arg_0.1, %Arg_1.2)
  %while.111 = (s32[], f32[1000,1000], f32[10,1000,8000], f32[10,8000,1000], f32[10,1000,1000], /*index=5*/f32[10,1000,8000], f32[10,8000,1000]) while(%tuple.110), condition=%region_3.109, body=%region_2.98
  %get-tuple-element.114 = f32[10,1000,8000] get-tuple-element(%while.111), index=2
  %get-tuple-element.115 = f32[10,8000,1000] get-tuple-element(%while.111), index=3
  ROOT %tuple.116 = (f32[10,1000,8000], f32[10,8000,1000]) tuple(%get-tuple-element.114, %get-tuple-element.115)
}
)";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();

  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          /*direction=*/
          collective_pipeliner_utils::PipeliningDirection::kBackward,
          /*should_process=*/
          host_offload_utils::IsMoveToDeviceWithDynamicSlice,
          /*acceptable_formatting=*/HloPredicateTrue,
          /*reuse_pipelined_op_buffer=*/HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateFalse,
          /*postprocess_backward_peeled=*/{},
          /*postprocess_backward_rotated=*/{},
          /*postprocess_backward_peeled_trailing=*/{},
          /*should_add_loop_invariant_op_in_chain=*/false,
          /*collective_size_threshold_to_delay_sinking=*/INT64_MAX,
          /*unique_channel_id=*/true)
          .value());

  std::vector<HloInstruction*> while_loops;
  for (auto* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kWhile) {
      while_loops.push_back(instr);
    }
  }
  ASSERT_EQ(while_loops.size(), 1) << "Expected 1 while loop in the module";

  XLA_VLOG_LINES(1, "Transformed while body:\n" +
                        while_loops[0]->while_body()->ToString());

  ASSERT_OK_AND_ASSIGN(
      WhileLoopBackendConfig config,
      while_loops[0]->backend_config<WhileLoopBackendConfig>());
  EXPECT_EQ(config.dynamic_variables_size(), 0)
      << "CollectivePipeliner must not write dynamic_variables.";

  EXPECT_THAT(
      host_offload_utils::CollectDynamicVariableTupleIndices(while_loops[0]),
      UnorderedElementsAre(0, 8));
}

TEST_F(CollectivePipelinerTest, ForwardSubtractIndexWithGTELeaf) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) parameter(0)

  get-tuple-element.256161 = s32[] get-tuple-element(param), index=0
  constant.43667 = s32[] constant(1)
  get-tuple-element.250973 = s32[] get-tuple-element(param), index=1
  constant.43668 = s32[] constant(13)
  constant.31596.clone.5 = s32[] constant(1)
  multiply.6379 = s32[] multiply(get-tuple-element.256161, constant.31596.clone.5)
  add.36255 = s32[] add(get-tuple-element.250973, multiply.6379)
  sub.7624 = s32[] subtract(constant.43668, add.36255)
  add = s32[] add(get-tuple-element.256161, constant.43667)
  constant.2561 = s32[] constant(0)
  get-tuple-element.395 = bf16[14,8,128] get-tuple-element(param), index=2
  get-tuple-element.5 = bf16[14,8,128] get-tuple-element(param), index=3
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, sub.7624, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[14,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, sub.7624, constant.2561, constant.2561)
  ROOT tuple = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) tuple(add, get-tuple-element.250973, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[14,8,128] parameter(0)
  tuple = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) tuple(c0, c0, p0, p0)
  while = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[14,8,128] get-tuple-element(while), index=2
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(_, op::AllReduce(), _, _, _));
  const HloInstruction* sliced = root->operand(1)->operand(0);
  EXPECT_EQ(sliced->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* index = sliced->operand(1);
  EXPECT_EQ(index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(index->tuple_index(), 4);
  const HloInstruction* while_inst = index->operand(0);
  EXPECT_EQ(while_inst->opcode(), HloOpcode::kWhile);
  const HloInstruction* while_root =
      while_inst->while_body()->root_instruction();
  EXPECT_EQ(while_root->opcode(), HloOpcode::kTuple);
  const HloInstruction* dyn_upd = while_root->operand(2);
  EXPECT_EQ(dyn_upd->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* dyn_upd2 = dyn_upd->operand(0);
  EXPECT_EQ(dyn_upd2->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* prev_ar = dyn_upd2->operand(1);
  EXPECT_EQ(prev_ar->opcode(), HloOpcode::kAllReduce);
  const HloInstruction* dyn_slice_top = prev_ar->operand(0);
  EXPECT_EQ(dyn_slice_top->opcode(), HloOpcode::kDynamicSlice);
  const HloInstruction* get_tuple_value = dyn_slice_top->operand(0);
  const HloInstruction* get_tuple_index = dyn_slice_top->operand(1);
  EXPECT_EQ(get_tuple_value->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_index->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(get_tuple_value->tuple_index(), 2);
  EXPECT_EQ(get_tuple_index->tuple_index(), 4);
}

TEST_F(CollectivePipelinerTest, ForwardSinkSubtractIndexWithGTELeaf) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(14)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) parameter(0)

  get-tuple-element.256161 = s32[] get-tuple-element(param), index=0
  constant.43667 = s32[] constant(1)
  get-tuple-element.250973 = s32[] get-tuple-element(param), index=1
  constant.43668 = s32[] constant(13)
  constant.31596.clone.5 = s32[] constant(1)
  multiply.6379 = s32[] multiply(get-tuple-element.256161, constant.31596.clone.5)
  add.36255 = s32[] add(get-tuple-element.250973, multiply.6379)
  sub.7624 = s32[] subtract(constant.43668, add.36255)
  add = s32[] add(get-tuple-element.256161, constant.43667)
  constant.2561 = s32[] constant(0)
  get-tuple-element.395 = bf16[14,8,128] get-tuple-element(param), index=2
  get-tuple-element.5 = bf16[14,8,128] get-tuple-element(param), index=3
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, sub.7624, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[14,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, sub.7624, constant.2561, constant.2561)
  ROOT tuple = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) tuple(add, get-tuple-element.250973, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[14,8,128] parameter(0)
  tuple = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) tuple(c0, c0, p0, p0)
  while = (s32[], s32[], bf16[14,8,128], bf16[14,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[14,8,128] get-tuple-element(while), index=2
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::GetTupleElement(
                        op::Tuple(_, _, op::Reshape(op::AllReduce()), _)));
  const HloInstruction* sunk_all_reduce =
      root->operand(0)->operand(2)->operand(0);
  EXPECT_EQ(sunk_all_reduce->opcode(), HloOpcode::kAllReduce);
  EXPECT_THAT(sunk_all_reduce, op::AllReduce(op::GetTupleElement(op::While())));
  const HloInstruction* while_inst = sunk_all_reduce->operand(0)->operand(0);
  EXPECT_EQ(while_inst->opcode(), HloOpcode::kWhile);
  const HloInstruction* while_root =
      while_inst->while_body()->root_instruction();
  EXPECT_THAT(while_root, op::Tuple(_, _, _, _, op::DynamicUpdateSlice()));
  const HloInstruction* dyn_upd = while_root->operand(4);
  EXPECT_THAT(dyn_upd, op::DynamicUpdateSlice(_, op::Reshape(op::Multiply()), _,
                                              _, _, _));
}

TEST_F(CollectivePipelinerTest, ForwardSinkCollectiveNotMarkedLoopInvariant) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  c = bf16[] custom-call(), custom_call_target="Boh"
  b = bf16[1,8,128] broadcast(c), dimensions={}
  ar.1 = bf16[1,8,128] all-reduce(b), replica_groups={}, to_apply=add, channel_id=1
  neg = bf16[1,8,128] negate(ar.1)
  ar.2 = bf16[1,8,128] all-reduce(neg), replica_groups={}, to_apply=add, channel_id=2
  mul2 = bf16[1,8,128] multiply(ar.2, mul)
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, mul2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  config_.set_use_spmd_partitioning(true);
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
}

TEST_F(CollectivePipelinerTest,
       LoopVariantAppearingInRootTupleMultipleTimesForwardPipeline) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

to_apply0 {
  Arg_0.732 = bf16[] parameter(0)
  Arg_1.733 = bf16[] parameter(1)
  ROOT add.734 = bf16[] add(Arg_0.732, Arg_1.733)
}

body {
  p2 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}, s32[], s32[]) parameter(0)
  gte2 = bf16[3,4096,4096]{2,1,0} get-tuple-element(p2), index=1
  gte3 = bf16[10,512,3,4096]{3,2,1,0} get-tuple-element(p2), index=2
  c2 = s32[] constant(9)
  gte4 = s32[] get-tuple-element(p2), index=0
  sub0 = s32[] subtract(c2, gte4)
  c3 = s32[] constant(0)
  comp1 = pred[] compare(sub0, c3), direction=LT
  c4 = s32[] constant(19)
  sub2 = s32[] subtract(c4, gte4)
  sel0 = s32[] select(comp1, sub2, sub0)

  rsp0 = bf16[3,4096,4096]{2,1,0} reshape(gte2)
  rs0 = bf16[3,4096,512]{2,1,0} reduce-scatter(rsp0), channel_id=75, replica_groups={{0,1,2,3}}, dimensions={2}, to_apply=to_apply0
  tran0 = bf16[512,3,4096]{0,2,1} transpose(rs0), dimensions={2,0,1}
  rsp1 = bf16[1,512,3,4096]{3,2,1,0} reshape(tran0)
  dus0 = bf16[10,512,3,4096]{3,2,1,0} dynamic-update-slice(gte3, rsp1, sel0, c3, c3, /*index=5*/c3)
  c5 = s32[] constant(1)
  c6 = s32[] constant(2)
  add0 = s32[] add(gte4, c5)
  add1 = s32[] add(gte4, c6)
  ROOT t1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}, s32[], s32[]) tuple(add0, rsp0, dus0, add1, add1)
} // body

condition {
  cond_p1 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}, s32[], s32[]) parameter(0)
  gte1 = s32[] get-tuple-element(cond_p1), index=0
  c1 = s32[] constant(9)
  ROOT comp0 = pred[] compare(gte1, c1), direction=LT
}

ENTRY main.3813_spmd {
  p0 = bf16[3,4096,4096]{2,1,0} parameter(0)
  p1 = bf16[10,512,3,4096]{3,2,1,0} parameter(1)
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)

  t0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}, s32[], s32[]) tuple(c0, p0, p1, c1, c1)
  w0 = (s32[], bf16[3,4096,4096]{2,1,0}, bf16[10,512,3,4096]{3,2,1,0}, s32[], s32[]) while(t0), condition=condition, body=body
  ROOT gte0 = bf16[3,4096,4096]{2,1,0} get-tuple-element(w0), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(module.get(), /*last_run=*/true, 0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kReduceScatter>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision*/ true);
  ASSERT_IS_OK(verifier.Run(module.get()).status());
  // Check that the new tuple feeding into the while loop has both index 3 and
  // 4 updated to the add instruction correctly.
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  const HloInstruction* tuple_instr = while_instr->operand(0);
  ASSERT_EQ(tuple_instr->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(tuple_instr->operand(3)->opcode(), HloOpcode::kAdd);
  ASSERT_EQ(tuple_instr->operand(4)->opcode(), HloOpcode::kAdd);
}

TEST_F(CollectivePipelinerTest,
       OverlapAllGatherWithInnerWhileThroughInductionProjection) {
  // This HLO constructs an outer while loop containing an inner while loop.
  // The all-gather depends on the scalar index returned by the inner loop.
  // We want to verify that the dependency on the inner kWhile is broken
  // by projecting the induction variable math forward.
  constexpr absl::string_view hlo_string = R"(
HloModule module

inner_cond {
  p = (s32[], f32[1024], f32[1024]) parameter(0)
  k = s32[] get-tuple-element(p), index=0
  c10 = s32[] constant(10)
  ROOT cmp = pred[] compare(k, c10), direction=LT
}

inner_body {
  p = (s32[], f32[1024], f32[1024]) parameter(0)
  k = s32[] get-tuple-element(p), index=0
  d = f32[1024] get-tuple-element(p), index=1
  accum = f32[1024] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  k_next = s32[] add(k, c1)
  accum_next = f32[1024] add(accum, d)
  ROOT res = (s32[], f32[1024], f32[1024]) tuple(k_next, d, accum_next)
}

while_cond {
  p = (s32[], f32[1024], s32[], f32[1024], f32[1024]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c5 = s32[] constant(5)
  ROOT cmp = pred[] compare(i, c5), direction=LT
}

while_body {
  p = (s32[], f32[1024], s32[], f32[1024], f32[1024]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  data = f32[1024] get-tuple-element(p), index=1
  j = s32[] get-tuple-element(p), index=2
  ag_carried = f32[1024] get-tuple-element(p), index=3
  accum_in = f32[1024] get-tuple-element(p), index=4

  ag_input = f32[256] dynamic-slice(data, j), dynamic_slice_sizes={256}
  ag = f32[1024] all-gather(ag_input), dimensions={0}, replica_groups={{0,1,2,3}}

  inner_init = (s32[], f32[1024], f32[1024]) tuple(j, ag_carried, accum_in)
  inner_while = (s32[], f32[1024], f32[1024]) while(inner_init), condition=inner_cond, body=inner_body
  j_next = s32[] get-tuple-element(inner_while), index=0
  accum_out = f32[1024] get-tuple-element(inner_while), index=2

  i_next = s32[] add(i, s32[] constant(1))
  ROOT res = (s32[], f32[1024], s32[], f32[1024], f32[1024]) tuple(i_next, data, j_next, ag, accum_out)
}

ENTRY entry {
  p0 = f32[1024] parameter(0)
  c0 = s32[] constant(0)
  zeros = f32[1024] broadcast(f32[] constant(0.0)), dimensions={}
  init = (s32[], f32[1024], s32[], f32[1024], f32[1024]) tuple(c0, p0, c0, zeros, zeros)
  ROOT main_while = (s32[], f32[1024], s32[], f32[1024], f32[1024]) while(init), condition=while_cond, body=while_body
}
)";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true, 0, /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kBackward,
          IsAllGather, HloPredicateTrue, HloPredicateTrue,
          /*should_allow_loop_variant_parameter_in_chain=*/HloPredicateTrue)
          .value());
  XLA_VLOG_LINES(1, module->ToString());
  for (HloComputation* computation : module->MakeComputationPostOrder()) {
    if (computation->IsEntryComputation()) {
      continue;
    }
    HloInstruction* ag_instr = nullptr;
    HloInstruction* while_instr = nullptr;
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kAllGather) {
        ag_instr = instruction;
      }
      if (instruction->opcode() == HloOpcode::kWhile) {
        while_instr = instruction;
      }
    }
    if (ag_instr == nullptr || while_instr == nullptr) {
      continue;
    }
    auto reachability_map = HloReachabilityMap::Build(computation);
    EXPECT_FALSE(reachability_map->IsReachable(while_instr, ag_instr));
    EXPECT_FALSE(reachability_map->IsReachable(ag_instr, while_instr));
  }
}

TEST_F(CollectivePipelinerTest, ForwardSinkWithNegatedConstantIndex) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

  add {
    lhs = bf16[] parameter(0)
    rhs = bf16[] parameter(1)
    ROOT add = bf16[] add(lhs, rhs)
  }

  while_cond {
    param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
    gte = s32[] get-tuple-element(param), index=0
    constant.1 = s32[] constant(3)
    ROOT cmp = pred[] compare(gte, constant.1), direction=LT
  }

  while_body {
    param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
    i = s32[] get-tuple-element(param), index=0
    buffer = bf16[3,8,128] get-tuple-element(param), index=1
    input_data = bf16[3,8,128] get-tuple-element(param), index=2
    c1 = s32[] constant(1)
    i_next = s32[] add(i, c1)
    c3 = s32[] constant(3)
    sub = s32[] subtract(c3, i)
    neg = s32[] negate(c1)
    idx = s32[] add(sub, neg)
    c0 = s32[] constant(0)
    ds = bf16[1,8,128] dynamic-slice(input_data, idx, c0, c0), dynamic_slice_sizes={1,8,128}
    mul = bf16[1,8,128] multiply(ds, ds)
    ar = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
    dus = bf16[3,8,128] dynamic-update-slice(buffer, ar, idx, c0, c0)
    ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(i_next, dus, input_data)
  }

  ENTRY entry {
    c0 = s32[] constant(0)
    p0 = bf16[3,8,128] parameter(0)
    tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
    while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
    ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
  }
  )";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  EXPECT_TRUE(HloPassFix<HloDCE>(/*remove_cross_partition_collective_ops=*/true)
                  .Run(module.get())
                  .value());

  XLA_VLOG_LINES(1, module->ToString());

  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_instr, nullptr);

  // Verify the all-reduce was successfully removed from the loop body
  EXPECT_TRUE(absl::c_none_of(while_instr->while_body()->instructions(),
                              [](const HloInstruction* instr) {
                                return instr->opcode() == HloOpcode::kAllReduce;
                              }));

  // Verify the all-reduce was successfully sunk outside the loop
  const HloInstruction* sunk_all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(sunk_all_reduce, nullptr);
  EXPECT_EQ(sunk_all_reduce->parent(), module->entry_computation());
}

TEST_F(CollectivePipelinerTest, ForwardSinkWithClonedInvariantParameters) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  add_comp {
    lhs = bf16[] parameter(0)
    rhs = bf16[] parameter(1)
    ROOT add = bf16[] add(lhs, rhs)
  }

  while_cond {
    param = (s32[], bf16[10,128], bf16[10,128], s32[]) parameter(0)
    i = s32[] get-tuple-element(param), index=0
    c10 = s32[] constant(10)
    ROOT cmp = pred[] compare(i, c10), direction=LT
  }

  while_body {
    param = (s32[], bf16[10,128], bf16[10,128], s32[]) parameter(0)
    i = s32[] get-tuple-element(param), index=0
    buffer = bf16[10,128] get-tuple-element(param), index=1
    input_data = bf16[10,128] get-tuple-element(param), index=2
    // The ".in" clone used for math
    offset.in = s32[] get-tuple-element(param), index=3
    // The ".through" clone passed directly to the ROOT
    offset.through = s32[] get-tuple-element(param), index=3
    idx = s32[] add(i, offset.in)
    c0 = s32[] constant(0)
    ds = bf16[1,128] dynamic-slice(input_data, idx, c0), dynamic_slice_sizes={1,128}
    mul = bf16[1,128] multiply(ds, ds)
    ar = bf16[1,128] all-reduce(mul), replica_groups={}, to_apply=add_comp, channel_id=1
    dus = bf16[10,128] dynamic-update-slice(buffer, ar, idx, c0)
    c1 = s32[] constant(1)
    i_next = s32[] add(i, c1)
    ROOT tuple = (s32[], bf16[10,128], bf16[10,128], s32[]) tuple(i_next, dus, input_data, offset.through)
  }

  ENTRY entry {
    c0 = s32[] constant(0)
    c_offset = s32[] constant(5)
    p0 = bf16[10,128] parameter(0)
    tuple = (s32[], bf16[10,128], bf16[10,128], s32[]) tuple(c0, p0, p0, c_offset)
    while = (s32[], bf16[10,128], bf16[10,128], s32[]) while(tuple), condition=while_cond, body=while_body
    ROOT gte1 = bf16[10,128] get-tuple-element(while), index=1
  }
  )";

  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());

  EXPECT_TRUE(HloPassFix<HloDCE>(/*remove_cross_partition_collective_ops=*/true)
                  .Run(module.get())
                  .value());

  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_instr, nullptr);

  // Verify the all-reduce was removed from the loop body
  EXPECT_TRUE(absl::c_none_of(while_instr->while_body()->instructions(),
                              [](const HloInstruction* instr) {
                                return instr->opcode() == HloOpcode::kAllReduce;
                              }));

  // Verify the all-reduce was successfully sunk out to the ENTRY computation
  const HloInstruction* sunk_all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  ASSERT_NE(sunk_all_reduce, nullptr);
  EXPECT_EQ(sunk_all_reduce->parent(), module->entry_computation());
}

TEST_F(CollectivePipelinerTest, ForwardSinkWithIntermediateDUS) {
  // Tests sinking an all-reduce whose output flows through an intermediate
  // dynamic-update-slice (inserting at dim 1) before reaching the final DUS
  // (inserting at dim 0). The intermediate DUS should be converted to a
  // scatter when the batch dimension is added.
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

while_cond {
  param = (s32[], f32[3,1,4], f32[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], f32[3,1,4], f32[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = f32[3,1,4] get-tuple-element(param), index=1
  get-tuple-element.35 = f32[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = f32[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = f32[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = f32[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  constant.zero = f32[] constant(0)
  reduce.1 = f32[] reduce(ar.1, constant.zero), dimensions={0,1,2}, to_apply=add
  // Reshape scalar to [1,1] for insertion into the [1,4] buffer
  reshape.1 = f32[1,1] reshape(reduce.1)
  // Intermediate DUS: insert [1,1] into a zero-init'd [1,4] buffer at dim 1
  inner-base-scalar = f32[] constant(0)
  inner-base = f32[1,4] broadcast(inner-base-scalar), dimensions={}
  inner-dus = f32[1,4] dynamic-update-slice(inner-base, reshape.1, constant.2561, select.1348)
  // Final DUS: insert [1,4] into [3,1,4] at dim 0 (the pipeline dim)
  reshape.2 = f32[1,1,4] reshape(inner-dus)
  dynamic-update-slice.35 = f32[3,1,4] dynamic-update-slice(get-tuple-element.395, reshape.2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], f32[3,1,4], f32[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[3,1,4] parameter(0)
  p1 = f32[3,8,128] parameter(1)
  tuple = (s32[], f32[3,1,4], f32[3,8,128]) tuple(c0, p0, p1)
  while = (s32[], f32[3,1,4], f32[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = f32[3,1,4] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());

  // Verify the all-reduce was sunk outside the loop
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_instr, nullptr);
  // There should be an all-reduce in the entry computation (the sunk one).
  bool found_sunk_all_reduce = false;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kAllReduce) {
      found_sunk_all_reduce = true;
      break;
    }
  }
  EXPECT_TRUE(found_sunk_all_reduce);

  // Verify a scatter was created (from the intermediate DUS conversion)
  // in the entry computation.
  const HloInstruction* scatter =
      FindInstruction(module.get(), HloOpcode::kScatter);
  ASSERT_NE(scatter, nullptr);
  EXPECT_EQ(scatter->parent(), module->entry_computation());
}

TEST_F(CollectivePipelinerTest, ForwardSinkWithIntermediateDUS2D) {
  // Tests sinking with 2D inner DUS buffers: the all-reduce output is reduced
  // to f32[4], reshaped to f32[4,1], and inserted via DUS into a 2D f32[4,8]
  // buffer at a dynamic column position (dim 1). The result is then reshaped
  // and inserted into the pipeline accumulation buffer via the final DUS at
  // dim 0.
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

while_cond {
  param = (s32[], f32[3,4,8], f32[3,4,32]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], f32[3,4,8], f32[3,4,32]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = f32[3,4,8] get-tuple-element(param), index=1
  get-tuple-element.35 = f32[3,4,32] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = f32[1,4,32] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,4,32}
  mul = f32[1,4,32] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = f32[1,4,32] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  // Reduce [1,4,32] -> [4] by summing over dims 0 and 2
  constant.zero = f32[] constant(0)
  reduce.1 = f32[4] reduce(ar.1, constant.zero), dimensions={0,2}, to_apply=add
  // Reshape [4] -> [4,1] for 2D DUS update
  reshape.1 = f32[4,1] reshape(reduce.1)
  // Intermediate DUS: insert [4,1] into a zero-init'd [4,8] buffer at dim 1
  inner-base-scalar = f32[] constant(0)
  inner-base = f32[4,8] broadcast(inner-base-scalar), dimensions={}
  inner-dus = f32[4,8] dynamic-update-slice(inner-base, reshape.1, constant.2561, select.1348)
  // Final DUS: reshape [4,8] -> [1,4,8] and insert into [3,4,8] at dim 0
  reshape.2 = f32[1,4,8] reshape(inner-dus)
  dynamic-update-slice.35 = f32[3,4,8] dynamic-update-slice(get-tuple-element.395, reshape.2, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], f32[3,4,8], f32[3,4,32]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[3,4,8] parameter(0)
  p1 = f32[3,4,32] parameter(1)
  tuple = (s32[], f32[3,4,8], f32[3,4,32]) tuple(c0, p0, p1)
  while = (s32[], f32[3,4,8], f32[3,4,32]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = f32[3,4,8] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(
      RunOptimizer(
          module.get(), /*last_run=*/true,
          /*level_to_operate_on=*/0,
          /*pipeline_use_tree=*/true,
          /*process_different_sized_ops=*/true,
          collective_pipeliner_utils::PipeliningDirection::kForwardSink,
          /*should_process=*/HloPredicateIsOp<HloOpcode::kAllReduce>,
          /*acceptable_formatting=*/HloPredicateIsNotOp<HloOpcode::kAllReduce>)
          .value());
  XLA_VLOG_LINES(1, module->ToString());

  // Verify the all-reduce was sunk outside the loop
  const HloInstruction* while_instr =
      FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_instr, nullptr);
  bool found_sunk_all_reduce = false;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kAllReduce) {
      found_sunk_all_reduce = true;
      break;
    }
  }
  EXPECT_TRUE(found_sunk_all_reduce);

  // Verify a scatter was created (from the 2D intermediate DUS conversion)
  // in the entry computation.
  const HloInstruction* scatter =
      FindInstruction(module.get(), HloOpcode::kScatter);
  ASSERT_NE(scatter, nullptr);
  EXPECT_EQ(scatter->parent(), module->entry_computation());
}

TEST_F(CollectivePipelinerTest, ForwardSinkWithOptBarrier) {
  // Tests that forward sinking works when the DUS base operand is wrapped
  // by an optimization barrier: param -> GTE -> opt-barrier(array) -> DUS.
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  // Optimization barrier on the DUS base (array value, not tuple).
  opt-barrier = bf16[3,8,128] opt-barrier(get-tuple-element.395)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(opt-barrier, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());

  // Verify the all-reduce was sunk outside the loop
  bool found_sunk_all_reduce = false;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kAllReduce) {
      found_sunk_all_reduce = true;
      break;
    }
  }
  EXPECT_TRUE(found_sunk_all_reduce);
}

TEST_F(CollectivePipelinerTest, ForwardWithOptBarrier) {
  // Tests kForward pipelining when the DUS base operand is wrapped by an
  // optimization barrier: param -> GTE -> opt-barrier(array) -> DUS.
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  // Optimization barrier on the DUS base (array value).
  opt-barrier = bf16[3,8,128] opt-barrier(get-tuple-element.395)
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(opt-barrier, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(module.get(), /*last_run=*/true).value());
  XLA_VLOG_LINES(1, module->ToString());
  // In kForward mode the all-reduce is peeled and the output is a DUS.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::DynamicUpdateSlice(_, op::AllReduce(), _, _, _));
}
TEST_F(CollectivePipelinerTest, ForwardSinkLayoutConstraintAsFormattingOp) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.35 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.35, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  layout_constraint = bf16[1,8,128]{2,1,0} custom-call(ar.1), custom_call_target="LayoutConstraint", operand_layout_constraints={bf16[1,8,128]{0,1,2}}
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, layout_constraint, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.35)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  EXPECT_TRUE(RunOptimizer(
                  module.get(), /*last_run=*/true,
                  /*level_to_operate_on=*/0,
                  /*pipeline_use_tree=*/true,
                  /*process_different_sized_ops=*/true,
                  collective_pipeliner_utils::PipeliningDirection::kForwardSink)
                  .value());
  // Let's find the LayoutConstraint custom call.
  const HloInstruction* custom_call =
      FindInstruction(module.get(), HloOpcode::kCustomCall);
  ASSERT_NE(custom_call, nullptr);
  EXPECT_EQ(custom_call->custom_call_target(), "LayoutConstraint");
  const auto* custom_call_instr = Cast<HloCustomCallInstruction>(custom_call);
  ASSERT_EQ(custom_call_instr->operand_shapes_with_layout().size(), 1);
  const Shape& constraint_shape =
      custom_call_instr->operand_shapes_with_layout()[0];
  EXPECT_EQ(constraint_shape.dimensions(0), 3);
  EXPECT_EQ(constraint_shape.dimensions(1), 1);
  EXPECT_EQ(constraint_shape.dimensions(2), 8);
  EXPECT_EQ(constraint_shape.dimensions(3), 128);
  EXPECT_EQ(constraint_shape.layout().minor_to_major(0), 1);
  EXPECT_EQ(constraint_shape.layout().minor_to_major(1), 2);
  EXPECT_EQ(constraint_shape.layout().minor_to_major(2), 3);
  EXPECT_EQ(constraint_shape.layout().minor_to_major(3), 0);
}

TEST_F(CollectivePipelinerTest, PipelineableFrontendAttributePredicate) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[1] parameter(0)
  ag_one = f32[2] all-gather(p0), dimensions={0}, replica_groups={{0,1}},
    frontend_attributes={is_pipelineable="1"}
  ag_true = f32[2] all-gather(p0), dimensions={0}, replica_groups={{0,1}},
    frontend_attributes={is_pipelineable="true"}
  ag_false = f32[2] all-gather(p0), dimensions={0}, replica_groups={{0,1}},
    frontend_attributes={is_pipelineable="false"}
  ag_invalid = f32[2] all-gather(p0), dimensions={0}, replica_groups={{0,1}},
    frontend_attributes={is_pipelineable="invalid"}
  ag_unmarked = f32[2] all-gather(p0), dimensions={0},
    replica_groups={{0,1}}
  annotated_add = f32[1] add(p0, p0),
    frontend_attributes={is_pipelineable="1"}
  ROOT tuple = (f32[2], f32[2], f32[2], f32[2], f32[2], f32[1])
    tuple(ag_one, ag_true, ag_false, ag_invalid, ag_unmarked, annotated_add)
}
)";
  auto module = ParseAndReturnUnverifiedModule(hlo_string, config_).value();
  HloPredicate predicate =
      HloPredicateIsPipelineableOp<HloOpcode::kAllGather>();

  HloInstruction* ag_one = FindInstruction(module.get(), "ag_one");
  HloInstruction* ag_true = FindInstruction(module.get(), "ag_true");
  HloInstruction* ag_false = FindInstruction(module.get(), "ag_false");
  HloInstruction* ag_invalid = FindInstruction(module.get(), "ag_invalid");
  HloInstruction* ag_unmarked = FindInstruction(module.get(), "ag_unmarked");
  HloInstruction* annotated_add =
      FindInstruction(module.get(), "annotated_add");
  ASSERT_NE(ag_one, nullptr);
  ASSERT_NE(ag_true, nullptr);
  ASSERT_NE(ag_false, nullptr);
  ASSERT_NE(ag_invalid, nullptr);
  ASSERT_NE(ag_unmarked, nullptr);
  ASSERT_NE(annotated_add, nullptr);
  EXPECT_TRUE(predicate(ag_one));
  EXPECT_TRUE(predicate(ag_true));
  EXPECT_FALSE(predicate(ag_false));
  EXPECT_FALSE(predicate(ag_invalid));
  EXPECT_FALSE(predicate(ag_unmarked));
  EXPECT_FALSE(predicate(annotated_add));
}

TEST_F(CollectivePipelinerTest,
       NonFlatSupport_HoistedCallCreatesSharedCalledComputation) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

foo {
  param = bf16[1,8,128] parameter(0)
  ROOT mul = bf16[1,8,128] multiply(param, param)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

// CHECK-LABEL: %while_body
// CHECK: %[[CALL_INLOOP:.+]] = {{.*}} call({{.*}}), to_apply=%foo
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  call.1 = bf16[1,8,128] call(dynamic-slice.99), to_apply=foo
  ar.1 = bf16[1,8,128] all-reduce(call.1), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

// CHECK-LABEL: ENTRY %entry
// CHECK: %[[CALL_PROLOGUE:.+]] = {{.*}} call({{.*}}), to_apply=%foo
// CHECK: %[[WHILE:.+]] = {{.*}} while({{.*}}), condition=%while_cond{{.*}}, body=%while_body{{.*}}
// CHECK: %[[EPILOGUE_AR:.+]] = {{.*}} all-reduce({{.*}})
// CHECK: ROOT {{.*}} = {{.*}} dynamic-update-slice({{.*}}, %[[EPILOGUE_AR]], {{.*}})
// CHECK-NOT: call({{.*}}), to_apply=%foo
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunOptimizer(module.get(), /*last_run=*/true));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CollectivePipelinerTest,
       NonFlatSupport_AlreadyNonFlatCallGraphGetsMoreSharedCallers) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

foo {
  param = bf16[1,8,128] parameter(0)
  ROOT mul = bf16[1,8,128] multiply(param, param)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

// CHECK-LABEL: %while_body
// CHECK: %[[CALL_INLOOP:.+]] = {{.*}} call({{.*}}), to_apply=%foo
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  call.1 = bf16[1,8,128] call(dynamic-slice.99), to_apply=foo
  ar.1 = bf16[1,8,128] all-reduce(call.1), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

// CHECK-LABEL: ENTRY %entry
// CHECK: %[[CALL_PROLOGUE:.+]] = {{.*}} call({{.*}}), to_apply=%foo
// CHECK: %[[WHILE:.+]] = {{.*}} while({{.*}}), condition=%while_cond{{.*}}, body=%while_body{{.*}}
// CHECK: %[[EPILOGUE_AR:.+]] = {{.*}} all-reduce({{.*}})
// CHECK: %[[DUS:.+]] = {{.*}} dynamic-update-slice({{.*}}, %[[EPILOGUE_AR]], {{.*}})
// CHECK: %[[CALL_ENTRY:.+]] = {{.*}} call({{.*}}), to_apply=%foo
// CHECK: ROOT {{.*}} = {{.*}} tuple(%[[DUS]], %[[CALL_ENTRY]])
// CHECK-NOT: call({{.*}}), to_apply=%foo
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  slice_entry = bf16[1,8,128] slice(p0), slice={[0:1], [0:8], [0:128]}
  call_entry = bf16[1,8,128] call(slice_entry), to_apply=foo
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  gte1 = bf16[3,8,128] get-tuple-element(while), index=1
  ROOT root_tuple = (bf16[3,8,128], bf16[1,8,128]) tuple(gte1, call_entry)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunOptimizer(module.get(), /*last_run=*/true));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CollectivePipelinerTest,
       NonFlatSupport_TranslationIsolatedWithinRegularCallComputation) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

// CHECK-LABEL: %while_wrapper_comp
// CHECK: %[[WHILE:.+]] = {{.*}} while({{.*}})
// CHECK: %[[EPILOGUE_AR:.+]] = {{.*}} all-reduce({{.*}})
// CHECK: ROOT {{.*}} = {{.*}} dynamic-update-slice({{.*}}, %[[EPILOGUE_AR]], {{.*}})
while_wrapper_comp {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}

// CHECK-LABEL: ENTRY %entry
// CHECK: ROOT {{.*}} = {{.*}} call({{.*}}), to_apply=%while_wrapper_comp
// CHECK-NOT: while
// CHECK-NOT: all-reduce
ENTRY entry {
  p0 = bf16[3,8,128] parameter(0)
  ROOT call = bf16[3,8,128] call(p0), to_apply=while_wrapper_comp
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunOptimizer(module.get(), /*last_run=*/true));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CollectivePipelinerTest,
       NonFlatSupport_TracingForCollectiveSubcomputationDoesNotAllowCalls) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

id_comp {
  param = bf16[1,8,128] parameter(0)
  ROOT id = bf16[1,8,128] copy(param)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

// CHECK-LABEL: %while_body
// CHECK: %[[AR:.+]] = {{.*}} all-reduce({{.*}})
// CHECK: %[[CALL:.+]] = {{.*}} call(%[[AR]]), to_apply=%id_comp
// CHECK: %[[DUS:.+]] = {{.*}} dynamic-update-slice({{.*}}, %[[CALL]], {{.*}})
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  mul = bf16[1,8,128] multiply(dynamic-slice.99, dynamic-slice.99)
  ar.1 = bf16[1,8,128] all-reduce(mul), replica_groups={}, to_apply=add, channel_id=1
  call_after_ar = bf16[1,8,128] call(ar.1), to_apply=id_comp
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, call_after_ar, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

// CHECK-LABEL: ENTRY %entry
// CHECK: ROOT {{.*}} = {{.*}} get-tuple-element({{.*}})
// CHECK-NOT: all-reduce
// CHECK-NOT: call({{.*}}), to_apply=%id_comp
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunOptimizer(module.get(), /*last_run=*/true));
  EXPECT_FALSE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CollectivePipelinerTest,
       NonFlatSupport_SharedCallAcrossWhileBodiesOneHoistedOneNot) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

foo {
  param = bf16[1,8,128] parameter(0)
  ROOT mul = bf16[1,8,128] multiply(param, param)
}

while_cond {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

// CHECK-LABEL: %while_body_2
// CHECK: %[[INLOOP_CALL2:.+]] = {{.*}} call({{.*}}), to_apply=%foo
// CHECK-LABEL: %while_body
// CHECK: %[[INLOOP_CALL1:.+]] = {{.*}} call({{.*}}), to_apply=%foo
while_body {
  param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
  get-tuple-element.394 = s32[] get-tuple-element(param), index=0
  get-tuple-element.395 = bf16[3,8,128] get-tuple-element(param), index=1
  get-tuple-element.5 = bf16[3,8,128] get-tuple-element(param), index=2
  constant.2557 = s32[] constant(1)
  add.230 = s32[] add(get-tuple-element.394, constant.2557)
  constant.2559 = s32[] constant(3)
  subtract.139 = s32[] subtract(constant.2559, get-tuple-element.394)
  constant.2560 = s32[] constant(-1)
  add.231 = s32[] add(subtract.139, constant.2560)
  constant.2561 = s32[] constant(0)
  compare.747 = pred[] compare(add.231, constant.2561), direction=LT
  constant.2562 = s32[] constant(2)
  add.232 = s32[] add(subtract.139, constant.2562)
  select.1348 = s32[] select(compare.747, add.232, add.231)
  dynamic-slice.99 = bf16[1,8,128] dynamic-slice(get-tuple-element.5, select.1348, constant.2561, constant.2561), dynamic_slice_sizes={1,8,128}
  call.1 = bf16[1,8,128] call(dynamic-slice.99), to_apply=foo
  ar.1 = bf16[1,8,128] all-reduce(call.1), replica_groups={}, to_apply=add, channel_id=1
  dynamic-update-slice.35 = bf16[3,8,128] dynamic-update-slice(get-tuple-element.395, ar.1, select.1348, constant.2561, constant.2561)
  ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(add.230, dynamic-update-slice.35, get-tuple-element.5)
}

while_cond_2 {
  param = (s32[], bf16[1,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(3)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body_2 {
  param = (s32[], bf16[1,8,128]) parameter(0)
  gte.0 = s32[] get-tuple-element(param), index=0
  gte.1 = bf16[1,8,128] get-tuple-element(param), index=1
  c.1 = s32[] constant(1)
  add.0 = s32[] add(gte.0, c.1)
  call.2 = bf16[1,8,128] call(gte.1), to_apply=foo
  ROOT tuple = (s32[], bf16[1,8,128]) tuple(add.0, call.2)
}

// CHECK-LABEL: ENTRY %entry
// CHECK: %[[PROLOGUE_CALL:.+]] = {{.*}} call({{.*}}), to_apply=%foo
// CHECK: %[[WHILE_1:.+]] = {{.*}} while({{.*}}), condition=%while_cond{{.*}}, body=%while_body{{.*}}
// CHECK: %[[EPILOGUE_AR:.+]] = {{.*}} all-reduce({{.*}})
// CHECK-NOT: call({{.*}}), to_apply=%foo
// CHECK: %[[WHILE_2:.+]] = {{.*}} while({{.*}}), condition=%while_cond_2, body=%while_body_2
// CHECK-NOT: call({{.*}}), to_apply=%foo
ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[3,8,128] parameter(0)
  p1 = bf16[1,8,128] parameter(1)
  tuple_1 = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
  while_1 = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple_1), condition=while_cond, body=while_body
  tuple_2 = (s32[], bf16[1,8,128]) tuple(c0, p1)
  while_2 = (s32[], bf16[1,8,128]) while(tuple_2), condition=while_cond_2, body=while_body_2
  gte_1 = bf16[3,8,128] get-tuple-element(while_1), index=1
  gte_2 = bf16[1,8,128] get-tuple-element(while_2), index=1
  ROOT root_tuple = (bf16[3,8,128], bf16[1,8,128]) tuple(gte_1, gte_2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunOptimizer(module.get(), /*last_run=*/true));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CollectivePipelinerTest, ClonedConditionalHasUniqueBranchesForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT sum = bf16[] add(lhs, rhs)
}

inner_true {
  p = bf16[1,8,128] parameter(0)
  ROOT out = bf16[1,8,128] add(p, p)
}

inner_false {
  p = bf16[1,8,128] parameter(0)
  ROOT out = bf16[1,8,128] negate(p)
}

inner_cond {
  param = (s32[], bf16[1,8,128]) parameter(0)
  j = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(2)
  ROOT cmp = pred[] compare(j, limit), direction=LT
}

inner_body {
  param = (s32[], bf16[1,8,128]) parameter(0)
  j = s32[] get-tuple-element(param), index=0
  acc = bf16[1,8,128] get-tuple-element(param), index=1
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  j_next = s32[] add(j, c1)
  parity = s32[] and(j, c1)
  is_even = pred[] compare(parity, c0), direction=EQ
  next_acc = bf16[1,8,128] conditional(is_even, acc, acc),
    true_computation=inner_true, false_computation=inner_false
  ROOT tuple = (s32[], bf16[1,8,128]) tuple(j_next, next_acc)
}

branch_0 {
  p = bf16[1,8,128] parameter(0)
  ROOT out = bf16[1,8,128] add(p, p)
}

branch_1 {
  p = bf16[1,8,128] parameter(0)
  ROOT out = bf16[1,8,128] negate(p)
}

while_cond {
  param = (s32[], bf16[4,2,128], bf16[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(4)
  ROOT cmp = pred[] compare(i, limit), direction=LT
}

while_body {
  param = (s32[], bf16[4,2,128], bf16[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  output = bf16[4,2,128] get-tuple-element(param), index=1
  input = bf16[4,8,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  slice = bf16[1,8,128] dynamic-slice(input, i, c0, c0),
    dynamic_slice_sizes={1,8,128}
  inner_init = (s32[], bf16[1,8,128]) tuple(c0, slice)
  inner_out = (s32[], bf16[1,8,128]) while(inner_init),
    condition=inner_cond, body=inner_body
  inner_val = bf16[1,8,128] get-tuple-element(inner_out), index=1
  parity = s32[] and(i, c1)
  cond_out = bf16[1,8,128] conditional(parity, inner_val, inner_val),
    branch_computations={branch_0, branch_1}
  rs = bf16[1,2,128] reduce-scatter(cond_out), channel_id=1,
    replica_groups={{0,1,2,3},{4,5,6,7}}, use_global_device_ids=true,
    dimensions={1}, to_apply=add
  dus = bf16[4,2,128] dynamic-update-slice(output, rs, i, c0, c0)
  ROOT tuple = (s32[], bf16[4,2,128], bf16[4,8,128]) tuple(i_next, dus, input)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[4,2,128] parameter(0)
  p1 = bf16[4,8,128] parameter(1)
  init = (s32[], bf16[4,2,128], bf16[4,8,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[4,2,128], bf16[4,8,128]) while(init),
    condition=while_cond, body=while_body
  ROOT gte = bf16[4,2,128] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_THAT(
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/false,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kReduceScatter>),
      absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(CallGraph::Build(module.get())->IsFlattened());

  AliasInfo alias_info;
  EXPECT_THAT(HloAliasAnalysis::Run(module.get(), &alias_info),
              absl_testing::IsOk());
}

TEST_F(CollectivePipelinerTest, ClonedConditionalHasUniqueBranchesBackward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

pre_true {
  p = bf16[1,2,128] parameter(0)
  ROOT out = bf16[1,2,128] add(p, p)
}

pre_false {
  p = bf16[1,2,128] parameter(0)
  ROOT out = bf16[1,2,128] negate(p)
}

while_cond {
  param = (s32[], bf16[4,2,128], bf16[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(4)
  ROOT cmp = pred[] compare(i, limit), direction=LT
}

while_body {
  param = (s32[], bf16[4,2,128], bf16[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  input = bf16[4,2,128] get-tuple-element(param), index=1
  output = bf16[4,8,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  ag_slice = bf16[1,2,128] dynamic-slice(input, i, c0, c0),
    dynamic_slice_sizes={1,2,128}
  parity = s32[] and(i, c1)
  is_even = pred[] compare(parity, c0), direction=EQ
  pre_cond = bf16[1,2,128] conditional(is_even, ag_slice, ag_slice),
    true_computation=pre_true, false_computation=pre_false
  ag = bf16[1,8,128] all-gather(pre_cond), channel_id=1,
    replica_groups={{0,1,2,3},{4,5,6,7}}, use_global_device_ids=true,
    dimensions={1}
  dus = bf16[4,8,128] dynamic-update-slice(output, ag, i, c0, c0)
  ROOT tuple = (s32[], bf16[4,2,128], bf16[4,8,128]) tuple(i_next, input, dus)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[4,2,128] parameter(0)
  p1 = bf16[4,8,128] parameter(1)
  init = (s32[], bf16[4,2,128], bf16[4,8,128]) tuple(c0, p0, p1)
  while = (s32[], bf16[4,2,128], bf16[4,8,128]) while(init),
    condition=while_cond, body=while_body
  ROOT gte = bf16[4,8,128] get-tuple-element(while), index=2
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string, config_));
  ASSERT_THAT(
      RunOptimizer(module.get(), /*last_run=*/true, /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kBackward,
                   IsAllGather),
      absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(CallGraph::Build(module.get())->IsFlattened());

  AliasInfo alias_info;
  EXPECT_THAT(HloAliasAnalysis::Run(module.get(), &alias_info),
              absl_testing::IsOk());
}

// In-place gradient accumulation over a scanned layer stack, after SPMD
// partitioning: the per-layer gradient is reduce-scattered (all-reduce +
// dynamic-slice at this point of the GPU pipeline), converted and added to the
// slab of the running accumulator that the loop then overwrites.
constexpr absl::string_view kReadModifyWriteHlo = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], f32[4,8,128], bf16[4,16,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, c4), direction=LT
}

while_body {
  param = (s32[], f32[4,8,128], bf16[4,16,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  acc = f32[4,8,128] get-tuple-element(param), index=1
  x = bf16[4,16,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  c3 = s32[] constant(3)
  next_i = s32[] add(i, c1)
  idx = s32[] subtract(c3, i)
  xs = bf16[1,16,128] dynamic-slice(x, idx, c0, c0), dynamic_slice_sizes={1,16,128}
  g = bf16[1,16,128] multiply(xs, xs)
  ar = bf16[1,16,128] all-reduce(g), replica_groups={}, to_apply=add, channel_id=1
  pid = u32[] partition-id()
  pid_s32 = s32[] convert(pid)
  c8 = s32[] constant(8)
  off = s32[] multiply(pid_s32, c8)
  rs = bf16[1,8,128] dynamic-slice(ar, c0, off, c0), dynamic_slice_sizes={1,8,128}
  cvt = f32[1,8,128] convert(rs)
  old = f32[1,8,128] dynamic-slice(acc, idx, c0, c0), dynamic_slice_sizes={1,8,128}
  sum = f32[1,8,128] add(old, cvt)
  dus = f32[4,8,128] dynamic-update-slice(acc, sum, idx, c0, c0)
  ROOT tuple = (s32[], f32[4,8,128], bf16[4,16,128]) tuple(next_i, dus, x)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[4,8,128] parameter(0)
  p1 = bf16[4,16,128] parameter(1)
  tuple = (s32[], f32[4,8,128], bf16[4,16,128]) tuple(c0, p0, p1)
  while = (s32[], f32[4,8,128], bf16[4,16,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = f32[4,8,128] get-tuple-element(while), index=1
}
)";

// A read-modify-write accumulation in which the pipelined op has the same
// shape as the update, so that reuse_pipelined_op_buffer would apply.
constexpr absl::string_view kSameShapeReadModifyWriteHlo = R"(
HloModule module

while_cond {
  param = (s32[], f32[4,8,128], f32[4,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, c4), direction=LT
}

while_body {
  param = (s32[], f32[4,8,128], f32[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  acc = f32[4,8,128] get-tuple-element(param), index=1
  x = f32[4,8,128] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_i = s32[] add(i, c1)
  xs = f32[1,8,128] dynamic-slice(x, i, c0, c0), dynamic_slice_sizes={1,8,128}
  g = f32[1,8,128] multiply(xs, xs)
  ar = f32[1,8,128] negate(g)
  old = f32[1,8,128] dynamic-slice(acc, i, c0, c0), dynamic_slice_sizes={1,8,128}
  sum = f32[1,8,128] add(old, ar)
  dus = f32[4,8,128] dynamic-update-slice(acc, sum, i, c0, c0)
  ROOT tuple = (s32[], f32[4,8,128], f32[4,8,128]) tuple(next_i, dus, x)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[4,8,128] parameter(0)
  p1 = f32[4,8,128] parameter(1)
  tuple = (s32[], f32[4,8,128], f32[4,8,128]) tuple(c0, p0, p1)
  while = (s32[], f32[4,8,128], f32[4,8,128]) while(tuple), condition=while_cond, body=while_body
  ROOT gte1 = f32[4,8,128] get-tuple-element(while), index=1
}
)";

// A read-modify-write accumulation into a 2-slab buffer whose read also feeds
// a running sum that stays in the loop. The loop runs 4 iterations with
// idx = i, so the dynamic-update-slice clamps iterations 1..3 onto slab 1.
constexpr absl::string_view kReadModifyWriteWithOtherUserHlo = R"(
HloModule module

while_cond {
  param = (s32[], f32[2,8,128], f32[4,8,128], f32[1,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, c4), direction=LT
}

while_body {
  param = (s32[], f32[2,8,128], f32[4,8,128], f32[1,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  acc = f32[2,8,128] get-tuple-element(param), index=1
  x = f32[4,8,128] get-tuple-element(param), index=2
  run = f32[1,8,128] get-tuple-element(param), index=3
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_i = s32[] add(i, c1)
  xs = f32[1,8,128] dynamic-slice(x, i, c0, c0), dynamic_slice_sizes={1,8,128}
  g = f32[1,8,128] multiply(xs, xs)
  ar = f32[1,8,128] negate(g)
  cvt = f32[1,8,128] add(ar, ar)
  old = f32[1,8,128] dynamic-slice(acc, i, c0, c0), dynamic_slice_sizes={1,8,128}
  sum = f32[1,8,128] add(old, cvt)
  dus = f32[2,8,128] dynamic-update-slice(acc, sum, i, c0, c0)
  run2 = f32[1,8,128] add(run, old)
  ROOT tuple = (s32[], f32[2,8,128], f32[4,8,128], f32[1,8,128]) tuple(next_i, dus, x, run2)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[2,8,128] parameter(0)
  p1 = f32[4,8,128] parameter(1)
  p2 = f32[1,8,128] parameter(2)
  tuple = (s32[], f32[2,8,128], f32[4,8,128], f32[1,8,128]) tuple(c0, p0, p1, p2)
  while = (s32[], f32[2,8,128], f32[4,8,128], f32[1,8,128]) while(tuple), condition=while_cond, body=while_body
  gte1 = f32[2,8,128] get-tuple-element(while), index=1
  gte3 = f32[1,8,128] get-tuple-element(while), index=3
  ROOT t = (f32[2,8,128], f32[1,8,128]) tuple(gte1, gte3)
}
)";

// Forward-pipelines the `should_process` ops of `module` with the GPU
// reduce-scatter/all-reduce pipeliner configuration, which enables
// read-modify-write dynamic-update-slices.
absl::StatusOr<bool> RunReadModifyWriteForwardPipeliner(
    HloModule* module, HloPredicate should_process,
    HloPredicate reuse_pipelined_op_buffer,
    bool pipeline_read_modify_write_dynamic_update_slices = true) {
  CollectivePipeliner::Config config;
  config.max_pipelining_per_loop = INT64_MAX;
  config.pipeline_use_tree = true;
  config.process_different_sized_ops = true;
  config.pipelining_direction =
      collective_pipeliner_utils::PipeliningDirection::kForward;
  config.should_process = should_process;
  config.acceptable_formatting = HloPredicateTrue;
  config.reuse_pipelined_op_buffer = reuse_pipelined_op_buffer;
  config.should_allow_loop_variant_parameter_in_chain = HloPredicateFalse;
  config.pipeline_read_modify_write_dynamic_update_slices =
      pipeline_read_modify_write_dynamic_update_slices;
  return RunPipeliner(module, config);
}

Literal MakeF32R3(int64_t a, int64_t b, int64_t c, float scale) {
  Array3D<float> arr(a, b, c);
  arr.Each([&](absl::Span<const int64_t> idx, float* v) {
    *v =
        scale * static_cast<float>((idx[0] * 7 + idx[1] * 3 + idx[2]) % 11 - 5);
  });
  return LiteralUtil::CreateR3FromArray3D<float>(arr);
}

// Forward-pipelines `negate` in `hlo` (so that HloEvaluator can run the loop)
// and checks that the result matches that of the unmodified module. Returns an
// error describing the first mismatch.
absl::Status ExpectForwardPipeliningPreservesResult(
    absl::string_view hlo, HloPredicate reuse_output_buffer,
    absl::Span<const Literal> args, bool expect_changed = true) {
  ABSL_ASSIGN_OR_RETURN(auto reference, ParseAndReturnUnverifiedModule(hlo));
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(hlo));
  ABSL_ASSIGN_OR_RETURN(bool changed,
                   RunReadModifyWriteForwardPipeliner(
                       module.get(), HloPredicateIsOp<HloOpcode::kNegate>,
                       reuse_output_buffer));
  XLA_VLOG_LINES(1, module->ToString());
  if (changed != expect_changed) {
    return absl::InternalError(absl::StrCat(
        "The pipeliner ", changed ? "changed" : "did not change",
        " the module, expected ", expect_changed ? "a change" : "no change"));
  }
  std::vector<const Literal*> arg_ptrs;
  for (const Literal& arg : args) {
    arg_ptrs.push_back(&arg);
  }
  HloEvaluator reference_evaluator;
  ABSL_ASSIGN_OR_RETURN(Literal expected,
                   reference_evaluator.Evaluate(*reference, arg_ptrs));
  HloEvaluator evaluator;
  ABSL_ASSIGN_OR_RETURN(Literal actual, evaluator.Evaluate(*module, arg_ptrs));
  if (expected != actual) {
    return absl::InternalError(absl::StrCat(
        "The pipelined module computes a different result: ", actual.ToString(),
        " instead of ", expected.ToString()));
  }
  return absl::OkStatus();
}

std::vector<Literal> SameShapeReadModifyWriteArgs() {
  std::vector<Literal> args;
  args.push_back(MakeF32R3(4, 8, 128, 0.25f));
  args.push_back(MakeF32R3(4, 8, 128, 1.0f));
  return args;
}

TEST_F(CollectivePipelinerTest, ForwardPipelinesReadModifyWriteAccumulation) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        kReadModifyWriteHlo, config_));
  EXPECT_THAT(RunReadModifyWriteForwardPipeliner(
                  module.get(), HloPredicateIsOp<HloOpcode::kAllReduce>,
                  /*reuse_pipelined_op_buffer=*/HloPredicateFalse),
              absl_testing::IsOkAndHolds(true));
  XLA_VLOG_LINES(1, module->ToString());
  // After the loop: the last iteration's all-reduce, accumulated into the slab
  // re-read from the loop output at the deferred index.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      op::DynamicUpdateSlice(
          op::GetTupleElement(op::While()),
          op::Add(op::DynamicSlice(op::GetTupleElement(op::While()),
                                   op::GetTupleElement(op::While()), _, _),
                  op::Convert(op::DynamicSlice(op::AllReduce(), _, _, _))),
          op::GetTupleElement(op::While()), _, _));
  const HloInstruction* while_instr = hlo_query::FindInstruction(
      module->entry_computation(), HloOpcode::kWhile);
  ASSERT_NE(while_instr, nullptr);
  // Loop state: the original 3 elements, the deferred index and the deferred
  // all-reduce operand. The accumulator slab is not carried.
  EXPECT_EQ(while_instr->shape().tuple_shapes().size(), 5);
  const HloInstruction* body_root =
      while_instr->while_body()->root_instruction();
  const HloInstruction* param =
      while_instr->while_body()->parameter_instruction(0);
  EXPECT_THAT(
      body_root->operand(1),
      op::DynamicUpdateSlice(
          op::GetTupleElement(param, 1),
          op::Add(op::DynamicSlice(op::GetTupleElement(param, 1),
                                   op::GetTupleElement(param, 3), _, _),
                  op::Convert(op::DynamicSlice(op::AllReduce(), _, _, _))),
          op::GetTupleElement(param, 3), _, _));
}

// Read-modify-write pipelining is opt-in: with the default configuration, and
// with the option explicitly disabled, the accumulation is left in the loop.
TEST_F(CollectivePipelinerTest, NoReadModifyWritePipeliningUnlessEnabled) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        kReadModifyWriteHlo, config_));
  EXPECT_THAT(
      RunOptimizer(module.get(), /*last_run=*/true,
                   /*level_to_operate_on=*/0,
                   /*pipeline_use_tree=*/true,
                   /*process_different_sized_ops=*/true,
                   collective_pipeliner_utils::PipeliningDirection::kForward,
                   HloPredicateIsOp<HloOpcode::kAllReduce>,
                   /*acceptable_formatting=*/HloPredicateTrue,
                   /*reuse_pipelined_op_buffer=*/HloPredicateFalse),
      absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(RunReadModifyWriteForwardPipeliner(
                  module.get(), HloPredicateIsOp<HloOpcode::kAllReduce>,
                  /*reuse_pipelined_op_buffer=*/HloPredicateFalse,
                  /*pipeline_read_modify_write_dynamic_update_slices=*/false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CollectivePipelinerTest, ReadModifyWriteMatchesReference) {
  std::string hlo(kReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"ar = bf16[1,16,128] all-reduce(g), replica_groups={}, "
        "to_apply=add, channel_id=1",
        "ar = bf16[1,16,128] negate(g)"},
       {"pid = u32[] partition-id()", "pid = u32[] constant(1)"}},
      &hlo);
  Array3D<bfloat16> x(4, 16, 128);
  x.Each([](absl::Span<const int64_t> idx, bfloat16* v) {
    *v = static_cast<bfloat16>(
        static_cast<float>((idx[0] * 7 + idx[1] * 3 + idx[2]) % 11) - 5.0f);
  });
  std::vector<Literal> args;
  args.push_back(MakeF32R3(4, 8, 128, 0.25f));
  args.push_back(LiteralUtil::CreateR3FromArray3D<bfloat16>(x));
  EXPECT_THAT(
      ExpectForwardPipeliningPreservesResult(hlo, HloPredicateFalse, args),
      absl_testing::IsOk());
}

TEST_F(CollectivePipelinerTest, ReadModifyWriteSameShapeMatchesReference) {
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  kSameShapeReadModifyWriteHlo, HloPredicateFalse,
                  SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// Reusing the output buffer slab to carry the pipelined op's operand would
// clobber the slab that the deferred update re-reads, so the request is
// ignored.
TEST_F(CollectivePipelinerTest,
       ReadModifyWriteWithReuseOutputBufferMatchesReference) {
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  kSameShapeReadModifyWriteHlo, HloPredicateTrue,
                  SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// Forward-pipelines `negate` in `hlo` and returns the number of elements of
// the resulting loop state.
absl::StatusOr<int64_t> PipelinedLoopStateSize(
    absl::string_view hlo, HloPredicate reuse_pipelined_op_buffer) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                   ParseAndReturnUnverifiedModule(hlo));
  ABSL_ASSIGN_OR_RETURN(bool changed,
                   RunReadModifyWriteForwardPipeliner(
                       module.get(), HloPredicateIsOp<HloOpcode::kNegate>,
                       reuse_pipelined_op_buffer));
  if (!changed) {
    return absl::InternalError("Nothing was pipelined.");
  }
  const HloInstruction* while_instr = hlo_query::FindInstruction(
      module->entry_computation(), HloOpcode::kWhile);
  if (while_instr == nullptr) {
    return absl::InternalError("No while loop after pipelining.");
  }
  return while_instr->shape().tuple_shapes().size();
}

// Reusing the output buffer slab would clobber the slab that a read-modify-
// write update re-reads, so the request is ignored: the pipelined op's operand
// is carried in its own loop state element either way. For a plain
// dynamic-update-slice the request is honored and saves that element.
TEST_F(CollectivePipelinerTest, ReadModifyWriteIgnoresReuseOutputBuffer) {
  // The original 3 elements, the deferred index and the deferred operand.
  EXPECT_THAT(PipelinedLoopStateSize(kSameShapeReadModifyWriteHlo,
                                     /*reuse_pipelined_op_buffer=*/
                                     HloPredicateFalse),
              absl_testing::IsOkAndHolds(5));
  EXPECT_THAT(PipelinedLoopStateSize(kSameShapeReadModifyWriteHlo,
                                     /*reuse_pipelined_op_buffer=*/
                                     HloPredicateTrue),
              absl_testing::IsOkAndHolds(5));

  // The same loop without the read: dus(acc, ar, i).
  const std::string plain_hlo = absl::StrReplaceAll(
      kSameShapeReadModifyWriteHlo,
      {{"  old = f32[1,8,128] dynamic-slice(acc, i, c0, c0), "
        "dynamic_slice_sizes={1,8,128}\n",
        ""},
       {"  sum = f32[1,8,128] add(old, ar)\n", ""},
       {"dynamic-update-slice(acc, sum, i, c0, c0)",
        "dynamic-update-slice(acc, ar, i, c0, c0)"}});
  ASSERT_OK_AND_ASSIGN(int64_t plain_without_reuse,
                       PipelinedLoopStateSize(plain_hlo, HloPredicateFalse));
  ASSERT_OK_AND_ASSIGN(int64_t plain_with_reuse,
                       PipelinedLoopStateSize(plain_hlo, HloPredicateTrue));
  EXPECT_EQ(plain_with_reuse, plain_without_reuse - 1);
}

// A read-modify-write read whose value is also used by an op that stays in
// the loop would be consumed at a different point than the deferred update,
// so it is not pipelined, whether or not the update index is clamped.
TEST_F(CollectivePipelinerTest,
       NoForwardPipeliningOfReadModifyWriteReadWithOtherUsers) {
  for (const int64_t num_slabs : {2, 4}) {
    SCOPED_TRACE(absl::StrCat("num_slabs=", num_slabs));
    std::string hlo(kReadModifyWriteWithOtherUserHlo);
    absl::StrReplaceAll(
        {{"f32[2,8,128]", absl::StrCat("f32[", num_slabs, ",8,128]")}}, &hlo);
    std::vector<Literal> args;
    args.push_back(MakeF32R3(num_slabs, 8, 128, 0.25f));
    args.push_back(MakeF32R3(4, 8, 128, 1.0f));
    args.push_back(MakeF32R3(1, 8, 128, 0.5f));
    EXPECT_THAT(
        ExpectForwardPipeliningPreservesResult(hlo, HloPredicateFalse, args,
                                               /*expect_changed=*/false),
        absl_testing::IsOk());
  }
}

// The read reaches the running sum through a broadcast that the pipeliner pulls
// in as a formatting op: the broadcast is deferred with the update, but its
// other user stays in the loop and would read the slab too early.
TEST_F(CollectivePipelinerTest,
       NoForwardPipeliningOfReadModifyWriteReadWithBroadcastOtherUsers) {
  std::string hlo(kReadModifyWriteWithOtherUserHlo);
  absl::StrReplaceAll(
      {{"  sum = f32[1,8,128] add(old, cvt)",
        "  ob = f32[1,8,128] broadcast(old), dimensions={0,1,2}\n"
        "  sum = f32[1,8,128] add(ob, cvt)"},
       {"run2 = f32[1,8,128] add(run, old)",
        "run2 = f32[1,8,128] add(run, ob)"}},
      &hlo);
  std::vector<Literal> args;
  args.push_back(MakeF32R3(2, 8, 128, 0.25f));
  args.push_back(MakeF32R3(4, 8, 128, 1.0f));
  args.push_back(MakeF32R3(1, 8, 128, 0.5f));
  EXPECT_THAT(
      ExpectForwardPipeliningPreservesResult(hlo, HloPredicateFalse, args,
                                             /*expect_changed=*/false),
      absl_testing::IsOk());
}

// The broadcast of one read-modify-write read also feeds a second pipelined
// op, which accumulates into another buffer. Deferring the first move would
// leave the second op's use of the shared read in the loop, so only the second
// op is pipelined, and the result is unchanged.
TEST_F(CollectivePipelinerTest,
       ForwardPipelinesOnlyOneOfTwoOpsSharingABroadcastedReadModifyWriteRead) {
  constexpr absl::string_view kHlo = R"(
HloModule module

while_cond {
  param = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, c4), direction=LT
}

while_body {
  param = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  acc = f32[4,8,128] get-tuple-element(param), index=1
  acc2 = f32[4,8,128] get-tuple-element(param), index=2
  x = f32[4,8,128] get-tuple-element(param), index=3
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_i = s32[] add(i, c1)
  xs = f32[1,8,128] dynamic-slice(x, i, c0, c0), dynamic_slice_sizes={1,8,128}
  g = f32[1,8,128] multiply(xs, xs)
  ar = f32[1,8,128] negate(g)
  old = f32[1,8,128] dynamic-slice(acc, i, c0, c0), dynamic_slice_sizes={1,8,128}
  ob = f32[1,8,128] broadcast(old), dimensions={0,1,2}
  sum = f32[1,8,128] add(ob, ar)
  dus = f32[4,8,128] dynamic-update-slice(acc, sum, i, c0, c0)
  ar2 = f32[1,8,128] negate(ob)
  old2 = f32[1,8,128] dynamic-slice(acc2, i, c0, c0), dynamic_slice_sizes={1,8,128}
  sum2 = f32[1,8,128] add(old2, ar2)
  dus2 = f32[4,8,128] dynamic-update-slice(acc2, sum2, i, c0, c0)
  ROOT tuple = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) tuple(next_i, dus, dus2, x)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[4,8,128] parameter(0)
  p1 = f32[4,8,128] parameter(1)
  p2 = f32[4,8,128] parameter(2)
  tuple = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) tuple(c0, p0, p1, p2)
  while = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) while(tuple), condition=while_cond, body=while_body
  gte1 = f32[4,8,128] get-tuple-element(while), index=1
  gte2 = f32[4,8,128] get-tuple-element(while), index=2
  ROOT t = (f32[4,8,128], f32[4,8,128]) tuple(gte1, gte2)
}
)";
  std::vector<Literal> args;
  args.push_back(MakeF32R3(4, 8, 128, 0.25f));
  args.push_back(MakeF32R3(4, 8, 128, 0.5f));
  args.push_back(MakeF32R3(4, 8, 128, 1.0f));
  EXPECT_THAT(
      ExpectForwardPipeliningPreservesResult(kHlo, HloPredicateFalse, args,
                                             /*expect_changed=*/true),
      absl_testing::IsOk());
}

// Shape inference accepts a single vector of start indices for a
// dynamic-update-slice of any rank. Such an update has fewer index operands
// than the scalar-index read, so the read is not a read-modify-write of its
// slab (and comparing their indices must not read out of bounds).
TEST_F(CollectivePipelinerTest,
       NoForwardPipeliningOfReadModifyWriteWithIndexVector) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"  dus = f32[4,8,128] dynamic-update-slice(acc, sum, i, c0, c0)",
        "  iv = s32[3] broadcast(i), dimensions={}\n"
        "  dus = f32[4,8,128] dynamic-update-slice(acc, sum, iv)"}},
      &hlo);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunReadModifyWriteForwardPipeliner(
                  module.get(), HloPredicateIsOp<HloOpcode::kNegate>,
                  HloPredicateFalse),
              absl_testing::IsOkAndHolds(false));
}

// Consecutive iterations update the same (clamped) slab. This is exact because
// the slab is re-read at the deferred point, right before it is written.
TEST_F(CollectivePipelinerTest, ReadModifyWriteClampedIndexMatchesReference) {
  std::string hlo(kReadModifyWriteWithOtherUserHlo);
  absl::StrReplaceAll({{"run2 = f32[1,8,128] add(run, old)",
                        "run2 = f32[1,8,128] add(run, run)"}},
                      &hlo);
  std::vector<Literal> args;
  args.push_back(MakeF32R3(2, 8, 128, 0.25f));
  args.push_back(MakeF32R3(4, 8, 128, 1.0f));
  args.push_back(MakeF32R3(1, 8, 128, 0.5f));
  EXPECT_THAT(
      ExpectForwardPipeliningPreservesResult(hlo, HloPredicateFalse, args),
      absl_testing::IsOk());
}

// With a trip count of 2, the index of the rotated loop only takes one value.
TEST_F(CollectivePipelinerTest, ReadModifyWriteTripCountTwoMatchesReference) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll({{"c4 = s32[] constant(4)", "c4 = s32[] constant(2)"}},
                      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// Two pipelined ops accumulated into the same slab.
TEST_F(CollectivePipelinerTest,
       ReadModifyWriteTwoPipelinedOpsOneSlabMatchesReference) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"sum = f32[1,8,128] add(old, ar)",
        "ar2 = f32[1,8,128] negate(xs)\n  acc1 = f32[1,8,128] add(old, ar)\n"
        "  sum = f32[1,8,128] add(acc1, ar2)"}},
      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// Two separate (not CSEd) reads of the slab.
TEST_F(CollectivePipelinerTest, ReadModifyWriteTwoReadsMatchesReference) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"sum = f32[1,8,128] add(old, ar)",
        "old2 = f32[1,8,128] dynamic-slice(acc, i, c0, c0), "
        "dynamic_slice_sizes={1,8,128}\n  acc1 = f32[1,8,128] add(old, ar)\n"
        "  sum = f32[1,8,128] multiply(acc1, old2)"}},
      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// The index of a reverse scan as JAX emits it: select(r < 0, r + 4, r) with
// r = 3 - i.
TEST_F(CollectivePipelinerTest,
       ReadModifyWriteReverseScanIndexMatchesReference) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"next_i = s32[] add(i, c1)",
        "next_i = s32[] add(i, c1)\n  c3 = s32[] constant(3)\n"
        "  r = s32[] subtract(c3, i)\n  lt = pred[] compare(r, c0), "
        "direction=LT\n  c4b = s32[] constant(4)\n  rw = s32[] add(r, c4b)\n"
        "  idx = s32[] select(lt, rw, r)"},
       {"old = f32[1,8,128] dynamic-slice(acc, i, c0, c0)",
        "old = f32[1,8,128] dynamic-slice(acc, idx, c0, c0)"},
       {"dynamic-update-slice(acc, sum, i, c0, c0)",
        "dynamic-update-slice(acc, sum, idx, c0, c0)"}},
      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// Every iteration accumulates into the same slab (the index is not a constant
// but does not change). This is exact because the read is only consumed by
// the deferred formatting ops.
TEST_F(CollectivePipelinerTest, ReadModifyWriteInvariantIndexMatchesReference) {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll({{"next_i = s32[] add(i, c1)",
                        "next_i = s32[] add(i, c1)\n  c3 = s32[] constant(3)\n"
                        "  idx = s32[] add(c3, c0)"},
                       {"old = f32[1,8,128] dynamic-slice(acc, i, c0, c0)",
                        "old = f32[1,8,128] dynamic-slice(acc, idx, c0, c0)"},
                       {"dynamic-update-slice(acc, sum, i, c0, c0)",
                        "dynamic-update-slice(acc, sum, idx, c0, c0)"}},
                      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// The read-modify-write result goes to a different loop-state position than
// the one it reads from: acc and other swap every iteration. Deferring the
// write then reads and writes the wrong slabs, so this must not be pipelined.
TEST_F(CollectivePipelinerTest, NoForwardPipeliningOfRotatedReadModifyWrite) {
  constexpr absl::string_view kHlo = R"(
HloModule module

while_cond {
  param = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  c4 = s32[] constant(4)
  ROOT cmp = pred[] compare(gte, c4), direction=LT
}

while_body {
  param = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  acc = f32[4,8,128] get-tuple-element(param), index=1
  other = f32[4,8,128] get-tuple-element(param), index=2
  x = f32[4,8,128] get-tuple-element(param), index=3
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  c3 = s32[] constant(3)
  next_i = s32[] add(i, c1)
  idx = s32[] add(c3, c0)
  xs = f32[1,8,128] dynamic-slice(x, i, c0, c0), dynamic_slice_sizes={1,8,128}
  g = f32[1,8,128] multiply(xs, xs)
  ar = f32[1,8,128] negate(g)
  old = f32[1,8,128] dynamic-slice(acc, idx, c0, c0), dynamic_slice_sizes={1,8,128}
  sum = f32[1,8,128] add(old, ar)
  dus = f32[4,8,128] dynamic-update-slice(acc, sum, idx, c0, c0)
  ROOT tuple = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) tuple(next_i, other, dus, x)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = f32[4,8,128] parameter(0)
  p1 = f32[4,8,128] parameter(1)
  p2 = f32[4,8,128] parameter(2)
  tuple = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) tuple(c0, p0, p1, p2)
  while = (s32[], f32[4,8,128], f32[4,8,128], f32[4,8,128]) while(tuple), condition=while_cond, body=while_body
  gte1 = f32[4,8,128] get-tuple-element(while), index=1
  gte2 = f32[4,8,128] get-tuple-element(while), index=2
  ROOT out = (f32[4,8,128], f32[4,8,128]) tuple(gte1, gte2)
}
)";
  std::vector<Literal> args;
  args.push_back(MakeF32R3(4, 8, 128, 0.25f));
  args.push_back(MakeF32R3(4, 8, 128, 2.0f));
  args.push_back(MakeF32R3(4, 8, 128, 1.0f));
  EXPECT_THAT(
      ExpectForwardPipeliningPreservesResult(kHlo, HloPredicateFalse, args,
                                             /*expect_changed=*/false),
      absl_testing::IsOk());
}

// Accumulation through an optimization barrier around the accumulator, into
// the same slab every iteration.
std::string BarrierReadModifyWriteHlo() {
  std::string hlo(kSameShapeReadModifyWriteHlo);
  absl::StrReplaceAll(
      {{"next_i = s32[] add(i, c1)",
        "next_i = s32[] add(i, c1)\n  c3 = s32[] constant(3)\n"
        "  idx = s32[] add(c3, c0)\n"
        "  barrier = f32[4,8,128] opt-barrier(acc)"},
       {"old = f32[1,8,128] dynamic-slice(acc, i, c0, c0)",
        "old = f32[1,8,128] dynamic-slice(barrier, idx, c0, c0)"},
       {"dynamic-update-slice(acc, sum, i, c0, c0)",
        "dynamic-update-slice(barrier, sum, idx, c0, c0)"}},
      &hlo);
  return hlo;
}

TEST_F(CollectivePipelinerTest, ReadModifyWriteThroughBarrierMatchesReference) {
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  BarrierReadModifyWriteHlo(), HloPredicateFalse,
                  SameShapeReadModifyWriteArgs()),
              absl_testing::IsOk());
}

// The accumulator behind the barrier is also read directly, and that read
// feeds the pipelined op, so it stays in the current iteration and would see
// the slab before the deferred update. This must not be pipelined.
TEST_F(CollectivePipelinerTest,
       NoForwardPipeliningOfBarrierReadModifyWriteWithOtherRead) {
  std::string hlo = BarrierReadModifyWriteHlo();
  absl::StrReplaceAll({{"g = f32[1,8,128] multiply(xs, xs)",
                        "other = f32[1,8,128] dynamic-slice(acc, idx, c0, c0), "
                        "dynamic_slice_sizes={1,8,128}\n"
                        "  g = f32[1,8,128] multiply(xs, other)"}},
                      &hlo);
  EXPECT_THAT(ExpectForwardPipeliningPreservesResult(
                  hlo, HloPredicateFalse, SameShapeReadModifyWriteArgs(),
                  /*expect_changed=*/false),
              absl_testing::IsOk());
}

// The same without a read-modify-write: a direct read of the buffer behind
// the barrier must also block plain forward pipelining of the update.
TEST_F(CollectivePipelinerTest,
       NoForwardPipeliningOfBarrierUpdateWithOtherRead) {
  std::string hlo = BarrierReadModifyWriteHlo();
  absl::StrReplaceAll(
      {{"g = f32[1,8,128] multiply(xs, xs)",
        "other = f32[1,8,128] dynamic-slice(acc, idx, c0, c0), "
        "dynamic_slice_sizes={1,8,128}\n"
        "  g = f32[1,8,128] multiply(xs, other)"},
       {"  old = f32[1,8,128] dynamic-slice(barrier, idx, c0, c0), "
        "dynamic_slice_sizes={1,8,128}\n",
        ""},
       {"  sum = f32[1,8,128] add(old, ar)\n", ""},
       {"dynamic-update-slice(barrier, sum, idx",
        "dynamic-update-slice(barrier, ar, idx"}},
      &hlo);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      RunReadModifyWriteForwardPipeliner(
          module.get(), HloPredicateIsOp<HloOpcode::kNegate>, HloPredicateFalse,
          /*pipeline_read_modify_write_dynamic_update_slices=*/false),
      absl_testing::IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla
