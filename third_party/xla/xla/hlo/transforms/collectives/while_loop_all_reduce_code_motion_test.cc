/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/while_loop_all_reduce_code_motion.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/hlo_verifier.h"
#include "xla/side_effect_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = ::xla::testing::opcode_matchers;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::Ne;
using ::testing::NotNull;
using ::testing::Property;
using ::testing::SizeIs;

class WhileLoopAllReduceCodeMotionTest : public HloHardwareIndependentTestBase {
 public:
  template <HloOpcode op>
  HloInstruction* find_op(HloComputation* computation) {
    return *std::find_if(computation->instructions().begin(),
                         computation->instructions().end(),
                         HloPredicateIsOp<op>);
  }
};

TEST_F(WhileLoopAllReduceCodeMotionTest, AllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %all-reduce = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %all-reduce, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  HloAllReduceInstruction* moved_all_reduce =
      DynCast<HloAllReduceInstruction>(find_op<HloOpcode::kAllReduce>(entry));
  ASSERT_THAT(moved_all_reduce, NotNull());
  EXPECT_THAT(moved_all_reduce->operand(0), op::GetTupleElement());
  EXPECT_EQ(DynCast<HloGetTupleElementInstruction>(
                moved_all_reduce->mutable_operand(0))
                ->tuple_index(),
            3);
  EXPECT_THAT(moved_all_reduce, op::ReplicaGroups({{0, 1, 2, 3}}));
  EXPECT_FALSE(moved_all_reduce->constrain_layout());
  EXPECT_TRUE(moved_all_reduce->use_global_device_ids());
  HloComputation* reduction_computation =
      module->GetComputationWithName("reduction");
  ASSERT_THAT(reduction_computation, NotNull());
  EXPECT_EQ(moved_all_reduce->to_apply(), reduction_computation);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, ReduceScatterAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024, 1024] reduce-scatter(f32[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %reduce-scatter, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool simplified_loop,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/true}.Run(
          module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  // Verify that the accumulation buffer's shape changed.
  EXPECT_THAT(accumulation_buffer, op::Shape("f32[4096, 1024]"));
  auto* moved_reduce_scatter = DynCast<HloReduceScatterInstruction>(
      find_op<HloOpcode::kReduceScatter>(entry));
  ASSERT_THAT(moved_reduce_scatter, NotNull());
  EXPECT_THAT(moved_reduce_scatter->operand(0), op::GetTupleElement());
  EXPECT_EQ(DynCast<HloGetTupleElementInstruction>(
                moved_reduce_scatter->mutable_operand(0))
                ->tuple_index(),
            3);
  EXPECT_THAT(moved_reduce_scatter, op::ReplicaGroups({{0, 1, 2, 3}}));
  EXPECT_FALSE(moved_reduce_scatter->constrain_layout());
  EXPECT_TRUE(moved_reduce_scatter->use_global_device_ids());
  HloComputation* reduction_computation =
      module->GetComputationWithName("reduction");
  ASSERT_THAT(reduction_computation, NotNull());
  EXPECT_EQ(moved_reduce_scatter->to_apply(), reduction_computation);
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       ReduceScatterAccumulateDisabledByDefault) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024, 1024] reduce-scatter(f32[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %reduce-scatter, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, AllReduceSliceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[3, 1024, 1024], f32[1024, 1024], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[3, 1024, 1024], f32[1024, 1024], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[3, 1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %gte.4 = f32[1024, 1024] get-tuple-element(%param), index=4
      %gte.5 = f32[1024, 1024] get-tuple-element(%param), index=5
      %all-reduce = f32[3, 1024, 1024] all-reduce(f32[3, 1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %slice.0 = f32[1, 1024, 1024] slice(f32[3, 1024, 1024] %all-reduce), slice={[0:1], [0:1024], [0:1024]}
      %reshape.0 = f32[1024, 1024] reshape(f32[1, 1024, 1024] %slice.0)
      %slice.1 = f32[1, 1024, 1024] slice(f32[3, 1024, 1024] %all-reduce), slice={[1:2], [0:1024], [0:1024]}
      %reshape.1 = f32[1024, 1024] reshape(f32[1, 1024, 1024] %slice.1)
      %slice.2 = f32[1, 1024, 1024] slice(f32[3, 1024, 1024] %all-reduce), slice={[2:3], [0:1024], [0:1024]}
      %reshape.2 = f32[1024, 1024] reshape(f32[1, 1024, 1024] %slice.2)
      %accumulation.0 = f32[1024, 1024] add(f32[1024, 1024] %reshape.0, f32[1024, 1024] %gte.3)
      %accumulation.1 = f32[1024, 1024] add(f32[1024, 1024] %reshape.1, f32[1024, 1024] %gte.4)
      %accumulation.2 = f32[1024, 1024] add(f32[1024, 1024] %reshape.2, f32[1024, 1024] %gte.5)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[3, 1024, 1024], f32[1024, 1024], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.0, %accumulation.1, %accumulation.2)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[3, 1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer.0 = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %accumulation_buffer.1 = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %accumulation_buffer.2 = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[3, 1024, 1024], f32[1024, 1024], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[3, 1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer.0, f32[1024, 1024] %accumulation_buffer.1, f32[1024, 1024] %accumulation_buffer.2)
      ROOT %while = (s32[], s32[], f32[3, 1024, 1024], f32[1024, 1024], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  std::vector<HloInstruction*> hoisted_all_reduces;
  absl::c_copy_if(module->entry_computation()->instructions(),
                  std::back_inserter(hoisted_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  EXPECT_THAT(hoisted_all_reduces, SizeIs(3));
  ASSERT_THAT(
      hoisted_all_reduces,
      Each(Pointee(Property(&HloInstruction::channel_id, Ne(std::nullopt)))));
  // Check that hoisted all-reduces preserve the channel ID of the original
  // all-reduce.
  for (HloInstruction* all_reduce : hoisted_all_reduces) {
    EXPECT_EQ(all_reduce->channel_id().value(), 1);
  }
}

TEST_F(WhileLoopAllReduceCodeMotionTest, AllReduceAccumulateUse) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %all-reduce = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %all-reduce, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
      %gte_while = f32[1024, 1024] get-tuple-element((s32[], s32[], f32[1024, 1024], f32[1024, 1024]) %while), index=3
      ROOT %multiply = f32[1024, 1024] multiply(f32[1024, 1024] %gte_while, f32[1024, 1024] %param.1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);

  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* new_root = module->entry_computation()->root_instruction();
  ASSERT_THAT(new_root, op::Multiply());
  ASSERT_THAT(new_root->operand(0), op::Add());
}

TEST_F(WhileLoopAllReduceCodeMotionTest, RepeatedlyAccumulatedAllReduce) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %all-reduce = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %all-reduce, f32[1024, 1024] %gte.3)
      %add.0 = f32[1024, 1024] add(f32[1024, 1024] %all-reduce, f32[1024, 1024] %accumulation)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %add.0)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, TypeCastAllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024, 1024] convert(bf16[1024, 1024] %all-reduce)
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %convert.1, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  HloAllReduceInstruction* moved_all_reduce =
      DynCast<HloAllReduceInstruction>(find_op<HloOpcode::kAllReduce>(entry));
  EXPECT_THAT(moved_all_reduce, op::Shape("bf16[1024, 1024]"));

  HloInstruction* add_delta_to_old_buffer = find_op<HloOpcode::kAdd>(entry);
  ASSERT_THAT(add_delta_to_old_buffer, NotNull());
  EXPECT_THAT(add_delta_to_old_buffer, op::Shape("f32[1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(0),
              op::Shape("f32[1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(1),
              op::Shape("f32[1024, 1024]"));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, SelectAllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024,1024], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024,1024], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024,1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024,1024] get-tuple-element(%param), index=3
      %all-reduce = f32[1024,1024] all-reduce(%gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %const.0 = f32[] constant(0)
      %zeros = f32[1024,1024] broadcast(%const.0), dimensions={}
      %predicates = pred[1024,1024] custom-call(), custom_call_target="something"
      %select = f32[1024,1024] select(%predicates, %zeros, %all-reduce)
      %accumulation = f32[1024,1024] add(%select, %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024,1024], f32[1024,1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024,1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024,1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024,1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024,1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  HloAllReduceInstruction* moved_all_reduce =
      DynCast<HloAllReduceInstruction>(find_op<HloOpcode::kAllReduce>(entry));
  EXPECT_THAT(moved_all_reduce, op::Shape("f32[1024,1024]"));

  HloInstruction* add_delta_to_old_buffer = find_op<HloOpcode::kAdd>(entry);
  ASSERT_THAT(add_delta_to_old_buffer, NotNull());
  EXPECT_THAT(add_delta_to_old_buffer, op::Shape("f32[1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(0),
              op::Shape("f32[1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(1),
              op::Shape("f32[1024, 1024]"));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, SelectReduceScatterAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024,4096], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024,4096], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024,4096] get-tuple-element(%param), index=2
      %gte.3 = f32[1024,1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024,1024] reduce-scatter(%gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={1}
      %const.0 = f32[] constant(0)
      %zeros = f32[1024,1024] broadcast(%const.0), dimensions={}
      // effectively scalar predicate
      %scalarp = pred[] custom-call(), custom_call_target="something"
      %predicates = pred[1024,1024] broadcast(%scalarp), dimensions={}
      %select = f32[1024,1024] select(%predicates, %zeros, %reduce-scatter)
      %accumulation = f32[1024,1024] add(%select, %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024,4096], f32[1024,1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024,4096] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024,1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 4096], f32[1024,1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 4096] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 4096], f32[1024,1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool simplified_loop,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/true}.Run(
          module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);

  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  EXPECT_THAT(accumulation_buffer, op::Shape("f32[1024,4096]"));
  auto* moved_reduce_scatter = DynCast<HloReduceScatterInstruction>(
      find_op<HloOpcode::kReduceScatter>(entry));
  EXPECT_THAT(moved_reduce_scatter, op::Shape("f32[1024,1024]"));
  HloInstruction* add_delta_to_old_buffer = find_op<HloOpcode::kAdd>(entry);
  ASSERT_THAT(add_delta_to_old_buffer, NotNull());
  EXPECT_THAT(add_delta_to_old_buffer, op::Shape("f32[1024,1024]"));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       SelectReduceScatterAccumulateNotScalarPredicate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024,4096], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024,4096], f32[1024,1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024,4096] get-tuple-element(%param), index=2
      %gte.3 = f32[1024,1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024,1024] reduce-scatter(%gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={1}
      %const.0 = f32[] constant(0)
      %zeros = f32[1024,1024] broadcast(%const.0), dimensions={}
      %predicates = pred[1024,1024] custom-call(), custom_call_target="something"
      %select = f32[1024,1024] select(%predicates, %zeros, %reduce-scatter)
      %accumulation = f32[1024,1024] add(%select, %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024,4096], f32[1024,1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024,4096] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024,1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 4096], f32[1024,1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 4096] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 4096], f32[1024,1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool simplified_loop,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/true}.Run(
          module.get()));
  EXPECT_FALSE(simplified_loop);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleLoopCalls) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024, 1024] convert(bf16[1024, 1024] %all-reduce)
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %convert.1, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init.0 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      %while.0 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init.0), condition=%while_condition, body=%while_body
      %gte.3 = f32[1024, 1024] get-tuple-element(%while.0), index=3
      %while_init.1 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %gte.3)
      %while.1 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init.0), condition=%while_condition, body=%while_body
      ROOT %gte.4 = f32[1024, 1024] get-tuple-element((s32[], s32[], f32[1024, 1024], f32[1024, 1024])%while.1), index=3
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             Matches(op::While())),
            2);
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             Matches(op::AllReduce())),
            2);
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, RequireFlatWhileCallGraphFailure) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024, 1024] convert(bf16[1024, 1024] %all-reduce)
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %convert.1, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init.0 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      %while.0 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init.0), condition=%while_condition, body=%while_body
      %gte.3 = f32[1024, 1024] get-tuple-element(%while.0), index=3
      %while_init.1 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %gte.3)
      %while.1 = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init.0), condition=%while_condition, body=%while_body
      ROOT %gte.4 = f32[1024, 1024] get-tuple-element((s32[], s32[], f32[1024, 1024], f32[1024, 1024])%while.1), index=3
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHloModule));
    WhileLoopAllReduceCodeMotion pass(/*enable_reduce_scatter=*/false,
                                      /*run_setup_passes=*/false,
                                      /*require_flat_control_flow=*/false);
    EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));
  }
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHloModule));
    WhileLoopAllReduceCodeMotion pass(/*enable_reduce_scatter=*/false,
                                      /*run_setup_passes=*/false,
                                      /*require_flat_control_flow=*/true);
    EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
  }
}

TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleAllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction.0 {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %reduction.1 {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %gte.4 = bf16[1024, 1024] get-tuple-element(%param), index=4
      %gte.5 = bf16[1024, 1024] get-tuple-element(%param), index=5
      %all-reduce.0 = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.0
      %accumulation.0 = f32[1024, 1024] add(f32[1024, 1024] %all-reduce.0, f32[1024, 1024] %gte.3)
      %all-reduce.1 = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %gte.4), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.1
      %accumulation.1 = bf16[1024, 1024] add(bf16[1024, 1024] %all-reduce.1, bf16[1024, 1024] %gte.5)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.0, %gte.4, %accumulation.1)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %param.2 = bf16[1024, 1024] parameter(2)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer.0 = f32[1024, 1024] constant({...})
      %accumulation_buffer.1 = bf16[1024, 1024] constant({...})
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer.0, bf16[1024, 1024] %param.2, bf16[1024, 1024] %accumulation_buffer.1)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  // Both all-reduces should have been sinked.
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             Matches(op::AllReduce())),
            2);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleReduceScatterAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction.0 {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %reduction.1 {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024], bf16[4096, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024], bf16[4096, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %gte.4 = bf16[4096, 1024] get-tuple-element(%param), index=4
      %gte.5 = bf16[1024, 1024] get-tuple-element(%param), index=5
      %reduce-scatter.0 = f32[1024, 1024] reduce-scatter(f32[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.0, dimensions={0}
      %accumulation.0 = f32[1024, 1024] add(f32[1024, 1024] %reduce-scatter.0, f32[1024, 1024] %gte.3)
      %reduce-scatter.1 = bf16[1024, 1024] reduce-scatter(bf16[4096, 1024] %gte.4), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.1, dimensions={0}
      %accumulation.1 = bf16[1024, 1024] add(bf16[1024, 1024] %reduce-scatter.1, bf16[1024, 1024] %gte.5)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024], bf16[4096, 1024], bf16[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.0, %gte.4, %accumulation.1)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %param.2 = bf16[4096, 1024] parameter(2)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer.0 = f32[1024, 1024] constant({...})
      %accumulation_buffer.1 = bf16[1024, 1024] constant({...})
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024], bf16[4096, 1024], bf16[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer.0, bf16[4096, 1024] %param.2, bf16[1024, 1024] %accumulation_buffer.1)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024], bf16[4096, 1024], bf16[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool simplified_loop,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/true}.Run(
          module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  // Both reduce-scatters should have been sinked.
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));

  // Verify both accumulation buffers' shape has changed.
  constexpr std::array<std::pair<int64_t, absl::string_view>, 2> accum_buffers =
      {{
          {3, "f32[4096, 1024]"},
          {5, "bf16[4096, 1024]"},
      }};

  for (auto [index, shape] : accum_buffers) {
    HloInstruction* accumulation_buffer =
        transformed_while->mutable_operand(0)->mutable_operand(index);
    EXPECT_THAT(accumulation_buffer, op::Constant());
    EXPECT_THAT(accumulation_buffer, op::Shape(shape));
  }
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             Matches(op::ReduceScatter())),
            2);
}

TEST_F(WhileLoopAllReduceCodeMotionTest, MixMovableAllReduceWithNotMovable) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction.0 {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %reduction.1 {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %gte.4 = bf16[1024, 1024] get-tuple-element(%param), index=4
      %gte.5 = bf16[1024, 1024] get-tuple-element(%param), index=5
      %all-reduce.0 = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.0
      %accumulation.0 = f32[1024, 1024] add(f32[1024, 1024] %all-reduce.0, f32[1024, 1024] %gte.3)
      %all-reduce.1 = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %gte.4), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction.1
      %accumulation.1 = bf16[1024, 1024] add(bf16[1024, 1024] %all-reduce.1, bf16[1024, 1024] %gte.5)
      %add.0 = bf16[1024, 1024] add(bf16[1024, 1024] %accumulation.1, bf16[1024, 1024] %gte.4)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.0, %gte.4, %add.0)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %param.2 = bf16[1024, 1024] parameter(2)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer.0 = f32[1024, 1024] constant({...})
      %accumulation_buffer.1 = bf16[1024, 1024] constant({...})
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer.0, bf16[1024, 1024] %param.2, bf16[1024, 1024] %accumulation_buffer.1)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024], bf16[1024, 1024], bf16[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  // One all-reduce is movable and the other is not movable.
  EXPECT_EQ(absl::c_count_if(transformed_while->while_body()->instructions(),
                             Matches(op::AllReduce())),
            1);
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  EXPECT_EQ(absl::c_count_if(module->entry_computation()->instructions(),
                             Matches(op::AllReduce())),
            1);
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       DynamicSliceAllReduceDynamicUpdateSliceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.1, %gte.0), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[2, 1024, 1024] get-tuple-element(%param), index=3
      %offset-table = s32[8] constant({0, 0, 0, 0, 1, 1, 1, 1})
      %partition-id = u32[] partition-id()
      %offset-array = s32[1] dynamic-slice(%offset-table, %partition-id), dynamic_slice_sizes={1}
      %offset = s32[] reshape(%offset-array)
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3},{4,5,6,7}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024, 1024] convert(bf16[1024, 1024] %all-reduce)
      %reshape = f32[1,1024, 1024] reshape(f32[1024, 1024] %convert.1)
      %constant.2 = s32[] constant(0)
      %dynamic-slice = f32[1,1024,1024] dynamic-slice(f32[2, 1024, 1024] %gte.3, s32[] %offset, s32[] %constant.2, s32[] %constant.2), dynamic_slice_sizes={1, 1024, 1024}
      %accumulation = f32[1,1024,1024] add(f32[1, 1024, 1024] %reshape, f32[1, 1024, 1024] %dynamic-slice)
      %dynamic-update-slice = f32[2,1024,1024] dynamic-update-slice(f32[2, 1024, 1024] %gte.3, f32[1, 1024, 1024]  %accumulation, s32[] %offset, s32[] %constant.2, s32[] %constant.2)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.1, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) tuple(s32[] %gte.0, s32[] %increment_iteration, f32[1024, 1024] %gte.2, f32[2, 1024, 1024] %dynamic-update-slice)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = f32[1024, 1024] parameter(0)
      %constant.0 = s32[] constant(8)
      %constant.1 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[2, 1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) tuple(s32[] %constant.0, s32[] %constant.1, f32[1024, 1024] %param.0, f32[2, 1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHloModule, /*replica_count=*/1,
                                   /*num_partitions=*/8));
  module->mutable_config().set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);

  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  HloAllReduceInstruction* moved_all_reduce =
      DynCast<HloAllReduceInstruction>(find_op<HloOpcode::kAllReduce>(entry));
  EXPECT_THAT(moved_all_reduce, op::Shape("bf16[2, 1024, 1024]"));

  HloInstruction* add_delta_to_old_buffer = find_op<HloOpcode::kAdd>(entry);
  ASSERT_THAT(add_delta_to_old_buffer, NotNull());
  EXPECT_THAT(add_delta_to_old_buffer, op::Shape("f32[2, 1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(0),
              op::Shape("f32[2, 1024, 1024]"));
  EXPECT_THAT(add_delta_to_old_buffer->operand(1),
              op::Shape("f32[2, 1024, 1024]"));
}

// This test is almost the same as the one above but we change the all-reduce
// replica groups to make the dynamic-slice indices not replicated within each
// replica group
TEST_F(WhileLoopAllReduceCodeMotionTest,
       DynamicSliceAllReduceDynamicUpdateSliceAccumulateNotMoved) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.1, %gte.0), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[2, 1024, 1024] get-tuple-element(%param), index=3
      %offset-table = s32[8] constant({0, 0, 0, 0, 1, 1, 1, 1})
      %partition-id = u32[] partition-id()
      %offset-array = s32[1] dynamic-slice(%offset-table, %partition-id), dynamic_slice_sizes={1}
      %offset = s32[] reshape(%offset-array)
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,2,4,6},{1,3,5,7}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024, 1024] convert(bf16[1024, 1024] %all-reduce)
      %reshape = f32[1,1024, 1024] reshape(f32[1024, 1024] %convert.1)
      %constant.2 = s32[] constant(0)
      %dynamic-slice = f32[1,1024,1024] dynamic-slice(f32[2, 1024, 1024] %gte.3, s32[] %offset, s32[] %constant.2, s32[] %constant.2), dynamic_slice_sizes={1, 1024, 1024}
      %accumulation = f32[1,1024,1024] add(f32[1, 1024, 1024] %reshape, f32[1, 1024, 1024] %dynamic-slice)
      %dynamic-update-slice = f32[2,1024,1024] dynamic-update-slice(f32[2, 1024, 1024] %gte.3, f32[1, 1024, 1024]  %accumulation, s32[] %offset, s32[] %constant.2, s32[] %constant.2)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.1, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) tuple(s32[] %gte.0, s32[] %increment_iteration, f32[1024, 1024] %gte.2, f32[2, 1024, 1024] %dynamic-update-slice)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = f32[1024, 1024] parameter(0)
      %constant.0 = s32[] constant(8)
      %constant.1 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[2, 1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) tuple(s32[] %constant.0, s32[] %constant.1, f32[1024, 1024] %param.0, f32[2, 1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[2, 1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHloModule, /*replica_count=*/1,
                                   /*num_partitions=*/8));
  module->mutable_config().set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
}

// This test checks the add(transpose(reduce-scatter()), buffer) case
// code motions when setup passes are enabled.
TEST_F(WhileLoopAllReduceCodeMotionTest, ReduceScatterTransposeAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024, 1024] reduce-scatter(f32[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %transpose.0 = f32[1024,1024] transpose(%reduce-scatter), dimensions={1,0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %transpose.0, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/true}
                                                  .Run(module.get())));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  // Verify that the accumulation buffer's shape changed.
  EXPECT_THAT(accumulation_buffer, op::Shape("f32[1024, 4096]"));
  auto* moved_reduce_scatter = DynCast<HloReduceScatterInstruction>(
      find_op<HloOpcode::kReduceScatter>(entry));
  ASSERT_THAT(moved_reduce_scatter, NotNull());
  EXPECT_THAT(moved_reduce_scatter->operand(0), op::GetTupleElement());
  EXPECT_EQ(DynCast<HloGetTupleElementInstruction>(
                moved_reduce_scatter->mutable_operand(0))
                ->tuple_index(),
            3);
  EXPECT_THAT(moved_reduce_scatter, op::ReplicaGroups({{0, 1, 2, 3}}));
  EXPECT_FALSE(moved_reduce_scatter->constrain_layout());
  EXPECT_TRUE(moved_reduce_scatter->use_global_device_ids());
  HloComputation* reduction_computation =
      module->GetComputationWithName("reduction");
  ASSERT_THAT(reduction_computation, NotNull());
  EXPECT_EQ(moved_reduce_scatter->to_apply(), reduction_computation);
}

// This test checks the add(transose(reduce-scatter()), buffer) case
// does not code motion when setup passes are disabled.
TEST_F(WhileLoopAllReduceCodeMotionTest,
       ReduceScatterTransposeAccumulateNoMotion) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %reduce-scatter = f32[1024, 1024] reduce-scatter(f32[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %transpose.0 = f32[1024,1024] transpose(%reduce-scatter), dimensions={1,0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %reduce-scatter, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/false}
                                                  .Run(module.get())));
  ASSERT_FALSE(simplified_loop);
}

// This test checks the add(transpose(convert(reduce-scatter())), buffer) case
// code motions when setup passes are enabled.
TEST_F(WhileLoopAllReduceCodeMotionTest,
       ReduceScatterTransposeConvertAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[4096, 1024] convert(f32[4096, 1024] %gte.2)
      %reduce-scatter = bf16[1024, 1024] reduce-scatter(bf16[4096, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %convert.1 = f32[1024,1024] convert(bf16[1024, 1024] %reduce-scatter)
      %transpose.0 = f32[1024,1024] transpose(%convert.1), dimensions={1,0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %transpose.0, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/true}
                                                  .Run(module.get())));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  // Verify that the accumulation buffer's shape changed.
  EXPECT_THAT(accumulation_buffer, op::Shape("f32[1024, 4096]"));
  auto* moved_reduce_scatter = DynCast<HloReduceScatterInstruction>(
      find_op<HloOpcode::kReduceScatter>(entry));
  ASSERT_THAT(moved_reduce_scatter, NotNull());
  EXPECT_THAT(moved_reduce_scatter->operand(0), op::GetTupleElement());
  EXPECT_EQ(DynCast<HloGetTupleElementInstruction>(
                moved_reduce_scatter->mutable_operand(0))
                ->tuple_index(),
            3);
  EXPECT_THAT(moved_reduce_scatter, op::ReplicaGroups({{0, 1, 2, 3}}));
  EXPECT_FALSE(moved_reduce_scatter->constrain_layout());
  EXPECT_TRUE(moved_reduce_scatter->use_global_device_ids());
  HloComputation* reduction_computation =
      module->GetComputationWithName("reduction");
  ASSERT_THAT(reduction_computation, NotNull());
  EXPECT_EQ(moved_reduce_scatter->to_apply(), reduction_computation);
}

// This test checks the add(transpose(convert(reduce-scatter())), buffer) case
// does not code motion when setup passes are disabled.
TEST_F(WhileLoopAllReduceCodeMotionTest,
       ReduceScatterTransposeConvertDisabledAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[4096, 1024] convert(f32[4096, 1024] %gte.2)
      %reduce-scatter = bf16[1024, 1024] reduce-scatter(bf16[4096, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %convert.1 = f32[1024,1024] convert(bf16[1024, 1024] %reduce-scatter)
      %transpose.0 = f32[1024,1024] transpose(%reduce-scatter), dimensions={1,0}
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %transpose.0, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/false}
                                                  .Run(module.get())));
  ASSERT_FALSE(simplified_loop);
}

// This test checks the add((convert(reduce-scatter()), buffer) case
// code motions when setup passes are enabled.
TEST_F(WhileLoopAllReduceCodeMotionTest, ReduceScatterConvertAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_reduce_scatter

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], bf16[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], bf16[4096, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = bf16[4096, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %reduce-scatter = bf16[1024, 1024] reduce-scatter(bf16[4096, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction, dimensions={0}
      %convert.1 = f32[1024,1024] convert(bf16[1024, 1024] %reduce-scatter)
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %convert.1, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], bf16[4096, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = bf16[4096, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], bf16[4096, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, bf16[4096, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], bf16[4096, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/true}
                                                  .Run(module.get())));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::ReduceScatter())));
  HloInstruction* accumulation_buffer =
      transformed_while->mutable_operand(0)->mutable_operand(3);
  EXPECT_THAT(accumulation_buffer, op::Constant());
  // Verify that the accumulation buffer's shape changed.
  EXPECT_THAT(accumulation_buffer, op::Shape("f32[4096, 1024]"));
  auto* moved_reduce_scatter = DynCast<HloReduceScatterInstruction>(
      find_op<HloOpcode::kReduceScatter>(entry));
  ASSERT_THAT(moved_reduce_scatter, NotNull());
  EXPECT_THAT(moved_reduce_scatter->operand(0), op::GetTupleElement());
  EXPECT_EQ(DynCast<HloGetTupleElementInstruction>(
                moved_reduce_scatter->mutable_operand(0))
                ->tuple_index(),
            3);
  EXPECT_THAT(moved_reduce_scatter, op::ReplicaGroups({{0, 1, 2, 3}}));
  EXPECT_FALSE(moved_reduce_scatter->constrain_layout());
  EXPECT_TRUE(moved_reduce_scatter->use_global_device_ids());
  EXPECT_EQ(moved_reduce_scatter->to_apply()
                ->root_instruction()
                ->shape()
                .element_type(),
            F32);
}

// This test checks the add((convert(all-reduce()), buffer) case
// code motions when setup passes are enabled.
TEST_F(WhileLoopAllReduceCodeMotionTest, AllReduceConvertAccumulateUse) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %convert.0 = bf16[1024, 1024] convert(f32[1024, 1024] %gte.2)
      %all-reduce = bf16[1024, 1024] all-reduce(bf16[1024, 1024] %convert.0), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %convert.1 = f32[1024,1024] convert(bf16[1024, 1024] %all-reduce)
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %convert.1, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body
      %gte_while = f32[1024, 1024] get-tuple-element((s32[], s32[], f32[1024, 1024], f32[1024, 1024]) %while), index=3
      ROOT %multiply = f32[1024, 1024] multiply(f32[1024, 1024] %gte_while, f32[1024, 1024] %param.1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop, (WhileLoopAllReduceCodeMotion{
                                                 /*enable_reduce_scatter=*/true,
                                                 /*run_setup_passes=*/true}
                                                  .Run(module.get())));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);

  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  HloInstruction* new_root = module->entry_computation()->root_instruction();
  ASSERT_THAT(new_root, op::Multiply());
  EXPECT_THAT(new_root->operand(0), op::Add());
}

// Test single all reduce and single dynamic update slice.
TEST_F(WhileLoopAllReduceCodeMotionTest, SingleAllReduceDUS) {
  constexpr absl::string_view kHloModule = R"(
    HloModule single_all_reduce_dus

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant(0), f32[256,256] parameter(0), f32[16] parameter(1))
      ROOT %while = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[ar:.+]] = f32[16]{0} all-reduce(%[[gte]]){{.*}}, to_apply=%reduction
    CHECK: tuple({{.+}}, {{.+}}, %[[ar]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

// Test single all reduce with convert and multiple dynamic update slices.
TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleDUSAndConvert) {
  constexpr absl::string_view kHloModule = R"(
    HloModule multiple_dus_and_convert

    %reduction {
      ROOT %min = f16[] minimum(f16[] parameter(0), f16[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f16[256,256], f32[1,64], f32[16,64]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f16[256,256], f32[1,64], f32[16,64]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f16[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[1,64] get-tuple-element(%param), index=2
      %gte.3 = f32[16,64] get-tuple-element(%param), index=3
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f16[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %slice.0 = f32[1,1] slice(%gte.2), slice={[0:1],[0:1]}
      %slice.1 = f32[1,63] slice(%gte.2), slice={[0:1],[1:64]}
      %concat = f32[1,64] concatenate(%slice.1, %slice.0), dimensions={1}
      %min.local = f16[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %min.global = f16[] all-reduce(%min.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %convert = f32[] convert(%min.global)
      %update = f32[1,1] reshape(%convert)
      %zero = s32[] constant(0)
      %dus1 = f32[1,64] dynamic-update-slice(%concat, %update, %zero, %zero)
      %dus2 = f32[16,64] dynamic-update-slice(%gte.3, %dus1, %gte.0, %zero)
      ROOT %loop_result = (s32[], f16[256,256], f32[1,64], f32[16,64]) tuple(%next, %dot, %gte.2, %dus2)
    }

    ENTRY %main {
      %param.0 = f16[256,256] parameter(0)
      %param.1 = f32[1,64] parameter(1)
      %param.2 = f32[16,64] parameter(2)
      %while_init = (s32[], f16[256,256], f32[1,64], f32[16,64]) tuple(s32[] constant(0), %param.0, %param.1, %param.2)
      ROOT %while = (s32[], f16[256,256], f32[1,64], f32[16,64]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte:.+]] = f32[16,64]{1,0} get-tuple-element(%[[while]]), index=3
    CHECK: %[[slice:.+]] = f32[16,1]{1,0} slice(%[[gte]]), slice={[0:16], [0:1]}
    CHECK: %[[conv:.+]] = f16[16,1]{1,0} convert(%[[slice]])
    CHECK: %[[ar:.+]] = f16[16,1]{1,0} all-reduce(%[[conv]]){{.*}}, to_apply=%reduction
    CHECK: %[[update:.+]] = f32[16,1]{1,0} convert(%[[ar]])
    CHECK: %[[zero:.+]] = s64[] constant(0)
    CHECK: %[[dus:.+]] = f32[16,64]{1,0} dynamic-update-slice(%[[gte]], %[[update]], %[[zero]], %[[zero]])
    CHECK: tuple({{.+}}, {{.+}}, {{.+}}, %[[dus]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

// Test multiple all-reduce ops with different types.
TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleAllReduceDifferentTypes) {
  constexpr absl::string_view kHloModule = R"(
    HloModule multiple_all_reduce_different_types

    %reduction_add {
      ROOT %add = f32[] add(f32[] parameter(0), f32[] parameter(1))
    }
    %reduction_mul {
      ROOT %mul = f32[] multiply(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %gte.3 = f32[16] get-tuple-element(%param), index=3
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %add.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction_add
      %add.global = f32[] all-reduce(%add.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction_add
      %add.update = f32[1] reshape(%add.global)
      %dus1 = f32[16] dynamic-update-slice(%gte.2, %add.update, %gte.0)
      %mul.local = f32[] reduce(%dot, f32[] constant(1)), dimensions={0,1}, to_apply=%reduction_mul
      %mul.global = f32[] all-reduce(%mul.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction_mul
      %mul.update = f32[1] reshape(%mul.global)
      %dus2 = f32[16] dynamic-update-slice(%gte.3, %mul.update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16], f32[16]) tuple(%next, %dot, %dus1, %dus2)
    }

    ENTRY %main {
      %param.0 = f32[256,256] parameter(0)
      %param.1 = f32[16] parameter(1)
      %while_init = (s32[], f32[256,256], f32[16], f32[16]) tuple(s32[] constant(0), %param.0, %param.1, %param.1)
      ROOT %while = (s32[], f32[256,256], f32[16], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte2:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[ar2:.+]] = f32[16]{0} all-reduce(%[[gte2]]){{.*}}, to_apply=%reduction_add
    CHECK: %[[gte3:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=3
    CHECK: %[[ar3:.+]] = f32[16]{0} all-reduce(%[[gte3]]){{.*}}, to_apply=%reduction_mul
    CHECK: tuple({{.+}}, {{.+}}, %[[ar2]], %[[ar3]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

// Test multiple while ops calling the same computation.
TEST_F(WhileLoopAllReduceCodeMotionTest, MultipleWhileOps) {
  constexpr absl::string_view kHloModule = R"(
    HloModule multiple_while_ops

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition.0 {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body.0 {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    %while_condition.1 {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body.1 {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant(0), f32[256,256] parameter(0), f32[16] parameter(1))
      %while.0 = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition.0, body=%while_body.0
      %res.0 = f32[16] get-tuple-element(%while.0), index=2
      %while.1 = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition.1, body=%while_body.1
      %res.1 = f32[16] get-tuple-element(%while.1), index=2
      ROOT %out = (f32[16], f32[16]) tuple(%res.0, %res.1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while0:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[res0:.+]] = f32[16]{0} get-tuple-element(%[[while0]]), index=2
    CHECK: %[[ar0:.+]] = f32[16]{0} all-reduce(%[[res0]]){{.*}}, to_apply=%reduction
    CHECK: %[[while1:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[res1:.+]] = f32[16]{0} get-tuple-element(%[[while1]]), index=2
    CHECK: %[[ar1:.+]] = f32[16]{0} all-reduce(%[[res1]]){{.*}}, to_apply=%reduction
  )"),
              absl_testing::IsOkAndHolds(true));
}

// Test single all reduce with reverse indexing.
TEST_F(WhileLoopAllReduceCodeMotionTest, ReverseIndexing) {
  constexpr absl::string_view kHloModule = R"(
    HloModule reverse_indexing

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %index = s32[] subtract(s32[] constant(15), %gte.0)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %index)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant(0), f32[256,256] parameter(0), f32[16] parameter(1))
      ROOT %while = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[ar:.+]] = f32[16]{0} all-reduce(%[[gte]]){{.*}}, to_apply=%reduction
    CHECK: tuple({{.+}}, {{.+}}, %[[ar]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

// Test that only the loop induction variable may be used for indexing.
TEST_F(WhileLoopAllReduceCodeMotionTest, InvalidIndexing) {
  constexpr absl::string_view kHloModule = R"(
    HloModule invalid_indexing

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16], s32[]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16], s32[]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %gte.3 = s32[] get-tuple-element(%param), index=3
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.3)
      ROOT %loop_result = (s32[], f32[256,256], f32[16], s32[]) tuple(%next, %dot, %dus, %gte.3)
    }

    ENTRY %main {
      %param.0 = f32[256,256] parameter(0)
      %param.1 = f32[16] parameter(1)
      %while_init = (s32[], f32[256,256], f32[16], s32[]) tuple(s32[] constant(0), %param.0, %param.1, s32[] parameter(2))
      ROOT %while = (s32[], f32[256,256], f32[16], s32[]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

// Test that updates do not overlap (update size is 1).
TEST_F(WhileLoopAllReduceCodeMotionTest, OverlappingUpdates) {
  constexpr absl::string_view kHloModule = R"(
    HloModule overlapping_updates

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[2,256], f32[17]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[2,256], f32[17]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[2,256] get-tuple-element(%param), index=1
      %gte.2 = f32[17] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %transform = f32[2,256] add(%gte.1, %gte.1)
      %max.local = f32[2] reduce(%transform, f32[] constant(0)), dimensions={1}, to_apply=%reduction
      %max.global = f32[2] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %dus = f32[17] dynamic-update-slice(%gte.2, %max.global, %gte.0)
      ROOT %loop_result = (s32[], f32[2,256], f32[17]) tuple(%next, %transform, %dus)
    }

    ENTRY %main {
      %param.0 = f32[2,256] parameter(0)
      %param.1 = f32[17] parameter(1)
      %while_init = (s32[], f32[2,256], f32[17]) tuple(s32[] constant(0), %param.0, %param.1)
      ROOT %while = (s32[], f32[2,256], f32[17]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

// Test that only simple range loops are supported (start=0, step=1).
class AllReduceCodeMotionLoopTest
    : public WhileLoopAllReduceCodeMotionTest,
      public ::testing::WithParamInterface<std::tuple<int, int>> {};

TEST_P(AllReduceCodeMotionLoopTest, InvalidLoop) {
  const auto& [start, step] = GetParam();
  std::string hlo_module = absl::Substitute(R"(
    HloModule invalid_loop

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant($1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant($0), f32[256,256] parameter(0), f32[16] parameter(1))
      ROOT %while = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )",
                                            start, step);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_module));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

INSTANTIATE_TEST_SUITE_P(
    AllReduceCodeMotionLoopTestInputs, AllReduceCodeMotionLoopTest,
    ::testing::Values(std::make_tuple(/*start=*/1, /*step=*/1),
                      std::make_tuple(/*start=*/0, /*step=*/2)));

// Test that users of all-reduce prevent code motion.
class AllReduceCodeMotionUserTest
    : public WhileLoopAllReduceCodeMotionTest,
      public ::testing::WithParamInterface<std::string> {};

TEST_P(AllReduceCodeMotionUserTest, UserPreventsCodeMotion) {
  // Extract shape, op and optional init.
  std::vector<std::string> shape_and_op =
      absl::StrSplit(GetParam(), absl::MaxSplits(' ', 1));
  absl::string_view shape = shape_and_op[0];
  std::vector<std::string> op_and_init =
      absl::StrSplit(shape_and_op[1], absl::MaxSplits(" = ", 1));
  absl::string_view op = op_and_init[0];
  std::string init;
  if (op_and_init.size() > 1) {
    init = absl::Substitute("$0 = $1 $2", op, shape, op_and_init[1]);
  }

  std::string hlo_module = absl::Substitute(R"(
    HloModule user_prevents_code_motion

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16], $0) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16], $0) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      $2  // optional user init
      ROOT %loop_result = (s32[], f32[256,256], f32[16], $0) tuple(%next, %dot, %dus, $1)  // add user to the result tuple
    }

    ENTRY %main {
      %param.0 = f32[256,256] parameter(0)
      %param.1 = f32[16] parameter(1)
      %while_init = (s32[], f32[256,256], f32[16], $0) tuple(s32[] constant(0), %param.0, %param.1, $0 parameter(2))
      ROOT %while = (s32[], f32[256,256], f32[16], $0) while(%while_init), condition=%while_condition, body=%while_body
    }
  )",
                                            shape, op, init);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_module));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

INSTANTIATE_TEST_SUITE_P(
    AllReduceCodeMotionUserTestInputs, AllReduceCodeMotionUserTest,
    ::testing::Values("f32[] %max.global", "f32[1] %update", "f32[16] %dus",
                      "f32[16] %gte.2",
                      "f32[16] %other = get-tuple-element(%param), index=2"));

// Test that users of all-reduce in the loop condition prevent code motion.
TEST_F(WhileLoopAllReduceCodeMotionTest, LoopConditionUserPreventsCodeMotion) {
  constexpr absl::string_view kHloModule = R"(
    HloModule loop_condition_user_prevents_code_motion

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      %bad.user = f32[16] get-tuple-element(%param), index=2
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant(0), f32[256,256] parameter(0), f32[16] parameter(1))
      ROOT %while = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

// Test that reduce-scatter and dynamic-update-slice prevent code motion.
TEST_F(WhileLoopAllReduceCodeMotionTest, ReduceScatterAndDUSPreventCodeMotion) {
  constexpr absl::string_view kHloModule = R"(
    add {
      ROOT add = f32[] add(f32[] parameter(0), f32[] parameter(1))
    }

    condition {
      param = (s32[], f32[4,128], f32[512]) parameter(0)
      indvar = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT result = pred[] compare(indvar, limit), direction=LT
    }

    body {
      param = (s32[], f32[4,128], f32[512]) parameter(0)
      indvar = s32[] get-tuple-element(param), index=0
      buffer = f32[4,128] get-tuple-element(param), index=1
      input = f32[512] get-tuple-element(param), index=2

      one = s32[] constant(1)
      next_indvar = s32[] add(indvar, one)

      rs = f32[128] reduce-scatter(input), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, dimensions={0}, to_apply=add

      update = f32[1,128] reshape(rs)
      zero = s32[] constant(0)
      buffer_updated = f32[4,128] dynamic-update-slice(buffer, update, indvar, zero)

      ROOT tuple = (s32[], f32[4,128], f32[512]) tuple(next_indvar, buffer_updated, input)
    }

    ENTRY entry {
      p0 = f32[512] parameter(0)
      p1 = f32[4,128] parameter(1)
      c0 = s32[] constant(0)

      init = (s32[], f32[4,128], f32[512]) tuple(c0, p1, p0)
      loop = (s32[], f32[4,128], f32[512]) while(init), condition=condition, body=body

      ROOT result = f32[4,128] get-tuple-element(loop), index=1
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass(/*enable_reduce_scatter=*/true);
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

// Test that both dynamic update slice and accumulation are supported.
TEST_F(WhileLoopAllReduceCodeMotionTest, ComputationWithDUSAndAccumulation) {
  constexpr absl::string_view kHloModule = R"(
    HloModule computation_with_dus_and_accumulation

    %reduction {
      ROOT %add = f32[] add(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16], f32[256]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16], f32[256]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %gte.3 = f32[256] get-tuple-element(%param), index=3
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %add.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %add.global = f32[] all-reduce(%add.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%add.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      %acc.local = f32[256] reduce(%dot, f32[] constant(0)), dimensions={1}, to_apply=%reduction
      %acc.global = f32[256] all-reduce(%acc.local), channel_id=2, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %acc.loop = f32[256] add(%gte.3, %acc.global)
      ROOT %loop_result = (s32[], f32[256,256], f32[16], f32[256]) tuple(%next, %dot, %dus, %acc.loop)
    }

    ENTRY %main {
      %param.0 = f32[256,256] parameter(0)
      %param.1 = f32[16] parameter(1)
      %accumulator = f32[256] parameter(2)
      %while_init = (s32[], f32[256,256], f32[16], f32[256]) tuple(s32[] constant(0), %param.0, %param.1, %accumulator)
      ROOT %while = (s32[], f32[256,256], f32[16], f32[256]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte2:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[ar2:.+]] = f32[16]{0} all-reduce(%[[gte2]]){{.*}}, to_apply=%reduction
    CHECK: %[[acc:.+]] = f32[256]{0} parameter(2)
    CHECK: %[[gte3:.+]] = f32[256]{0} get-tuple-element(%[[while]]), index=3
    CHECK: %[[ar3:.+]] = f32[256]{0} all-reduce(%[[gte3]]){{.*}}, to_apply=%reduction
    CHECK: %[[add:.+]] = f32[256]{0} add(%[[acc]], %[[ar3]])
    CHECK: tuple({{.+}}, {{.+}}, %[[ar2]], %[[add]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       DusHoistPermittedWhenUnrelatedGteSharesIndex) {
  constexpr absl::string_view kHloModule = R"(
    HloModule dus_with_unrelated_gte_same_index

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %indvar = s32[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s32[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[256,256], f32[16]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[256,256] get-tuple-element(%param), index=1
      %gte.2 = f32[16] get-tuple-element(%param), index=2
      %te = (f32[], f32[], f32[16]) custom-call(), custom_call_target="te_op"
      %decoy = f32[16] get-tuple-element(%te), index=2
      %next = s32[] add(%gte.0, s32[] constant(1))
      %dot = f32[256,256] dot(%gte.1, %gte.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %max.local = f32[] reduce(%dot, f32[] constant(0)), dimensions={0,1}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1] reshape(%max.global)
      %dus = f32[16] dynamic-update-slice(%gte.2, %update, %gte.0)
      ROOT %loop_result = (s32[], f32[256,256], f32[16]) tuple(%next, %dot, %dus)
    }

    ENTRY %main {
      %while_init = (s32[], f32[256,256], f32[16]) tuple(s32[] constant(0), f32[256,256] parameter(0), f32[16] parameter(1))
      ROOT %while = (s32[], f32[256,256], f32[16]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte:.+]] = f32[16]{0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[ar:.+]] = f32[16]{0} all-reduce(%[[gte]]){{.*}}, to_apply=%reduction
    CHECK: tuple({{.+}}, {{.+}}, %[[ar]])
    CHECK-NOT: all-reduce
  )"),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, LargeOffsetDUS) {
  constexpr absl::string_view kHloModule = R"hlo(
    HloModule large_offset_dus

    %reduction {
      ROOT %max = f32[] maximum(f32[] parameter(0), f32[] parameter(1))
    }

    %while_condition {
      %param = (s64[], f32[16], f32[16,3000000000]) parameter(0)
      %indvar = s64[] get-tuple-element(%param), index=0
      ROOT %result = pred[] compare(%indvar, s64[] constant(16)), direction=LT
    }

    %while_body {
      %param = (s64[], f32[16], f32[16,3000000000]) parameter(0)
      %gte.0 = s64[] get-tuple-element(%param), index=0
      %gte.1 = f32[16] get-tuple-element(%param), index=1
      %gte.2 = f32[16,3000000000] get-tuple-element(%param), index=2
      %next = s64[] add(%gte.0, s64[] constant(1))
      %max.local = f32[] reduce(%gte.1, f32[] constant(0)), dimensions={0}, to_apply=%reduction
      %max.global = f32[] all-reduce(%max.local), channel_id=1, replica_groups=[1,4]<=[4], use_global_device_ids=true, to_apply=%reduction
      %update = f32[1,1] reshape(%max.global)
      %col_offset = s64[] constant(2500000000)
      %dus = f32[16,3000000000] dynamic-update-slice(%gte.2, %update, %gte.0, %col_offset)
      ROOT %loop_result = (s64[], f32[16], f32[16,3000000000]) tuple(%next, %gte.1, %dus)
    }

    ENTRY %main {
      %while_init = (s64[], f32[16], f32[16,3000000000]) tuple(s64[] constant(0), f32[16] parameter(0), f32[16,3000000000] parameter(1))
      ROOT %while = (s64[], f32[16], f32[16,3000000000]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  WhileLoopAllReduceCodeMotion pass;
  ASSERT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());

  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[while:.+]] = ({{.+}}) while({{.+}})
    CHECK: %[[gte:.+]] = f32[16,3000000000]{1,0} get-tuple-element(%[[while]]), index=2
    CHECK: %[[slice:.+]] = f32[16,1]{1,0} slice(%[[gte]]), slice={[0:16], [2500000000:2500000001]}
    CHECK: %[[ar:.+]] = f32[16,1]{1,0} all-reduce(%[[slice]]){{.*}}, to_apply=%reduction
    CHECK: %[[zero:.+]] = s64[] constant(0)
    CHECK: %[[offset:.+]] = s64[] constant(2500000000)
    CHECK: %[[dus:.+]] = f32[16,3000000000]{1,0} dynamic-update-slice(%[[gte]], %[[ar]], %[[zero]], %[[offset]])
    CHECK: tuple({{.+}}, {{.+}}, %[[dus]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, NestedAllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule nested_all_reduce_accumulate

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %inner_condition {
      %param = (s32[], s32[], f32[64, 64], f32[64, 64]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %inner_body {
      %param = (s32[], s32[], f32[64, 64], f32[64, 64]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[64, 64] get-tuple-element(%param), index=2
      %gte.3 = f32[64, 64] get-tuple-element(%param), index=3
      %all-reduce = f32[64, 64] all-reduce(f32[64, 64] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %accumulation = f32[64, 64] add(f32[64, 64] %all-reduce, f32[64, 64] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[64, 64], f32[64, 64]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    %outer_condition {
      %param = (s32[], s32[], s32[], f32[64, 64], f32[64, 64]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %outer_body {
      %param = (s32[], s32[], s32[], f32[64, 64], f32[64, 64]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = s32[] get-tuple-element(%param), index=2
      %gte.3 = f32[64, 64] get-tuple-element(%param), index=3
      %gte.4 = f32[64, 64] get-tuple-element(%param), index=4
      %inner_init = (s32[], s32[], f32[64, 64], f32[64, 64]) tuple(s32[] constant(0), s32[] %gte.2, f32[64, 64] %gte.3, f32[64, 64] %gte.4)
      %inner_while = (s32[], s32[], f32[64, 64], f32[64, 64]) while(%inner_init), condition=%inner_condition, body=%inner_body
      %inner_result = f32[64, 64] get-tuple-element(%inner_while), index=3
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], s32[], f32[64, 64], f32[64, 64]) tuple(%increment_iteration, %gte.1, %gte.2, %gte.3, %inner_result)
    }

    ENTRY nested_all_reduce_accumulate {
      %param.0 = s32[] parameter(0)
      %param.1 = s32[] parameter(1)
      %param.2 = f32[64, 64] parameter(2)
      %constant.0 = s32[] constant(0)
      %constant.1 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[64, 64] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], s32[], f32[64, 64], f32[64, 64]) tuple(s32[] %constant.0, s32[] %param.0, s32[] %param.1, f32[64, 64] %param.2, f32[64, 64] %accumulation_buffer)
      ROOT %while = (s32[], s32[], s32[], f32[64, 64], f32[64, 64]) while(%while_init), condition=%outer_condition, body=%outer_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(changed);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());

  HloComputation* entry = module->entry_computation();
  HloInstruction* outer_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(outer_while, NotNull());
  EXPECT_THAT(outer_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));

  HloInstruction* inner_while =
      find_op<HloOpcode::kWhile>(outer_while->while_body());
  ASSERT_THAT(inner_while, NotNull());
  EXPECT_THAT(inner_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));

  std::vector<HloInstruction*> entry_all_reduces;
  absl::c_copy_if(entry->instructions(), std::back_inserter(entry_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(entry_all_reduces, SizeIs(1));
  EXPECT_THAT(entry_all_reduces[0]->operand(0), op::GetTupleElement());

  EXPECT_THAT(RunFileCheck(entry->ToString(), R"(
    CHECK: %[[outer:.+]] = ({{.+}}) while({{.+}}), condition=%outer_condition, body=%outer_body
    CHECK-NOT: all-reduce
    CHECK: %[[gte:.+]] = f32[64,64]{1,0} get-tuple-element(%[[outer]]), index=4
    CHECK: %[[ar:.+]] = f32[64,64]{1,0} all-reduce(%[[gte]])
    CHECK: %[[add:.+]] = f32[64,64]{1,0} add({{.+}}, %[[ar]])
    CHECK: tuple({{.+}}, {{.+}}, {{.+}}, {{.+}}, %[[add]])
  )"),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       ScalarAllReduceStaysInBodyWhenUsedAsScalingFactor) {
  constexpr absl::string_view kHloModule = R"(
    HloModule ar_with_scalar_multiply_correctness

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %scalar_reduction {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(s32[] %x, s32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[128,128], f32[128,128], s32[]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[128,128], f32[128,128], s32[]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[128,128] get-tuple-element(%param), index=2
      %gte.3 = f32[128,128] get-tuple-element(%param), index=3
      %gte.4 = s32[] get-tuple-element(%param), index=4
      %grad1 = f32[128,128] multiply(f32[128,128] %gte.2, f32[128,128] %gte.2)
      %all-reduce.1 = f32[128,128] all-reduce(f32[128,128] %grad1), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %count = s32[] constant(1)
      %all-reduce.scalar = s32[] all-reduce(s32[] %count), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%scalar_reduction
      %scalar.f32 = f32[] convert(s32[] %all-reduce.scalar)
      %scalar.bcast = f32[128,128] broadcast(f32[] %scalar.f32), dimensions={}
      %scaled.grad1 = f32[128,128] multiply(f32[128,128] %all-reduce.1, f32[128,128] %scalar.bcast)
      %accumulation.1 = f32[128,128] add(f32[128,128] %scaled.grad1, f32[128,128] %gte.3)
      %accumulation.scalar = s32[] add(s32[] %all-reduce.scalar, s32[] %gte.4)
      %constant.1 = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant.1)
      ROOT %loop_result = (s32[], s32[], f32[128,128], f32[128,128], s32[]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.1, %accumulation.scalar)
    }

    ENTRY ar_with_scalar_multiply_correctness {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[128,128] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[128,128] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %scalar_buffer_init = s32[] constant(0)
      %while_init = (s32[], s32[], f32[128,128], f32[128,128], s32[]) tuple(%constant.0, %param.0, %param.1, %accumulation_buffer, %scalar_buffer_init)
      ROOT %while = (s32[], s32[], f32[128,128], f32[128,128], s32[]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  HloComputation* body = transformed_while->while_body();
  std::vector<HloInstruction*> body_all_reduces;
  absl::c_copy_if(body->instructions(), std::back_inserter(body_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(body_all_reduces, SizeIs(1));
  EXPECT_THAT(body_all_reduces[0], op::Shape("s32[]"));
  std::vector<HloInstruction*> entry_all_reduces;
  absl::c_copy_if(entry->instructions(), std::back_inserter(entry_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(entry_all_reduces, SizeIs(1));
  EXPECT_THAT(entry_all_reduces[0], op::Shape("f32[128,128]"));
  EXPECT_THAT(
      body->instructions(),
      Contains(op::Multiply(_, op::Broadcast(op::Convert(op::AllReduce())))));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       MultipleGradientsScaledByScalarAllReduceStaysInBody) {
  constexpr absl::string_view kHloModule = R"(
    HloModule multi_grad_scalar_correctness

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %scalar_reduction {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(s32[] %x, s32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[64,64], f32[64,64], f32[64,64], f32[64,64], s32[]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[64,64], f32[64,64], f32[64,64], f32[64,64], s32[]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[64,64] get-tuple-element(%param), index=2
      %gte.3 = f32[64,64] get-tuple-element(%param), index=3
      %gte.4 = f32[64,64] get-tuple-element(%param), index=4
      %gte.5 = f32[64,64] get-tuple-element(%param), index=5
      %gte.6 = s32[] get-tuple-element(%param), index=6
      %grad1 = f32[64,64] multiply(f32[64,64] %gte.2, f32[64,64] %gte.2)
      %all-reduce.grad1 = f32[64,64] all-reduce(f32[64,64] %grad1), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %grad2 = f32[64,64] add(f32[64,64] %gte.3, f32[64,64] %gte.3)
      %all-reduce.grad2 = f32[64,64] all-reduce(f32[64,64] %grad2), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %count = s32[] constant(4)
      %all-reduce.scalar = s32[] all-reduce(s32[] %count), channel_id=3, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%scalar_reduction
      %scalar.f32 = f32[] convert(s32[] %all-reduce.scalar)
      %scalar.bcast = f32[64,64] broadcast(f32[] %scalar.f32), dimensions={}
      %scaled.grad1 = f32[64,64] multiply(f32[64,64] %all-reduce.grad1, f32[64,64] %scalar.bcast)
      %accumulation.1 = f32[64,64] add(f32[64,64] %scaled.grad1, f32[64,64] %gte.4)
      %scaled.grad2 = f32[64,64] multiply(f32[64,64] %all-reduce.grad2, f32[64,64] %scalar.bcast)
      %accumulation.2 = f32[64,64] add(f32[64,64] %scaled.grad2, f32[64,64] %gte.5)
      %accumulation.scalar = s32[] add(s32[] %all-reduce.scalar, s32[] %gte.6)
      %constant.1 = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant.1)
      ROOT %loop_result = (s32[], s32[], f32[64,64], f32[64,64], f32[64,64], f32[64,64], s32[]) tuple(%increment_iteration, %gte.1, %gte.2, %gte.3, %accumulation.1, %accumulation.2, %accumulation.scalar)
    }

    ENTRY multi_grad_scalar_correctness {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[64,64] parameter(1)
      %param.2 = f32[64,64] parameter(2)
      %constant.0 = s32[] constant(1)
      %zero.init = f32[] constant(0)
      %zero.buffer = f32[64,64] broadcast(f32[] %zero.init), dimensions={}
      %scalar_buffer_init = s32[] constant(0)
      %while_init = (s32[], s32[], f32[64,64], f32[64,64], f32[64,64], f32[64,64], s32[]) tuple(%constant.0, %param.0, %param.1, %param.2, %zero.buffer, %zero.buffer, %scalar_buffer_init)
      ROOT %while = (s32[], s32[], f32[64,64], f32[64,64], f32[64,64], f32[64,64], s32[]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  HloComputation* body = transformed_while->while_body();
  std::vector<HloInstruction*> body_all_reduces;
  absl::c_copy_if(body->instructions(), std::back_inserter(body_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(body_all_reduces, SizeIs(1));
  EXPECT_THAT(body_all_reduces[0], op::Shape("s32[]"));
  EXPECT_EQ(
      absl::c_count_if(body->instructions(),
                       Matches(op::Multiply(
                           _, op::Broadcast(op::Convert(op::AllReduce()))))),
      2);
  std::vector<HloInstruction*> entry_all_reduces;
  absl::c_copy_if(entry->instructions(), std::back_inserter(entry_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(entry_all_reduces, SizeIs(2));
  EXPECT_THAT(entry_all_reduces[0], op::Shape("f32[64,64]"));
  EXPECT_THAT(entry_all_reduces[1], op::Shape("f32[64,64]"));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       NonScalarAllReducesMultipliedTogetherStayInBody) {
  constexpr absl::string_view kHloModule = R"(
    HloModule non_scalar_ar_multiply_correctness

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[128], f32[128], f32[128,128]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[128], f32[128], f32[128,128]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[128] get-tuple-element(%param), index=2
      %gte.3 = f32[128] get-tuple-element(%param), index=3
      %gte.4 = f32[128,128] get-tuple-element(%param), index=4
      %row = f32[128] add(f32[128] %gte.2, f32[128] %gte.2)
      %col = f32[128] add(f32[128] %gte.3, f32[128] %gte.3)
      %all-reduce.row = f32[128] all-reduce(f32[128] %row), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %all-reduce.col = f32[128] all-reduce(f32[128] %col), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %row.bcast = f32[128,128] broadcast(f32[128] %all-reduce.row), dimensions={0}
      %col.bcast = f32[128,128] broadcast(f32[128] %all-reduce.col), dimensions={1}
      %product = f32[128,128] multiply(f32[128,128] %row.bcast, f32[128,128] %col.bcast)
      %accumulation = f32[128,128] add(f32[128,128] %product, f32[128,128] %gte.4)
      %constant.1 = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant.1)
      ROOT %loop_result = (s32[], s32[], f32[128], f32[128], f32[128,128]) tuple(%increment_iteration, %gte.1, %gte.2, %gte.3, %accumulation)
    }

    ENTRY non_scalar_ar_multiply_correctness {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[128] parameter(1)
      %param.2 = f32[128] parameter(2)
      %constant.0 = s32[] constant(1)
      %zero = f32[] constant(0)
      %accumulation_buffer = f32[128,128] broadcast(f32[] %zero), dimensions={}
      %while_init = (s32[], s32[], f32[128], f32[128], f32[128,128]) tuple(%constant.0, %param.0, %param.1, %param.2, %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[128], f32[128], f32[128,128]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  HloComputation* body = transformed_while->while_body();
  std::vector<HloInstruction*> body_all_reduces;
  absl::c_copy_if(body->instructions(), std::back_inserter(body_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(body_all_reduces, SizeIs(2));
  EXPECT_THAT(body_all_reduces[0], op::Shape("f32[128]"));
  EXPECT_THAT(body_all_reduces[1], op::Shape("f32[128]"));
  std::vector<HloInstruction*> entry_all_reduces;
  absl::c_copy_if(entry->instructions(), std::back_inserter(entry_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  EXPECT_THAT(entry_all_reduces, SizeIs(0));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       ScalarAllReduceWithOnlyMultiplyUseIsNotDeleted) {
  constexpr absl::string_view kHloModule = R"(
    HloModule scalar_ar_only_multiply_use

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %scalar_reduction {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(s32[] %x, s32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[128,128], f32[128,128]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[128,128], f32[128,128]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[128,128] get-tuple-element(%param), index=2
      %gte.3 = f32[128,128] get-tuple-element(%param), index=3
      %grad1 = f32[128,128] multiply(f32[128,128] %gte.2, f32[128,128] %gte.2)
      %all-reduce.1 = f32[128,128] all-reduce(f32[128,128] %grad1), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %count = s32[] constant(1)
      %all-reduce.scalar = s32[] all-reduce(s32[] %count), channel_id=2, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%scalar_reduction
      %scalar.f32 = f32[] convert(s32[] %all-reduce.scalar)
      %scalar.bcast = f32[128,128] broadcast(f32[] %scalar.f32), dimensions={}
      %scaled.grad1 = f32[128,128] multiply(f32[128,128] %all-reduce.1, f32[128,128] %scalar.bcast)
      %accumulation.1 = f32[128,128] add(f32[128,128] %scaled.grad1, f32[128,128] %gte.3)
      %constant.1 = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant.1)
      ROOT %loop_result = (s32[], s32[], f32[128,128], f32[128,128]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation.1)
    }

    ENTRY scalar_ar_only_multiply_use {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[128,128] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[128,128] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[128,128], f32[128,128]) tuple(%constant.0, %param.0, %param.1, %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[128,128], f32[128,128]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/true)
          .Run(module.get())
          .status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  HloComputation* body = transformed_while->while_body();
  std::vector<HloInstruction*> body_all_reduces;
  absl::c_copy_if(body->instructions(), std::back_inserter(body_all_reduces),
                  HloPredicateIsOp<HloOpcode::kAllReduce>);
  ASSERT_THAT(body_all_reduces, SizeIs(1));
  EXPECT_THAT(body_all_reduces[0], op::Shape("s32[]"));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, ScatterAllReduceAccumulate) {
  constexpr absl::string_view kHloModule = R"(
    HloModule scatter_all_reduce

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %scatter_computation {
      %p0 = bf16[] parameter(0)
      %p1 = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %p0, bf16[] %p1)
    }

    %while_condition {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = bf16[128,128] get-tuple-element(%param), index=2
      %gte.3 = s32[4] get-tuple-element(%param), index=3
      %updates = bf16[4,128] custom-call(), custom_call_target="some_op"
      %scatter = bf16[128,128] scatter(%gte.2, %gte.3, %updates),
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1,
          to_apply=%scatter_computation
      %all-reduce = bf16[128,128] all-reduce(%scatter),
          channel_id=1,
          replica_groups={{0,1,2,3}},
          use_global_device_ids=true,
          to_apply=%reduction
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(%gte.0, %constant)
      ROOT %loop_result = (s32[], s32[], bf16[128,128], s32[4]) tuple(%increment_iteration, %gte.1, %all-reduce, %gte.3)
    }

    ENTRY scatter_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = s32[4] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = bf16[] constant(0)
      %accumulation_buffer = bf16[128,128] broadcast(%accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], bf16[128,128], s32[4]) tuple(%constant.0, %param.0, %accumulation_buffer, %param.1)
      ROOT %while = (s32[], s32[], bf16[128,128], s32[4]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
  VLOG(1) << transformed_while->while_body()->ToString();
}

class ScatterSelectReplicationTest
    : public WhileLoopAllReduceCodeMotionTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {};

TEST_P(ScatterSelectReplicationTest, ChecksCarryPredicateReplication) {
  const auto [cross_partition, replicated_predicate, swap_select_operands] =
      GetParam();
  constexpr absl::string_view kHloModule = R"(
    HloModule scatter_select_replication

    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT result = f32[] add(x, y)
    }

    condition {
      state = (s32[], f32[4]) parameter(0)
      iteration = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT result = pred[] compare(iteration, limit), direction=LT
    }

    body {
      state = (s32[], f32[4]) parameter(0)
      iteration = s32[] get-tuple-element(state), index=0
      carry = f32[4] get-tuple-element(state), index=1
      id = u32[] $0()
      zero_id = u32[] constant(0)
      $1
      predicate = pred[4] broadcast(predicate_scalar), dimensions={}
      zero_scalar = f32[] constant(0)
      zero = f32[4] broadcast(zero_scalar), dimensions={}
      base = f32[4] select(predicate, $2, $3)
      indices = s32[1] constant({0})
      updates = f32[1] constant({1})
      scatter = f32[4] scatter(base, indices, updates),
          update_window_dims={}, inserted_window_dims={0},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=sum
      reduced = f32[4] all-reduce(scatter), $4
          replica_groups={{0,1,2,3}}, to_apply=sum
      one = s32[] constant(1)
      next_iteration = s32[] add(iteration, one)
      ROOT result = (s32[], f32[4]) tuple(next_iteration, reduced)
    }

    ENTRY main {
      iteration = s32[] constant(0)
      zero_scalar = f32[] constant(0)
      carry = f32[4] broadcast(zero_scalar), dimensions={}
      initial = (s32[], f32[4]) tuple(iteration, carry)
      ROOT loop = (s32[], f32[4]) while(initial), condition=condition, body=body
    }
  )";
  std::string hlo = absl::Substitute(
      kHloModule, cross_partition ? "partition-id" : "replica-id",
      replicated_predicate
          ? (swap_select_operands ? "predicate_scalar = pred[] constant(true)"
                                  : "predicate_scalar = pred[] constant(false)")
          : "predicate_scalar = pred[] compare(id, zero_id), direction=EQ",
      swap_select_operands ? "zero" : "carry",
      swap_select_operands ? "carry" : "zero",
      cross_partition ? "channel_id=1, use_global_device_ids=true," : "");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           hlo, /*replica_count=*/cross_partition ? 1 : 4,
                           /*num_partitions=*/cross_partition ? 4 : 1));
  module->mutable_config().set_use_spmd_partitioning(cross_partition);
  // A device-dependent select cannot be retained when the all-reduce moves
  // outside the loop: it would discard earlier local contributions. The
  // replicated cases reset all devices together and remain eligible.
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_EQ(changed, replicated_predicate);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  HloInstruction* loop =
      find_op<HloOpcode::kWhile>(module->entry_computation());
  EXPECT_EQ(absl::c_count_if(loop->while_body()->instructions(),
                             HloPredicateIsOp<HloOpcode::kAllReduce>),
            replicated_predicate ? 0 : 1);
}

INSTANTIATE_TEST_SUITE_P(All, ScatterSelectReplicationTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

TEST_F(WhileLoopAllReduceCodeMotionTest, ScatterAllReduceWithSelectAndConvert) {
  constexpr absl::string_view kHloModule = R"(
    HloModule scatter_select_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %scatter_computation {
      %p0 = bf16[] parameter(0)
      %p1 = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %p0, bf16[] %p1)
    }

    %while_condition {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = bf16[128,128] get-tuple-element(%param), index=2
      %gte.3 = s32[4] get-tuple-element(%param), index=3
      %predicate = pred[128,128] custom-call(), custom_call_target="predicate"
      %zero_scalar = bf16[] constant(0)
      %zero = bf16[128,128] broadcast(%zero_scalar), dimensions={}
      %select = bf16[128,128] select(%predicate, %zero, %gte.2)
      %updates = bf16[4,128] custom-call(), custom_call_target="some_op"
      %scatter = bf16[128,128] scatter(%select, %gte.3, %updates),
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1,
          to_apply=%scatter_computation
      %convert = f32[128,128] convert(%scatter)
      %all-reduce = f32[128,128] all-reduce(%convert),
          channel_id=1,
          replica_groups={{0,1,2,3}},
          use_global_device_ids=true,
          to_apply=%reduction
      %convert_back = bf16[128,128] convert(%all-reduce)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(%gte.0, %constant)
      ROOT %loop_result = (s32[], s32[], bf16[128,128], s32[4])
          tuple(%increment_iteration, %gte.1, %convert_back, %gte.3)
    }

    ENTRY scatter_select_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = s32[4] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = bf16[] constant(0)
      %accumulation_buffer = bf16[128,128] broadcast(%accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], bf16[128,128], s32[4])
          tuple(%constant.0, %param.0, %accumulation_buffer, %param.1)
      ROOT %while = (s32[], s32[], bf16[128,128], s32[4])
          while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_THAT(transformed_while->while_body()->instructions(),
              Each(Not(op::AllReduce())));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, ScatterAllReduceBufferUsedElsewhere) {
  constexpr absl::string_view kHloModule = R"(
    HloModule scatter_all_reduce_buffer_used

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %scatter_computation {
      %p0 = bf16[] parameter(0)
      %p1 = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %p0, bf16[] %p1)
    }

    %while_condition {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = bf16[128,128] get-tuple-element(%param), index=2
      %gte.3 = s32[4] get-tuple-element(%param), index=3
      %unexpected_use = bf16[128,128] negate(%gte.2)
      %updates = bf16[4,128] custom-call(), custom_call_target="some_op"
      %scatter = bf16[128,128] scatter(%gte.2, %gte.3, %updates),
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1,
          to_apply=%scatter_computation
      %all-reduce = bf16[128,128] all-reduce(%scatter),
          channel_id=1,
          replica_groups={{0,1,2,3}},
          use_global_device_ids=true,
          to_apply=%reduction
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(%gte.0, %constant)
      ROOT %loop_result = (s32[], s32[], bf16[128,128], s32[4]) tuple(%increment_iteration, %gte.1, %all-reduce, %gte.3)
    }

    ENTRY scatter_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = s32[4] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = bf16[] constant(0)
      %accumulation_buffer = bf16[128,128] broadcast(%accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], bf16[128,128], s32[4]) tuple(%constant.0, %param.0, %accumulation_buffer, %param.1)
      ROOT %while = (s32[], s32[], bf16[128,128], s32[4]) while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
  HloComputation* while_body =
      module->entry_computation()->root_instruction()->called_computations()[0];
  EXPECT_THAT(while_body->instructions(), Contains(op::AllReduce()));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, ScatterAllReduceInvalidSelectPattern) {
  constexpr absl::string_view kHloModule = R"(
    HloModule scatter_invalid_select

    %reduction {
      %x = bf16[] parameter(0)
      %y = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %x, bf16[] %y)
    }

    %scatter_computation {
      %p0 = bf16[] parameter(0)
      %p1 = bf16[] parameter(1)
      ROOT %add = bf16[] add(bf16[] %p0, bf16[] %p1)
    }

    %while_condition {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], bf16[128,128], s32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = bf16[128,128] get-tuple-element(%param), index=2
      %gte.3 = s32[4] get-tuple-element(%param), index=3
      %predicate = pred[128,128] custom-call(), custom_call_target="predicate"
      %nonzero_scalar = bf16[] constant(1.0)
      %nonzero = bf16[128,128] broadcast(%nonzero_scalar), dimensions={}
      %select = bf16[128,128] select(%predicate, %nonzero, %gte.2)
      %updates = bf16[4,128] custom-call(), custom_call_target="some_op"
      %scatter = bf16[128,128] scatter(%select, %gte.3, %updates),
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1,
          to_apply=%scatter_computation
      %all-reduce = bf16[128,128] all-reduce(%scatter),
          channel_id=1,
          replica_groups={{0,1,2,3}},
          use_global_device_ids=true,
          to_apply=%reduction
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(%gte.0, %constant)
      ROOT %loop_result = (s32[], s32[], bf16[128,128], s32[4])
          tuple(%increment_iteration, %gte.1, %all-reduce, %gte.3)
    }

    ENTRY scatter_invalid_select {
      %param.0 = s32[] parameter(0)
      %param.1 = s32[4] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = bf16[] constant(0)
      %accumulation_buffer = bf16[128,128] broadcast(%accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], bf16[128,128], s32[4])
          tuple(%constant.0, %param.0, %accumulation_buffer, %param.1)
      ROOT %while = (s32[], s32[], bf16[128,128], s32[4])
          while(%while_init), condition=%while_condition, body=%while_body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(simplified_loop);
  HloComputation* while_body =
      module->entry_computation()->root_instruction()->called_computations()[0];
  EXPECT_THAT(while_body->instructions(), Contains(op::AllReduce()));
}

TEST_F(WhileLoopAllReduceCodeMotionTest, PreserveFrontendAttributes) {
  constexpr absl::string_view kHloModule = R"(
    HloModule accumulated_all_reduce

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %x, f32[] %y)
    }

    %while_condition {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      ROOT result = pred[] compare(%gte.0, %gte.1), direction=LT
    }

    %while_body {
      %param = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = s32[] get-tuple-element(%param), index=1
      %gte.2 = f32[1024, 1024] get-tuple-element(%param), index=2
      %gte.3 = f32[1024, 1024] get-tuple-element(%param), index=3
      %all-reduce = f32[1024, 1024] all-reduce(f32[1024, 1024] %gte.2), channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true, to_apply=%reduction
      %accumulation = f32[1024, 1024] add(f32[1024, 1024] %all-reduce, f32[1024, 1024] %gte.3)
      %constant = s32[] constant(1)
      %increment_iteration = s32[] add(s32[] %gte.0, s32[] %constant)
      ROOT %loop_result = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(%increment_iteration, %gte.1, %gte.2, %accumulation)
    }

    ENTRY accumulated_all_reduce {
      %param.0 = s32[] parameter(0)
      %param.1 = f32[1024, 1024] parameter(1)
      %constant.0 = s32[] constant(1)
      %accumulation_buffer_init = f32[] constant(0)
      %accumulation_buffer = f32[1024, 1024] broadcast(f32[] %accumulation_buffer_init), dimensions={}
      %while_init = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) tuple(s32[] %constant.0, s32[] %param.0, f32[1024, 1024] %param.1, f32[1024, 1024] %accumulation_buffer)
      ROOT %while = (s32[], s32[], f32[1024, 1024], f32[1024, 1024]) while(%while_init), condition=%while_condition, body=%while_body, frontend_attributes={foo="bar"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool simplified_loop,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  ASSERT_TRUE(simplified_loop);
  HloComputation* entry = module->entry_computation();
  HloInstruction* transformed_while = find_op<HloOpcode::kWhile>(entry);
  ASSERT_THAT(transformed_while, NotNull());
  EXPECT_EQ(transformed_while->frontend_attributes().map().at("foo"), "bar");
}

TEST_F(WhileLoopAllReduceCodeMotionTest, MovesKeyedAllReduce) {
  constexpr absl::string_view kHloModule = R"(
HloModule keyed_all_reduce

reduction {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

condition {
  param = (s32[], s32[], f32[8], f32[8]) parameter(0)
  iteration = s32[] get-tuple-element(param), index=0
  limit = s32[] get-tuple-element(param), index=1
  ROOT result = pred[] compare(iteration, limit), direction=LT
}

body {
  param = (s32[], s32[], f32[8], f32[8]) parameter(0)
  iteration = s32[] get-tuple-element(param), index=0
  limit = s32[] get-tuple-element(param), index=1
  input = f32[8] get-tuple-element(param), index=2
  accumulator = f32[8] get-tuple-element(param), index=3
  all-reduce = f32[8] all-reduce(input), replica_groups={{0,1,2,3}},
    to_apply=reduction, frontend_attributes={collective_group_key="g0"}
  accumulation = f32[8] add(all-reduce, accumulator)
  one = s32[] constant(1)
  next_iteration = s32[] add(iteration, one)
  ROOT result = (s32[], s32[], f32[8], f32[8])
    tuple(next_iteration, limit, input, accumulation)
}

ENTRY main {
  limit = s32[] parameter(0)
  input = f32[8] parameter(1)
  one = s32[] constant(1)
  zero = f32[] constant(0)
  accumulator = f32[8] broadcast(zero), dimensions={}
  init = (s32[], s32[], f32[8], f32[8])
    tuple(one, limit, input, accumulator)
  ROOT while = (s32[], s32[], f32[8], f32[8])
    while(init), condition=condition, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* moved =
      find_op<HloOpcode::kAllReduce>(module->entry_computation());
  EXPECT_EQ(moved->get_frontend_attribute(kCollectiveGroupKeyAttr), "g0");
  EXPECT_TRUE(
      absl::c_none_of(module->GetComputationWithName("body")->instructions(),
                      HloPredicateIsOp<HloOpcode::kAllReduce>));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       AllReduceOutsideCalledComputationHoisted) {
  const std::string hlo_string = R"(
    HloModule hlo

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %foo {
      %callee_param = f32[4] parameter(0)
      ROOT %neg = f32[4] negate(%callee_param)
    }

    %while_condition {
      %cond_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%cond_param), index=0
      ROOT %result = pred[] compare(%gte.0, s32[] constant(10)), direction=LT
    }

    // CHECK-LABEL: %while_body
    // CHECK-NEXT:    %body_param = (s32[], f32[4]{0}, f32[4]{0}) parameter(0)
    // CHECK-NEXT:    %constant.anon.1 = s32[] constant(1)
    // CHECK-NEXT:    %next_iter = s32[] add(%body_param#0, %constant.anon.1)
    // CHECK-NEXT:    %call = f32[4]{0} call(%body_param#1), to_apply=%foo
    // CHECK-NEXT:    %accumulation = f32[4]{0} add(%call, %body_param#2)
    // CHECK-NEXT:    ROOT %loop_result = (s32[], f32[4]{0}, f32[4]{0}) tuple(%next_iter, %body_param#1, %accumulation)
    // CHECK-NEXT:  }
    %while_body {
      %body_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%body_param), index=0
      %gte.1 = f32[4] get-tuple-element(%body_param), index=1
      %gte.2 = f32[4] get-tuple-element(%body_param), index=2
      %call = f32[4] call(%gte.1), to_apply=%foo
      %all-reduce = f32[4] all-reduce(%call), replica_groups={{0,1,2,3}}, to_apply=%reduction
      %accumulation = f32[4] add(%all-reduce, %gte.2)
      %next_iter = s32[] add(%gte.0, s32[] constant(1))
      ROOT %loop_result = (s32[], f32[4], f32[4]) tuple(%next_iter, %gte.1, %accumulation)
    }

    // CHECK-LABEL: ENTRY %entry
    // CHECK-NEXT:    %cst_0 = s32[] constant(0)
    // CHECK-NEXT:    %param_0 = f32[4]{0} parameter(0)
    // CHECK-NEXT:    %constant = f32[4]{0} constant({0, 0, 0, 0})
    // CHECK-NEXT:    %tuple = (s32[], f32[4]{0}, f32[4]{0}) tuple(%cst_0, %param_0, %constant)
    // CHECK-NEXT:    %while.1 = (s32[], f32[4]{0}, f32[4]{0}) while(%tuple), condition=%while_condition, body=%while_body
    // CHECK-NEXT:    %param_1 = f32[4]{0} parameter(1)
    // CHECK-NEXT:    %all-reduce.1 = f32[4]{0} all-reduce(%while.1#2), channel_id=1, replica_groups={{[{][{]}}0,1,2,3{{[}][}]}}, to_apply=%reduction
    // CHECK-NEXT:    %add.1 = f32[4]{0} add(%param_1, %all-reduce.1)
    // CHECK-NEXT:    ROOT %tuple.1 = (s32[], f32[4]{0}, f32[4]{0}) tuple(%while.1#0, %while.1#1, %add.1)
    // CHECK-NEXT:  }
    ENTRY entry {
      %cst_0 = s32[] constant(0)
      %param_0 = f32[4] parameter(0)
      %param_1 = f32[4] parameter(1)
      %init = (s32[], f32[4], f32[4]) tuple(%cst_0, %param_0, %param_1)
      ROOT %while = (s32[], f32[4], f32[4]) while(%init), condition=%while_condition, body=%while_body
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       AllReduceInsideTwiceCalledComputationHoisted) {
  const std::string hlo_string = R"(
    HloModule hlo

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %foo {
      %callee_param = f32[4] parameter(0)
      ROOT %neg = f32[4] negate(%callee_param)
    }

    %while_condition {
      %cond_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%cond_param), index=0
      ROOT %result = pred[] compare(%gte.0, s32[] constant(10)), direction=LT
    }

    // CHECK-LABEL: %while_body
    // CHECK-NOT: %all-reduce
    %while_body {
      %body_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%body_param), index=0
      %gte.1 = f32[4] get-tuple-element(%body_param), index=1
      %gte.2 = f32[4] get-tuple-element(%body_param), index=2
      %call = f32[4] call(%gte.1), to_apply=%foo
      %all-reduce = f32[4] all-reduce(%call), replica_groups={{0,1,2,3}}, to_apply=%reduction
      %accumulation = f32[4] add(%all-reduce, %gte.2)
      %next_iter = s32[] add(%gte.0, s32[] constant(1))
      ROOT %loop_result = (s32[], f32[4], f32[4]) tuple(%next_iter, %gte.1, %accumulation)
    }

    // CHECK-LABEL: %bar
    // CHECK: %all-reduce
    %bar {
      %cst_0 = s32[] constant(0)
      %param_0 = f32[4] parameter(0)
      %param_1 = f32[4] parameter(1)
      %init = (s32[], f32[4], f32[4]) tuple(%cst_0, %param_0, %param_1)
      %while = (s32[], f32[4], f32[4]) while(%init), condition=%while_condition, body=%while_body
      ROOT %gte = f32[4] get-tuple-element(%while), index=2
    }

    // CHECK-LABEL: ENTRY %entry
    // CHECK-NOT: %all-reduce
    ENTRY entry {
      %p0 = f32[4] parameter(0)
      %p1 = f32[4] parameter(1)
      %call.0 = f32[4] call(%p0, %p1), to_apply=%bar
      %call.1 = f32[4] call(%p0, %p1), to_apply=%bar
      ROOT %add = f32[4] add(%call.0, %call.1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       AllReduceInsideCalledComputationNotHoisted) {
  const std::string hlo_string = R"(
    HloModule hlo

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %foo {
      %param = f32[4] parameter(0)
      ROOT %all-reduce = f32[4] all-reduce(%param), replica_groups={{0,1,2,3}}, to_apply=%reduction
    }

    %while_condition {
      %cond_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%cond_param), index=0
      ROOT %result = pred[] compare(%gte.0, s32[] constant(10)), direction=LT
    }

    %while_body {
      %body_param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%body_param), index=0
      %gte.1 = f32[4] get-tuple-element(%body_param), index=1
      %gte.2 = f32[4] get-tuple-element(%body_param), index=2
      %call = f32[4] call(%gte.1), to_apply=%foo
      %accumulation = f32[4] add(%call, %gte.2)
      %next_iter = s32[] add(%gte.0, s32[] constant(1))
      ROOT %loop_result = (s32[], f32[4], f32[4]) tuple(%next_iter, %gte.1, %accumulation)
    }

    ENTRY entry {
      %cst_0 = s32[] constant(0)
      %param_0 = f32[4] parameter(0)
      %param_1 = f32[4] parameter(1)
      %init = (s32[], f32[4], f32[4]) tuple(%cst_0, %param_0, %param_1)
      ROOT %while = (s32[], f32[4], f32[4]) while(%init), condition=%while_condition, body=%while_body
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       AccumulationBufferOriginThroughCallNotHoisted) {
  const std::string hlo_string = R"(
    HloModule hlo

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %foo {
      %param = f32[4] parameter(0)
      ROOT %param_copy = f32[4] bitcast(%param)
    }

    %while_condition {
      %param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      ROOT result = pred[] compare(%gte.0, s32[] constant(10)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[4] get-tuple-element(%param), index=1
      %gte.2 = f32[4] get-tuple-element(%param), index=2
      %all-reduce = f32[4] all-reduce(%gte.1), replica_groups={{0,1,2,3}}, to_apply=%reduction
      %buffer_via_call = f32[4] call(%gte.2), to_apply=%foo
      %accumulation = f32[4] add(%all-reduce, %buffer_via_call)
      %next_iter = s32[] add(%gte.0, s32[] constant(1))
      ROOT %loop_result = (s32[], f32[4], f32[4]) tuple(%next_iter, %gte.1, %accumulation)
    }

    ENTRY entry {
      %init = (s32[], f32[4], f32[4]) tuple(s32[] constant(0), f32[4] parameter(0), f32[4] parameter(1))
      ROOT %while = (s32[], f32[4], f32[4]) while(%init), condition=%while_condition, body=%while_body
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       AccumulationBufferConsumedByCallNotHoisted) {
  const std::string hlo_string = R"(
    HloModule hlo

    %reduction {
      %x = f32[] parameter(0)
      %y = f32[] parameter(1)
      ROOT %add = f32[] add(%x, %y)
    }

    %foo {
      %param = f32[4] parameter(0)
      ROOT %neg = f32[4] negate(%param)
    }

    %while_condition {
      %param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      ROOT result = pred[] compare(%gte.0, s32[] constant(10)), direction=LT
    }

    %while_body {
      %param = (s32[], f32[4], f32[4]) parameter(0)
      %gte.0 = s32[] get-tuple-element(%param), index=0
      %gte.1 = f32[4] get-tuple-element(%param), index=1
      %gte.2 = f32[4] get-tuple-element(%param), index=2
      %all-reduce = f32[4] all-reduce(%gte.1), replica_groups={{0,1,2,3}}, to_apply=%reduction
      %accumulation = f32[4] add(%all-reduce, %gte.2)
      %next_iter = s32[] add(%gte.0, s32[] constant(1))
      %call_user = f32[4] call(%gte.2), to_apply=%foo
      ROOT %loop_result = (s32[], f32[4], f32[4]) tuple(%next_iter, %call_user, %accumulation)
    }

    ENTRY entry {
      %init = (s32[], f32[4], f32[4]) tuple(s32[] constant(0), f32[4] parameter(0), f32[4] parameter(1))
      ROOT %while = (s32[], f32[4], f32[4]) while(%init), condition=%while_condition, body=%while_body
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       WhileLoopAllReduceCodeMotion{}.Run(module.get()));
  EXPECT_FALSE(changed);
}

class SelectOutputReplicationTest
    : public WhileLoopAllReduceCodeMotionTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool, bool, bool>> {
};

TEST_P(SelectOutputReplicationTest, ChecksSelectPredicateReplication) {
  const auto [is_reduce_scatter, cross_partition, replicated_predicate,
              swap_select_operands] = GetParam();
  constexpr absl::string_view kHloModule = R"(
    HloModule select_output_replication

    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT result = f32[] add(x, y)
    }

    condition {
      state = (s32[], f32[$0], f32[4]) parameter(0)
      iteration = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT result = pred[] compare(iteration, limit), direction=LT
    }

    body {
      state = (s32[], f32[$0], f32[4]) parameter(0)
      iteration = s32[] get-tuple-element(state), index=0
      input = f32[$0] get-tuple-element(state), index=1
      carry = f32[4] get-tuple-element(state), index=2
      collective = f32[4] $1(input), $2
          replica_groups={{0,1,2,3}}, to_apply=sum$3
      id = u32[] $4()
      zero_id = u32[] constant(0)
      $5
      predicate = pred[4] broadcast(predicate_scalar), dimensions={}
      zero_scalar = f32[] constant(0)
      zero = f32[4] broadcast(zero_scalar), dimensions={}
      selected = f32[4] select(predicate, $6, $7)
      accumulated = f32[4] add(selected, carry)
      one = s32[] constant(1)
      next_iteration = s32[] add(iteration, one)
      ROOT result = (s32[], f32[$0], f32[4]) tuple(next_iteration, input, accumulated)
    }

    ENTRY main {
      iteration = s32[] constant(0)
      input = f32[$0] parameter(0)
      zero_scalar = f32[] constant(0)
      carry = f32[4] broadcast(zero_scalar), dimensions={}
      initial = (s32[], f32[$0], f32[4]) tuple(iteration, input, carry)
      ROOT loop = (s32[], f32[$0], f32[4]) while(initial), condition=condition, body=body
    }
  )";
  std::string hlo = absl::Substitute(
      kHloModule, is_reduce_scatter ? "16" : "4",
      is_reduce_scatter ? "reduce-scatter" : "all-reduce",
      cross_partition ? "channel_id=1, use_global_device_ids=true," : "",
      is_reduce_scatter ? ", dimensions={0}" : "",
      cross_partition ? "partition-id" : "replica-id",
      replicated_predicate
          ? (swap_select_operands ? "predicate_scalar = pred[] constant(true)"
                                  : "predicate_scalar = pred[] constant(false)")
          : "predicate_scalar = pred[] compare(id, zero_id), direction=EQ",
      swap_select_operands ? "zero" : "collective",
      swap_select_operands ? "collective" : "zero");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           hlo, /*replica_count=*/cross_partition ? 1 : 4,
                           /*num_partitions=*/cross_partition ? 4 : 1));
  module->mutable_config().set_use_spmd_partitioning(cross_partition);
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/is_reduce_scatter}
          .Run(module.get()));
  EXPECT_EQ(changed, replicated_predicate);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  HloInstruction* loop =
      find_op<HloOpcode::kWhile>(module->entry_computation());
  if (is_reduce_scatter) {
    EXPECT_EQ(absl::c_count_if(loop->while_body()->instructions(),
                               HloPredicateIsOp<HloOpcode::kReduceScatter>),
              replicated_predicate ? 0 : 1);
  } else {
    EXPECT_EQ(absl::c_count_if(loop->while_body()->instructions(),
                               HloPredicateIsOp<HloOpcode::kAllReduce>),
              replicated_predicate ? 0 : 1);
  }
}

INSTANTIATE_TEST_SUITE_P(All, SelectOutputReplicationTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

TEST_F(WhileLoopAllReduceCodeMotionTest,
       SelectLoopCapturedSubgroupPredicateAndChainedReduceScatter) {
  constexpr absl::string_view kLoopCapturedSubgroupHlo = R"(
    HloModule loop_captured_subgroup_predicate

    sum {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    condition {
      state = (s32[], f32[4], f32[4], pred[]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(iter, limit), direction=LT
    }

    body {
      state = (s32[], f32[4], f32[4], pred[]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      input = f32[4] get-tuple-element(state), index=1
      carry = f32[4] get-tuple-element(state), index=2
      pred_scalar = pred[] get-tuple-element(state), index=3
      ar = f32[4] all-reduce(input), channel_id=1,
          replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=sum
      predicate = pred[4] broadcast(pred_scalar), dimensions={}
      z0 = f32[] constant(0)
      zeros = f32[4] broadcast(z0), dimensions={}
      selected = f32[4] select(predicate, ar, zeros)
      accumulated = f32[4] add(selected, carry)
      one = s32[] constant(1)
      next_iter = s32[] add(iter, one)
      ROOT result = (s32[], f32[4], f32[4], pred[])
          tuple(next_iter, input, accumulated, pred_scalar)
    }

    ENTRY main {
      iter = s32[] constant(0)
      input = f32[4] parameter(0)
      z0 = f32[] constant(0)
      carry = f32[4] broadcast(z0), dimensions={}
      pid = u32[] partition-id()
      u0 = u32[] constant(0)
      pred_init = pred[] compare(pid, u0), direction=EQ
      init = (s32[], f32[4], f32[4], pred[]) tuple(iter, input, carry, pred_init)
      ROOT loop = (s32[], f32[4], f32[4], pred[])
          while(init), condition=condition, body=body
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> subgroup_module,
      ParseAndReturnVerifiedModule(kLoopCapturedSubgroupHlo,
                                   /*replica_count=*/1, /*num_partitions=*/4));
  subgroup_module->mutable_config().set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(
      bool subgroup_changed,
      WhileLoopAllReduceCodeMotion{}.Run(subgroup_module.get()));
  EXPECT_FALSE(subgroup_changed);

  constexpr absl::string_view kOrthogonalMultiplyHlo = R"(
    HloModule orthogonal_multiply_all_reduce

    sum {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    condition {
      state = (s32[], f32[4], f32[], f32[4]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(iter, limit), direction=LT
    }

    body {
      state = (s32[], f32[4], f32[], f32[4]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      grad_in = f32[4] get-tuple-element(state), index=1
      scale_in = f32[] get-tuple-element(state), index=2
      carry = f32[4] get-tuple-element(state), index=3
      ar_grad = f32[4] all-reduce(grad_in), channel_id=1,
          replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=sum
      ar_scale = f32[] all-reduce(scale_in), channel_id=2,
          replica_groups={{0,2},{1,3}}, use_global_device_ids=true, to_apply=sum
      scale_bcast = f32[4] broadcast(ar_scale), dimensions={}
      scaled = f32[4] multiply(ar_grad, scale_bcast)
      accumulated = f32[4] add(scaled, carry)
      one = s32[] constant(1)
      next_iter = s32[] add(iter, one)
      ROOT result = (s32[], f32[4], f32[], f32[4])
          tuple(next_iter, grad_in, scale_in, accumulated)
    }

    ENTRY main {
      iter = s32[] constant(0)
      grad_in = f32[4] parameter(0)
      scale_in = f32[] parameter(1)
      z0 = f32[] constant(0)
      carry = f32[4] broadcast(z0), dimensions={}
      init = (s32[], f32[4], f32[], f32[4]) tuple(iter, grad_in, scale_in, carry)
      ROOT loop = (s32[], f32[4], f32[], f32[4])
          while(init), condition=condition, body=body
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> mul_module,
      ParseAndReturnVerifiedModule(kOrthogonalMultiplyHlo,
                                   /*replica_count=*/1, /*num_partitions=*/4));
  mul_module->mutable_config().set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(bool mul_changed,
                       WhileLoopAllReduceCodeMotion{}.Run(mul_module.get()));
  EXPECT_FALSE(mul_changed);

  constexpr absl::string_view kChainedSelectReduceScatterHlo = R"(
    HloModule chained_select_reduce_scatter

    sum {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    condition {
      state = (s32[], f32[16], f32[4]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(iter, limit), direction=LT
    }

    body {
      state = (s32[], f32[16], f32[4]) parameter(0)
      iter = s32[] get-tuple-element(state), index=0
      input = f32[16] get-tuple-element(state), index=1
      carry = f32[4] get-tuple-element(state), index=2
      rs = f32[4] reduce-scatter(input), channel_id=1,
          replica_groups={{0,1,2,3}}, use_global_device_ids=true,
          dimensions={0}, to_apply=sum
      p_scalar = pred[] constant(true)
      predicate = pred[4] broadcast(p_scalar), dimensions={}
      z0 = f32[] constant(0)
      zeros = f32[4] broadcast(z0), dimensions={}
      sel1 = f32[4] select(predicate, rs, zeros)
      sel2 = f32[4] select(predicate, sel1, zeros)
      accumulated = f32[4] add(sel2, carry)
      one = s32[] constant(1)
      next_iter = s32[] add(iter, one)
      ROOT result = (s32[], f32[16], f32[4]) tuple(next_iter, input, accumulated)
    }

    ENTRY main {
      iter = s32[] constant(0)
      input = f32[16] parameter(0)
      z0 = f32[] constant(0)
      carry = f32[4] broadcast(z0), dimensions={}
      init = (s32[], f32[16], f32[4]) tuple(iter, input, carry)
      ROOT loop = (s32[], f32[16], f32[4])
          while(init), condition=condition, body=body
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> chained_rs_module,
      ParseAndReturnVerifiedModule(kChainedSelectReduceScatterHlo,
                                   /*replica_count=*/1, /*num_partitions=*/4));
  chained_rs_module->mutable_config().set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(
      bool chained_rs_changed,
      WhileLoopAllReduceCodeMotion{/*enable_reduce_scatter=*/true}.Run(
          chained_rs_module.get()));
  EXPECT_FALSE(chained_rs_changed);
  ASSERT_OK(HloVerifier(false, true).Run(chained_rs_module.get()).status());
}

TEST_F(WhileLoopAllReduceCodeMotionTest,
       DeterministicMultipleCallersUserOrder) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule multi_caller_determinism

sum {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

condition {
  state = (s32[], f32[4], f32[4]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(2)
  ROOT cmp = pred[] compare(iter, limit), direction=LT
}

body {
  state = (s32[], f32[4], f32[4]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  input = f32[4] get-tuple-element(state), index=1
  carry = f32[4] get-tuple-element(state), index=2
  ar = f32[4] all-reduce(input), replica_groups={}, to_apply=sum
  accumulated = f32[4] add(ar, carry)
  one = s32[] constant(1)
  next_iter = s32[] add(iter, one)
  ROOT result = (s32[], f32[4], f32[4]) tuple(next_iter, input, accumulated)
}

ENTRY main {
  iter = s32[] constant(0)
  input = f32[4] parameter(0)
  z0 = f32[] constant(0)
  carry = f32[4] broadcast(z0), dimensions={}
  init = (s32[], f32[4], f32[4]) tuple(iter, input, carry)
  loop0 = (s32[], f32[4], f32[4]) while(init), condition=condition, body=body
  loop1 = (s32[], f32[4], f32[4]) while(init), condition=condition, body=body
  keep0 = f32[4] get-tuple-element(init), index=1
  keep1 = f32[4] get-tuple-element(init), index=2
  ROOT out = ((s32[], f32[4], f32[4]), (s32[], f32[4], f32[4]), f32[4], f32[4])
      tuple(loop0, loop1, keep0, keep1)
}
)hlo";

  // Keep multiple modules alive simultaneously so instruction heap addresses
  // vary across runs.
  constexpr int kNumModules = 16;
  std::vector<std::unique_ptr<HloModule>> modules;
  modules.reserve(kNumModules);
  for (int i = 0; i < kNumModules; ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHloString));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         WhileLoopAllReduceCodeMotion{}.Run(module.get()));
    ASSERT_TRUE(changed);

    const HloInstruction* init = FindInstruction(module.get(), "init");
    const HloInstruction* keep0 = FindInstruction(module.get(), "keep0");
    const HloInstruction* keep1 = FindInstruction(module.get(), "keep1");
    ASSERT_NE(init, nullptr);
    ASSERT_NE(keep0, nullptr);
    ASSERT_NE(keep1, nullptr);
    EXPECT_THAT(init->users(), ElementsAre(keep1, keep0));
    modules.push_back(std::move(module));
  }
}

}  // namespace
}  // namespace xla
