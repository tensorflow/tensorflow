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

#include "xla/service/host_offload_utils.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/call_graph.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {
namespace host_offload_utils {
namespace {

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

using HostOffloadUtilsTest = HloHardwareIndependentTestBase;

TEST_F(HostOffloadUtilsTest, SimpleGetSuccessorsGetPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[1,2048,2048] parameter(0)
      index_param = s32[] parameter(1)
      constant_f32_0 = f32[] constant(0)
      constant_s32_0 = s32[] constant(0)
      broadcast = f32[2,2048,2048] broadcast(constant_f32_0), dimensions={}
      offload_custom_call = f32[1,2048,2048] custom-call(data_param), custom_call_target="MoveToHost"
      dynamic_update_slice = f32[2,2048,2048] dynamic-update-slice(broadcast, offload_custom_call, index_param, constant_s32_0, constant_s32_0)
      dynamic_slice = f32[1,2048,2048] dynamic-slice(dynamic_update_slice, index_param, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,2048,2048}
      ROOT load_custom_call = f32[1,2048,2048] custom-call(dynamic_slice), custom_call_target="MoveToDevice"
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* data_param = FindInstruction(module.get(), "data_param");
  ASSERT_NE(data_param, nullptr);
  HloInstruction* offload_custom_call =
      FindInstruction(module.get(), "offload_custom_call");
  ASSERT_NE(offload_custom_call, nullptr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ,
      GetSuccessors(InstructionAndShapeIndex(data_param, {}), *call_graph));
  std::vector<InstructionAndShapeIndex> expected_succ = {
      InstructionAndShapeIndex(offload_custom_call, {})};
  EXPECT_EQ(succ, expected_succ);

  std::vector<InstructionAndShapeIndex> pred = GetPredecessors(
      InstructionAndShapeIndex(offload_custom_call, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred = {
      InstructionAndShapeIndex(data_param, {})};
  EXPECT_EQ(pred, expected_pred);
}

TEST_F(HostOffloadUtilsTest, ComputationGetSuccessorsGetPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    other_computation {
      param_0 = f32[2048] parameter(0)
      param_1 = f32[2048] parameter(1)
      ROOT tuple = (f32[2048], f32[2048]) tuple(param_0, param_1)
    }
    ENTRY main {
      data_param = f32[2048] parameter(0)
      other_param = f32[2048] parameter(1)
      offload_custom_call = f32[2048] custom-call(data_param), custom_call_target="MoveToHost"
      call = (f32[2048], f32[2048]) call(offload_custom_call, other_param), to_apply=other_computation
      gte_0 = f32[2048] get-tuple-element(call), index=0
      gte_1 = f32[2048] get-tuple-element(call), index=1
      ROOT load_custom_call = f32[2048] custom-call(gte_0), custom_call_target="MoveToDevice"
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* call = FindInstruction(module.get(), "call");
  ASSERT_NE(call, nullptr);
  HloInstruction* gte_0 = FindInstruction(module.get(), "gte_0");
  ASSERT_NE(gte_0, nullptr);
  HloInstruction* tuple = FindInstruction(module.get(), "tuple");
  ASSERT_NE(tuple, nullptr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ,
      GetSuccessors(InstructionAndShapeIndex(call, {0}), *call_graph));
  std::vector<InstructionAndShapeIndex> expected_succ = {
      InstructionAndShapeIndex(gte_0, {})};
  EXPECT_EQ(succ, expected_succ);

  std::vector<InstructionAndShapeIndex> pred =
      GetPredecessors(InstructionAndShapeIndex(call, {0}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred = {
      InstructionAndShapeIndex(tuple, {0})};
  EXPECT_EQ(pred, expected_pred);

  HloInstruction* param_0 = FindInstruction(module.get(), "param_0");
  ASSERT_NE(param_0, nullptr);
  HloInstruction* offload_custom_call =
      FindInstruction(module.get(), "offload_custom_call");
  ASSERT_NE(offload_custom_call, nullptr);

  std::vector<InstructionAndShapeIndex> param_pred =
      GetPredecessors(InstructionAndShapeIndex(param_0, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_param_pred = {
      InstructionAndShapeIndex(offload_custom_call, {})};
  EXPECT_EQ(param_pred, expected_param_pred);
}

TEST_F(HostOffloadUtilsTest, RootAndParameterStepsUseTheGivenCallGraph) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    callee {
      callee_param = f32[2048] parameter(0)
      ROOT callee_root = f32[2048] negate(callee_param)
    }
    ENTRY main {
      data_param = f32[2048] parameter(0)
      call_a = f32[2048] call(data_param), to_apply=callee
      call_b = f32[2048] call(call_a), to_apply=callee
      ROOT add = f32[2048] add(call_a, call_b)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* callee_param = FindInstruction(module.get(), "callee_param");
  HloInstruction* callee_root = FindInstruction(module.get(), "callee_root");
  HloInstruction* data_param = FindInstruction(module.get(), "data_param");
  HloInstruction* call_a = FindInstruction(module.get(), "call_a");
  HloInstruction* call_b = FindInstruction(module.get(), "call_b");
  ASSERT_NE(callee_param, nullptr);
  ASSERT_NE(callee_root, nullptr);
  ASSERT_NE(data_param, nullptr);
  ASSERT_NE(call_a, nullptr);
  ASSERT_NE(call_b, nullptr);

  // The root steps to every call site, in call site order; the parameter
  // steps to the operand of every call site.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ,
      GetSuccessors(InstructionAndShapeIndex(callee_root, {}), *call_graph));
  EXPECT_THAT(succ, ElementsAre(InstructionAndShapeIndex(call_a, {}),
                                InstructionAndShapeIndex(call_b, {})));
  EXPECT_THAT(
      GetPredecessors(InstructionAndShapeIndex(callee_param, {}), *call_graph),
      UnorderedElementsAre(InstructionAndShapeIndex(data_param, {}),
                           InstructionAndShapeIndex(call_a, {})));

  // A call site added after the graph was built is unknown to that graph and
  // known to a fresh one: the answers come from the graph, not from the
  // module. HostOffloader relies on this to build its graph once per run, so
  // the utilities must never rebuild one themselves.
  HloInstruction* call_c = module->entry_computation()->AddInstruction(
      HloInstruction::CreateCall(data_param->shape(), {data_param},
                                 FindComputation(module.get(), "callee")));
  ASSERT_OK_AND_ASSIGN(
      succ,
      GetSuccessors(InstructionAndShapeIndex(callee_root, {}), *call_graph));
  EXPECT_THAT(succ, ElementsAre(InstructionAndShapeIndex(call_a, {}),
                                InstructionAndShapeIndex(call_b, {})));
  std::unique_ptr<CallGraph> fresh_call_graph = CallGraph::Build(module.get());
  ASSERT_OK_AND_ASSIGN(succ,
                       GetSuccessors(InstructionAndShapeIndex(callee_root, {}),
                                     *fresh_call_graph));
  EXPECT_THAT(succ, ElementsAre(InstructionAndShapeIndex(call_a, {}),
                                InstructionAndShapeIndex(call_b, {}),
                                InstructionAndShapeIndex(call_c, {})));
}

TEST_F(HostOffloadUtilsTest, IsMoveToHostWithDynamicUpdateSliceTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[1,2048,2048] parameter(0)
      index_param = s32[] parameter(1)
      constant_f32_0 = f32[] constant(0)
      constant_s32_0 = s32[] constant(0)
      broadcast = f32[2,2048,2048] broadcast(constant_f32_0), dimensions={}
      custom_call = f32[1,2048,2048] custom-call(data_param), custom_call_target="MoveToHost"
      dynamic_update_slice = f32[2,2048,2048] dynamic-update-slice(broadcast, custom_call, index_param, constant_s32_0, constant_s32_0)
      ROOT result = f32[2,2048,2048] copy(dynamic_update_slice)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_TRUE(IsMoveToHostWithDynamicUpdateSlice(instr));
}

TEST_F(HostOffloadUtilsTest, IsMoveToHostNotWithDynamicUpdateSliceTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[1,2048,2048] parameter(0)
      custom_call = f32[1,2048,2048] custom-call(data_param), custom_call_target="MoveToHost"
      ROOT result = f32[1,2048,2048] copy(custom_call)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_FALSE(IsMoveToHostWithDynamicUpdateSlice(instr));
}

TEST_F(HostOffloadUtilsTest, IsMoveToDeviceWithDynamicSliceTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[2,2048,2048] parameter(0)
      index_param = s32[] parameter(1)
      constant_s32_0 = s32[] constant(0)
      dynamic_slice = f32[1,2048,2048] dynamic-slice(data_param, index_param, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,2048,2048}
      ROOT custom_call = f32[1,2048,2048] custom-call(dynamic_slice), custom_call_target="MoveToDevice"
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_TRUE(IsMoveToDeviceWithDynamicSlice(instr));
}

TEST_F(HostOffloadUtilsTest, IsMoveToDeviceNotWithDynamicSliceTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[1,2048,2048] parameter(0)
      ROOT custom_call = f32[1,2048,2048] custom-call(data_param), custom_call_target="MoveToDevice"
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_FALSE(IsMoveToDeviceWithDynamicSlice(instr));
}

TEST_F(HostOffloadUtilsTest,
       IsMoveToHostWithDynamicUpdateSliceThroughReshapeTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[2048,2048] parameter(0)
      index_param = s32[] parameter(1)
      constant_f32_0 = f32[] constant(0)
      constant_s32_0 = s32[] constant(0)
      broadcast = f32[2,2048,2048] broadcast(constant_f32_0), dimensions={}
      custom_call = f32[2048,2048] custom-call(data_param), custom_call_target="MoveToHost"
      reshape = f32[1,2048,2048] reshape(custom_call)
      dynamic_update_slice = f32[2,2048,2048] dynamic-update-slice(broadcast, reshape, index_param, constant_s32_0, constant_s32_0)
      ROOT result = f32[2,2048,2048] copy(dynamic_update_slice)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_TRUE(IsMoveToHostWithDynamicUpdateSlice(instr));
}

TEST_F(HostOffloadUtilsTest, IsMoveToDeviceWithDynamicSliceThroughReshapeTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[2,2048,2048] parameter(0)
      index_param = s32[] parameter(1)
      constant_s32_0 = s32[] constant(0)
      dynamic_slice = f32[1,2048,2048] dynamic-slice(data_param, index_param, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,2048,2048}
      reshape = f32[2048,2048] reshape(dynamic_slice)
      ROOT custom_call = f32[2048,2048] custom-call(reshape), custom_call_target="MoveToDevice"
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* instr = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(instr, nullptr);
  EXPECT_TRUE(IsMoveToDeviceWithDynamicSlice(instr));
}

TEST_F(HostOffloadUtilsTest, SendGetPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[2048] parameter(0)
      token0 = token[] after-all()
      send = (f32[2048], u32[], token[]) send(data_param, token0), channel_id=1
      ROOT send-done = token[] send-done(send), channel_id=1
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* send = FindInstruction(module.get(), "send");
  ASSERT_NE(send, nullptr);
  HloInstruction* data_param = FindInstruction(module.get(), "data_param");
  ASSERT_NE(data_param, nullptr);

  std::vector<InstructionAndShapeIndex> pred =
      GetPredecessors(InstructionAndShapeIndex(send, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred = {
      InstructionAndShapeIndex(data_param, {})};
  EXPECT_EQ(pred, expected_pred);
}

TEST_F(HostOffloadUtilsTest, IsValidDuringPureMemoryOffloadTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      data_param = f32[2048] parameter(0)
      token0 = token[] after-all()
      send = (f32[2048], u32[], token[]) send(data_param, token0), channel_id=1
      send-done = token[] send-done(send), channel_id=1
      recv = (f32[2048], u32[], token[]) recv(token0), channel_id=2
      recv-done = (f32[2048], token[]) recv-done(recv), channel_id=2
      ROOT result = f32[2048] get-tuple-element(recv-done), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_TRUE(
      IsValidDuringPureMemoryOffload(FindInstruction(module.get(), "send")));
  EXPECT_TRUE(IsValidDuringPureMemoryOffload(
      FindInstruction(module.get(), "send-done")));
  EXPECT_TRUE(
      IsValidDuringPureMemoryOffload(FindInstruction(module.get(), "recv")));
  EXPECT_TRUE(IsValidDuringPureMemoryOffload(
      FindInstruction(module.get(), "recv-done")));
}

TEST_F(HostOffloadUtilsTest, ConditionalGetPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    true_branch {
      t_param = f32[2048] parameter(0)
      ROOT t_root = f32[2048] copy(t_param)
    }
    false_branch {
      f_param = f32[2048] parameter(0)
      ROOT f_root = f32[2048] copy(f_param)
    }
    ENTRY main {
      pred_param = pred[] parameter(0)
      true_operand = f32[2048] parameter(1)
      false_operand = f32[2048] parameter(2)
      ROOT conditional = f32[2048] conditional(pred_param, true_operand, false_operand), true_computation=true_branch, false_computation=false_branch
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* conditional = FindInstruction(module.get(), "conditional");
  ASSERT_NE(conditional, nullptr);
  HloInstruction* true_operand = FindInstruction(module.get(), "true_operand");
  ASSERT_NE(true_operand, nullptr);
  HloInstruction* t_param = FindInstruction(module.get(), "t_param");
  ASSERT_NE(t_param, nullptr);
  HloInstruction* t_root = FindInstruction(module.get(), "t_root");
  ASSERT_NE(t_root, nullptr);
  HloInstruction* f_root = FindInstruction(module.get(), "f_root");
  ASSERT_NE(f_root, nullptr);

  std::vector<InstructionAndShapeIndex> pred_param =
      GetPredecessors(InstructionAndShapeIndex(t_param, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred_param = {
      InstructionAndShapeIndex(true_operand, {})};
  EXPECT_EQ(pred_param, expected_pred_param);

  std::vector<InstructionAndShapeIndex> pred_cond =
      GetPredecessors(InstructionAndShapeIndex(conditional, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred_cond = {
      InstructionAndShapeIndex(t_root, {}),
      InstructionAndShapeIndex(f_root, {})};
  EXPECT_EQ(pred_cond, expected_pred_cond);
}

TEST_F(HostOffloadUtilsTest, ConditionalReusedComputationPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    shared_branch {
      s_param = f32[2048] parameter(0)
      ROOT s_root = f32[2048] copy(s_param)
    }
    ENTRY main {
      pred_param = pred[] parameter(0)
      true_operand = f32[2048] parameter(1)
      false_operand = f32[2048] parameter(2)
      ROOT conditional = f32[2048] conditional(pred_param, true_operand, false_operand), true_computation=shared_branch, false_computation=shared_branch
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* s_param = FindInstruction(module.get(), "s_param");
  ASSERT_NE(s_param, nullptr);
  HloInstruction* true_operand = FindInstruction(module.get(), "true_operand");
  ASSERT_NE(true_operand, nullptr);
  HloInstruction* false_operand =
      FindInstruction(module.get(), "false_operand");
  ASSERT_NE(false_operand, nullptr);

  std::vector<InstructionAndShapeIndex> pred_param =
      GetPredecessors(InstructionAndShapeIndex(s_param, {}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred_param = {
      InstructionAndShapeIndex(true_operand, {}),
      InstructionAndShapeIndex(false_operand, {})};
  EXPECT_EQ(pred_param, expected_pred_param);
}

TEST_F(HostOffloadUtilsTest,
       CollectDynamicVariableTupleIndicesEmptyWithoutHostOffloading) {
  absl::string_view hlo_string = R"hlo(
HloModule my_module

body {
  param = (s32[], f32[10,8]) parameter(0)
  idx = s32[] get-tuple-element(param), index=0
  buffer = f32[10,8] get-tuple-element(param), index=1
  zero = s32[] constant(0)
  slice = f32[1,8] dynamic-slice(buffer, idx, zero), dynamic_slice_sizes={1,8}
  one = s32[] constant(1)
  next_idx = s32[] add(idx, one)
  ROOT root = (s32[], f32[10,8]) tuple(next_idx, buffer)
}

cond {
  param = (s32[], f32[10,8]) parameter(0)
  idx = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT cmp = pred[] compare(idx, limit), direction=LT
}

ENTRY main {
  init_idx = s32[] constant(0)
  init_buf = f32[10,8] parameter(0)
  init = (s32[], f32[10,8]) tuple(init_idx, init_buf)
  ROOT loop = (s32[], f32[10,8]) while(init), body=body, condition=cond
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* loop = FindInstruction(module.get(), "loop");
  ASSERT_NE(loop, nullptr);
  EXPECT_TRUE(CollectDynamicVariableTupleIndices(loop).empty());
}

TEST_F(HostOffloadUtilsTest,
       CollectDynamicVariableTupleIndicesWithHostOffloading) {
  absl::string_view hlo_string = R"hlo(
HloModule my_module

body {
  param = (s32[], f32[10,8], f32[10,8]) parameter(0)
  idx = s32[] get-tuple-element(param), index=0
  host_buf = f32[10,8] get-tuple-element(param), index=1
  dev_buf = f32[10,8] get-tuple-element(param), index=2
  zero = s32[] constant(0)
  loaded = f32[1,8] dynamic-slice(host_buf, idx, zero), dynamic_slice_sizes={1,8}
  loaded_dev = f32[1,8] custom-call(loaded), custom_call_target="MoveToDevice"
  stored = f32[10,8] dynamic-update-slice(dev_buf, loaded_dev, idx, zero)
  to_host = f32[10,8] custom-call(stored), custom_call_target="MoveToHost"
  next_host = f32[10,8] dynamic-update-slice(host_buf, to_host, idx, zero)
  one = s32[] constant(1)
  next_idx = s32[] add(idx, one)
  ROOT root = (s32[], f32[10,8], f32[10,8]) tuple(next_idx, next_host, stored)
}

cond {
  param = (s32[], f32[10,8], f32[10,8]) parameter(0)
  idx = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT cmp = pred[] compare(idx, limit), direction=LT
}

ENTRY main {
  init_idx = s32[] constant(0)
  init_host = f32[10,8] parameter(0)
  init_dev = f32[10,8] parameter(1)
  init = (s32[], f32[10,8], f32[10,8]) tuple(init_idx, init_host, init_dev)
  ROOT loop = (s32[], f32[10,8], f32[10,8]) while(init), body=body, condition=cond
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* loop = FindInstruction(module.get(), "loop");
  ASSERT_NE(loop, nullptr);
  absl::flat_hash_set<int64_t> got = CollectDynamicVariableTupleIndices(loop);
  absl::flat_hash_set<int64_t> expected = {0};
  EXPECT_EQ(got, expected);
}

TEST_F(HostOffloadUtilsTest, SortTupleSuccessorsAndPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    compare {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      p3 = f32[] parameter(3)
      ROOT cmp = pred[] compare(p0, p1), direction=LT
    }
    ENTRY main {
      main_p0 = f32[10] parameter(0)
      main_p1 = f32[10] parameter(1)
      sort = (f32[10], f32[10]) sort(main_p0, main_p1), dimensions={0}, to_apply=compare
      gte0 = f32[10] get-tuple-element(sort), index=0
      ROOT gte1 = f32[10] get-tuple-element(sort), index=1
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* main_p0 = FindInstruction(module.get(), "main_p0");
  ASSERT_NE(main_p0, nullptr);
  HloInstruction* main_p1 = FindInstruction(module.get(), "main_p1");
  ASSERT_NE(main_p1, nullptr);
  HloInstruction* sort = FindInstruction(module.get(), "sort");
  ASSERT_NE(sort, nullptr);
  HloInstruction* gte0 = FindInstruction(module.get(), "gte0");
  ASSERT_NE(gte0, nullptr);
  HloInstruction* gte1 = FindInstruction(module.get(), "gte1");
  ASSERT_NE(gte1, nullptr);

  // Successor of main_p0 (operand 0 of sort) is sort with shape_index {0}.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ_p0,
      GetSuccessors(InstructionAndShapeIndex(main_p0, {}), *call_graph));
  std::vector<InstructionAndShapeIndex> expected_succ_p0 = {
      InstructionAndShapeIndex(sort, {0})};
  EXPECT_EQ(succ_p0, expected_succ_p0);

  // Successor of {sort, {0}} is gte0 with shape_index {}, not gte1.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ_sort0,
      GetSuccessors(InstructionAndShapeIndex(sort, {0}), *call_graph));
  std::vector<InstructionAndShapeIndex> expected_succ_sort0 = {
      InstructionAndShapeIndex(gte0, {})};
  EXPECT_EQ(succ_sort0, expected_succ_sort0);

  // Predecessor of {sort, {1}} is main_p1 with shape_index {}.
  std::vector<InstructionAndShapeIndex> pred_sort1 =
      GetPredecessors(InstructionAndShapeIndex(sort, {1}), *call_graph);
  std::vector<InstructionAndShapeIndex> expected_pred_sort1 = {
      InstructionAndShapeIndex(main_p1, {})};
  EXPECT_EQ(pred_sort1, expected_pred_sort1);
}

TEST_F(HostOffloadUtilsTest,
       CustomCallTupleAliasingSuccessorsAndPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      dev_param = s32[1,128] parameter(0)
      host_param = s32[4,1,128] parameter(1)
      cc = (s32[1,128], s32[4,1,128]) custom-call(dev_param, host_param),
          custom_call_target="tpu_custom_call",
          output_to_operand_aliasing={{0}: (0, {}), {1}: (1, {})}
      gte0 = s32[1,128] get-tuple-element(cc), index=0
      ROOT gte1 = s32[4,1,128] get-tuple-element(cc), index=1
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* host_param = FindInstruction(module.get(), "host_param");
  ASSERT_NE(host_param, nullptr);
  HloInstruction* cc = FindInstruction(module.get(), "cc");
  ASSERT_NE(cc, nullptr);
  HloInstruction* gte1 = FindInstruction(module.get(), "gte1");
  ASSERT_NE(gte1, nullptr);

  // Successor of host_param (operand 1) is {cc, {1}}, not {cc, {}}.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ_host,
      GetSuccessors(InstructionAndShapeIndex(host_param, {}), *call_graph));
  EXPECT_THAT(succ_host, ElementsAre(InstructionAndShapeIndex(cc, {1})));

  // Successor of {cc, {1}} is gte1 with shape_index {}, not gte0.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ_cc1,
      GetSuccessors(InstructionAndShapeIndex(cc, {1}), *call_graph));
  EXPECT_THAT(succ_cc1, ElementsAre(InstructionAndShapeIndex(gte1, {})));

  // Predecessor of {cc, {1}} is {host_param, {}}.
  std::vector<InstructionAndShapeIndex> pred_cc1 =
      GetPredecessors(InstructionAndShapeIndex(cc, {1}), *call_graph);
  EXPECT_THAT(pred_cc1, ElementsAre(InstructionAndShapeIndex(host_param, {})));
}

TEST_F(HostOffloadUtilsTest,
       CustomCallNonTupleAliasingSuccessorsAndPredecessorsTest) {
  absl::string_view hlo_string = R"hlo(
    HloModule my_module
    ENTRY main {
      host_param = s32[4,1,128] parameter(0)
      ROOT cc = s32[4,1,128] custom-call(host_param),
          custom_call_target="tpu_custom_call",
          output_to_operand_aliasing={{}: (0, {})}
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  HloInstruction* host_param = FindInstruction(module.get(), "host_param");
  ASSERT_NE(host_param, nullptr);
  HloInstruction* cc = FindInstruction(module.get(), "cc");
  ASSERT_NE(cc, nullptr);

  // Successor of host_param (non-tuple aliased output) is {cc, {}}.
  ASSERT_OK_AND_ASSIGN(
      std::vector<InstructionAndShapeIndex> succ_host,
      GetSuccessors(InstructionAndShapeIndex(host_param, {}), *call_graph));
  EXPECT_THAT(succ_host, ElementsAre(InstructionAndShapeIndex(cc, {})));

  // Predecessor of {cc, {}} is {host_param, {}}.
  std::vector<InstructionAndShapeIndex> pred_cc =
      GetPredecessors(InstructionAndShapeIndex(cc, {}), *call_graph);
  EXPECT_THAT(pred_cc, ElementsAre(InstructionAndShapeIndex(host_param, {})));
}

TEST_F(HostOffloadUtilsTest, MultipleCallersGetPredecessorsDeterministicOrder) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule my_module

callee {
  x = f32[8] parameter(0)
  ROOT r = f32[8] copy(x)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = f32[8] parameter(2)
  p3 = f32[8] parameter(3)
  p4 = f32[8] parameter(4)
  p5 = f32[8] parameter(5)
  c0 = f32[8] call(p0), to_apply=callee
  c1 = f32[8] call(p1), to_apply=callee
  c2 = f32[8] call(p2), to_apply=callee
  c3 = f32[8] call(p3), to_apply=callee
  c4 = f32[8] call(p4), to_apply=callee
  c5 = f32[8] call(p5), to_apply=callee
  ROOT out = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8]) tuple(c0, c1, c2, c3, c4, c5)
}
)hlo";

  std::vector<std::unique_ptr<HloModule>> modules;
  constexpr int kNumRuns = 16;
  modules.reserve(kNumRuns);
  for (int i = 0; i < kNumRuns; ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo));
    std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
    HloInstruction* x = FindInstruction(module.get(), "x");
    ASSERT_NE(x, nullptr);
    std::vector<InstructionAndShapeIndex> preds =
        GetPredecessors(InstructionAndShapeIndex(x, {}), *call_graph);
    EXPECT_THAT(
        preds,
        ElementsAre(
            InstructionAndShapeIndex(FindInstruction(module.get(), "p0"), {}),
            InstructionAndShapeIndex(FindInstruction(module.get(), "p1"), {}),
            InstructionAndShapeIndex(FindInstruction(module.get(), "p2"), {}),
            InstructionAndShapeIndex(FindInstruction(module.get(), "p3"), {}),
            InstructionAndShapeIndex(FindInstruction(module.get(), "p4"), {}),
            InstructionAndShapeIndex(FindInstruction(module.get(), "p5"), {})));
    modules.push_back(std::move(module));
  }
}

}  // namespace
}  // namespace host_offload_utils
}  // namespace xla
