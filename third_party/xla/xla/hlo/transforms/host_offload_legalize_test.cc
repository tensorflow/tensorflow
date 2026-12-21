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

#include "xla/hlo/transforms/host_offload_legalize.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/service/memory_annotations.h"
#include "xla/shape.h"

namespace xla {
namespace {

using ::testing::ElementsAre;

void UpdateCompact2DTile(Shape* shape) {
  if (!shape->IsArray() || !shape->has_layout() ||
      shape->dimensions().size() < 2) {
    return;
  }
  Layout* layout = shape->mutable_layout();
  layout->clear_tiles();
  const int64_t second_minor_dim = shape->dimensions(layout->minor_to_major(1));
  int64_t sublane_tile = 8;
  if (second_minor_dim <= 1) {
    sublane_tile = 1;
  } else if (second_minor_dim <= 2) {
    sublane_tile = 2;
  } else if (second_minor_dim <= 4) {
    sublane_tile = 4;
  }
  *layout->add_tiles() = Tile{{sublane_tile, 128}};
}

class HostOffloadLegalizeTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<bool> RunHostOffloadLegalize(
      HloModule* module, HostOffloadLegalize&& pass = HostOffloadLegalize()) {
    ABSL_RETURN_IF_ERROR(verifier().Run(module).status());
    if (module->has_schedule()) {
      return absl::InternalError("Expected a non-scheduled module");
    }
    return RunHloPass(pass, module);
  }
};

TEST_F(HostOffloadLegalizeTest, TestWithAsyncCall) {
  absl::string_view hlo_string = R"(
HloModule jit_update, entry_computation_layout={(f32[20,3,256,133]{2,3,1,0:T(8,128)S(5)})->(f32[20,3,256,133]{2,1,0,3:T(4,128)}, f32[4096]{0:T(1024)})}

%async_computation {
  %param_0 = f32[20,3,256,133] parameter(0)
  ROOT %offloaded-custom-call = f32[4096] custom-call(%param_0), custom_call_target="HostExecute"
}, execution_thread="host"

ENTRY main {
  %param.246 = f32[20,3,256,133] parameter(0)
  %async-start = ((f32[20,3,256,133]), f32[4096], u32[]) async-start(%param.246), async_execution_thread="host", calls=%async_computation
  %async-done = f32[4096] custom-call-done(%async-start)
  copy.16744 = f32[20,3,256,133]{2,1,0,3:T(4,128)} copy(param.246)
  custom-call.7832 = f32[20,3,256,133]{2,1,0,3:T(4,128)} custom-call(copy.16744), custom_call_target="MoveToDevice"
  ROOT tuple.16745 = (f32[20,3,256,133]{2,1,0,3:T(4,128)}, f32[4096]{0:T(1024)}) tuple(custom-call.7832, %async-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);
  HloInstruction* custom_call =
      FindInstruction(module.get(), "custom-call.7832");
  ASSERT_NE(custom_call, nullptr);
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
}

TEST_F(HostOffloadLegalizeTest, TestWithAsyncCallNoMove) {
  absl::string_view hlo_string = R"(
HloModule jit_update, entry_computation_layout={(f32[20,3,256,133]{2,3,1,0:T(8,128)S(5)})->(f32[20,3,256,133]{2,1,0,3:T(4,128)}, f32[4096]{0:T(1024)})}

%async_computation {
  %param_0 = f32[20,3,256,133] parameter(0)
  ROOT %offloaded-custom-call = f32[4096] custom-call(%param_0), custom_call_target="HostExecute"
}, execution_thread="host"

ENTRY main {
  %param.246 = f32[20,3,256,133] parameter(0)
  %copy.1 = f32[20,3,256,133]{2,1,0,3:T(4,128)} copy(param.246)
  %async-start = ((f32[20,3,256,133]), f32[4096], u32[]) async-start(%copy.1), async_execution_thread="host", calls=%async_computation
  %async-done = f32[4096] custom-call-done(%async-start)
  custom-call.7832 = f32[20,3,256,133]{2,1,0,3:T(4,128)} custom-call(copy.1), custom_call_target="MoveToDevice"
  ROOT tuple.16745 = (f32[20,3,256,133]{2,1,0,3:T(4,128)}, f32[4096]{0:T(1024)}) tuple(custom-call.7832, %async-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(HostOffloadLegalizeTest, NoCopyWithOptBarrierMoreElaborate) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(f32[16,256]{0,1})->f32[16,256]{1,0}}

ENTRY main.24 {
  Arg_0.1 = f32[16,256]{0,1} parameter(0)
  cosine.4 = f32[16,256]{0,1} cosine(Arg_0.1)
  custom-call.5 = f32[16,256]{0,1} custom-call(cosine.4), custom_call_target="MoveToHost"
  sine.3 = f32[16,256]{0,1} sine(Arg_0.1)
  cosine.7 = f32[16,256]{0,1} cosine(sine.3)
  custom-call.8 = f32[16,256]{0,1} custom-call(cosine.7), custom_call_target="MoveToHost"
  sine.6 = f32[16,256]{0,1} sine(sine.3)
  cosine.9 = f32[16,256]{0,1} cosine(sine.6)
  custom-call.10 = f32[16,256]{0,1} custom-call(cosine.9), custom_call_target="MoveToHost"
  constant.2 = f32[] constant(1)
  cp = f32[16,256]{1,0} copy(custom-call.8)
  tuple.11 = (f32[16,256]{0,1}, f32[16,256]{1,0}, f32[16,256]{0,1}, f32[]) tuple(custom-call.5, cp, custom-call.10, constant.2)
  opt-barrier.12 = (f32[16,256]{0,1}, f32[16,256]{1,0}, f32[16,256]{0,1}, f32[]) opt-barrier(tuple.11)
  get-tuple-element.16 = f32[] get-tuple-element(opt-barrier.12), index=3
  broadcast.20 = f32[16,256]{0,1} broadcast(get-tuple-element.16), dimensions={}
  get-tuple-element.15 = f32[16,256]{0,1} get-tuple-element(opt-barrier.12), index=2
  custom-call.19 = f32[16,256]{0,1} custom-call(get-tuple-element.15), custom_call_target="MoveToDevice"
  multiply.21 = f32[16,256]{0,1} multiply(broadcast.20, custom-call.19)
  cp2 = f32[16,256]{1,0} copy(multiply.21)
  get-tuple-element.14 = f32[16,256]{1,0} get-tuple-element(opt-barrier.12), index=1
  custom-call.18 = f32[16,256]{1,0} custom-call(get-tuple-element.14), custom_call_target="MoveToDevice"
  multiply.22 = f32[16,256]{1,0} multiply(cp2, custom-call.18)
  get-tuple-element.13 = f32[16,256]{0,1} get-tuple-element(opt-barrier.12), index=0
  custom-call.17 = f32[16,256]{0,1} custom-call(get-tuple-element.13), custom_call_target="MoveToDevice"
  cp3 = f32[16,256]{1,0} copy(custom-call.17)
  ROOT multiply.23 = f32[16,256]{1,0} multiply(multiply.22, cp3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call.18");
  ASSERT_NE(custom_call, nullptr);
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(custom_call->shape().layout(), LayoutUtil::MakeLayout({0, 1}));
  EXPECT_EQ(custom_call->users()[0]->shape().layout(),
            LayoutUtil::MakeLayout({1, 0}));
}

TEST_F(HostOffloadLegalizeTest, XposeCopyOnParameterStreaming) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(f32[16,256]{0,1},f32[16,256]{0,1:T(8,128)S(5)})->f32[16,256]{1,0}}

ENTRY main.24 {
  Arg_0.1 = f32[16,256]{0,1} parameter(0)
  Arg_0.2 = f32[16,256]{0,1:T(8,128)} parameter(1)
  cp0 = f32[16,256]{1,0} copy(Arg_0.2)
  cosine.4 = f32[16,256]{0,1} cosine(Arg_0.1)
  custom-call.5 = f32[16,256]{0,1} custom-call(cosine.4), custom_call_target="MoveToHost"
  sine.3 = f32[16,256]{0,1} sine(Arg_0.1)
  cosine.7 = f32[16,256]{0,1} cosine(sine.3)
  custom-call.8 = f32[16,256]{0,1} custom-call(cosine.7), custom_call_target="MoveToHost"
  constant.2 = f32[] constant(1)
  cp1 = f32[16,256]{1,0} copy(custom-call.8)
  tuple.11 = (f32[16,256]{0,1}, f32[16,256]{1,0}, f32[16,256]{1,0}, f32[]) tuple(custom-call.5, cp1, cp0, constant.2)
  opt-barrier.12 = (f32[16,256]{0,1}, f32[16,256]{1,0}, f32[16,256]{1,0}, f32[]) opt-barrier(tuple.11)
  get-tuple-element.16 = f32[] get-tuple-element(opt-barrier.12), index=3
  broadcast.20 = f32[16,256]{0,1} broadcast(get-tuple-element.16), dimensions={}
  get-tuple-element.15 = f32[16,256]{1,0} get-tuple-element(opt-barrier.12), index=2
  custom-call.19 = f32[16,256]{1,0} custom-call(get-tuple-element.15), custom_call_target="MoveToDevice"
  multiply.21 = f32[16,256]{0,1} multiply(broadcast.20, custom-call.19)
  cp2 = f32[16,256]{1,0} copy(multiply.21)
  get-tuple-element.14 = f32[16,256]{1,0} get-tuple-element(opt-barrier.12), index=1
  custom-call.18 = f32[16,256]{1,0} custom-call(get-tuple-element.14), custom_call_target="MoveToDevice"
  multiply.22 = f32[16,256]{1,0} multiply(cp2, custom-call.18)
  get-tuple-element.13 = f32[16,256]{0,1} get-tuple-element(opt-barrier.12), index=0
  custom-call.17 = f32[16,256]{0,1} custom-call(get-tuple-element.13), custom_call_target="MoveToDevice"
  cp3 = f32[16,256]{1,0} copy(custom-call.17)
  ROOT multiply.23 = f32[16,256]{1,0} multiply(multiply.22, cp3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call.18");
  ASSERT_NE(custom_call, nullptr);
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(custom_call->shape().layout(), LayoutUtil::MakeLayout({0, 1}));
  EXPECT_EQ(custom_call->users()[0]->shape().layout(),
            LayoutUtil::MakeLayout({1, 0}));

  custom_call = FindInstruction(module.get(), "custom-call.19");
  ASSERT_NE(custom_call, nullptr);
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(custom_call->shape().layout(),
            LayoutUtil::MakeLayout({0, 1}, {Tile{{8, 128}}}));
  EXPECT_EQ(custom_call->users()[0]->shape().layout(),
            LayoutUtil::MakeLayout({1, 0}));
}

TEST_F(HostOffloadLegalizeTest, DUSSameLayoutForOperandAndUpdate_1) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[16,512,532]{1,2,0})->bf16[1,16,512,532]{2,3,1,0}}

ENTRY main.24 {
  constant_0 = s32[] constant(0)
  cs0 = bf16[] constant(0)
  broadcast = bf16[20,16,512,532]{3,2,1,0}  broadcast(cs0), dimensions={}
  cp = bf16[20,16,512,532]{3,2,1,0} copy(broadcast)
  custom-call.8 = bf16[20,16,512,532]{3,2,1,0} custom-call(cp), custom_call_target="MoveToHost"
  copy = bf16[20,16,512,532]{2,3,1,0} copy(custom-call.8)
  arg1 = bf16[16,512,532]{1,2,0} parameter(0)
  copy.17302 = bf16[16,512,532]{2,1,0} copy(arg1)
  bitcast.6100 = bf16[1,16,512,532]{3,2,1,0} bitcast(copy.17302)
  copy.20241 = bf16[1,16,512,532]{2,3,1,0} copy(bitcast.6100)
  custom-call.6720 = bf16[1,16,512,532]{2,3,1,0} custom-call(copy.20241), custom_call_target="MoveToHost"
  dynamic-update-slice.6830 = bf16[20,16,512,532]{2,3,1,0} dynamic-update-slice(copy, custom-call.6720, constant_0, constant_0, constant_0, constant_0)
  dynamic_slice_0 = bf16[1,16,512,532]{2,3,1,0} dynamic-slice(dynamic-update-slice.6830, constant_0, constant_0, constant_0, constant_0), dynamic_slice_sizes={1,16,512,532}
  ROOT custom_call_0.1 = bf16[1,16,512,532]{2,3,1,0} custom-call(dynamic_slice_0), custom_call_target="MoveToDevice"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* dus =
      FindInstruction(module.get(), "dynamic-update-slice.6830");
  ASSERT_NE(dus, nullptr);
  EXPECT_EQ(dus->operand(0)->shape().layout(),
            dus->operand(1)->shape().layout());
  EXPECT_EQ(dus->shape().layout(), dus->operand(1)->shape().layout());

  const HloInstruction* custom_call =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_TRUE(custom_call->IsCustomCall(
      memory_annotations::kMoveToDeviceCustomCallTarget));
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(custom_call->shape().layout(),
            LayoutUtil::MakeLayout({3, 2, 1, 0}));
  EXPECT_EQ(custom_call->users()[0]->shape().layout(),
            LayoutUtil::MakeLayout({2, 3, 1, 0}));
}

TEST_F(HostOffloadLegalizeTest, DUSSameLayoutForOperandAndUpdate_2) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[16,512,532]{1,2,0})->bf16[1,16,512,532]{2,3,1,0}}

ENTRY main.24 {
  constant_0 = s32[] constant(0)
  cs0 = bf16[] constant(0)
  broadcast = bf16[20,16,512,532]{3,2,1,0}  broadcast(cs0), dimensions={}
  cp = bf16[20,16,512,532]{3,2,1,0} copy(broadcast)
  custom-call.8 = bf16[20,16,512,532]{3,2,1,0} custom-call(cp), custom_call_target="MoveToHost"
  copy = bf16[20,16,512,532]{2,3,1,0} copy(custom-call.8)
  arg1 = bf16[16,512,532]{1,2,0} parameter(0)
  copy.17302 = bf16[16,512,532]{2,1,0} copy(arg1)
  custom-call.6720 = bf16[16,512,532]{2,1,0} custom-call(copy.17302), custom_call_target="MoveToHost"
  bitcast.6100 = bf16[1,16,512,532]{3,2,1,0} bitcast(custom-call.6720)
  copy.20241 = bf16[1,16,512,532]{2,3,1,0} copy(bitcast.6100)
  dynamic-update-slice.6830 = bf16[20,16,512,532]{2,3,1,0} dynamic-update-slice(copy, copy.20241, constant_0, constant_0, constant_0, constant_0)
  dynamic_slice_0 = bf16[1,16,512,532]{2,3,1,0} dynamic-slice(dynamic-update-slice.6830, constant_0, constant_0, constant_0, constant_0), dynamic_slice_sizes={1,16,512,532}
  ROOT custom_call_0.1 = bf16[1,16,512,532]{2,3,1,0} custom-call(dynamic_slice_0), custom_call_target="MoveToDevice"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* dus =
      FindInstruction(module.get(), "dynamic-update-slice.6830");
  ASSERT_NE(dus, nullptr);
  EXPECT_EQ(dus->operand(0)->shape().layout(),
            dus->operand(1)->shape().layout());
  EXPECT_EQ(dus->shape().layout(), dus->operand(1)->shape().layout());

  const HloInstruction* custom_call =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_TRUE(custom_call->IsCustomCall(
      memory_annotations::kMoveToDeviceCustomCallTarget));
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(custom_call->shape().layout(),
            LayoutUtil::MakeLayout({3, 2, 1, 0}));
  EXPECT_EQ(custom_call->users()[0]->shape().layout(),
            LayoutUtil::MakeLayout({2, 3, 1, 0}));
}

TEST_F(HostOffloadLegalizeTest, LlmActivationHostMemoryMultipleConsumers) {
  absl::string_view hlo_string = R"(
HloModule llm_while

producing_while_condition {
  producing_condition_param = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  producing_condition_current_iteration_index = s32[] get-tuple-element(producing_condition_param), index=0
  producing_condition_iteration_count = s32[] constant(96)
  ROOT producing_condition_result = pred[] compare(producing_condition_current_iteration_index, producing_condition_iteration_count), direction=LT
}

consuming_while_condition {
  consuming_condition_param = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  consuming_condition_current_iteration_index = s32[] get-tuple-element(consuming_condition_param), index=0
  consuming_condition_iteration_count = s32[] constant(96)
  ROOT consuming_condition_result = pred[] compare(consuming_condition_current_iteration_index, consuming_condition_iteration_count), direction=LT
}

producing_while_body {
  input_tuple.0 = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  current_iteration_index.0 = s32[] get-tuple-element(input_tuple.0), index=0
  data_0.0 = f32[96,8,6,2048,2048]{0,1,2,3,4} get-tuple-element(input_tuple.0), index=1
  constant_0.0 = s32[] constant(0)
  constant_1.0 = s32[] constant(1)
  constant_96 = s32[] constant(96)

  /* Create dummy data used in DUS */
  cs_dummy = f32[] constant(0)
  slice_data_0 = f32[1,8,6,2048,2048] broadcast(cs_dummy), dimensions={}

  /* Build DUS index */
  compare_result.0 = pred[] compare(current_iteration_index.0, constant_0.0), direction=LT
  add_result = s32[] add(current_iteration_index.0, constant_96)
  select_result.0 = s32[] select(compare_result.0, add_result, current_iteration_index.0)

  /* Annotate DUS for offload */
  custom_call_0.0 = f32[1,8,6,2048,2048] custom-call(slice_data_0), custom_call_target="MoveToHost"

  dynamic_update_slice_0 = f32[96,8,6,2048,2048]{0,1,2,3,4} dynamic-update-slice(data_0.0, custom_call_0.0, select_result.0, constant_0.0, constant_0.0, constant_0.0, constant_0.0)

  /* Increment iteration index */
  incremented_index.0 = s32[] add(current_iteration_index.0, constant_1.0)
  ROOT tuple_result.0 = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) tuple(incremented_index.0, dynamic_update_slice_0)
}

consuming_while_body {
  input_tuple.1 = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) parameter(0)
  current_iteration_index.1 = s32[] get-tuple-element(input_tuple.1), index=0
  data_0.1 = f32[96,8,6,2048,2048]{0,1,3,2,4} get-tuple-element(input_tuple.1), index=1
  constant_0.1 = s32[] constant(0)
  constant_1.1 = s32[] constant(1)
  constant_95 = s32[] constant(95)
  constant_191 = s32[] constant(191)

  /* Build DS index */
  subtract_0 = s32[] subtract(constant_95, current_iteration_index.1)
  compare_result.1 = pred[] compare(subtract_0, constant_0.1), direction=LT
  subtract_1 = s32[] subtract(constant_191, current_iteration_index.1)
  select_result.1 = s32[] select(compare_result.1, subtract_1, subtract_0)

  dynamic_slice_0 = f32[1,8,6,2048,2048] dynamic-slice(data_0.1, select_result.1, constant_0.1, constant_0.1, constant_0.1, constant_0.1), dynamic_slice_sizes={1,8,6,2048,2048}

  /* Annotate DS for offload */
  custom_call_0.1 = f32[1,8,6,2048,2048] custom-call(dynamic_slice_0), custom_call_target="MoveToDevice"

  /* Do some work with the dynamic slice outputs. */
  tanh_0 = f32[1,8,6,2048,2048] tanh(custom_call_0.1)

  /* Increment iteration index */
  incremented_index.1 = s32[] add(current_iteration_index.1, constant_1.1)
  ROOT tuple_result.1 = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) tuple(incremented_index.1, data_0.1)
}

ENTRY main {
  entry_param_0 = f32[] parameter(0)
  entry_param_1 = s32[] parameter(1)
  entry_param_2 = s32[] parameter(2)
  cs0 = f32[] constant(0)
  broadcast_0 = f32[96,8,6,2048,2048]{0,1,2,3,4} broadcast(cs0), dimensions={}
  constant_s32_0 = s32[] constant(0)
  tuple_for_producing_while = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) tuple(constant_s32_0, broadcast_0)
  producing_while = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) while(tuple_for_producing_while), condition=producing_while_condition, body=producing_while_body
  while_output_1 = f32[96,8,6,2048,2048]{0,1,2,3,4} get-tuple-element(producing_while), index=1
  cp = f32[96,8,6,2048,2048]{0,1,3,2,4} copy(while_output_1)
  tuple_for_consuming_while = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) tuple(constant_s32_0, cp)
  consuming_while = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) while(tuple_for_consuming_while), condition=consuming_while_condition, body=consuming_while_body
  second_while_output = f32[96,8,6,2048,2048]{0,1,3,2,4} get-tuple-element(consuming_while), index=1
  final_dynamic_slice_0 = f32[1,8,6,2048,2048] dynamic-slice(second_while_output, entry_param_1, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,8,6,2048,2048}
  final_host_to_device_custom_call_0 = f32[1,8,6,2048,2048] custom-call(final_dynamic_slice_0), custom_call_target="MoveToDevice"
  final_slice_0 = f32[1,8,6,2048,2048] slice(second_while_output), slice={[41:42], [0:8], [0:6], [0:2048], [0:2048]}
  final_host_to_device_custom_call_1 = f32[1,8,6,2048,2048] custom-call(final_slice_0), custom_call_target="MoveToDevice"
  ROOT add = f32[1,8,6,2048,2048] add(final_host_to_device_custom_call_0, final_host_to_device_custom_call_1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  EXPECT_TRUE(changed);
  HloInstruction* copy = FindInstruction(module.get(), HloOpcode::kCopy);
  HloInstruction* consuming_while =
      FindInstruction(module.get(), "consuming_while");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(consuming_while, nullptr);
  EXPECT_EQ(copy->parent(), consuming_while->while_body());
}

TEST_F(HostOffloadLegalizeTest, LlmActivationHostMemoryMultipleCopies) {
  absl::string_view hlo_string = R"(
HloModule llm_while

producing_while_condition {
  producing_condition_param = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  producing_condition_current_iteration_index = s32[] get-tuple-element(producing_condition_param), index=0
  producing_condition_iteration_count = s32[] constant(96)
  ROOT producing_condition_result = pred[] compare(producing_condition_current_iteration_index, producing_condition_iteration_count), direction=LT
}

consuming_while_condition {
  consuming_condition_param = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  consuming_condition_current_iteration_index = s32[] get-tuple-element(consuming_condition_param), index=0
  consuming_condition_iteration_count = s32[] constant(96)
  ROOT consuming_condition_result = pred[] compare(consuming_condition_current_iteration_index, consuming_condition_iteration_count), direction=LT
}

producing_while_body {
  input_tuple.0 = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) parameter(0)
  current_iteration_index.0 = s32[] get-tuple-element(input_tuple.0), index=0
  data_0.0 = f32[96,8,6,2048,2048]{0,1,2,3,4} get-tuple-element(input_tuple.0), index=1
  constant_0.0 = s32[] constant(0)
  constant_1.0 = s32[] constant(1)
  constant_96 = s32[] constant(96)

  /* Create dummy data used in DUS */
  cs_dummy = f32[] constant(0)
  slice_data_0 = f32[1,8,6,2048,2048] broadcast(cs_dummy), dimensions={}

  /* Build DUS index */
  compare_result.0 = pred[] compare(current_iteration_index.0, constant_0.0), direction=LT
  add_result = s32[] add(current_iteration_index.0, constant_96)
  select_result.0 = s32[] select(compare_result.0, add_result, current_iteration_index.0)

  /* Annotate DUS for offload */
  custom_call_0.0 = f32[1,8,6,2048,2048] custom-call(slice_data_0), custom_call_target="MoveToHost"

  dynamic_update_slice_0 = f32[96,8,6,2048,2048]{0,1,2,3,4} dynamic-update-slice(data_0.0, custom_call_0.0, select_result.0, constant_0.0, constant_0.0, constant_0.0, constant_0.0)

  /* Increment iteration index */
  incremented_index.0 = s32[] add(current_iteration_index.0, constant_1.0)
  ROOT tuple_result.0 = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) tuple(incremented_index.0, dynamic_update_slice_0)
}

consuming_while_body {
  input_tuple.1 = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) parameter(0)
  current_iteration_index.1 = s32[] get-tuple-element(input_tuple.1), index=0
  data_0.1 = f32[96,8,6,2048,2048]{0,1,3,2,4} get-tuple-element(input_tuple.1), index=1
  constant_0.1 = s32[] constant(0)
  constant_1.1 = s32[] constant(1)
  constant_95 = s32[] constant(95)
  constant_191 = s32[] constant(191)

  /* Build DS index */
  subtract_0 = s32[] subtract(constant_95, current_iteration_index.1)
  compare_result.1 = pred[] compare(subtract_0, constant_0.1), direction=LT
  subtract_1 = s32[] subtract(constant_191, current_iteration_index.1)
  select_result.1 = s32[] select(compare_result.1, subtract_1, subtract_0)

  dynamic_slice_0 = f32[1,8,6,2048,2048] dynamic-slice(data_0.1, select_result.1, constant_0.1, constant_0.1, constant_0.1, constant_0.1), dynamic_slice_sizes={1,8,6,2048,2048}

  /* Annotate DS for offload */
  custom_call_0.1 = f32[1,8,6,2048,2048] custom-call(dynamic_slice_0), custom_call_target="MoveToDevice"

  /* Do some work with the dynamic slice outputs. */
  tanh_0 = f32[1,8,6,2048,2048] tanh(custom_call_0.1)

  /* Increment iteration index */
  incremented_index.1 = s32[] add(current_iteration_index.1, constant_1.1)
  ROOT tuple_result.1 = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) tuple(incremented_index.1, data_0.1)
}

ENTRY main {
  entry_param_0 = f32[] parameter(0)
  entry_param_1 = s32[] parameter(1)
  entry_param_2 = s32[] parameter(2)
  cs0 = f32[] constant(0)
  broadcast_0 = f32[96,8,6,2048,2048]{0,1,2,3,4} broadcast(cs0), dimensions={}
  constant_s32_0 = s32[] constant(0)
  tuple_for_producing_while = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) tuple(constant_s32_0, broadcast_0)
  producing_while = (s32[], f32[96,8,6,2048,2048]{0,1,2,3,4}) while(tuple_for_producing_while), condition=producing_while_condition, body=producing_while_body
  while_output_1 = f32[96,8,6,2048,2048]{0,1,2,3,4} get-tuple-element(producing_while), index=1
  cp = f32[96,8,6,2048,2048]{0,1,3,2,4} copy(while_output_1)
  cp1 = f32[96,8,6,2048,2048]{0,1,3,2,4} copy(cp)
  tuple_for_consuming_while = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) tuple(constant_s32_0, cp1)
  consuming_while = (s32[], f32[96,8,6,2048,2048]{0,1,3,2,4}) while(tuple_for_consuming_while), condition=consuming_while_condition, body=consuming_while_body
  second_while_output = f32[96,8,6,2048,2048]{0,1,3,2,4} get-tuple-element(consuming_while), index=1
  final_dynamic_slice_0 = f32[1,8,6,2048,2048] dynamic-slice(second_while_output, entry_param_1, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0), dynamic_slice_sizes={1,8,6,2048,2048}
  final_host_to_device_custom_call_0 = f32[1,8,6,2048,2048] custom-call(final_dynamic_slice_0), custom_call_target="MoveToDevice"
  final_slice_0 = f32[1,8,6,2048,2048] slice(second_while_output), slice={[41:42], [0:8], [0:6], [0:2048], [0:2048]}
  final_host_to_device_custom_call_1 = f32[1,8,6,2048,2048] custom-call(final_slice_0), custom_call_target="MoveToDevice"
  ROOT add = f32[1,8,6,2048,2048] add(final_host_to_device_custom_call_0, final_host_to_device_custom_call_1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  EXPECT_TRUE(changed);
  HloInstruction* copy_0 = FindInstruction(module.get(), "cp.2");
  HloInstruction* copy_1 = FindInstruction(module.get(), "cp1.2");
  HloInstruction* consuming_while =
      FindInstruction(module.get(), "consuming_while");
  ASSERT_NE(copy_0, nullptr);
  ASSERT_NE(copy_1, nullptr);
  ASSERT_NE(consuming_while, nullptr);
  EXPECT_EQ(copy_0->parent(), module->entry_computation());
  EXPECT_EQ(copy_1->operand(0), copy_0);
}

TEST_F(HostOffloadLegalizeTest, MoveCopyOverBitcast) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[1,1,16384,4,256]{4,3,2,1,0:T(4,128)(2,1)S(5)})->bf16[1,16384,4,256]{3,1,2,0:T(8,128)(2,1)}}

ENTRY main {
  param = bf16[1,1,16384,4,256]{4,3,2,1,0:T(4,128)(2,1)} parameter(0)
  copy = bf16[1,1,16384,4,256]{4,2,3,1,0:T(8,128)(2,1)} copy(param)
  bitcast = bf16[1,16384,4,256]{3,1,2,0:T(8,128)(2,1)} bitcast(copy)
  custom-call = bf16[1,16384,4,256]{3,1,2,0:T(8,128)(2,1)} custom-call(bitcast), custom_call_target="MoveToDevice"
  ROOT add = bf16[1,16384,4,256]{3,1,2,0:T(8,128)(2,1)} add(custom-call, custom-call)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  EXPECT_TRUE(changed);
  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call");
  ASSERT_NE(custom_call, nullptr);
  EXPECT_EQ(
      custom_call->shape().layout(),
      LayoutUtil::MakeLayout({3, 2, 1, 0}, {Tile{{4, 128}}, Tile{{2, 1}}}));
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(
      custom_call->users()[0]->shape().layout(),
      LayoutUtil::MakeLayout({3, 1, 2, 0}, {Tile{{8, 128}}, Tile{{2, 1}}}));
}

TEST_F(HostOffloadLegalizeTest, MoveCopyOverBitcast_2) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[1,16384,4,256]{3,2,1,0:T(4,128)(2,1)S(5)})->bf16[1,1,16384,4,256]{4,3,1,2,0:T(8,128)(2,1)}}

ENTRY main {
  param = bf16[1,16384,4,256]{3,2,1,0:T(4,128)(2,1)} parameter(0)
  copy = bf16[1,16384,4,256]{2,3,1,0:T(8,128)(2,1)} copy(param)
  bitcast = bf16[1,1,16384,4,256]{4,3,1,2,0:T(8,128)(2,1)} bitcast(copy)
  custom-call = bf16[1,1,16384,4,256]{4,3,1,2,0:T(8,128)(2,1)} custom-call(bitcast), custom_call_target="MoveToDevice"
  ROOT add = bf16[1,1,16384,4,256]{4,3,1,2,0:T(8,128)(2,1)} add(custom-call, custom-call)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  EXPECT_TRUE(changed);
  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call");
  ASSERT_NE(custom_call, nullptr);
  EXPECT_EQ(
      custom_call->shape().layout(),
      LayoutUtil::MakeLayout({4, 3, 2, 1, 0}, {Tile{{4, 128}}, Tile{{2, 1}}}));
  ASSERT_FALSE(custom_call->users().empty());
  EXPECT_EQ(custom_call->users()[0]->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(
      custom_call->users()[0]->shape().layout(),
      LayoutUtil::MakeLayout({3, 4, 2, 1, 0}, {Tile{{8, 128}}, Tile{{2, 1}}}));
}

TEST_F(HostOffloadLegalizeTest, MoveCopyUp) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[4,4,128,8]{2,0,1,3:T(8,128)(2,1)})->bf16[4,4,128,8]{2,3,1,0:T(8,128)(2,1)S(5)}}

ENTRY main {
  param = bf16[4,4,128,8]{2,0,1,3:T(8,128)(2,1)} parameter(0)
  custom_call = bf16[4,4,128,8]{2,0,1,3:T(8,128)(2,1)} custom-call(param), custom_call_target="MoveToHost"
  ROOT copy = bf16[4,4,128,8]{2,3,1,0:T(8,128)(2,1)S(5)} copy(custom_call)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  ASSERT_TRUE(changed);
  // Check that the custom call and copy have swapped places.
  HloInstruction* custom_call = FindInstruction(module.get(), "custom_call");
  ASSERT_NE(custom_call, nullptr);
  EXPECT_TRUE(custom_call->IsRoot());
  EXPECT_TRUE(custom_call->IsCustomCall(
      memory_annotations::kMoveToHostCustomCallTarget));
  const HloInstruction* copy = custom_call->operand(0);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  const HloInstruction* param = copy->operand(0);
  EXPECT_EQ(param->opcode(), HloOpcode::kParameter);
}

// Check that HostOffloadLegalize doesn't crash when the base operand of the
// dynamic-update-slice is a parameter.
TEST_F(HostOffloadLegalizeTest, NoCrashBaseIsStreamed) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(f32[8,512,64]{1,2,0:T(8,128)S(5)}, f32[1,512,64]{1,2,0:T(8,128)}, s32[]{:T(128)})->f32[8,512,64]{1,2,0:T(8,128)S(5)}}

ENTRY main {
  param1 = f32[8,512,64]{1,2,0:T(8,128)S(5)} parameter(0)
  param2 = f32[1,512,64]{1,2,0:T(8,128)} parameter(1)
  custom_call = f32[1,512,64]{1,2,0:T(8,128)S(5)} custom-call(param2), custom_call_target="MoveToHost"
  param3 = s32[]{:T(128)} parameter(2)
  constant = s32[]{:T(128)} constant(0)
  ROOT dynamic-update-slice = f32[8,512,64]{1,2,0:T(8,128)} dynamic-update-slice(param1, param2, param3, constant, constant)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  ASSERT_FALSE(changed);
}

TEST_F(HostOffloadLegalizeTest, MoveCopyOverTransposingBitcast) {
  absl::string_view hlo_string = R"(
HloModule jit_f, entry_computation_layout={(bf16[1,1,16384,8,256]{4,3,2,1,0:T(4,128)(2,1)S(5)})->bf16[1,1,16384,8,256]{4,3,2,1,0:T(8,128)(2,1)}}

ENTRY main {
  param = bf16[1,1,16384,8,256]{4,3,2,1,0:T(4,128)(2,1)} parameter(0)
  copy = bf16[1,1,16384,8,256]{4,2,3,1,0:T(8,128)(2,1)} copy(param)
  bitcast = bf16[1,1,16384,8,256]{4,3,2,1,0:T(8,128)(2,1)} bitcast(copy)
  custom-call = bf16[1,1,16384,8,256]{4,3,2,1,0:T(8,128)(2,1)} custom-call(bitcast), custom_call_target="MoveToDevice"
  ROOT add = bf16[1,1,16384,8,256]{4,3,2,1,0:T(8,128)(2,1)} add(custom-call, custom-call)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));

  EXPECT_TRUE(changed);
  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call");
  ASSERT_NE(custom_call, nullptr);
  EXPECT_EQ(
      custom_call->shape().layout(),
      LayoutUtil::MakeLayout({4, 2, 3, 1, 0}, {Tile{{4, 128}}, Tile{{2, 1}}}));
  ASSERT_FALSE(custom_call->users().empty());
  HloInstruction* copy = custom_call->users()[0];
  EXPECT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(
      copy->shape().layout(),
      LayoutUtil::MakeLayout({4, 3, 2, 1, 0}, {Tile{{8, 128}}, Tile{{2, 1}}}));
}

TEST_F(HostOffloadLegalizeTest, MoveCopyOverCyclicTransposingBitcast) {
  constexpr absl::string_view kForwardCycleF32Hlo = R"hlo(
HloModule jit_forward_cycle, entry_computation_layout={(f32[8,8,8,128]{3,0,1,2:T(8,128)S(5)})->f32[8,8,8,128]{3,2,1,0:T(8,128)}}

ENTRY main {
  param = f32[8,8,8,128]{3,0,1,2:T(8,128)} parameter(0)
  copy = f32[8,8,8,128]{3,0,2,1:T(8,128)} copy(param)
  bitcast = f32[8,8,8,128]{3,2,1,0:T(8,128)} bitcast(copy)
  custom-call = f32[8,8,8,128]{3,2,1,0:T(8,128)} custom-call(bitcast), custom_call_target="MoveToDevice"
  ROOT add = f32[8,8,8,128]{3,2,1,0:T(8,128)} add(custom-call, custom-call)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> forward_module,
                       ParseAndReturnVerifiedModule(kForwardCycleF32Hlo));
  ASSERT_OK_AND_ASSIGN(bool forward_changed,
                       RunHostOffloadLegalize(forward_module.get()));
  EXPECT_TRUE(forward_changed);
  HloInstruction* forward_call =
      FindInstruction(forward_module.get(), "custom-call");
  ASSERT_NE(forward_call, nullptr);
  EXPECT_EQ(forward_call->shape().layout(),
            LayoutUtil::MakeLayout({3, 2, 0, 1}, {Tile{{8, 128}}}));
  ASSERT_FALSE(forward_call->users().empty());
  HloInstruction* forward_copy = forward_call->users()[0];
  EXPECT_EQ(forward_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(forward_copy->shape().layout(),
            LayoutUtil::MakeLayout({3, 2, 1, 0}, {Tile{{8, 128}}}));

  constexpr absl::string_view kReverseCycleBf16Hlo = R"hlo(
HloModule jit_reverse_cycle, entry_computation_layout={(bf16[8,8,8,256]{3,0,1,2:T(4,128)(2,1)S(5)})->bf16[8,8,8,256]{3,0,1,2:T(8,128)(2,1)}}

ENTRY main {
  param = bf16[8,8,8,256]{3,0,1,2:T(4,128)(2,1)} parameter(0)
  copy = bf16[8,8,8,256]{3,1,2,0:T(8,128)(2,1)} copy(param)
  bitcast = bf16[8,8,8,256]{3,0,1,2:T(8,128)(2,1)} bitcast(copy)
  custom-call = bf16[8,8,8,256]{3,0,1,2:T(8,128)(2,1)} custom-call(bitcast), custom_call_target="MoveToDevice"
  ROOT add = bf16[8,8,8,256]{3,0,1,2:T(8,128)(2,1)} add(custom-call, custom-call)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> reverse_module,
                       ParseAndReturnVerifiedModule(kReverseCycleBf16Hlo));
  ASSERT_OK_AND_ASSIGN(bool reverse_changed,
                       RunHostOffloadLegalize(reverse_module.get()));
  EXPECT_TRUE(reverse_changed);
  HloInstruction* reverse_call =
      FindInstruction(reverse_module.get(), "custom-call");
  ASSERT_NE(reverse_call, nullptr);
  EXPECT_EQ(
      reverse_call->shape().layout(),
      LayoutUtil::MakeLayout({3, 2, 0, 1}, {Tile{{4, 128}}, Tile{{2, 1}}}));
  ASSERT_FALSE(reverse_call->users().empty());
  HloInstruction* reverse_copy = reverse_call->users()[0];
  EXPECT_EQ(reverse_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(
      reverse_copy->shape().layout(),
      LayoutUtil::MakeLayout({3, 0, 1, 2}, {Tile{{8, 128}}, Tile{{2, 1}}}));
}

TEST_F(HostOffloadLegalizeTest, MoveCopyDownWithSort) {
  const std::string& hlo_string = R"(
HloModule test_module

compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  p3 = f32[] parameter(3)
  ROOT cmp = pred[] compare(p0, p1), direction=LT
}

ENTRY main {
  p0 = f32[16,256]{0,1} parameter(0)
  p1 = f32[16,256]{0,1} parameter(1)
  offload = f32[16,256]{0,1} custom-call(p0), custom_call_target="MoveToHost"
  cp = f32[16,256]{1,0} copy(offload)
  sort = (f32[16,256]{1,0}, f32[16,256]{0,1}) sort(cp, p1), dimensions={0}, to_apply=compare
  gte0 = f32[16,256]{1,0} get-tuple-element(sort), index=0
  gte1 = f32[16,256]{0,1} get-tuple-element(sort), index=1
  load = f32[16,256]{1,0} custom-call(gte0), custom_call_target="MoveToDevice"
  ROOT root = (f32[16,256]{1,0}, f32[16,256]{0,1}) tuple(load, gte1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
  EXPECT_TRUE(changed);
  HloInstruction* sort = FindInstruction(module.get(), "sort");
  ASSERT_NE(sort, nullptr);
  HloInstruction* offload = FindInstruction(module.get(), "offload");
  ASSERT_NE(offload, nullptr);
  EXPECT_EQ(sort->operand(0), offload);
  EXPECT_EQ(FindInstruction(module.get(), "cp"), nullptr);
}

TEST_F(HostOffloadLegalizeTest,
       MoveCopyOverDynamicSliceInWhileUpdatesAfterCopyTiling) {
  absl::string_view hlo_string = R"(
HloModule host_offload_repro, entry_computation_layout={(f32[10,103,44]{1,2,0:T(8,128)S(5)})->f32[10,1,44]{2,1,0:T(1,128)}}

while_cond {
  param = (s32[]{:T(128)}, f32[10,1,44]{2,1,0:T(1,128)}, f32[10,103,44]{2,1,0:T(8,128)}) parameter(0)
  step = s32[]{:T(128)} get-tuple-element(param), index=0
  limit = s32[]{:T(128)} constant(8)
  ROOT cond = pred[] compare(step, limit), direction=LT
}

while_body {
  param = (s32[]{:T(128)}, f32[10,1,44]{2,1,0:T(1,128)}, f32[10,103,44]{2,1,0:T(8,128)}) parameter(0)
  step = s32[]{:T(128)} get-tuple-element(param), index=0
  acc = f32[10,1,44]{2,1,0:T(1,128)} get-tuple-element(param), index=1
  x = f32[10,103,44]{2,1,0:T(8,128)} get-tuple-element(param), index=2
  c0 = s32[]{:T(128)} constant(0)
  c1 = s32[]{:T(128)} constant(1)
  c4 = s32[]{:T(128)} constant(4)
  div = s32[]{:T(128)} divide(step, c4)
  aligned_start = s32[]{:T(128)} multiply(div, c4)
  slice_4 = f32[10,4,44]{2,1,0:T(4,128)} dynamic-slice(x, c0, aligned_start, c0), dynamic_slice_sizes={10,4,44}
  move_to_dev = f32[10,4,44]{2,1,0:T(4,128)} custom-call(slice_4), custom_call_target="MoveToDevice"
  rel_start = s32[]{:T(128)} subtract(step, aligned_start)
  slice_1 = f32[10,1,44]{2,1,0:T(1,128)} dynamic-slice(move_to_dev, c0, rel_start, c0), dynamic_slice_sizes={10,1,44}
  new_acc = f32[10,1,44]{2,1,0:T(1,128)} add(acc, slice_1)
  next_step = s32[]{:T(128)} add(step, c1)
  ROOT out = (s32[]{:T(128)}, f32[10,1,44]{2,1,0:T(1,128)}, f32[10,103,44]{2,1,0:T(8,128)}) tuple(next_step, new_acc, x)
}

ENTRY main {
  x_host = f32[10,103,44]{1,2,0:T(8,128)} parameter(0)
  copy = f32[10,103,44]{2,1,0:T(8,128)} copy(x_host)
  c0_s32 = s32[]{:T(128)} constant(0)
  c0_f32 = f32[]{:T(128)} constant(0)
  init_acc = f32[10,1,44]{2,1,0:T(1,128)} broadcast(c0_f32), dimensions={}
  init_tuple = (s32[]{:T(128)}, f32[10,1,44]{2,1,0:T(1,128)}, f32[10,103,44]{2,1,0:T(8,128)}) tuple(c0_s32, init_acc, copy)
  loop = (s32[]{:T(128)}, f32[10,1,44]{2,1,0:T(1,128)}, f32[10,103,44]{2,1,0:T(8,128)}) while(init_tuple), condition=while_cond, body=while_body
  ROOT res = f32[10,1,44]{2,1,0:T(1,128)} get-tuple-element(loop), index=1
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HostOffloadLegalize pass;
  pass.SetLayoutUpdater(UpdateCompact2DTile);
  ASSERT_OK_AND_ASSIGN(const bool changed,
                       RunHostOffloadLegalize(module.get(), std::move(pass)));
  EXPECT_TRUE(changed);

  HloInstruction* slice_4 = FindInstruction(module.get(), "slice_4");
  ASSERT_NE(slice_4, nullptr);
  EXPECT_EQ(slice_4->shape().layout(),
            LayoutUtil::MakeLayout({1, 2, 0}, {Tile{{8, 128}}}));
  ASSERT_EQ(slice_4->user_count(), 1);
  HloInstruction* move_to_dev = slice_4->users()[0];
  EXPECT_TRUE(move_to_dev->IsCustomCall(
      memory_annotations::kMoveToDeviceCustomCallTarget));
  EXPECT_EQ(move_to_dev->shape().layout(),
            LayoutUtil::MakeLayout({1, 2, 0}, {Tile{{8, 128}}}));
  ASSERT_EQ(move_to_dev->user_count(), 1);
  HloInstruction* sunk_copy = move_to_dev->users()[0];
  EXPECT_EQ(sunk_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(sunk_copy->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{4, 128}}}));
}

TEST_F(HostOffloadLegalizeTest,
       MoveCopyOverDynamicSliceUpdatesBeforeCopyTiling) {
  absl::string_view hlo_string = R"(
HloModule host_offload_before_tiling, entry_computation_layout={(f32[10,103,44]{2,1,0:T(8,128)S(5)})->f32[10,4,44]{1,2,0:T(8,128)}}

ENTRY main {
  x_host = f32[10,103,44]{2,1,0:T(8,128)} parameter(0)
  copy = f32[10,103,44]{1,2,0:T(8,128)} copy(x_host)
  c0 = s32[]{:T(128)} constant(0)
  slice_4 = f32[10,4,44]{1,2,0:T(8,128)} dynamic-slice(copy, c0, c0, c0), dynamic_slice_sizes={10,4,44}
  move_to_dev = f32[10,4,44]{1,2,0:T(8,128)} custom-call(slice_4), custom_call_target="MoveToDevice"
  ROOT res = f32[10,4,44]{1,2,0:T(8,128)} add(move_to_dev, move_to_dev)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HostOffloadLegalize pass;
  pass.SetLayoutUpdater(UpdateCompact2DTile);
  ASSERT_OK_AND_ASSIGN(const bool changed,
                       RunHostOffloadLegalize(module.get(), std::move(pass)));
  EXPECT_TRUE(changed);

  HloInstruction* slice_4 = FindInstruction(module.get(), "slice_4");
  ASSERT_NE(slice_4, nullptr);
  EXPECT_EQ(slice_4->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{4, 128}}}));
  ASSERT_EQ(slice_4->user_count(), 1);
  HloInstruction* move_to_dev = slice_4->users()[0];
  EXPECT_TRUE(move_to_dev->IsCustomCall(
      memory_annotations::kMoveToDeviceCustomCallTarget));
  EXPECT_EQ(move_to_dev->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{4, 128}}}));
  ASSERT_EQ(move_to_dev->user_count(), 1);
  HloInstruction* sunk_copy = move_to_dev->users()[0];
  EXPECT_EQ(sunk_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(sunk_copy->shape().layout(),
            LayoutUtil::MakeLayout({1, 2, 0}, {Tile{{8, 128}}}));
}

TEST_F(HostOffloadLegalizeTest,
       MoveCopyOverDynamicUpdateSliceUpdatesUpdateTiling) {
  absl::string_view hlo_string = R"(
HloModule host_offload_dus_update_tiling, entry_computation_layout={(f32[10,1,44]{1,2,0:T(8,128)})->f32[10,4,44]{1,2,0:T(8,128)}}

ENTRY main {
  c0 = s32[]{:T(128)} constant(0)
  zero = f32[]{:T(128)} constant(0)
  broadcast = f32[10,103,44]{2,1,0:T(8,128)} broadcast(zero), dimensions={}
  buffer_host = f32[10,103,44]{2,1,0:T(8,128)} custom-call(broadcast), custom_call_target="MoveToHost"
  copy = f32[10,103,44]{1,2,0:T(8,128)} copy(buffer_host)
  update = f32[10,1,44]{1,2,0:T(8,128)} parameter(0)
  update_host = f32[10,1,44]{1,2,0:T(8,128)} custom-call(update), custom_call_target="MoveToHost"
  dus = f32[10,103,44]{1,2,0:T(8,128)} dynamic-update-slice(copy, update_host, c0, c0, c0)
  slice_4 = f32[10,4,44]{1,2,0:T(8,128)} dynamic-slice(dus, c0, c0, c0), dynamic_slice_sizes={10,4,44}
  ROOT move_to_dev = f32[10,4,44]{1,2,0:T(8,128)} custom-call(slice_4), custom_call_target="MoveToDevice"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HostOffloadLegalize pass;
  pass.SetLayoutUpdater(UpdateCompact2DTile);
  ASSERT_OK_AND_ASSIGN(const bool changed,
                       RunHostOffloadLegalize(module.get(), std::move(pass)));
  EXPECT_TRUE(changed);

  // Sinking the copy past the DUS gives the DUS the pre-copy {2,1,0} layout, so
  // the update is re-laid out on device before its MoveToHost. In {2,1,0}, the
  // update's 2nd-minor dimension is 1, so it needs a T(1,128) tile instead of
  // the buffer's T(8,128).
  HloInstruction* dus = FindInstruction(module.get(), "dus");
  ASSERT_NE(dus, nullptr);
  EXPECT_EQ(dus->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{8, 128}}}));
  const HloInstruction* update_annotation = dus->operand(1);
  ASSERT_TRUE(update_annotation->IsCustomCall(
      memory_annotations::kMoveToHostCustomCallTarget));
  EXPECT_EQ(update_annotation->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{1, 128}}}));
  const HloInstruction* update_copy = update_annotation->operand(0);
  ASSERT_EQ(update_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(update_copy->shape().layout(),
            LayoutUtil::MakeLayout({2, 1, 0}, {Tile{{1, 128}}}));
}

TEST_F(HostOffloadLegalizeTest, DeterministicAnnotationRemovalUserOrder) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule host_offload_deterministic_removal, entry_computation_layout={(f32[10,1,44]{1,2,0:T(8,128)})->f32[10,4,44]{1,2,0:T(8,128)}}

ENTRY main {
  c0 = s32[]{:T(128)} constant(0)
  zero = f32[]{:T(128)} constant(0)
  broadcast = f32[10,103,44]{2,1,0:T(8,128)} broadcast(zero), dimensions={}
  buffer_host = f32[10,103,44]{2,1,0:T(8,128)} custom-call(broadcast), custom_call_target="MoveToHost"
  copy = f32[10,103,44]{1,2,0:T(8,128)} copy(buffer_host)
  update = f32[10,1,44]{1,2,0:T(8,128)} parameter(0)
  update_host_0 = f32[10,1,44]{1,2,0:T(8,128)} custom-call(update), custom_call_target="MoveToHost"
  update_host_1 = f32[10,1,44]{1,2,0:T(8,128)} custom-call(update), custom_call_target="MoveToHost"
  dus_0 = f32[10,103,44]{1,2,0:T(8,128)} dynamic-update-slice(copy, update_host_0, c0, c0, c0)
  dus_1 = f32[10,103,44]{1,2,0:T(8,128)} dynamic-update-slice(dus_0, update_host_1, c0, c0, c0)
  slice_4 = f32[10,4,44]{1,2,0:T(8,128)} dynamic-slice(dus_1, c0, c0, c0), dynamic_slice_sizes={10,4,44}
  ROOT move_to_dev = f32[10,4,44]{1,2,0:T(8,128)} custom-call(slice_4), custom_call_target="MoveToDevice"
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
    ASSERT_OK_AND_ASSIGN(bool changed, RunHostOffloadLegalize(module.get()));
    ASSERT_TRUE(changed);

    const HloInstruction* update = FindInstruction(module.get(), "update");
    const HloInstruction* dus_0 = FindInstruction(module.get(), "dus_0");
    const HloInstruction* dus_1 = FindInstruction(module.get(), "dus_1");
    ASSERT_NE(update, nullptr);
    ASSERT_NE(dus_0, nullptr);
    ASSERT_NE(dus_1, nullptr);
    EXPECT_THAT(update->users(), ElementsAre(dus_1->operand(1)->operand(0),
                                             dus_0->operand(1)->operand(0)));
    modules.push_back(std::move(module));
  }
}

}  // namespace

}  // namespace xla
