/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/parser/hlo_parser.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/comparison_util.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/parser/hlo_lexer.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = ::xla::match;

using ::absl::string_view;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::tsl::proto_testing::EqualsProto;

struct TestData {
  std::string test_name;
  std::string module_string;
  int64_t replica_count = 1;
};

std::string TestDataToString(const ::testing::TestParamInfo<TestData>& data) {
  return data.param.test_name;
}

// Tests where the input module string doesn't match the output.
//
// In general we want to avoid these because we want HLO text to be
// round-trippable!  But nested instructions, e.g. add(sqrt(x), y), cannot be
// round-tripped without modification.
struct NonRoundtripTestData {
  std::string test_name;
  std::string input_module_string;
  std::string output_module_string;
};

std::string NonRoundtripTestDataToString(
    const ::testing::TestParamInfo<NonRoundtripTestData>& data) {
  return data.param.test_name;
}

// For each string below, we check that:
//  - we parse it to an HloModule successfully, and
//  - the stringification of the resulting HloModule is equal to our original
//    string.
[[clang::optnone]]
std::vector<TestData> CreateTestCases() {
  // clang-format off
  return std::vector<TestData>({
// ax + y
{
"AxpyParam",
R"(HloModule axpy_module, entry_computation_layout={(f32[], f32[2,4]{1,0}, f32[2,4]{1,0})->f32[2,4]{1,0}}

ENTRY %axpy.v5 (alpha: f32[], x: f32[2,4], y: f32[2,4]) -> f32[2,4] {
  %alpha = f32[] parameter(0)
  %broadcast = f32[2,4]{1,0} broadcast(f32[] %alpha), dimensions={}
  %x = f32[2,4]{1,0} parameter(1)
  %multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)
  %y = f32[2,4]{1,0} parameter(2)
  ROOT %add = f32[2,4]{1,0} add(f32[2,4]{1,0} %multiply, f32[2,4]{1,0} %y)
}

)"
},
// parameter replication
{
"ParamReplication",
R"(HloModule param_replication_module, entry_computation_layout={(f32[], (f32[2,4]{1,0}, (f32[2,4]{1,0})))->(f32[], (f32[2,4]{1,0}, (f32[2,4]{1,0})))}

ENTRY %param_replication (a: f32[], b: (f32[2,4], (f32[2,4]))) -> (f32[], (f32[2,4], (f32[2,4]))) {
  %a = f32[] parameter(0), parameter_replication={true}
  %b = (f32[2,4]{1,0}, (f32[2,4]{1,0})) parameter(1), parameter_replication={false,true}
  ROOT %tuple = (f32[], (f32[2,4]{1,0}, (f32[2,4]{1,0}))) tuple(f32[] %a, (f32[2,4]{1,0}, (f32[2,4]{1,0})) %b)
}

)"
},
// pred constant
{
"ConstantPred",
R"(HloModule constant_pred_module, entry_computation_layout={()->pred[]}

ENTRY %constant_pred () -> pred[] {
  ROOT %constant = pred[] constant(true), metadata={op_type="const" op_name="\"it\'s not a problem\n" source_file="path/to/test.cc" source_line=68}, backend_config="foo\" bar"
}

)"
},
// pred array constant
{
"ConstantPredArray",
R"(HloModule module, entry_computation_layout={()->pred[2,3]{1,0}}

ENTRY %constant_pred_array () -> pred[2,3] {
  ROOT %constant = pred[2,3]{1,0} constant({ { 0, 1, 0 }, { 1, 0, 1 } })
}

)"
},
// s32 constant
{
"ConstantS32",
R"(HloModule constant_s32_module, entry_computation_layout={()->s32[]}

ENTRY %constant_s32 () -> s32[] {
  ROOT %constant = s32[] constant(-42)
}

)"
},
// s32 constant with statistics
{
"ConstantS32WithStatistics",
R"(HloModule constant_s32_module, entry_computation_layout={()->s32[]}

ENTRY %constant_s32 () -> s32[] {
  ROOT %constant = s32[] constant(-42), statistics={visualizing_index=1,stat-1=33,stat-2=44}
}

)"
},
// f32 constant, but the value is not a decimal and there is a backend
// configuration
{
"ConstantF32",
R"(HloModule ConstantF32_module, entry_computation_layout={()->f32[]}

ENTRY %ConstantF32.v4 () -> f32[] {
  ROOT %constant = f32[] constant(42), backend_config="this is a configuration"
}

)"
},
// f32 constant, rank 1 empty array.
{
"ConstantF32R1Empty",
R"(HloModule ConstantF32Empty_module, entry_computation_layout={()->f32[0]{0}}

ENTRY %ConstantF32Empty.v4 () -> f32[0] {
  ROOT %constant = f32[0]{0} constant({})
}

)"
},
// f32 constant, rank 4 empty array.
{
"ConstantF32R4Empty",
R"(HloModule ConstantF32R4Empty_module, entry_computation_layout={()->f32[2,0,4,3]{3,2,1,0}}

ENTRY %ConstantF32R4Empty.v4 () -> f32[2,0,4,3] {
  ROOT %constant = f32[2,0,4,3]{3,2,1,0} constant({ { /*i0=0*/ }, { /*i0=1*/ } })
}

)"
},
// constant 4D
{
"Constant4D",
R"(HloModule Small_3x2x1x1_module, entry_computation_layout={()->f32[3,2,1,1]{3,2,1,0}}

ENTRY %Small_3x2x1x1.v1 () -> f32[3,2,1,1] {
  ROOT %constant = f32[3,2,1,1]{3,2,1,0} constant({ { /*i0=0*/ { /*i1=0*/ {-1} }, { /*i1=1*/ {4.1} } }, { /*i0=1*/ { /*i1=0*/ {2} }, { /*i1=1*/ {4.1} } }, { /*i0=2*/ { /*i1=0*/ {5} }, { /*i1=1*/ {4.4} } } })
}

)"
},
// non-finite constants: nan, inf, -inf
{
"ConstantNonFinite",
R"(HloModule IsFiniteR1F32s_module, entry_computation_layout={()->pred[6]{0}}

ENTRY %IsFiniteR1F32s.v2 () -> pred[6] {
  %constant = f32[6]{0} constant({nan, 7, nan, -1, inf, -inf})
  ROOT %is-finite = pred[6]{0} is-finite(f32[6]{0} %constant)
}

)"
},
// NaN constants for F8E4M3FN
{
"ConstantNonFiniteE4M3",
R"(HloModule ConstantR1F8E4M3FNs_module, entry_computation_layout={()->f8e4m3fn[3]{0}}

ENTRY %IsFiniteR1F32s.v2 () -> f8e4m3fn[3] {
  ROOT %constant = f8e4m3fn[3]{0} constant({nan, 7, -nan})
}

)"
},
// NaN constants for F8E4M3B11
{
"ConstantNonFiniteE4M3B11",
R"(HloModule ConstantR1F8E4M3B11_module, entry_computation_layout={()->f8e4m3b11fnuz[2]{0}}

ENTRY %IsFiniteR1F32s.v2 () -> f8e4m3b11fnuz[2] {
  ROOT %constant = f8e4m3b11fnuz[2]{0} constant({-nan, 7})
}

)"
},
// constant f16
{
"ConstantF16",
R"(HloModule ConstantF16_module, entry_computation_layout={()->f16[]}

ENTRY %ConstantF16.v4 () -> f16[] {
  ROOT %constant = f16[] constant(500)
}

)"
},
// bf16
{
"BF16",
R"(HloModule BF16, entry_computation_layout={()->bf16[]}

ENTRY %BF16.v4 () -> bf16[] {
  ROOT %constant = bf16[] constant(500)
}

)"
},
// constant + constant
{
"AddConstants",
R"(HloModule add_constants_module, entry_computation_layout={()->f32[]}

ENTRY %add_constants () -> f32[] {
  %constant = f32[] constant(3.14)
  ROOT %add = f32[] add(f32[] %constant, f32[] %constant)
}

)"
},
// tuple constant
{
"TupleConstant",
R"(HloModule TupleConstant_module, entry_computation_layout={()->(f32[2,1]{1,0}, f32[2]{0})}

ENTRY %TupleConstant.v1 () -> (f32[2,1], f32[2]) {
  ROOT %constant = (f32[2,1]{1,0}, f32[2]{0}) constant(( { {1}, {2} }, {2, 42} ))
}

)"
},
// v1 > v2 ? v1 : v2
{
"SelectR1F32",
R"(HloModule SelectR1F32WithCmpR1F32sFromParamsSmall_module, entry_computation_layout={(f32[4]{0}, f32[4]{0})->f32[4]{0}}

ENTRY %SelectR1F32WithCmpR1F32sFromParamsSmall.v4 (v1: f32[4], v2: f32[4]) -> f32[4] {
  %v1 = f32[4]{0} parameter(0), sharding={maximal device=1}
  %v2 = f32[4]{0} parameter(1), sharding={maximal device=1}
  %greater-than = pred[4]{0} compare(f32[4]{0} %v1, f32[4]{0} %v2), direction=GT, order=TOTAL, sharding={replicated}
  ROOT %select = f32[4]{0} select(pred[4]{0} %greater-than, f32[4]{0} %v1, f32[4]{0} %v2), sharding={replicated}
}

)"
},
// empty tuple
{
"EmptyTupleCreate",
R"(HloModule EmptyTupleCreate_module, entry_computation_layout={()->()}

ENTRY %EmptyTupleCreate.v1 () -> () {
  ROOT %tuple = () tuple()
}

)"
},
// tuple
{
"TupleCreate",
R"(HloModule TupleCreate_module, entry_computation_layout={(f32[], f32[3]{0}, f32[2,3]{1,0})->(f32[], f32[3]{0}, f32[2,3]{1,0})}

ENTRY %TupleCreate.v4 (v1: f32[], v2: f32[3], v3: f32[2,3]) -> (f32[], f32[3], f32[2,3]) {
  %v1 = f32[] parameter(0)
  %v2 = f32[3]{0} parameter(1)
  %v3 = f32[2,3]{1,0} parameter(2)
  ROOT %tuple = (f32[], f32[3]{0}, f32[2,3]{1,0}) tuple(f32[] %v1, f32[3]{0} %v2, f32[2,3]{1,0} %v3)
}

)"
},
// tuple
{
"LargeTupleRoundTrip",
R"(HloModule LargeTupleRoundTrip_module, entry_computation_layout={(f32[])->(f32[], f32[], f32[], f32[], f32[], /*index=5*/f32[])}

ENTRY %TupleCreate.v4 (v: f32[]) -> (f32[], f32[], f32[], f32[], f32[], /*index=5*/f32[]) {
  %v = f32[] parameter(0)
  ROOT %tuple = (f32[], f32[], f32[], f32[], f32[], /*index=5*/f32[]) tuple(f32[] %v, f32[] %v, f32[] %v, f32[] %v, f32[] %v, /*index=5*/f32[] %v)
}

)"
},
{
"ShardedTupleCreate",
R"(HloModule ShardedTupleCreate_module, entry_computation_layout={(f32[], f32[3]{0}, f32[2,3]{1,0})->(f32[], f32[3]{0}, f32[2,3]{1,0})}

ENTRY %ShardedTupleCreate.v4 (v1: f32[], v2: f32[3], v3: f32[2,3]) -> (f32[], f32[3], f32[2,3]) {
  %v1 = f32[] parameter(0), sharding={manual}
  %v2 = f32[3]{0} parameter(1)
  %v3 = f32[2,3]{1,0} parameter(2)
  ROOT %tuple = (f32[], f32[3]{0}, f32[2,3]{1,0}) tuple(f32[] %v1, f32[3]{0} %v2, f32[2,3]{1,0} %v3), sharding={{manual}, {maximal device=0}, {replicated}}
}

)"
},
// int32_t result = 0;
// while (result < 5) { result = result + 1; }
{
"WhileWithScalarS32Result",
R"(HloModule WhileWithScalarS32Result_module, entry_computation_layout={()->s32[]}

%body.v3 (prev.1: s32[]) -> s32[] {
  %constant = s32[] constant(1)
  %prev.1 = s32[] parameter(0)
  ROOT %add = s32[] add(s32[] %constant, s32[] %prev.1)
}

%condition.v3 (prev.2: s32[]) -> pred[] {
  %constant.1 = s32[] constant(5)
  %prev.2 = s32[] parameter(0)
  ROOT %greater-than = pred[] compare(s32[] %constant.1, s32[] %prev.2), direction=GT
}

ENTRY %WhileWithScalarS32Result.v2 () -> s32[] {
  %constant.2 = s32[] constant(0)
  ROOT %while = s32[] while(s32[] %constant.2), condition=%condition.v3, body=%body.v3
}

)"
},
// copy-start and copy-done
{
"CopyStartAndCopyDone",

R"(HloModule CopyStartAndCopyDone_module, entry_computation_layout={(f32[], f32[2,3]{1,0:S(1)})->(f32[], f32[2,3]{1,0:S(2)})}

ENTRY %CopyStartAndCopyDone (v1: f32[], v2: f32[2,3]) -> (f32[], f32[2,3]) {
  %v1 = f32[] parameter(0)
  %copy-start.1 = (f32[], f32[], u32[]) copy-start(f32[] %v1), cross_program_prefetch_index=0
  %copy-done.1 = f32[] copy-done((f32[], f32[], u32[]) %copy-start.1)
  %v2 = f32[2,3]{1,0:S(1)} parameter(1)
  %copy-start.2 = (f32[2,3]{1,0:S(2)}, f32[2,3]{1,0:S(1)}, u32[]) copy-start(f32[2,3]{1,0:S(1)} %v2)
  %copy-done.2 = f32[2,3]{1,0:S(2)} copy-done((f32[2,3]{1,0:S(2)}, f32[2,3]{1,0:S(1)}, u32[]) %copy-start.2)
  ROOT %tuple = (f32[], f32[2,3]{1,0:S(2)}) tuple(f32[] %copy-done.1, f32[2,3]{1,0:S(2)} %copy-done.2)
}

)"
},
// send and recv
{
"SendRecv",
R"(HloModule TwoSendRecvBothWayRecvFist_module, entry_computation_layout={()->(f32[], token[])}

ENTRY %TwoSendRecvBothWayRecvFist.v3 () -> (f32[], token[]) {
  %token0 = token[] after-all()
  %recv = (f32[], u32[], token[]) recv(token[] %token0), channel_id=15, sharding={{maximal device=1}, {replicated}, {replicated}}
  ROOT %recv-done = (f32[], token[]) recv-done((f32[], u32[], token[]) %recv), channel_id=15, sharding={{maximal device=1}, {replicated}}
  %constant = f32[] constant(2.1), sharding={maximal device=0}
  %send = (f32[], u32[], token[]) send(f32[] %constant, token[] %token0), channel_id=16, sharding={{maximal device=1}, {replicated}, {replicated}}, control-predecessors={%recv}
  %send-done = token[] send-done((f32[], u32[], token[]) %send), channel_id=16, sharding={maximal device=0}
}

)"
},
{
"SendRecvWoChannelID",
R"(HloModule SendRecvWoChannelID_module, entry_computation_layout={()->(f32[], token[])}

ENTRY %computation () -> (f32[], token[]) {
  %token0 = token[] after-all()
  %recv = (f32[], u32[], token[]) recv(token[] %token0)
  ROOT %recv-done = (f32[], token[]) recv-done((f32[], u32[], token[]) %recv)
  %constant = f32[] constant(2.1)
  %send = (f32[], u32[], token[]) send(f32[] %constant, token[] %token0)
  %send-done = token[] send-done((f32[], u32[], token[]) %send)
}

)"
},
{
"SendRecvWithHostTransfer",
R"(HloModule HostTransferSendRecv_module, entry_computation_layout={()->(f32[], token[])}

ENTRY %TwoSendRecvBothWayRecvFist.v3 () -> (f32[], token[]) {
  %token0 = token[] after-all()
  %recv = (f32[], u32[], token[]) recv(token[] %token0), channel_id=15, is_host_transfer=true
  ROOT %recv-done = (f32[], token[]) recv-done((f32[], u32[], token[]) %recv), channel_id=15, is_host_transfer=true
  %constant = f32[] constant(2.1), sharding={maximal device=0}
  %send = (f32[], u32[], token[]) send(f32[] %constant, token[] %token0), channel_id=16, is_host_transfer=true
  %send-done = token[] send-done((f32[], u32[], token[]) %send), channel_id=16, is_host_transfer=true
}

)"
},
// get-tuple-element
{
"GetTupleElement",
R"(HloModule GetTupleElement_module, entry_computation_layout={()->s32[2,3]{1,0}}

ENTRY %GetTupleElement.v4 () -> s32[2,3] {
  %constant = f32[3]{0} constant({1, 2, 3})
  %constant.1 = s32[2,3]{1,0} constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  %tuple = (f32[3]{0}, s32[2,3]{1,0}) tuple(f32[3]{0} %constant, s32[2,3]{1,0} %constant.1)
  ROOT %get-tuple-element = s32[2,3]{1,0} get-tuple-element((f32[3]{0}, s32[2,3]{1,0}) %tuple), index=1, sharding={maximal device=0}
}

)"
},
// call
{
"Call",
R"(HloModule CallR0F32IdentityScalar_module, entry_computation_layout={()->f32[]}

%Identity.v1 (x: f32[]) -> f32[] {
  ROOT %x = f32[] parameter(0)
}

ENTRY %CallR0F32IdentityScalar.v2 () -> f32[] {
  %constant = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant), to_apply=%Identity.v1
}

)"
},
// composite call
{
"CompositeCall",
R"(HloModule CompositeCall, entry_computation_layout={()->f32[]}

%add (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  %constant = f32[] constant(2)
  ROOT %z = f32[] add(f32[] %x, f32[] %constant)
}

ENTRY %CompositeCall.v2 () -> f32[] {
  %constant.1 = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant.1), to_apply=%add, is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="1"}
}

)"
},
// composite call with extra frontend attributes
{
"CompositeCallWithExtraFrontendAttributes",
R"(HloModule CompositeCall, entry_computation_layout={()->f32[]}

%add (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  %constant = f32[] constant(2)
  ROOT %z = f32[] add(f32[] %x, f32[] %constant)
}

ENTRY %CompositeCall.v2 () -> f32[] {
  %constant.1 = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant.1), to_apply=%add, is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar",composite.version="1",foo="bar"}
}

)"
},
// composite call optional composite.attributes and composite.version
{
"CompositeCallOptionalAttributesAndVersion",
R"(HloModule CompositeCall, entry_computation_layout={()->f32[]}

%add (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  %constant = f32[] constant(2)
  ROOT %z = f32[] add(f32[] %x, f32[] %constant)
}

ENTRY %CompositeCall.v2 () -> f32[] {
  %constant.1 = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant.1), to_apply=%add, is_composite=true, frontend_attributes={composite.name="foo.bar"}
}

)"
},
// composite call optional composite.attributes
{
"CompositeCallOptionalAttributes",
R"(HloModule CompositeCall, entry_computation_layout={()->f32[]}

%add (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  %constant = f32[] constant(2)
  ROOT %z = f32[] add(f32[] %x, f32[] %constant)
}

ENTRY %CompositeCall.v2 () -> f32[] {
  %constant.1 = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant.1), to_apply=%add, is_composite=true, frontend_attributes={composite.name="foo.bar",composite.version="1"}
}

)"
},
// composite call optional composite.version
{
"CompositeCallOptionalVersion",
R"(HloModule CompositeCall, entry_computation_layout={()->f32[]}

%add (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  %constant = f32[] constant(2)
  ROOT %z = f32[] add(f32[] %x, f32[] %constant)
}

ENTRY %CompositeCall.v2 () -> f32[] {
  %constant.1 = f32[] constant(42)
  ROOT %call = f32[] call(f32[] %constant.1), to_apply=%add, is_composite=true, frontend_attributes={composite.attributes={n = 1 : i32, tensor = dense<1> : tensor<i32>},composite.name="foo.bar"}
}

)"
},
// CustomCall with backend_config.
{
"CustomCallWithOpaque",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar", backend_config="this string is opaque"
}

)"
},
// CustomCall with backend_config in curly braces rather than double quotes.
{
"CustomCallWithBackendConfigInCurlyBraces",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar", backend_config={key: "value"}
}

)"
},

// CustomCall with literal.
{
"CustomCallWithLiteral",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar", literal=s32[2]{0} {1, 2}
}

)"
},

// CustomCall with literal tuple.
{
"CustomCallWithLiteralTuple",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar", literal=( s32[4]{0} {4, 128, 128, 3}, pred[4]{0} {1, 0, 0, 0} )
}

)"
},

// CustomCall with literal R0.
{
"CustomCallWithLiteralR0",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar", literal=f32[] 0.1
}

)"
},
// reduce window
{
"ReduceWindow",
R"(HloModule R4UnitWindow_module, entry_computation_layout={(f32[13,12,8,15]{0,3,2,1})->f32[13,3,8,15]{0,3,2,1}}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %R4UnitWindow.v3 (operand: f32[13,12,8,15]) -> f32[13,3,8,15] {
  %operand = f32[13,12,8,15]{0,3,2,1} parameter(0)
  %constant = f32[] constant(0)
  ROOT %reduce-window = f32[13,3,8,15]{0,3,2,1} reduce-window(f32[13,12,8,15]{0,3,2,1} %operand, f32[] %constant), window={size=1x1x7x1 stride=1x4x1x1 pad=0_0x0_0x3_3x0_0}, to_apply=%add_F32.v3
}

)"
},
// reduce window on scalar
{
"ReduceWindowScalar",
R"(HloModule reduce_window_scalar, entry_computation_layout={()->f32[]}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %R4UnitWindowScalar () -> f32[] {
  %constant = f32[] constant(42)
  %constant.1 = f32[] constant(1)
  ROOT %reduce-window = f32[] reduce-window(f32[] %constant, f32[] %constant.1), to_apply=%add_F32.v3
}

)"
},
// reduce window on scalar
{
"ReduceWindowVariadic",
R"(HloModule reduce_window_variadic, entry_computation_layout={()->(f32[], f32[])}

%add_F32.v3 (lhs1: f32[], lhs2: f32[], rhs1: f32[], rhs2: f32[]) -> (f32[], f32[]) {
  %lhs1 = f32[] parameter(0)
  %rhs1 = f32[] parameter(2)
  %add1 = f32[] add(f32[] %lhs1, f32[] %rhs1)
  %lhs2 = f32[] parameter(1)
  %rhs2 = f32[] parameter(3)
  %add2 = f32[] add(f32[] %lhs2, f32[] %rhs2)
  ROOT %tuple1 = (f32[], f32[]) tuple(f32[] %add1, f32[] %add2)
}

ENTRY %R4UnitWindowScalar () -> (f32[], f32[]) {
  %constant = f32[] constant(42)
  %constant.1 = f32[] constant(1)
  ROOT %reduce-window = (f32[], f32[]) reduce-window(f32[] %constant, f32[] %constant, f32[] %constant.1, f32[] %constant.1), to_apply=%add_F32.v3
}

)"
},
// convolution
{
"Convolution",
R"(HloModule Convolve1D1Window_0_module, entry_computation_layout={(f32[1,2,1]{2,1,0}, f32[1,1,1]{2,1,0})->f32[1,2,1]{2,0,1}}

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,1], filter: f32[1,1,1]) -> f32[1,2,1] {
  %input = f32[1,2,1]{2,1,0} parameter(0)
  %copy = f32[1,2,1]{2,0,1} copy(f32[1,2,1]{2,1,0} %input)
  %filter = f32[1,1,1]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, operand_precision={high,default}
}

)"
},
// convolution dynamic
{
"ConvolutionDynamic",
R"(HloModule Convolve1D1Window_0_module, entry_computation_layout={(f32[1,2,1]{2,1,0}, f32[1,1,1]{2,1,0})->f32[1,2,1]{2,0,1}}

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,1], filter: f32[1,1,1]) -> f32[1,2,1] {
  %input = f32[1,2,1]{2,1,0} parameter(0)
  %copy = f32[1,2,1]{2,0,1} copy(f32[1,2,1]{2,1,0} %input)
  %filter = f32[1,1,1]{2,1,0} parameter(1)
  ROOT %custom-call.52 = f32[1,2,1]{2,0,1} custom-call(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, operand_precision={high,default}, custom_call_target="DynamicConvolutionForward", metadata={op_type="Conv2D" op_name="conv1d"}
}

)"
},
// convolution rank 2
{
"ConvolutionR2",
R"(HloModule ConvolveR2_module, entry_computation_layout={(f32[1,2]{1,0}, f32[2,2]{1,0})->f32[1,2]{0,1}}

ENTRY %ConvolveR2.v3 (input: f32[1,2], filter: f32[2,2]) -> f32[1,2] {
  %input = f32[1,2]{1,0} parameter(0)
  %filter = f32[2,2]{1,0} parameter(1)
  ROOT %convolution = f32[1,2]{0,1} convolution(f32[1,2]{1,0} %input, f32[2,2]{1,0} %filter), dim_labels=bf_io->bf
}

)"
},
// convolution backward
{
"ConvolutionBackward",
R"(HloModule ConvolveBackward_module, entry_computation_layout={(f32[128,7,7,512]{0,3,2,1}, f32[3,3,512,512]{3,2,1,0})->f32[128,14,14,512]{0,3,2,1}}

ENTRY %ConvolveBackward (input: f32[128,7,7,512], filter: f32[3,3,512,512]) -> f32[128,14,14,512] {
  %input = f32[128,7,7,512]{0,3,2,1} parameter(0)
  %filter = f32[3,3,512,512]{3,2,1,0} parameter(1)
  ROOT %convolution-base-dilated = f32[128,14,14,512]{0,3,2,1} convolution(f32[128,7,7,512]{0,3,2,1} %input, f32[3,3,512,512]{3,2,1,0} %filter), window={size=3x3 pad=1_2x1_2 lhs_dilate=2x2 rhs_reversal=1x1}, dim_labels=b01f_01oi->b01f
}

)"
},
// reverse(constant)
{
"Reverse4D",
R"(HloModule Reverse4DFloatArrayOnDim01_module, entry_computation_layout={()->f32[4,3,2,1]{0,1,2,3}}

ENTRY %Reverse4DFloatArrayOnDim01.v2 () -> f32[4,3,2,1] {
  %constant = f32[4,3,2,1]{0,1,2,3} constant({ { /*i0=0*/ { /*i1=0*/ {1}, {2} }, { /*i1=1*/ {3}, {4} }, { /*i1=2*/ {5}, {6} } }, { /*i0=1*/ { /*i1=0*/ {7}, {8} }, { /*i1=1*/ {9}, {10} }, { /*i1=2*/ {11}, {12} } }, { /*i0=2*/ { /*i1=0*/ {13}, {14} }, { /*i1=1*/ {15}, {16} }, { /*i1=2*/ {17}, {18} } }, { /*i0=3*/ { /*i1=0*/ {19}, {20} }, { /*i1=1*/ {21}, {22} }, { /*i1=2*/ {23}, {24} } } })
  ROOT %reverse = f32[4,3,2,1]{0,1,2,3} reverse(f32[4,3,2,1]{0,1,2,3} %constant), dimensions={0,1}
}

)"
},
// shuffle(constant, mode=rotate)
{
"ShuffleRotate2D",
R"(HloModule ShuffleRotate2DFloatArrayOnDim01_module, entry_computation_layout={()->f32[4,3]{1,0}}

ENTRY %ShuffleRotate2DFloatArrayOnDim01.v2 () -> f32[4,3] {
  %constant = f32[4,3]{1,0} constant({ { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 }, { 10, 11, 12 } })
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %constant), dimensions={0,1}, mode=rotate, shifts={1,2}
}

)"
},
// concat
{
"Concat",
R"(HloModule Concat2x3With2x5_module, entry_computation_layout={()->f32[2,8]{1,0}}

ENTRY %Concat2x3With2x5.v3 () -> f32[2,8] {
  %constant = f32[2,3]{1,0} constant({ { 0, 1, 2 }, { 1000, 1001, 1002 } })
  %constant.1 = f32[2,5]{1,0} constant({ { 64, 65, 66, 67, 68 }, { 1064, 1065, 1066, 1067, 1068 } })
  ROOT %concatenate = f32[2,8]{1,0} concatenate(f32[2,3]{1,0} %constant, f32[2,5]{1,0} %constant.1), dimensions={1}
}

)"
},
// select and scatter
{
"SelectAndScatter",
R"(HloModule R4F32OverlapSmall_module, entry_computation_layout={()->f32[4,5,1,1]{3,2,1,0}}

%ge_F32.v3 (lhs: f32[], rhs: f32[]) -> pred[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %greater-than-or-equal-to = pred[] compare(f32[] %lhs, f32[] %rhs), direction=GE, order=TOTAL
}

%add_F32.v3 (lhs.1: f32[], rhs.1: f32[]) -> f32[] {
  %lhs.1 = f32[] parameter(0)
  %rhs.1 = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs.1, f32[] %rhs.1)
}

ENTRY %R4F32OverlapSmall.v4 () -> f32[4,5,1,1] {
  %constant = f32[4,5,1,1]{3,2,1,0} constant({ { /*i0=0*/ { /*i1=0*/ {7} }, { /*i1=1*/ {2} }, { /*i1=2*/ {5} }, { /*i1=3*/ {3} }, { /*i1=4*/ {8} } }, { /*i0=1*/ { /*i1=0*/ {3} }, { /*i1=1*/ {8} }, { /*i1=2*/ {9} }, { /*i1=3*/ {3} }, { /*i1=4*/ {4} } }, { /*i0=2*/ { /*i1=0*/ {1} }, { /*i1=1*/ {5} }, { /*i1=2*/ {7} }, { /*i1=3*/ {5} }, { /*i1=4*/ {6} } }, { /*i0=3*/ { /*i1=0*/ {0} }, { /*i1=1*/ {6} }, { /*i1=2*/ {2} }, { /*i1=3*/ {10} }, { /*i1=4*/ {2} } } })
  %constant.1 = f32[2,2,1,1]{3,2,1,0} constant({ { /*i0=0*/ { /*i1=0*/ {2} }, { /*i1=1*/ {6} } }, { /*i0=1*/ { /*i1=0*/ {3} }, { /*i1=1*/ {1} } } })
  %constant.2 = f32[] constant(0)
  ROOT %select-and-scatter = f32[4,5,1,1]{3,2,1,0} select-and-scatter(f32[4,5,1,1]{3,2,1,0} %constant, f32[2,2,1,1]{3,2,1,0} %constant.1, f32[] %constant.2), window={size=2x3x1x1 stride=2x2x1x1}, select=%ge_F32.v3, scatter=%add_F32.v3
}

)"
},
// select and scatter on scalar
{
"SelectAndScatterScalar",
R"(HloModule select_and_scatter_scalar, entry_computation_layout={()->f32[]}

%ge_F32.v3 (lhs: f32[], rhs: f32[]) -> pred[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %greater-than-or-equal-to = pred[] compare(f32[] %lhs, f32[] %rhs), direction=GE
}

%add_F32.v3 (lhs.1: f32[], rhs.1: f32[]) -> f32[] {
  %lhs.1 = f32[] parameter(0)
  %rhs.1 = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs.1, f32[] %rhs.1)
}

ENTRY %SelectAndScatterScalar () -> f32[] {
  %constant = f32[] constant(42)
  %constant.1 = f32[] constant(1)
  %constant.2 = f32[] constant(2)
  ROOT %select-and-scatter = f32[] select-and-scatter(f32[] %constant, f32[] %constant.1, f32[] %constant.2), select=%ge_F32.v3, scatter=%add_F32.v3
}

)"
},
// slice
{
"Slice",
R"(HloModule slice_module, entry_computation_layout={(f32[3,3,4,4]{3,2,1,0})->f32[3,3,2,4]{3,2,1,0}}

ENTRY %slice.v2 (p0: f32[3,3,4,4]) -> f32[3,3,2,4] {
  %p0 = f32[3,3,4,4]{3,2,1,0} parameter(0)
  ROOT %slice = f32[3,3,2,4]{3,2,1,0} slice(f32[3,3,4,4]{3,2,1,0} %p0), slice={[0:3:1], [0:3:1], [0:4:2], [0:4:1]}
}

)"
},
// slice, no stride
{
"SliceNoStride",
R"(HloModule Slice3x3x3_To_1x3x3_F32_module, entry_computation_layout={()->f32[1,3,3]{2,1,0}}

ENTRY %Slice3x3x3_To_1x3x3_F32.v2 () -> f32[1,3,3] {
  %constant = f32[3,3,3]{2,1,0} constant({ { { 0, 1, 2 }, { 3, 4, 5 }, { 6, 7, 8 } }, { { 9, 10, 11 }, { 12, 13, 14 }, { 15, 16, 17 } }, { { 18, 19, 20 }, { 21, 22, 23 }, { 24, 25, 26 } } })
  ROOT %slice = f32[1,3,3]{2,1,0} slice(f32[3,3,3]{2,1,0} %constant), slice={[0:1], [0:3], [0:3]}
}

)"
},
// slice R0
{
"SliceR0",
R"(HloModule SliceR0_module, entry_computation_layout={()->s32[]}

ENTRY %SliceR0.v2 () -> s32[] {
  %constant = s32[] constant(1)
  ROOT %slice = s32[] slice(s32[] %constant), slice={}
}

)"
},
// transpose
{
"Transpose",
R"(HloModule Transpose_module, entry_computation_layout={()->s32[1,2,3]{2,1,0}}

ENTRY %Transpose.v2 () -> s32[1,2,3] {
  %constant = s32[1,2,3]{2,1,0} constant({ { { 1, 2, 3 }, { 4, 5, 6 } } })
  ROOT %transpose = s32[1,2,3]{2,1,0} transpose(s32[1,2,3]{2,1,0} %constant), dimensions={0,1,2}
}

)"
},
{
"TransposeC128",
R"(HloModule TransposeC128_module, entry_computation_layout={(c128[1,2,3]{2,1,0})->c128[1,2,3]{2,1,0}}

ENTRY %Transpose.v3 (input: c128[1,2,3]) -> c128[1,2,3] {
  %input = c128[1,2,3]{2,1,0} parameter(0)
  ROOT %transpose = c128[1,2,3]{2,1,0} transpose(c128[1,2,3]{2,1,0} %input), dimensions={0,1,2}
}

)"
},
// Triangular solve
{
"TriangularSolve",
R"(HloModule TriangularSolve_module, entry_computation_layout={(f32[4,4]{1,0}, f32[3,4]{1,0})->f32[3,4]{1,0}}

ENTRY %SimpleRightLowerNotranspose.4 (a.1: f32[4,4], b.2: f32[3,4]) -> f32[3,4] {
  %a.1 = f32[4,4]{1,0} parameter(0)
  %b.2 = f32[3,4]{1,0} parameter(1)
  ROOT %triangular-solve.3 = f32[3,4]{1,0} triangular-solve(f32[4,4]{1,0} %a.1, f32[3,4]{1,0} %b.2), lower=true, transpose_a=NO_TRANSPOSE
}

)"
},
// Dynamic slice
{
"DynamicSlice",
R"(HloModule DynamicSlice_module, entry_computation_layout={(s32[2,2,258]{2,1,0}, s32[1]{0})->s32[2,2,258]{2,1,0}}

ENTRY %DynamicSlice.v5 (original_parameter: s32[2,2,258], start_index: s32[1]) -> s32[2,2,258] {
  %original_parameter = s32[2,2,258]{2,1,0} parameter(0)
  %constant = s32[1]{0} constant({0})
  %start_index = s32[1]{0} parameter(1)
  %concatenate = s32[3]{0} concatenate(s32[1]{0} %constant, s32[1]{0} %constant, s32[1]{0} %start_index), dimensions={0}
  ROOT %dynamic-slice = s32[2,2,258]{2,1,0} dynamic-slice(s32[2,2,258]{2,1,0} %original_parameter, s32[3]{0} %concatenate), dynamic_slice_sizes={2,2,258}
}

)"
},
// Dynamic slice with scalar indices
{
"DynamicSliceScalarIndices",
R"(HloModule DynamicSlice_module, entry_computation_layout={(s32[2,2,258]{2,1,0}, s32[])->s32[2,2,258]{2,1,0}}

ENTRY %DynamicSlice.v5 (original_parameter: s32[2,2,258], start_index: s32[]) -> s32[2,2,258] {
  %original_parameter = s32[2,2,258]{2,1,0} parameter(0)
  %constant = s32[] constant(0)
  %start_index = s32[] parameter(1)
  ROOT %dynamic-slice = s32[2,2,258]{2,1,0} dynamic-slice(s32[2,2,258]{2,1,0} %original_parameter, s32[] %constant, s32[] %constant, s32[] %start_index), dynamic_slice_sizes={2,2,258}
}

)"
},
// Dynamic update slice
{
"DynamicUpdateSlice",
R"(HloModule DynamicSlice_module, entry_computation_layout={(s32[1,1,25,1]{3,2,1,0}, s32[1,1,2,1]{3,2,1,0}, s32[4]{0})->s32[1,1,25,1]{3,2,1,0}}

ENTRY %DynamicUpdateSlice.v4 (input: s32[1,1,25,1], update: s32[1,1,2,1], start_indices: s32[4]) -> s32[1,1,25,1] {
  %input = s32[1,1,25,1]{3,2,1,0} parameter(0)
  %update = s32[1,1,2,1]{3,2,1,0} parameter(1)
  %start_indices = s32[4]{0} parameter(2)
  ROOT %dynamic-update-slice = s32[1,1,25,1]{3,2,1,0} dynamic-update-slice(s32[1,1,25,1]{3,2,1,0} %input, s32[1,1,2,1]{3,2,1,0} %update, s32[4]{0} %start_indices)
}

)"
},
// Dynamic update slice with scalar indices
{
"DynamicUpdateSliceScalarIndex",
R"(HloModule DynamicUpdateSlice_module, entry_computation_layout={(s32[1,1,25,1]{3,2,1,0}, s32[1,1,2,1]{3,2,1,0}, s32[], s32[], s32[], /*index=5*/s32[])->s32[1,1,25,1]{3,2,1,0}}

ENTRY %DynamicUpdateSlice.v4 (input: s32[1,1,25,1], update: s32[1,1,2,1], start_index.0: s32[], start_index.1: s32[], start_index.2: s32[], start_index.3: s32[]) -> s32[1,1,25,1] {
  %input = s32[1,1,25,1]{3,2,1,0} parameter(0)
  %update = s32[1,1,2,1]{3,2,1,0} parameter(1)
  %start_index.0 = s32[] parameter(2)
  %start_index.1 = s32[] parameter(3)
  %start_index.2 = s32[] parameter(4)
  %start_index.3 = s32[] parameter(5)
  ROOT %dynamic-update-slice = s32[1,1,25,1]{3,2,1,0} dynamic-update-slice(s32[1,1,25,1]{3,2,1,0} %input, s32[1,1,2,1]{3,2,1,0} %update, s32[] %start_index.0, s32[] %start_index.1, s32[] %start_index.2, /*index=5*/s32[] %start_index.3)
}

)"
},
// batch norm training
{
"BatchNormTraining",
R"(HloModule BasicTraining_module, entry_computation_layout={()->(f32[2,2,1,2]{3,2,1,0}, f32[2]{0}, f32[2]{0})}

ENTRY %BasicTraining.v4 () -> (f32[2,2,1,2], f32[2], f32[2]) {
  %constant = f32[2,2,1,2]{3,2,1,0} constant({ { /*i0=0*/ { /*i1=0*/ { 1, 2 } }, { /*i1=1*/ { 3, 4 } } }, { /*i0=1*/ { /*i1=0*/ { 5, 6 } }, { /*i1=1*/ { 7, 8 } } } })
  %constant.1 = f32[2]{0} constant({2, 3})
  %constant.2 = f32[2]{0} constant({1, 2})
  ROOT %batch-norm-training = (f32[2,2,1,2]{3,2,1,0}, f32[2]{0}, f32[2]{0}) batch-norm-training(f32[2,2,1,2]{3,2,1,0} %constant, f32[2]{0} %constant.1, f32[2]{0} %constant.2), epsilon=0.001, feature_index=3
}

)"
},
// batch norm inference
{
"BatchNormInference",
R"(HloModule BatchNormInference_module, entry_computation_layout={(f32[2,2,2,2]{3,2,1,0}, f32[2]{0}, f32[2]{0}, f32[2]{0}, f32[2]{0})->f32[2,2,2,2]{3,2,1,0}}

ENTRY %BatchNormInference.v6 (input: f32[2,2,2,2], offset: f32[2], scale: f32[2], mean: f32[2], variance: f32[2]) -> f32[2,2,2,2] {
  %input = f32[2,2,2,2]{3,2,1,0} parameter(0)
  %offset = f32[2]{0} parameter(1)
  %scale = f32[2]{0} parameter(2)
  %mean = f32[2]{0} parameter(3)
  %variance = f32[2]{0} parameter(4)
  ROOT %batch-norm-inference = f32[2,2,2,2]{3,2,1,0} batch-norm-inference(f32[2,2,2,2]{3,2,1,0} %input, f32[2]{0} %offset, f32[2]{0} %scale, f32[2]{0} %mean, f32[2]{0} %variance), epsilon=0.001, feature_index=0
}

)"
},
// batch norm grad
{
"BatchNormGrad",
R"(HloModule BatchNormGrad_module, entry_computation_layout={(f32[2,2,2,2]{3,2,1,0}, f32[2]{0}, f32[2]{0}, f32[2]{0}, f32[2,2,2,2]{3,2,1,0})->(f32[2,2,2,2]{3,2,1,0}, f32[2]{0}, f32[2]{0})}

ENTRY %BatchNormGrad.v4 (input: f32[2,2,2,2], scale: f32[2], mean: f32[2], variance: f32[2], grad_output: f32[2,2,2,2]) -> (f32[2,2,2,2], f32[2], f32[2]) {
  %input = f32[2,2,2,2]{3,2,1,0} parameter(0)
  %scale = f32[2]{0} parameter(1)
  %mean = f32[2]{0} parameter(2)
  %variance = f32[2]{0} parameter(3)
  %grad_output = f32[2,2,2,2]{3,2,1,0} parameter(4)
  ROOT %batch-norm-grad = (f32[2,2,2,2]{3,2,1,0}, f32[2]{0}, f32[2]{0}) batch-norm-grad(f32[2,2,2,2]{3,2,1,0} %input, f32[2]{0} %scale, f32[2]{0} %mean, f32[2]{0} %variance, f32[2,2,2,2]{3,2,1,0} %grad_output), epsilon=0.001, feature_index=0
}

)"
},
// fft
{
"Fft",
R"(HloModule Fft_module, entry_computation_layout={(c64[8,32]{1,0})->c64[8,32]{1,0}}

ENTRY %Fft (input: c64[8,32]) -> c64[8,32] {
  %input = c64[8,32]{1,0} parameter(0)
  ROOT %fft = c64[8,32]{1,0} fft(c64[8,32]{1,0} %input), fft_type=FFT, fft_length={32}
}

)"
},
// ifft
{
"Ifft2d",
R"(HloModule Ifft2d_module, entry_computation_layout={(c64[5,8,32]{2,1,0})->c64[5,8,32]{2,1,0}}

ENTRY %Ifft2d (input: c64[5,8,32]) -> c64[5,8,32] {
  %input = c64[5,8,32]{2,1,0} parameter(0)
  ROOT %fft = c64[5,8,32]{2,1,0} fft(c64[5,8,32]{2,1,0} %input), fft_type=IFFT, fft_length={8,32}
}

)"
},
// rfft2d
{
"Rfft2d",
R"(HloModule Rfft2d_module, entry_computation_layout={(f32[5,64,32]{2,1,0})->c64[5,64,17]{2,1,0}}

ENTRY %Rfft2d (input: f32[5,64,32]) -> c64[5,64,17] {
  %input = f32[5,64,32]{2,1,0} parameter(0)
  ROOT %fft = c64[5,64,17]{2,1,0} fft(f32[5,64,32]{2,1,0} %input), fft_type=RFFT, fft_length={64,32}
}

)"
},
// irfft3d
{
"Irfft3d",
R"(HloModule Irfft3d_module, entry_computation_layout={(c64[5,64,128,33]{3,2,1,0})->f32[5,64,128,64]{3,2,1,0}}

ENTRY %Irfft3d (input: c64[5,64,128,33]) -> f32[5,64,128,64] {
  %input = c64[5,64,128,33]{3,2,1,0} parameter(0)
  ROOT %fft = f32[5,64,128,64]{3,2,1,0} fft(c64[5,64,128,33]{3,2,1,0} %input), fft_type=IRFFT, fft_length={64,128,64}
}

)"
},
// pad
{
"Pad",
R"(HloModule Pad1DS3Array_module, entry_computation_layout={()->f32[7]{0}}

ENTRY %Pad1DS3Array.v3 () -> f32[7] {
  %constant = f32[3]{0} constant({1, 2, 3})
  %constant.1 = f32[] constant(0.1)
  ROOT %pad = f32[7]{0} pad(f32[3]{0} %constant, f32[] %constant.1), padding=3_1
}

)"
},
// pad has interior
{
"PadHasInterior",
R"(HloModule PadHasInterior_module, entry_computation_layout={(f32[1,25,7,7]{3,2,1,0})->f32[1,25,17,11]{3,2,1,0}}

ENTRY %PadHasInterior.v3 (input: f32[1,25,7,7]) -> f32[1,25,17,11] {
  %input = f32[1,25,7,7]{3,2,1,0} parameter(0)
  %constant = f32[] constant(-5.123)
  ROOT %pad = f32[1,25,17,11]{3,2,1,0} pad(f32[1,25,7,7]{3,2,1,0} %input, f32[] %constant), padding=0_0_0x0_0_0x2_2_1x2_2_0
}

)"
},
// round to nearest even
{
"RoundNearestEven",
R"(HloModule RoundNearestEven_module, entry_computation_layout={(f32[2,2]{1,0})->f32[2,2]{1,0}}

ENTRY %RoundNearestEven (input: f32[2,2]) -> f32[2,2] {
  %input = f32[2,2]{1,0} parameter(0)
  ROOT %round-nearest-even = f32[2,2]{1,0} round-nearest-even(f32[2,2]{1,0} %input)
}

)"
},
// Negative padding
{
"PadHasNegativePadding",
R"(HloModule PadHasNegativePadding_module, entry_computation_layout={(f32[1,25,7,7,10]{4,3,2,1,0})->f32[1,15,6,3,35]{4,3,2,1,0}}

ENTRY %PadHasNegativePadding (input: f32[1,25,7,7,10]) -> f32[1,15,6,3,35] {
  %input = f32[1,25,7,7,10]{4,3,2,1,0} parameter(0)
  %constant = f32[] constant(-5.123)
  ROOT %pad = f32[1,15,6,3,35]{4,3,2,1,0} pad(f32[1,25,7,7,10]{4,3,2,1,0} %input, f32[] %constant), padding=0_0_0x0_-10_0x0_-1_0x-2_-2_0x-1_-1_3
}

)"
},
// fusion
{
"Fusion",
R"(HloModule fusion_module, entry_computation_layout={()->f32[3,2,1,1]{3,2,1,0}}

%fused_computation (constant.param_0: f32[3,2,1,1], constant.1.param_1: f32[2]) -> f32[3,2,1,1] {
  %constant.param_0 = f32[3,2,1,1]{3,2,1,0} parameter(0)
  %constant.1.param_1 = f32[2]{0} parameter(1)
  %broadcast = f32[3,2,1,1]{3,2,1,0} broadcast(f32[2]{0} %constant.1.param_1), dimensions={1}
  ROOT %subtract = f32[3,2,1,1]{3,2,1,0} subtract(f32[3,2,1,1]{3,2,1,0} %constant.param_0, f32[3,2,1,1]{3,2,1,0} %broadcast)
}

ENTRY %fusion.v3 () -> f32[3,2,1,1] {
  %constant = f32[3,2,1,1]{3,2,1,0} constant({ { /*i0=0*/ { /*i1=0*/ {-1} }, { /*i1=1*/ {4.1} } }, { /*i0=1*/ { /*i1=0*/ {2} }, { /*i1=1*/ {4.1} } }, { /*i0=2*/ { /*i1=0*/ {5} }, { /*i1=1*/ {4.4} } } })
  %constant.1 = f32[2]{0} constant({3.14, 4.25})
  ROOT %fusion = f32[3,2,1,1]{3,2,1,0} fusion(f32[3,2,1,1]{3,2,1,0} %constant, f32[2]{0} %constant.1), kind=kLoop, calls=%fused_computation
}

)"
},
// AsyncStartWithAliasing
{
"AsyncStartWithAliasing",
R"(HloModule module, entry_computation_layout={(f32[8,4,1]{0,1,2:T(4,128)})->f32[8,4,1]{0,1,2:T(4,128)}}

%async_computation (param_0.2: (f32[8,4,1], (f32[8,4,1], u32[], u32[]))) -> f32[8,4,1] {
  %param_0.2 = (f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)})) parameter(0)
  %get-tuple-element = f32[8,4,1]{1,2,0:T(1,128)} get-tuple-element((f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)})) %param_0.2), index=0
  ROOT %all-to-all0.0 = f32[8,4,1]{1,2,0:T(1,128)} all-to-all(f32[8,4,1]{1,2,0:T(1,128)} %get-tuple-element), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, dimensions={0}
}

ENTRY %Comp_spmd (param: f32[8,4,1]) -> f32[8,4,1] {
  %param = f32[8,4,1]{0,1,2:T(4,128)} parameter(0)
  %copy = f32[8,4,1]{1,2,0:T(1,128)} copy(f32[8,4,1]{0,1,2:T(4,128)} %param)
  %custom-call = (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}) custom-call(), custom_call_target="BarrierStart"
  %tuple = (f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)})) tuple(f32[8,4,1]{1,2,0:T(1,128)} %copy, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}) %custom-call)
  %all-to-all-start.1 = (((f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}))), f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}) async-start((f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)})) %tuple), output_to_operand_aliasing={{0,0,1,0}: (0, {1,0}), {1}: (0, {1,0}), {0,0,1,1}: (0, {1,1}), {2}: (0, {1,1}), {0,0,1,2}: (0, {1,2}), {3}: (0, {1,2})}, calls=%async_computation
  %all-to-all-done = f32[8,4,1]{1,2,0:T(1,128)} async-done((((f32[8,4,1]{1,2,0:T(1,128)}, (f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}))), f32[8,4,1]{1,2,0:T(1,128)}, u32[]{:S(2)}, u32[]{:S(2)}) %all-to-all-start.1)
  ROOT %copy.1 = f32[8,4,1]{0,1,2:T(4,128)} copy(f32[8,4,1]{1,2,0:T(1,128)} %all-to-all-done)
}

)"
},
// FusionWithAliasing
{
"FusionWithAliasing",
R"(HloModule FusionWithAliasing, entry_computation_layout={((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}), f32[123,4]{0,1})->(f32[123,4]{0,1}, f32[2,2]{0,1}, f32[1,2,3]{0,1,2})}

%FusedComp (p0: (f32[2,2], f32[42,2,3]), p1: f32[123,4]) -> (f32[123,4], f32[2,2], f32[1,2,3]) {
  %p1 = f32[123,4]{0,1} parameter(1)
  %p0 = (f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) parameter(0)
  %elem1 = f32[2,2]{0,1} get-tuple-element((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) %p0), index=0
  %constant0 = f32[] constant(1)
  %broadcast0 = f32[1,2,3]{0,1,2} broadcast(f32[] %constant0), dimensions={}
  ROOT %tuple = (f32[123,4]{0,1}, f32[2,2]{0,1}, f32[1,2,3]{0,1,2}) tuple(f32[123,4]{0,1} %p1, f32[2,2]{0,1} %elem1, f32[1,2,3]{0,1,2} %broadcast0)
}

ENTRY %FusionWithAliasing (p0.1: (f32[2,2], f32[42,2,3]), p1.1: f32[123,4]) -> (f32[123,4], f32[2,2], f32[1,2,3]) {
  %p0.1 = (f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) parameter(0)
  %p1.1 = f32[123,4]{0,1} parameter(1)
  ROOT %fusion = (f32[123,4]{0,1}, f32[2,2]{0,1}, f32[1,2,3]{0,1,2}) fusion((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) %p0.1, f32[123,4]{0,1} %p1.1), kind=kLoop, output_to_operand_aliasing={{0}: (1, {}), {1}: (0, {0})}, calls=%FusedComp
}

)"
},
{
"Gather",
R"(HloModule StringifyGather, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0})->f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0}}

ENTRY %Gather (input_tensor: f32[50,49,48,47,46], start_indices: s64[10,9,8,7,5]) -> f32[10,9,8,7,30,29,28,27,26] {
  %input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %start_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  ROOT %gather = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} gather(f32[50,49,48,47,46]{4,3,2,1,0} %input_tensor, s64[10,9,8,7,5]{4,3,2,1,0} %start_indices), offset_dims={4,5,6,7,8}, collapsed_slice_dims={}, start_index_map={0,1,2,3,4}, index_vector_dim=4, slice_sizes={30,29,28,27,26}
}

)"
},
{
"SortedGather",
R"(HloModule StringifyGather, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0})->f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0}}

ENTRY %Gather (input_tensor: f32[50,49,48,47,46], start_indices: s64[10,9,8,7,5]) -> f32[10,9,8,7,30,29,28,27,26] {
  %input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %start_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  ROOT %gather = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} gather(f32[50,49,48,47,46]{4,3,2,1,0} %input_tensor, s64[10,9,8,7,5]{4,3,2,1,0} %start_indices), offset_dims={4,5,6,7,8}, collapsed_slice_dims={}, start_index_map={0,1,2,3,4}, index_vector_dim=4, slice_sizes={30,29,28,27,26}, indices_are_sorted=true
}

)"
},
{
"BatchGather",
R"(HloModule StringifyGather, entry_computation_layout={(f32[50,49,48,47,46,512]{5,4,3,2,1,0}, s64[10,9,8,7,5,512]{5,4,3,2,1,0})->f32[10,9,8,7,30,29,28,27,26,512]{9,8,7,6,5,4,3,2,1,0}}

ENTRY %Gather (input_tensor: f32[50,49,48,47,46,512], start_indices: s64[10,9,8,7,5,512]) -> f32[10,9,8,7,30,29,28,27,26,512] {
  %input_tensor = f32[50,49,48,47,46,512]{5,4,3,2,1,0} parameter(0)
  %start_indices = s64[10,9,8,7,5,512]{5,4,3,2,1,0} parameter(1)
  ROOT %gather = f32[10,9,8,7,30,29,28,27,26,512]{9,8,7,6,5,4,3,2,1,0} gather(f32[50,49,48,47,46,512]{5,4,3,2,1,0} %input_tensor, s64[10,9,8,7,5,512]{5,4,3,2,1,0} %start_indices), offset_dims={4,5,6,7,8}, collapsed_slice_dims={}, start_index_map={0,1,2,3,4}, operand_batching_dims={5}, start_indices_batching_dims={5}, index_vector_dim=4, slice_sizes={30,29,28,27,26,1}
}

)"
},
{
"Scatter",
R"(HloModule StringifyScatter, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0}, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0})->f32[50,49,48,47,46]{4,3,2,1,0}}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %Scatter (input_tensor: f32[50,49,48,47,46], scatter_indices: s64[10,9,8,7,5], updates: f32[10,9,8,7,30,29,28,27,26]) -> f32[50,49,48,47,46] {
  %input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %scatter_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  %updates = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(2)
  ROOT %scatter = f32[50,49,48,47,46]{4,3,2,1,0} scatter(f32[50,49,48,47,46]{4,3,2,1,0} %input_tensor, s64[10,9,8,7,5]{4,3,2,1,0} %scatter_indices, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} %updates), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, index_vector_dim=4, to_apply=%add_F32.v3
}

)"
},
{
"BatchScatter",
R"(HloModule StringifyScatter, entry_computation_layout={(f32[50,49,48,47,46,512]{5,4,3,2,1,0}, s64[10,9,8,7,5,512]{5,4,3,2,1,0}, f32[10,9,8,7,30,29,28,27,26,512]{9,8,7,6,5,4,3,2,1,0})->f32[50,49,48,47,46,512]{5,4,3,2,1,0}}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %Scatter (input_tensor: f32[50,49,48,47,46,512], scatter_indices: s64[10,9,8,7,5,512], updates: f32[10,9,8,7,30,29,28,27,26,512]) -> f32[50,49,48,47,46,512] {
  %input_tensor = f32[50,49,48,47,46,512]{5,4,3,2,1,0} parameter(0)
  %scatter_indices = s64[10,9,8,7,5,512]{5,4,3,2,1,0} parameter(1)
  %updates = f32[10,9,8,7,30,29,28,27,26,512]{9,8,7,6,5,4,3,2,1,0} parameter(2)
  ROOT %scatter = f32[50,49,48,47,46,512]{5,4,3,2,1,0} scatter(f32[50,49,48,47,46,512]{5,4,3,2,1,0} %input_tensor, s64[10,9,8,7,5,512]{5,4,3,2,1,0} %scatter_indices, f32[10,9,8,7,30,29,28,27,26,512]{9,8,7,6,5,4,3,2,1,0} %updates), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, input_batching_dims={5}, scatter_indices_batching_dims={5}, index_vector_dim=4, to_apply=%add_F32.v3
}

)"
},
{
"TupleScatter",
R"(HloModule TupleScatter, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, bf16[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0}, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0}, bf16[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0})->(f32[50,49,48,47,46]{4,3,2,1,0}, bf16[50,49,48,47,46]{4,3,2,1,0})}

%add_F32_mul_BF16 (lhs_0: f32[], lhs_1: bf16[], rhs_0: f32[], rhs_1: bf16[]) -> (f32[], bf16[]) {
  %lhs_0 = f32[] parameter(0)
  %rhs_0 = f32[] parameter(2)
  %add = f32[] add(f32[] %lhs_0, f32[] %rhs_0)
  %lhs_1 = bf16[] parameter(1)
  %rhs_1 = bf16[] parameter(3)
  %mul = bf16[] multiply(bf16[] %lhs_1, bf16[] %rhs_1)
  ROOT %tuple = (f32[], bf16[]) tuple(f32[] %add, bf16[] %mul)
}

ENTRY %Scatter (input_0: f32[50,49,48,47,46], input_1: bf16[50,49,48,47,46], scatter_indices: s64[10,9,8,7,5], updates_0: f32[10,9,8,7,30,29,28,27,26], updates_1: bf16[10,9,8,7,30,29,28,27,26]) -> (f32[50,49,48,47,46], bf16[50,49,48,47,46]) {
  %input_0 = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %input_1 = bf16[50,49,48,47,46]{4,3,2,1,0} parameter(1)
  %scatter_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(2)
  %updates_0 = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(3)
  %updates_1 = bf16[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(4)
  ROOT %scatter = (f32[50,49,48,47,46]{4,3,2,1,0}, bf16[50,49,48,47,46]{4,3,2,1,0}) scatter(f32[50,49,48,47,46]{4,3,2,1,0} %input_0, bf16[50,49,48,47,46]{4,3,2,1,0} %input_1, s64[10,9,8,7,5]{4,3,2,1,0} %scatter_indices, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} %updates_0, bf16[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} %updates_1), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, index_vector_dim=4, to_apply=%add_F32_mul_BF16
}

)"
},
{
"SortedScatter",
R"(HloModule StringifySortedScatter, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0}, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0})->f32[50,49,48,47,46]{4,3,2,1,0}}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %Scatter (input_tensor: f32[50,49,48,47,46], scatter_indices: s64[10,9,8,7,5], updates: f32[10,9,8,7,30,29,28,27,26]) -> f32[50,49,48,47,46] {
  %input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %scatter_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  %updates = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(2)
  ROOT %scatter = f32[50,49,48,47,46]{4,3,2,1,0} scatter(f32[50,49,48,47,46]{4,3,2,1,0} %input_tensor, s64[10,9,8,7,5]{4,3,2,1,0} %scatter_indices, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} %updates), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, index_vector_dim=4, indices_are_sorted=true, to_apply=%add_F32.v3
}

)"
},
{
"UniqueIndicesScatter",
R"(HloModule StringifyUniqueIndicesScatter, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0}, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0})->f32[50,49,48,47,46]{4,3,2,1,0}}

%add_F32.v3 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %lhs, f32[] %rhs)
}

ENTRY %Scatter (input_tensor: f32[50,49,48,47,46], scatter_indices: s64[10,9,8,7,5], updates: f32[10,9,8,7,30,29,28,27,26]) -> f32[50,49,48,47,46] {
  %input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  %scatter_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  %updates = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} parameter(2)
  ROOT %scatter = f32[50,49,48,47,46]{4,3,2,1,0} scatter(f32[50,49,48,47,46]{4,3,2,1,0} %input_tensor, s64[10,9,8,7,5]{4,3,2,1,0} %scatter_indices, f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} %updates), update_window_dims={4,5,6,7,8}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1,2,3,4}, index_vector_dim=4, unique_indices=true, to_apply=%add_F32.v3
}

)"
},
{
  "ConstantUnsignedNoUnderflow",
  R"(HloModule ConstantUnsignedNoUnderflow_module, entry_computation_layout={()->u64[]}

ENTRY %ConstantUnsignedNoUnderflow () -> u64[] {
  ROOT %constant = u64[] constant(1)
}

)"
},

{
  "ConstantUnsignedNoOverflow",
  R"(HloModule ConstantUnsignedNoOverflow_module, entry_computation_layout={()->u64[]}

ENTRY %ConstantUnsignedNoOverflow () -> u64[] {
  ROOT %constant = u64[] constant(9223372036854775807)
}

)"
},
// CustomCallWithLayoutConstraints
{
"CustomCallWithLayoutConstraints",
R"(HloModule CustomCallWithLayoutConstraints, entry_computation_layout={(f32[42,2,3]{0,1,2}, f32[123,4]{0,1})->f32[1,2,3]{0,2,1}}

ENTRY %CustomCallWithLayoutConstraints (p0: f32[42,2,3], p1: f32[123,4]) -> f32[1,2,3] {
  %p0 = f32[42,2,3]{0,1,2} parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(f32[42,2,3]{0,1,2} %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", operand_layout_constraints={f32[42,2,3]{0,1,2}, f32[123,4]{1,0}}
}

)"
},
// CustomCallWithLayoutConstraintsNoOperands
{
"CustomCallWithLayoutConstraintsNoOperands",
R"(HloModule CustomCallWithLayoutConstraintsNoOperands, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCallWithLayoutConstraints () -> f32[1,2,3] {
  ROOT %custom-call = f32[1,2,3]{0,2,1} custom-call(), custom_call_target="baz", operand_layout_constraints={}
}

)"
},
// CustomCallWithLayoutConstraintsTupleShapes
{
"CustomCallWithLayoutConstraintsTupleShapes",
R"(HloModule CustomCallWithLayoutConstraintsTupleShapes, entry_computation_layout={((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}), f32[123,4]{0,1})->(f32[1,2,3]{0,2,1}, f32[1,2,3]{1,2,0})}

ENTRY %CustomCallWithLayoutConstraints (p0: (f32[2,2], f32[42,2,3]), p1: f32[123,4]) -> (f32[1,2,3], f32[1,2,3]) {
  %p0 = (f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = (f32[1,2,3]{0,2,1}, f32[1,2,3]{1,2,0}) custom-call((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", operand_layout_constraints={(f32[2,2]{1,0}, f32[42,2,3]{2,0,1}), f32[123,4]{1,0}}
}

)"
},
// CustomCallWithHasSideEffect
{
"CustomCallWithHasSideEffect",
R"(HloModule CustomCallWithHasSideEffect, entry_computation_layout={((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}), f32[123,4]{0,1})->(f32[1,2,3]{0,2,1}, f32[1,2,3]{1,2,0})}

ENTRY %CustomCallWithHasSideEffect (p0: (f32[2,2], f32[42,2,3]), p1: f32[123,4]) -> (f32[1,2,3], f32[1,2,3]) {
  %p0 = (f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = (f32[1,2,3]{0,2,1}, f32[1,2,3]{1,2,0}) custom-call((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", custom_call_has_side_effect=true
}

)"
},
// CustomCallWithAliasing
{
"CustomCallWithAliasing",
R"(HloModule CustomCallWithAliasing, entry_computation_layout={((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}), f32[123,4]{0,1})->(f32[123,4]{0,1}, f32[2,2]{0,1}, f32[1,2,3]{0,1,2})}

ENTRY %CustomCallWithAliasing (p0: (f32[2,2], f32[42,2,3]), p1: f32[123,4]) -> (f32[123,4], f32[2,2], f32[1,2,3]) {
  %p0 = (f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = (f32[123,4]{0,1}, f32[2,2]{0,1}, f32[1,2,3]{0,1,2}) custom-call((f32[2,2]{0,1}, f32[42,2,3]{0,1,2}) %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", output_to_operand_aliasing={{0}: (1, {}), {1}: (0, {0})}
}

)"
},
// CustomCall with schedule.
{
"CustomCallWithSchedule",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  %custom-call.0 = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo", schedule=SCHEDULE_EARLIEST
  ROOT %custom-call.1 = f32[1,2,3]{0,2,1} custom-call(f32[1,2,3]{0,2,1} %custom-call.0), custom_call_target="bar", schedule=SCHEDULE_LATEST
}

)"
},
// CustomCall that returns a status.
{
"CustomCallWithStatusReturningVersion",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call.1 = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo", api_version=API_VERSION_STATUS_RETURNING
}

)"
},
// Parse c64 literal
{
"ParseC64Literal",
R"(HloModule ParseC64Literal, entry_computation_layout={()->c64[2]{0}}

ENTRY %ParseC64Literal () -> c64[2] {
  ROOT %c = c64[2]{0} constant({(1, 2), (-inf, nan)})
}

)"
},
// Parse c128 literal
{
"ParseC128Literal",
R"(HloModule ParseC128Literal, entry_computation_layout={()->c128[2]{0}}

ENTRY %ParseC128Literal () -> c128[2] {
  ROOT %c = c128[2]{0} constant({(1, 2), (-inf, nan)})
}

)"
},
// Indexed Conditional
{
"IndexedConditional",
R"(HloModule indexed_conditional, entry_computation_layout={()->f32[]}

%Negate (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  ROOT %negate = f32[] negate(f32[] %x)
}

%Identity (y: f32[]) -> f32[] {
  %y = f32[] parameter(0)
  ROOT %copy = f32[] copy(f32[] %y)
}

%Floor (z: f32[]) -> f32[] {
  %z = f32[] parameter(0)
  ROOT %floor = f32[] floor(f32[] %z)
}

ENTRY %Parameters1.v4 () -> f32[] {
  %constant = s32[] constant(1)
  %constant.1 = f32[] constant(56)
  %constant.2 = f32[] constant(12)
  %constant.3 = f32[] constant(13)
  ROOT %conditional = f32[] conditional(s32[] %constant, f32[] %constant.1, f32[] %constant.2, f32[] %constant.3), branch_computations={%Negate, %Identity, %Floor}
}

)"
},
// rng-get-and-update-state
{
"RngGetAndUpdateState",
R"(HloModule rng_get_and_update_state, entry_computation_layout={()->u64[2]{0}}

ENTRY %RngGetAndUpdateState () -> u64[2] {
  ROOT %rng-get-and-update-state = u64[2]{0} rng-get-and-update-state(), delta=4096
}

)"
},
{
"RngBitGenerator",
R"(HloModule gng_bit_generator, entry_computation_layout={(u64[2]{0})->(u64[2]{0}, u32[11,17]{1,0})}

ENTRY %RngBitGenerator (p0: u64[2]) -> (u64[2], u32[11,17]) {
  %p0 = u64[2]{0} parameter(0)
  ROOT %rand = (u64[2]{0}, u32[11,17]{1,0}) rng-bit-generator(u64[2]{0} %p0), algorithm=rng_three_fry
}

)"
},
// Async ops with syntax sugar.
{
"AsyncOpsWithSyntaxSugar",
R"(HloModule AsyncOpsWithSyntaxSugar, entry_computation_layout={(f32[10]{0})->f32[20]{0}}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}

)"
},
// Async ops with syntax sugar and async thread name.
{
"AsyncOpsWithSyntaxSugarAndThreadName",
R"(HloModule AsyncOpsWithSyntaxSugarAndThreadName, entry_computation_layout={(f32[10]{0})->f32[20]{0}}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), async_execution_thread="parallel_thread", custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}

)"
},
// HloComputation with thread name as attribute.
{
"HloComputationWithParallelThreadName",
R"(HloModule HloComputationWithParallelThreadName, entry_computation_layout={(f32[10]{0})->f32[20]{0}}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), async_execution_thread="parallel_thread", custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}, execution_thread="main_thread"

)"
},

{
"MetadataFields",
R"(HloModule test, entry_computation_layout={(f32[100]{0})->u32[100]{0}}

ENTRY %test (p: f32[100]) -> u32[100] {
  %p = f32[100]{0} parameter(0)
  ROOT %root = u32[100]{0} bitcast-convert(f32[100]{0} %p), metadata={op_type="a" op_name="b" source_file="c" source_line=1 profile_type={1} deduplicated_name="d" scheduling_name="foo" scheduler_cost_us=12.5 scheduler_cost_source="PGLE"}
}

)"
},

{
"MetadataInfiniteSchedulerCost",
R"(HloModule test, entry_computation_layout={(f32[100]{0})->u32[100]{0}}

ENTRY %test (p: f32[100]) -> u32[100] {
  %p = f32[100]{0} parameter(0)
  ROOT %root = u32[100]{0} bitcast-convert(f32[100]{0} %p), metadata={scheduler_cost_us=inf scheduler_cost_source="SOL"}
}

)"
},

{
"OriginalValue",
R"(HloModule test, entry_computation_layout={(f32[], f32[3]{0}, f32[2,3]{1,0})->((f32[], f32[3]{0}), f32[2,3]{1,0})}

ENTRY %test (v1: f32[], v2: f32[3], v3: f32[2,3]) -> ((f32[], f32[3]), f32[2,3]) {
  %v1 = f32[] parameter(0), origin={{"v1"}}
  %v2 = f32[3]{0} parameter(1), origin={{"v2"}}
  %tuple = (f32[], f32[3]{0}) tuple(f32[] %v1, f32[3]{0} %v2), origin={({"v1"}, {"v2"})}
  %v3 = f32[2,3]{1,0} parameter(2), origin={{"v3"}}
  ROOT %nested_tuple = ((f32[], f32[3]{0}), f32[2,3]{1,0}) tuple((f32[], f32[3]{0}) %tuple, f32[2,3]{1,0} %v3), origin={(({"v1"}, {"v2"}), {"v3"})}
}

)"
},

{
"OriginalValueSynthetic",
R"(HloModule test, entry_computation_layout={(f32[])->f32[]}

ENTRY %test (v1: f32[]) -> f32[] {
  %v1 = f32[] parameter(0), origin={(),[""]}
  ROOT %add = f32[] add(f32[] %v1, f32[] %v1), origin={(),[""]}
}

)"
},

{
"OriginalValueWithCallHierarchy",
R"(HloModule test, entry_computation_layout={(f32[], f32[3]{0})->(f32[], f32[3]{0})}

ENTRY %test (v1: f32[], v2: f32[3]) -> (f32[], f32[3]) {
  %v1 = f32[] parameter(0), origin={{"v1"},["call_result#$"]}
  %v2 = f32[3]{0} parameter(1), origin={{"v2"},["w1#0/w2#1"]}
  ROOT %tuple = (f32[], f32[3]{0}) tuple(f32[] %v1, f32[3]{0} %v2), origin={({"v1"}, {"v2"}),["w1#$"]}
}

)"
},

{
"OriginalValueRecoveryTable",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}}, num_partitions=2, origin_recovery_table={
  {"constant"} : {"constant__ovp0"},
  "
    HloModule recovery_module, entry_computation_layout={(s32[2,3]{1,0})->s32[2,3]{1,0}}

    %add (x: s32[], y: s32[]) -> s32[] {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(%x, %y)
    }

    %add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
      %x.1 = s32[] parameter(0)
      %y.1 = s32[] parameter(1)
      ROOT %add.1 = s32[] add(%x.1, %y.1)
    }

    ENTRY %recovery_computation (param: s32[2,3]) -> s32[2,3] {
      %partition-id = u32[] partition-id()
      %constant = u32[] constant(0)
      %compare = pred[] compare(%partition-id, %constant), direction=EQ
      %broadcast = pred[2,3]{1,0} broadcast(%compare), dimensions={}
      %param = s32[2,3]{1,0} parameter(0), sharding={maximal device=0}
      %constant.1 = s32[] constant(0)
      %broadcast.1 = s32[2,3]{1,0} broadcast(%constant.1), dimensions={}
      %select = s32[2,3]{1,0} select(%broadcast, %param, %broadcast.1)
      ROOT %all-reduce = s32[2,3]{1,0} all-reduce(%select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone, sharding={replicated}
    }


  "
}


%add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
  %x.1 = s32[] parameter(0)
  %y.1 = s32[] parameter(1)
  ROOT %add.1 = s32[] add(s32[] %x.1, s32[] %y.1)
}

ENTRY %entry_spmd () -> s32[1,3] {
  %partition-id = u32[] partition-id()
  %constant.2 = u32[] constant(0)
  %compare = pred[] compare(u32[] %partition-id, u32[] %constant.2), direction=EQ
  %broadcast = pred[2,3]{1,0} broadcast(pred[] %compare), dimensions={}
  %constant.1 = s32[2,3]{1,0} constant({ { 1, 1, 1 }, { 1, 1, 1 } }), origin={{"constant__ovp0"}}
  %constant.3 = s32[] constant(0)
  %broadcast.1 = s32[2,3]{1,0} broadcast(s32[] %constant.3), dimensions={}
  %select = s32[2,3]{1,0} select(pred[2,3]{1,0} %broadcast, s32[2,3]{1,0} %constant.1, s32[2,3]{1,0} %broadcast.1)
  %all-reduce = s32[2,3]{1,0} all-reduce(s32[2,3]{1,0} %select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone
  %constant.4 = s32[2]{0} constant({1, 0})
  %dynamic-slice = s32[1]{0} dynamic-slice(s32[2]{0} %constant.4, u32[] %partition-id), dynamic_slice_sizes={1}
  %reshape = s32[] reshape(s32[1]{0} %dynamic-slice)
  %dynamic-slice.1 = s32[1,3]{1,0} dynamic-slice(s32[2,3]{1,0} %all-reduce, s32[] %reshape, s32[] %constant.3), dynamic_slice_sizes={1,3}
  ROOT %copy.1 = s32[1,3]{1,0} copy(s32[1,3]{1,0} %dynamic-slice.1)
}

)"
},

{
"DebugAttributes",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({log_mode=default,callback_id=123,partitioned=true})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}

)"
},

{
"DebugAttributesFusionDebugger",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({log_mode=fusion_debugger,callback_id=123})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}

)"
},

{
"DebugAttributesLogModeOnly",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({log_mode=default})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}

)"
},

{
"DebugAttributesPartitionedOnly",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({partitioned=true})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}

)"
},

{
"DebugAttributesHloIdOnly",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({callback_id=123})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}

)"
},



{
"OriginalValueRecoveryTableWithNestedQuotes",
R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}}, num_partitions=2, origin_recovery_table={
  {"constant"} : {"constant__ovp0"},
  "
    HloModule recovery_module, entry_computation_layout={(s32[2,3]{1,0})->s32[2,3]{1,0}}, frontend_attributes={foo=\"bar\"}

    %add (x: s32[], y: s32[]) -> s32[] {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(%x, %y)
    }

    ENTRY %recovery_computation (param: s32[2,3]) -> s32[2,3] {
      ROOT %param = s32[2,3]{1,0} parameter(0)
    }


  "
}


ENTRY %entry_spmd () -> s32[1,3] {
  ROOT %constant.1 = s32[1,3]{1,0} constant({ { 1, 1, 1 } }), origin={{"constant__ovp0"}}
}

)"
},
{
  "StackFrameIndex",
R"(HloModule m, entry_computation_layout={()->pred[]}

FileNames
1 "<embedded module>"
2 "yet/another/test.py"

FunctionNames
1 "main"
2 "method"

FileLocations
1 {file_name_id=1 function_name_id=1 line=153 end_line=153 column=2 end_column=31}
2 {file_name_id=2 function_name_id=2 line=35 end_line=35 column=2 end_column=24}

StackFrames
1 {file_location_id=1 parent_frame_id=1}
2 {file_location_id=2 parent_frame_id=2}


ENTRY %constant_pred () -> pred[] {
  ROOT %constant = pred[] constant(true), metadata={op_type="const" op_name="opname" stack_frame_id=2}
}

)"
}
});
  // clang-format on
}

[[clang::optnone]]
std::vector<TestData> CreateShortTestCases() {
  // clang-format off
  return std::vector<TestData>({
// map
{
"Map",
R"(HloModule MapBinaryAdder_module, entry_computation_layout={(f32[4]{0}, f32[4]{0})->f32[4]{0}}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY MapBinaryAdder.v3 {
  param0 = f32[4]{0} parameter(0)
  param1 = f32[4]{0} parameter(1)
  ROOT map = f32[4]{0} map(param0, param1), dimensions={0}, to_apply=add_F32.v3
}

)"
},
// reduce
{
"Reduce",
R"(HloModule ReduceR3ToR2_module, entry_computation_layout={(f32[8,16,256]{2,1,0})->f32[8,16]{1,0}}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY ReduceR3ToR2.v3 {
  input = f32[8,16,256]{2,1,0} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{1,0} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
}

)"
},
// tuple reduce
{
"TupleReduce",
R"(HloModule TupleReduce, entry_computation_layout={(f32[1024]{0}, s32[1024]{0})->(f32[], s32[])}

max_argmax {
  value = f32[] parameter(2)
  prev_max = f32[] parameter(0)
  is_next_larger = pred[] compare(value, prev_max), direction=GE
  max = f32[] select(is_next_larger, value, prev_max)
  index = s32[] parameter(3)
  prev_argmax = s32[] parameter(1)
  argmax = s32[] select(is_next_larger, index, prev_argmax)
  ROOT pair = (f32[], s32[]) tuple(max, argmax)
}

ENTRY reduce_entry {
  values = f32[1024]{0} parameter(0)
  indices = s32[1024]{0} parameter(1)
  init_value = f32[] constant(-inf)
  init_index = s32[] constant(-1)
  ROOT result = (f32[], s32[]) reduce(values, indices, init_value, init_index), dimensions={0}, to_apply=max_argmax
}

)"
},
// infeed/outfeed
{
"InfeedOutfeed",
R"(HloModule outfeed_module, entry_computation_layout={()->((u32[3]{0}, pred[]), token[])}

ENTRY InfeedToOutfeed {
  token0 = token[] after-all()
  infeed = ((u32[3]{0}, pred[]), token[]) infeed(token0)
  infeed.data = (u32[3]{0}, pred[]) get-tuple-element(infeed), index=0
  outfeed = token[] outfeed(infeed.data, token0), outfeed_shape=(u32[3]{0}, pred[])
  ROOT infeed.1 = ((u32[3]{0}, pred[]), token[]) infeed(token0)
  infeed.1.data = (u32[3]{0}, pred[]) get-tuple-element(infeed.1), index=0
  infeed.1.token = token[] get-tuple-element(infeed.1), index=1
  outfeed.1 = token[] outfeed(infeed.1.data, infeed.1.token), outfeed_shape=(u32[3]{0}, pred[])
}

)"
},
// Rng
{
"Rng",
R"(HloModule rng_module, entry_computation_layout={()->f32[8]{0}}

ENTRY Rng {
  constant = f32[] constant(0)
  constant.1 = f32[] constant(1)
  ROOT rng = f32[8]{0} rng(constant, constant.1), distribution=rng_uniform
}

)"
},
// Reduce precision
{
"ReducePrecision",
R"(HloModule reduce_precision, entry_computation_layout={()->f32[1]{0}}

ENTRY ReducePrecision {
  constant = f32[1]{0} constant({3.14159})
  ROOT reduce-precision = f32[1]{0} reduce-precision(constant), exponent_bits=8, mantissa_bits=10
}

)"
},
// Sort (Key)
{
"SortKey",
R"(HloModule sort, entry_computation_layout={(f32[1024]{0})->f32[1024]{0}}

compare {
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  x = f32[1024]{0} parameter(0)
  ROOT sorted = f32[1024]{0} sort(x), dimensions={0}, to_apply=compare
}

)"
},
// Sort (Key, Value)
{
"SortKeyValue",
R"(HloModule sort, entry_computation_layout={(f32[1024]{0}, s32[1024]{0})->(f32[1024]{0}, s32[1024]{0})}

compare {
  p.1.lhs = s32[] parameter(2)
  p.1.rhs = s32[] parameter(3)
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  keys = f32[1024]{0} parameter(0)
  values = s32[1024]{0} parameter(1)
  ROOT sorted = (f32[1024]{0}, s32[1024]{0}) sort(keys, values), dimensions={0}, to_apply=compare
}

)"
},
// R2 Sort (Key)
{
"SortKeyR2",
R"(HloModule sort, entry_computation_layout={(f32[1024,16]{0,1})->f32[1024,16]{0,1}}

compare {
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  x = f32[1024,16]{0,1} parameter(0)
  ROOT sorted = f32[1024,16]{0,1} sort(x), dimensions={0}, to_apply=compare
}

)"
},
// R2 Sort (Key, Value)
{
"SortKeyValueR2",
R"(HloModule sort, entry_computation_layout={(f32[1024,16]{0,1}, s32[1024,16]{0,1})->(f32[1024,16]{0,1}, s32[1024,16]{0,1})}

compare {
  p.1.lhs = s32[] parameter(2)
  p.1.rhs = s32[] parameter(3)
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  keys = f32[1024,16]{0,1} parameter(0)
  values = s32[1024,16]{0,1} parameter(1)
  ROOT sorted = (f32[1024,16]{0,1}, s32[1024,16]{0,1}) sort(keys, values), dimensions={0}, to_apply=compare
}

)"
},
// Sort (Key, Value, Value, Value)
{
"SortManyValues",
R"(HloModule sort, entry_computation_layout={(f32[1024,16]{0,1}, s32[1024,16]{0,1}, u32[1024,16]{0,1}, f32[1024,16]{0,1})->(f32[1024,16]{0,1}, s32[1024,16]{0,1}, u32[1024,16]{0,1}, f32[1024,16]{0,1})}

compare {
  p.1.lhs = s32[] parameter(2)
  p.1.rhs = s32[] parameter(3)
  p.2.lhs = u32[] parameter(4)
  p.2.rhs = u32[] parameter(5)
  p.3.lhs = f32[] parameter(6)
  p.3.rhs = f32[] parameter(7)
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  keys = f32[1024,16]{0,1} parameter(0)
  values.0 = s32[1024,16]{0,1} parameter(1)
  values.1 = u32[1024,16]{0,1} parameter(2)
  values.2 = f32[1024,16]{0,1} parameter(3)
  ROOT sorted = (f32[1024,16]{0,1}, s32[1024,16]{0,1}, u32[1024,16]{0,1}, f32[1024,16]{0,1}) sort(keys, values.0, values.1, values.2), dimensions={0}, to_apply=compare
}

)"
},
// Sort (Key) is_stable=true
{
"SortKeyStable",
R"(HloModule sort, entry_computation_layout={(f32[1024]{0})->f32[1024]{0}}

compare {
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  x = f32[1024]{0} parameter(0)
  ROOT sorted = f32[1024]{0} sort(x), dimensions={0}, is_stable=true, to_apply=compare
}

)"
},
{
"TopK",
R"(HloModule topk, entry_computation_layout={(f32[10,10]{0,1})->(f32[10,2]{0,1}, s32[10,2]{0,1})}

ENTRY TopK {
  x = f32[10,10]{0,1} parameter(0)
  ROOT topk = (f32[10,2]{0,1}, s32[10,2]{0,1}) topk(x), k=2, largest=true, is_stable=true
}

)"
},
{
"TopKUnstable",
R"(HloModule topk, entry_computation_layout={(f32[8,1024]{0,1})->(f32[8,24]{0,1}, s32[8,24]{0,1})}

ENTRY TopK {
  x = f32[8,1024]{0,1} parameter(0)
  ROOT topk = (f32[8,24]{0,1}, s32[8,24]{0,1}) topk(x), k=24, largest=true, is_stable=false
}

)"
},
// Indexed Conditional
{
"IndexedConditional",
R"(HloModule indexed_conditional, entry_computation_layout={()->f32[]}

Negate {
  x = f32[] parameter(0)
  ROOT negate = f32[] negate(x)
}

Identity {
  y = f32[] parameter(0)
  ROOT copy = f32[] copy(y)
}

Floor {
  z = f32[] parameter(0)
  ROOT floor = f32[] floor(z)
}

ENTRY Parameters1.v4 {
  constant = s32[] constant(1)
  constant.1 = f32[] constant(56)
  constant.2 = f32[] constant(12)
  constant.3 = f32[] constant(13)
  ROOT conditional = f32[] conditional(constant, constant.1, constant.2, constant.3), branch_computations={Negate, Identity, Floor}
}

)"
},
// Predicated Conditional
{
"PredicatedConditional",
R"(HloModule pred_conditional, entry_computation_layout={()->f32[]}

Negate {
  x = f32[] parameter(0)
  ROOT negate = f32[] negate(x)
}

Identity {
  y = f32[] parameter(0)
  ROOT copy = f32[] copy(y)
}

ENTRY Parameters1.v4 {
  constant = pred[] constant(true)
  constant.1 = f32[] constant(56)
  constant.2 = f32[] constant(12)
  ROOT conditional = f32[] conditional(constant, constant.1, constant.2), true_computation=Negate, false_computation=Identity
}

)"
},
// CustomCall
{
"CustomCall",
R"(HloModule custom_call, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

ENTRY CustomCall {
  constant = f32[1]{0} constant({12345})
  ROOT custom-call = f32[1,2,3]{0,2,1} custom-call(constant), custom_call_target="foo\"bar"
}

)"
},
// CustomCall with single computation.
{
"CustumCallSingleComp",
R"(HloModule custom_call_with_comp, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

max_F32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT maximum = f32[] maximum(lhs, rhs)
}

ENTRY CustomCall {
  constant = f32[1]{0} constant({12345})
  ROOT custom-call = f32[1,2,3]{0,2,1} custom-call(constant), custom_call_target="foo\"bar", called_computations={max_F32}
}

)"
},
// CustomCall with multiple computations.
{
"CustumCallMultipleComps",
R"(HloModule custom_call_with_comps, entry_computation_layout={()->f32[1,2,3]{0,2,1}}

max_F32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT maximum = f32[] maximum(lhs, rhs)
}

ENTRY CustomCall {
  constant = f32[1]{0} constant({12345})
  ROOT custom-call = f32[1,2,3]{0,2,1} custom-call(constant), custom_call_target="foo\"bar", called_computations={max_F32, max_F32}
}

)"
},
// Variables with non-default names
{
"NonDefaultNames",
R"(HloModule add_constants_module, entry_computation_layout={()->f32[]}

ENTRY add_constants {
  foo = f32[] constant(3.14)
  ROOT bar = f32[] add(foo, foo)
}

)"
},
{
"Dot",
R"(HloModule dot, entry_computation_layout={(f32[2,10]{1,0}, f32[10,2]{1,0})->f32[2]{0}}

ENTRY dot {
  a = f32[2,10]{1,0} parameter(0)
  b = f32[10,2]{1,0} parameter(1)
  ROOT dot = f32[2]{0} dot(a, b), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={1}, rhs_contracting_dims={0}
}

)"
},
{
"DotWithAlgorithm",
R"(HloModule dot, entry_computation_layout={(f32[2,10]{1,0}, f32[10,2]{1,0})->f32[2]{0}}

ENTRY dot {
  a = f32[2,10]{1,0} parameter(0)
  b = f32[10,2]{1,0} parameter(1)
  ROOT dot = f32[2]{0} dot(a, b), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={1}, rhs_contracting_dims={0}, algorithm=dot_tf32_tf32_f32
}

)"
},
{
"gather",
R"(HloModule gather, entry_computation_layout={(f32[50,49,48,47,46]{4,3,2,1,0}, s64[10,9,8,7,5]{4,3,2,1,0})->f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0}}

ENTRY Gather {
  input_tensor = f32[50,49,48,47,46]{4,3,2,1,0} parameter(0)
  start_indices = s64[10,9,8,7,5]{4,3,2,1,0} parameter(1)
  ROOT gather = f32[10,9,8,7,30,29,28,27,26]{8,7,6,5,4,3,2,1,0} gather(input_tensor, start_indices), offset_dims={4,5,6,7,8}, collapsed_slice_dims={}, start_index_map={0,1,2,3,4}, index_vector_dim=4, slice_sizes={30,29,28,27,26}
}

)"
},
// all-reduce
{
"AllReduce",
R"(HloModule CRS, entry_computation_layout={(f32[8]{0})->f32[8]{0}}

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CRS {
  input = f32[8]{0} parameter(0)
  ROOT crs = f32[8]{0} all-reduce(input), replica_groups={}, to_apply=add
}

)"
},
// all-reduce with subgroups
{
"AllReduceWithSubgroups",
R"(HloModule CRS_Subgroups, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=4

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY AllReduceWithSubgroups {
  input = f32[128,32]{0,1} parameter(0)
  ROOT all-reduce = f32[128,32]{0,1} all-reduce(input), replica_groups={{0,1},{2,3}}, to_apply=add
}

)",
/*replica_count=*/4,
},
// all-reduce with subgroups in iota group list format
{
"AllReduceWithSubgroupsIotaList",
R"(HloModule CRS_Subgroups, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=20

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY AllReduceWithSubgroupsIotaList {
  input = f32[128,32]{0,1} parameter(0)
  ROOT all-reduce = f32[128,32]{0,1} all-reduce(input), replica_groups=[2,10]<=[20], to_apply=add
}

)",
/*replica_count=*/20,
},
// all-reduce with subgroups in mesh axes replica group list format
{
"AllReduceWithMeshAxesReplicaGroupList",
R"(HloModule CRS_Subgroups, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=4

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY AllReduceWithMeshAxesReplicaGroupList {
  input = f32[128,32]{0,1} parameter(0)
  ROOT all-reduce = f32[128,32]{0,1} all-reduce(input), replica_groups=mesh['axis_0'=2,'axis_1'=2] {'axis_1'}, to_apply=add
}

)",
/*replica_count=*/4,
},
// all-reduce with constrained layout
{
"AllReduceWithLayout",
R"(HloModule CRS, entry_computation_layout={(f32[8]{0})->f32[8]{0}}

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CRS {
  input = f32[8]{0} parameter(0)
  ROOT crs = f32[8]{0} all-reduce(input), replica_groups={}, constrain_layout=true, to_apply=add
}

)"
},
// all-reduce with channel-id
{
"AllReduceAllReduce",
R"(HloModule CRS, entry_computation_layout={(f32[8]{0})->f32[8]{0}}

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CRS {
  input = f32[8]{0} parameter(0)
  crs.1 = f32[8]{0} all-reduce(input), channel_id=1, replica_groups={{0}}, to_apply=add
  ROOT crs.0 = f32[8]{0} all-reduce(input), channel_id=1, replica_groups={{0}}, to_apply=add
}

)"
},
// all-reduce start and done
{
"AllReduceStartAndDone",
R"(HloModule CRS, entry_computation_layout={(f32[8]{0})->f32[8]{0}}

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CRS {
  input = f32[8]{0} parameter(0)
  crs = f32[8]{0} all-reduce-start(input), replica_groups={}, to_apply=add
  ROOT done = f32[8]{0} all-reduce-done(crs)
}

)"
},
// reduce-scatter
{
"ReduceScatter",
R"(HloModule RS, entry_computation_layout={(f32[8]{0})->f32[4]{0}}

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CRS {
  input = f32[8]{0} parameter(0)
  ROOT ars = f32[4]{0} reduce-scatter(input), replica_groups={{0,1}}, dimensions={0}, to_apply=add
}

)"
},
// all-gather
{
"AllGather",
R"(HloModule AllGather, entry_computation_layout={(f32[128,32]{0,1})->f32[128,128]{0,1}}

ENTRY AllGather {
  input = f32[128,32]{0,1} parameter(0)
  ROOT ag = f32[128,128]{0,1} all-gather(input), replica_groups={}, dimensions={1}
}

)"
},
// all-gather with constrained layout
{
"AllGatherWithLayout",
R"(HloModule AllGather, entry_computation_layout={(f32[128,32]{0,1})->f32[128,128]{0,1}}

ENTRY AllGather {
  input = f32[128,32]{0,1} parameter(0)
  ROOT ag = f32[128,128]{0,1} all-gather(input), replica_groups={}, constrain_layout=true, dimensions={1}
}

)"
},
// all-gather with subgroups
{
"AllGatherWithSubgroups",
R"(HloModule AllGatherWithSubgroups, entry_computation_layout={(f32[128,32]{0,1})->f32[128,64]{0,1}}, replica_count=4

ENTRY AllGatherWithSubgroups {
  input = f32[128,32]{0,1} parameter(0)
  ROOT ag = f32[128,64]{0,1} all-gather(input), replica_groups={{0,1},{2,3}}, dimensions={1}
}

)",
/*replica_count=*/4,
},
// all-gather with subgroups in iota list format.
{
"AllGatherWithSubgroupsIotaList",
R"(HloModule AllGatherWithSubgroupsIotaList, entry_computation_layout={(f32[128,32]{0,1})->f32[128,320]{0,1}}, replica_count=30

ENTRY AllGatherWithSubgroupsIotaList {
  input = f32[128,32]{0,1} parameter(0)
  ROOT ag = f32[128,320]{0,1} all-gather(input), replica_groups=[3,10]<=[6,5]T(1,0), dimensions={1}
}

)",
/*replica_count=*/30,
},
// all-to-all
{
"AllToAll",
R"(HloModule AllToAll, entry_computation_layout={(f32[128,32]{0,1})->(f32[128,32]{0,1})}

ENTRY AllToAll {
  input = f32[128,32]{0,1} parameter(0)
  ROOT a2a = (f32[128,32]{0,1}) all-to-all(input), replica_groups={}
}

)"
},
// all-to-all with subgroups
{
"AllToAllWithSubgroups",
R"(HloModule AllToAllWithSubgroups, entry_computation_layout={(f32[128,32]{0,1}, f32[128,32]{0,1})->(f32[128,32]{0,1}, f32[128,32]{0,1})}, replica_count=4

ENTRY AllToAllWithSubgroups {
  p0 = f32[128,32]{0,1} parameter(0)
  p1 = f32[128,32]{0,1} parameter(1)
  ROOT a2a = (f32[128,32]{0,1}, f32[128,32]{0,1}) all-to-all(p0, p1), replica_groups={{1,2},{3,0}}
}

)",
/*replica_count=*/4,
},
// all-to-all with subgroups in iota list format.
{
"AllToAllWithSubgroupsIotaList",
R"(HloModule AllToAllWithSubgroupsIotaList, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=32

ENTRY AllToAllWithSubgroupsIotaList {
  p0 = f32[128,32]{0,1} parameter(0)
  ROOT a2a = f32[128,32]{0,1} all-to-all(p0), replica_groups=[4,8]<=[4,8]T(1,0), dimensions={0}
}

)",
/*replica_count=*/40
},
// ragged-all-to-all
{
"RaggedAllToAllWithReplicaGroups",
R"(HloModule RaggedAllToAll, entry_computation_layout={(bf16[1024,256]{1,0}, bf16[1024,256]{1,0}, s32[8]{0}, s32[8]{0}, s32[8]{0}, /*index=5*/s32[8]{0})->bf16[1024,256]{1,0}}, replica_count=8

ENTRY AllToAll {
  input = bf16[1024,256]{1,0} parameter(0)
  output = bf16[1024,256]{1,0} parameter(1)
  input_offsets = s32[8]{0} parameter(2)
  send_sizes = s32[8]{0} parameter(3)
  output_offsets = s32[8]{0} parameter(4)
  recv_sizes = s32[8]{0} parameter(5)
  ROOT ra2a = bf16[1024,256]{1,0} ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7}}
}

)",
/*replica_count=*/8
},
// ragged-all-to-all
{
"RaggedAllToAllWithCollectiveDeviceList",
R"(HloModule RaggedAllToAll, entry_computation_layout={(bf16[1024,256]{1,0}, bf16[1024,256]{1,0}, s32[8]{0}, s32[8]{0}, s32[8]{0}, /*index=5*/s32[8]{0})->bf16[1024,256]{1,0}}, replica_count=8

ENTRY AllToAll {
  input = bf16[1024,256]{1,0} parameter(0)
  output = bf16[1024,256]{1,0} parameter(1)
  input_offsets = s32[8]{0} parameter(2)
  send_sizes = s32[8]{0} parameter(3)
  output_offsets = s32[8]{0} parameter(4)
  recv_sizes = s32[8]{0} parameter(5)
  ROOT ra2a = bf16[1024,256]{1,0} ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups=[2,4]<=[4,2]T(1,0)
}

)",
/*replica_count=*/8
},
// ragged-all-to-all
{
"RaggedAllToAll",
R"(HloModule RaggedAllToAll, entry_computation_layout={(bf16[1024,256]{1,0}, bf16[1024,256]{1,0}, s32[8]{0}, s32[8]{0}, s32[8]{0}, /*index=5*/s32[8]{0})->bf16[1024,256]{1,0}}, replica_count=8

ENTRY AllToAll {
  input = bf16[1024,256]{1,0} parameter(0)
  output = bf16[1024,256]{1,0} parameter(1)
  input_offsets = s32[8]{0} parameter(2)
  send_sizes = s32[8]{0} parameter(3)
  output_offsets = s32[8]{0} parameter(4)
  recv_sizes = s32[8]{0} parameter(5)
  ROOT ra2a = bf16[1024,256]{1,0} ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={}
}

)"
},
// collective-broadcast
{
"CollectiveBroadcast",
R"(HloModule CollectiveBroadcast, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=4

ENTRY CollectiveBroadcast {
  input = f32[128,32]{0,1} parameter(0)
  ROOT cb = f32[128,32]{0,1} collective-broadcast(input), replica_groups={{1,0},{2,3}}, has_dynamic_root=false
}

)",
/*replica_count=*/4,
},
// collective-broadcast with dynamic root
{
"CollectiveBroadcastDynamicRoot",
R"(HloModule CollectiveBroadcast, entry_computation_layout={(f32[128,32]{0,1}, f32[1]{0})->f32[128,32]{0,1}}, replica_count=4

ENTRY CollectiveBroadcast {
  input = f32[128,32]{0,1} parameter(0)
  root = f32[1]{0} parameter(1)
  ROOT cb = f32[128,32]{0,1} collective-broadcast(input, root), replica_groups={{1,0},{2,3}}, has_dynamic_root=true
}

)",
/*replica_count=*/4,
},
// collective-reduce
{
"CollectiveReduce",
R"(HloModule CR, entry_computation_layout={(f32[8]{0})->f32[8]{0}}, replica_count=4

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CR {
  input = f32[8]{0} parameter(0)
  ROOT cr = f32[8]{0} collective-reduce(input), replica_groups={{0,1},{2,3}}, has_dynamic_root=false, to_apply=add
}

)",
/*replica_count=*/4,
},
// collective-reduce with channel_id and use_global_device_ids
{
"CollectiveReduceWithChannelId",
R"(HloModule CR, entry_computation_layout={(f32[8]{0})->f32[8]{0}}, replica_count=2

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CR {
  input = f32[8]{0} parameter(0)
  ROOT cr = f32[8]{0} collective-reduce(input), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, has_dynamic_root=false, to_apply=add
}

)",
/*replica_count=*/2,
},
// collective-reduce with has_dynamic_root (single data operand)
{
"CollectiveReduceDynamicRoot",
R"(HloModule CR, entry_computation_layout={(f32[8]{0}, s32[1]{0})->f32[8]{0}}, replica_count=4

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY CR {
  input = f32[8]{0} parameter(0)
  root = s32[1]{0} parameter(1)
  ROOT cr = f32[8]{0} collective-reduce(input, root), replica_groups={{0,1},{2,3}}, has_dynamic_root=true, to_apply=add
}

)",
/*replica_count=*/4,
},
// collective-permute
{
"CollectivePermute",
R"(HloModule CollectivePermute, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=4

ENTRY CollectivePermute {
  input = f32[128,32]{0,1} parameter(0)
  ROOT root = f32[128,32]{0,1} collective-permute(input), source_target_pairs={{0,1},{1,2},{2,3}}
}

)",
/*replica_count=*/4
},
// combined collective-permute
{
"CombinedCollectivePermute",
R"(HloModule CombinedCollectivePermute, entry_computation_layout={(f32[128,32]{0,1}, f32[128,32]{0,1})->(f32[128,32]{0,1}, f32[128,32]{0,1})}, replica_count=4

ENTRY CollectivePermute {
  input.0 = f32[128,32]{0,1} parameter(0)
  input.1 = f32[128,32]{0,1} parameter(1)
  ROOT root = (f32[128,32]{0,1}, f32[128,32]{0,1}) collective-permute(input.0, input.1), source_target_pairs={{0,1},{1,2},{2,3}}
}

)",
/*replica_count=*/4
},
// collective-permute with in-place updates
{
"CollectivePermuteInPlaceUpdate",
R"(HloModule CollectivePermuteInPlaceUpdate, entry_computation_layout={(f32[128,32]{0,1})->f32[128,128]{0,1}}, replica_count=4

ENTRY CollectivePermuteInPlaceUpdate {
  input = f32[128,32]{0,1} parameter(0)
  constant = f32[] constant(1)
  output = f32[128,128]{0,1} broadcast(constant), dimensions={}
  constant.1 = s32[] constant(0)
  tuple.1 = (s32[], s32[]) tuple(constant.1, constant.1)
  constant.2 = s32[] constant(64)
  tuple.2 = (s32[], s32[]) tuple(constant.1, constant.2)
  ROOT root = f32[128,128]{0,1} collective-permute(input, output, tuple.1, tuple.2), source_target_pairs={{0,1},{1,2},{2,3}}, slice_sizes={{128,32}}
}

)",
/*replica_count=*/4
},
// collective-permute with in-place updates 3-dimensional
{
"CollectivePermuteInPlaceUpdate3D",
R"(HloModule CollectivePermuteInPlaceUpdate3D, entry_computation_layout={(f32[128,128,32]{0,1,2})->f32[128,128,128]{0,1,2}}, replica_count=4

ENTRY CollectivePermuteInPlaceUpdate {
  input = f32[128,128,32]{0,1,2} parameter(0)
  constant = f32[] constant(1)
  output = f32[128,128,128]{0,1,2} broadcast(constant), dimensions={}
  constant.1 = s32[] constant(0)
  tuple.1 = (s32[], s32[], s32[]) tuple(constant.1, constant.1, constant.1)
  constant.2 = s32[] constant(64)
  tuple.2 = (s32[], s32[], s32[]) tuple(constant.1, constant.1, constant.2)
  ROOT root = f32[128,128,128]{0,1,2} collective-permute(input, output, tuple.1, tuple.2), source_target_pairs={{0,1},{1,2},{2,3}}, slice_sizes={{128,128,32}}
}

)",
/*replica_count=*/4
},
// collective-permute with in-place updates with multiple targets per source
{
"CollectivePermuteInPlaceUpdateMultipleReadWrite",
R"(HloModule CollectivePermuteInPlaceUpdateMultipleReadWrite, entry_computation_layout={(f32[8,8,128]{2,1,0})->f32[8,8,128]{2,1,0}}, replica_count=4

ENTRY CollectivePermuteInPlaceUpdate {
  constant.3 = s32[] constant(2)
  constant.1 = s32[] constant(0)
  output_offset.3 = (s32[], s32[], s32[]) tuple(constant.3, constant.1, constant.1)
  constant.4 = s32[] constant(3)
  output_offset.4 = (s32[], s32[], s32[]) tuple(constant.4, constant.1, constant.1)
  input = f32[8,8,128]{2,1,0} parameter(0)
  constant = f32[] constant(1)
  output = f32[8,8,128]{2,1,0} broadcast(constant), dimensions={}
  input_offset.1 = (s32[], s32[], s32[]) tuple(constant.1, constant.1, constant.1)
  constant.2 = s32[] constant(1)
  input_offset.2 = (s32[], s32[], s32[]) tuple(constant.2, constant.1, constant.1)
  input_offset = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(input_offset.1, input_offset.2)
  output_offset = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(input_offset.1, input_offset.2)
  ROOT root = f32[8,8,128]{2,1,0} collective-permute(input, output, input_offset, output_offset), source_target_pairs={{0,1},{1,2},{2,3},{0,3},{2,1},{3,2}}, slice_sizes={{1,8,128},{1,8,128}}
}

)",
/*replica_count=*/4
},
{
"CollectivePermuteInPlaceUpdateTupleMultipleReadWrite",
R"(HloModule hlo_runner_test_0.1, entry_computation_layout={()->(u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)})}, replica_count=4

ENTRY hlo_runner_test_0.1 {
  replica_id = u32[] replica-id()
  broadcast.0 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(replica_id), dimensions={}
  tuple.input = (u32[2,8,128]{2,1,0:T(2,128)}, u32[2,8,128]{2,1,0:T(2,128)}) tuple(broadcast.0, broadcast.0)
  constant.1 = u32[] constant(1000)
  broadcast.1 = u32[2,8,128]{2,1,0:T(2,128)} broadcast(constant.1), dimensions={}
  broadcast.2 = u32[4,8,128]{2,1,0:T(2,128)} broadcast(constant.1), dimensions={}
  tuple.output = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) tuple(broadcast.1, broadcast.2)
  constant.2 = s32[] constant(0)
  tuple.2 = (s32[], s32[], s32[]) tuple(constant.2, constant.2, constant.2)
  constant.3 = s32[] constant(1)
  tuple.3 = (s32[], s32[], s32[]) tuple(constant.3, constant.2, constant.2)
  tuple.4 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2, tuple.3)
  tuple.7 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2, tuple.2)
  tuple.8 = (((s32[], s32[], s32[]), (s32[], s32[], s32[])), ((s32[], s32[], s32[]), (s32[], s32[], s32[]))) tuple(tuple.4, tuple.7)
  constant.4 = s32[] constant(2)
  tuple.5 = (s32[], s32[], s32[]) tuple(constant.4, constant.2, constant.2)
  tuple.6 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2, tuple.5)
  tuple.9 = (((s32[], s32[], s32[]), (s32[], s32[], s32[])), ((s32[], s32[], s32[]), (s32[], s32[], s32[]))) tuple(tuple.4, tuple.6)
  ROOT collective-permute.53 = (u32[2,8,128]{2,1,0:T(2,128)}, u32[4,8,128]{2,1,0:T(2,128)}) collective-permute(tuple.input, tuple.output, tuple.8, tuple.9), source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}}, slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
}

)",
/*replica_count=*/4
},

// collective-permute tuple with in-place updates
{
"CollectivePermuteTupleInPlaceUpdate",
R"(HloModule CollectivePermuteTupleInPlaceUpdate, entry_computation_layout={(f32[128,32]{0,1})->(f32[128,128]{0,1}, f32[128,128]{0,1})}, replica_count=4

ENTRY CollectivePermuteInPlaceUpdate {
  input = f32[128,32]{0,1} parameter(0)
  tuple.input = (f32[128,32]{0,1}, f32[128,32]{0,1}) tuple(input, input)
  constant = f32[] constant(1)
  output = f32[128,128]{0,1} broadcast(constant), dimensions={}
  tuple.output = (f32[128,128]{0,1}, f32[128,128]{0,1}) tuple(output, output)
  constant.1 = s32[] constant(0)
  tuple.1 = (s32[], s32[]) tuple(constant.1, constant.1)
  constant.2 = s32[] constant(64)
  tuple.2 = (s32[], s32[]) tuple(constant.2, constant.1)
  tuple.3 = ((s32[], s32[]), (s32[], s32[])) tuple(tuple.1, tuple.2)
  tuple.4 = (s32[], s32[]) tuple(constant.1, constant.1)
  tuple.5 = (s32[], s32[]) tuple(constant.2, constant.2)
  tuple.6 = ((s32[], s32[]), (s32[], s32[])) tuple(tuple.4, tuple.5)
  ROOT root = (f32[128,128]{0,1}, f32[128,128]{0,1}) collective-permute(tuple.input, tuple.output, tuple.3, tuple.6), source_target_pairs={{0,1},{1,2},{2,3}}, slice_sizes={{64,32},{64,32}}
}

)",
/*replica_count=*/4
},
// collective-permute-start and -done with inplace update
{
"CollectivePermuteStartAndDone",
R"(HloModule CollectivePermuteStartAndDone, entry_computation_layout={(f32[128,32]{0,1})->f32[128,32]{0,1}}, replica_count=4

ENTRY CollectivePermuteStartAndDone {
  input = f32[128,32]{0,1} parameter(0)
  collective-permute-start.1 = (f32[128,32]{0,1}, f32[128,32]{0,1}, u32[], u32[]) collective-permute-start(input), source_target_pairs={{0,1},{1,2},{2,3}}
  ROOT collective-permute-done.1 = f32[128,32]{0,1} collective-permute-done(collective-permute-start.1)
}

)",
/*replica_count=*/4
},
// combined collective-permute-start and -done
{
"CombinedCollectivePermuteStartAndDone",
R"(HloModule CombinedCollectivePermuteStartAndDone, entry_computation_layout={(f32[128,32]{0,1}, f32[128,32]{0,1})->(f32[128,32]{0,1}, f32[128,32]{0,1})}, replica_count=4

ENTRY CombinedCollectivePermuteStartAndDone {
  input.0 = f32[128,32]{0,1} parameter(0)
  input.1 = f32[128,32]{0,1} parameter(1)
  collective-permute-start.1 = ((f32[128,32]{0,1}, f32[128,32]{0,1}), (f32[128,32]{0,1}, f32[128,32]{0,1})) collective-permute-start(input.0, input.1), source_target_pairs={{0,1},{1,2},{2,3}}
  ROOT collective-permute-done.1 = (f32[128,32]{0,1}, f32[128,32]{0,1}) collective-permute-done(collective-permute-start.1)
}

)",
/*replica_count=*/4
},
// collective-permute-start and -done
{
"CollectivePermuteStartAndDoneInplaceUpdate",
R"(HloModule CollectivePermuteStartAndDoneInplaceUpdate, entry_computation_layout={(f32[128,32]{0,1})->f32[128,128]{0,1}}, replica_count=4

ENTRY CollectivePermuteStartAndDoneInplaceUpdate {
  input = f32[128,32]{0,1} parameter(0)
  constant = f32[] constant(1)
  output = f32[128,128]{0,1} broadcast(constant), dimensions={}
  constant.1 = s32[] constant(0)
  tuple.1 = (s32[], s32[]) tuple(constant.1, constant.1)
  constant.2 = s32[] constant(64)
  tuple.2 = (s32[], s32[]) tuple(constant.1, constant.2)
  collective-permute-start.1 = (f32[128,32]{0,1}, f32[128,128]{0,1}, u32[], u32[]) collective-permute-start(input, output, tuple.1, tuple.2), source_target_pairs={{0,1},{1,2},{2,3}}, slice_sizes={{64,32}}
  ROOT collective-permute-done.1 = f32[128,128]{0,1} collective-permute-done(collective-permute-start.1)
}

)",
/*replica_count=*/4
},
// replica-id
{
"ReplicaId",
R"(HloModule replica-id, entry_computation_layout={()->u32[]}

ENTRY Replica-id {
  ROOT replica-id = u32[] replica-id()
}

)"
},
// partition-id
{
"PartitionId",
R"(HloModule partition-id, entry_computation_layout={()->u32[]}

ENTRY PartitionId {
  ROOT id = u32[] partition-id()
}

)"
},
// Iota
{
"Iota",
R"(HloModule iota, entry_computation_layout={()->f32[100]{0}}

ENTRY Iota {
  ROOT iota = f32[100]{0} iota(), iota_dimension=0
}

)"
},
// custom-call with window, dim_labels and feature_group_count
{
"CustomCallWithWindowAndDimLabelsAndFeatureGroupCount",
R"(HloModule CustomCallWithWindowAndDimLabelsAndFeatureGroupCount, entry_computation_layout={()->f32[100]{0}}

ENTRY Computation {
  ROOT r = f32[100]{0} custom-call(), window={size=2x2}, dim_labels=b01f_01io->b01f, feature_group_count=2, custom_call_target="target"
}

)"
    },
// custom-call with unknown dim labels.
{
"CustomCallWithUnknownDimLabels",
R"(HloModule CustomCallWithUnknownDimLabels, entry_computation_layout={()->f32[100]{0}}

ENTRY Computation {
  ROOT r = f32[100]{0} custom-call(), window={size=2x2}, dim_labels=?b01f_0?1io->b01?f, custom_call_target="target"
}

)"
    },
// is_scheduled=true attribute
{
"ScheduledModule",
R"(HloModule scheduled_module, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, s32[1024]{0})->(f32[1024]{0}, s32[1024]{0})}

compare {
  p.1.lhs = s32[] parameter(2)
  p.1.rhs = s32[] parameter(3)
  p.0.lhs = f32[] parameter(0)
  p.0.rhs = f32[] parameter(1)
  ROOT lhs = pred[] compare(p.0.lhs, p.0.rhs), direction=LT
}

ENTRY Sort {
  keys = f32[1024]{0} parameter(0)
  values = s32[1024]{0} parameter(1)
  ROOT sorted = (f32[1024]{0}, s32[1024]{0}) sort(keys, values), dimensions={0}, to_apply=compare
}

)"
    },
// AfterAll with multiple operands
{
"AfterAllWithMultipleOperands",
R"(HloModule AfterAllWithMultipleOperands, entry_computation_layout={(f32[])->token[]}

ENTRY AfterAllWithMultipleOperands {
  p0 = f32[] parameter(0)
  token0 = token[] after-all()
  token1 = token[] after-all()
  ROOT after-all = token[] after-all(p0, token0, token1)
}

)"
},
// AddDependency
// A dependency chain is created from 'neg' to 'exp' using tokens.
{
"AddDependency",
R"(HloModule AddDependency, entry_computation_layout={(f32[])->f32[]}

ENTRY AddDependency {
  p = f32[] parameter(0)
  neg = f32[] negate(p)
  token0 = token[] after-all(neg)
  p_after_token = f32[] add-dependency(p, token0)
  exp = f32[] exponential(p_after_token)
  ROOT sum = f32[] add(neg, exp)
}

)"
},
// A module containing constants equal to the min/max values of various data
// types.
{
"MinMaxValues",
R"(HloModule MinMaxValues, entry_computation_layout={()->c128[2]{0}}

ENTRY MinMaxValues {
  x.s4 = s4[2]{0} constant({-8, 7})
  x.s8 = s8[2]{0} constant({-128, 127})
  x.s16 = s16[2]{0} constant({-32768, 32767})
  x.s32 = s32[2]{0} constant({-2147483648, 2147483647})
  x.u4 = u4[2]{0} constant({0, 15})
  x.u8 = u8[2]{0} constant({0, 255})
  x.u16 = u16[2]{0} constant({0, 65535})
  x.u32 = u32[2]{0} constant({0, 4294967295})
  x.f16 = f16[2]{0} constant({-65504, 65504})
  x.bf16 = bf16[2]{0} constant({-3.39e+38, 3.39e+38})
  x.f32 = f32[2]{0} constant({-3.40282e+38, 3.40282e+38})
  x.f64 = f64[2]{0} constant({-1.79769e+308, 1.79769e+308})
  x.c64 = c64[2]{0} constant({(-3.40282e+38, 3.40282e+38), (3.40282e+38, -3.40282e+38)})
  ROOT c.c128 = c128[2]{0} constant({(-1.79769e+308, 1.79769e+308), (1.79769e+308, -1.79769e+308)})
}

)"
},

// Bitcast-convert usage
{
"BitcastConvert",
R"(HloModule BitcastConvert, entry_computation_layout={(f32[100]{0})->u32[100]{0}}

ENTRY BitcastConvertUsage {
  p = f32[100]{0} parameter(0)
  ROOT out = u32[100]{0} bitcast-convert(p)
}

)"
},

// Scan
{
"Scan",
R"(HloModule scan_module, entry_computation_layout={(f32[4]{0})->(f32[4]{0}, f32[])}

add_F32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT t = (f32[], f32[]) tuple(add, add)
}

ENTRY Scan {
  input = f32[4]{0} parameter(0)
  init = f32[] constant(0)
  ROOT scan = (f32[4]{0}, f32[]) scan(input, init), dimensions={0}, num_carries=1, is_reverse=true, is_associative=true, to_apply=add_F32
}

)"
},
});
  // clang-format on
}

[[clang::optnone]]
std::vector<NonRoundtripTestData> CreateNonRoundtripTestCases() {
  // clang-format off
return std::vector<NonRoundtripTestData>({
{
"SimpleNesting",
R"(HloModule test

ENTRY test {
    ROOT root = add(f32[10] parameter(0), multiply(f32[10] parameter(1), f32[10] parameter(2)))
})",
R"(HloModule test, entry_computation_layout={(f32[10]{0}, f32[10]{0}, f32[10]{0})->f32[10]{0}}

ENTRY test {
  parameter.anon = f32[10]{0} parameter(0)
  parameter.anon.1 = f32[10]{0} parameter(1)
  parameter.anon.2 = f32[10]{0} parameter(2)
  multiply.anon = f32[10]{0} multiply(parameter.anon.1, parameter.anon.2)
  ROOT root = f32[10]{0} add(parameter.anon, multiply.anon)
})"
},

{
"AmbiguousNames",
R"(HloModule test
ENTRY test {
  add = add(f32[10] parameter(0), f32[10] parameter(1))
  ROOT add2 = add(add, add(add, add))
})",
R"(HloModule test, entry_computation_layout={(f32[10]{0}, f32[10]{0})->f32[10]{0}}

ENTRY test {
  parameter.anon = f32[10]{0} parameter(0)
  parameter.anon.1 = f32[10]{0} parameter(1)
  add = f32[10]{0} add(parameter.anon, parameter.anon.1)
  add.anon = f32[10]{0} add(add, add)
  ROOT add2 = f32[10]{0} add(add, add.anon)
})"
},

{
"TupleShapeInsideAnonymousInstr",
R"(HloModule test

ENTRY test {
  ROOT root = get-tuple-element(
    (f32[10], f16[10]) tuple(f32[10] parameter(0), f16[10] parameter(1))
  ), index=0
})",
R"(HloModule test, entry_computation_layout={(f32[10]{0}, f16[10]{0})->f32[10]{0}}

ENTRY test {
  parameter.anon = f32[10]{0} parameter(0)
  parameter.anon.1 = f16[10]{0} parameter(1)
  tuple.anon = (f32[10]{0}, f16[10]{0}) tuple(parameter.anon, parameter.anon.1)
  ROOT root = f32[10]{0} get-tuple-element(tuple.anon), index=0
})"
},

{
"MixAnonAndNonAnonOperands",
R"(HloModule test

ENTRY test {
  add = add(f32[10] parameter(0), f32[10] parameter(1))
  ROOT root = tuple(add, add(add, add), add)
})",
R"(HloModule test, entry_computation_layout={(f32[10]{0}, f32[10]{0})->(f32[10]{0}, f32[10]{0}, f32[10]{0})}

ENTRY test {
  parameter.anon = f32[10]{0} parameter(0)
  parameter.anon.1 = f32[10]{0} parameter(1)
  add = f32[10]{0} add(parameter.anon, parameter.anon.1)
  add.anon = f32[10]{0} add(add, add)
  ROOT root = (f32[10]{0}, f32[10]{0}, f32[10]{0}) tuple(add, add.anon, add)
})"
},

{
"BroadcastOfScalarDoesntNeedDimensionsAttr",
R"(HloModule test

ENTRY test {
  ROOT root = sqrt(f32[10,10] broadcast(f32[] parameter(0)))
})",
R"(HloModule test, entry_computation_layout={(f32[])->f32[10,10]{1,0}}

ENTRY test {
  parameter.anon = f32[] parameter(0)
  broadcast.anon = f32[10,10]{1,0} broadcast(parameter.anon), dimensions={}
  ROOT root = f32[10,10]{1,0} sqrt(broadcast.anon)
})"
},

{
"CompactGte",
R"(HloModule test

ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  ROOT root = f32[10] add(f32[10] %p0#0, f32[10] %p0#0)
})",
R"(HloModule test, entry_computation_layout={((f32[10]{0}, f16[10]{0}))->f32[10]{0}}

ENTRY test {
  p0 = (f32[10]{0}, f16[10]{0}) parameter(0)
  p0_0 = f32[10]{0} get-tuple-element(p0), index=0
  ROOT root = f32[10]{0} add(p0_0, p0_0)
})"
},

{
"NestedCompactGte",
R"(HloModule test

ENTRY test {
  p0 = (f32[10], (f32[20], f32[30])) parameter(0)
  ROOT root = f32[20] add(f32[20] %p0#1#0, f32[20] %p0#1#0)
})",
R"(HloModule test, entry_computation_layout={((f32[10]{0}, (f32[20]{0}, f32[30]{0})))->f32[20]{0}}

ENTRY test {
  p0 = (f32[10]{0}, (f32[20]{0}, f32[30]{0})) parameter(0)
  p0_1 = (f32[20]{0}, f32[30]{0}) get-tuple-element(p0), index=1
  p0_1_0 = f32[20]{0} get-tuple-element(p0_1), index=0
  ROOT root = f32[20]{0} add(p0_1_0, p0_1_0)
})"
},

{
"CompactGteMultipleUses",
R"(HloModule test

ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  gte_use1 = f32[10] negate(f32[10] %p0#0)
  gte_use2 = f32[10] log(f32[10] %p0#0)
  ROOT root = f32[10] add(gte_use1, gte_use2)
})",
R"(HloModule test, entry_computation_layout={((f32[10]{0}, f16[10]{0}))->f32[10]{0}}

ENTRY test {
  p0 = (f32[10]{0}, f16[10]{0}) parameter(0)
  p0_0 = f32[10]{0} get-tuple-element(p0), index=0
  gte_use1 = f32[10]{0} negate(p0_0)
  gte_use2 = f32[10]{0} log(p0_0)
  ROOT root = f32[10]{0} add(gte_use1, gte_use2)
})"
},

{
"CompactGteNameCollision",
R"(HloModule test

ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  p0_0 = f32[10] parameter(1)
  ROOT root = f32[10] add(f32[10] %p0#0, f32[10] %p0_0)
})",
R"(HloModule test, entry_computation_layout={((f32[10]{0}, f16[10]{0}), f32[10]{0})->f32[10]{0}}

ENTRY test {
  p0 = (f32[10]{0}, f16[10]{0}) parameter(0)
  p0_0.1 = f32[10]{0} get-tuple-element(p0), index=0
  p0_0 = f32[10]{0} parameter(1)
  ROOT root = f32[10]{0} add(p0_0.1, p0_0)
})"
},

{
"CompactGteMixedNesting",
R"(HloModule test

ENTRY test {
  p0 = (f32[10], (f32[20], f32[30])) parameter(0)
  ROOT root = ((f32[20], f32[30]), f32[20]) tuple((f32[20], f32[30]) %p0#1, f32[20] %p0#1#0)
})",
R"(HloModule test, entry_computation_layout={((f32[10]{0}, (f32[20]{0}, f32[30]{0})))->((f32[20]{0}, f32[30]{0}), f32[20]{0})}

ENTRY test {
  p0 = (f32[10]{0}, (f32[20]{0}, f32[30]{0})) parameter(0)
  p0_1 = (f32[20]{0}, f32[30]{0}) get-tuple-element(p0), index=1
  p0_1_0 = f32[20]{0} get-tuple-element(p0_1), index=0
  ROOT root = ((f32[20]{0}, f32[30]{0}), f32[20]{0}) tuple(p0_1, p0_1_0)
})"
},

{
"CompactGteOnTuple",
R"(HloModule test

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f16[10] parameter(1)
  t = (f32[10], f16[10]) tuple(p0, p1)
  ROOT root = f32[10] negate(f32[10] %t#0)
})",
R"(HloModule test, entry_computation_layout={(f32[10]{0}, f16[10]{0})->f32[10]{0}}

ENTRY test {
  p0 = f32[10]{0} parameter(0)
  p1 = f16[10]{0} parameter(1)
  t = (f32[10]{0}, f16[10]{0}) tuple(p0, p1)
  t_0 = f32[10]{0} get-tuple-element(t), index=0
  ROOT root = f32[10]{0} negate(t_0)
})"
},
});
  // clang-format on
}

absl::StatusOr<std::unique_ptr<HloModule>> ParseAndReturnVerifiedModule(
    absl::string_view name, absl::string_view hlo_text,
    const HloModuleConfig& config) {
  auto verified_module = std::make_unique<VerifiedHloModule>(
      std::string(name), config,
      /*verifier_layout_sensitive=*/false,
      /*allow_mixed_precision_in_hlo_verifier=*/true,
      ShapeUtil::ByteSizeOfElements);
  ABSL_RETURN_IF_ERROR(verified_module->ParseHloStringAndVerifyModule(hlo_text));
  return verified_module;
}

// The test class for those tests defined above which round-trip through the
// parser and ToString is templatized on two bool parameters:
//
//  short_form : used for the "short" test cases which use the ShortParsable
//    output form.
//  proto_round_trip : whether the module should also be round-tripped through
//    HloProto form. This provides much better coverage for the proto
//    serialization/deserialization.
//
// The proto_round_trip=true case also technically covers the Parser->ToString
// roundtrip as well, but separating out the Parser->ToString roundtrip as its
// own test provides better isolation and could conceivably catch weirdo bugs
// which are hidden by interaction between the textual and proto roundtripping.
template <bool short_form, bool proto_round_trip>
class HloParameterizedParserTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<TestData> {
 protected:
  absl::StatusOr<std::unique_ptr<HloModule>> ParseAndReturnVerifiedModule(
      absl::string_view hlo_text) {
    HloModuleConfig config;
    config.set_replica_count(GetParam().replica_count);
    return xla::ParseAndReturnVerifiedModule(
        ::testing::UnitTest::GetInstance()->current_test_info()->name(),
        hlo_text, config);
  }

  // Expects "ToString(ParseHloModule(ToString(ParseHloModule(std::string)))) ==
  // string", that is, parses the string, asserts that it succeeded, stringifies
  // the parsed module, parses this string to ensure that the default ToString()
  // version is parsable, then stringifies the newly parsed module with
  // appropriate options for original tests, and checks that it equals the
  // original string.
  void ExpectEqual() {
    VLOG(3) << "Running HloParameterizedParserTest with short_form = "
            << short_form << ", proto_round_trip = " << proto_round_trip;
    const std::string& original = GetParam().module_string;
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
    ASSERT_OK_AND_ASSIGN(
        module, ParseAndReturnVerifiedModule(module->ToString(
                    HloPrintOptions().set_print_large_constants(true))));

    if (proto_round_trip) {
      ASSERT_OK_AND_ASSIGN(module, HloModule::CreateFromProto(
                                       module->ToProto(), module->config()));
    }
    if (short_form) {
      EXPECT_EQ(original, module->ToString(HloPrintOptions::ShortParsable()));
    } else {
      EXPECT_EQ(original,
                module->ToString(HloPrintOptions()
                                     .set_print_operand_shape(true)
                                     .set_print_large_constants(true)));
    }
    for (HloComputation* computation : module->computations()) {
      for (HloInstruction* instr : computation->instructions()) {
        if (instr->opcode() == HloOpcode::kWhile) {
          EXPECT_EQ(instr->while_body()->GetUniqueCaller(HloOpcode::kWhile),
                    instr);
        }
      }
    }
  }
};

// These using shenanigans are required because the TEST_P macro doesn't like
// template instantiations which contain commas.
using HloParserTestLong = HloParameterizedParserTest<false, false>;
using HloParserTestLongProto = HloParameterizedParserTest<false, true>;
using HloParserTestShort = HloParameterizedParserTest<true, false>;
using HloParserTestShortProto = HloParameterizedParserTest<true, true>;

TEST_P(HloParserTestLong, Run) { ExpectEqual(); }
TEST_P(HloParserTestLongProto, Run) { ExpectEqual(); }
TEST_P(HloParserTestShort, Run) { ExpectEqual(); }
TEST_P(HloParserTestShortProto, Run) { ExpectEqual(); }

INSTANTIATE_TEST_SUITE_P(HloParserTestSuccessInstantiation, HloParserTestLong,
                         ::testing::ValuesIn(CreateTestCases()),
                         TestDataToString);
INSTANTIATE_TEST_SUITE_P(HloParserTestSuccessInstantiation,
                         HloParserTestLongProto,
                         ::testing::ValuesIn(CreateTestCases()),
                         TestDataToString);
INSTANTIATE_TEST_SUITE_P(HloParserTestSuccessInstantiation, HloParserTestShort,
                         ::testing::ValuesIn(CreateShortTestCases()),
                         TestDataToString);
INSTANTIATE_TEST_SUITE_P(HloParserTestSuccessInstantiation,
                         HloParserTestShortProto,
                         ::testing::ValuesIn(CreateShortTestCases()),
                         TestDataToString);

class HloNonRoundtripParserTest
    : public ::testing::TestWithParam<NonRoundtripTestData> {};
TEST_P(HloNonRoundtripParserTest, Run) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(GetParam().test_name,
                                                GetParam().input_module_string,
                                                HloModuleConfig()));
  EXPECT_EQ(absl::StripAsciiWhitespace(GetParam().output_module_string),
            absl::StripAsciiWhitespace(
                module->ToString(HloPrintOptions::ShortParsable())));
}

INSTANTIATE_TEST_SUITE_P(HloParserTestSuccessInstantiation,
                         HloNonRoundtripParserTest,
                         ::testing::ValuesIn(CreateNonRoundtripTestCases()),
                         NonRoundtripTestDataToString);

class HloParserTest : public ::testing::Test {
 protected:
  static void ExpectHasSubstr(string_view s, string_view expected) {
    EXPECT_TRUE(absl::StrContains(s, expected))
        << "'" << s << "' does not contain '" << expected << "'";
  }
  absl::StatusOr<std::unique_ptr<HloModule>> ParseAndReturnVerifiedModule(
      absl::string_view hlo_text) {
    return xla::ParseAndReturnVerifiedModule(
        ::testing::UnitTest::GetInstance()->current_test_info()->name(),
        hlo_text, HloModuleConfig());
  }
};

TEST_F(HloParserTest, Empty) {
  const std::string original = "";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, Garbage) {
  const std::string original =
      "HloModule thi$ str1ng makes# N0 sen$e @all!*&^%$";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, WrongOpcode) {
  const std::string original = R"(HloModule wrong_opcode:

ENTRY %blabla (x: f32[], y: f32[]) -> f32[] {
  %x = f32[]{} parameter(0)
  %y = f32[]{} parameter(1)
  %le = pred[]{} le(f32[]{} %x, f32[]{} %y)
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, InvalidDebugLogMode) {
  const std::string original =
      R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}},
debug_attributes={
  {"constant"}:({log_mode=invalid_mode})
}

ENTRY %e () -> s32[1,3] {
  ROOT %c = s32[1,3]{1,0} constant({ { 0, 1, 2 } }), origin={{"constant"}}
}
)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_TRUE(absl::StrContains(result.status().message(),
                                "Invalid debug_log_mode value: invalid_mode"));
}

TEST_F(HloParserTest, MetadataWithCholesky) {
  const std::string original = R"(HloModule metadata_with_cholesky
ENTRY %blabla (a: f32[1,291,291]) -> f32[1,291,291] {
  %a = f32[1,291,291] parameter(0)
  %out = f32[1,291,291] cholesky(f32[1,291,291] %a), lower=true, metadata={op_type="Cholesky" op_name="Cholesky" profile_type={1}}
}
)";
  auto result = ParseAndReturnVerifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
  EXPECT_EQ("Cholesky", result.value()
                            ->entry_computation()
                            ->root_instruction()
                            ->metadata()
                            .op_name());
  EXPECT_EQ("Cholesky", result.value()
                            ->entry_computation()
                            ->root_instruction()
                            ->metadata()
                            .op_type());
  EXPECT_EQ(WINDOW, *result.value()
                         ->entry_computation()
                         ->root_instruction()
                         ->metadata()
                         .profile_type()
                         .begin());
}

TEST_F(HloParserTest, WrongShape) {
  const std::string original = R"(HloModule wrong_opcode:

ENTRY %blabla (x: g32[]) -> g32[] {
  %x = g32[]{} parameter(0)
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, WrongOperandsSize) {
  const std::string original = R"(HloModule wrong_opcode:

ENTRY %blabla (x: f32[]) -> pred[] {
  %x = f32[]{} parameter(0)
  %eq = pred[]{} compare(f32[]{} %x), direction=EQ
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, OperandNotFound) {
  const std::string original = R"(HloModule operand_not_found:
ENTRY %blabla (x: f32[]) -> pred[] {
  %x = f32[]{} parameter(0)
  %eq = pred[]{} compare(f32[]{} %x, f32[]{} %y), direction=EQ
}
)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, CompactGteNonTuple) {
  const std::string original = R"(HloModule test
ENTRY test {
  p0 = f32[10] parameter(0)
  ROOT root = f32[10] add(f32[10] %p0#0, f32[10] %p0#0)
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("GTE operand must be tuple"));
}

TEST_F(HloParserTest, CompactGteIndexOutOfBounds) {
  const std::string original = R"(HloModule test
ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  ROOT root = f32[10] add(f32[10] %p0#2, f32[10] %p0#2)
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("GTE index 2 out of bounds"));
}

TEST_F(HloParserTest, CompactGteInvalidIndex) {
  const std::string original = R"(HloModule test
ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  ROOT root = f32[10] add(f32[10] %p0#a, f32[10] %p0#a)
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("expects integer"));
}

TEST_F(HloParserTest, CompactGteNegativeIndex) {
  const std::string original = R"(HloModule test
ENTRY test {
  p0 = (f32[10], f16[10]) parameter(0)
  ROOT root = f32[10] add(f32[10] %p0#-1, f32[10] %p0#-1)
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("GTE index -1 out of bounds"));
}

TEST_F(HloParserTest, MeshReplicaGroupInvalidAxisName) {
  const std::string original = R"(HloModule m

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT a = f32[] add(lhs, rhs)
}

ENTRY e {
  p = f32[128,32] parameter(0)
  ROOT ar = f32[128,32] all-reduce(p), replica_groups=mesh['axis_0'=2,'axis_1'=2] {'bogus'}, to_apply=add
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("is not a valid axis name or index"));
}

TEST_F(HloParserTest, MeshReplicaGroupAxisIndexOutOfBounds) {
  const std::string original = R"(HloModule m

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT a = f32[] add(lhs, rhs)
}

ENTRY e {
  p = f32[128,32] parameter(0)
  ROOT ar = f32[128,32] all-reduce(p), replica_groups=mesh['axis_0'=2,'axis_1'=2] {'5'}, to_apply=add
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("out of bounds for mesh"));
}

TEST_F(HloParserTest, MeshReplicaGroupDeviceIdsCountMismatch) {
  const std::string original = R"(HloModule m

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT a = f32[] add(lhs, rhs)
}

ENTRY e {
  p = f32[128,32] parameter(0)
  ROOT ar = f32[128,32] all-reduce(p), replica_groups=mesh['axis_0'=2,'axis_1'=2, device_ids=(0,1,2)] {'axis_0'}, to_apply=add
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("device_ids"));
}

TEST_F(HloParserTest, AllGatherEmptyDimensions) {
  const std::string original = R"(HloModule m
ENTRY e {
  input = f32[128,32]{0,1} parameter(0)
  ROOT ag = f32[128,128]{0,1} all-gather(input), replica_groups={}, dimensions={}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, ReduceScatterEmptyDimensions) {
  const std::string original = R"(HloModule m
add {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY e {
  input = f32[8,4] parameter(0)
  ROOT rs = f32[4,4] reduce-scatter(input), replica_groups={}, to_apply=add, dimensions={}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, GetDimensionSizeEmptyDimensions) {
  const std::string original = R"(HloModule m
ENTRY e {
  p = f32[2,3] parameter(0)
  ROOT gds = get-dimension-size(p), dimensions={}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, ScanDimensionOutOfRange) {
  const std::string original = R"(HloModule m
add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT a = f32[] add(x, y)
}
ENTRY main {
  input = f32[4] parameter(0)
  init = f32[] parameter(1)
  ROOT scan = scan(input, init), dimensions={-1}, num_carries=0, to_apply=add
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, ScanOutputElementRankOutOfRange) {
  const std::string original = R"(HloModule m
body {
  x = f32[2] parameter(0)
  c = f32[] parameter(1)
  ROOT t = (f32[], f32[]) tuple(c, c)
}
ENTRY main {
  input = f32[2,4] parameter(0)
  init = f32[] parameter(1)
  ROOT scan = scan(input, init), dimensions={1}, num_carries=1, to_apply=body
})";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(original),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("scan dimension 1 is out of range for output element "
                         "of rank 0")));
}

TEST_F(HloParserTest, RecvNonTupleShape) {
  const std::string original = R"(HloModule m
ENTRY e {
  tok = token[] after-all()
  ROOT recv = f32[10] recv(tok)
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, ConditionalNoOperands) {
  const std::string original = R"(HloModule m
ENTRY e {
  ROOT c = f32[] conditional()
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, RngBitGeneratorNoOperands) {
  const std::string original = R"(HloModule m
ENTRY e {
  ROOT r = (u64[2], u32[4]) rng-bit-generator(), algorithm=rng_three_fry
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}

TEST_F(HloParserTest, ReduceWindowNoOperands) {
  const std::string original = R"(HloModule m
add {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}
ENTRY e {
  ROOT rw = reduce-window(), to_apply=add
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
}
TEST_F(HloParserTest, ShardingDeviceCountExceedsTileAssignment) {
  const std::string original = R"(HloModule m
ENTRY e {
  p = f32[4,4] parameter(0)
  ROOT c = f32[4,4] copy(p), sharding={devices=[2,2]0,1,2,3,4,5,6,7,8,9}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("does not match the tile assignment size"));
}

TEST_F(HloParserTest, ShardingIotaSizeMismatchesTileAssignment) {
  const std::string original = R"(HloModule m
ENTRY e {
  p = f32[4,4] parameter(0)
  ROOT c = f32[4,4] copy(p), sharding={devices=[2,2]<=[16]}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("does not match the tile assignment dimensions "
                        "product"));
}

TEST_F(HloParserTest, ShardingLastTileDimsExceedsTileAssignmentRank) {
  for (const char* sharding :
       {"{devices=[2]0,1 last_tile_dims={manual, replicated}}",
        "{devices=[2]<=[2] last_tile_dims={manual, replicated}}"}) {
    auto result = ParseSharding(sharding);
    EXPECT_FALSE(result.ok()) << sharding;
    EXPECT_THAT(result.status().message(),
                HasSubstr("but the tile assignment only has 1 dimensions"));
  }
}

TEST_F(HloParserTest, CollectiveDeviceListIotaSizeMismatch) {
  const std::string original = R"(HloModule m
ENTRY e {
  p = f32[8] parameter(0)
  ROOT ag = f32[16] all-gather(p), dimensions={0},
      replica_groups=[2,2]<=[16]
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("does not match the tile assignment dimensions "
                        "product"));
}

TEST_F(HloParserTest, WindowRhsReversalWrongSize) {
  const std::string original = R"(HloModule m
ENTRY e {
  input = f32[1,2,2,1] parameter(0)
  filter = f32[1,1,1,1] parameter(1)
  ROOT conv = f32[1,2,2,1] convolution(input, filter),
      window={size=1x1 rhs_reversal=1}, dim_labels=b01f_01io->b01f
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("rhs_reversal"));
}

TEST_F(HloParserTest, ConvDimLabelDigitExceedsSpatialDims) {
  const std::string original = R"(HloModule m
ENTRY e {
  input = f32[1,2,1] parameter(0)
  filter = f32[1,1,1] parameter(1)
  ROOT conv = f32[1,2,1] convolution(input, filter),
      window={size=1}, dim_labels=9?????????_io->bf
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), HasSubstr("dimension numbers"));
}

TEST_F(HloParserTest, CompactGteRoundTrip) {
  const std::string original =
      R"(HloModule test, entry_computation_layout={((f32[10]{0}, f16[10]{0}))->f32[10]{0}}

ENTRY %test {
  %p0 = (f32[10]{0}, f16[10]{0}) parameter(0)
  ROOT %root = f32[10]{0} add(f32[10]{0} %p0#0, f32[10]{0} %p0#0)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
  HloPrintOptions options = HloPrintOptions::ShortParsable();
  options.set_compact_gte(true);
  options.set_print_operand_shape(true);
  options.set_print_percent(true);

  std::string printed = module->ToString(options);
  EXPECT_EQ(absl::StripAsciiWhitespace(original),
            absl::StripAsciiWhitespace(printed));
}

TEST_F(HloParserTest, CompactGteMixedNestingRoundTrip) {
  const std::string original =
      R"(HloModule test, entry_computation_layout={((f32[10]{0}, (f32[20]{0}, f32[30]{0})))->((f32[20]{0}, f32[30]{0}), f32[20]{0})}

ENTRY %test {
  %p0 = (f32[10]{0}, (f32[20]{0}, f32[30]{0})) parameter(0)
  ROOT %root = ((f32[20]{0}, f32[30]{0}), f32[20]{0}) tuple((f32[20]{0}, f32[30]{0}) %p0#1, f32[20]{0} %p0#1#0)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
  HloPrintOptions options = HloPrintOptions::ShortParsable();
  options.set_compact_gte(true);
  options.set_print_operand_shape(true);
  options.set_print_percent(true);

  std::string printed = module->ToString(options);
  EXPECT_EQ(absl::StripAsciiWhitespace(original),
            absl::StripAsciiWhitespace(printed));
}

TEST_F(HloParserTest, CompactGteOnTupleRoundTrip) {
  const std::string original =
      R"(HloModule test, entry_computation_layout={(f32[10]{0}, f16[10]{0})->f32[10]{0}}

ENTRY %test {
  %p0 = f32[10]{0} parameter(0)
  %p1 = f16[10]{0} parameter(1)
  %t = (f32[10]{0}, f16[10]{0}) tuple(f32[10]{0} %p0, f16[10]{0} %p1)
  ROOT %root = f32[10]{0} negate(f32[10]{0} %t#0)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
  HloPrintOptions options = HloPrintOptions::ShortParsable();
  options.set_compact_gte(true);
  options.set_print_operand_shape(true);
  options.set_print_percent(true);

  std::string printed = module->ToString(options);
  EXPECT_EQ(absl::StripAsciiWhitespace(original),
            absl::StripAsciiWhitespace(printed));
}

TEST_F(HloParserTest, MoreConstants) {
  const std::string original = R"(HloModule SelectScalarS32True_module

ENTRY %SelectScalarS32True.v4 () -> s32[] {
  %constant.2 = pred[] constant(true)
  %constant.1 = s32[] constant(-42), sharding={replicated}
  %constant = s32[] constant(42)
  %select = s32[] select(pred[] %constant.2, s32[] %constant.1, s32[] %constant)
}

)";
  auto result = ParseAndReturnVerifiedModule(original);
  TF_EXPECT_OK(result.status());
  // Constant instructions have no name. The string will be parsed successfully
  // but the constant names will not be exactly the same.
}

TEST_F(HloParserTest, ConfigurationField) {
  const std::string original = R"(HloModule AModule
ENTRY %configuration_test() -> s32[] {
  %constant = s32[] constant(42), backend_config="foo bar"
})";
  auto result = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(result.status());
  EXPECT_EQ("foo bar", result.value()
                           ->entry_computation()
                           ->root_instruction()
                           ->raw_backend_config_string());
}

TEST_F(HloParserTest, CompareWithOrder) {
  const std::string original = R"(HloModule CompareWithOrder
ENTRY %entry(p0: f32[], p1: f32[]) -> pred[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %cmp = pred[] compare(f32[] %p0, f32[] %p1), direction=GT, order=TOTAL
})";
  auto result = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(result.status());
  const HloInstruction* root =
      result.value()->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  const auto* compare = static_cast<const HloCompareInstruction*>(root);
  EXPECT_EQ(compare->direction(), ComparisonDirection::kGt);
  EXPECT_EQ(compare->order(), ComparisonOrder::kTotal);
}

TEST_F(HloParserTest, CompareWithWeakOrder) {
  const std::string original = R"(HloModule CompareWithWeakOrder
ENTRY %entry(p0: f32[], p1: f32[]) -> pred[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %cmp = pred[] compare(f32[] %p0, f32[] %p1), direction=LT, order=WEAK
})";
  auto result = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(result.status());
  const HloInstruction* root =
      result.value()->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  const auto* compare = static_cast<const HloCompareInstruction*>(root);
  EXPECT_EQ(compare->direction(), ComparisonDirection::kLt);
  EXPECT_EQ(compare->order(), ComparisonOrder::kWeak);
}

TEST_F(HloParserTest, CompareBothTypeAndOrderFails) {
  const std::string original = R"(HloModule CompareBothTypeAndOrderFails
ENTRY %entry(p0: f32[], p1: f32[]) -> pred[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %cmp = pred[] compare(f32[] %p0, f32[] %p1), direction=GT, type=FLOAT, order=TOTAL
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(
      result.status().message(),
      "Cannot specify both 'type' and 'order' attributes on compare");
}

TEST_F(HloParserTest, CompareTotalOrderRejected) {
  const std::string original = R"(HloModule CompareTotalOrderRejected
ENTRY %entry(p0: f32[], p1: f32[]) -> pred[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %cmp = pred[] compare(f32[] %p0, f32[] %p1), direction=GT, order=TOTALORDER
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects comparison order but sees: TOTALORDER");
}

TEST_F(HloParserTest, LiteralDimensionsError) {
  const std::string original = R"(HloModule some_2x3_module

ENTRY %some_2x3 () -> f32[2,3] {
  ROOT %constant = f32[2,3]{1,0} constant(}{1, 2, 3}, {4, 5, 6}})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "unexpected '}' token");
}

TEST_F(HloParserTest, LiteralDimensionsMismatch_1) {
  const std::string original = R"(HloModule some_2_module

ENTRY %some_2 () -> f32[2] {
  ROOT %constant = f32[2]{0} constant({1,{2}})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects nested array in rank 1, but sees larger");
}

TEST_F(HloParserTest, LiteralDimensionsMismatch_2) {
  const std::string original = R"(HloModule some_2x3_module

ENTRY %some_2x3 () -> f32[2,3] {
  ROOT %constant = f32[2,3]{1,0} constant({1, 2, 3, 4, 5, 6})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects nested array in rank 2, but sees 1");
}

TEST_F(HloParserTest, LiteralDimensionsMismatch_3) {
  const std::string original = R"(HloModule some_2x3x2_module

ENTRY %some_2x3x2 () -> f32[2,3,2] {
  ROOT %constant = f32[2,3,2]{2,1,0} constant({{{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}}})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects 3 elements in the [0]th element");
}

TEST_F(HloParserTest, ConstantF16Overflow) {
  const std::string original =
      R"(HloModule ConstantF16Overflow_module

ENTRY %ConstantF16Overflow.v4 () -> f16[] {
  ROOT %constant = f16[] constant(-65520)
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type F16");
}

TEST_F(HloParserTest, ConstantBf16NoOverflow) {
  // 65505 is in range for bf16.
  const std::string original = R"(
  HloModule test_module
  ENTRY test {
    ROOT c = bf16[] constant(-65505)
  })";
  EXPECT_EQ(absl::OkStatus(), ParseAndReturnVerifiedModule(original).status());
}

TEST_F(HloParserTest, ConstantBf16Overflow) {
  // 1e100 is out of range for bf16.
  const std::string original = R"(
  HloModule test_module
  ENTRY test {
    ROOT c = bf16[] constant(1e100)
  })";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "out of range");
}

TEST_F(HloParserTest, ConstantU4Underflow) {
  const std::string original = R"(
      HloModule ConstantU4Underflow_module
      ENTRY %ConstantU4Underflow () -> u4[] {
        ROOT %constant = u4[] constant(-1)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type U4");
}

TEST_F(HloParserTest, ConstantU4Overflow) {
  const std::string original = R"(
      HloModule ConstantU4Overflow_module
      ENTRY %ConstantU4Overflow () -> u4[] {
        ROOT %constant = u4[] constant(16)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type U4");
}

TEST_F(HloParserTest, ConstantS4Underflow) {
  const std::string original = R"(
      HloModule ConstantS4Underflow_module
      ENTRY %ConstantS4Underflow () -> s4[] {
        ROOT %constant = s4[] constant(-9)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type S4");
}

TEST_F(HloParserTest, ConstantS4Overflow) {
  const std::string original = R"(
      HloModule ConstantS4Overflow_module
      ENTRY %ConstantS4Overflow () -> s4[] {
        ROOT %constant = s4[] constant(8)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type S4");
}

TEST_F(HloParserTest, ConstantUnsignedUnderflow) {
  const std::string original = R"(
      HloModule ConstantUnsignedUnderflow_module
      ENTRY %ConstantUnsignedUnderflow () -> u64[] {
        ROOT %constant = u64[] constant(-1)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantUnsignedOverflow) {
  const std::string original = R"(
      HloModule ConstantUnsignedOverflow_module
      ENTRY %ConstantUnsignedOverflow () -> u32[] {
        ROOT %constant = u32[] constant(4294967296)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "is out of range for literal's primitive type U32");
}

TEST_F(HloParserTest, ConstantUnsignedInt64Overflow) {
  const std::string original = R"(
      HloModule ConstantUnsignedOverflow_module
      ENTRY %ConstantUnsignedOverflow () -> u64[] {
        ROOT %constant = u64[] constant(9223372036854775808)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantC64Overflow) {
  const std::string original = R"(
      HloModule test_module
      ENTRY test () -> c64[] {
        ROOT c = c64[] constant((1e100, 0))
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantC64Underflow) {
  const std::string original = R"(
      HloModule test_module
      ENTRY test () -> c64[] {
        ROOT c = c64[] constant((0, -1e100))
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantF64Overflow) {
  const std::string original = R"(
      HloModule test_module
      ENTRY test {
        ROOT c = f64[] constant(1.8e308)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantF64Underflow) {
  const std::string original = R"(
      HloModule test_module
      ENTRY test {
        ROOT c = f64[] constant(-1.8e308)
      })";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ConstantWithExp) {
  const std::string original = R"(HloModule ConstantWithExp_module

ENTRY %ConstantWithExp.v4 () -> f32[] {
  %constant.1 = f32[] constant(3e+2)
}

)";
  auto result = ParseAndReturnVerifiedModule(original);
  TF_EXPECT_OK(result.status());
  // The string will be parsed successfully but the output strings are not
  // exactly the same, because "3e2" is parsed into value 300 and will be
  // printed as "300".
}

TEST_F(HloParserTest, ShortConstant) {
  const std::string original =
      R"(HloModule ShortConstant_module, entry_computation_layout={()->f32[67,89]{1,0}}

ENTRY %ShortConstant.v4 () -> f32[67,89] {
  ROOT %constant.1 = f32[67,89]{1,0} constant({...})
}

)";
  auto result = ParseAndReturnVerifiedModule(original);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(result.value()->ToString(HloPrintOptions()), original);
}

// Returns the literals of the entry computation's constants, in parse order.
std::vector<Literal> EntryConstantLiterals(const HloModule& module) {
  std::vector<Literal> literals;
  for (const HloInstruction* instruction :
       module.entry_computation()->instructions()) {
    if (instruction->opcode() == HloOpcode::kConstant) {
      literals.push_back(instruction->literal().Clone());
    }
  }
  return literals;
}

std::vector<uint8_t> RawBytes(const Literal& literal) {
  const auto* data = static_cast<const uint8_t*>(literal.untyped_data());
  return std::vector<uint8_t>(data, data + literal.size_bytes());
}

constexpr absl::string_view kElidedConstantsModule = R"(
HloModule elided_constants

ENTRY main {
  a = s32[4] constant({...})
  b = s32[4] constant({...})
  c = s8[3] constant({...})
  d = s8[3] constant({...})
  ROOT t = (s32[4], s32[4], s8[3], s8[3]) tuple(a, b, c, d)
}
)";

TEST_F(HloParserTest, ElidedConstantsAreTheSameInEveryParse) {
  ASSERT_OK_AND_ASSIGN(auto first,
                       ParseAndReturnUnverifiedModule(kElidedConstantsModule));
  ASSERT_OK_AND_ASSIGN(auto second,
                       ParseAndReturnUnverifiedModule(kElidedConstantsModule));
  const std::vector<Literal> literals = EntryConstantLiterals(*first);
  ASSERT_EQ(literals.size(), 4);
  // Elided constants of one module still differ, so CSE cannot merge them.
  EXPECT_NE(literals[0], literals[1]);
  EXPECT_NE(literals[2], literals[3]);
  EXPECT_EQ(EntryConstantLiterals(*second), literals);
}

TEST_F(HloParserTest, ElidedConstantFillsTheBytesAfterItsLastWord) {
  constexpr absl::string_view kHlo = R"(
HloModule elided_constant_tails

ENTRY main {
  a = s32[2] constant({...})
  b = s8[7] constant({...})
  c = bf16[3] constant({...})
  d = pred[5] constant({...})
  ROOT t = (s32[2], s8[7], bf16[3], pred[5]) tuple(a, b, c, d)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  const std::vector<Literal> literals = EntryConstantLiterals(*module);
  ASSERT_EQ(literals.size(), 4);
  // Whole 32 bit words count 0, 1, 2, ... in host byte order. The bytes after
  // the last whole word count 0, 1, 2, ... separately.
  auto words_then_bytes = [](std::vector<uint32_t> words,
                             std::vector<uint8_t> tail) {
    std::vector<uint8_t> bytes(words.size() * sizeof(uint32_t));
    std::memcpy(bytes.data(), words.data(), bytes.size());
    bytes.insert(bytes.end(), tail.begin(), tail.end());
    return bytes;
  };
  EXPECT_EQ(RawBytes(literals[0]), words_then_bytes({0, 1}, {}));
  EXPECT_EQ(RawBytes(literals[1]), words_then_bytes({2}, {0, 1, 2}));
  EXPECT_EQ(RawBytes(literals[2]), words_then_bytes({3}, {3, 4}));
  // PRED keeps only the lowest bit of each byte: word 4 and byte 5 become 0
  // and 1.
  EXPECT_EQ(RawBytes(literals[3]), words_then_bytes({0}, {1}));
}

TEST_F(HloParserTest, ConcurrentParsesFillElidedConstantsAlike) {
  ASSERT_OK_AND_ASSIGN(auto reference,
                       ParseAndReturnUnverifiedModule(kElidedConstantsModule));
  const std::vector<Literal> expected = EntryConstantLiterals(*reference);

  constexpr int kNumThreads = 8;
  constexpr int kParsesPerThread = 4;
  std::vector<absl::StatusOr<std::unique_ptr<HloModule>>> modules(
      kNumThreads * kParsesPerThread);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "parse", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule([&, t] {
        start.WaitForNotification();
        for (int i = 0; i < kParsesPerThread; ++i) {
          modules[t * kParsesPerThread + i] =
              ParseAndReturnUnverifiedModule(kElidedConstantsModule);
        }
      });
    }
    start.Notify();
  }  // The pool's destructor waits for every parse.
  for (const absl::StatusOr<std::unique_ptr<HloModule>>& module : modules) {
    ASSERT_OK(module);
    EXPECT_EQ(EntryConstantLiterals(**module), expected);
  }
}

TEST_F(HloParserTest, NegativeNan) {
  const std::string original =
      R"(HloModule NegativeNan_module, entry_computation_layout={()->bf16[2]{0}}

ENTRY %NegativeNan () -> bf16[2] {
  ROOT %constant = bf16[2]{0} constant({-nan, -nan})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
  EXPECT_EQ(result.value()->ToString(HloPrintOptions()), original);
}

TEST_F(HloParserTest, NanPayload) {
  const std::string original =
      R"(HloModule NanPayload_module, entry_computation_layout={()->bf16[2]{0}}

ENTRY %NanPayload () -> bf16[2] {
  ROOT %constant = bf16[2]{0} constant({-nan(0x7f), -nan(0x3f)})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
  EXPECT_EQ(result.value()->ToString(HloPrintOptions()), original);
}

TEST_F(HloParserTest, InvalidNanPayloadBf16) {
  const std::string original =
      R"(HloModule InvalidNanPayloadBf16_module, entry_computation_layout={()->bf16[1]{0}}

ENTRY %NanPayload () -> bf16[1] {
  ROOT %constant = bf16[1]{0} constant({nan(0x3ff)})
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "tries to set NaN payload 0x3ff");
}

TEST_F(HloParserTest, InvalidNanPayloadF8e4m3fn) {
  const std::string original =
      R"(HloModule InvalidNanPayloadF8e4m3fn_module, entry_computation_layout={()->f8e4m3fn[1]{0}}

ENTRY %NanPayload () -> f8e4m3fn[1] {
  ROOT %constant = f8e4m3fn[1]{0} constant({nan(0x1)})
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "tries to set NaN payload 0x1");
}

TEST_F(HloParserTest, InvalidNanPayloadF8e4m3b11fnuz) {
  const std::string original =
      R"(HloModule InvalidNanPayloadF8e4m3b11fnuz_module, entry_computation_layout={()->f8e4m3b11fnuz[1]{0}}

ENTRY %NanPayload () -> f8e4m3b11fnuz[1] {
  ROOT %constant = f8e4m3b11fnuz[1]{0} constant({nan(0x1)})
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "tries to set NaN payload 0x1");
}

TEST_F(HloParserTest, ComplexNanAndPayload) {
  const std::string original =
      R"(HloModule ComplexNan_module, entry_computation_layout={()->c64[3]{0}}

ENTRY %ComplexNan () -> c64[3] {
  ROOT %constant = c64[3]{0} constant({(nan, 2), (2, -nan), (-nan(0x123), nan(0x45))})
}

)";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_EQ(absl::OkStatus(), result.status());
  EXPECT_EQ(result.value()->ToString(HloPrintOptions()), original);

  const Literal& lit =
      result.value()->entry_computation()->root_instruction()->literal();
  auto elem0 = lit.Get<std::complex<float>>({0});
  EXPECT_TRUE(std::isnan(elem0.real()));
  EXPECT_EQ(elem0.imag(), 2.0f);
  auto elem1 = lit.Get<std::complex<float>>({1});
  EXPECT_EQ(elem1.real(), 2.0f);
  EXPECT_TRUE(std::isnan(elem1.imag()));
  EXPECT_TRUE(std::signbit(elem1.imag()));

  const std::string original_c128 =
      R"(HloModule Complex128Nan_module, entry_computation_layout={()->c128[2]{0}}

ENTRY %Complex128Nan () -> c128[2] {
  ROOT %constant = c128[2]{0} constant({(nan, 2), (2, -nan(0x123))})
}

)";
  auto c128_result = ParseAndReturnUnverifiedModule(original_c128);
  EXPECT_EQ(absl::OkStatus(), c128_result.status());
  EXPECT_EQ(c128_result.value()->ToString(HloPrintOptions()), original_c128);
}

TEST_F(HloParserTest, InvalidComplexImagNanPayload) {
  const std::string original =
      R"(HloModule InvalidComplexImagNanPayload_module, entry_computation_layout={()->c64[1]{0}}

ENTRY %NanPayload () -> c64[1] {
  ROOT %constant = c64[1]{0} constant({(2, nan(0x800000))})
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "tries to set NaN payload 0x800000");
}

TEST_F(HloParserTest, AttributesAnyOrder) {
  const std::string original = R"(HloModule any_order_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,1], filter: f32[1,1,1]) -> f32[1,4,1] {
  %input = f32[1,2,1]{2,1,0} parameter(0)
  %copy = f32[1,2,1]{2,0,1} copy(f32[1,2,1]{2,1,0} %input)
  %filter = f32[1,1,1]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,4,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), feature_group_count=1, sharding={maximal device=1}, backend_config="foo", dim_labels=b0f_0io->b0f, window={pad=1_1 size=1}
}

)";
  TF_EXPECT_OK(ParseAndReturnVerifiedModule(original).status());
}

TEST_F(HloParserTest, InvalidDimLabels) {
  std::string prefix = R"(HloModule invalid_dim_labels_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,1], filter: f32[1,1,1]) -> f32[1,2,1] {
  %input = f32[1,2,1]{2,1,0} parameter(0)
  %copy = f32[1,2,1]{2,0,1} copy(f32[1,2,1]{2,1,0} %input)
  %filter = f32[1,1,1]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1} )";
  std::string suffix = R"(
}

)";

  ExpectHasSubstr(ParseAndReturnUnverifiedModule(
                      absl::StrCat(prefix, ",dim_labels=00_01->10", suffix))
                      .status()
                      .message(),
                  "expects unique");

  ExpectHasSubstr(ParseAndReturnUnverifiedModule(
                      absl::StrCat(prefix, ",dim_labels=012_0123->210", suffix))
                      .status()
                      .message(),
                  "must have same number of spatial dimensions");

  ExpectHasSubstr(ParseAndReturnUnverifiedModule(
                      absl::StrCat(prefix, ",dim_labels=013_0123->210", suffix))
                      .status()
                      .message(),
                  "expects [0-2bf?]");
}

TEST_F(HloParserTest, UnexpectedAttribute) {
  const std::string original = R"(HloModule unexpected_attr_module

ENTRY %TwoSendRecvBothWayRecvFist.v3 () -> f32[] {
  %token0 = token[] after-all()
  %recv = (f32[], u32[], token[]) recv(token[] %token0), channel_id=15
  %recv-done = (f32[], token[]) recv-done((f32[], u32[], token[]) %recv), channel_id=15
  ROOT %constant = f32[] constant(2.1)
  %send = (f32[], u32[], token[]) send(f32[] %constant, token[] %token0), channel_id=16, calls=%recv
  %send-done = token[] send-done((f32[], u32[], token[]) %send), channel_id=16
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "unexpected attribute \"calls\"");
}

TEST_F(HloParserTest, PredecessorUndefined) {
  const std::string original = R"(HloModule pre_not_found_module

ENTRY %TwoSendRecvBothWayRecvFist.v3 () -> f32[] {
  %token0 = token[] after-all()
  %recv = (f32[], u32[], token[]) recv(token[] %token0), channel_id=15
  %recv-done = (f32[], token[]) recv-done((f32[], u32[], token[]) %recv), channel_id=15
  ROOT %constant = f32[] constant(2.1)
  %send = (f32[], u32[], token[]) send(f32[] %constant, token[] %token0), channel_id=16, control-predecessors={%done}
  %send-done = token[] send-done((f32[], u32[], token[]) %send), channel_id=16
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "'done' is not defined");
}

TEST_F(HloParserTest, SliceAllowOmitStride1) {
  const std::string original = R"(HloModule slice_module

ENTRY %slice.v2 (p0: f32[3,3,4,4]) -> f32[3,3,2,4] {
  %p0 = f32[3,3,4,4]{3,2,1,0} parameter(0)
  ROOT %slice = f32[3,3,2,4]{3,2,1,0} slice(f32[3,3,4,4]{3,2,1,0} %p0), slice={[0:3], [0:3], [0:4:2], [0:4]}
}

)";
  TF_EXPECT_OK(ParseAndReturnVerifiedModule(original).status());
}

TEST_F(HloParserTest, PaddingConfigIsNotWindowPad) {
  const std::string original = R"(HloModule window_pad_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,1], filter: f32[1,1,1]) -> f32[1,2,1] {
  %input = f32[1,2,1]{2,1,0} parameter(0)
  %copy = f32[1,2,1]{2,0,1} copy(f32[1,2,1]{2,1,0} %input)
  %filter = f32[1,1,1]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), dim_labels=b0f_0io->b0f, window={pad=1_1_0 size=1}
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects padding_low and padding_high separated by '_'");
}

TEST_F(HloParserTest, CommaBetweenSubAttributes) {
  const std::string original = R"(HloModule test_comma_module

ENTRY %test_comma.v4 () -> f32[] {
  ROOT %constant = f32[] constant(-4.2), metadata={source_line=5, op_type="::const"}
}

)";
  TF_EXPECT_OK(ParseAndReturnVerifiedModule(original).status());
}

TEST_F(HloParserTest, ComputationShapeDoesNotMatchRootShape) {
  const std::string original = R"(HloModule custom_call:

ENTRY %CustomCall () -> f32[1] {
  %constant = f32[1]{0} constant({12345})
  ROOT %foo = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo\"bar"
})";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Shape of computation CustomCall, f32[1], is not compatible "
                  "with that of its root instruction foo, f32[1,2,3]");
}

TEST_F(HloParserTest, EntryComputationLayoutNotDefined) {
  const std::string original = R"(
HloModule layout_not_defined

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY %Reduce (input: f32[8,16,256]) -> f32[8,16] {
  input = f32[8,16,256]{0,1,2} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{0,1} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
})";

  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  auto program_layout = module.value()->entry_computation_layout();
  ASSERT_EQ(program_layout.parameter_count(), 1);
  auto param_layout = program_layout.parameter_layout(0).layout();
  auto result_layout = program_layout.result_layout().layout();
  EXPECT_TRUE(
      LayoutUtil::Equal(LayoutUtil::MakeLayout({0, 1, 2}), param_layout))
      << "actual layout of parameter(0) is "
      << LayoutUtil::HumanString(param_layout);
  EXPECT_TRUE(LayoutUtil::Equal(LayoutUtil::MakeLayout({0, 1}), result_layout))
      << "actual layout of result is "
      << LayoutUtil::HumanString(result_layout);
}

TEST_F(HloParserTest, EntryComputationLayoutDefined) {
  const std::string original = R"(
HloModule layout_defined, entry_computation_layout={(f32[8,16,256]) -> f32[8,16]}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY %Reduce (input: f32[8,16,256]) -> f32[8,16] {
  input = f32[8,16,256]{0,1,2} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{0,1} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(original, {},
                                     HloParserOptions()
                                         .set_fill_missing_layouts(false)
                                         .set_keep_module_auto_layouts(false));
  ASSERT_OK(module.status());
  // Do not set the default layout.
  EXPECT_FALSE(module.value()->entry_computation_layout().AnyLayoutSet());
}

TEST_F(HloParserTest, EntryComputationLayoutDefinedThroughAutoLayout) {
  const std::string original = R"(
HloModule layout_defined, entry_computation_layout={(f32[8,16,256]) -> f32[8,16]}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY %Reduce (input: f32[8,16,256]) -> f32[8,16] {
  input = f32[8,16,256]{0,1,2} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{0,1} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(original, {},
                                     HloParserOptions()
                                         .set_fill_missing_layouts(true)
                                         .set_keep_module_auto_layouts(true));
  ASSERT_OK(module.status());
  // Do not set the default layout.
  EXPECT_FALSE(module.value()->entry_computation_layout().AnyLayoutSet());
}

TEST_F(HloParserTest, DoNotSetEntryComputationLayoutIfSet) {
  const std::string original = R"(
HloModule layout_defined, entry_computation_layout={(f32[8,16,256]{1,2,0}) -> f32[8,16]}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY %Reduce (input: f32[8,16,256]) -> f32[8,16] {
  input = f32[8,16,256]{0,1,2} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{0,1} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(original, {},
                                     HloParserOptions()
                                         .set_fill_missing_layouts(true)
                                         .set_keep_module_auto_layouts(false));
  ASSERT_OK(module.status());
  EXPECT_THAT(module.value()
                  ->entry_computation_layout()
                  .parameter_layout(0)
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 2, 0));
}

TEST_F(HloParserTest, SetEntryComputationLayoutIfNotSet) {
  const std::string original = R"(
HloModule layout_defined, entry_computation_layout={(f32[8,16,256]) -> f32[8,16]}

add_F32.v3 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY %Reduce (input: f32[8,16,256]) -> f32[8,16] {
  input = f32[8,16,256]{0,1,2} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[8,16]{0,1} reduce(input, constant), dimensions={2}, to_apply=add_F32.v3
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(original, {},
                                     HloParserOptions()
                                         .set_fill_missing_layouts(true)
                                         .set_keep_module_auto_layouts(false));
  ASSERT_OK(module.status());
  EXPECT_THAT(module.value()
                  ->entry_computation_layout()
                  .parameter_layout(0)
                  .layout()
                  .minor_to_major(),
              ElementsAre(2, 1, 0));
}

TEST_F(HloParserTest, DoNotFallBackToDefaultLayoutIfDisabled) {
  const std::string original = R"(
HloModule t

ENTRY main {
 p0 = f16[16,32,48,64]{3,2,1,0} parameter(0)
 p1 = f16[80,64,48,32]{3,2,1,0} parameter(1)
 ROOT dot = f16[64,32,16,80] dot(p0, p1), lhs_contracting_dims={2}, rhs_contracting_dims={2}, lhs_batch_dims={3,1}, rhs_batch_dims={1,3}
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(
          original, {}, HloParserOptions().set_fill_missing_layouts(false));
  ASSERT_OK(module.status());
  EXPECT_FALSE(module.value()
                   ->entry_computation()
                   ->root_instruction()
                   ->shape()
                   .has_layout());
}

TEST_F(HloParserTest, FallBackToDefaultLayoutIfEnabled) {
  const std::string original = R"(
HloModule t

ENTRY main {
 p0 = f16[16,32,48,64]{3,2,1,0} parameter(0)
 p1 = f16[80,64,48,32]{3,2,1,0} parameter(1)
 ROOT dot = f16[64,32,16,80] dot(p0, p1), lhs_contracting_dims={2}, rhs_contracting_dims={2}, lhs_batch_dims={3,1}, rhs_batch_dims={1,3}
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(
          original, {}, HloParserOptions().set_fill_missing_layouts(true));
  ASSERT_OK(module.status());
  EXPECT_THAT(module.value()
                  ->entry_computation()
                  ->root_instruction()
                  ->shape()
                  .layout()
                  .minor_to_major(),
              ElementsAre(3, 2, 1, 0));
}

TEST_F(HloParserTest, FallBackToDefaultLayoutIfAlreadySet) {
  const std::string original = R"(
HloModule t

ENTRY main {
 p0 = f16[16,32,48,64]{3,2,1,0} parameter(0)
 p1 = f16[80,64,48,32]{3,2,1,0} parameter(1)
 ROOT dot = f16[64,32,16,80]{1,2,0,3} dot(p0, p1), lhs_contracting_dims={2}, rhs_contracting_dims={2}, lhs_batch_dims={3,1}, rhs_batch_dims={1,3}
})";

  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(
          original, {}, HloParserOptions().set_fill_missing_layouts(true));
  ASSERT_OK(module.status());
  EXPECT_THAT(module.value()
                  ->entry_computation()
                  ->root_instruction()
                  ->shape()
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 2, 0, 3));
}

TEST_F(HloParserTest, NoEntry) {
  const std::string original = R"(HloModule no_entry:
c1 {
  const1 = f32[1]{0} constant({12345})
}
c2 {
  const2 = f32[1]{0} constant({67890})
})";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  EXPECT_EQ(module.value()->entry_computation()->name(), "c2");
}

TEST_F(HloParserTest, NoRoot) {
  const std::string original = R"(HloModule no_root:
ENTRY consts {
  first = f32[1]{0} constant({12345})
  last = f32[1]{0} constant({67890})
})";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  EXPECT_EQ(module.value()->entry_computation()->root_instruction()->name(),
            "last");
}

TEST_F(HloParserTest, Comments) {
  const std::string original = R"(/* module description. */
HloModule comments:

ENTRY /*comment*/ c1 {
  /* blah */
  ROOT const1 = /*foo*/f32[1]{0} constant({12345 /*bar*/})
  /* comment */
}

/* something else */

)";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
}

TEST_F(HloParserTest, MultilineComments) {
  const std::string original = R"(HloModule multiline_comment:
ENTRY c1 {
  /*
     ROOT foo = f32[1]{0} constant({12345})
  */
  ROOT const1 = f32[1]{0} constant({12345})
/*
a
b
c
d

*/
})";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
}

TEST_F(HloParserTest, UnterminatedComment) {
  const std::string original = R"(HloModule unterminated_comment:
ENTRY c1 {
/* unterminated
  ROOT const1 = f32[1]{0} constant({12345})
})";
  // Verify that the error message points to the beginning of the unterminated
  // comment.
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "/* unterminated\n^");
}

TEST_F(HloParserTest, SlashSlashComments) {
  const std::string original = R"(HloModule slash_slash_comment:
// Garbage
ENTRY c1 {
  // Foo bar
  ROOT const1 = f32[1]{0} constant({12345}) // Something else
})";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
}

TEST_F(HloParserTest, SlashSlashCommentMsDosEolFormat) {
  const std::string original =
      "HloModule slash_slash_comment:\r\n// Garbage\r\nENTRY c1 {\r\n// Foo "
      "bar\r\nROOT const1 = f32[1]{0} constant({12345}) // Something else\r\n}";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
}

TEST_F(HloParserTest, SlashSlashCommentMacEolFormat) {
  const std::string original =
      "HloModule slash_slash_comment:\r// Garbage\rENTRY c1 {\r// Foo "
      "bar\rROOT const1 = f32[1]{0} constant({12345}) // Something else\r}";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
}

TEST_F(HloParserTest, MultipleEntries) {
  const std::string original = R"(HloModule multiple_entries:
ENTRY c1 {
  const1 = f32[1]{0} constant({12345})
}
ENTRY c2 {
  const2 = f32[1]{0} constant({67890})
})";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects only one ENTRY");
}

TEST_F(HloParserTest, SimpleAliasing) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0}: (0, {0}, must-alias), {1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  std::unique_ptr<HloModule> parsed_module = std::move(module).value();
  EXPECT_EQ(parsed_module->input_output_alias_config().GetAliasedOutput(0, {0}),
            ShapeIndex{0});

  EXPECT_TRUE(
      parsed_module->input_output_alias_config().ParameterMustAlias(0, {0}));
  EXPECT_EQ(parsed_module->input_output_alias_config().GetAliasedOutput(0, {1}),
            ShapeIndex{1});
  EXPECT_FALSE(
      parsed_module->input_output_alias_config().ParameterMustAlias(0, {1}));
}

TEST_F(HloParserTest, NestedAliasing) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0, 0}: (0, {0}), {1, 1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  %t0 = (f32[], f32[]) tuple(%p0, %p1)
  %t1 = (f32[], f32[]) tuple(%p0, %p1)
  ROOT %out = ((f32[], f32[]), (f32[], f32[])) tuple(%t0, %t1)
}
  )";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  std::unique_ptr<HloModule> parsed_module = std::move(module).value();
  EXPECT_EQ(parsed_module->input_output_alias_config().GetAliasedOutput(0, {0}),
            ShapeIndex({0, 0}));
  EXPECT_EQ(parsed_module->input_output_alias_config().GetAliasedOutput(0, {1}),
            ShapeIndex({1, 1}));
}

TEST_F(HloParserTest, AliasingWrongIndex) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0 : (0, {0}), {1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Expects '}' at the end of ShapeIndex");
}

TEST_F(HloParserTest, AliasingShapeIndexNotNumerical) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0, a}: (0, {0}), {1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects integer");
}

TEST_F(HloParserTest, AliasingWrongFormatNoColon) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0, 0}: (0, {0}), (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Expects '{' at the start of ShapeIndex");
}

TEST_F(HloParserTest, AliasingWrongFormatTwoColons) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0}: (0, {0}): {0, 1}, {1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Expects '}' at the end of aliasing description");
}

TEST_F(HloParserTest, AliasingWrongFormatAlphaParam) {
  const std::string original = R"(
HloModule Module, input_output_alias={ {0, a}: (zero, {0}), {1}: (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects integer");
}

TEST_F(HloParserTest, SimpleBufferDonor) {
  const std::string original = R"(
HloModule Module, buffer_donor={ (0, {0}), (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  auto module = ParseAndReturnVerifiedModule(original);
  ASSERT_OK(module.status());
  std::unique_ptr<HloModule> parsed_module = std::move(module).value();
  EXPECT_TRUE(
      parsed_module->buffer_donor_config().ParameterIsBufferDonor(0, {0}));
  EXPECT_TRUE(
      parsed_module->buffer_donor_config().ParameterIsBufferDonor(0, {1}));
  EXPECT_FALSE(
      parsed_module->buffer_donor_config().ParameterIsBufferDonor(0, {}));
}

TEST_F(HloParserTest, BufferDonorShapeIndexNotNumerical) {
  const std::string original = R"(
HloModule Module, buffer_donor={ (0, {0, a}), (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects integer");
}

TEST_F(HloParserTest, BufferDonorWrongFormatAlphaParam) {
  const std::string original = R"(
HloModule Module, buffer_donor={ (zero, {0}), (0, {1}) }

ENTRY entry {
  %p = (f32[], f32[]) parameter(0)
  %p0 = f32[] get-tuple-element((f32[], f32[]) %p), index=0
  %p1 = f32[] get-tuple-element((f32[], f32[]) %p), index=1
  ROOT %out = (f32[], f32[]) tuple(%p0, %p1)
}
  )";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "expects integer");
}

TEST_F(HloParserTest, MultipleRoots) {
  const std::string original = R"(HloModule multiple_roots:
ENTRY consts {
  ROOT const1 = f32[1]{0} constant({12345})
  ROOT const2 = f32[1]{0} constant({12345})
})";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "one computation should have only one ROOT");
}

TEST_F(HloParserTest, ComputationExists) {
  const std::string original = R"(HloModule comp_exists
comp {
  const1 = f32[1]{0} constant({12345})
}
comp {
  const2 = f32[1]{0} constant({67890})
})";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  R"(was parsing 2:1: error: computation previously defined here
comp {
^)");
}

TEST_F(HloParserTest, CrossComputationLookup) {
  const std::string original = R"(HloModule cross_computation_lookup:
tcalla (a: (s32[], s32[])) -> (s32[], s32[]) {
  ROOT aparam = (s32[], s32[]) parameter(0)
}

tcallb (b: (s32[], s32[])) -> s32[] {
  rparam = (s32[], s32[]) parameter(0)
  ROOT gte0 = s32[] get-tuple-element(aparam), index=0
}

ENTRY entry {
  param = (s32[], s32[]) parameter(0)
  call0 = (s32[], s32[]) call(param), to_apply=tcalla
  ROOT call1 = s32[] call(param), to_apply=tcallb
})";
  ExpectHasSubstr(
      ParseAndReturnUnverifiedModule(original).status().message(),
      "was parsing 8:39: error: instruction does not exist: aparam");
}

TEST_F(HloParserTest, SameNameDiffComputations) {
  const std::string original = R"(HloModule same_names:
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT result = f32[] add(p0, p1)
}

ENTRY ReduceR3ToR2 {
  p0 = f32[8,16,256]{2,1,0} parameter(0)
  p1 = f32[] constant(0)
  ROOT result = f32[8,16]{1,0} reduce(p0, p1), dimensions={2}, to_apply=add
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
  ASSERT_NE(module->entry_computation(), nullptr);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reduce()));
}

TEST_F(HloParserTest, ParseSharding) {
  const std::string original = "{maximal device=42}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
}

TEST_F(HloParserTest, ParseNamedShardingUnreducedMax) {
  const std::string original = "{mesh['x'=2], [{}], unreduced=max{'x'}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_TRUE(sharding.UseNamedShardingLeaf());
  EXPECT_EQ(sharding.ToString(), original);
}

TEST_F(HloParserTest, ParseNamedShardingScalarUnreducedMax) {
  const std::string original = "{mesh['x'=2,'y'=2], unreduced=max{'x', 'y'}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_TRUE(sharding.UseNamedShardingLeaf());
  EXPECT_EQ(sharding.ToString(), "{mesh['x'=2,'y'=2], unreduced=max}");
}

TEST_F(HloParserTest, ParseShardingPartialReplication) {
  const std::string original = "{devices=[2,2]0,1,2,3 last_tile_dim_replicate}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  Array<int64_t> tiling_last_dim_replicated({{0, 1}, {2, 3}});
  EXPECT_EQ(HloSharding::PartialTile(tiling_last_dim_replicated).ToString(),
            original);
}

TEST_F(HloParserTest, ParseShardingSubGroup) {
  const std::string original =
      "{devices=[2,2,2,2]0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 "
      "last_tile_dims={manual, replicated}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  Array<int64_t> tile_assignment({2, 2, 2, 2});
  tile_assignment.FillIota(0);
  std::vector<OpSharding::Type> subgroup_types = {OpSharding::MANUAL,
                                                  OpSharding::REPLICATED};
  EXPECT_EQ(HloSharding::Subgroup(tile_assignment, subgroup_types).ToString(),
            original);
}

TEST_F(HloParserTest, ParseNamedSharding1) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'a'}, {'b'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedSharding2) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'a'}, {'c', 'b'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingOpenDims) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'b', 'a'}, {'c', 'd', "
      "?}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingSubAxes1) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'a'}, {'b':(2)2}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingSubAxes2) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'b':(2)2}, {'d':(4)2, "
      "'c'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingSubAxesOpenDims) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'b':(2)2}, {'d':(4)2, "
      "'c', ?}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingInvalidSubAxis) {
  EXPECT_THAT(
      ParseSharding("{mesh['a'=8], [{'a':(4611686018427387904)4}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sub-axis pre_size * size overflows int64_t")));
  EXPECT_THAT(
      ParseSharding("{mesh['a'=4], [{'a':(6148914691236517206)3}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sub-axis pre_size * size overflows int64_t")));
  EXPECT_THAT(ParseSharding("{mesh['a'=4], [{'a':(0)2}]}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sub-axis pre-size must be >= 1")));
  EXPECT_THAT(ParseSharding("{mesh['a'=4], [{'a':(1)1}]}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sub-axis size must be > 1")));
}

TEST_F(HloParserTest, ParseNamedShardingNonIotaMesh) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=4,'d'=2], device_ids=([4,16]T(1,0)), "
      "[{'a'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingNonIotaMeshDeviceList) {
  const std::string original =
      "{mesh['x'=2,'y'=2], device_ids=(0,2,1,3), [{'x'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingInvalidMesh) {
  // Iota device_ids with duplicate axis names.
  EXPECT_THAT(
      ParseSharding("{mesh['a'=2,'a'=2], device_ids=([2,2]T(1,0)), [{'a'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Mesh has duplicate axis names")));
  // Iota device_ids with invalid permutation.
  EXPECT_THAT(
      ParseSharding("{mesh['a'=2,'b'=2], device_ids=([2,2]T(0,0)), [{'a'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not unique")));
  // Iota device_ids with mismatched reshape size.
  EXPECT_THAT(
      ParseSharding("{mesh['a'=2,'b'=2], device_ids=([2,3]T(1,0)), [{'a'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must match expected")));
  // Iota device_ids with negative axis sizes.
  EXPECT_THAT(
      ParseSharding("{mesh['a'=-2,'b'=-2], device_ids=([2,2]T(1,0)), [{'a'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("nonnegative")));
  // Non-iota device_ids with invalid permutation, identity list, duplicate axis
  // names, or zero-sized axis with overflowing trailing dims.
  EXPECT_THAT(
      ParseSharding("{mesh['x'=2,'y'=2], device_ids=(0,1,2,4), [{'x'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Device ids must be a permutation of")));
  EXPECT_THAT(
      ParseSharding("{mesh['x'=2,'y'=2], device_ids=(0,1,2,3), [{'x'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Non-iota device assignment has iota device id "
                         "list")));
  EXPECT_THAT(
      ParseSharding("{mesh['x'=2,'x'=2], device_ids=(0,2,1,3), [{'x'}]}"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Mesh has duplicate axis names")));
  EXPECT_THAT(ParseSharding(
                  "{mesh['a'=0,'b'=4000000000,'c'=4000000000], device_ids=(), "
                  "[{'a'}]}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Mesh axis size must be positive")));
  // Simple iota mesh with duplicate axis names or non-positive axis size.
  EXPECT_THAT(ParseSharding("{mesh['a'=2,'a'=2], [{'a'}]}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Mesh has duplicate axis names")));
  EXPECT_THAT(ParseSharding("{mesh['a'=0,'b'=2], [{'a'}]}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Mesh axis size must be positive")));
}

TEST_F(HloParserTest, ParseNamedShardingEmptyMeshReplicated) {
  const std::string original = "{mesh[], replicated}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingFullyReplicated) {
  const std::string original = "{mesh['a'=2,'b'=4], replicated}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingReplicatedAxes) {
  const std::string original = "{mesh['a'=2,'b'=4], [{'a'}], replicated={'b'}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingSingleDevice) {
  const std::string original = "{single_device[device_id=5]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);

  // Backward compatibility: parsing maximal_mesh
  ASSERT_OK_AND_ASSIGN(HloSharding sharding_maximal,
                       ParseSharding("{maximal_mesh[device_id=5]}"));
  EXPECT_EQ(sharding_maximal.ToString(/*include_metadata=*/true),
            "{single_device[device_id=5]}");
}

TEST_F(HloParserTest, ParseNamedShardingWithSpecialCharacters) {
  const std::string original =
      "{mesh['a.b'=2,'<axis> def'=4,'z/w'=2], [{'a.b'}, {'<axis> def':(2)2, "
      "'z/w'}]}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingFullyUnreduced) {
  const std::string original = "{mesh['a'=2,'b'=4], unreduced}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingUnreducedAxes) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{}, {'b'}], "
      "unreduced={'d':(4)2}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingFullyManual) {
  const std::string original = "{mesh['a'=2,'b'=4], manual}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingManualAxes) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'a'}], manual={'d':(4)2}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingAllFieldsWithMetadata) {
  const std::string original =
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'a'}], replicated={'c'}, "
      "unreduced={'d':(4)2}, "
      "manual={'b':(2)2}, metadata={{op_name=\"foo\"}, {op_name=\"bar\"}}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingFullyReplicatedWithMetadata) {
  const std::string original =
      "{mesh['a'=2,'b'=4], replicated, metadata={{op_name=\"foo\"}}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseNamedShardingTuple) {
  const std::string original =
      "{{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'d', 'c'}, {'a', 'b'}]}, "
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], replicated}, "
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], "
      "[{'d':(2)2, 'b'}, {'a', ?}], unreduced={'c'}}, "
      "{mesh['a'=2,'b'=4,'c'=3,'d'=8], [{'d', 'c'}, {'a', 'b'}], "
      "metadata={{op_name=\"foo\"}, {op_name=\"bar\"}}}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
}

TEST_F(HloParserTest, ParseMixedShardingTuple1) {
  const std::string original =
      "{{replicated}, {mesh['a'=2,'b'=4], replicated}, {maximal device=5}, "
      "{single_device[device_id=5]}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));

  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
  EXPECT_TRUE(sharding.IsTuple());
  EXPECT_EQ(sharding.tuple_elements().size(), 4);
  EXPECT_FALSE(sharding.tuple_elements()[0].UseNamedShardingLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[0].IsReplicatedLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[1].UseNamedShardingLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[1].IsReplicatedLeaf());
  EXPECT_FALSE(sharding.tuple_elements()[2].UseNamedShardingLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[2].IsSingleDeviceLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[3].UseNamedShardingLeaf());
  EXPECT_TRUE(sharding.tuple_elements()[3].IsSingleDeviceLeaf());
}

TEST_F(HloParserTest, ParseMixedShardingTuple2) {
  const std::string original =
      "{{mesh['a'=2,'b'=2], [{'a'}, {}]}, {devices=[2,2]<=[4] "
      "last_tile_dim_replicate}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));

  EXPECT_EQ(sharding.ToString(/*include_metadata=*/true), original);
  EXPECT_TRUE(sharding.IsTuple());
  EXPECT_EQ(sharding.tuple_elements().size(), 2);
  EXPECT_TRUE(sharding.tuple_elements()[0].UseNamedShardingLeaf());
  EXPECT_FALSE(sharding.tuple_elements()[1].UseNamedShardingLeaf());
}

TEST_F(HloParserTest, ParseTrivialIotaShardingPartialReplication) {
  const std::string original = "{devices=[2,2]<=[4] last_tile_dim_replicate}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  TileAssignment tiling_last_dim_replicated((absl::Span<const int64_t>){2, 2});
  EXPECT_EQ(HloSharding::PartialTile(tiling_last_dim_replicated).ToString(),
            original);
}

TEST_F(HloParserTest, ParseTrivialIotaShardingSubGroup) {
  const std::string original =
      "{devices=[2,2,2,2]<=[16] last_tile_dims={manual, replicated}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  TileAssignment tile_assignment({2, 2, 2, 2});
  std::vector<OpSharding::Type> subgroup_types = {OpSharding::MANUAL,
                                                  OpSharding::REPLICATED};
  EXPECT_EQ(HloSharding::Subgroup(tile_assignment, subgroup_types).ToString(),
            original);
}

TEST_F(HloParserTest, ParseTransposedIotaShardingPartialReplication) {
  const std::string original =
      "{devices=[2,2]<=[2,2]T(1,0) last_tile_dim_replicate}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  TileAssignment tiling_last_dim_replicated({2, 2}, {2, 2}, {1, 0});
  EXPECT_EQ(HloSharding::PartialTile(tiling_last_dim_replicated).ToString(),
            original);
}

TEST_F(HloParserTest, ParseTransposedIotaShardingSubGroup) {
  const std::string original =
      "{devices=[2,2,2,2]<=[2,2,4]T(2,1,0) last_tile_dims={manual, "
      "replicated}}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  TileAssignment tile_assignment({2, 2, 2, 2}, {2, 2, 4}, {2, 1, 0});
  std::vector<OpSharding::Type> subgroup_types = {OpSharding::MANUAL,
                                                  OpSharding::REPLICATED};
  EXPECT_EQ(HloSharding::Subgroup(tile_assignment, subgroup_types).ToString(),
            original);
}

TEST_F(HloParserTest, ParseShardAs) {
  const std::string original = "{manual shard_as 1}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  EXPECT_EQ(
      HloSharding::Manual().SetShardGroup(HloSharding::ShardAs(1)).ToString(),
      original);
}

TEST_F(HloParserTest, ParseShardLike) {
  const std::string original =
      "{devices=[2,2,2,2]<=[16] last_tile_dims={manual, replicated} shard_like "
      "1}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  TileAssignment tile_assignment({2, 2, 2, 2});
  std::vector<OpSharding::Type> subgroup_types = {OpSharding::MANUAL,
                                                  OpSharding::REPLICATED};
  EXPECT_EQ(HloSharding::Subgroup(tile_assignment, subgroup_types)
                .SetShardGroup(HloSharding::ShardLike(1))
                .ToString(),
            original);
}

TEST_F(HloParserTest, ParseUnknownSharding) {
  const std::string original = "{unknown}";
  ASSERT_OK_AND_ASSIGN(HloSharding sharding, ParseSharding(original));
  EXPECT_EQ(sharding.ToString(), original);
  EXPECT_EQ(HloSharding::Unknown().ToString(), original);
}

TEST_F(HloParserTest, ParseFrontendAttributes) {
  const std::string original =
      R"({attr_a="test_a",attr_b="b",attr_c={type="s64"},attr_d="a=\"b/c\""})";
  ASSERT_OK_AND_ASSIGN(FrontendAttributes frontend_attributes,
                       ParseFrontendAttributes(original));
  EXPECT_EQ(FrontendAttributesToString(frontend_attributes), original);
}

TEST_F(HloParserTest, ParseWindow) {
  Window original = window_util::MakeWindow({1, 2, 3});
  ASSERT_OK_AND_ASSIGN(Window parsed,
                       ParseWindow(window_util::ToString(original)));
  EXPECT_EQ(window_util::ToString(original), window_util::ToString(parsed));
}

TEST_F(HloParserTest, ParseConvolutionDimensionNumbers) {
  const std::string original = "b0f_0io->b0f";
  ASSERT_OK_AND_ASSIGN(ConvolutionDimensionNumbers dnums,
                       ParseConvolutionDimensionNumbers(original));
  EXPECT_EQ(original, ConvolutionDimensionNumbersToString(dnums));
}

TEST_F(HloParserTest, ParseConvolutionDimensionNumbersWithUnknownDims) {
  const std::string original = "b0?f_?0?io->?b?0?f";
  ASSERT_OK_AND_ASSIGN(ConvolutionDimensionNumbers dnums,
                       ParseConvolutionDimensionNumbers(original));
  EXPECT_EQ(original, ConvolutionDimensionNumbersToString(dnums));
}

TEST_F(HloParserTest, ParseReplicaGroups) {
  const std::string original = "{{0,1},{2,3}}";
  ASSERT_OK_AND_ASSIGN(std::vector<ReplicaGroup> replica_groups,
                       ParseReplicaGroupsOnly(original));
  EXPECT_EQ(original, ReplicaGroupsToString(replica_groups));
}

TEST_F(HloParserTest, ParseReplicaGroupsV3) {
  const std::string original = "mesh['axis_0'=2,'axis_1'=2] {'axis_1'}";
  ASSERT_OK_AND_ASSIGN(std::vector<ReplicaGroup> replica_groups,
                       ParseReplicaGroupsOnly(original));
  // ParseReplicaGroupsOnly of mesh axes ['axis_0'=2, 'axis_1'=2] with axes
  // {'axis_1'} results in V1 replica groups {{0,1}, {2,3}}.
  EXPECT_EQ("{{0,1},{2,3}}", ReplicaGroupsToString(replica_groups));
}

TEST_F(HloParserTest, ParseReplicaGroupsSingleDevice) {
  const std::string original = "single_device[device_id=1] {}";
  ASSERT_OK_AND_ASSIGN(std::vector<ReplicaGroup> replica_groups,
                       ParseReplicaGroupsOnly(original));
  EXPECT_EQ("{{1}}", ReplicaGroupsToString(replica_groups));

  // Backward compatibility: parsing maximal_mesh
  ASSERT_OK_AND_ASSIGN(std::vector<ReplicaGroup> replica_groups_maximal,
                       ParseReplicaGroupsOnly("maximal_mesh[device_id=1] {}"));
  EXPECT_EQ("{{1}}", ReplicaGroupsToString(replica_groups_maximal));
}

TEST_F(HloParserTest, ParseDynamicReshapeMissingOperands) {
  const std::string original = R"(
HloModule test_module
ENTRY %test_entry () -> f32[10,20] {
  ROOT %dynamic-reshape = f32[10,20]{1,0} dynamic-reshape()
}
)";
  auto status = ParseAndReturnVerifiedModule(original).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("DynamicReshape requires at least one operand."));
}

TEST_F(HloParserTest, ParseReshapeElementCountMismatch) {
  // Regression test for https://github.com/openxla/xla/issues/46955: this
  // used to crash on a fatal CHECK instead of returning a parse error.
  const std::string original = R"(
HloModule test_module
ENTRY %test_entry {
  %a = f32[4,8] parameter(0)
  ROOT %result = f32[31] reshape(%a)
}
)";
  auto status = ParseAndReturnUnverifiedModule(original).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the same number of elements in result shape "
                        "f32[31] and operand shape f32[4,8]"));
}

TEST_F(HloParserTest, ParseDynamicReshapeElementCountMismatch) {
  const std::string original = R"(
HloModule test_module
ENTRY %test_entry {
  %a = f32[4,<=8] parameter(0)
  %size = s32[] parameter(1)
  ROOT %result = f32[4,<=7] dynamic-reshape(%a, %size, %size)
}
)";
  auto status = ParseAndReturnUnverifiedModule(original).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects the same number of elements in result shape "
                        "f32[4,<=7] and operand shape f32[4,<=8]"));
}

TEST_F(HloParserTest, ParseDynamicReshapeDimSizeOperandCountMismatch) {
  const std::string original = R"(
HloModule test_module
ENTRY %test_entry {
  %a = f32[4,<=8] parameter(0)
  %size = s32[] parameter(1)
  ROOT %result = f32[4,<=8] dynamic-reshape(%a, %size)
}
)";
  auto status = ParseAndReturnUnverifiedModule(original).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("expects one dim size operand per result dimension; "
                        "got 1 for 2 result dimensions"));
}

TEST_F(HloParserTest, ParseReshapeUnboundedDynamicOperandStillParses) {
  // An unbounded dynamic operand exempts the element-count check, matching
  // HloInstruction::CreateReshape and CreateFromProto.
  const std::string original = R"(
HloModule test_module
ENTRY %test_entry {
  %a = f32[?] parameter(0)
  ROOT %result = f32[3] reshape(%a)
}
)";
  EXPECT_OK(ParseAndReturnUnverifiedModule(original).status());
}

TEST_F(HloParserTest, ParseCollectiveDeviceListV1) {
  const std::string original = "{{0,1},{2,3}}";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       ParseCollectiveDeviceListBase(original));
  EXPECT_EQ(CollectiveDeviceListVersion::kListOfLists, device_list->version());
  EXPECT_EQ(original, device_list->ToString());
}

TEST_F(HloParserTest, ParseCollectiveDeviceListV2) {
  const std::string original = "[2,2]<=[4]";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       ParseCollectiveDeviceListBase(original));
  EXPECT_EQ(CollectiveDeviceListVersion::kIota, device_list->version());
  EXPECT_EQ(original, device_list->ToString());
}

TEST_F(HloParserTest, ParseCollectiveDeviceListV3) {
  const std::string original = "mesh['axis_0'=2,'axis_1'=2] {'axis_1'}";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CollectiveDeviceListBase> device_list,
                       ParseCollectiveDeviceListBase(original));
  EXPECT_EQ(CollectiveDeviceListVersion::kMeshAxes, device_list->version());
  EXPECT_EQ(original, device_list->ToString());
}

TEST_F(HloParserTest, ParsePaddingConfigNoInteriorPadding) {
  const std::string original = "0_1x2_3";
  ASSERT_OK_AND_ASSIGN(PaddingConfig dnums, ParsePaddingConfig(original));
  EXPECT_EQ(original, PaddingConfigToString(dnums));
}

TEST_F(HloParserTest, ParsePaddingConfigInteriorPadding) {
  const std::string original = "0_1_0x2_3_4";
  ASSERT_OK_AND_ASSIGN(PaddingConfig dnums, ParsePaddingConfig(original));
  EXPECT_EQ(original, PaddingConfigToString(dnums));
}

TEST_F(HloParserTest, ParsePaddingConfigInteriorPaddingImplicitZeroDim) {
  ASSERT_OK_AND_ASSIGN(PaddingConfig dnums, ParsePaddingConfig("0_1x2_3_4"));
  // The extra "_0" gets added to the canonical string because the other dim has
  // interior padding.
  EXPECT_EQ("0_1_0x2_3_4", PaddingConfigToString(dnums));
}

TEST_F(HloParserTest, NontupleInfeed) {
  const std::string original = R"(HloModule nontuple_infeed:
ENTRY nontuple_infeed {
  token0 = token[] after-all()
  ROOT infeed = pred[] infeed(token0)
})";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "infeed must have a non-empty tuple shape");
}

TEST(HloParserSingleOpTest, SingleOp) {
  const std::string text =
      "%multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, "
      "f32[2,4]{1,0} %x)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(1))));
}

TEST(HloParserSingleOpTest, SingleOpNoShapeProducesError) {
  const std::string text =
      "multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)";
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(text);
  ASSERT_TRUE(!module.status().ok());
  LOG(INFO) << "Status: " << module.status();
  EXPECT_THAT(module.status().ToString(),
              HasSubstr("expects '=' in instruction"));
}

TEST(HloParserSingleOpTest, SingleOpNoOperandShapesProducesError) {
  const std::string text = "%multiply = f32[2,4]{1,0} multiply(%broadcast, %x)";
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(text);
  ASSERT_TRUE(!module.status().ok());
  LOG(INFO) << "Status: " << module.status();
  EXPECT_THAT(module.status().ToString(),
              HasSubstr("Operand had no shape in HLO text"));
}

TEST(HloParserSingleOpTest, SingleOpNoNames) {
  const std::string text =
      "%multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0}, f32[2,4]{1,0})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(1))));
}

TEST(HloParserSingleOpTest, SingleOpWithControlPredecessors) {
  const std::string text =
      "%multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, "
      "f32[2,4]{1,0} %x), control-predecessors={%control_pred, %x}";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  const HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(1))));
  ASSERT_EQ(root->control_predecessors().size(), 2);
  EXPECT_EQ(root->control_predecessors()[0]->name(), "control_pred");
  EXPECT_EQ(root->control_predecessors()[1]->name(), "x");
}

TEST(HloParserSingleOpTest, SkipStackFrameIndex) {
  const std::string text = R"(HloModule m, entry_computation_layout={()->pred[]}

FileNames
1 "<embedded module>"
2 "experimental/module.py"
3 "yet/another/test.py"

FunctionNames
1 "main"
2 "method"

FileLocations
1 {file_name_id=1 function_name_id=1 line=153 end_line=153 column=2 end_column=31}
2 {file_name_id=3 function_name_id=2 line=35 end_line=35 column=2 end_column=24}
3 {file_name_id=2 function_name_id=2 line=83 end_line=83 column=2 end_column=15}

StackFrames
1 {file_location_id=1 parent_frame_id=1}
2 {file_location_id=2 parent_frame_id=2}


ENTRY %constant_pred () -> pred[] {
  ROOT %constant = pred[] constant(true), metadata={op_type="const" op_name="opname" stack_frame_id=1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  HloPrintOptions options = HloPrintOptions::Canonical();
  options.set_print_metadata(false);
  EXPECT_EQ(module->ToString(options),
            R"(HloModule m, entry_computation_layout={()->pred[]}

ENTRY constant_pred {
  ROOT tmp_0 = pred[] constant(true)
}

)");
}

TEST(HloParserSingleOpTest, CanonicalOp) {
  const std::string text =
      "f32[2,4]{1,0} multiply(f32[2,4]{1,0}, f32[2,4]{1,0})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(1))));
  EXPECT_EQ(
      computation->root_instruction()->ToString(HloPrintOptions::Canonical()),
      text);
}

TEST(HloParserSingleOpTest, CanonicalOpWithNested) {
  const std::string text =
      R"(f32[5,20]{1,0} while(f32[5,10]{1,0}), condition=
{
  tmp_0 = f32[5,10]{1,0} parameter(0)
  tmp_1 = f32[20,10]{1,0} parameter(1)
  ROOT tmp_2 = f32[5,20]{1,0} fusion(f32[5,10]{1,0} tmp_0, f32[20,10]{1,0} tmp_1), kind=kLoop, calls=
  {
    tmp_0 = f32[5,10]{1,0} parameter(0)
    tmp_1 = f32[20,10]{1,0} parameter(1)
    tmp_2 = f32[10,20]{1,0} transpose(f32[20,10]{1,0} tmp_1), dimensions={1,0}
    ROOT tmp_3 = f32[5,20]{1,0} dot(f32[5,10]{1,0} tmp_0, f32[10,20]{1,0} tmp_2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
}, body=
{
  tmp_0 = f32[5,10]{1,0} parameter(0)
  tmp_1 = f32[20,10]{1,0} parameter(1)
  ROOT tmp_2 = f32[5,20]{1,0} fusion(f32[5,10]{1,0} tmp_0, f32[20,10]{1,0} tmp_1), kind=kLoop, calls=
  {
    tmp_0 = f32[5,10]{1,0} parameter(0)
    tmp_1 = f32[20,10]{1,0} parameter(1)
    tmp_2 = f32[10,20]{1,0} transpose(f32[20,10]{1,0} tmp_1), dimensions={1,0}
    ROOT tmp_3 = f32[5,20]{1,0} dot(f32[5,10]{1,0} tmp_0, f32[10,20]{1,0} tmp_2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_EQ(
      computation->root_instruction()->ToString(HloPrintOptions::Canonical()),
      text);
}

TEST(HloParserSingleOpTest, CanonicalOpIndexedConditionalInlinedBranches) {
  const std::string text =
      R"(f32[5,10]{1,0} conditional(s32[], f32[5,10]{1,0}, f32[5,10]{1,0}, f32[5,10]{1,0}), branch_computations={
{
  tmp_0 = f32[5,10]{1,0} parameter(0)
  ROOT tmp_1 = f32[5,10]{1,0} ceil(f32[5,10]{1,0} tmp_0)
},
{
  tmp_0 = f32[5,10]{1,0} parameter(0)
  ROOT tmp_1 = f32[5,10]{1,0} floor(f32[5,10]{1,0} tmp_0)
},
{
  tmp_0 = f32[5,10]{1,0} parameter(0)
  ROOT tmp_1 = f32[5,10]{1,0} copy(f32[5,10]{1,0} tmp_0)
}
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_EQ(
      computation->root_instruction()->ToString(HloPrintOptions::Canonical()),
      text);
}

TEST(HloParserSingleOpTest, SingleOpWithNested) {
  const std::string text =
      R"(%fusion = f32[3,2,1,1]{3,2,1,0} fusion(f32[3,2,1,1]{3,2,1,0} %p0, f32[2]{0} %p1), kind=kLoop, calls=
{
  %param_0 = f32[3,2,1,1]{3,2,1,0} parameter(0)
  %param_1 = f32[2]{0} parameter(1)
  %broadcast = f32[3,2,1,1]{3,2,1,0} broadcast(f32[2]{0} %param_1), dimensions={1}
  ROOT %subtract = f32[3,2,1,1]{3,2,1,0} subtract(f32[3,2,1,1]{3,2,1,0} %param_0, f32[3,2,1,1]{3,2,1,0} %broadcast)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Op()
                             .WithOpcode(HloOpcode::kFusion)
                             .WithNumOperands(2)
                             .WithOperand(0, m::Parameter(0))
                             .WithOperand(1, m::Parameter(1))));
}

TEST(HloParserSingleOpTest, SingleOpWithNested_DoesNotExist) {
  const std::string text =
      R"(reduce = f32[] reduce(f32[10], f32[]), dimensions={1}, to_apply=
{
  result = f32[] add(f32[] x, f32[] y)
})";
  auto status = ParseAndReturnUnverifiedModule(text).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("does not exist: x"));
}

TEST(HloParserSingleOpTest, SingleOpWithNested_NoLhs) {
  const std::string text =
      R"(reduce = f32[] reduce(f32[10], f32[]), dimensions={1}, to_apply=
{
  f32[] add(f32[] x, f32[] y)
})";
  auto status = ParseAndReturnUnverifiedModule(text).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("expects name"));
}

TEST(HloParserSingleOpTest, SingleOpWithNested_NoOperandName) {
  const std::string text =
      R"(reduce = f32[] reduce(f32[10], f32[]), dimensions={1}, to_apply=
{
  result = f32[] add(f32[], f32[])
})";
  auto status = ParseAndReturnUnverifiedModule(text).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("expects name"));
}

TEST(HloParserSingleOpTest, ConvolutionTrivialFeatureGroupCount) {
  const std::string text =
      R"(%convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convolution(m::Parameter(0), m::Parameter(1))));
  auto* convolution =
      Cast<HloConvolutionInstruction>(computation->root_instruction());
  EXPECT_EQ(convolution->feature_group_count(), 1);
}

TEST(HloParserSingleOpTest, ConvolutionWithKind) {
  const std::string text =
      R"(%convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, convolution_kind=fprop)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  auto* convolution =
      Cast<HloConvolutionInstruction>(computation->root_instruction());
  EXPECT_EQ(convolution->convolution_kind(), CONVOLUTION_KIND_FPROP);
}

TEST(HloParserSingleOpTest, ConvolutionWithAlgorithm) {
  const std::string text =
      R"(%convolution = f32[1,2,1]{2,0,1} convolution(f32[1,2,1]{2,0,1} %copy, f32[1,1,1]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, algorithm=dot_bf16_bf16_f32)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));
  const HloComputation* computation = module->entry_computation();
  ASSERT_NE(computation, nullptr);
  auto* convolution =
      Cast<HloConvolutionInstruction>(computation->root_instruction());
  EXPECT_EQ(convolution->precision_config().algorithm(),
            PrecisionConfig::ALG_DOT_BF16_BF16_F32);
}

TEST(HloParserSingleOpTest, MultipleOpsProducesError) {
  const std::string text = R"(
    param = f32[2,5,1,3] parameter(0)
    transpose = f32[1,5,2,3] transpose(param), dimensions={2,1,0,3}
  )";
  auto status = ParseAndReturnUnverifiedModule(text).status();
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Expected eof"));
}

TEST_F(HloParserTest, IsScheduledIsFalse) {
  const std::string text = R"(
HloModule axpy_module, is_scheduled=false

ENTRY %axpy.v5 (alpha: f32[], x: f32[2,4], y: f32[2,4]) -> f32[2,4] {
  %alpha = f32[] parameter(0)
  %broadcast = f32[2,4]{1,0} broadcast(f32[] %alpha), dimensions={}
  %x = f32[2,4]{1,0} parameter(1)
  %multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)
  %y = f32[2,4]{1,0} parameter(2)
  ROOT %add = f32[2,4]{1,0} add(f32[2,4]{1,0} %multiply, f32[2,4]{1,0} %y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  ASSERT_FALSE(module->has_schedule());
}

TEST_F(HloParserTest, IsScheduledNotPresent) {
  const std::string text = R"(
HloModule axpy_module

ENTRY %axpy.v5 (alpha: f32[], x: f32[2,4], y: f32[2,4]) -> f32[2,4] {
  %alpha = f32[] parameter(0)
  %broadcast = f32[2,4]{1,0} broadcast(f32[] %alpha), dimensions={}
  %x = f32[2,4]{1,0} parameter(1)
  %multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)
  %y = f32[2,4]{1,0} parameter(2)
  ROOT %add = f32[2,4]{1,0} add(f32[2,4]{1,0} %multiply, f32[2,4]{1,0} %y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  ASSERT_FALSE(module->has_schedule());
}

TEST_F(HloParserTest, IsScheduledIsTrue) {
  const std::string text = R"(
HloModule axpy_module, is_scheduled=true

ENTRY %axpy.v5 (alpha: f32[], x: f32[2,4], y: f32[2,4]) -> f32[2,4] {
  %alpha = f32[] parameter(0)
  %broadcast = f32[2,4]{1,0} broadcast(f32[] %alpha), dimensions={}
  %x = f32[2,4]{1,0} parameter(1)
  %multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)
  %y = f32[2,4]{1,0} parameter(2)
  ROOT %add = f32[2,4]{1,0} add(f32[2,4]{1,0} %multiply, f32[2,4]{1,0} %y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  ASSERT_TRUE(module->has_schedule());
  ASSERT_OK(module->schedule().Verify());
  EXPECT_EQ(module->schedule().sequences().size(), 1);
  ASSERT_TRUE(
      module->schedule().is_computation_scheduled(module->entry_computation()));
  EXPECT_THAT(
      module->schedule().sequence(module->entry_computation()).instructions(),
      ElementsAre(GmockMatch(m::Parameter()), GmockMatch(m::Broadcast()),
                  GmockMatch(m::Parameter()), GmockMatch(m::Multiply()),
                  GmockMatch(m::Parameter()), GmockMatch(m::Add())));
}

TEST_F(HloParserTest, IsScheduledIsTrueDifferentOrder) {
  // As above but in with a different schedule order.
  const std::string text = R"(
HloModule axpy_module, is_scheduled=true

ENTRY %axpy.v5 (alpha: f32[], x: f32[2,4], y: f32[2,4]) -> f32[2,4] {
  %alpha = f32[] parameter(0)
  %x = f32[2,4]{1,0} parameter(1)
  %y = f32[2,4]{1,0} parameter(2)
  %broadcast = f32[2,4]{1,0} broadcast(f32[] %alpha), dimensions={}
  %multiply = f32[2,4]{1,0} multiply(f32[2,4]{1,0} %broadcast, f32[2,4]{1,0} %x)
  ROOT %add = f32[2,4]{1,0} add(f32[2,4]{1,0} %multiply, f32[2,4]{1,0} %y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  ASSERT_TRUE(module->has_schedule());
  ASSERT_OK(module->schedule().Verify());
  EXPECT_EQ(module->schedule().sequences().size(), 1);
  ASSERT_TRUE(
      module->schedule().is_computation_scheduled(module->entry_computation()));
  EXPECT_THAT(
      module->schedule().sequence(module->entry_computation()).instructions(),
      ElementsAre(GmockMatch(m::Parameter()), GmockMatch(m::Parameter()),
                  GmockMatch(m::Parameter()), GmockMatch(m::Broadcast()),
                  GmockMatch(m::Multiply()), GmockMatch(m::Add())));
}

TEST_F(HloParserTest, CustomCallWrongNumberofOperandConstraints) {
  const std::string original =
      R"(HloModule CustomCallWrongNumberofOperandConstraints

ENTRY %CustomCallWrongNumberofOperandConstraints (p0: f32[42,2,3], p1: f32[123,4]) -> f32[1,2,3] {
  %p0 = f32[42,2,3]{0,1,2} parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = f32[1,2,3]{0,1,2} custom-call(f32[42,2,3]{0,1,2} %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", operand_layout_constraints={f32[42,2,3]{0,1,2}}
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Expected 2 operand layout constraints, 1 given");
}

TEST_F(HloParserTest, CustomCallIncompatibleOperandConstraints) {
  const std::string original =
      R"(HloModule CustomCallIncompatibleOperandConstraints

ENTRY %CustomCallIncompatibleOperandConstraints (p0: f32[42,2,3], p1: f32[123,4]) -> f32[1,2,3] {
  %p0 = f32[42,2,3]{0,1,2} parameter(0)
  %p1 = f32[123,4]{0,1} parameter(1)
  ROOT %custom-call = f32[1,2,3]{0,1,2} custom-call(f32[42,2,3]{0,1,2} %p0, f32[123,4]{0,1} %p1), custom_call_target="baz", operand_layout_constraints={f32[42,2,3]{0,1,2}, f32[555,5]{1,0}}
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "operand 1 is not compatible with operand shape");
}

TEST_F(HloParserTest, CustomCallWithNonexistentVersion) {
  const std::string original = R"(HloModule custom_call

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call.1 = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo", api_version=API_VERSION_THAT_DOESNT_EXIST
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Unknown API version");
}

TEST_F(HloParserTest, CustomCallWithUnspecifiedVersion) {
  const std::string original = R"(HloModule custom_call

ENTRY %CustomCall () -> f32[1,2,3] {
  %constant = f32[1]{0} constant({12345})
  ROOT %custom-call.1 = f32[1,2,3]{0,2,1} custom-call(f32[1]{0} %constant), custom_call_target="foo", api_version=API_VERSION_UNSPECIFIED
}

)";
  ExpectHasSubstr(ParseAndReturnUnverifiedModule(original).status().message(),
                  "Invalid API version");
}

TEST_F(HloParserTest, DesugarParsingTest_CustomCall_LateBinding) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = s32[1024] parameter(0)
  p1 = s32[] parameter(1)
  cc-start = ((), (), s32[]) custom-call-start(),
                             custom_call_target="foo",
                             async_execution_thread="parallel_thread"
  cc-update = ((s32[1024], s32[]), s32[1024], s32[])
              custom-call-update(cc-start, p0, p1)
  ROOT cc-done = s32[1024] custom-call-done(cc-update)
}
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 3);
  auto called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CustomCall_Incomplete_Chain) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT %cc-start = ((), (), s32[]) custom-call-start(), custom_call_target="foo"
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* cc_start = module->entry_computation()->root_instruction();
  EXPECT_EQ(cc_start->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(cc_start->operand_count(), 0);
  HloComputation* called_computation = cc_start->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 0);
  EXPECT_EQ(called_computation->root_instruction()->operand_count(), 0);
}

TEST_F(HloParserTest, AllowShapeWhitespace) {
  const std::string text = R"(
HloModule module

ENTRY entry {
  ROOT root = f32[ 1, 2,3, 4, 5]{0, 1, 2,3, 4 } parameter(0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
}

TEST_F(HloParserTest, ShapeMismatchInOperand) {
  const std::string text = R"(
HloModule foobar

ENTRY %entrycomp (p: f32[2,2]) -> f32[2,2] {
  %p = f32[2,2] parameter(0)
  %constant.1 = f32[2,2] constant({{1, 2}, {3, 4}})
  ROOT %add.1 = f32[2,2] add(f32[2,2] %p, f32[2,5] %constant.1)
}
)";

  ExpectHasSubstr(ParseAndReturnUnverifiedModule(text).status().message(),
                  "The declared operand shape f32[2,5]{1,0} is not compatible"
                  " with the shape of the operand instruction f32[2,2]{1,0}.");
}

TEST_F(HloParserTest, ParseShapeStringR2F32) {
  std::string shape_string = "f32[123,456]";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShape(F32, {123, 456});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseShapeStringUnbounded) {
  std::string shape_string = "f32[?,784]";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected =
      ShapeUtil::MakeShape(F32, {Shape::kUnboundedSize, 784}, {true, false});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseShapeStringTupleOfArrays) {
  std::string shape_string = "(f32[1572864],s8[5120,1024])";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected =
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {1572864}),
                                 ShapeUtil::MakeShape(S8, {5120, 1024})});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseShapeStringNestedTuple) {
  std::string shape_string = "(f32[1],(f32[2], token[]), opaque[], f32[3])";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeTupleShape({
      ShapeUtil::MakeShape(F32, {1}),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(F32, {2}), ShapeUtil::MakeTokenShape()}),
      ShapeUtil::MakeOpaqueShape(),
      ShapeUtil::MakeShape(F32, {3}),
  });
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseShapeStringWithLayout) {
  std::string shape_string = "f32[123,456]{0,1}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(F32, {123, 456}, {0, 1});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseShapeStringWithTilingLayout) {
  // One tile.
  std::string shape_string = "f32[123,456]{0,1:T(2,128)}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(F32, {123, 456}, {0, 1},
                                                       {Tile({2, 128})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Tile with negative dimension size for combining dimensions.
  shape_string = "f32[123,456,789]{0,1,2:T(2, * , 128)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {123, 456, 789}, {0, 1, 2},
      {Tile({2, Tile::kCombineDimension, 128})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Two tiles.
  shape_string = "bf16[123,456,789]{2,1,0:T(2,*,128)(2,1)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {123, 456, 789}, {2, 1, 0},
      {Tile({2, Tile::kCombineDimension, 128}), Tile({2, 1})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Tile with matching dimension ('d').
  shape_string = "bf16[123,456]{1,0:T(d,128)(2,1)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(
      BF16, {123, 456}, {1, 0},
      {Tile({Tile::kMatchDimension, 128}), Tile({2, 1})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Wrong minor_to_major.
  shape_string = "f32[123,456,789]{1:T(2, * , 128)}";
  auto result = ParseShape(shape_string);
  ExpectHasSubstr(result.status().message(),
                  "Dimensions size is 3, but minor to major size is 1.");
}

TEST_F(HloParserTest, ParseShapeStringWithElementSizeInBits) {
  // Tile, element size, and memory space.
  std::string shape_string = "s4[123,456]{1,0:T(2,128)E(4)}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(S4, {123, 456}, {1, 0},
                                                       {Tile({2, 128})}, 1, 4);
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);
}

TEST_F(HloParserTest, ParseShapeStringWithMemorySpaceLayout) {
  // Tile, element size, and memory space.
  std::string shape_string = "pred[123,456]{1,0:T(2,128)S(3)}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(
      PRED, {123, 456}, {1, 0}, {Tile({2, 128})}, 1, 0, 3);
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Element size and memory space.
  shape_string = "pred[123,456]{1,0:S(3)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(PRED, {123, 456}, {1, 0}, {},
                                                 1, 0, 3);
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Memory space only.
  shape_string = "pred[123,456]{1,0:S(3)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(PRED, {123, 456}, {1, 0}, {},
                                                 1, 0, 3);
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);
}

TEST_F(HloParserTest, ParseShapeStringWithDynamicShapeMetadataPrefix) {
  // Tile, element size, and memory space.
  std::string shape_string = "f32[123,456]{1,0:T(16,128)M(1024)}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(F32, {123, 456}, {1, 0},
                                                       {Tile({16, 128})});
  expected.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(1024);
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);
}

TEST_F(HloParserTest, ParseShapeStringWithSplitConfigLayout) {
  // Tile, memory space, and split config.
  std::string shape_string = "pred[123,456]{1,0:T(2,128)S(3)SC(1:200)}";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShapeWithDenseLayout(
      PRED, {123, 456}, {1, 0}, {Tile({2, 128})}, 1, 0, 3,
      {SplitConfig(1, {200})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Memory space and split config.
  shape_string = "pred[123,456]{1,0:S(3)SC(0:10)(1:4,5)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(
      PRED, {123, 456}, {1, 0}, {}, 1, 0, 3,
      {SplitConfig(0, {10}), SplitConfig(1, {4, 5})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);

  // Split config only.
  shape_string = "pred[123,456]{1,0:SC(1:50,200)}";
  ASSERT_OK_AND_ASSIGN(actual, ParseShape(shape_string));
  expected = ShapeUtil::MakeShapeWithDenseLayout(
      PRED, {123, 456}, {1, 0}, {}, 1, 0, 0, {SplitConfig(1, {50, 200})});
  EXPECT_EQ(expected, actual)
      << "expected: " << ShapeUtil::HumanStringWithLayout(expected)
      << "actual:   " << ShapeUtil::HumanStringWithLayout(actual);
}

TEST_F(HloParserTest, ParseOpaqueType) {
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape("opaque[]"));
  Shape expected = ShapeUtil::MakeOpaqueShape();
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseTokenType) {
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape("token[]"));
  Shape expected = ShapeUtil::MakeTokenShape();
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseInvalidShapeString) {
  std::string shape_strings[] = {"f32[123,456]foobar{0,1}", "f32[123,456]{foo}",
                                 "f32[123,456]dense{foo}"};
  for (const std::string& shape_string : shape_strings) {
    absl::StatusOr<Shape> result = ParseShape(shape_string);
    ASSERT_FALSE(result.ok()) << "shape: " << shape_string;
  }
}

TEST_F(HloParserTest, ParseDynamicArray) {
  std::string shape_string = "f32[123,<=456]";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeShape(F32, {123, 456}, {false, true});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseDynamicTuple) {
  std::string shape_string = "(f32[42], u32[<=123,<=456])";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {42}),
       ShapeUtil::MakeShape(U32, {123, 456}, {true, true})});
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, NegativeParameterNumber) {
  const std::string hlo_string = "par0 = f32[3,5] parameter(-1)";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  ASSERT_FALSE(result.status().ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("parameter number must be >= 0"));
}

TEST_F(HloParserTest, DuplicateParameterNumberIsDetected) {
  const std::string kHloString = R"(
  ENTRY e {
    a = s8[] parameter(0)
    b = s8[] parameter(0)
    ROOT a = s8[] add(a, b)
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(kHloString);
  ASSERT_FALSE(result.status().ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("Duplicate parameter number 0"));
}

TEST_F(HloParserTest, WrongNumberOfParameterLeafBuffersInReplication) {
  const std::string hlo_string =
      "par0 = (f32[3,5], f32[]) parameter(0), "
      "parameter_replication={true,false,true}";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  ASSERT_FALSE(result.status().ok());
  EXPECT_THAT(result.status().message(),
              HasSubstr("parameter has 2 leaf buffers, but "
                        "parameter_replication has 3 elements"));
}

TEST_F(HloParserTest, CheckIndexedConditionalDimension) {
  const char* const hlo_string = R"(
  HloModule Module

  branch0 {
    tparam = f32[4] parameter(0)
    ROOT tgte1 = f32[4] ceil(tparam)
  }

  branch1 {
    fparam = f32[4] parameter(0)
    ROOT fgte1 = f32[4] floor(fparam)
  }

  ENTRY entry {
    p0 = f32[4] parameter(0)
    b0 = s32[2] parameter(1)
    ROOT conditional = f32[4] conditional(b0, p0, p0),
      branch_computations={branch0, branch1}
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(),
              HasSubstr("The first operand must be a scalar"));
}

TEST_F(HloParserTest, CheckIndexedConditionalElementType) {
  const char* const hlo_string = R"(
  HloModule Module

  branch0 {
    tparam = f32[4] parameter(0)
    ROOT tgte1 = f32[4] ceil(tparam)
  }

  branch1 {
    fparam = f32[4] parameter(0)
    ROOT fgte1 = f32[4] floor(fparam)
  }

  ENTRY entry {
    p0 = f32[4] parameter(0)
    b0 = f32[] parameter(1)
    ROOT conditional = f32[4] conditional(b0, p0, p0),
      branch_computations={branch0, branch1}
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(),
              HasSubstr("The first operand must be a scalar of PRED or S32"));
}

TEST_F(HloParserTest,
       CheckPredicatedConditionalRequiresTrueAndFalseComputation) {
  const char* const hlo_string = R"(
  HloModule Module

  branch0 {
    tparam = f32[4] parameter(0)
    ROOT tgte1 = f32[4] ceil(tparam)
  }

  branch1 {
    fparam = f32[4] parameter(0)
    ROOT fgte1 = f32[4] floor(fparam)
  }

  ENTRY entry {
    p0 = f32[4] parameter(0)
    b0 = pred[] parameter(1)
    ROOT conditional = f32[4] conditional(b0, p0, p0),
      branch_computations={branch0, branch1}
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(),
              HasSubstr("unexpected attribute \"branch_computations\""));
}

// Result shape inference tests cases.
TEST_F(HloParserTest, InferUnaryShape) {
  constexpr char text[] = R"(HloModule InferUnaryShapeTest
ENTRY InferUnaryShape {
  a = f32[2,10]{1,0} parameter(0)
  ROOT v = abs(a)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
}

TEST_F(HloParserTest, InferBinaryShape) {
  constexpr char text[] = R"(HloModule InferBinaryShapeTest
ENTRY InferBinaryShape {
  a = f32[2,10]{1,0} parameter(0)
  b = f32[2,10]{1,0} parameter(1)
  ROOT sum = add(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_TRUE(ShapeUtil::Equal(
      module->entry_computation()->ComputeProgramShape().result(),
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 10}, {1, 0})));
}

TEST_F(HloParserTest, InferTernaryShape) {
  constexpr char text[] = R"(HloModule InferTernaryShapeTest
ENTRY InferTernaryShape {
  p = pred[] constant(true)
  f = s32[] constant(-42)
  t = s32[] constant(42)
  ROOT select = select(p, f, t)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_TRUE(ShapeUtil::Equal(
      module->entry_computation()->ComputeProgramShape().result(),
      ShapeUtil::MakeScalarShape(S32)));
}

TEST_F(HloParserTest, TupleTypo) {
  constexpr char text[] = R"(HloModule TupleTypoTest
ENTRY TupleTypo {
  pow = s32[] constant(42)
  ROOT v = (s32[]) tuple(power)
}
)";
  auto result = ParseAndReturnVerifiedModule(text);
  EXPECT_THAT(result.status(),
              absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                                     HasSubstr("instruction does not exist")));
}

TEST_F(HloParserTest, InferDotShape) {
  constexpr char text[] = R"(HloModule InferDotShapeTest
ENTRY InferDotShape {
  a = f32[2,10]{1,0} parameter(0)
  b = f32[10,2]{1,0} parameter(1)
  ROOT dot = dot(a, b), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={1}, rhs_contracting_dims={0}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_TRUE(ShapeUtil::Equal(
      module->entry_computation()->ComputeProgramShape().result(),
      ShapeUtil::MakeShape(F32, {2}, {0})));
}

TEST_F(HloParserTest, InferTupleShape) {
  constexpr char text[] = R"(HloModule InferTupleShapeTest
ENTRY InferTupleShape () -> s32[2,3] {
  c0 = f32[3]{0} constant({1, 2, 3})
  c1 = s32[2,3]{1,0} constant({ { 1, 2, 3 }, { 4, 5, 6 } })
  tuple = tuple(c0, c1)
  ROOT get = get-tuple-element(tuple), index=1, sharding={maximal device=0}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_TRUE(ShapeUtil::Equal(
      module->entry_computation()->ComputeProgramShape().result(),
      ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 3}, {1, 0})));
}

TEST_F(HloParserTest, InferShapeMixedExplicitShape) {
  constexpr char text[] = R"(HloModule InferUnaryShapeTest
Negate {
  x = f32[] parameter(0)
  ROOT negate = negate(x)
}

Identity {
  y = f32[] parameter(0)
  ROOT copy = copy(y)
}

ENTRY InferUnaryShape {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  p = pred[] parameter(2)
  c = f32[] add(a, b)
  ROOT conditional = conditional(p, a, c), true_computation=Negate, false_computation=Identity
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_TRUE(ShapeUtil::Equal(
      module->entry_computation()->ComputeProgramShape().result(),
      ShapeUtil::MakeScalarShape(F32)));
}

TEST_F(HloParserTest, CheckAliasPassthroughParams) {
  const char* const hlo_string = R"(
HloModule TestModule, alias_passthrough_params=true

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_TRUE(result.value()->config().alias_passthrough_params());
}

TEST_F(HloParserTest, CheckReplicaCount) {
  const char* const hlo_string = R"(
HloModule TestModule, replica_count=5

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(result.value()->config().replica_count(), 5);
}

TEST_F(HloParserTest, CheckNumPartitions) {
  const char* const hlo_string = R"(
HloModule TestModule, num_partitions=3

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(result.value()->config().num_partitions(), 3);
  EXPECT_TRUE(result.value()->config().use_spmd_partitioning());
}

TEST_F(HloParserTest, CheckFrontendAttributes) {
  const char* const hlo_string = R"(
HloModule TestModule, frontend_attributes={attr_name="attr_value"}

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(result.value()->frontend_attributes().map().size(), 1);
  EXPECT_EQ(result.value()->frontend_attributes().map().begin()->first,
            "attr_name");
  EXPECT_EQ(result.value()->frontend_attributes().map().begin()->second,
            "attr_value");
}

TEST_F(HloParserTest, CheckAllowSpmdShardingPropagationToParameters) {
  const char* const hlo_string = R"(
HloModule TestModule, allow_spmd_sharding_propagation_to_parameters=true

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ((*result)
                ->config()
                .allow_spmd_sharding_propagation_to_parameters()
                .size(),
            1);
  EXPECT_TRUE(
      (*result)->config().allow_spmd_sharding_propagation_to_parameters()[0]);
}

TEST_F(HloParserTest, CheckAllowSpmdShardingPropagationToParametersVec) {
  const char* const hlo_string = R"(
HloModule TestModule, allow_spmd_sharding_propagation_to_parameters={true,false}

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ((*result)
                ->config()
                .allow_spmd_sharding_propagation_to_parameters()
                .size(),
            2);
  EXPECT_TRUE(
      (*result)->config().allow_spmd_sharding_propagation_to_parameters()[0]);
  EXPECT_FALSE(
      (*result)->config().allow_spmd_sharding_propagation_to_parameters()[1]);
}

TEST_F(HloParserTest, CheckAllowSpmdShardingPropagationToOutput) {
  const char* const hlo_string = R"(
HloModule TestModule, allow_spmd_sharding_propagation_to_output=true

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(
      (*result)->config().allow_spmd_sharding_propagation_to_output().size(),
      1);
  EXPECT_TRUE(
      (*result)->config().allow_spmd_sharding_propagation_to_output()[0]);
}

TEST_F(HloParserTest, CheckAllowSpmdShardingPropagationToOutputVec) {
  const char* const hlo_string = R"(
HloModule TestModule, allow_spmd_sharding_propagation_to_output={true,false}

ENTRY TestComputation {
    p0 = f16[2048,1024] parameter(0)
    p1 = f16[2048,1024] parameter(1)
    ROOT root = (f16[2048,1024], f16[2048,1024]) tuple(p0, p1)
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  TF_EXPECT_OK(result.status());
  EXPECT_EQ(
      (*result)->config().allow_spmd_sharding_propagation_to_output().size(),
      2);
  EXPECT_TRUE(
      (*result)->config().allow_spmd_sharding_propagation_to_output()[0]);
  EXPECT_FALSE(
      (*result)->config().allow_spmd_sharding_propagation_to_output()[1]);
}

TEST_F(HloParserTest, NestedBroadcastWithoutDimensionsAttribute) {
  const char* const hlo_string = R"(
HloModule test
ENTRY test {
    ROOT root = sqrt(f32[10,10] broadcast(f32[10] parameter(0)))
}
)";
  auto result = ParseAndReturnVerifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(), HasSubstr("dimensions"));
}

TEST_F(HloParserTest, InvalidDimLevelType) {
  const std::string original = R"(HloModule test

ENTRY test {
  ROOT root = f32[10,10]{1,0:D(X,C)} parameter(0)
})";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(original).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("expected a DimLevelType abbreviation")));
}

TEST_F(HloParserTest, RejectDensePhysicalShape) {
  const std::string original = R"(HloModule test

ENTRY test {
  ROOT root = f32[10,10]{1,0:T(128,8)P(f32[10,10])} parameter(0)
})";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(original).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "Layout has physical shape, but is not for a sparse array")));
}

TEST_F(HloParserTest, ParseSingleComputation) {
  const std::string original = R"(
test {
  ROOT root =  f32[1,64,10,128]{1,0,2,3} parameter(0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(original));
  EXPECT_TRUE(module->entry_computation()
                  ->ComputeProgramShape()
                  .parameters()[0]
                  .has_layout());
  EXPECT_TRUE(
      module->entry_computation()->ComputeProgramShape().result().has_layout());
  EXPECT_EQ(module->entry_computation()
                ->ComputeProgramShape()
                .parameters()[0]
                .layout(),
            Layout({1, 0, 2, 3}));
  EXPECT_EQ(
      module->entry_computation()->ComputeProgramShape().result().layout(),
      Layout({1, 0, 2, 3}));
}

TEST_F(HloParserTest, ParseComputationNameClosingBrace) {
  const std::string original = R"(
test {
  ROOT root =  f32[1,64,10,128]{1,0,2,3} parameter(0)
} // test
)";
  EXPECT_TRUE(ParseAndReturnUnverifiedModule(original).ok());
}

TEST_F(HloParserTest, ParseSingleEntryComputation) {
  const std::string original = R"(
ENTRY test {
  ROOT root =  f32[1,64,10,128]{1,0,2,3} parameter(0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(original));
  EXPECT_TRUE(module->entry_computation()
                  ->ComputeProgramShape()
                  .parameters()[0]
                  .has_layout());
  EXPECT_TRUE(
      module->entry_computation()->ComputeProgramShape().result().has_layout());
  EXPECT_EQ(module->entry_computation()
                ->ComputeProgramShape()
                .parameters()[0]
                .layout(),
            Layout({1, 0, 2, 3}));
  EXPECT_EQ(
      module->entry_computation()->ComputeProgramShape().result().layout(),
      Layout({1, 0, 2, 3}));
}

TEST_F(HloParserTest, ParseMultiComputations) {
  const std::string original = R"(
comp1 {
  ROOT root =  f32[1,64,10,128]{3,2,1,0} parameter(0)
}
comp2 {
  ROOT root =  f32[1,64,10,128]{1,0,2,3} parameter(0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(original));
  EXPECT_TRUE(module->entry_computation()
                  ->ComputeProgramShape()
                  .parameters()[0]
                  .has_layout());
  EXPECT_TRUE(
      module->entry_computation()->ComputeProgramShape().result().has_layout());
  EXPECT_EQ(module->entry_computation()
                ->ComputeProgramShape()
                .parameters()[0]
                .layout(),
            Layout({1, 0, 2, 3}));
  EXPECT_EQ(
      module->entry_computation()->ComputeProgramShape().result().layout(),
      Layout({1, 0, 2, 3}));
}

TEST_F(HloParserTest, ParseMultiComputationsWithEntry) {
  const std::string original = R"(
ENTRY comp1 {
  ROOT root =  f32[1,64,10,128]{1,0,2,3} parameter(0)
}
comp2 {
  ROOT root =  f32[1,64,10,128]{3,2,1,0} parameter(0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(original));
  EXPECT_TRUE(module->entry_computation()
                  ->ComputeProgramShape()
                  .parameters()[0]
                  .has_layout());
  EXPECT_TRUE(
      module->entry_computation()->ComputeProgramShape().result().has_layout());
  EXPECT_EQ(module->entry_computation()
                ->ComputeProgramShape()
                .parameters()[0]
                .layout(),
            Layout({1, 0, 2, 3}));
  EXPECT_EQ(
      module->entry_computation()->ComputeProgramShape().result().layout(),
      Layout({1, 0, 2, 3}));
}

// Note that nontrivial async op is not legal semantics and should be rejected
// by HloVerifier, but illegal modules should still be inspectable during
// debugging.
TEST_F(HloParserTest, NontrivialAsyncOpRoundTrip) {
  const std::string original = R"(
HloModule module

%async_wrapped {
  %async_param.1 = s32[1024]{0} parameter(0)
  %copy = s32[1024]{0} copy(s32[1024]{0} %async_param.1)
  %async_param.2 = s32[256]{0} parameter(1)
  %async_param.3 = s32[] parameter(2)
  ROOT %dus = s32[1024]{0} dynamic-update-slice(s32[1024]{0} %copy, s32[256]{0} %async_param.2, s32[] %async_param.3)
}

ENTRY %main {
  %input.5 = s32[] parameter(1)
  %broadcast = s32[1024]{0} broadcast(s32[] %input.5), dimensions={}
  %input.0 = s32[256]{0} parameter(0)
  %async-start = ((s32[1024]{0}, s32[256]{0}, s32[]), s32[1024]{0}, u32[]) async-start(%broadcast, %input.0, %input.5), calls=%async_wrapped
  ROOT %async-done = s32[1024]{0} async-done(((s32[1024]{0}, s32[256]{0}, s32[]), s32[1024]{0}, u32[]) %async-start), calls=%async_wrapped
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(original));
  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_module,
      ParseAndReturnUnverifiedModule(module->ToString(
          HloPrintOptions().set_syntax_sugar_async_ops(true))));
  auto fp_options = HloPrintOptions::Fingerprint();
  EXPECT_EQ(roundtrip_module->ToString(fp_options),
            module->ToString(fp_options));
}

// In the full form that HLO dumps print, the wrapped instruction of an async op
// is parsed with its own attributes, and the async ops' attributes do not leak
// onto it. That includes an async start's tuple shaped origin, which does not
// fit the wrapped instruction's shape.
TEST_F(HloParserTest, FullFormAsyncOpsKeepWrappedInstructionAttributes) {
  constexpr absl::string_view kHlo = R"(
HloModule module

%async_wrapped () -> token[] {
  ROOT %bar = token[] custom-call(), custom_call_target="Barrier", metadata={op_name="bar"}, backend_config={"wrapped":1}, frontend_attributes={inner="1"}
}

ENTRY %main () -> token[] {
  %start = ((), token[], s32[]) async-start(), calls=%async_wrapped, metadata={op_name="start"}, backend_config={"start":1}, frontend_attributes={outer="1"}, origin={((), {}, {"start" {2}})}
  ROOT %done = token[] async-done(((), token[], s32[]) %start), backend_config={"done":1}, frontend_attributes={outer="2"}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* wrapped = module->entry_computation()
                                      ->root_instruction()
                                      ->async_wrapped_instruction();
  EXPECT_EQ(wrapped->raw_backend_config_string(), R"({"wrapped":1})");
  EXPECT_EQ(wrapped->metadata().op_name(), "bar");
  EXPECT_THAT(wrapped->frontend_attributes().map(),
              ::testing::UnorderedElementsAre(::testing::Pair("inner", "1")));
  EXPECT_EQ(wrapped->original_value(), nullptr);

  const HloPrintOptions options =
      HloPrintOptions().set_syntax_sugar_async_ops(false);
  const std::string printed = module->ToString(options);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> reparsed,
                       ParseAndReturnVerifiedModule(printed));
  EXPECT_EQ(reparsed->ToString(options), printed);
}

TEST_F(HloParserTest, LexesAsJsonDict) {
  EXPECT_TRUE(LexesAsJsonDict("{}"));
  EXPECT_TRUE(LexesAsJsonDict("{abc: 123}"));
  EXPECT_TRUE(LexesAsJsonDict("{{abc: 123}, {{{d}}}}"));
  EXPECT_TRUE(LexesAsJsonDict(R"({"}"})"));
  EXPECT_TRUE(LexesAsJsonDict(R"({"\"}"})"));
  EXPECT_TRUE(LexesAsJsonDict(R"({"\"{"})"));
  EXPECT_FALSE(LexesAsJsonDict(""));
  EXPECT_FALSE(LexesAsJsonDict("{"));
  EXPECT_FALSE(LexesAsJsonDict("}"));
  EXPECT_FALSE(LexesAsJsonDict("{{}"));
  EXPECT_FALSE(LexesAsJsonDict("{}}"));
  EXPECT_FALSE(LexesAsJsonDict("{}a"));
  EXPECT_FALSE(LexesAsJsonDict("a{}"));
  EXPECT_FALSE(LexesAsJsonDict("{{{{}}}"));
}

TEST_F(HloParserTest, AsyncStart_WrongOperand_SubShape) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
}

ENTRY AsyncStart_WrongOperand_SubShape {
  p0 = f32[2,3] parameter(0)
  async-start = (f32[2,3], f32[3,2], s32[]) async-start(p0), calls=async_computation
  async-update = ((f32[2,3]), f32[3,2], s32[]) async-update(async-start), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-update), calls=async_computation
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("AsyncStart and AsyncUpdate expect the shape to "
                            "be in the form of "
                            "((operand0_shape, operand1_shape, ...), "
                            "output_shape, ...)")));
}

TEST_F(HloParserTest, AsyncUpdate_WrongOperand_SubShape) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
}

ENTRY AsyncUpdate_WrongOperand_SubShape {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  async-update = (f32[2,3], f32[3,2], s32[]) async-update(async-start), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-update), calls=async_computation
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("AsyncStart and AsyncUpdate expect the shape to be "
                    "in the form of ((operand0_shape, operand1_shape, ...), "
                    "output_shape, ...)")));
}

TEST_F(HloParserTest, AsyncStart_Missing_Output_Type) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
}

ENTRY AsyncStart_Missing_Output_Type {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3])) async-start(p0), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-start), calls=async_computation
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("AsyncStart and AsyncUpdate expect the shape to "
                            "be in the form of "
                            "((operand0_shape, operand1_shape, ...), "
                            "output_shape, ...)")));
}

TEST_F(HloParserTest, AsyncUpdate_Missing_Output_Type) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
}

ENTRY AsyncUpdate_Missing_Output_Type {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2]) async-start(p0), calls=async_computation
  async-update = ((f32[2,3])) async-update(async-start), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-update), calls=async_computation
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("AsyncStart and AsyncUpdate expect the shape to "
                            "be in the form of "
                            "((operand0_shape, operand1_shape, ...), "
                            "output_shape, ...)")));
}

TEST_F(HloParserTest, AsyncUpdate_AsyncStart_ShapeMismatch_Allowed) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p), custom_call_target="foo"
}

ENTRY AsyncUpdate_AsyncStart_ShapeMismatch {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  async-update = ((f32[9,9]), f32[3,2], s32[]) async-update(async-start), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-update), calls=async_computation
}
  )";
  EXPECT_OK(ParseAndReturnUnverifiedModule(hlo_string).status());
}

TEST_F(HloParserTest, AsyncDoneNoAsyncStart) {
  const char* const hlo_string = R"(
HloModule Module

ENTRY AsyncStartAndAsyncDone {
  p0 = f32[2,3] parameter(0)
  p1 = u32[] parameter(1)
  tuple = ((f32[2,3]), f32[2,3], u32[]) tuple(p0, p0, p1)
  ROOT async-done = f32[2,3] custom-call-done(tuple)
}
  )";
  EXPECT_OK(ParseAndReturnUnverifiedModule(hlo_string).status());
}

TEST_F(HloParserTest, AsyncUpdateAndAsyncDoneNoAsyncStart) {
  const char* const hlo_string = R"(
HloModule Module

ENTRY AsyncStartAndAsyncDone {
  p0 = f32[2,3] parameter(0)
  p1 = u32[] parameter(1)
  tuple = ((f32[2,3]), f32[2,3], u32[]) tuple(p0, p0, p1)
  async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(tuple)
  ROOT async-done = f32[2,3] custom-call-done(tuple)
}
  )";
  EXPECT_OK(ParseAndReturnUnverifiedModule(hlo_string).status());
}

TEST_F(HloParserTest, AsyncUpdateZeroOperandsRejected) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateZeroOperandsRejected {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  ROOT async-update = ((f32[2,3]), f32[3,2], s32[]) async-update()
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("No operand found for AsyncUpdate and "
                                       "AsyncDone")));
}

TEST_F(HloParserTest, AsyncDoneZeroOperandsRejected) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncDoneZeroOperandsRejected {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  ROOT async-done = f32[3,2] async-done()
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT,
                             HasSubstr("No operand found for AsyncUpdate and "
                                       "AsyncDone")));
}

TEST_F(HloParserTest, AsyncDoneAsOperandToAsyncUpdateRejected) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncDoneAsOperandToAsyncUpdateRejected {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  async-done = f32[3,2] async-done(async-start)
  ROOT async-update = ((f32[2,3]), f32[3,2], s32[]) async-update(async-done)
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "AsyncUpdate and AsyncDone cannot have AsyncDone as operand.")));
}

TEST_F(HloParserTest, AsyncDoneAsOperandToAsyncDoneRejected) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncDoneAsOperandToAsyncDoneRejected {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  async-done.0 = f32[3,2] async-done(async-start)
  ROOT async-done.1 = f32[3,2] async-done(async-done.0)
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr(
              "AsyncUpdate and AsyncDone cannot have AsyncDone as operand.")));
}

TEST_F(HloParserTest, AsyncDoneWithTransparentIntermediaries) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncDoneWithTransparentIntermediaries {
  p0 = f32[2,3] parameter(0)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(p0), calls=async_computation
  barrier = ((f32[2,3]), f32[3,2], s32[]) opt-barrier(async-start)
  tup = (((f32[2,3]), f32[3,2], s32[])) tuple(barrier)
  gte = ((f32[2,3]), f32[3,2], s32[]) get-tuple-element(tup), index=0
  copy = ((f32[2,3]), f32[3,2], s32[]) copy(gte)
  ROOT async-done = f32[3,2] async-done(copy)
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* done = module->entry_computation()->root_instruction();
  EXPECT_EQ(done->opcode(), HloOpcode::kAsyncDone);
  const HloInstruction* producer =
      hlo_instruction_utils::async::FindAsyncProducer(done->operand(0));
  ASSERT_NE(producer, nullptr);
  EXPECT_EQ(producer->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(hlo_instruction_utils::async::FindAsyncStart(done), producer);
}

TEST_F(HloParserTest, AsyncUpdateWithSyntaxSugarWrongOp) {
  const char* const hlo_string = R"(
HloModule AsyncUpdateWithSyntaxSugarWrongOp

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) add-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Expect async wrapped opcode to be custom-call, "
                            "but got add")));
}

TEST_F(HloParserTest, AsyncDoneWithSyntaxSugarWrongOp) {
  const char* const hlo_string = R"(
HloModule AsyncUpdateWithSyntaxSugarWrongOp

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} add-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Expect async wrapped opcode to be custom-call, "
                            "but got add")));
}

TEST_F(HloParserTest, AsyncOpSharedComputation) {
  const char* const hlo_string = R"(
HloModule AsyncOpSharedComputation

%async_wrapped (async_param: f32[10]) -> f32[20] {
  %async_param = f32[10]{0} parameter(0)
  ROOT %call = f32[20]{0} custom-call(f32[10]{0} %async_param), custom_call_target="foo"
}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start.0 = ((f32[10]{0}), f32[20]{0}, s32[]) async-start(f32[10]{0} %p0), calls=%async_wrapped
  %async-done.0 = f32[20]{0} async-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-start.0)
  %async-start.1 = ((f32[10]{0}), f32[20]{0}, s32[]) async-start(f32[10]{0} %p0), calls=%async_wrapped
  ROOT %async-done.1 = f32[20]{0} async-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-start.1)
}
  )";
  EXPECT_OK(ParseAndReturnVerifiedModule(hlo_string).status());
}

TEST_F(HloParserTest, AsyncUpdateWrongComputation) {
  const char* const hlo_string = R"(
HloModule AsyncUpdateWrongComputation

%async_wrapped.0 (async_param: f32[10]) -> f32[20] {
  %async_param = f32[10]{0} parameter(0)
  ROOT %custom-call = f32[20]{0} custom-call(f32[10]{0} %async_param), custom_call_target="foo"
}

%async_wrapped.1 (async_param: f32[10]) -> f32[20] {
  %async_param = f32[10]{0} parameter(0)
  ROOT %custom-call = f32[20]{0} custom-call(f32[10]{0} %async_param), custom_call_target="foo"
}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) async-start(f32[10]{0} %p0), calls=%async_wrapped.0
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) async-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start), calls=%async_wrapped.1
  ROOT %async-done = f32[20]{0} async-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Expect async_wrapped_computation to be async_wrapped.0, "
                    "but got async_wrapped.1")));
}

TEST_F(HloParserTest, AsyncDoneWrongComputation) {
  const char* const hlo_string = R"(
HloModule AsyncDoneWrongComputation

%async_wrapped.0 (async_param: f32[10]) -> f32[20] {
  %async_param = f32[10]{0} parameter(0)
  ROOT %custom-call = f32[20]{0} custom-call(f32[10]{0} %async_param), custom_call_target="foo"
}

%async_wrapped.1 (async_param: f32[10]) -> f32[20] {
  %async_param = f32[10]{0} parameter(0)
  ROOT %custom-call = f32[20]{0} custom-call(f32[10]{0} %async_param), custom_call_target="foo"
}

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) async-start(f32[10]{0} %p0), calls=%async_wrapped.0
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) async-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} async-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update), calls=%async_wrapped.1
}
  )";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string).status(),
      absl_testing::StatusIs(
          tsl::error::INVALID_ARGUMENT,
          HasSubstr("Expect async_wrapped_computation to be async_wrapped.0, "
                    "but got async_wrapped.1")));
}

TEST_F(HloParserTest, AsyncUpdateWrongDefaultThread) {
  const char* const hlo_string = R"(
HloModule AsyncUpdateWrongDefaultThread

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start), async_execution_thread="foo_thread"
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update)
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Expect async_execution_thread to be main, "
                            "but got foo_thread")));
}

TEST_F(HloParserTest, AsyncDoneWrongDefaultThread) {
  const char* const hlo_string = R"(
HloModule AsyncDoneWrongDefaultThread

ENTRY %Entry (p0: f32[10]) -> f32[20] {
  %p0 = f32[10]{0} parameter(0)
  %async-start = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-start(f32[10]{0} %p0), custom_call_target="foo"
  %async-update = ((f32[10]{0}), f32[20]{0}, s32[]) custom-call-update(((f32[10]{0}), f32[20]{0}, s32[]) %async-start)
  ROOT %async-done = f32[20]{0} custom-call-done(((f32[10]{0}), f32[20]{0}, s32[]) %async-update), async_execution_thread="foo_thread"
}
  )";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  tsl::error::INVALID_ARGUMENT,
                  HasSubstr("Expect async_execution_thread to be main, "
                            "but got foo_thread")));
}

TEST_F(HloParserTest, PipelinedSendRecv) {
  const std::string hlo_string = R"(
  HloModule test
  cond {
    param = (u32[], (u32[2], u32[], token[]), (u32[2], u32[], token[])) parameter(0)
    count = get-tuple-element(%param), index=0
    ub = u32[] constant(1)
    ROOT result = pred[] compare(count, ub), direction=LT
  }

  body {
    param = (u32[], (u32[2], u32[], token[]), (u32[2], u32[], token[])) parameter(0)
    count = get-tuple-element(%param), index=0

    recv.0 = (u32[2], u32[], token[]) get-tuple-element(param), index=1
    recv-done.0 = (u32[2], token[]) recv-done(recv.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    recv-data.0 = u32[2] get-tuple-element(recv-done.0), index=0

    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)

    send.0 = (u32[2], u32[], token[]) get-tuple-element(param), index=2
    send-done.0 = (u32[2], token[]) recv-done(send.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }

    after-all.0.n = token[] after-all()
    recv.0.n = (u32[2], u32[], token[]) recv(after-all.0.n), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{1,0}}",
        _xla_send_recv_pipeline="0"
      }


    after-all.1.n = token[] after-all()
    send.0.n = (u32[2], u32[], token[]) send(recv-data.0, after-all.1.n),
      channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{1,0}}",
        _xla_send_recv_pipeline="0"
      }

    ROOT result = (u32[], (u32[2], u32[], token[]), (u32[2], u32[], token[])) tuple(new_count, recv.0.n, send.0.n)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    init = u32[2] broadcast(c0), dimensions={}
    after-all.0.p = token[] after-all()
    recv.0.p = (u32[2], u32[], token[]) recv(after-all.0.p), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{1,0}}",
        _xla_send_recv_pipeline="0"
      }

    after-all.1.p = token[] after-all()
    send.0.p = (u32[2], u32[], token[]) send(init, after-all.1.p),
      channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{1,0}}",
        _xla_send_recv_pipeline="0"
      }

    while_init = (u32[], (u32[2], u32[], token[]), (u32[2], u32[], token[])) tuple(c0, recv.0.p, send.0.p)
    while_result = (u32[], (u32[2], u32[], token[]), (u32[2], u32[], token[])) while(while_init), body=body, condition=cond

    recv.0.q = (u32[2], u32[], token[]) get-tuple-element(while_result), index=1
    recv-done.0.q = (u32[2], token[]) recv-done(recv.0.q), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    send.0.q = (u32[2], u32[], token[]) get-tuple-element(while_result), index=2
    send-done.0.q = token[] send-done(send.0.q), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }

    ROOT recv-data.0.q = u32[2] get-tuple-element(recv-done.0.q), index=0
      })";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_EQ(absl::OkStatus(), result.status());
}

TEST_F(HloParserTest, ReplicaIdWithLayout) {
  const char* const hlo_string = R"(
  HloModule ReplicaId

  ENTRY ReplicaId {
    ROOT replica-id.18600 = u32[]{:T(128)} replica-id()
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  EXPECT_TRUE(
      module->entry_computation()->root_instruction()->shape().has_layout());
  EXPECT_FALSE(module->entry_computation()
                   ->root_instruction()
                   ->shape()
                   .layout()
                   .tiles()
                   .empty());
}

TEST_F(HloParserTest, OriginalValueWithoutShape) {
  const std::string hlo_string = R"(HloModule test

ENTRY %test {
  %a = f32[2,10]{1,0} parameter(0), origin={{"a"}}
  ROOT %v = abs(%a), origin={{"v"}}
}


)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ExpectHasSubstr(module->ToString(HloPrintOptions::ShortParsable()),
                  "origin={{\"v\"}}");
}

TEST_F(HloParserTest, EmptyLeafInOriginalValue) {
  const std::string hlo_string = R"(HloModule test

ENTRY %test {
  ROOT op = ((f32[], f32[3]{0}), f32[2,3]) parameter(0),  origin={(({}, {"v2"}), {"v3"})}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ExpectHasSubstr(module->ToString(HloPrintOptions::ShortParsable()),
                  "origin={(({}, {\"v2\"}), {\"v3\"})}");
}

TEST_F(HloParserTest, OriginalValueWithCallHierarchy) {
  const std::string hlo_string = R"(HloModule test

ENTRY %test {
  %a = f32[2,10]{1,0} parameter(0), origin={{"a"},["call_result#$"]}
  ROOT %v = abs(%a), origin={{"v"},["w1#*/w2#$"]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  ExpectHasSubstr(module->ToString(HloPrintOptions::ShortParsable()),
                  "origin={{\"a\"},[\"call_result#$\"]}");
  ExpectHasSubstr(module->ToString(HloPrintOptions::ShortParsable()),
                  "origin={{\"v\"},[\"w1#*/w2#$\"]}");

  const HloInstruction* a =
      module->entry_computation()->parameter_instruction(0);
  ASSERT_NE(a->original_value(), nullptr);
  ASSERT_TRUE(a->original_value()->call_hierarchy().has_value());
  EXPECT_EQ(*a->original_value()->call_hierarchy(), "call_result#$");

  const HloInstruction* v = module->entry_computation()->root_instruction();
  ASSERT_NE(v->original_value(), nullptr);
  ASSERT_TRUE(v->original_value()->call_hierarchy().has_value());
  EXPECT_EQ(*v->original_value()->call_hierarchy(), "w1#*/w2#$");
}

TEST_F(HloParserTest, DeduplicateOriginalValues) {
  const std::string hlo_string =
      R"(HloModule test, entry_computation_layout={(s32[])->s32[]}

%fused_computation (param_0: s32[]) -> s32[] {
  %param_0 = s32[] parameter(0)
  %constant = s32[] constant(32)
  ROOT %add = s32[] add(%param_0, %constant), origin={{"concatenate"}}
}

ENTRY %test (Arg_0: s32[]) -> s32[] {
  %Arg_0 = s32[] parameter(0), origin={{"Arg_0"}}
  ROOT %pad_add_fusion = s32[] fusion(%Arg_0), kind=kLoop, calls=%fused_computation, origin={{"concatenate"}}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto fusion_inst = static_cast<HloFusionInstruction*>(
      module->entry_computation()->root_instruction());

  ASSERT_EQ(
      fusion_inst->original_value(),
      fusion_inst->called_computation()->root_instruction()->original_value());
}

TEST_F(HloParserTest, TranscendentalAccuracyMode) {
  constexpr absl::string_view hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={mode=highest}
  }
  )";
  ResultAccuracy expected_result_accuracy = ResultAccuracy();
  expected_result_accuracy.set_mode(ResultAccuracy::HIGHEST);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* unary = module->entry_computation()->root_instruction();
  EXPECT_THAT(unary->result_accuracy(), EqualsProto(expected_result_accuracy));
}

TEST_F(HloParserTest, TranscendentalAccuracyModeError) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={mode=high}
  }
  )";
  ASSERT_THAT(ParseAndReturnUnverifiedModule(hlo_string).status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("expects ResultAccuracy type but sees: high")));
}

TEST_F(HloParserTest, TranscendentalAccuracyRtol) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={tolerance={rtol=0.5, atol=1.0, ulps=2}}
  }
  )";
  ResultAccuracy expected_result_accuracy = ResultAccuracy();
  ResultAccuracy::Tolerance tolerance = ResultAccuracy::Tolerance();
  tolerance.set_rtol(0.5);
  tolerance.set_atol(1.0);  // NOLINT
  tolerance.set_ulps(2);
  *expected_result_accuracy.mutable_tolerance() = tolerance;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* unary = module->entry_computation()->root_instruction();
  EXPECT_THAT(unary->result_accuracy(), EqualsProto(expected_result_accuracy));
}

TEST_F(HloParserTest, TranscendentalResultAccuracyInvalidName) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={0.5}
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "expects attribute name");
}

TEST_F(HloParserTest, TranscendentalAccuracyInvalidField) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={foo=10.0}
  }
  )";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "invalid attribute name");
}

TEST_F(HloParserTest, TranscendentalAccuracyNoConfig) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  ResultAccuracy default_result_accuracy;
  default_result_accuracy.set_mode(ResultAccuracy::DEFAULT);
  EXPECT_THAT(
      module->entry_computation()->root_instruction()->result_accuracy(),
      EqualsProto(default_result_accuracy));
}

TEST_F(HloParserTest, TranscendentalAccuracyInvalidOp) {
  const char* const hlo_string = R"(
HloModule bitcast_to_smaller

ENTRY main {
  p = s32[10] parameter(0)
  ROOT out = s8[10,4] bitcast-convert(p), result_accuracy={tolerance={rtol=0.5, atol=1.0, ulps=2}}
}
)";
  auto result = ParseAndReturnUnverifiedModule(hlo_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "error: unexpected attribute \"result_accuracy\"");
}

TEST_F(HloParserTest,
       AsyncInstructionWithAttributesShouldPropagateToWrappedInstruction) {
  const char* hlo = R"(
  HloModule test
  ENTRY main {
    a = s32[] parameter(0), origin={{"v1"}}
    b = s32[] parameter(1), origin={{"v2"}}
    add-start = ((s32[], s32[]), s32[], s32[]) add-start(a, b),
                metadata={op_type="add" op_name="sample name" source_file="path/to/test.cc" source_line=68, source_end_line=70, source_column=4, source_end_column=8},
                backend_config="foo\" bar",
                frontend_attributes={attr_a="test_a",attr_b="b"},
                statistics={visualizing_index=1,stat-1=33,stat-2=44}
    ROOT add-done = s32[] add-done(add-start), origin={{"v3"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo));
  // Check the wrapped instruction.
  HloInstruction* wrapped_instr =
      m->entry_computation()->root_instruction()->async_wrapped_instruction();
  EXPECT_EQ(wrapped_instr->metadata().op_name(), "sample name");
  EXPECT_EQ(wrapped_instr->metadata().op_type(), "add");
  EXPECT_EQ(wrapped_instr->metadata().source_file(), "path/to/test.cc");
  EXPECT_EQ(wrapped_instr->metadata().source_line(), 68);
  EXPECT_EQ(wrapped_instr->metadata().source_end_line(), 70);
  EXPECT_EQ(wrapped_instr->metadata().source_column(), 4);
  EXPECT_EQ(wrapped_instr->metadata().source_end_column(), 8);
  EXPECT_EQ(wrapped_instr->raw_backend_config_string(), "foo\" bar");
  EXPECT_EQ(wrapped_instr->frontend_attributes().map().size(), 2);
  EXPECT_EQ(wrapped_instr->frontend_attributes().map().at("attr_a"), "test_a");
  EXPECT_EQ(wrapped_instr->frontend_attributes().map().at("attr_b"), "b");
  EXPECT_EQ(wrapped_instr->statistics_viz().stat_index_to_visualize(), 1);
  EXPECT_EQ(wrapped_instr->statistics_viz().statistics_size(), 2);
  EXPECT_EQ(wrapped_instr->statistics_viz().statistics(0).stat_name(),
            "stat-1");
  EXPECT_EQ(wrapped_instr->statistics_viz().statistics(0).stat_val(), 33);
  EXPECT_EQ(wrapped_instr->statistics_viz().statistics(1).stat_name(),
            "stat-2");
  EXPECT_EQ(wrapped_instr->statistics_viz().statistics(1).stat_val(), 44);
  EXPECT_EQ(wrapped_instr->original_value()->ToString(), "{\"v3\"}");
  // Check the async-start and async-done instructions.
  HloInstruction* async_done = m->entry_computation()->root_instruction();
  HloInstruction* async_start = async_done->async_chain_start();
  EXPECT_THAT(async_start->metadata(), EqualsProto(wrapped_instr->metadata()));
  EXPECT_EQ(async_start->raw_backend_config_string(),
            wrapped_instr->raw_backend_config_string());
  EXPECT_THAT(async_start->frontend_attributes(),
              EqualsProto(wrapped_instr->frontend_attributes()));
  EXPECT_THAT(async_start->statistics_viz(),
              EqualsProto(wrapped_instr->statistics_viz()));
  EXPECT_EQ(async_done->original_value()->ToString(),
            wrapped_instr->original_value()->ToString());
}

TEST_F(HloParserTest, ResultAccuracyToProto) {
  const char* const hlo_string = R"(
  HloModule exponential_hw

  ENTRY exponential_hw {
    %exponent = f32[] parameter(0)
    ROOT %exponential = f32[] exponential(f32[] %exponent), result_accuracy={tolerance={rtol=0.5, atol=1.0, ulps=2}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  HloInstruction* exp_hlo_instruction =
      module->entry_computation()->root_instruction();
  HloInstructionProto exp_hlo_inst_proto = exp_hlo_instruction->ToProto();
  EXPECT_TRUE(exp_hlo_inst_proto.has_result_accuracy());
  EXPECT_EQ(exp_hlo_inst_proto.result_accuracy().tolerance().rtol(), 0.5);
  EXPECT_EQ(exp_hlo_inst_proto.result_accuracy().tolerance().atol(), 1.0);
}

TEST_F(HloParserTest, ParseBufferEmptyElement) {
  std::string shape_string = "b()";
  auto result = ParseShape(shape_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "expected primitive type");
}

TEST_F(HloParserTest, ParseBufferMoreThanOneElement) {
  std::string shape_string = "b(s32[], f32[])";
  auto result = ParseShape(shape_string);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects ')' at the end of buffer shape");
}

TEST_F(HloParserTest, ParseBufferScalar) {
  std::string shape_string = "b(s32[])";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeValidatedBufferShape(S32, {}).value();
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, ParseBufferArray) {
  std::string shape_string = "b(f32[8,16]{1,0})";
  ASSERT_OK_AND_ASSIGN(Shape actual, ParseShape(shape_string));
  Shape expected = ShapeUtil::MakeValidatedBufferShape(F32, {8, 16}).value();
  ASSERT_TRUE(ShapeUtil::Equal(expected, actual))
      << "expected: " << ShapeUtil::HumanString(expected)
      << "actual:   " << ShapeUtil::HumanString(actual);
}

TEST_F(HloParserTest, AllReduceWithMode) {
  // The mode attribute is parsed but ignored for now. Test it makes no
  // difference whether the attribute is present.
  const char* const hlo_template = R"(
HloModule m

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry {
  input = f32[8]{0} parameter(0)
  ROOT ar = f32[8]{0} all-reduce(input), %s replica_groups={}, to_apply=add
}
)";
  const std::string hlo_with_mode =
      absl::StrFormat(hlo_template, "mode=cross_replica,");
  const std::string hlo_without_mode = absl::StrFormat(hlo_template, "");

  ASSERT_OK_AND_ASSIGN(auto module_with_mode,
                       ParseAndReturnVerifiedModule(hlo_with_mode));
  ASSERT_OK_AND_ASSIGN(auto module_without_mode,
                       ParseAndReturnVerifiedModule(hlo_without_mode));
  EXPECT_EQ(*module_with_mode->entry_computation(),
            *module_without_mode->entry_computation());
}

TEST_F(HloParserTest, SparsityConfig_RHSOnly) {
  const char* const hlo_string = R"(
  HloModule SparsityConfigModule
  ENTRY SparsityConfig {
    %input = f32[1,2] parameter(0)
    %filter = f32[2,2] parameter(1)
    ROOT %convolution = f32[1,2] convolution(%input, %filter), dim_labels=bf_io->bf,
      sparsity_config={rhs={sparsity=3x4 dimension=0 stride=1}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* conv = module->entry_computation()->root_instruction();
  auto config = conv->sparsity_config();
  EXPECT_EQ(config.rhs().block_size(), 4);
  EXPECT_EQ(config.rhs().num_non_zero(), 3);
  EXPECT_EQ(config.rhs().dimension(), 0);
  EXPECT_EQ(config.rhs().stride(), 1);
}

TEST_F(HloParserTest, SparsityConfig_Both) {
  const char* const hlo_string = R"(
  HloModule SparsityConfigModule
  ENTRY SparsityConfig {
    %input = f32[1,2] parameter(0)
    %filter = f32[2,2] parameter(1)
    ROOT %convolution = f32[1,2] convolution(%input, %filter), dim_labels=bf_io->bf,
      sparsity_config={lhs={sparsity=1x4 dimension=1 stride=1} rhs={sparsity=3x4 dimension=0 stride=1}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* conv = module->entry_computation()->root_instruction();
  auto config = conv->sparsity_config();
  EXPECT_EQ(config.lhs().block_size(), 4);
  EXPECT_EQ(config.lhs().num_non_zero(), 1);
  EXPECT_EQ(config.lhs().dimension(), 1);
  EXPECT_EQ(config.lhs().stride(), 1);
  EXPECT_EQ(config.rhs().block_size(), 4);
  EXPECT_EQ(config.rhs().num_non_zero(), 3);
  EXPECT_EQ(config.rhs().dimension(), 0);
  EXPECT_EQ(config.rhs().stride(), 1);
}

TEST_F(HloParserTest, BlockScalingConfig_RHSOnly) {
  const char* const hlo_string = R"(
  HloModule BlockScalingConfigModule
  ENTRY BlockScalingConfig {
    %input = f32[1,2] parameter(0)
    %filter = f32[2,2] parameter(1)
    %scale = f32[2,1] parameter(2)
    ROOT %convolution = f32[1,2] convolution(%input, %filter, %scale), dim_labels=bf_io->bf,
      block_scaling_config={rhs={scale_idx=2 strides=1x4 steps=1x1}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* conv = module->entry_computation()->root_instruction();
  auto config = conv->block_scaling_config();
  EXPECT_EQ(config.rhs().scale_idx(), 2);
  EXPECT_THAT(config.rhs().strides(), ::testing::ElementsAre(1, 4));
  EXPECT_THAT(config.rhs().steps(), ::testing::ElementsAre(1, 1));
}

TEST_F(HloParserTest, BlockScalingConfig_Both) {
  const char* const hlo_string = R"(
  HloModule BlockScalingConfigModule
  ENTRY BlockScalingConfig {
    %input = f32[1,2] parameter(0)
    %filter = f32[2,2] parameter(1)
    %lhs_scale = f32[1,1] parameter(2)
    %rhs_scale = f32[2,1] parameter(3)
    ROOT %convolution = f32[1,2] convolution(%input, %filter, %lhs_scale, %rhs_scale), dim_labels=bf_io->bf,
      block_scaling_config={lhs={scale_idx=2 strides=1x4 steps=1x1} rhs={scale_idx=3 strides=1x4 steps=1x1}}
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* conv = module->entry_computation()->root_instruction();
  auto config = conv->block_scaling_config();
  EXPECT_EQ(config.lhs().scale_idx(), 2);
  EXPECT_THAT(config.lhs().strides(), ::testing::ElementsAre(1, 4));
  EXPECT_THAT(config.lhs().steps(), ::testing::ElementsAre(1, 1));
  EXPECT_EQ(config.rhs().scale_idx(), 3);
  EXPECT_THAT(config.rhs().strides(), ::testing::ElementsAre(1, 4));
  EXPECT_THAT(config.rhs().steps(), ::testing::ElementsAre(1, 1));
}

TEST_F(HloParserTest, BlockScalingConfig_RoundTrip) {
  const char* const hlo_string = R"(
HloModule BlockScalingConfigModule
ENTRY BlockScalingConfig {
  %input = f32[1,2] parameter(0)
  %filter = f32[2,2] parameter(1)
  %lhs_scale = f32[1,1] parameter(2)
  %rhs_scale = f32[2,1] parameter(3)
  ROOT %convolution = f32[1,2] convolution(%input, %filter, %lhs_scale, %rhs_scale), window={size=1x1}, dim_labels=bf_io->bf, block_scaling_config={lhs={scale_idx=2 zero_idx=3 strides=1x4 steps=1x1} rhs={scale_idx=3 strides=1x4 steps=1x1}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto config_before =
      module->entry_computation()->root_instruction()->block_scaling_config();
  std::string printed = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto parsed_module,
                       ParseAndReturnUnverifiedModule(printed));
  auto config_after = parsed_module->entry_computation()
                          ->root_instruction()
                          ->block_scaling_config();
  EXPECT_EQ(config_after.DebugString(), config_before.DebugString());
}

TEST_F(HloParserTest, ConvBlockScalingQuantizationConfig_RoundTrip) {
  const char* const hlo_string = R"(
HloModule BlockQuantizationConfigModule

%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}

ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = bf16[256,16] parameter(1)
  ROOT %convolution = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={strides=0x128 steps=0x8 block_sizes=1x16 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}} rhs={strides=128x0 steps=8x0 block_sizes=16x1 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* conv_before = module->entry_computation()->root_instruction();
  // Both lhs and rhs share %scale_fn, so called_computations is deduplicated.
  EXPECT_EQ(conv_before->called_computations().size(), 1);
  EXPECT_EQ(conv_before->block_scaling_config()
                .lhs()
                .quantization_config()
                .scales_type(),
            F8E8M0FNU);
  EXPECT_EQ(conv_before->block_scaling_config()
                .lhs()
                .quantization_config()
                .values_type(),
            F8E4M3FN);
  EXPECT_EQ(conv_before->block_scaling_config()
                .lhs()
                .quantization_config()
                .computation_idx(),
            0);
  EXPECT_EQ(conv_before->block_scaling_config()
                .rhs()
                .quantization_config()
                .computation_idx(),
            0);

  std::string printed = module->ToString();
  EXPECT_THAT(printed, ::testing::HasSubstr("scale_fn=%scale_fn"));
  EXPECT_THAT(printed,
              ::testing::Not(::testing::HasSubstr("called_computations=")));
  ASSERT_OK_AND_ASSIGN(auto parsed_module,
                       ParseAndReturnVerifiedModule(printed));
  auto* conv_after = parsed_module->entry_computation()->root_instruction();
  EXPECT_EQ(conv_after->block_scaling_config().DebugString(),
            conv_before->block_scaling_config().DebugString());
  EXPECT_EQ(conv_after->called_computations().size(), 1);

  ASSERT_OK_AND_ASSIGN(
      auto from_proto,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  auto* conv_proto = from_proto->entry_computation()->root_instruction();
  EXPECT_EQ(conv_proto->block_scaling_config().DebugString(),
            conv_before->block_scaling_config().DebugString());
  EXPECT_EQ(conv_proto->called_computations().size(), 1);
}

TEST_F(HloParserTest, ConvBlockScalingQuantizationConfig_DistinctScaleFns) {
  const char* const hlo_string = R"(
HloModule DistinctScaleFnsModule

%lhs_scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}

%rhs_scale_fn (amax: bf16[]) -> bf16[] {
  %amax = bf16[] parameter(0)
  %two = bf16[] constant(2.0)
  ROOT %scaled = bf16[] multiply(%amax, %two)
}

ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = bf16[256,16] parameter(1)
  ROOT %convolution = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%lhs_scale_fn}} rhs={block_sizes=256x1 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%rhs_scale_fn}}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* conv = module->entry_computation()->root_instruction();
  ASSERT_EQ(conv->called_computations().size(), 2);
  EXPECT_EQ(conv->block_scaling_config()
                .lhs()
                .quantization_config()
                .computation_idx(),
            0);
  EXPECT_EQ(conv->block_scaling_config()
                .rhs()
                .quantization_config()
                .computation_idx(),
            1);
  ASSERT_OK_AND_ASSIGN(auto roundtrip,
                       ParseAndReturnVerifiedModule(module->ToString()));
  EXPECT_EQ(roundtrip->entry_computation()
                ->root_instruction()
                ->called_computations()
                .size(),
            2);
}

TEST_F(HloParserTest, DotRejectsBlockQuantizationConfig) {
  const char* const hlo_string = R"(
HloModule DotQuantModule
%scale_fn (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY %main {
  %lhs = bf16[16,256] parameter(0)
  %rhs = f8e4m3fn[256,16] parameter(1)
  ROOT %dot = f32[16,16] dot(%lhs, %rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
}
)";
  EXPECT_THAT(
      ParseAndReturnUnverifiedModule(hlo_string),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("only supported on convolution")));
}

TEST_F(HloParserTest, ConvBlockScalingQuantizationConfig_DuplicateScaleFn) {
  const char* const hlo_string = R"(
HloModule DuplicateScaleFnModule
%scale_a (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
%scale_b (amax: bf16[]) -> bf16[] {
  ROOT %amax = bf16[] parameter(0)
}
ENTRY %main {
  %input = bf16[16,256] parameter(0)
  %filter = f8e4m3fn[256,16] parameter(1)
  ROOT %conv = f32[16,16] convolution(%input, %filter),
    dim_labels=bf_io->bf,
    block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_a scale_fn=%scale_b}}}
}
)";
  EXPECT_THAT(ParseAndReturnUnverifiedModule(hlo_string),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("duplicate scale_fn")));
}

TEST_F(HloParserTest, DotBlockScalingAndSparsityConfig_RoundTrip) {
  const char* const hlo_string = R"(
HloModule DotBlockScalingConfigModule
ENTRY DotBlockScalingConfig {
  %lhs = bf16[64,64] parameter(0)
  %rhs = bf16[128,64] parameter(1)
  %lhs_scale = f8e8m0fnu[64,2] parameter(2)
  %lhs_indices = s8[64,16] parameter(3)
  ROOT %dot = bf16[64,64] dot(%lhs, %rhs, %lhs_scale, %lhs_indices),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    sparsity_config={lhs={sparsity=2x4 dimension=1 stride=1 idx=3}},
    block_scaling_config={lhs={scale_idx=2 strides=1x32 steps=1x1}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto* dot_before = module->entry_computation()->root_instruction();
  auto bs_before = dot_before->block_scaling_config();
  auto sp_before = dot_before->sparsity_config();
  std::string printed = module->ToString();
  ASSERT_OK_AND_ASSIGN(auto parsed_module,
                       ParseAndReturnUnverifiedModule(printed));
  auto* dot_after = parsed_module->entry_computation()->root_instruction();
  EXPECT_EQ(dot_after->block_scaling_config().DebugString(),
            bs_before.DebugString());
  EXPECT_EQ(dot_after->sparsity_config().DebugString(),
            sp_before.DebugString());
}

TEST_F(HloParserTest, DotGeneralRoundTrip) {
  const char* const hlo_string =
      R"(HloModule DotGeneralModule, entry_computation_layout={(f8e4m3fn[128,256]{1,0}, f8e4m3fn[64,128]{1,0}, f8e8m0fnu[128,8]{1,0}, f8e8m0fnu[8,128]{1,0}, u8[64,128]{1,0})->f32[128,128]{1,0}}

ENTRY %main (lhs: f8e4m3fn[128,256], rhs: f8e4m3fn[64,128], lhs_scale: f8e8m0fnu[128,8], rhs_scale: f8e8m0fnu[8,128], rhs_indices: u8[64,128]) -> f32[128,128] {
  %lhs = f8e4m3fn[128,256]{1,0} parameter(0)
  %rhs = f8e4m3fn[64,128]{1,0} parameter(1)
  %lhs_scale = f8e8m0fnu[128,8]{1,0} parameter(2)
  %rhs_scale = f8e8m0fnu[8,128]{1,0} parameter(3)
  %rhs_indices = u8[64,128]{1,0} parameter(4)
  ROOT %dot-general = f32[128,128]{1,0} dot-general(%lhs, %rhs, %lhs_scale, %rhs_scale, %rhs_indices), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={high,high}, sparsity_config={rhs={sparsity=1x4 dimension=0 stride=1 idx=4}}, block_scaling_config={lhs={scale_idx=2 strides=0x128 steps=0x8 block_sizes=1x32} rhs={scale_idx=3 strides=128x0 steps=8x0}}
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kDotGeneral);
  EXPECT_EQ(root->operand_count(), 5);
  EXPECT_EQ(root->precision_config().operand_precision_size(), 2);
  EXPECT_EQ(root->sparsity_config().rhs().idx(), 4);
  EXPECT_EQ(root->block_scaling_config().lhs().scale_idx(), 2);
  EXPECT_EQ(root->block_scaling_config().rhs().scale_idx(), 3);
  EXPECT_THAT(root->block_scaling_config().lhs().block_sizes(),
              ::testing::ElementsAre(1, 32));
  EXPECT_EQ(module->ToString(), hlo_string);

  // The proto form carries the same configs.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> from_proto,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  EXPECT_EQ(from_proto->ToString(), hlo_string);
}

TEST_F(HloParserTest, DotGeneralScaleSubdimensionsRoundTrip) {
  const char* const hlo_string =
      R"(HloModule DotGeneralScaleSubdims, entry_computation_layout={(f8e4m3fn[2,100,100]{2,1,0}, f8e4m3fn[2,100,256]{2,0,1}, f8e8m0fnu[1,1,32,4,4]{4,3,2,1,0}, f8e8m0fnu[2,2,1,32,4,4]{5,4,3,2,1,0})->bf16[2,100,256]{2,1,0}}

ENTRY %main (lhs: f8e4m3fn[2,100,100], rhs: f8e4m3fn[2,100,256], lhs_scale: f8e8m0fnu[1,1,32,4,4], rhs_scale: f8e8m0fnu[2,2,1,32,4,4]) -> bf16[2,100,256] {
  %lhs = f8e4m3fn[2,100,100]{2,1,0} parameter(0)
  %rhs = f8e4m3fn[2,100,256]{2,0,1} parameter(1)
  %lhs_scale = f8e8m0fnu[1,1,32,4,4]{4,3,2,1,0} parameter(2)
  %rhs_scale = f8e8m0fnu[2,2,1,32,4,4]{5,4,3,2,1,0} parameter(3)
  ROOT %dot-general = bf16[2,100,256]{2,1,0} dot-general(%lhs, %rhs, %lhs_scale, %rhs_scale), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}, block_scaling_config={lhs={scale_idx=2 block_sizes=2x1x32 scale_subdimensions={{},{0,3,2},{1,4}}} rhs={scale_idx=3 block_sizes=1x32x1 scale_subdimensions={{0},{2,5},{1,4,3}}}}
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const auto& lhs_subdims =
      root->block_scaling_config().lhs().scale_subdimensions();
  ASSERT_EQ(lhs_subdims.size(), 3);
  EXPECT_THAT(lhs_subdims[0].dimensions(), ::testing::IsEmpty());
  EXPECT_THAT(lhs_subdims[1].dimensions(), ::testing::ElementsAre(0, 3, 2));
  EXPECT_THAT(lhs_subdims[2].dimensions(), ::testing::ElementsAre(1, 4));
  EXPECT_EQ(module->ToString(), hlo_string);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> from_proto,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  EXPECT_EQ(from_proto->ToString(), hlo_string);
}

TEST_F(HloParserTest, DesugarParsingTest_DotStart) {
  const char* const hlo = R"(
HloModule async_dot_example

ENTRY main {
  %lhs = f32[128,128] parameter(0)
  %rhs = f32[128,128] parameter(1)

  %dot-start = ((f32[128,128], f32[128,128]), f32[128,128], u32[])
    dot-start(%lhs, %rhs)
  %dot-update = ((f32[128,128], f32[128,128]), f32[128,128], u32[])
    dot-update(%dot-start)
  ROOT %result = f32[128,128] dot-done(%dot-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
}

TEST_F(HloParserTest, DesugarParsingTest_DotStart_WithZeroOperands) {
  const char* const hlo = R"(
HloModule module

ENTRY main {
  %lhs = f32[4,4] parameter(0)
  %rhs = f32[4,4] parameter(1)
  %dot-start = ((), (), u32[]) dot-start()
  %dot-update.0 = ((f32[4,4]), (), u32[]) dot-update(%dot-start, %lhs)
  %dot-update.1 = ((f32[4,4], f32[4,4]), (), u32[]) dot-update(%dot-update.0, %rhs)
  %dot-update.2 = ((f32[4,4], f32[4,4]), u32[]) dot-update(%dot-update.1)
  ROOT %result = f32[4,4] dot-done(%dot-update.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  EXPECT_EQ(async_done->opcode(), HloOpcode::kAsyncDone);
  EXPECT_EQ(async_done->operand_count(), 1);
  auto async_update_2 = async_done->operand(0);
  ASSERT_EQ(async_update_2->operand_count(), 1);
  auto called_computation = async_done->async_wrapped_computation();
  ASSERT_EQ(called_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_DotStart_WithOneOperand) {
  const char* const hlo = R"(
HloModule async_dot_example

ENTRY main {
  %lhs = f32[128,128] parameter(0)
  %rhs = f32[128,128] parameter(1)

  %dot-start = ((f32[128,128]), (), u32[])
    dot-start(%lhs)

  %dot-update.0 = ((f32[128,128], f32[128,128]), (), u32[]) dot-update(%dot-start, %rhs)
  ROOT %result = f32[128,128] dot-done(%dot-update.0)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 2);
  auto called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_Dot_Incomplete_Chain) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[128,128] parameter(0)
  p1 = f32[128,128] parameter(1)
  ROOT %dot-start = ((), (), s32[]) dot-start()
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* dot_start = module->entry_computation()->root_instruction();
  EXPECT_EQ(dot_start->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(dot_start->operand_count(), 0);
  HloComputation* called_computation = dot_start->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
}

// negative tests
TEST_F(HloParserTest, DesugarParsingTest_AllReduceUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  p0 = f32[128] parameter(0)
  start = ((f32[128]), f32[128], u32[]) all-reduce-start(p0), to_apply=add
  update = ((f32[128]), f32[128], u32[]) all-reduce-update(start)
  ROOT done = f32[128] all-reduce-done(update)
}
  )";
  auto module_or_status = ParseAndReturnUnverifiedModule(hlo);
  EXPECT_FALSE(module_or_status.ok());
  EXPECT_THAT(module_or_status.status().message(),
              HasSubstr("expects opcode but sees: all-reduce-update"));
  EXPECT_THAT(module_or_status.status().message(),
              HasSubstr("Unknown opcode: all-reduce-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_AllGatherUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  p0 = f32[128] parameter(0)
  start = ((f32[128]), f32[256], u32[]) all-gather-start(p0), dimensions={0}
  update = ((f32[128]), f32[256], u32[]) all-gather-update(start)
  ROOT done = f32[256] all-gather-done(update)
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: all-gather-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_CollectivePermuteUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  p0 = f32[128] parameter(0)
  start = ((f32[128]), f32[128], u32[]) collective-permute-start(p0), source_target_pairs={{0,1}}
  update = ((f32[128]), f32[128], u32[]) collective-permute-update(start)
  ROOT done = f32[128] collective-permute-done(update)
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              HasSubstr("Unknown opcode: collective-permute-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_CopyUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  p0 = f32[128] parameter(0)
  start = (f32[128], f32[128], u32[]) copy-start(p0)
  update = (f32[128], f32[128], u32[]) copy-update(start)
  ROOT done = f32[128] copy-done(update)
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: copy-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_SendStart_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  p0 = f32[128] parameter(0)
  t = token[] after-all()
  start = (f32[128], u32[], token[]) send-start(p0, t), channel_id=1
  ROOT done = token[] send-done(start)
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: send-start"));
}

TEST_F(HloParserTest, DesugarParsingTest_SendUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  p0 = f32[128] parameter(0)
  t = token[] after-all()
  start = (f32[128], u32[], token[]) send(p0, t), channel_id=1
  update = (f32[128], u32[], token[]) send-update(start)
  ROOT done = token[] send-done(update), channel_id=1
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: send-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_RecvStart_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  t = token[] after-all()
  start = (f32[128], u32[], token[]) recv-start(t), channel_id=1
  ROOT done = (f32[128], token[]) recv-done(start), channel_id=1
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: recv-start"));
}

TEST_F(HloParserTest, DesugarParsingTest_RecvUpdate_Invalid) {
  const char* const hlo = R"(
HloModule test
ENTRY main {
  t = token[] after-all()
  start = (f32[128], u32[], token[]) recv(t), channel_id=1
  update = (f32[128], u32[], token[]) recv-update(start)
  ROOT done = (f32[128], token[]) recv-done(update), channel_id=1
}
  )";
  auto status = ParseAndReturnUnverifiedModule(hlo).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Unknown opcode: recv-update"));
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_CallDone_Bind_Output) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = s32[] parameter(1)
  call-start.0 = ((f32[], s32[]), (), s32[]) call-start(p0, p1), to_apply={
    p0 = f32[] parameter(0)
    p1 = s32[] parameter(1)
    ROOT tuple.0 = tuple(p0, p1)
  }, async_execution_thread="parallel_thread"
  ROOT call-done.0 = (f32[], s32[]) call-done(call-start.0)
}
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  HloInstruction* call_done = module->entry_computation()->root_instruction();
  ASSERT_EQ(call_done->opcode(), HloOpcode::kAsyncDone);
  HloInstruction* call_start = call_done->async_chain_start();
  ASSERT_EQ(call_start->opcode(), HloOpcode::kAsyncStart);

  HloInstruction* wrapped_instr = call_done->async_wrapped_instruction();
  EXPECT_EQ(wrapped_instr->opcode(), HloOpcode::kCall);
  HloComputation* async_computation = call_done->async_wrapped_computation();
  EXPECT_EQ(async_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, CallStart_InheritExecutionThread) {
  const char* const kHlo = R"(
HloModule module

%sparsecore_computation (input: f32[10]) -> f32[10] {
  %input = f32[10] parameter(0)
  ROOT %abs = f32[10] abs(%input)
}, execution_thread="sparsecore"

ENTRY %main (input: f32[10]) -> f32[10] {
  %input = f32[10] parameter(0)
  %call-start = ((f32[10]), f32[10], u32[]) call-start(%input), to_apply=%sparsecore_computation
  %call-done = f32[10] call-done(%call-start)
  ROOT %res = f32[10] copy(%call-done)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  HloComputation* sc_comp =
      module->GetComputationWithName("sparsecore_computation");
  ASSERT_NE(sc_comp, nullptr);
  EXPECT_EQ(sc_comp->execution_thread(), "sparsecore");

  HloInstruction* call_start =
      module->entry_computation()->GetInstructionWithName("call-start");
  ASSERT_NE(call_start, nullptr);
  auto* async_start = DynCast<HloAsyncStartInstruction>(call_start);
  ASSERT_NE(async_start, nullptr);
  EXPECT_EQ(async_start->async_execution_thread(), "sparsecore");
  ASSERT_NE(async_start->async_wrapped_computation(), nullptr);
  EXPECT_EQ(async_start->async_wrapped_computation()->execution_thread(),
            "sparsecore");

  // Verify that printing retains the execution_thread attribute.
  std::string printed = module->ToString();
  EXPECT_THAT(printed, ::testing::HasSubstr("execution_thread=\"sparsecore\""));
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_LateBinding_WithLayout) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  call-start.0 = ((), (), (s32[], s32[1024])) call-start(), to_apply={
    arg.0 = s32[] parameter(0)
    ROOT tuple.0 = (s32[1024]) tuple(arg.0)
  }
  buffer.0 = s32[1024] custom-call(), custom_call_target="AllocateBuffer"
  call-update.0 = ((s32[1024]), (s32[1024]), ()) call-update(call-start.0, buffer.0)
  ROOT call-done.0 = (s32[1024]) call-done(call-update.0)
}
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 2);
  auto called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 1);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_LateBinding) {
  const char* const hlo = R"(
HloModule main

foo {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
  %call-update = ((f32[], f32[]), f32[], s32[]) call-update(%call-start, p0, p1)
  ROOT %call-done = f32[] call-done(%call-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 3);
  auto called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_MixedBinding) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  buffer.0 = s32[1024]{0:T(1024)} custom-call(), custom_call_target="AllocateBuffer"
  call-start.0 = ((s32[1024]{0:T(1024)}), (), s32[]) call-start(buffer.0), to_apply={
    arg.0 = s32[1024]{0:T(1024)} parameter(0)
    arg.1 = s32[] parameter(1)
    ROOT tuple.0 = (s32[1024]{0:T(1024)}, s32[]) tuple(arg.0, arg.1)
  }
  constant.0 = s32[] constant(0)
  call-update.0 = ((s32[1024]{0:T(1024)}, s32[]), (s32[1024]{0:T(1024)}, s32[]), ()) call-update(call-start.0, constant.0)
  ROOT call-done.0 = (s32[1024]{0:T(1024)}, s32[]) call-done(call-update.0)
}
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 2);
  auto called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_Incomplete_Chain) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_start = module->entry_computation()->root_instruction();
  EXPECT_EQ(async_start->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(async_start->operand_count(), 0);
  HloComputation* called_computation = async_start->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
  HloInstruction* call = called_computation->root_instruction();
  EXPECT_EQ(call->opcode(), HloOpcode::kCall);
  EXPECT_EQ(call->operand_count(), 2);
}

// Tests related to desugaring fusion-start/update/done.
TEST_F(HloParserTest, DesugarParsingTest_CallStart_Incomplete_Binding) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
  %call-update = ((f32[]), (), s32[]) call-update(%call-start, p0)
  ROOT %call-done = f32[] call-done(%call-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  EXPECT_EQ(async_done->opcode(), HloOpcode::kAsyncDone);
  EXPECT_EQ(async_done->operand_count(), 1);
  HloComputation* called_computation = async_done->async_wrapped_computation();
  // because only one parameter is bound, the constructed async wrapper
  // computation has only one parameter.
  EXPECT_EQ(called_computation->num_parameters(), 2);
  HloInstruction* call = called_computation->root_instruction();
  EXPECT_EQ(call->opcode(), HloOpcode::kCall);
  EXPECT_EQ(call->operand_count(), 2);
  EXPECT_EQ(call->to_apply()->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_FusionStart_Incomplete_Chain) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT %fusion-start = ((), (), s32[]) fusion-start(), kind=kLoop, calls={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_start = module->entry_computation()->root_instruction();
  EXPECT_EQ(async_start->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(async_start->operand_count(), 0);
  HloComputation* called_computation = async_start->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
  HloInstruction* fusion = called_computation->root_instruction();
  EXPECT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand_count(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_FusionStart_Incomplete_Binding) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %fusion-start = ((), (), s32[]) fusion-start(), kind=kLoop, calls={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
  %fusion-update = ((f32[]), (), s32[]) fusion-update(%fusion-start, p0)
  ROOT %fusion-done = f32[] fusion-done(%fusion-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  EXPECT_EQ(async_done->opcode(), HloOpcode::kAsyncDone);
  EXPECT_EQ(async_done->operand_count(), 1);
  HloComputation* called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
  HloInstruction* fusion = called_computation->root_instruction();
  EXPECT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand_count(), 2);
  EXPECT_EQ(fusion->fused_instructions_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_MultipleUpdates) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }
  %call-update-1 = ((f32[]), (), s32[]) call-update(%call-start, p0)
  %call-update-2 = ((f32[], f32[]), (), s32[]) call-update(%call-update-1, p1)
  ROOT %call-done = f32[] call-done(%call-update-2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  HloComputation* called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
  HloInstruction* call = called_computation->root_instruction();
  EXPECT_EQ(call->opcode(), HloOpcode::kCall);
  EXPECT_EQ(call->operand_count(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_OverBinding) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    ROOT negate = f32[] negate(p0)
  }
  %call-update = ((f32[], f32[]), (), s32[]) call-update(%call-start, p0, p1)
  ROOT %call-done = f32[] call-done(%call-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  HloComputation* called_computation = async_done->async_wrapped_computation();
  EXPECT_EQ(called_computation->num_parameters(), 2);
  EXPECT_EQ(called_computation->root_instruction()->operand_count(), 2);
}

TEST_F(HloParserTest, DesugarParsingTest_CallStart_InvalidToApply) {
  // The braces open a nested computation, and `%nope` is not a valid
  // instruction inside it.
  const char* const hlo = R"(
HloModule test

ENTRY main {
  call-start = ((), (), s32[]) call-start(), to_apply={%nope}
  ROOT call-done = s32[] call-done(call-start)
}
  )";
  auto module_or_status = ParseAndReturnUnverifiedModule(hlo);
  EXPECT_FALSE(module_or_status.ok());
  EXPECT_THAT(module_or_status.status().message(),
              HasSubstr("expects '=' in instruction"));
}

TEST_F(HloParserTest, DesugarParsingTest_CustomCallStart_MissingTarget) {
  const char* const hlo = R"(
HloModule test

ENTRY main {
  cc-start = ((), (), s32[]) custom-call-start()
  ROOT cc-done = s32[] custom-call-done(cc-start)
}
  )";
  auto module_or_status = ParseAndReturnUnverifiedModule(hlo);
  EXPECT_FALSE(module_or_status.ok());
  EXPECT_THAT(
      module_or_status.status().message(),
      HasSubstr("attribute custom_call_target is expected but not seen"));
}

TEST_F(HloParserTest,
       DesugarParsingTest_CallStart_RootShape_CallDone_Mismatch) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  %call-start = ((), (), s32[]) call-start(), to_apply={
    p0 = f32[] parameter(0)
    ROOT negate = f32[32] custom-call(p0), custom_call_target="foo"
  }
  %call-update = ((f32[], f32[]), (), s32[]) call-update(%call-start, p0, p1)
  ROOT %call-done = f32[64] call-done(%call-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  HloComputation* async_wrapped_computation =
      async_done->async_wrapped_computation();
  // the shape of the root of the async-wrapped computation is determined by the
  // shape of async-done.
  EXPECT_EQ(async_wrapped_computation->root_instruction()->shape().ToString(),
            "f32[64]");
}

TEST_F(HloParserTest,
       DesugarParsingTest_CallStart_LayoutSyncFromCalledComputation) {
  const char* const hlo = R"(
HloModule main

comp {
  ROOT root = f32[16,8]{1,0} parameter(0)
}

ENTRY main {
  arg.0 = f32[16,8]{0,1} parameter(0)
  call-start = ((f32[16,8]{0,1}), f32[16,8]{0,1}, s32[]) call-start(arg.0), async_execution_thread="thread", to_apply=comp
  call-update = ((f32[16,8]{0,1}), f32[16,8]{0,1}, s32[]) call-update(call-start)
  ROOT call-done = f32[16,8]{0,1} call-done(call-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  HloComputation* async_wrapped = async_done->async_wrapped_computation();
  ASSERT_NE(async_wrapped, nullptr);
  // Parameters and root of the async-wrapped computation must synchronize their
  // layouts with the called computation `comp` ({1,0}), even if call-start
  // initially specified a different layout ({0,1}).
  EXPECT_EQ(async_wrapped->parameter_instruction(0)->shape().ToString(
                /*print_layout=*/true),
            "f32[16,8]{1,0}");
  EXPECT_EQ(async_wrapped->root_instruction()->shape().ToString(
                /*print_layout=*/true),
            "f32[16,8]{1,0}");
}

TEST_F(HloParserTest,
       DesugarParsingTest_FusionStart_LayoutSyncFromFusedComputation) {
  const char* const hlo = R"(
HloModule main

ENTRY main {
  arg.0 = f32[16,8]{0,1} parameter(0)
  fusion-start = ((f32[16,8]{0,1}), f32[16,8]{0,1}, s32[]) fusion-start(arg.0), kind=kLoop, calls={
    p0 = f32[16,8]{1,0} parameter(0)
    ROOT root = f32[16,8]{1,0} negate(p0)
  }
  fusion-update = ((f32[16,8]{0,1}), f32[16,8]{0,1}, s32[]) fusion-update(fusion-start)
  ROOT fusion-done = f32[16,8]{0,1} fusion-done(fusion-update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* async_done = module->entry_computation()->root_instruction();
  HloComputation* async_wrapped = async_done->async_wrapped_computation();
  ASSERT_NE(async_wrapped, nullptr);
  EXPECT_EQ(async_wrapped->parameter_instruction(0)->shape().ToString(
                /*print_layout=*/true),
            "f32[16,8]{1,0}");
  EXPECT_EQ(async_wrapped->root_instruction()->shape().ToString(
                /*print_layout=*/true),
            "f32[16,8]{1,0}");
}

TEST_F(HloParserTest, DeeplyNestedOperandsExceedsRecursionLimit) {
  constexpr int kTestRecursionDepth = 10;
  std::string deeply_nested = "f32[] ";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += "add(f32[] constant(0), f32[] ";
  }
  deeply_nested += "constant(0)";
  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += ")";
  }
  HloParserOptions options;
  options.set_max_recursion_depth(kTestRecursionDepth);
  auto result =
      ParseAndReturnUnverifiedModule(deeply_nested, HloModuleConfig(), options);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

TEST_F(HloParserTest, DeeplyNestedShapesExceedsRecursionLimit) {
  constexpr int kTestRecursionDepth = 10;
  std::string deeply_nested = "";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += "(";
  }
  deeply_nested += "f32[]";
  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += ")";
  }

  // Create a minimal HLO string using this shape.
  // ENTRY entry (p0: (((...f32[]...)))) -> (((...f32[]...))) { ... }
  std::string hlo_string =
      "HloModule test\nENTRY entry (p0: " + deeply_nested + ") -> " +
      deeply_nested + " {\n  ROOT %p0 = " + deeply_nested + " parameter(0)\n}";

  HloParserOptions options;
  options.set_max_recursion_depth(kTestRecursionDepth);
  auto result =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig(), options);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

TEST_F(HloParserTest, DeeplyNestedTupleLiteralsExceedsRecursionLimit) {
  constexpr int kTestRecursionDepth = 10;
  std::string deeply_nested_shape = "";
  std::string deeply_nested_literal = "";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested_shape += "(";
    deeply_nested_literal += "(";
  }
  deeply_nested_shape += "f32[]";
  deeply_nested_literal += "0";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested_shape += ")";
    deeply_nested_literal += ")";
  }

  std::string hlo_string = "HloModule test\nENTRY entry () -> " +
                           deeply_nested_shape +
                           " {\n  ROOT %c = " + deeply_nested_shape +
                           " constant(" + deeply_nested_literal + ")\n}";

  HloParserOptions options;
  options.set_max_recursion_depth(kTestRecursionDepth);
  auto result =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig(), options);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

TEST_F(HloParserTest, DeeplyNestedUntypedTupleLiteralExceedsRecursionLimit) {
  constexpr int kTestRecursionDepth = 10;
  std::string deeply_nested_literal = "";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested_literal += "(";
  }
  deeply_nested_literal += "s32[] 0";
  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested_literal += ")";
  }

  std::string hlo_string =
      "HloModule test\nENTRY entry {\n"
      "  %constant = f32[1]{0} constant({0})\n"
      "  ROOT %custom-call = f32[1]{0} custom-call(f32[1]{0} %constant), "
      "custom_call_target=\"foo\", literal=" +
      deeply_nested_literal + "\n}";

  HloParserOptions options;
  options.set_max_recursion_depth(kTestRecursionDepth);
  auto result =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig(), options);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

TEST_F(HloParserTest, DeeplyNestedInlineComputationsExceedsRecursionLimit) {
  constexpr int kTestRecursionDepth = 10;
  std::string deeply_nested = "";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += "p" + std::to_string(i) + " = f32[] parameter(0)\n";
    deeply_nested += "ROOT r" + std::to_string(i) + " = f32[] call(p" +
                     std::to_string(i) + "), to_apply={\n";
  }

  deeply_nested += "p_inner = f32[] parameter(0)\n";
  deeply_nested += "ROOT r_inner = f32[] negate(p_inner)\n";

  for (int i = 0; i < kTestRecursionDepth + 1; ++i) {
    deeply_nested += "}\n";
  }

  std::string hlo_string =
      "HloModule test\nENTRY entry {\n" + deeply_nested + "}";

  HloParserOptions options;
  options.set_max_recursion_depth(kTestRecursionDepth);
  auto result =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig(), options);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

// Regression test for OSS-Fuzz stack overflow finding #390461336.
// Generate deeply nested valid HLO that triggers ParseOperands recursion.
TEST_F(HloParserTest, DISABLED_DeeplyNestedOperandsDoesNotStackOverflow) {
  constexpr int kDepth = 9000;
  std::string deeply_nested = "f32[] ";
  for (int i = 0; i < kDepth; ++i) {
    deeply_nested += "add(f32[] ";
  }
  deeply_nested += "constant(0)";
  for (int i = 0; i < kDepth; ++i) {
    deeply_nested += ", f32[] constant(0))";
  }
  auto result = ParseAndReturnUnverifiedModule(deeply_nested);
  // The key assertion: parsing fails gracefully instead of crashing.
  EXPECT_FALSE(result.ok());
  ExpectHasSubstr(result.status().message(),
                  "maximum recursion depth exceeded");
}

TEST_F(HloParserTest, AsyncStartWithZeroOperands) {
  const char* const hlo_string = R"(
HloModule main

async_computation {
  arg.0 = f32[2,3] parameter(0)
  arg.1 = f32[2,3] parameter(1)
  ROOT add = f32[2,3] add(arg.0, arg.1)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((), f32[3,2], s32[]) async-start(), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start, p0, p1)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto p0 = module->entry_computation()->parameter_instruction(0);
  auto p1 = module->entry_computation()->parameter_instruction(1);
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 3);
  EXPECT_EQ(async_update->operand(1), p0);
  EXPECT_EQ(async_update->operand(2), p1);
  auto async_start = async_update->operand(0);
  EXPECT_EQ(async_start->operand_count(), 0);
  EXPECT_EQ(async_start->async_wrapped_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, AsyncStartWithOneOperand) {
  const char* const hlo_string = R"(
HloModule main

async_computation {
  arg.0 = f32[2,3] parameter(0)
  arg.1 = f32[2,3] parameter(1)
  ROOT add = f32[2,3] add(arg.0, arg.1)
}

ENTRY main {
  arg.0 = f32[2,3] parameter(0)
  arg.1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3]), f32[3,2], s32[]) async-start(arg.0), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start, arg.1)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto arg0 = module->entry_computation()->parameter_instruction(0);
  auto arg1 = module->entry_computation()->parameter_instruction(1);
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 2);
  EXPECT_EQ(async_update->operand(1), arg1);
  auto async_start = async_update->operand(0);
  EXPECT_EQ(async_start->operand_count(), 1);
  EXPECT_EQ(async_start->operand(0), arg0);
  EXPECT_EQ(async_start->async_wrapped_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, AsyncStartWithTwoOperands) {
  const char* const hlo_string = R"(
HloModule main

async_computation {
  arg.0 = f32[2,3] parameter(0)
  arg.1 = f32[2,3] parameter(1)
  ROOT add = f32[2,3] add(arg.0, arg.1)
}

ENTRY main {
  arg.0 = f32[2,3] parameter(0)
  arg.1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-start(arg.0, arg.1), calls=async_computation
  async-update = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto arg0 = module->entry_computation()->parameter_instruction(0);
  auto arg1 = module->entry_computation()->parameter_instruction(1);
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 1);
  auto async_start = async_update->operand(0);
  EXPECT_EQ(async_start->operand_count(), 2);
  EXPECT_EQ(async_start->operand(0), arg0);
  EXPECT_EQ(async_start->operand(1), arg1);
  EXPECT_EQ(async_start->async_wrapped_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, AsyncUpdate_BindOutputBuffer) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  // this could be parsed, but not verified
  async-update = ((f32[2,3], f32[2,3]), (f32[3,2]), s32[]) async-update(async-start)
  ROOT async-done = f32[3,2] async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto p0 = module->entry_computation()->parameter_instruction(0);
  auto p1 = module->entry_computation()->parameter_instruction(1);
  auto async_done = module->entry_computation()->root_instruction();
  auto async_update = async_done->operand(0);
  EXPECT_EQ(async_update->operand_count(), 1);
  auto async_start = async_update->operand(0);
  EXPECT_EQ(async_start->operand_count(), 2);
  EXPECT_EQ(async_start->operand(0), p0);
  EXPECT_EQ(async_start->operand(1), p1);
  EXPECT_EQ(async_start->async_wrapped_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, AsyncDone_BindOutputBuffer) {
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY AsyncUpdateVariadic {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  async-start = ((f32[2,3], f32[2,3]), (), s32[]) async-start(p0, p1), calls=async_computation
  ROOT async-done = f32[3,2] async-done(async-start)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto p0 = module->entry_computation()->parameter_instruction(0);
  auto p1 = module->entry_computation()->parameter_instruction(1);
  auto async_done = module->entry_computation()->root_instruction();
  auto async_start = async_done->operand(0);
  EXPECT_EQ(async_start->operand_count(), 2);
  EXPECT_EQ(async_start->operand(0), p0);
  EXPECT_EQ(async_start->operand(1), p1);
  EXPECT_EQ(async_start->async_wrapped_computation()->num_parameters(), 2);
}

TEST_F(HloParserTest, AsyncOps_LateBinding_NonDesugared) {
  const char* const hlo_string = R"(
HloModule Module

async_computation.1 {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  p2 = f32[2,3] parameter(2)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

async_computation.2 {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT custom-call = f32[3,2] custom-call(p0), custom_call_target="foo"
}

ENTRY Entry {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  p2 = f32[2,3] parameter(2)

  // Chain 1: 0 operands -> 1 -> 2 -> 3
  async-start.1 = ((), f32[3,2], s32[]) async-start(), calls=async_computation.1
  async-update.1a = ((f32[2,3]), f32[3,2], s32[]) async-update(async-start.1, p0)
  async-update.1b = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-update.1a, p1)
  async-update.1c = ((f32[2,3], f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-update.1b, p2)
  async-done.1 = f32[3,2] async-done(async-update.1c)

  // Chain 2: 0 operands -> 2 at once
  async-start.2 = ((), f32[3,2], s32[]) async-start(), calls=async_computation.2
  async-update.2a = ((f32[2,3], f32[2,3]), f32[3,2], s32[]) async-update(async-start.2, p0, p1)
  async-done.2 = f32[3,2] async-done(async-update.2a)

  ROOT tuple = tuple(async-done.1, async-done.2)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto root = module->entry_computation()->root_instruction();
  auto async_done_1 = root->operand(0);
  auto async_update_1c = async_done_1->operand(0);
  EXPECT_EQ(async_update_1c->operand_count(), 2);  // chain + p2
  EXPECT_EQ(async_update_1c->operand(0)->opcode(), HloOpcode::kAsyncUpdate);
  EXPECT_EQ(async_update_1c->operand(1)->opcode(), HloOpcode::kParameter);

  auto async_done_2 = root->operand(1);
  auto async_update_2a = async_done_2->operand(0);
  EXPECT_EQ(async_update_2a->operand_count(), 3);  // chain + p0 + p1
  EXPECT_EQ(async_update_2a->operand(0)->opcode(), HloOpcode::kAsyncStart);
  EXPECT_EQ(async_update_2a->operand(1)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(async_update_2a->operand(2)->opcode(), HloOpcode::kParameter);
}

TEST_F(HloParserTest, AsyncOps_ParserGuard) {
  // 1. Verify native async-update does NOT modify the called computation shape.
  const char* const hlo_string = R"(
HloModule Module

async_computation {
  p0 = f32[3] parameter(0)
  ROOT tuple = (f32[3], f32[3]) tuple(p0, p0)
}

ENTRY Entry {
  p0 = f32[3] parameter(0)
  async-start = ((f32[3]), (f32[3]), s32[]) async-start(p0), calls=async_computation
  ROOT async-update = ((f32[3]), (f32[100]), s32[]) async-update(async-start)
}
    )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto async_computation = module->GetComputationWithName("async_computation");
  ASSERT_NE(async_computation, nullptr);
  // The computation shape should NOT be modified by the parser.
  // It should still be (f32[3], f32[3]) even though async-update output shape
  // is (f32[100]).
  EXPECT_TRUE(ShapeUtil::Compatible(
      async_computation->root_instruction()->shape(),
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(F32, {3}), ShapeUtil::MakeShape(F32, {3})})));
}
TEST_F(HloParserTest, LoopCrossingAsync) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsync

async_computation {
  p = f32[1024] parameter(0)
  ROOT custom-call = f32[1024] custom-call(p), custom_call_target="foo"
}

while_cond {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT cmp = pred[] compare(count, limit), direction=LT
}

while_body {
  param = (s32[], ((f32[1024]), f32[1024], s32[])) parameter(0)
  count = s32[] get-tuple-element(param), index=0
  one = s32[] constant(1)
  new_count = s32[] add(count, one)
  
  async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(param), index=1
  
  async_update = ((f32[1024]), f32[1024], s32[]) async-update(async_state), calls=async_computation
  
  ROOT body_root = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(new_count, async_update)
}

ENTRY main {
  p0 = f32[1024] parameter(0)
  async-start = ((f32[1024]), f32[1024], s32[]) async-start(p0), calls=async_computation
  
  start_count = s32[] constant(0)
  iter_init = (s32[], ((f32[1024]), f32[1024], s32[])) tuple(start_count, async-start)
  
  while_loop = (s32[], ((f32[1024]), f32[1024], s32[])) while(iter_init), condition=while_cond, body=while_body
  
  final_async_state = ((f32[1024]), f32[1024], s32[]) get-tuple-element(while_loop), index=1
  
  ROOT async-done = f32[1024] async-done(final_async_state), calls=async_computation
}
  )";
  HloModuleConfig config;
  config.set_content_aware_computation_sorting(true);
  auto test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();

  ASSERT_OK_AND_ASSIGN(auto module, xla::ParseAndReturnVerifiedModule(
                                        test_name, hlo_string, config));
  EXPECT_NE(module, nullptr);

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(true)),
          config));

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_no_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(false)),
          config));

  auto fp_options = HloPrintOptions::Fingerprint();
  EXPECT_EQ(roundtrip_sugar->ToString(fp_options),
            module->ToString(fp_options));
  EXPECT_EQ(roundtrip_no_sugar->ToString(fp_options),
            module->ToString(fp_options));
}

TEST_F(HloParserTest, LoopCrossingAsyncDynamicUpdateSliceSyntaxSugar) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsyncDynamicUpdateSliceSyntaxSugar

while_cond (state: (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]))) -> pred[] {
  state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) parameter(0)
  ROOT cond = pred[] constant(true)
}

while_body (state: (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]))) -> (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) {
  state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) parameter(0)
  val = f32[10,10]{1,0} get-tuple-element(state), index=0
  async_state = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) get-tuple-element(state), index=1

  async_update = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-update(async_state)
  done = f32[10,10]{1,0} dynamic-update-slice-done(async_update)
  
  slice = f32[2,2]{1,0} constant({ {1.0, 2.0}, {3.0, 4.0} })
  zero = s32[] constant(0)
  next_start = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-start(done, slice, zero, zero)
  ROOT next_state = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) tuple(done, next_start)
}

ENTRY Entry (p0: f32[10,10], p1: f32[2,2], idx0: s32[], idx1: s32[]) -> f32[10,10] {
  p0 = f32[10,10]{1,0} parameter(0)
  p1 = f32[2,2]{1,0} parameter(1)
  idx0 = s32[] parameter(2)
  idx1 = s32[] parameter(3)
  async_start = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) dynamic-update-slice-start(p0, p1, idx0, idx1)
  init = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) tuple(p0, async_start)
  loop = (f32[10,10], ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[10,10], f32[2,2], s32[], s32[]), f32[10,10], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[10,10]{1,0} dynamic-update-slice-done(post_loop_async)
}
  )";
  HloModuleConfig config;
  config.set_content_aware_computation_sorting(true);
  auto test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();

  ASSERT_OK_AND_ASSIGN(auto module, xla::ParseAndReturnVerifiedModule(
                                        test_name, hlo_string, config));
  EXPECT_NE(module, nullptr);

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(true)),
          config));

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_no_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(false)),
          config));

  auto fp_options = HloPrintOptions::Fingerprint();
  EXPECT_EQ(roundtrip_sugar->ToString(fp_options),
            module->ToString(fp_options));
  EXPECT_EQ(roundtrip_no_sugar->ToString(fp_options),
            module->ToString(fp_options));
}

TEST_F(HloParserTest, LoopCrossingAsyncDynamicUpdateSliceExplicit) {
  const char* const hlo_string = R"(
HloModule LoopCrossingAsyncDynamicUpdateSliceExplicit

async_dus (base: f32[100], update: f32[10], idx: s32[]) -> f32[100] {
  base = f32[100]{0} parameter(0)
  update = f32[10]{0} parameter(1)
  idx = s32[] parameter(2)
  ROOT dynamic-update-slice = f32[100]{0} dynamic-update-slice(base, update, idx)
}

while_cond (state: (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[]))) -> pred[] {
  state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) parameter(0)
  count = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(5)
  ROOT cond = pred[] compare(count, limit), direction=LT
}

while_body (state: (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[]))) -> (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) {
  state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) parameter(0)
  count = s32[] get-tuple-element(state), index=0
  one = s32[] constant(1)
  next_count = s32[] add(count, one)

  async_state = ((f32[100], f32[10], s32[]), f32[100], s32[]) get-tuple-element(state), index=1

  async-update = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-update(async_state), calls=async_dus
  done = f32[100]{0} async-done(async-update), calls=async_dus

  update = f32[10]{0} constant({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0})
  next_start = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-start(done, update, next_count), calls=async_dus
  ROOT next_state = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) tuple(next_count, next_start)
}

ENTRY Entry (p0: f32[100], update: f32[10], idx: s32[]) -> f32[100] {
  p0 = f32[100]{0} parameter(0)
  update = f32[10]{0} parameter(1)
  idx = s32[] parameter(2)
  async-start = ((f32[100], f32[10], s32[]), f32[100], s32[]) async-start(p0, update, idx), calls=async_dus
  init_count = s32[] constant(0)
  init = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) tuple(init_count, async-start)
  loop = (s32[], ((f32[100], f32[10], s32[]), f32[100], s32[])) while(init), condition=while_cond, body=while_body
  post_loop_async = ((f32[100], f32[10], s32[]), f32[100], s32[]) get-tuple-element(loop), index=1
  ROOT post_loop_done = f32[100]{0} async-done(post_loop_async), calls=async_dus
}
  )";
  HloModuleConfig config;
  config.set_content_aware_computation_sorting(true);
  auto test_name =
      ::testing::UnitTest::GetInstance()->current_test_info()->name();

  ASSERT_OK_AND_ASSIGN(auto module, xla::ParseAndReturnVerifiedModule(
                                        test_name, hlo_string, config));
  EXPECT_NE(module, nullptr);

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(true)),
          config));

  ASSERT_OK_AND_ASSIGN(
      auto roundtrip_no_sugar,
      xla::ParseAndReturnVerifiedModule(
          test_name,
          module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(false)),
          config));

  auto fp_options = HloPrintOptions::Fingerprint();
  EXPECT_EQ(roundtrip_sugar->ToString(fp_options),
            module->ToString(fp_options));
  EXPECT_EQ(roundtrip_no_sugar->ToString(fp_options),
            module->ToString(fp_options));
}

TEST_F(HloParserTest, AsyncUpdateWithAliasing) {
  const char* const hlo_string = R"(
HloModule module

async_computation {
  p0 = f32[32,32] parameter(0)
  ROOT custom-call = (f32[32,32]) custom-call(p0), custom_call_target="foo"
}

ENTRY main {
  p = f32[32,32] parameter(0)
  async-start = ((f32[32,32]), (f32[32,32]), s32[]) async-start(p), calls=async_computation
  async-update = ((f32[32,32]), (f32[32,32]), s32[]) async-update(async-start), output_to_operand_aliasing={{2}: (0, {2})}
  ROOT async-done = (f32[32,32]) async-done(async-update)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto root = module->entry_computation()->root_instruction();
  auto async_update = Cast<HloAsyncUpdateInstruction>(root->operand(0));
  EXPECT_EQ(async_update->opcode(), HloOpcode::kAsyncUpdate);
  EXPECT_FALSE(async_update->output_to_operand_aliasing().empty());
  const auto& aliasing = async_update->output_to_operand_aliasing();
  EXPECT_EQ(aliasing.size(), 1);
  EXPECT_EQ(aliasing[0].first, ShapeIndex({2}));
  EXPECT_EQ(aliasing[0].second.first, 0);                 // operand 0
  EXPECT_EQ(aliasing[0].second.second, ShapeIndex({2}));  // index 2
}

TEST_F(HloParserTest, AsyncDoneWithFrontendAttributes) {
  const char* const hlo_string =
      R"(%all-to-all-done.3 = bf16[1,2,4,1,1024]{4,2,3,0,1:T(4,128)(2,1)S(1)} async-done(((bf16[1,2,4,1,1024]{4,2,3,0,1:T(4,128)(2,1)}), bf16[1,2,4,1,1024]{4,2,3,0,1:T(4,128)(2,1)S(1)}, u32[]{:S(2)}, u32[]{:S(2)}) %all-to-all-start.3), frontend_attributes={is_spmd_generated="true"})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAsyncDone);
  EXPECT_EQ(root->frontend_attributes().map_size(), 1);
  EXPECT_EQ(root->frontend_attributes().map().at("is_spmd_generated"), "true");
}

TEST_F(HloParserTest, ModuleAndComputationBackendConfigTextRoundTrip) {
  const std::string hlo_string =
      R"(HloModule test_module, entry_computation_layout={(f32[])->f32[]}, backend_config={"module_option":"enabled"}

ENTRY %main (p0: f32[]) -> f32[] {
  ROOT %p0 = f32[] parameter(0)
}, backend_config={"computation_option":"active"}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_TRUE(module->has_backend_config());
  EXPECT_EQ(module->raw_backend_config_string(),
            R"({"module_option":"enabled"})");
  EXPECT_TRUE(module->entry_computation()->has_backend_config());
  EXPECT_EQ(module->entry_computation()->raw_backend_config_string(),
            R"({"computation_option":"active"})");

  std::string printed = module->ToString();
  EXPECT_EQ(printed, hlo_string);

  ASSERT_OK_AND_ASSIGN(auto roundtrip_module,
                       ParseAndReturnVerifiedModule(printed));
  EXPECT_EQ(roundtrip_module->raw_backend_config_string(),
            module->raw_backend_config_string());
  EXPECT_EQ(roundtrip_module->entry_computation()->raw_backend_config_string(),
            module->entry_computation()->raw_backend_config_string());
  EXPECT_EQ(roundtrip_module->ToString(), printed);
}

TEST_F(HloParserTest, ModuleAndComputationStringBackendConfigTextRoundTrip) {
  const std::string hlo_string =
      R"(HloModule test_module, entry_computation_layout={(f32[])->f32[]}, backend_config="raw_module_config"

ENTRY %main (p0: f32[]) -> f32[] {
  ROOT %p0 = f32[] parameter(0)
}, backend_config="raw_computation_config"

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_TRUE(module->has_backend_config());
  EXPECT_EQ(module->raw_backend_config_string(), "raw_module_config");
  EXPECT_TRUE(module->entry_computation()->has_backend_config());
  EXPECT_EQ(module->entry_computation()->raw_backend_config_string(),
            "raw_computation_config");

  std::string printed = module->ToString();
  EXPECT_EQ(printed, hlo_string);

  ASSERT_OK_AND_ASSIGN(auto roundtrip_module,
                       ParseAndReturnVerifiedModule(printed));
  EXPECT_EQ(roundtrip_module->raw_backend_config_string(), "raw_module_config");
  EXPECT_EQ(roundtrip_module->entry_computation()->raw_backend_config_string(),
            "raw_computation_config");
  EXPECT_EQ(roundtrip_module->ToString(), printed);
}

TEST_F(HloParserTest, ShuffleUnsupportedMode) {
  const std::string original = R"(HloModule shuffle_unsupported_mode

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=transpose
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects shuffle mode but sees: transpose, error: Unknown "
                  "shuffle mode: transpose");
}

TEST_F(HloParserTest, ShuffleModeIsCaseSensitive) {
  const std::string original = R"(HloModule shuffle_uppercase_mode

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=ROTATE, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects shuffle mode but sees: ROTATE, error: Unknown "
                  "shuffle mode: ROTATE");
}

TEST_F(HloParserTest, ShuffleModeIsNotAnIdentifier) {
  const std::string original = R"(HloModule shuffle_non_identifier_mode

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=0, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "expects shuffle mode");
}

TEST_F(HloParserTest, ShuffleMissingMode) {
  const std::string original = R"(HloModule shuffle_missing_mode

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "attribute mode is expected but not seen");
}

TEST_F(HloParserTest, ShuffleMissingDimensions) {
  const std::string original = R"(HloModule shuffle_missing_dimensions

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), mode=rotate, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "attribute dimensions is expected but not seen");
}

// The `shifts` attribute is specific to the rotate mode, so it must be present
// if and only if the mode is rotate.
TEST_F(HloParserTest, ShuffleRotateWithoutShifts) {
  const std::string original = R"(HloModule shuffle_rotate_without_shifts

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=rotate
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "expects shifts for a shuffle in rotate mode");
}

TEST_F(HloParserTest, ShuffleUnknownAttribute) {
  const std::string original = R"(HloModule shuffle_unknown_attribute

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=rotate, shifts={1,2}, strides={1,1}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "unexpected attribute \"strides\"");
}

TEST_F(HloParserTest, ShuffleRepeatedAttribute) {
  const std::string original = R"(HloModule shuffle_repeated_attribute

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=rotate, shifts={1,2}, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "attribute shifts already exists");
}

TEST_F(HloParserTest, ShuffleWrongOperandsSize) {
  const std::string original = R"(HloModule shuffle_wrong_operands_size

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = f32[4,3]{1,0} shuffle(f32[4,3]{1,0} %p, f32[4,3]{1,0} %p), dimensions={0,1}, mode=rotate, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(), "expects 1 operands");
}

// The tests below omit the shape of the shuffle, which makes the parser infer
// it and report the shape inference errors that the mode violates.
TEST_F(HloParserTest, ShuffleShiftsSizeMismatchesDimensionsSize) {
  const std::string original = R"(HloModule shuffle_shifts_size_mismatch

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = shuffle(f32[4,3]{1,0} %p), dimensions={0,1}, mode=rotate, shifts={1}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "failed to infer shape for opcode: shuffle, error: "
                  "dimensions and shifts must have the same size, got 2 and 1");
}

TEST_F(HloParserTest, ShuffleNoDimensions) {
  const std::string original = R"(HloModule shuffle_no_dimensions

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = shuffle(f32[4,3]{1,0} %p), dimensions={}, mode=rotate, shifts={}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "A shuffle must shuffle at least one dimension.");
}

TEST_F(HloParserTest, ShuffleDuplicateDimensions) {
  const std::string original = R"(HloModule shuffle_duplicate_dimensions

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = shuffle(f32[4,3]{1,0} %p), dimensions={0,0}, mode=rotate, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "A dimension number is duplicated in shuffle.");
}

TEST_F(HloParserTest, ShuffleDimensionOutOfBounds) {
  const std::string original = R"(HloModule shuffle_dimension_out_of_bounds

ENTRY %entry (p: f32[4,3]) -> f32[4,3] {
  %p = f32[4,3]{1,0} parameter(0)
  ROOT %shuffle = shuffle(f32[4,3]{1,0} %p), dimensions={0,2}, mode=rotate, shifts={1,2}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(
      result.status().message(),
      "One of the shuffle dimensions (2) is out-of-bounds in shape f32[4,3]");
}

TEST_F(HloParserTest, ShuffleOperandIsNotAnArray) {
  const std::string original = R"(HloModule shuffle_non_array_operand

ENTRY %entry (p: f32[4,3]) -> (f32[4,3]) {
  %p = f32[4,3]{1,0} parameter(0)
  %tuple = (f32[4,3]{1,0}) tuple(f32[4,3]{1,0} %p)
  ROOT %shuffle = shuffle((f32[4,3]{1,0}) %tuple), dimensions={0}, mode=rotate, shifts={1}
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "Expected array argument for operand of shuffle");
}

TEST_F(HloParserTest, Fma) {
  const std::string original =
      R"(HloModule fma_test, entry_computation_layout={(f32[4]{0}, f32[4]{0}, f32[4]{0})->f32[4]{0}}

ENTRY %entry (a: f32[4], b: f32[4], c: f32[4]) -> f32[4] {
  %a = f32[4]{0} parameter(0)
  %b = f32[4]{0} parameter(1)
  %c = f32[4]{0} parameter(2)
  ROOT %fma_op = f32[4]{0} fma(%a, %b, %c)
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(original));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kFma);
  EXPECT_EQ(module->ToString(HloPrintOptions().set_print_operand_shape(false)),
            original);
}

TEST_F(HloParserTest, GetTupleElementNonTupleOperand) {
  const std::string original = R"(HloModule m

ENTRY e {
  p = f32[8] parameter(0)
  ROOT g = get-tuple-element(p), index=0
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(result.status().message(),
                  "failed to infer shape for opcode: get-tuple-element, error: "
                  "Cannot infer shape: attempting to index into non-tuple");
}

TEST_F(HloParserTest, GetTupleElementIndexOutOfBounds) {
  const std::string original = R"(HloModule m

ENTRY e {
  p = (f32[8], s32[]) parameter(0)
  ROOT g = get-tuple-element(p), index=2
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(
      result.status().message(),
      "failed to infer shape for opcode: get-tuple-element, error: "
      "Cannot infer shape: attempt to index out of tuple bounds: 2 >= 2");
}

TEST_F(HloParserTest, GetTupleElementNegativeIndex) {
  const std::string original = R"(HloModule m

ENTRY e {
  p = (f32[8], s32[]) parameter(0)
  ROOT g = get-tuple-element(p), index=-1
})";
  auto result = ParseAndReturnUnverifiedModule(original);
  EXPECT_NE(absl::OkStatus(), result.status());
  ExpectHasSubstr(
      result.status().message(),
      "failed to infer shape for opcode: get-tuple-element, error: "
      "Cannot infer shape: attempt to index out of tuple bounds: -1");
}

}  // namespace
}  // namespace xla
