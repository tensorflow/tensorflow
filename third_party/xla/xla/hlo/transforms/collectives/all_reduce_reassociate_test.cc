/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/all_reduce_reassociate.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/pattern_matcher.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = xla::testing::opcode_matchers;
using ::absl_testing::IsOkAndHolds;
using ::testing::_;

class AllReduceSimplifierTest : public HloHardwareIndependentTestBase {
 public:
  absl::StatusOr<std::unique_ptr<HloModule>> RunPass(
      absl::string_view hlo_module, bool expect_change,
      bool reassociate_converted_ar = false) {
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnVerifiedModule(hlo_module));
    ABSL_ASSIGN_OR_RETURN(
        bool changed,
        AllReduceReassociate(reassociate_converted_ar).Run(module.get()));
    EXPECT_EQ(changed, expect_change);
    return absl::StatusOr<std::unique_ptr<HloModule>>(std::move(module));
  }

  size_t AllReduceCount(std::unique_ptr<HloModule>& module) {
    return absl::c_count_if(module->entry_computation()->instructions(),
                            HloPredicateIsOp<HloOpcode::kAllReduce>);
  }
};

TEST_F(AllReduceSimplifierTest, Simple) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Parameter(0), m::Parameter(1))));
  EXPECT_EQ(module->entry_computation()->root_instruction()->channel_id(),
            std::nullopt);
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, SimpleWithChannelId) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), channel_id=1, replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), channel_id=1, replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Parameter(0), m::Parameter(1))));
  EXPECT_EQ(module->entry_computation()->root_instruction()->channel_id(), 1);
  EXPECT_EQ(AllReduceCount(module), 1);
}

// Checks whether a linear chain of adds of ARs is reassociated iin a single
// pass.
TEST_F(AllReduceSimplifierTest, SimpleChain) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = f32[8] parameter(2)
  p3 = f32[8] parameter(3)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ar2 = f32[8] all-reduce(p2), replica_groups={}, to_apply=sum
  ar3 = f32[8] all-reduce(p3), replica_groups={}, to_apply=sum
  add0 = f32[8] add(ar0, ar1)
  add1 = f32[8] add(add0, ar2)
  ROOT add2 = f32[8] add(add1, ar3)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      m::AllReduce(m::Add(
          m::Add(m::Add(m::Parameter(0), m::Parameter(1)), m::Parameter(2)),
          m::Parameter(3))));
  EXPECT_EQ(AllReduceCount(module), 1);
}

// Checks whether a tree of add of ARs is reassociated in a single pass.
TEST_F(AllReduceSimplifierTest, SimpleTree) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = f32[8] parameter(2)
  p3 = f32[8] parameter(3)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ar2 = f32[8] all-reduce(p2), replica_groups={}, to_apply=sum
  ar3 = f32[8] all-reduce(p3), replica_groups={}, to_apply=sum
  add0 = f32[8] add(ar0, ar1)
  add1 = f32[8] add(ar2, ar3)
  ROOT add2 = f32[8] add(add0, add1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Add(m::Parameter(0), m::Parameter(1)),
                                  m::Add(m::Parameter(2), m::Parameter(3)))));
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, MismatchOp0) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] maximum(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=max
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, MismatchOp1) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] maximum(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=max
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=max
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, MismatchReplicaGroups) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={{0}}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, MismatchHasChannelId) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, channel_id=3, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, MismatchUseGlobalDeviceId) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={{0, 1}}, channel_id=3, use_global_device_ids=true, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={{0, 1}}, channel_id=4, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, NotSingleUser) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  add = f32[8] add(ar0, ar1)
  ROOT t = (f32[8], f32[8]) tuple(ar0, add)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
}

TEST_F(AllReduceSimplifierTest, DoubleUse) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  add = f32[8] add(ar0, ar0)
  ROOT c = f32[8] copy(add)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
}

TEST_F(AllReduceSimplifierTest, PaddedUse) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  %constant.1 = f32[] constant(0)
  pad = f32[12]{0} pad(ar0, constant.1), padding=0_4
  pad.1 = f32[12]{0} pad(ar1, constant.1), padding=0_4
  ROOT add = f32[12] add(pad, pad.1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Pad(m::Parameter(0), _),
                                  m::Pad(m::Parameter(1), _))));
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, PaddedUseInvalidReduceValue) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  %constant.1 = f32[] constant(-1.0)
  pad = f32[12]{0} pad(ar0, constant.1), padding=0_4
  pad.1 = f32[12]{0} pad(ar1, constant.1), padding=0_4
  ROOT add = f32[12] add(pad, pad.1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, PaddedUseNotProfitable) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  %constant.1 = f32[] constant(0)
  pad = f32[17]{0} pad(ar0, constant.1), padding=0_9
  pad.1 = f32[17]{0} pad(ar1, constant.1), padding=0_9
  ROOT add = f32[17] add(pad, pad.1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, PaddedUseDoubleUseNotProfitable) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  %constant.1 = f32[] constant(0)
  pad = f32[9]{0} pad(ar0, constant.1), padding=0_1
  ROOT add = f32[9] add(pad, pad)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, ReshapeUse) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[1,8] parameter(0)
  p1 = f32[1,8] parameter(1)
  ar0 = f32[1,8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[1,8] all-reduce(p1), replica_groups={}, to_apply=sum
  rshp0 = f32[8]{0} reshape(ar0)
  rshp1 = f32[8]{0} reshape(ar1)
  ROOT add = f32[8] add(rshp0, rshp1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Reshape(m::Parameter(0)),
                                  m::Reshape(m::Parameter(1)))));
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, SliceUse) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  rshp0 = f32[4]{0} slice(ar0), slice={[0:4]}
  rshp1 = f32[4]{0} slice(ar1), slice={[0:4]}
  ROOT add = f32[4] add(rshp0, rshp1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Slice(m::Parameter(0)),
                                  m::Slice(m::Parameter(1)))));
  EXPECT_EQ(AllReduceCount(module), 1);
}

// Checks whether a linear chain of converts-adds of ARs is reassociated in a
// single pass.
TEST_F(AllReduceSimplifierTest, ChainWithConvert) {
  absl::string_view hlo_string = R"(
HloModule m
add.1 {
  x.47 = bf16[] parameter(0)
  y.47 = bf16[] parameter(1)
  ROOT add.2532 = bf16[] add(x.47, y.47)
}
ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = bf16[8] parameter(1)
  p2 = bf16[8] parameter(2)
  p3 = bf16[8] parameter(3)
  ar0 = bf16[8] all-reduce(p0), replica_groups={}, to_apply=add.1
  ar1 = bf16[8] all-reduce(p1), replica_groups={}, to_apply=add.1
  ar2 = bf16[8] all-reduce(p2), replica_groups={}, to_apply=add.1
  ar3 = bf16[8] all-reduce(p3), replica_groups={}, to_apply=add.1
  convert0 = f32[8] convert(ar0)
  convert1 = f32[8] convert(ar1)
  add0 = f32[8] add(convert0, convert1)
  convert2 = f32[8] convert(ar2)
  add1 = f32[8] add(add0, convert2)
  convert3 = f32[8] convert(ar3)
  add2 = f32[8] add(add1, convert3)
  ROOT convert4 = bf16[8] convert(add2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(hlo_string, /*expect_change=*/true,
                                            /*reassociate_converted_ar*/ true));
  SCOPED_TRACE(module->ToString());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      m::Convert(m::AllReduce(m::Add(m::Add(m::Add(m::Convert(m::Parameter(0)),
                                                   m::Convert(m::Parameter(1))),
                                            m::Convert(m::Parameter(2))),
                                     m::Convert(m::Parameter(3))))));
  EXPECT_EQ(AllReduceCount(module), 1);
  EXPECT_THAT(
      module->entry_computation()->root_instruction()->operand(0)->shape(),
      GmockMatch(::xla::match::Shape().WithElementType(F32)));
}

// Checks that a list of incompatible converts-adds of ARs should NOT be
// reassociated.
TEST_F(AllReduceSimplifierTest, AllreduceWithConvertIncompatibleType) {
  absl::string_view hlo_string = R"(
HloModule m
add.1 {
  x.47 = bf16[] parameter(0)
  y.47 = bf16[] parameter(1)
  ROOT add.2532 = bf16[] add(x.47, y.47)
}
max.1 {
  x.48 = bf16[] parameter(0)
  y.48 = bf16[] parameter(1)
  ROOT max.2533 = bf16[] maximum(x.48, y.48)
}
min.1 {
  x.49 = bf16[] parameter(0)
  y.49 = bf16[] parameter(1)
  ROOT min.2534 = bf16[] minimum(x.49, y.49)
}
mul.1 {
  x.50 = bf16[] parameter(0)
  y.50 = bf16[] parameter(1)
  ROOT mul.2535 = bf16[] multiply(x.50, y.50)
}
ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = bf16[8] parameter(1)
  p2 = bf16[8] parameter(2)
  p3 = bf16[8] parameter(3)
  ar0 = bf16[8] all-reduce(p0), replica_groups={}, to_apply=add.1
  ar1 = bf16[8] all-reduce(p1), replica_groups={}, to_apply=max.1
  ar2 = bf16[8] all-reduce(p2), replica_groups={}, to_apply=min.1
  ar3 = bf16[8] all-reduce(p3), replica_groups={}, to_apply=mul.1
  convert0 = f32[8] convert(ar0)
  convert1 = f32[8] convert(ar1)
  add0 = f32[8] add(convert0, convert1)
  convert2 = f32[8] convert(ar2)
  add1 = f32[8] add(add0, convert2)
  convert3 = f32[8] convert(ar3)
  add2 = f32[8] add(add1, convert3)
  ROOT convert4 = bf16[8] convert(add2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
  SCOPED_TRACE(module->ToString());
}

// Checks that a list of incompatible converts-adds of ARs should NOT be
// reassociated.
TEST_F(AllReduceSimplifierTest, AllreduceWithLossyConvert) {
  absl::string_view hlo_string = R"(
HloModule m
add.1 {
  x.47 = bf16[] parameter(0)
  y.47 = bf16[] parameter(1)
  ROOT add.2532 = bf16[] add(x.47, y.47)
}
ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = bf16[8] parameter(1)
  p2 = bf16[8] parameter(2)
  p3 = bf16[8] parameter(3)
  ar0 = bf16[8] all-reduce(p0), replica_groups={}, to_apply=add.1
  ar1 = bf16[8] all-reduce(p1), replica_groups={}, to_apply=add.1
  ar2 = bf16[8] all-reduce(p2), replica_groups={}, to_apply=add.1
  ar3 = bf16[8] all-reduce(p3), replica_groups={}, to_apply=add.1
  convert0 = u32[8] convert(ar0)
  convert1 = u32[8] convert(ar1)
  add0 = u32[8] add(convert0, convert1)
  convert2 = u32[8] convert(ar2)
  add1 = u32[8] add(add0, convert2)
  convert3 = u32[8] convert(ar3)
  add2 = u32[8] add(add1, convert3)
  ROOT convert4 = bf16[8] convert(add2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/false));
  SCOPED_TRACE(module->ToString());
}

TEST_F(AllReduceSimplifierTest,
       ConvertedAllReduceReassociationRespectsWraparoundAndPredicates) {
  constexpr absl::string_view kTwoSidedTemplate = R"hlo(
HloModule m
red0 {
  lhs = $T0[] parameter(0)
  rhs = $T0[] parameter(1)
  ROOT out = $T0[] $AR_OP(lhs, rhs)
}
red1 {
  lhs = $T1[] parameter(0)
  rhs = $T1[] parameter(1)
  ROOT out = $T1[] $AR_OP(lhs, rhs)
}
ENTRY main {
  p0 = $T0[8] parameter(0)
  p1 = $T1[8] parameter(1)
  ar0 = $T0[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=red0
  ar1 = $T1[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=red1
  c0 = $OUT[8] convert(ar0)
  c1 = $OUT[8] convert(ar1)
  ROOT out = $OUT[8] $ROOT_OP(c0, c1)
}
)hlo";

  constexpr absl::string_view kLhsConvertTemplate = R"hlo(
HloModule m
red0 {
  lhs = $T0[] parameter(0)
  rhs = $T0[] parameter(1)
  ROOT out = $T0[] $AR_OP(lhs, rhs)
}
red1 {
  lhs = $OUT[] parameter(0)
  rhs = $OUT[] parameter(1)
  ROOT out = $OUT[] $ROOT_OP(lhs, rhs)
}
ENTRY main {
  p0 = $T0[8] parameter(0)
  p1 = $OUT[8] parameter(1)
  ar0 = $T0[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=red0
  ar1 = $OUT[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=red1
  c0 = $OUT[8] convert(ar0)
  ROOT out = $OUT[8] $ROOT_OP(c0, ar1)
}
)hlo";

  constexpr absl::string_view kRhsConvertTemplate = R"hlo(
HloModule m
red0 {
  lhs = $OUT[] parameter(0)
  rhs = $OUT[] parameter(1)
  ROOT out = $OUT[] $ROOT_OP(lhs, rhs)
}
red1 {
  lhs = $T1[] parameter(0)
  rhs = $T1[] parameter(1)
  ROOT out = $T1[] $AR_OP(lhs, rhs)
}
ENTRY main {
  p0 = $OUT[8] parameter(0)
  p1 = $T1[8] parameter(1)
  ar0 = $OUT[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=red0
  ar1 = $T1[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=red1
  c1 = $OUT[8] convert(ar1)
  ROOT out = $OUT[8] $ROOT_OP(ar0, c1)
}
)hlo";

  auto check_case = [&](absl::string_view tmpl, FixedMapping params,
                        bool expect_change, PrimitiveType expected_out_type) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        RunAndCheckHloRewrite(
            tmpl, AllReduceReassociate(/*reassociate_converted_ar=*/true),
            expect_change, params));
    EXPECT_EQ(AllReduceCount(module), expect_change ? 1 : 2);
    if (expect_change) {
      const HloInstruction* root =
          module->entry_computation()->root_instruction();
      ASSERT_EQ(root->opcode(), HloOpcode::kAllReduce);
      EXPECT_EQ(root->shape().element_type(), expected_out_type);
      EXPECT_EQ(root->to_apply()->root_instruction()->shape().element_type(),
                expected_out_type);
      EXPECT_EQ(
          root->to_apply()->parameter_instruction(0)->shape().element_type(),
          expected_out_type);
      EXPECT_EQ(
          root->to_apply()->parameter_instruction(1)->shape().element_type(),
          expected_out_type);
    }
  };

  // Reject widening, float, and narrowing casts on integer SUM and PRODUCT.
  check_case(kTwoSidedTemplate,
             {{"$T0", "s8"},
              {"$T1", "s8"},
              {"$OUT", "s32"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/false, S32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "u8"},
              {"$T1", "u8"},
              {"$OUT", "f32"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/false, F32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s16"},
              {"$T1", "s16"},
              {"$OUT", "s32"},
              {"$AR_OP", "multiply"},
              {"$ROOT_OP", "multiply"}},
             /*expect_change=*/false, S32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s32"},
              {"$T1", "s32"},
              {"$OUT", "f32"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/false, F32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s32"},
              {"$T1", "s32"},
              {"$OUT", "s8"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/false, S8);
  check_case(
      kLhsConvertTemplate,
      {{"$T0", "s8"}, {"$OUT", "s32"}, {"$AR_OP", "add"}, {"$ROOT_OP", "add"}},
      /*expect_change=*/false, S32);
  check_case(
      kRhsConvertTemplate,
      {{"$T1", "s8"}, {"$OUT", "s32"}, {"$AR_OP", "add"}, {"$ROOT_OP", "add"}},
      /*expect_change=*/false, S32);

  // Allow value preserving MIN and MAX promotions, including mixed inputs.
  check_case(kTwoSidedTemplate,
             {{"$T0", "s8"},
              {"$T1", "s8"},
              {"$OUT", "s32"},
              {"$AR_OP", "maximum"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/true, S32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "u8"},
              {"$T1", "u8"},
              {"$OUT", "s32"},
              {"$AR_OP", "minimum"},
              {"$ROOT_OP", "minimum"}},
             /*expect_change=*/true, S32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s8"},
              {"$T1", "u8"},
              {"$OUT", "s32"},
              {"$AR_OP", "maximum"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/true, S32);

  // Reject same width signed and unsigned casts on MIN and MAX.
  check_case(kTwoSidedTemplate,
             {{"$T0", "s8"},
              {"$T1", "s8"},
              {"$OUT", "u8"},
              {"$AR_OP", "maximum"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/false, U8);
  check_case(kTwoSidedTemplate,
             {{"$T0", "u8"},
              {"$T1", "u8"},
              {"$OUT", "s8"},
              {"$AR_OP", "minimum"},
              {"$ROOT_OP", "minimum"}},
             /*expect_change=*/false, S8);

  // Reject widening PRED casts; allow identity PRED cast.
  check_case(kTwoSidedTemplate,
             {{"$T0", "pred"},
              {"$T1", "pred"},
              {"$OUT", "f32"},
              {"$AR_OP", "or"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/false, F32);
  check_case(kLhsConvertTemplate,
             {{"$T0", "pred"},
              {"$OUT", "s32"},
              {"$AR_OP", "or"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/false, S32);
  check_case(kRhsConvertTemplate,
             {{"$T1", "pred"},
              {"$OUT", "s32"},
              {"$AR_OP", "or"},
              {"$ROOT_OP", "maximum"}},
             /*expect_change=*/false, S32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "pred"},
              {"$T1", "pred"},
              {"$OUT", "pred"},
              {"$AR_OP", "or"},
              {"$ROOT_OP", "or"}},
             /*expect_change=*/true, PRED);

  // Allow same width integer casts on SUM and PRODUCT.
  check_case(kTwoSidedTemplate,
             {{"$T0", "s8"},
              {"$T1", "s8"},
              {"$OUT", "s8"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/true, S8);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s32"},
              {"$T1", "s32"},
              {"$OUT", "u32"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/true, U32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "s32"},
              {"$T1", "u32"},
              {"$OUT", "u32"},
              {"$AR_OP", "add"},
              {"$ROOT_OP", "add"}},
             /*expect_change=*/true, U32);
  check_case(kTwoSidedTemplate,
             {{"$T0", "u16"},
              {"$T1", "u16"},
              {"$OUT", "s16"},
              {"$AR_OP", "multiply"},
              {"$ROOT_OP", "multiply"}},
             /*expect_change=*/true, S16);
  check_case(
      kLhsConvertTemplate,
      {{"$T0", "s32"}, {"$OUT", "u32"}, {"$AR_OP", "add"}, {"$ROOT_OP", "add"}},
      /*expect_change=*/true, U32);
  check_case(
      kRhsConvertTemplate,
      {{"$T1", "s32"}, {"$OUT", "u32"}, {"$AR_OP", "add"}, {"$ROOT_OP", "add"}},
      /*expect_change=*/true, U32);
}

TEST_F(AllReduceSimplifierTest, AllReduceDynamicSlicePattern) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[1,8] parameter(0)
  p1 = f32[1,8] parameter(1)
  p2 = f32[1,8] parameter(2)
  p3 = s32[] parameter(3)
  cst = s32[] constant(0)
  ar0 = f32[1,8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[1,8] all-reduce(p1), replica_groups={}, to_apply=sum
  ar2 = f32[1,8] all-reduce(p2), replica_groups={}, to_apply=sum
  dyn0 = f32[1,4] dynamic-slice(ar0, cst, p3), dynamic_slice_sizes={1,4}
  dyn1 = f32[1,4] dynamic-slice(ar1, cst, p3), dynamic_slice_sizes={1,4}
  dyn2 = f32[1,4] dynamic-slice(ar2, cst, p3), dynamic_slice_sizes={1,4}
  add = f32[1,4] add(dyn0, dyn1)
  ROOT add1 = f32[1,4] add(add, dyn2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::DynamicSlice(
                  m::AllReduce(m::Add(m::Add(m::Parameter(0), m::Parameter(1)),
                                      m::Parameter(2))),
                  m::Constant(), m::Parameter(3)));
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, AllReduceDynamicSlicePatternSameOperand) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[1,8] parameter(0)
  p1 = f32[1,8] parameter(1)
  p2 = s32[] parameter(2)
  cst = s32[] constant(0)
  ar0 = f32[1,8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar2 = f32[1,8] all-reduce(p1), replica_groups={}, to_apply=sum
  dyn0 = f32[1,4] dynamic-slice(ar0, cst, p2), dynamic_slice_sizes={1,4}
  dyn2 = f32[1,4] dynamic-slice(ar2, cst, p2), dynamic_slice_sizes={1,4}
  add = f32[1,4] add(dyn0, dyn0)
  ROOT add1 = f32[1,4] add(add, dyn2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::DynamicSlice(
                  m::AllReduce(m::Add(m::Add(m::Parameter(0), m::Parameter(0)),
                                      m::Parameter(1))),
                  m::Constant(), m::Parameter(2)));
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_EQ(AllReduceCount(module), 1);
}

TEST_F(AllReduceSimplifierTest, AllReduceDynamicSliceDifferentSlices) {
  absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add.2 = f32[] add(a, b)
}

ENTRY main {
  p0 = f32[1,8] parameter(0)
  p1 = f32[1,8] parameter(1)
  p2 = f32[1,16] parameter(2)
  p3 = s32[] parameter(3)
  cst = s32[] constant(0)
  ar0 = f32[1,8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[1,8] all-reduce(p1), replica_groups={}, to_apply=sum
  ar2 = f32[1,16] all-reduce(p2), replica_groups={}, to_apply=sum
  dyn0 = f32[1,4] dynamic-slice(ar0, cst, p3), dynamic_slice_sizes={1,4}
  dyn1 = f32[1,4] dynamic-slice(ar1, cst, p3), dynamic_slice_sizes={1,4}
  dyn2 = f32[1,4] dynamic-slice(ar2, cst, p3), dynamic_slice_sizes={1,4}
  add = f32[1,4] add(dyn0, dyn1)
  ROOT add1 = f32[1,4] add(add, dyn2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(hlo_string, /*expect_change=*/true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      m::Add(m::DynamicSlice(),
             m::DynamicSlice(m::AllReduce(), m::Constant(), m::Parameter(3))));
  XLA_VLOG_LINES(1, module->ToString());
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, ReassociatesMatchingCollectiveGroupKeys) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum,
    frontend_attributes={collective_group_key="g0"}
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum,
    frontend_attributes={collective_group_key="g0"}
  ROOT add = f32[8] add(ar0, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(kHloModule, /*expect_change=*/true));
  EXPECT_EQ(AllReduceCount(module), 1);
  HloInstruction* all_reduce = module->entry_computation()->root_instruction();
  EXPECT_EQ(all_reduce->get_frontend_attribute("collective_group_key"), "g0");
}

TEST_F(AllReduceSimplifierTest,
       DoesNotReassociateDifferentCollectiveGroupKeys) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum,
    frontend_attributes={collective_group_key="g0"}
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum,
    frontend_attributes={collective_group_key="g1"}
  ROOT add = f32[8] add(ar0, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(kHloModule, /*expect_change=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, DoesNotReassociateKeyedAndUnkeyedCollectives) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum,
    frontend_attributes={collective_group_key="g0"}
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       RunPass(kHloModule, /*expect_change=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, DoesNotCrossCallBoundaries) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

callee {
  p = f32[8] parameter(0)
  ROOT ar = f32[8] all-reduce(p), replica_groups={}, to_apply=sum
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  c1 = f32[8] call(p1), to_apply=callee
  ROOT add = f32[8] add(ar0, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(AllReduceReassociate().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(AllReduceSimplifierTest, TransformationInsideCalledFoo) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

// CHECK-LABEL: %foo
// CHECK:         %[[ADD:.*]] = f32[8]{{.*}} add(%a, %b)
// CHECK:         ROOT %{{.*}} = f32[8]{{.*}} all-reduce(%[[ADD]]), {{.*}}to_apply=%sum
foo {
  a = f32[8] parameter(0)
  b = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(a), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(b), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}

// CHECK-LABEL: ENTRY %main
// CHECK:         ROOT %call = f32[8]{{.*}} call(%p0, %p1), to_apply=%foo
ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ROOT call = f32[8] call(p0, p1), to_apply=foo
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(AllReduceReassociate().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(AllReduceSimplifierTest, TransformationInsideBarCalledByEntryAndFoo) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

// CHECK-LABEL: %bar
// CHECK:         %[[ADD:.*]] = f32[8]{{.*}} add(%a, %b)
// CHECK:         ROOT %{{.*}} = f32[8]{{.*}} all-reduce(%[[ADD]]), {{.*}}to_apply=%sum
bar {
  a = f32[8] parameter(0)
  b = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(a), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(b), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}

// CHECK-LABEL: %foo
// CHECK:         ROOT %{{.*}} = f32[8]{{.*}} call(%{{.*}}, %{{.*}}), to_apply=%bar
foo {
  x = f32[8] parameter(0)
  y = f32[8] parameter(1)
  ROOT call_bar = f32[8] call(x, y), to_apply=bar
}

// CHECK-LABEL: ENTRY %main
// CHECK:         %c_foo = f32[8]{{.*}} call(%p0, %p1), to_apply=%foo
// CHECK:         %c_bar = f32[8]{{.*}} call(%p0, %p1), to_apply=%bar
// CHECK:         ROOT %{{.*}} = f32[8]{{.*}} add(%c_foo, %c_bar)
ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  c_foo = f32[8] call(p0, p1), to_apply=foo
  c_bar = f32[8] call(p0, p1), to_apply=bar
  ROOT add = f32[8] add(c_foo, c_bar)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(AllReduceReassociate().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(AllReduceSimplifierTest, CombinesAllReducesWithSameComputationAtEntry) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

// CHECK-LABEL: ENTRY %main
// CHECK:         %[[ADD:.*]] = f32[8]{{.*}} add(%p0, %p1)
// CHECK:         ROOT %{{.*}} = f32[8]{{.*}} all-reduce(%[[ADD]]), {{.*}}to_apply=%sum
ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  ROOT add = f32[8] add(ar0, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(AllReduceReassociate().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(AllReduceSimplifierTest, DoesNotReassociateThroughConvertChain) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = f32[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum
  ar1 = f32[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum
  c0 = s32[8] convert(ar0)
  c1 = f32[8] convert(c0)
  ROOT add = f32[8] add(c1, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       RunPass(kHloModule, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module, RunPass(kHloModule, /*expect_change=*/false,
                                       /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, DoNotReassociateNarrowingConvertChain) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

sum {
  x = s32[] parameter(0)
  y = s32[] parameter(1)
  ROOT add = s32[] add(x, y)
}

ENTRY main {
  p0 = s32[8] parameter(0)
  p1 = s32[8] parameter(1)
  ar0 = s32[8] all-reduce(p0), replica_groups={}, to_apply=sum
  ar1 = s32[8] all-reduce(p1), replica_groups={}, to_apply=sum
  narrow0 = s8[8] convert(ar0)
  wide0 = s32[8] convert(narrow0)
  narrow1 = s8[8] convert(ar1)
  wide1 = s32[8] convert(narrow1)
  ROOT add = s32[8] add(wide0, wide1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       RunPass(kHloModule, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module, RunPass(kHloModule, /*expect_change=*/false,
                                       /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, DoesNotReassociateThroughConvertAndReshape) {
  constexpr absl::string_view kConvertThenReshapeHlo = R"(
HloModule m

sum {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

ENTRY main {
  p0 = bf16[2,4] parameter(0)
  p1 = bf16[2,4] parameter(1)
  ar0 = bf16[2,4] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum
  ar1 = bf16[2,4] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum
  c0 = f32[2,4] convert(ar0)
  c1 = f32[2,4] convert(ar1)
  r0 = f32[8] reshape(c0)
  r1 = f32[8] reshape(c1)
  ROOT add = f32[8] add(r0, r1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       RunPass(kConvertThenReshapeHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kConvertThenReshapeHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);

  constexpr absl::string_view kReshapeThenConvertHlo = R"(
HloModule m

sum {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

ENTRY main {
  p0 = bf16[2,4] parameter(0)
  p1 = bf16[2,4] parameter(1)
  ar0 = bf16[2,4] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum
  ar1 = bf16[2,4] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum
  r0 = bf16[8] reshape(ar0)
  r1 = bf16[8] reshape(ar1)
  c0 = f32[8] convert(r0)
  c1 = f32[8] convert(r1)
  ROOT add = f32[8] add(c0, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kReshapeThenConvertHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kReshapeThenConvertHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest, DoesNotReassociateMixedConvertAndReshape) {
  constexpr absl::string_view kConvertLhsReshapeRhsHlo = R"(
HloModule m

sum_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

sum_f32 {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = f32[2,4] parameter(1)
  ar0 = bf16[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum_bf16
  ar1 = f32[2,4] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum_f32
  c0 = f32[8] convert(ar0)
  r1 = f32[8] reshape(ar1)
  ROOT add = f32[8] add(c0, r1)
}
)";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      RunPass(kConvertLhsReshapeRhsHlo, /*expect_change=*/false,
              /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(
      module, RunPass(kConvertLhsReshapeRhsHlo, /*expect_change=*/false,
                      /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);

  constexpr absl::string_view kSliceLhsConvertRhsHlo = R"(
HloModule m

sum_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

sum_f32 {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  p1 = bf16[8] parameter(1)
  ar0 = f32[16] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum_f32
  ar1 = bf16[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum_bf16
  s0 = f32[8] slice(ar0), slice={[0:8]}
  c1 = f32[8] convert(ar1)
  ROOT add = f32[8] add(s0, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kSliceLhsConvertRhsHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kSliceLhsConvertRhsHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);
}

TEST_F(AllReduceSimplifierTest,
       DirectConvertHonorsFlagOneSidedSharedAndSingleUserChecks) {
  constexpr absl::string_view kOneSidedConvertHlo = R"(
HloModule m

sum_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

sum_f32 {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = f32[8] parameter(1)
  ar0 = bf16[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum_bf16
  ar1 = f32[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum_f32
  c0 = f32[8] convert(ar0)
  ROOT add = f32[8] add(c0, ar1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       RunPass(kOneSidedConvertHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 2);
  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kOneSidedConvertHlo, /*expect_change=*/true,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 1);

  constexpr absl::string_view kSharedConvertHlo = R"(
HloModule m

sum_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

ENTRY main {
  p0 = bf16[8] parameter(0)
  ar0 = bf16[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum_bf16
  c0 = f32[8] convert(ar0)
  ROOT add = f32[8] add(c0, c0)
}
)";

  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kSharedConvertHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/false));
  EXPECT_EQ(AllReduceCount(module), 1);
  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kSharedConvertHlo, /*expect_change=*/true,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 1);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              m::AllReduce(m::Add(m::Convert(m::Parameter(0)),
                                  m::Convert(m::Parameter(0)))));

  constexpr absl::string_view kMultiUserConvertHlo = R"(
HloModule m

sum_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

ENTRY main {
  p0 = bf16[8] parameter(0)
  p1 = bf16[8] parameter(1)
  ar0 = bf16[8] all-reduce(p0), replica_groups={{0,1}}, to_apply=sum_bf16
  ar1 = bf16[8] all-reduce(p1), replica_groups={{0,1}}, to_apply=sum_bf16
  c0 = f32[8] convert(ar0)
  c1 = f32[8] convert(ar1)
  add = f32[8] add(c0, c1)
  ROOT out = (f32[8], f32[8]) tuple(c0, add)
}
)";

  ASSERT_OK_AND_ASSIGN(module,
                       RunPass(kMultiUserConvertHlo, /*expect_change=*/false,
                               /*reassociate_converted_ar=*/true));
  EXPECT_EQ(AllReduceCount(module), 2);
}

}  // namespace
}  // namespace xla
