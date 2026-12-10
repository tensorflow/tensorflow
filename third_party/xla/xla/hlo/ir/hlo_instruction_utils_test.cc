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

#include "xla/hlo/ir/hlo_instruction_utils.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace hlo_instruction_utils {

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

class HloInstructionUtilsTest : public HloHardwareIndependentTestBase {};

TEST_F(HloInstructionUtilsTest, TestIsUnstridedSlice) {
  const char* hlo_text = R"(
    HloModule test
    ENTRY main {
      param = f32[2,8] parameter(0)
      strided_slice = f32[2,2] slice(param), slice={[0:2:1], [4:8:2]}
      unstrided_slice = f32[2,4] slice(param), slice={[0:2:1], [4:8:1]}
      ROOT tuple = (f32[2,2], f32[2,4]) tuple(strided_slice, unstrided_slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* unstrided_slice =
      hlo_query::FindInstruction(m->entry_computation(), "unstrided_slice");
  HloInstruction* strided_slice =
      hlo_query::FindInstruction(m->entry_computation(), "strided_slice");
  EXPECT_NE(unstrided_slice, nullptr);
  EXPECT_NE(strided_slice, nullptr);
  EXPECT_TRUE(IsUnstridedSlice(unstrided_slice));
  EXPECT_FALSE(IsUnstridedSlice(strided_slice));
}

TEST_F(HloInstructionUtilsTest, KeepsBitwidth) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(R"(
e {
  a = s8[2] parameter(0)
  b = s16[] bitcast(a)
  c = s16[] add(b, b)
})"));
  const HloInstruction& root = *m->entry_computation()->root_instruction();
  EXPECT_TRUE(KeepsBitwidth(root));
  EXPECT_FALSE(KeepsBitwidth(*root.operand(0)));
  EXPECT_TRUE(KeepsBitwidth(*root.operand(0)->operand(0)));
}

TEST_F(HloInstructionUtilsTest, TestAddOrUpdateVectorOfPairsAsAttribute) {
  const char* hlo = R"(
    HloModule test
    ENTRY main {
      ROOT param = s32[] parameter(0), frontend_attributes={foo="bar", baz="qux"}
    })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo));
  HloInstruction* param = m->entry_computation()->root_instruction();
  EXPECT_EQ(param->frontend_attributes().map().size(), 2);
  EXPECT_EQ(param->frontend_attributes().map().at("foo"), "bar");
  EXPECT_EQ(param->frontend_attributes().map().at("baz"), "qux");

  std::string new_key = "quux";
  std::vector<std::pair<int64_t, int64_t>> value = {{1, 2}, {3, 4}};
  AddOrUpdateVectorOfPairsAsAttribute(param, new_key, value);
  EXPECT_EQ(param->frontend_attributes().map().size(), 3);
  EXPECT_EQ(param->frontend_attributes().map().at("foo"), "bar");
  EXPECT_EQ(param->frontend_attributes().map().at("baz"), "qux");
  EXPECT_EQ(param->frontend_attributes().map().at("quux"), "{{1,2},{3,4}}");

  std::vector<std::pair<int64_t, int64_t>> new_value = {{5, 6}, {7, 8}};
  AddOrUpdateVectorOfPairsAsAttribute(param, new_key, new_value);
  EXPECT_EQ(param->frontend_attributes().map().size(), 3);
  EXPECT_EQ(param->frontend_attributes().map().at("foo"), "bar");
  EXPECT_EQ(param->frontend_attributes().map().at("baz"), "qux");
  EXPECT_EQ(param->frontend_attributes().map().at("quux"), "{{5,6},{7,8}}");
}

TEST_F(HloInstructionUtilsTest,
       UpdateFrontendAttributesPreservesUnrelatedAttributes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule test
    ENTRY main {
      ROOT input = s32[] parameter(0),
        frontend_attributes={keep="unchanged", conflict="old", remove="old", restore="old"}
    }
  )"));
  HloInstruction* input = module->entry_computation()->root_instruction();
  FrontendAttributes updates;
  (*updates.mutable_map())["conflict"] = "new";
  (*updates.mutable_map())["empty"] = "";
  (*updates.mutable_map())["restore"] = "new";

  UpdateFrontendAttributes(input, updates, {"remove", "restore"});
  UpdateFrontendAttributes(input, FrontendAttributes{});
  UpdateFrontendAttributes(input, input->frontend_attributes(), {"keep"});

  EXPECT_THAT(
      input->frontend_attributes().map(),
      UnorderedElementsAre(Pair("keep", "unchanged"), Pair("conflict", "new"),
                           Pair("empty", ""), Pair("restore", "new")));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_FullyBoundStart) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  sc-start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(sc-start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "sc-start");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {1}),
              IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_FullyBoundUpdate) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  update = ((f32[2,3]), f32[2,3], ()) call-update(start, p0)
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloAsyncInstruction* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  ASSERT_NE(start, nullptr);
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {0}),
              IsOkAndHolds(false));
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {1}),
              IsOkAndHolds(false));
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {0, 0}),
              IsOkAndHolds(false));
  HloAsyncInstruction* update =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "update"));
  ASSERT_NE(update, nullptr);
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(update, {1}),
              IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_PartiallyBoundStart) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  // Partially bound since no parameters are explicitly provided
  ROOT start = ((), (), s32[]) call-start(), to_apply=async_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));

  HloAsyncInstruction* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {0}),
              IsOkAndHolds(false));
}

TEST_F(HloInstructionUtilsTest, AreOperandsAndOutputFullyBound_FullyBoundDone) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* done = FindInstruction(module.get(), "done");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(done, {1}),
              IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_ErrorOnNonEmptyIndex) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {1, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start, {2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_EmptyIndexFullyBound2Tuple) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  sc-start = ((f32[2,3]), f32[2,3]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(sc-start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "sc-start");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start), IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_EmptyIndexFullyBound3Tuple) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  sc-start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(sc-start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "sc-start");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start), IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_EmptyIndexPartiallyBound) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  ROOT start = ((), (), s32[]) call-start(), to_apply=async_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start),
              IsOkAndHolds(false));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_InvalidSubIndex) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  // Partially bound, only binds p0 at index 0. Actual shape at {0} is (f32[2,3]).
  update = ((f32[2,3]), (), s32[]) call-update(start, p0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* update = FindInstruction(module.get(), "update");
  ASSERT_NE(update, nullptr);

  // Expected shape has parameters tuple (f32[2,3], f32[2,3]), so index {0, 1}
  // is valid in expected_shape. However, in `update`, only 1 parameter is
  // bound, so index {0, 1} is invalid in the actual shape.
  // Verify that the function returns false safely.
  ASSERT_OK_AND_ASSIGN(bool is_bound,
                       async::AreOperandsAndOutputFullyBound(update, {0, 1}));
  EXPECT_FALSE(is_bound);
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_InvalidOutputSubIndex) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  abs = f32[2,3] abs(p0)
  ROOT tuple = (f32[2,3], f32[2,3]) tuple(abs, abs)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  // Output not bound, shape at {1} is ().
  update = ((f32[2,3]), (), s32[]) call-update(start, p0)
  ROOT done = (f32[2,3], f32[2,3]) call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* update = FindInstruction(module.get(), "update");
  ASSERT_NE(update, nullptr);

  // Expected output has tuple shape (f32[2,3], f32[2,3]), so index {1, 1} is
  // valid in expected_shape. However, in `update`, the output is not bound, so
  // index {1, 1} is invalid in output_shape.
  // Verify that the function returns false safely.
  ASSERT_OK_AND_ASSIGN(bool is_bound,
                       async::AreOperandsAndOutputFullyBound(update, {1, 1}));
  EXPECT_FALSE(is_bound);
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_DoneBoundOutput) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  // Output is not bound here (index 1 is ()).
  update = ((f32[2,3]), (), s32[]) call-update(start, p0)
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* done = FindInstruction(module.get(), "done");
  ASSERT_NE(done, nullptr);

  // Verify that even though update doesn't bind the output, done does, making
  // it fully bound.
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(done), IsOkAndHolds(true));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_NonAsyncInstruction) {
  const char* const hlo = R"(
HloModule test

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ROOT add = f32[2,3] add(p0, p0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* add = FindInstruction(module.get(), "add");
  EXPECT_THAT(
      async::AreOperandsAndOutputFullyBound(add),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Instruction is not asynchronous")));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_NonTupleAsyncShape) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ROOT start = ((f32[2,3]), f32[2,3]) call-start(p0), to_apply=async_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  *start->mutable_shape() = ShapeUtil::MakeShape(F32, {2, 3});
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr(
                           "Expected async tuple shape to be a tuple")));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_TooSmallTupleAsyncShape) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ROOT start = ((f32[2,3]), f32[2,3]) call-start(p0), to_apply=async_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  *start->mutable_shape() =
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {2, 3})});
  EXPECT_THAT(async::AreOperandsAndOutputFullyBound(start),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr(
                           "Expected async tuple shape to be a tuple")));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_AsyncDoneNoOperands) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* done = FindInstruction(module.get(), "done");
  ASSERT_NE(done, nullptr);
  HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  start->DetachFromOperandsAndUsers();
  EXPECT_THAT(
      async::AreOperandsAndOutputFullyBound(done),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("is not part of a valid async chain")));
}

TEST_F(HloInstructionUtilsTest,
       AreOperandsAndOutputFullyBound_NoWrappedComputation) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ROOT start = ((f32[2,3]), f32[2,3]) call-start(p0), to_apply=async_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  start->ClearCalledComputations();
  EXPECT_THAT(
      async::AreOperandsAndOutputFullyBound(start),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("has no valid wrapped computation")));
}

TEST_F(HloInstructionUtilsTest, GetAsyncBoundOperandsTest) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  update = ((f32[2,3], f32[2,3]), f32[2,3], ()) call-update(start, p1)
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloAsyncInstruction* start =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "start"));
  HloAsyncInstruction* update =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "update"));
  HloAsyncInstruction* done =
      Cast<HloAsyncInstruction>(FindInstruction(module.get(), "done"));
  HloInstruction* p0 = module->entry_computation()->parameter_instruction(0);
  HloInstruction* p1 = module->entry_computation()->parameter_instruction(1);

  EXPECT_THAT(async::GetAsyncBoundOperands(start), ::testing::ElementsAre(p0));
  EXPECT_THAT(async::GetAsyncBoundOperands(update),
              ::testing::ElementsAre(p0, p1));
  EXPECT_THAT(async::GetAsyncBoundOperands(done),
              ::testing::ElementsAre(p0, p1));
}

TEST_F(HloInstructionUtilsTest, IsFirstFullyBound_LateBinding) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  update = ((f32[2,3]), f32[2,3], ()) call-update(start, p0)
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* update = FindInstruction(module.get(), "update");
  HloInstruction* done = FindInstruction(module.get(), "done");

  EXPECT_THAT(async::IsFirstFullyBound(start), IsOkAndHolds(false));
  EXPECT_THAT(async::IsFirstFullyBound(update), IsOkAndHolds(true));
  EXPECT_THAT(async::IsFirstFullyBound(done), IsOkAndHolds(false));
}

TEST_F(HloInstructionUtilsTest, IsFirstFullyBound_EarlyBinding) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0), to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* done = FindInstruction(module.get(), "done");

  EXPECT_THAT(async::IsFirstFullyBound(start), IsOkAndHolds(true));
  EXPECT_THAT(async::IsFirstFullyBound(done), IsOkAndHolds(false));
}
TEST_F(HloInstructionUtilsTest, IsFirstFullyBound_Parameterless) {
  const char* const hlo = R"(
HloModule test

async_computation {
  constant = f32[2,3] constant(1.0)
  ROOT abs = f32[2,3] abs(constant)
}

ENTRY main {
  start = ((), f32[2,3], s32[]) call-start(), to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* done = FindInstruction(module.get(), "done");

  EXPECT_THAT(async::IsFirstFullyBound(start), IsOkAndHolds(true));
  EXPECT_THAT(async::IsFirstFullyBound(done), IsOkAndHolds(false));
}

TEST_F(HloInstructionUtilsTest, IsFirstFullyBound_LateBinding_MultipleUpdates) {
  const char* const hlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  start = ((), (), s32[]) call-start(), to_apply=async_computation
  update1 = ((f32[2,3]), (), s32[]) call-update(start, p0)
  update2 = ((f32[2,3], f32[2,3]), f32[2,3], ()) call-update(update1, p1)
  ROOT done = f32[2,3] call-done(update2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* update1 = FindInstruction(module.get(), "update1");
  HloInstruction* update2 = FindInstruction(module.get(), "update2");
  HloInstruction* done = FindInstruction(module.get(), "done");

  EXPECT_THAT(async::IsFirstFullyBound(start), IsOkAndHolds(false));
  EXPECT_THAT(async::IsFirstFullyBound(update1), IsOkAndHolds(false));
  EXPECT_THAT(async::IsFirstFullyBound(update2), IsOkAndHolds(true));
  EXPECT_THAT(async::IsFirstFullyBound(done), IsOkAndHolds(false));
}

TEST_F(HloInstructionUtilsTest, IsFirstFullyBound_NonAsyncInstruction) {
  const char* const hlo = R"(
HloModule test

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ROOT add = f32[2,3] add(p0, p0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  HloInstruction* add = FindInstruction(module.get(), "add");
  EXPECT_THAT(
      async::IsFirstFullyBound(add),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Instruction is not asynchronous")));
}

TEST_F(HloInstructionUtilsTest, IsTopKStable) {
  const char* const hlo = R"(
    HloModule test

    compare-gt.1 {
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      p.0.lhs = f32[] parameter(0)
      p.0.rhs = f32[] parameter(1)
      ROOT compare = pred[] compare(p.0.lhs, p.0.rhs), direction=GT, order=TOTAL
    }

    ENTRY main {
      arg = f32[1024] parameter(0)
      topk_stable = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}, backend_config={is_stable = true}
      topk_unstable = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}, backend_config={is_stable = false}
      topk_default = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}
      ROOT tuple = tuple(topk_stable, topk_unstable, topk_default)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo));

  auto* topk_stable =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_stable"));
  auto* topk_unstable =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_unstable"));
  auto* topk_default =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_default"));

  EXPECT_TRUE(IsTopKStable(topk_stable));
  EXPECT_FALSE(IsTopKStable(topk_unstable));
  EXPECT_TRUE(IsTopKStable(topk_default));
}

TEST_F(HloInstructionUtilsTest, SetTopKStability) {
  const char* const hlo = R"(
    HloModule test

    compare-gt.1 {
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      p.0.lhs = f32[] parameter(0)
      p.0.rhs = f32[] parameter(1)
      ROOT compare = pred[] compare(p.0.lhs, p.0.rhs), direction=GT, order=TOTAL
    }

    ENTRY main {
      arg = f32[1024] parameter(0)
      topk_with_order = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}, backend_config={is_stable = true, order = "TOTAL"}
      topk_order_only = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}, backend_config={order = "TOTAL"}
      topk_empty = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-gt.1}
      ROOT tuple = tuple(topk_with_order, topk_order_only, topk_empty)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo));

  auto* topk_with_order = Cast<HloCustomCallInstruction>(
      FindInstruction(m.get(), "topk_with_order"));
  auto* topk_order_only = Cast<HloCustomCallInstruction>(
      FindInstruction(m.get(), "topk_order_only"));
  auto* topk_empty =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_empty"));

  SetTopKStability(topk_with_order, false);
  EXPECT_EQ(topk_with_order->raw_backend_config_string(),
            "{is_stable = false, order = \"TOTAL\"}");
  EXPECT_FALSE(IsTopKStable(topk_with_order));
  EXPECT_EQ(GetTopKOrder(topk_with_order), ComparisonOrder::kTotal);

  SetTopKStability(topk_order_only, false);
  EXPECT_EQ(topk_order_only->raw_backend_config_string(),
            "{order = \"TOTAL\", is_stable = false}");
  EXPECT_FALSE(IsTopKStable(topk_order_only));
  EXPECT_EQ(GetTopKOrder(topk_order_only), ComparisonOrder::kTotal);

  SetTopKStability(topk_empty, false);
  EXPECT_EQ(topk_empty->raw_backend_config_string(), "{is_stable = false}");
  EXPECT_FALSE(IsTopKStable(topk_empty));
}

TEST_F(HloInstructionUtilsTest, GetTopKOrder) {
  const char* const hlo = R"(
    HloModule test

    compare-true {
      p.1.lhs = s32[] parameter(2)
      p.1.rhs = s32[] parameter(3)
      p.0.lhs = f32[] parameter(0)
      p.0.rhs = f32[] parameter(1)
      ROOT c = pred[] constant(true)
    }

    ENTRY main {
      arg = f32[1024] parameter(0)
      topk_total = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-true}, backend_config={is_stable = true, order = "TOTAL"}
      topk_partial = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-true}, backend_config={is_stable = false, order = "PARTIAL"}
      topk_weak = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-true}, backend_config={is_stable = true, order = "WEAK"}
      topk_default = (f32[24], s32[24]) custom-call(arg), custom_call_target="TopK", called_computations={%compare-true}
      ROOT tuple = tuple(topk_total, topk_partial, topk_weak, topk_default)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo));

  auto* topk_total =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_total"));
  auto* topk_partial =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_partial"));
  auto* topk_weak =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_weak"));
  auto* topk_default =
      Cast<HloCustomCallInstruction>(FindInstruction(m.get(), "topk_default"));

  EXPECT_EQ(GetTopKOrder(topk_total), ComparisonOrder::kTotal);
  EXPECT_EQ(GetTopKOrder(topk_partial), ComparisonOrder::kPartial);
  EXPECT_EQ(GetTopKOrder(topk_weak), ComparisonOrder::kWeak);
  EXPECT_EQ(GetTopKOrder(topk_default), ComparisonOrder::kTotal);
}

TEST_F(HloInstructionUtilsTest, IsAllowedAsyncIntermediary) {
  const char* hlo_text = R"(
    HloModule test
    ENTRY main {
      p0 = f32[2,4] parameter(0)
      sharding = f32[2,4] custom-call(p0), custom_call_target="Sharding"
      ltg = f32[4,4] custom-call(p0), custom_call_target="LocalToGlobalShape"
      gtl = f32[4,4] custom-call(p0), custom_call_target="GlobalToLocalShape"
      sdy_ltg = f32[4,4] custom-call(p0), custom_call_target="xla.sdy.LocalToGlobalShape"
      sdy_gtl = f32[4,4] custom-call(p0), custom_call_target="xla.sdy.GlobalToLocalShape"
      sdy_frs = f32[2,4] custom-call(p0), custom_call_target="xla.sdy.FuncResultSharding"
      other_cc = f32[2,4] custom-call(p0), custom_call_target="SomeCustomCall"
      copy = f32[2,4] copy(p0)
      tup = (f32[2,4]) tuple(p0)
      gte = f32[2,4] get-tuple-element(tup), index=0
      barrier = f32[2,4] opt-barrier(p0)
      ROOT add = f32[2,4] add(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo_text));
  auto* sharding = FindInstruction(m.get(), "sharding");
  auto* ltg = FindInstruction(m.get(), "ltg");
  auto* gtl = FindInstruction(m.get(), "gtl");
  auto* sdy_ltg = FindInstruction(m.get(), "sdy_ltg");
  auto* sdy_gtl = FindInstruction(m.get(), "sdy_gtl");
  auto* sdy_frs = FindInstruction(m.get(), "sdy_frs");
  auto* other_cc = FindInstruction(m.get(), "other_cc");
  auto* copy = FindInstruction(m.get(), "copy");
  auto* tup = FindInstruction(m.get(), "tup");
  auto* gte = FindInstruction(m.get(), "gte");
  auto* barrier = FindInstruction(m.get(), "barrier");
  auto* add = FindInstruction(m.get(), "add");

  EXPECT_TRUE(sharding->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(sharding->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(ltg->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(ltg->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(gtl->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(gtl->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(sdy_ltg->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(sdy_ltg->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(sdy_gtl->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(sdy_gtl->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(sdy_frs->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_TRUE(sdy_frs->IsAllowedAsyncIntermediary());
  EXPECT_FALSE(other_cc->IsAllowedAsyncIntermediaryCustomCall());
  EXPECT_FALSE(other_cc->IsAllowedAsyncIntermediary());

  EXPECT_TRUE(copy->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(tup->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(gte->IsAllowedAsyncIntermediary());
  EXPECT_TRUE(barrier->IsAllowedAsyncIntermediary());
  EXPECT_FALSE(add->IsAllowedAsyncIntermediary());
}

TEST_F(HloInstructionUtilsTest, TraceAndPropagateDataflow) {
  const char* hlo_text = R"(
    HloModule test
    ENTRY main {
      p0 = f32[2,4] parameter(0)
      start = (f32[2,4]) custom-call(p0), custom_call_target="all-gather-start"
      gte0 = f32[2,4] get-tuple-element(start), index=0
      copy = f32[2,4] copy(gte0)
      sharding = f32[2,4] custom-call(copy), custom_call_target="Sharding"
      sdy_ltg = f32[2,4] custom-call(sharding), custom_call_target="xla.sdy.LocalToGlobalShape"
      tup = (f32[2,4]) tuple(sdy_ltg)
      gte1 = f32[2,4] get-tuple-element(tup), index=0
      barrier = f32[2,4] opt-barrier(gte1)
      done = f32[2,4] custom-call(barrier), custom_call_target="all-gather-done"

      ROOT dummy = tuple(done)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo_text));
  auto* start = FindInstruction(m.get(), "start");
  auto* gte0 = FindInstruction(m.get(), "gte0");
  auto* copy = FindInstruction(m.get(), "copy");
  auto* sharding = FindInstruction(m.get(), "sharding");
  auto* sdy_ltg = FindInstruction(m.get(), "sdy_ltg");
  auto* tup = FindInstruction(m.get(), "tup");
  auto* gte1 = FindInstruction(m.get(), "gte1");
  auto* barrier = FindInstruction(m.get(), "barrier");
  auto* done = FindInstruction(m.get(), "done");
  auto* p0 = FindInstruction(m.get(), "p0");

  // TraceDataflowPath: target overload and predicate overload.
  auto path = async::TraceDataflowPath(done, start);
  ASSERT_TRUE(path.has_value());
  EXPECT_EQ(path->size(), 7);

  auto pred_path =
      async::TraceDataflowPath(done, [](const HloInstruction* inst) {
        return inst->IsCustomCall("all-gather-start");
      });
  ASSERT_TRUE(pred_path.has_value());
  EXPECT_EQ(pred_path->first, start);
  EXPECT_EQ(pred_path->second.size(), 7);

  // TraceAsyncDataflow const and non-const with step recording.
  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(gte1, start, &steps), start);
  EXPECT_EQ(steps.size(), 6);

  const HloInstruction* const_gte1 = gte1;
  std::vector<async::AsyncTraceStepT<const HloInstruction>> const_steps;
  EXPECT_EQ(async::TraceAsyncDataflow(const_gte1, start, &const_steps), start);
  EXPECT_EQ(const_steps.size(), 6);

  // Negative and boundary cases.
  EXPECT_EQ(async::TraceAsyncDataflow(gte1, p0), nullptr);
  EXPECT_EQ(
      async::TraceAsyncDataflow(static_cast<HloInstruction*>(nullptr), start),
      nullptr);

  // PropagateDataflow: forward shape update through intermediaries.
  HloInstruction* replacement = m->entry_computation()->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2<float>(
          {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}})));
  replacement = m->entry_computation()->AddInstruction(
      HloInstruction::CreateTuple({replacement}));

  TF_ASSERT_OK_AND_ASSIGN(HloInstruction * propagated,
                          async::PropagateDataflow(*path, replacement));

  EXPECT_EQ(gte0->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(copy->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(sharding->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(sdy_ltg->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(tup->shape(),
            ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {4, 2})}));
  EXPECT_EQ(gte1->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(barrier->shape(), ShapeUtil::MakeShape(F32, {4, 2}));
  EXPECT_EQ(propagated, barrier);
}

TEST_F(HloInstructionUtilsTest, FindAsyncTraversal) {
  const char* hlo_text = R"(
    HloModule test

    async_comp {
      p0 = f32[2,4] parameter(0)
      p1 = f32[2,4] parameter(1)
      ROOT add = f32[2,4] add(p0, p1)
    }

    ENTRY main {
      p0 = f32[2,4] parameter(0)
      p1 = f32[2,4] parameter(1)
      start = ((f32[2,4]), (), s32[]) call-start(p0), to_apply=async_comp
      update = ((f32[2,4], f32[2,4]), f32[2,4], ()) call-update(start, p1)
      done = f32[2,4] call-done(update)

      ag_start = (f32[2,4], f32[4,4]) all-gather-start(p0), dimensions={0}
      ag_done = f32[4,4] all-gather-done(ag_start)

      ROOT dummy = (f32[2,4], f32[4,4]) tuple(done, ag_done)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnUnverifiedModule(hlo_text));
  auto* start = FindInstruction(m.get(), "start");
  auto* update = FindInstruction(m.get(), "update");
  auto* done = FindInstruction(m.get(), "done");
  auto* ag_start = FindInstruction(m.get(), "ag_start");
  auto* ag_done = FindInstruction(m.get(), "ag_done");

  // FindAsyncProducer vs FindAsyncStart across AsyncUpdate.
  EXPECT_EQ(async::FindAsyncProducer(done->operand(0)), update);
  EXPECT_EQ(async::FindAsyncStart(done->operand(0)), start);
  EXPECT_EQ(async::FindAsyncStart(done), start);
  EXPECT_EQ(async::FindAsyncProducer(update->operand(0)), start);
  EXPECT_EQ(async::FindAsyncStart(update->operand(0)), start);

  // FindAsyncConsumer vs FindAsyncDone across AsyncUpdate.
  EXPECT_EQ(async::FindAsyncConsumer(start), update);
  EXPECT_EQ(async::FindAsyncDone(start), done);
  EXPECT_EQ(async::FindAsyncConsumer(update), done);
  EXPECT_EQ(async::FindAsyncDone(update), done);
  EXPECT_EQ(async::FindAsyncConsumer(done), nullptr);
  EXPECT_EQ(async::FindAsyncDone(done), done);

  // Intermediary tracing.
  HloComputation* comp = m->entry_computation();
  HloInstruction* barrier = comp->AddInstruction(HloInstruction::CreateUnary(
      update->shape(), HloOpcode::kOptimizationBarrier, update));
  HloInstruction* tup =
      comp->AddInstruction(HloInstruction::CreateTuple({barrier}));
  HloInstruction* gte = comp->AddInstruction(
      HloInstruction::CreateGetTupleElement(barrier->shape(), tup, 0));
  ASSERT_TRUE(done->ReplaceOperandWith(0, gte).ok());

  EXPECT_EQ(async::FindAsyncProducer(gte), update);
  EXPECT_EQ(async::FindAsyncStart(gte), start);
  EXPECT_EQ(async::FindAsyncConsumer(barrier), done);
  EXPECT_EQ(async::FindAsyncDone(barrier), done);

  // Legacy collective operations.
  EXPECT_EQ(async::FindAsyncStart(ag_done), ag_start);
  EXPECT_EQ(async::FindAsyncConsumer(ag_start), ag_done);
  EXPECT_EQ(async::FindAsyncDone(ag_start), ag_done);
  EXPECT_EQ(async::FindAsyncDone(ag_done), ag_done);
}

TEST_F(HloInstructionUtilsTest, FindAsyncProducerThroughRebuiltContextTuple) {
  // When an async context tuple `ctx` is rebuilt from individual elements and
  // its operand subtuple `{0}` forwards a buffer shared with a sibling async
  // op `small`, TraceAsyncDataflow must follow the producer owned elements
  // `{1..n-1}` (`big_out`, `big_flag`) to `big` rather than element `{0}`.
  constexpr absl::string_view kHlo = R"(
HloModule test

slice_big {
  p0 = f32[8,4] parameter(0)
  i0 = s32[] parameter(1)
  ROOT ds = f32[4,4] dynamic-slice(p0, i0, i0), dynamic_slice_sizes={4,4}
}

slice_small {
  p0 = f32[8,4] parameter(0)
  i0 = s32[] parameter(1)
  ROOT ds = f32[2,4] dynamic-slice(p0, i0, i0), dynamic_slice_sizes={2,4}
}

ENTRY main {
  buf = f32[8,4] parameter(0)
  zero = s32[] constant(0)
  small = ((f32[8,4], s32[]), f32[2,4], s32[]) async-start(buf, zero), calls=slice_small
  big = ((f32[8,4], s32[]), f32[4,4], s32[]) async-start(buf, zero), calls=slice_big
  small_ops = (f32[8,4], s32[]) get-tuple-element(small), index=0
  small_buf = f32[8,4] get-tuple-element(small_ops), index=0
  big_ops = (f32[8,4], s32[]) get-tuple-element(big), index=0
  big_i = s32[] get-tuple-element(big_ops), index=1
  ops = (f32[8,4], s32[]) tuple(small_buf, big_i)
  big_out = f32[4,4] get-tuple-element(big), index=1
  big_flag = s32[] get-tuple-element(big), index=2
  ctx = ((f32[8,4], s32[]), f32[4,4], s32[]) tuple(ops, big_out, big_flag)
  big_done = f32[4,4] async-done(ctx)
  small_barrier = ((f32[8,4], s32[]), f32[2,4], s32[]) opt-barrier(small)
  small_done = f32[2,4] async-done(small_barrier)
  ROOT r = (f32[2,4], f32[4,4]) tuple(small_done, big_done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHlo));
  auto* small = FindInstruction(m.get(), "small");
  auto* small_done = FindInstruction(m.get(), "small_done");
  auto* big = FindInstruction(m.get(), "big");
  auto* ctx = FindInstruction(m.get(), "ctx");
  auto* big_done = FindInstruction(m.get(), "big_done");

  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(
                ctx, [](const HloInstruction* n) { return n->IsAsyncStart(); },
                &steps),
            big);
  // Recorded step at `ctx` must record operand index 1 (`big_out`), not 0.
  ASSERT_FALSE(steps.empty());
  EXPECT_EQ(steps.front().instruction, ctx);
  EXPECT_EQ(steps.front().operand_index, 1);

  EXPECT_EQ(async::FindAsyncProducer(ctx), big);
  EXPECT_EQ(async::FindAsyncStart(big_done), big);
  EXPECT_EQ(async::FindAsyncDone(big), big_done);
  EXPECT_EQ(async::FindAsyncDone(small), small_done);
}

TEST_F(HloInstructionUtilsTest, TraceAsyncDataflowMemoizesDeepWhileDiamond) {
  // Keep depth small enough that a memoization regression fails fast on the
  // visit-count bound (~2^16 paths) instead of hitting the test timeout.
  constexpr int kDepth = 16;
  std::string hlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

cond {
  p = (s32[], f32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}
)";
  for (int i = 0; i < kDepth; ++i) {
    absl::StrAppend(&hlo, "\nbody_", i, R"( {
  p = (s32[], f32[]) parameter(0)
  idx = s32[] get-tuple-element(p), index=0
  val = f32[] get-tuple-element(p), index=1
  ROOT r = (s32[], f32[]) tuple(idx, val)
}
)");
  }
  absl::StrAppend(&hlo, R"(
ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  start_ops = (f32[]) get-tuple-element(start), index=0
  w_init = (s32[], f32[]) tuple(zero, p0)
)");
  for (int i = 0; i < kDepth; ++i) {
    const std::string prev = (i == 0) ? "w_init" : absl::StrCat("w_", i - 1);
    absl::StrAppend(&hlo, "  w_", i, " = (s32[], f32[]) while(", prev,
                    "), condition=cond, body=body_", i, "\n");
  }
  absl::StrAppend(&hlo, "  dead_val = f32[] get-tuple-element(w_", kDepth - 1,
                  R"(), index=1
  ctx = ((f32[]), f32[], s32[]) tuple(start_ops, dead_val, zero)
  done = f32[] async-done(ctx)
  ROOT r = f32[] copy(done)
}
)");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* start_ops = FindInstruction(module.get(), "start_ops");
  HloInstruction* dead_val = FindInstruction(module.get(), "dead_val");
  HloInstruction* ctx = FindInstruction(module.get(), "ctx");

  int dead_visits = 0;
  auto count_and_match_start = [&](int& counter) {
    return [&counter](const HloInstruction* node) {
      ++counter;
      return node->IsAsyncStart();
    };
  };
  std::vector<async::AsyncTraceStep> dead_steps;
  EXPECT_EQ(async::TraceAsyncDataflow(
                dead_val, count_and_match_start(dead_visits), &dead_steps),
            nullptr);
  EXPECT_THAT(dead_steps, IsEmpty());
  // Each while loop has 6 instructions; permanent memoization bounds visits
  // linearly in `kDepth` instead of exploring 2^kDepth paths.
  EXPECT_LE(dead_visits, 10 * kDepth);

  int ctx_visits = 0;
  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(
      async::TraceAsyncDataflow(ctx, count_and_match_start(ctx_visits), &steps),
      start);
  EXPECT_LE(ctx_visits, 10 * kDepth);
  EXPECT_THAT(steps, ElementsAre(FieldsAre(ctx, 0), FieldsAre(start_ops, 0)));
  EXPECT_EQ(async::FindAsyncProducer(ctx), start);
}

TEST_F(HloInstructionUtilsTest, IsValidReverseShapeIndex) {
  const Shape scalar = ShapeUtil::MakeShape(F32, {});
  const Shape empty_tuple = ShapeUtil::MakeTupleShape({});
  const Shape flat_tuple =
      ShapeUtil::MakeTupleShape({scalar, ShapeUtil::MakeShape(S32, {})});
  const Shape asymmetric = ShapeUtil::MakeTupleShape({scalar, flat_tuple});

  EXPECT_TRUE(async::async_detail::IsValidReverseShapeIndex(scalar, {}));
  EXPECT_TRUE(async::async_detail::IsValidReverseShapeIndex(empty_tuple, {}));
  EXPECT_TRUE(async::async_detail::IsValidReverseShapeIndex(flat_tuple, {}));
  EXPECT_FALSE(async::async_detail::IsValidReverseShapeIndex(scalar, {0}));
  EXPECT_FALSE(async::async_detail::IsValidReverseShapeIndex(empty_tuple, {0}));
  EXPECT_FALSE(async::async_detail::IsValidReverseShapeIndex(flat_tuple, {-1}));
  EXPECT_FALSE(async::async_detail::IsValidReverseShapeIndex(flat_tuple, {2}));

  // LIFO stack `{0, 1}` means outer index 1 (`flat_tuple`), then inner index 0.
  EXPECT_TRUE(
      async::async_detail::IsValidReverseShapeIndex(asymmetric, {0, 1}));
  EXPECT_TRUE(
      async::async_detail::IsValidReverseShapeIndex(asymmetric, {1, 1}));
  EXPECT_FALSE(
      async::async_detail::IsValidReverseShapeIndex(asymmetric, {2, 1}));
  EXPECT_FALSE(
      async::async_detail::IsValidReverseShapeIndex(asymmetric, {-1, 1}));
  // `{1, 0}` means outer index 0 (`scalar`), which is not a tuple.
  EXPECT_FALSE(
      async::async_detail::IsValidReverseShapeIndex(asymmetric, {1, 0}));
}

TEST_F(HloInstructionUtilsTest,
       TraceAsyncDataflowThroughAsymmetricNestedTuple) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  pair = (((f32[]), f32[], s32[]), s32[]) tuple(start, zero)
  outer = (f32[], (((f32[]), f32[], s32[]), s32[])) tuple(p0, pair)
  inner = (((f32[]), f32[], s32[]), s32[]) get-tuple-element(outer), index=1
  leaf = ((f32[]), f32[], s32[]) get-tuple-element(inner), index=0
  ROOT done = f32[] async-done(leaf)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* pair = FindInstruction(module.get(), "pair");
  HloInstruction* outer = FindInstruction(module.get(), "outer");
  HloInstruction* inner = FindInstruction(module.get(), "inner");
  HloInstruction* leaf = FindInstruction(module.get(), "leaf");

  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(leaf, start, &steps), start);
  EXPECT_THAT(steps, ElementsAre(FieldsAre(leaf, 0), FieldsAre(inner, 0),
                                 FieldsAre(outer, 1), FieldsAre(pair, 0)));
  EXPECT_EQ(async::FindAsyncProducer(leaf), start);
}

TEST_F(HloInstructionUtilsTest, TraceAsyncDataflowMemoizesDistinctTupleSlots) {
  // Rebuilt context tuple `ctx` visits operand 1 (`from_slot1`) before operand
  // 0 (`from_slot0`). Permanent memoization must key on `(instr, ShapeIndex)`
  // so failing at `(shared, {1})` does not block `(shared, {0})`.
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  start_ops = (f32[]) get-tuple-element(start), index=0
  shared = ((f32[]), f32[]) tuple(start_ops, p0)
  from_slot0 = (f32[]) get-tuple-element(shared), index=0
  from_slot1 = f32[] get-tuple-element(shared), index=1
  ctx = ((f32[]), f32[], s32[]) tuple(from_slot0, from_slot1, zero)
  ROOT done = f32[] async-done(ctx)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* start_ops = FindInstruction(module.get(), "start_ops");
  HloInstruction* shared = FindInstruction(module.get(), "shared");
  HloInstruction* from_slot0 = FindInstruction(module.get(), "from_slot0");
  HloInstruction* ctx = FindInstruction(module.get(), "ctx");

  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(
                ctx, [](const HloInstruction* n) { return n->IsAsyncStart(); },
                &steps),
            start);
  EXPECT_THAT(steps,
              ElementsAre(FieldsAre(ctx, 0), FieldsAre(from_slot0, 0),
                          FieldsAre(shared, 0), FieldsAre(start_ops, 0)));
  EXPECT_EQ(async::FindAsyncProducer(ctx), start);
}

TEST_F(HloInstructionUtilsTest,
       TraceAsyncDataflowRollsBackFailedWhileBodyBranch) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[] parameter(0)
  ROOT r = f32[] copy(p0)
}

body {
  p = (((f32[]), f32[], s32[]), s32[]) parameter(0)
  state = ((f32[]), f32[], s32[]) get-tuple-element(p), index=0
  i = s32[] get-tuple-element(p), index=1
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  dead = f32[] constant(0.0)
  dead_ops = (f32[]) tuple(dead)
  dead_ctx = ((f32[]), f32[], s32[]) tuple(dead_ops, dead, one)
  ROOT t = (((f32[]), f32[], s32[]), s32[]) tuple(dead_ctx, next_i)
}

cond {
  p = (((f32[]), f32[], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=1
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  p0 = f32[] parameter(0)
  zero = s32[] constant(0)
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  init = (((f32[]), f32[], s32[]), s32[]) tuple(start, zero)
  w = (((f32[]), f32[], s32[]), s32[]) while(init), condition=cond, body=body
  epi = ((f32[]), f32[], s32[]) get-tuple-element(w), index=0
  ROOT done = f32[] async-done(epi)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* init = FindInstruction(module.get(), "init");
  HloInstruction* w = FindInstruction(module.get(), "w");
  HloInstruction* epi = FindInstruction(module.get(), "epi");

  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(epi, start, &steps), start);
  // The failed `w -> body ROOT t -> dead_ctx` branch must leave no stale steps.
  EXPECT_THAT(steps, ElementsAre(FieldsAre(epi, 0), FieldsAre(w, 0),
                                 FieldsAre(init, 0)));
}

TEST_F(HloInstructionUtilsTest, TraceAsyncDataflowThroughLoopCarriedSlotShift) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  done = f32[2,4] async-done(slot0)
  next_start = ((f32[2,4]), f32[2,4], s32[]) async-start(done), calls=async_comp
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, next_start, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  buf0 = f32[2,4] parameter(0)
  buf1 = f32[2,4] parameter(1)
  zero = s32[] constant(0)
  init_start0 = ((f32[2,4]), f32[2,4], s32[]) async-start(buf0), calls=async_comp
  init_start1 = ((f32[2,4]), f32[2,4], s32[]) async-start(buf1), calls=async_comp
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(init_start0, init_start1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
  epi_slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=1
  ROOT epi_done = f32[2,4] async-done(epi_slot1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* p = FindInstruction(module.get(), "p");
  HloInstruction* slot0 = FindInstruction(module.get(), "slot0");
  HloInstruction* slot1 = FindInstruction(module.get(), "slot1");
  HloInstruction* t = FindInstruction(module.get(), "t");
  HloInstruction* init = FindInstruction(module.get(), "init");
  HloInstruction* init_start0 = FindInstruction(module.get(), "init_start0");
  HloInstruction* init_start1 = FindInstruction(module.get(), "init_start1");
  HloInstruction* next_start = FindInstruction(module.get(), "next_start");
  HloInstruction* epi_slot0 = FindInstruction(module.get(), "epi_slot0");
  HloInstruction* epi_slot1 = FindInstruction(module.get(), "epi_slot1");
  HloInstruction* epi_done = FindInstruction(module.get(), "epi_done");
  HloInstruction* w = FindInstruction(module.get(), "w");

  EXPECT_EQ(async::FindAsyncProducer(slot0), init_start0);
  EXPECT_EQ(async::FindAsyncProducer(epi_slot0), init_start1);

  // Targeting `init_start1` from `slot0` fails on `init{0}` (rolling back that
  // branch), follows the `kParameter -> body ROOT` back-edge without adding a
  // synthetic step, and revisits `p` at `{1}`.
  std::vector<async::AsyncTraceStep> steps;
  EXPECT_EQ(async::TraceAsyncDataflow(slot0, init_start1, &steps), init_start1);
  EXPECT_THAT(steps, ElementsAre(FieldsAre(slot0, 0), FieldsAre(t, 0),
                                 FieldsAre(slot1, 0), FieldsAre(p, 0),
                                 FieldsAre(init, 1)));

  // `TraceDataflowPath` evaluates `is_target` before stopping at `kWhile`.
  EXPECT_THAT(async::TraceDataflowPath(epi_done, w),
              ::testing::Optional(ElementsAre(FieldsAre(epi_slot1, 0))));

  // Forward chain lookup does not enter while bodies, so `init_start1` has no
  // matched async-done even though `epi_slot0` / `slot0` trace back to it.
  EXPECT_EQ(async::FindAsyncDone(init_start1), nullptr);
  EXPECT_EQ(async::FindAsyncProducer(epi_slot1), next_start);
}

TEST_F(HloInstructionUtilsTest,
       TraceAsyncDataflowSlotShiftNonAsyncInitAndSyncReject) {
  // Pins verifier behavior when both loop init slots are non-async: consistent
  // with single-slot loops, HloVerifier accepts the module because `slot0`
  // reaches `next_start` via the rotating back-edge `{0} -> {1}`.
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  done = f32[2,4] async-done(slot0)
  next_start = ((f32[2,4]), f32[2,4], s32[]) async-start(done), calls=async_comp
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, next_start, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  HloInstruction* p = FindInstruction(module.get(), "p");
  HloInstruction* slot0 = FindInstruction(module.get(), "slot0");
  HloInstruction* slot1 = FindInstruction(module.get(), "slot1");
  HloInstruction* done = FindInstruction(module.get(), "done");
  HloInstruction* next_start = FindInstruction(module.get(), "next_start");
  HloInstruction* t = FindInstruction(module.get(), "t");
  HloInstruction* epi_slot0 = FindInstruction(module.get(), "epi_slot0");

  EXPECT_EQ(async::FindAsyncProducer(slot0), next_start);
  EXPECT_EQ(async::FindAsyncProducer(epi_slot0), next_start);

  // Direct TraceAsyncDataflow follows the rotating back-edge without recording
  // `kParameter -> body ROOT` steps, so the reversed path repeats `t` and
  // PropagateDataflow rejects it without mutating `t`/`slot1`.
  std::vector<async::AsyncTraceStep> backward_steps;
  EXPECT_EQ(async::TraceAsyncDataflow(done->mutable_operand(0), next_start,
                                      &backward_steps),
            next_start);
  std::vector<async::AsyncTraceStep> forward_steps(backward_steps.rbegin(),
                                                   backward_steps.rend());
  EXPECT_THAT(forward_steps, ElementsAre(FieldsAre(t, 1), FieldsAre(slot1, 0),
                                         FieldsAre(t, 0), FieldsAre(slot0, 0)));
  EXPECT_THAT(async::PropagateDataflow(forward_steps, next_start),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("Non-simple")));

  // TraceDataflowPath does not cross `kParameter`/`kWhile` loop boundaries, so
  // rewriters skip loop-carried pairs cleanly and ReplaceWithSyncVariant fails
  // without mutating `t`/`slot1` or introducing a cycle in `body`.
  EXPECT_EQ(async::TraceDataflowPath(done, next_start), std::nullopt);
  EXPECT_THAT(async::TraceDataflowPath(done, p),
              ::testing::Optional(ElementsAre(FieldsAre(slot0, 0))));
  EXPECT_THAT(
      body->ReplaceWithSyncVariant(next_start, done),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Could not trace")));
  EXPECT_EQ(t->operand(0), slot1);
  EXPECT_EQ(t->operand(1), next_start);
  EXPECT_EQ(slot1->operand(0), p);
  EXPECT_EQ(slot0->operand(0), p);
  EXPECT_EQ(body->MakeInstructionPostOrder().size(), body->instruction_count());
}

TEST_F(HloInstructionUtilsTest,
       PropagateDataflowRejectsNonSimpleAndCrossComputationPaths) {
  constexpr absl::string_view kHlo = R"(
HloModule test

other {
  p = f32[] parameter(0)
  ROOT c = f32[] copy(p)
}

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[2] parameter(1)
  c0 = f32[] copy(p0)
  t = (f32[], f32[]) tuple(c0, p0)
  g = f32[] get-tuple-element(t), index=0
  call_res = f32[] call(p0), to_apply=other
  ROOT out = (f32[], f32[]) tuple(g, call_res)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* p0 = FindInstruction(module.get(), "p0");
  HloInstruction* p1 = FindInstruction(module.get(), "p1");
  HloInstruction* c0 = FindInstruction(module.get(), "c0");
  HloInstruction* t = FindInstruction(module.get(), "t");
  HloInstruction* g = FindInstruction(module.get(), "g");
  HloInstruction* other_copy = FindInstruction(module.get(), "c");

  // Duplicate instruction in path (even with a valid step preceding it).
  std::vector<async::AsyncTraceStep> dup_path = {{t, 0}, {g, 0}, {t, 1}};
  EXPECT_THAT(async::PropagateDataflow(dup_path, p1),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("Non-simple")));
  EXPECT_EQ(t->operand(0), c0);
  EXPECT_EQ(t->shape().tuple_shapes(0), ShapeUtil::MakeShape(F32, {}));

  // Source revisited inside forward path.
  std::vector<async::AsyncTraceStep> source_cycle = {{c0, 0}};
  EXPECT_THAT(async::PropagateDataflow(source_cycle, c0),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("Non-simple")));

  // Step from a different computation.
  std::vector<async::AsyncTraceStep> cross_comp = {{c0, 0}, {other_copy, 0}};
  EXPECT_THAT(async::PropagateDataflow(cross_comp, p1),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("different computation")));
  EXPECT_EQ(c0->operand(0), p0);
  EXPECT_EQ(c0->shape(), ShapeUtil::MakeShape(F32, {}));
}

TEST_F(HloInstructionUtilsTest,
       PropagateDataflowRejectsOutOfBoundsAndShapeIncompatibleSteps) {
  constexpr absl::string_view kHlo = R"(
HloModule test

async_comp {
  ap0 = f32[] parameter(0)
  ROOT r = f32[] copy(ap0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[2] parameter(1)
  small_tup = (f32[]) tuple(p0)
  zero = s32[] constant(0)
  c0 = f32[] copy(p0)
  t = (f32[], f32[]) tuple(c0, p0)
  g0 = f32[] get-tuple-element(t), index=0
  g1 = f32[] get-tuple-element(t), index=1
  t_nested = ((f32[])) tuple(small_tup)
  g_outer = (f32[]) get-tuple-element(t_nested), index=0
  g_inner = f32[] get-tuple-element(g_outer), index=0
  zero_cc = f32[] custom-call(), custom_call_target="Sharding"
  start = ((f32[]), f32[], s32[]) async-start(p0), calls=async_comp
  start_ops = (f32[]) get-tuple-element(start), index=0
  ctx = ((f32[]), f32[], s32[]) tuple(start_ops, p0, zero)
  done = f32[] async-done(ctx)
  ROOT out = (f32[], f32[], f32[], f32[], f32[]) tuple(g0, g1, g_inner, zero_cc, done)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* p0 = FindInstruction(module.get(), "p0");
  HloInstruction* p1 = FindInstruction(module.get(), "p1");
  HloInstruction* small_tup = FindInstruction(module.get(), "small_tup");
  HloInstruction* c0 = FindInstruction(module.get(), "c0");
  HloInstruction* t = FindInstruction(module.get(), "t");
  HloInstruction* g0 = FindInstruction(module.get(), "g0");
  HloInstruction* g1 = FindInstruction(module.get(), "g1");
  HloInstruction* t_nested = FindInstruction(module.get(), "t_nested");
  HloInstruction* g_outer = FindInstruction(module.get(), "g_outer");
  HloInstruction* g_inner = FindInstruction(module.get(), "g_inner");
  HloInstruction* zero_cc = FindInstruction(module.get(), "zero_cc");
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* start_ops = FindInstruction(module.get(), "start_ops");
  HloInstruction* ctx = FindInstruction(module.get(), "ctx");
  HloInstruction* done = FindInstruction(module.get(), "done");
  const Shape scalar = ShapeUtil::MakeShape(F32, {});

  // Out-of-bounds operand indices on kTuple.
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {t, 2}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("out of bounds")));
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {t, -1}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("out of bounds")));
  EXPECT_EQ(c0->operand(0), p0);
  EXPECT_EQ(c0->shape(), scalar);

  // Unary step with zero operands.
  EXPECT_THAT(async::PropagateDataflow({{c0, 0}, {zero_cc, 0}}, p1),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("no operands")));
  EXPECT_EQ(c0->operand(0), p0);
  EXPECT_EQ(c0->shape(), scalar);

  // Non-tuple and too-small tuple shapes flowing into kGetTupleElement.
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {g0, 0}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Incompatible shape")));
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {g1, 0}}, small_tup),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Incompatible shape")));
  EXPECT_EQ(c0->operand(0), p0);
  EXPECT_EQ(c0->shape(), scalar);
  EXPECT_EQ(g0->operand(0), t);
  EXPECT_EQ(g1->operand(0), t);

  // Simulated nested tuple update catches downstream GTE shape mismatch before
  // mutating earlier steps.
  EXPECT_THAT(
      async::PropagateDataflow({{t_nested, 0}, {g_outer, 0}, {g_inner, 0}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Incompatible shape")));
  EXPECT_EQ(t_nested->operand(0), small_tup);
  EXPECT_EQ(g_outer->operand(0), t_nested);
  EXPECT_EQ(g_inner->operand(0), g_outer);

  // ReplaceWithSyncVariant on a rebuilt context tuple rejects non-tuple sync
  // replacement flowing into `start_ops = gte(start, 0)` without mutating it.
  EXPECT_THAT(
      module->entry_computation()->ReplaceWithSyncVariant(start, done),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Incompatible shape")));
  EXPECT_EQ(start_ops->operand(0), start);
  EXPECT_EQ(ctx->operand(0), start_ops);

  // Unverified kTuple whose shape is narrower than operand_count() or non-tuple
  // is also rejected before mutating earlier steps.
  const Shape orig_t_shape = t->shape();
  *t->mutable_shape() = ShapeUtil::MakeTupleShape({scalar});
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {t, 1}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("out of bounds")));
  *t->mutable_shape() = scalar;
  EXPECT_THAT(
      async::PropagateDataflow({{c0, 0}, {t, 0}}, p1),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Expected tuple shape")));
  *t->mutable_shape() = orig_t_shape;
  EXPECT_EQ(c0->operand(0), p0);
  EXPECT_EQ(c0->shape(), scalar);
}

TEST_F(HloInstructionUtilsTest,
       TraceAsyncDataflowTerminatesOnMalformedCyclicWhile) {
  // Guards the IsValidReverseShapeIndex termination bound against unbounded
  // LIFO ShapeIndex growth under `(instr, ShapeIndex)` memoization on
  // unverified cyclic while bodies with mismatched tuple depths.
  constexpr absl::string_view kHlo = R"(
HloModule test

body {
  p = ((f32[])) parameter(0)
  ROOT r = (f32[]) get-tuple-element(p), index=0
}

cond {
  p = ((f32[])) parameter(0)
  ROOT c = pred[] constant(false)
}

ENTRY main {
  init = ((f32[])) parameter(0)
  ROOT w = ((f32[])) while(init), condition=cond, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  HloInstruction* root = FindInstruction(module.get(), "r");
  EXPECT_EQ(async::FindAsyncProducer(root), nullptr);
}

TEST_F(HloInstructionUtilsTest,
       FindAsyncStartTerminatesOnRotatingWhileAsyncUpdateCycle) {
  // With `(instr, ShapeIndex)` memoization, a rotating `while` body with
  // non-async init slots traces `slot0` back to `u0` itself. `FindAsyncStart`
  // must detect repeated `async-update` producers and return nullptr.
  constexpr absl::string_view kSelfLoopHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  u0 = ((f32[2,4]), f32[2,4], s32[]) async-update(slot0), calls=async_comp
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(slot1, u0, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> self_loop_module,
                       ParseAndReturnVerifiedModule(kSelfLoopHlo));
  HloInstruction* slot0 = FindInstruction(self_loop_module.get(), "slot0");
  HloInstruction* u0 = FindInstruction(self_loop_module.get(), "u0");
  const HloInstruction* const_u0 = u0;
  EXPECT_EQ(async::FindAsyncProducer(slot0), u0);
  EXPECT_EQ(async::FindAsyncStart(u0), nullptr);
  EXPECT_EQ(async::FindAsyncStart(const_u0), nullptr);

  // Two-update rotating cycle (`upd0 -> upd1 -> upd0`) with a downstream
  // `async-done` lasso also terminates with nullptr.
  constexpr absl::string_view kTwoCycleHlo = R"(
HloModule test

async_comp {
  p0 = f32[2,4] parameter(0)
  ROOT r = f32[2,4] copy(p0)
}

body {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=0
  slot1 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(p), index=1
  i = s32[] get-tuple-element(p), index=2
  upd0 = ((f32[2,4]), f32[2,4], s32[]) async-update(slot0), calls=async_comp
  upd1 = ((f32[2,4]), f32[2,4], s32[]) async-update(slot1), calls=async_comp
  done = f32[2,4] async-done(upd0)
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ROOT t = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(upd1, upd0, next_i)
}

cond {
  p = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(p), index=2
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY main {
  dummy0 = ((f32[2,4]), f32[2,4], s32[]) parameter(0)
  dummy1 = ((f32[2,4]), f32[2,4], s32[]) parameter(1)
  zero = s32[] constant(0)
  init = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) tuple(dummy0, dummy1, zero)
  w = (((f32[2,4]), f32[2,4], s32[]), ((f32[2,4]), f32[2,4], s32[]), s32[]) while(init), condition=cond, body=body
  ROOT epi_slot0 = ((f32[2,4]), f32[2,4], s32[]) get-tuple-element(w), index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> two_cycle_module,
                       ParseAndReturnUnverifiedModule(kTwoCycleHlo));
  HloInstruction* cycle_upd0 = FindInstruction(two_cycle_module.get(), "upd0");
  HloInstruction* cycle_done = FindInstruction(two_cycle_module.get(), "done");
  EXPECT_EQ(async::FindAsyncStart(cycle_upd0), nullptr);
  EXPECT_EQ(async::FindAsyncStart(cycle_done), nullptr);
}

}  // namespace

}  // namespace hlo_instruction_utils

}  // namespace xla
