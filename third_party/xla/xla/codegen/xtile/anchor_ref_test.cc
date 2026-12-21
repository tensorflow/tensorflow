/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/codegen/xtile/anchor_ref.h"

#include <cstdint>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/tsl/platform/test.h"

namespace xla::xtile {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::FieldsAre;
using ::testing::HasSubstr;

using AnchorRefTest = HloHardwareIndependentTestBase;

TEST_F(AnchorRefTest, ResolvesAndFormatsArrayRoot) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      ROOT p = f32[2] parameter(0)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();
  const HloInstruction* root = FindInstruction(module.get(), "p");

  EXPECT_THAT(ResolveAnchorRef(body, "root"),
              IsOkAndHolds(FieldsAre(root, std::nullopt)));
  EXPECT_THAT(ResolveAnchorRef(body, "root@0"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {root, std::nullopt}),
              IsOkAndHolds("root"));
}

TEST_F(AnchorRefTest, ResolvesTupleElementAndDefaultsToFirst) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      ROOT pair = (f32[2], f32[2]) tuple(p, q)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();
  const HloInstruction* root = FindInstruction(module.get(), "pair");

  EXPECT_THAT(ResolveAnchorRef(body, "root"), IsOkAndHolds(FieldsAre(root, 0)));
  EXPECT_THAT(ResolveAnchorRef(body, "root@1"),
              IsOkAndHolds(FieldsAre(root, 1)));
  EXPECT_THAT(ResolveAnchorRef(body, "tuple.0@1"),
              IsOkAndHolds(FieldsAre(root, 1)));
}

TEST_F(AnchorRefTest, NumbersOccurrencesInPostorder) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      first = f32[2] negate(q)
      second = f32[2] negate(p)
      ROOT z = f32[2] add(second, first)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();
  const HloInstruction* first = FindInstruction(module.get(), "first");
  const HloInstruction* second = FindInstruction(module.get(), "second");

  // `second` precedes `first` in MakeInstructionPostOrder() despite appearing
  // after it in HLO text order because `z` visits its operands left-to-right.
  EXPECT_THAT(ResolveAnchorRef(body, "negate.0"),
              IsOkAndHolds(FieldsAre(second, std::nullopt)));
  EXPECT_THAT(ResolveAnchorRef(body, "negate.1"),
              IsOkAndHolds(FieldsAre(first, std::nullopt)));
  EXPECT_THAT(FormatAnchorRef(body, {second, std::nullopt}),
              IsOkAndHolds("negate.0"));
  EXPECT_THAT(FormatAnchorRef(body, {first, std::nullopt}),
              IsOkAndHolds("negate.1"));
  EXPECT_THAT(
      ResolveAnchorRef(body, "negate"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Ambiguous")));
}

TEST_F(AnchorRefTest, RoundTripsCanonicalReferences) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      x = f32[2] negate(q)
      y = f32[2] negate(x)
      z = f32[2] add(p, y)
      ROOT pair = (f32[2], f32[2]) tuple(z, x)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();

  struct Case {
    absl::string_view ref;
    const HloInstruction* expected_instr;
    std::optional<int64_t> expected_index;
  };
  const Case cases[] = {
      {"root@0", FindInstruction(module.get(), "pair"), 0},
      {"root@1", FindInstruction(module.get(), "pair"), 1},
      {"param.0", FindInstruction(module.get(), "p"), std::nullopt},
      {"param.1", FindInstruction(module.get(), "q"), std::nullopt},
      {"add", FindInstruction(module.get(), "z"), std::nullopt},
      {"negate.0", FindInstruction(module.get(), "x"), std::nullopt},
      {"negate.1", FindInstruction(module.get(), "y"), std::nullopt},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.ref);
    ASSERT_OK_AND_ASSIGN(AnchorRef anchor, ResolveAnchorRef(body, c.ref));
    EXPECT_THAT(anchor, FieldsAre(c.expected_instr, c.expected_index));
    EXPECT_THAT(FormatAnchorRef(body, anchor), IsOkAndHolds(c.ref));
  }
}

TEST_F(AnchorRefTest, RejectsMalformedAndDanglingReferences) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      x = f32[2] negate(q)
      y = f32[2] negate(x)
      z = f32[2] add(p, y)
      ROOT pair = (f32[2], f32[2]) tuple(z, x)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();

  for (absl::string_view ref :
       {"",         "%",      "%missing",    "x",
        "root.0",   "root@2", "root@-1",     "root@",
        "root@0@1", "param",  "parameter.0", "param.2",
        "negate.2", "add@0",  "multiply",    "add.",
        "add.+0",   "add. 0", "add.0.0",     "add.9223372036854775808"}) {
    SCOPED_TRACE(ref);
    EXPECT_THAT(ResolveAnchorRef(body, ref),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(AnchorRefTest, RejectsNonArrayOutputs) {
  ASSERT_OK_AND_ASSIGN(auto nested_tuple_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[] parameter(0)
      inner = (f32[]) tuple(p)
      ROOT outer = ((f32[])) tuple(inner)
    }
  )hlo"));
  const HloComputation& nested_tuple_body =
      *nested_tuple_module->entry_computation();
  const HloInstruction* outer =
      FindInstruction(nested_tuple_module.get(), "outer");
  EXPECT_THAT(
      ResolveAnchorRef(nested_tuple_body, "root@0"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
  EXPECT_THAT(
      FormatAnchorRef(nested_tuple_body, {outer, 0}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));

  ASSERT_OK_AND_ASSIGN(auto token_module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[] parameter(0)
      tok = token[] after-all()
      ROOT out = f32[] add-dependency(p, tok)
    }
  )hlo"));
  const HloComputation& token_body = *token_module->entry_computation();
  const HloInstruction* tok = FindInstruction(token_module.get(), "tok");
  EXPECT_THAT(
      ResolveAnchorRef(token_body, "after-all"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
  EXPECT_THAT(
      FormatAnchorRef(token_body, {tok, std::nullopt}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
}

TEST_F(AnchorRefTest, RejectsInvalidAnchorsWhenFormatting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      ROOT pair = (f32[2], f32[2]) tuple(p, q)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();
  const HloInstruction* array_instr = FindInstruction(module.get(), "p");
  const HloInstruction* tuple_root = FindInstruction(module.get(), "pair");

  ASSERT_OK_AND_ASSIGN(auto other_module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY other {
      ROOT p = f32[2] parameter(0)
    }
  )hlo"));
  const HloInstruction* foreign_instr =
      FindInstruction(other_module.get(), "p");

  EXPECT_THAT(FormatAnchorRef(body, {array_instr, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {tuple_root, std::nullopt}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {tuple_root, -1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {tuple_root, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {nullptr, std::nullopt}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(FormatAnchorRef(body, {foreign_instr, std::nullopt}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not in the fusion body")));
}

TEST_F(AnchorRefTest, ResolvesByInstructionNameAndFormatsCanonically) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      q = f32[2] parameter(1)
      neg.0 = f32[2] negate(q)
      x = f32[2] negate(neg.0)
      ROOT pair = (f32[2], f32[2]) tuple(p, x)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();
  const HloInstruction* p = FindInstruction(module.get(), "p");
  const HloInstruction* neg_0 = FindInstruction(module.get(), "neg.0");
  const HloInstruction* x = FindInstruction(module.get(), "x");
  const HloInstruction* pair = FindInstruction(module.get(), "pair");

  ASSERT_OK_AND_ASSIGN(AnchorRef neg_0_anchor,
                       ResolveAnchorRef(body, "%neg.0"));
  EXPECT_THAT(neg_0_anchor, FieldsAre(neg_0, std::nullopt));
  EXPECT_THAT(FormatAnchorRef(body, neg_0_anchor), IsOkAndHolds("negate.0"));

  ASSERT_OK_AND_ASSIGN(AnchorRef x_anchor, ResolveAnchorRef(body, "%x"));
  EXPECT_THAT(x_anchor, FieldsAre(x, std::nullopt));
  EXPECT_THAT(FormatAnchorRef(body, x_anchor), IsOkAndHolds("negate.1"));

  ASSERT_OK_AND_ASSIGN(AnchorRef p_anchor, ResolveAnchorRef(body, "%p"));
  EXPECT_THAT(p_anchor, FieldsAre(p, std::nullopt));
  EXPECT_THAT(FormatAnchorRef(body, p_anchor), IsOkAndHolds("param.0"));

  ASSERT_OK_AND_ASSIGN(AnchorRef pair_0_anchor,
                       ResolveAnchorRef(body, "%pair"));
  EXPECT_THAT(pair_0_anchor, FieldsAre(pair, 0));
  EXPECT_THAT(FormatAnchorRef(body, pair_0_anchor), IsOkAndHolds("root@0"));

  ASSERT_OK_AND_ASSIGN(AnchorRef pair_1_anchor,
                       ResolveAnchorRef(body, "%pair@1"));
  EXPECT_THAT(pair_1_anchor, FieldsAre(pair, 1));
  EXPECT_THAT(FormatAnchorRef(body, pair_1_anchor), IsOkAndHolds("root@1"));
}

TEST_F(AnchorRefTest, RejectsInvalidNamedReferences) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[2] parameter(0)
      x = f32[2] negate(p)
      tok = token[] after-all()
      dep = f32[2] add-dependency(x, tok)
      ROOT pair = (f32[2], f32[2]) tuple(p, dep)
    }
  )hlo"));
  const HloComputation& body = *module->entry_computation();

  EXPECT_THAT(ResolveAnchorRef(body, "%"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveAnchorRef(body, "%@0"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveAnchorRef(body, "%missing"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("instruction not found")));
  EXPECT_THAT(ResolveAnchorRef(body, "%x@0"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ResolveAnchorRef(body, "%pair@2"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of range")));
  EXPECT_THAT(
      ResolveAnchorRef(body, "%tok"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
}

}  // namespace
}  // namespace xla::xtile
