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

#include "xla/hlo/transforms/call_outliner.h"

#include <algorithm>
#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/call_marker.h"
#include "xla/layout_util.h"

namespace xla {
namespace {

class CallOutlinerTest : public HloHardwareIndependentTestBase {
 protected:
  // Helper to parse, run marker, inliner, and outliner.
  absl::StatusOr<std::unique_ptr<HloModule>> ParseInlineAndOutline(
      absl::string_view hlo_string) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_string));
    CallInliner call_inliner;
    CallMarker call_marker(call_inliner);
    ABSL_ASSIGN_OR_RETURN(bool marked, call_marker.Run(module.get()));
    EXPECT_TRUE(marked);

    ABSL_ASSIGN_OR_RETURN(bool inlined, call_inliner.Run(module.get()));
    EXPECT_TRUE(inlined);

    CallOutliner call_outliner;
    ABSL_ASSIGN_OR_RETURN(bool outlined, call_outliner.Run(module.get()));
    EXPECT_TRUE(outlined);
    return module;
  }

  // Helper to parse and run outliner only (for pre-marked modules).
  absl::StatusOr<std::unique_ptr<HloModule>> OutlineModule(
      absl::string_view hlo_string) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_string));
    CallOutliner call_outliner;
    ABSL_ASSIGN_OR_RETURN(bool outlined, call_outliner.Run(module.get()));
    EXPECT_TRUE(outlined);
    return module;
  }

  // Helper to find a call instruction by the prefix name of its target
  // computation.
  HloInstruction* FindCallByName(HloComputation* computation,
                                 absl::string_view name) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCall &&
          absl::StartsWith(instruction->to_apply()->name(), name)) {
        return instruction;
      }
    }
    return nullptr;
  }

  // Helper to count the number of call instructions in a computation.
  int CountCalls(HloComputation* computation) {
    int count = 0;
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCall) {
        count++;
      }
    }
    return count;
  }
};

TEST_F(CallOutlinerTest, OutlineSingleCall) {
  const absl::string_view hlo_string = R"(
  HloModule outline

a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
}

ENTRY entry {
  c = f32[] constant(1)
  call = f32[] call(c), to_apply=a
  ROOT tuple = (f32[], f32[]) tuple(call, c)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule outline, entry_computation_layout={()->(f32[], f32[])}

a.1 {
  p0 = f32[] parameter(0)
  ROOT add.2 = f32[] add(p0, p0)
}

ENTRY entry {
  c = f32[] constant(1)
  call = f32[] call(c), to_apply=a.1
  ROOT tuple = (f32[], f32[]) tuple(call, c)
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlineRootCall) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT a = f32[] call(c), to_apply=a
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->f32[]}

a.1 {
  p0 = f32[] parameter(0)
  ROOT add.2 = f32[] add(p0, p0)
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT a = f32[] call(c), to_apply=a.1
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlineNestedCalls) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

c {
    p = f32[] parameter(0)
    ROOT result = f32[] add(p, p)
}

b {
    p = f32[] parameter(0)
    ROOT result = f32[] call(p), to_apply=c
}

a {
    p = f32[] parameter(0)
    ROOT result = f32[] call(p), to_apply=b
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT result = f32[] call(c), to_apply=a
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->f32[]}

c.1 {
  p0 = f32[] parameter(0)
  ROOT result.7 = f32[] add(p0, p0)
}

b.1 {
  p0.1 = f32[] parameter(0)
  ROOT result.8 = f32[] call(p0.1), to_apply=c.1
}

a.1 {
  p0.2 = f32[] parameter(0)
  ROOT result.9 = f32[] call(p0.2), to_apply=b.1
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT result.3 = f32[] call(c), to_apply=a.1
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlineCallWithCapturedValue) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    ext = f32[] parameter(1)
    before = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte = f32[] get-tuple-element(before), index=0
    add = f32[] add(gte, ext)
    ROOT after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={(f32[], f32[])->f32[]}

a {
  p0.1 = f32[] parameter(0)
  extra_1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(p0.1, extra_1)
}

ENTRY inline {
  p0 = f32[] parameter(0)
  ext = f32[] parameter(1)
  ROOT call = f32[] call(p0, ext), to_apply=a
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, MultipleSequentialCalls) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
}
b {
    p = f32[] parameter(0)
    ROOT mul = f32[] multiply(p, p)
}

ENTRY inline {
  c = f32[] constant(1)
  call_a = f32[] call(c), to_apply=a
  ROOT call_b = f32[] call(call_a), to_apply=b
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->f32[]}

a.1 {
  p0 = f32[] parameter(0)
  ROOT add.2 = f32[] add(p0, p0)
}

b.1 {
  p0.1 = f32[] parameter(0)
  ROOT mul.2 = f32[] multiply(p0.1, p0.1)
}

ENTRY inline {
  c = f32[] constant(1)
  call_a = f32[] call(c), to_apply=a.1
  ROOT call_b = f32[] call(call_a), to_apply=b.1
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlinedComputationsWithSameMarkerHaveUniqueNames) {
  // Two separate blocks carry the same marked name, as happens when one
  // computation is called twice and both call sites are inlined.
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before0 = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte0 = f32[] get-tuple-element(before0), index=0
    add0 = f32[] add(gte0, gte0)
    after0 = f32[] custom-call(add0), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
    before1 = (f32[]) custom-call(after0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte1 = f32[] get-tuple-element(before1), index=0
    add1 = f32[] add(gte1, gte1)
    ROOT after1 = f32[] custom-call(add1), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  EXPECT_EQ(CountCalls(module->entry_computation()), 2);
  EXPECT_OK(module->CheckUniqueNamesAndIdsForComputationsAndInstructions());
}

TEST_F(CallOutlinerTest, ComputationCalledTwiceRoundTripsWithUniqueNames) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY inline {
    c = f32[] constant(1)
    call0 = f32[] call(c), to_apply=a
    ROOT call1 = f32[] call(call0), to_apply=a
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  EXPECT_EQ(CountCalls(module->entry_computation()), 2);
  EXPECT_OK(module->CheckUniqueNamesAndIdsForComputationsAndInstructions());
}

TEST_F(CallOutlinerTest, CallWithMultipleArguments) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

a {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY inline {
  c1 = f32[] constant(1)
  c2 = f32[] constant(2)
  ROOT result = f32[] call(c1, c2), to_apply=a
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->f32[]}

a.1 {
  p0.1 = f32[] parameter(0)
  p1.1 = f32[] parameter(1)
  ROOT add.2 = f32[] add(p0.1, p1.1)
}

ENTRY inline {
  c1 = f32[] constant(1)
  c2 = f32[] constant(2)
  ROOT result = f32[] call(c1, c2), to_apply=a.1
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlineCallWithBitcastBody) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

a {
    p = f32[] parameter(0)
    ROOT result = f32[] bitcast(p)
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT result = f32[] call(c), to_apply=a
  })";

  // Use bitcast as a no-op that might be simplified away, or just return
  // parameter directly.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->f32[]}

a.1 {
  p0 = f32[] parameter(0)
  ROOT result.3 = f32[] bitcast(p0)
}

ENTRY inline {
  c = f32[] constant(1)
  ROOT result.1 = f32[] call(c), to_apply=a.1
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, ErrorOnUnbalancedDeeplyNestedCalls) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    a_before = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    a_gte = f32[] get-tuple-element(a_before), index=0

    b_before = (f32[]) custom-call(a_gte), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="b"}
    b_gte = f32[] get-tuple-element(b_before), index=0

    c_before = (f32[]) custom-call(b_gte), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="c"}
    c_gte = f32[] get-tuple-element(c_before), index=0

    add = f32[] add(c_gte, c_gte)

    b_after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="b"}

    ROOT a_after = f32[] custom-call(b_after), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  })";

  auto module_or = OutlineModule(hlo_string);
  EXPECT_FALSE(module_or.status().ok());
  EXPECT_EQ(module_or.status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(module_or.status().message(),
                                "Found _after marker for b but nested _before "
                                "marker for c was not closed."));
}

TEST_F(CallOutlinerTest, ErrorOnOverlappingMarkers) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    a_before = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    a_gte = f32[] get-tuple-element(a_before), index=0

    b_before = (f32[]) custom-call(a_gte), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="b"}
    b_gte = f32[] get-tuple-element(b_before), index=0

    add = f32[] add(b_gte, b_gte)

    a_after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}

    ROOT b_after = f32[] custom-call(a_after), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="b"}
  })";

  auto module_or = OutlineModule(hlo_string);
  EXPECT_FALSE(module_or.status().ok());
  EXPECT_EQ(module_or.status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(module_or.status().message(),
                                "Found _after marker for a but nested _before "
                                "marker for b was not closed."));
}

TEST_F(CallOutlinerTest, ErrorOnAbandonedBeforeMarker) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte = f32[] get-tuple-element(before), index=0
    ROOT add = f32[] add(gte, gte)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CallOutliner call_outliner;
  auto status = call_outliner.Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Found _before marker without matching _after marker for a"));
}

TEST_F(CallOutlinerTest, ErrorOnMultipleAbandonedBeforeMarkers) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before1 = (f32[]) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte1 = f32[] get-tuple-element(before1), index=0

    before2 = (f32[]) custom-call(gte1), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="b"}
    gte2 = f32[] get-tuple-element(before2), index=0

    ROOT add = f32[] add(gte2, gte2)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CallOutliner call_outliner;
  auto status = call_outliner.Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Found _before marker without matching _after marker for a"));
}

TEST_F(CallOutlinerTest, ErrorOnAbandonedAfterMarkers) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    add1 = f32[] add(p0, p0)
    after1 = f32[] custom-call(add1), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
    add2 = f32[] add(after1, after1)
    ROOT after2 = f32[] custom-call(add2), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="b"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CallOutliner call_outliner;
  auto status = call_outliner.Run(module.get()).status();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Found _after marker without matching _before marker for a"));
}

TEST_F(CallOutlinerTest, OutlineCallWithMissingFrontendAttributes) {
  // This test verifies that call marking and outlining work when frontend
  // attributes are missing, or name inside the frontend attributes is not set.
  const absl::string_view hlo_string =
      R"(HloModule inline_module, entry_computation_layout={()->(f32[], f32[])}

ENTRY inline {
  K = f32[] constant(1)
  custom-call = (f32[]) custom-call(K), custom_call_target="__xla_internal_call_marker_before", custom_call_has_side_effect=true, frontend_attributes={}
  get-tuple-element = f32[] get-tuple-element(custom-call), index=0
  a = f32[] add(get-tuple-element, get-tuple-element)
  custom-call.1 = f32[] custom-call(a), custom_call_target="__xla_internal_call_marker_after", custom_call_has_side_effect=true
  ROOT tuple = (f32[], f32[]) tuple(custom-call.1, K)
}

)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={()->(f32[], f32[])}

outlined_computation {
  p0 = f32[] parameter(0)
  ROOT a.1 = f32[] add(p0, p0)
}

ENTRY inline {
  K = f32[] constant(1)
  call = f32[] call(K), to_apply=outlined_computation
  ROOT tuple = (f32[], f32[]) tuple(call, K)
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

// Visualization of the call graph:
//
//       ENTRY
//       /   \
//    node3 --> node2
//     |         |  \
//     |         |   leaf
//     |         |
//     +------> node1
//               |
//              leaf
TEST_F(CallOutlinerTest, OutlineNestedAndSharedCalls) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  leaf {
    p = f32[] parameter(0)
    ROOT result = f32[] add(p, p)
  }

  node1 {
    p = f32[] parameter(0)
    ROOT result = f32[] call(p), to_apply=leaf
  }

  node2 {
    p = f32[] parameter(0)
    c1 = f32[] call(p), to_apply=leaf
    c2 = f32[] call(c1), to_apply=node1
    ROOT result = f32[] add(c1, c2)
  }

  node3 {
    p = f32[] parameter(0)
    c1 = f32[] call(p), to_apply=node2
    c2 = f32[] call(p), to_apply=node1
    ROOT result = f32[] add(c1, c2)
  }

  ENTRY inline {
    c = f32[] constant(1)
    c1 = f32[] call(c), to_apply=node3
    c2 = f32[] call(c), to_apply=node2
    ROOT result = f32[] add(c1, c2)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  std::string original_str = module->ToString();

  CallInliner call_inliner;
  CallMarker call_marker(call_inliner);
  ASSERT_OK_AND_ASSIGN(bool marked, call_marker.Run(module.get()));
  EXPECT_TRUE(marked);

  ASSERT_OK_AND_ASSIGN(bool inlined, call_inliner.Run(module.get()));
  EXPECT_TRUE(inlined);

  CallOutliner call_outliner;
  ASSERT_OK_AND_ASSIGN(bool outlined, call_outliner.Run(module.get()));
  EXPECT_TRUE(outlined);

  // Verify structure.
  HloComputation* entry = module->entry_computation();

  // Entry should have calls to node3 and node2.
  HloInstruction* call_node3 = FindCallByName(entry, "node3");
  ASSERT_NE(call_node3, nullptr);
  HloInstruction* call_node2 = FindCallByName(entry, "node2");
  ASSERT_NE(call_node2, nullptr);

  // node3 should have calls to node2 and node1.
  HloInstruction* call_node3_node2 =
      FindCallByName(call_node3->to_apply(), "node2");
  ASSERT_NE(call_node3_node2, nullptr);
  HloInstruction* call_node3_node1 =
      FindCallByName(call_node3->to_apply(), "node1");
  ASSERT_NE(call_node3_node1, nullptr);

  // node2 should have calls to leaf and node1.
  HloInstruction* call_node2_leaf =
      FindCallByName(call_node2->to_apply(), "leaf");
  ASSERT_NE(call_node2_leaf, nullptr);
  HloInstruction* call_node2_node1 =
      FindCallByName(call_node2->to_apply(), "node1");
  ASSERT_NE(call_node2_node1, nullptr);

  // call_node2_node1 (node1) should have calls to leaf.
  HloInstruction* call_node1_leaf =
      FindCallByName(call_node2_node1->to_apply(), "leaf");
  ASSERT_NE(call_node1_leaf, nullptr);

  // call_node3_node1 (node1) should also have calls to leaf.
  HloInstruction* call_node3_node1_leaf =
      FindCallByName(call_node3_node1->to_apply(), "leaf");
  ASSERT_NE(call_node3_node1_leaf, nullptr);

  EXPECT_NE(module->ToString(), original_str);
}
TEST_F(CallOutlinerTest, OutlineCallWithTupleUserOfBeforeMarker) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    before = (f32[], f32[]) custom-call(p0, p1), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte0 = f32[] get-tuple-element(before), index=0
    gte1 = f32[] get-tuple-element(before), index=1
    add = f32[] add(gte0, gte1)
    nested_tuple = ((f32[], f32[])) tuple(before)
    after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
    ROOT root = (f32[], ((f32[], f32[]))) tuple(after, nested_tuple)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  // Verify that 'before' is gone.
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall) {
      EXPECT_NE(inst->custom_call_target(), kCallMarkerBeforeTarget);
    }
  }

  // Verify that nested_tuple now uses a reconstructed tuple.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* nested_tuple = root->operand(1);
  ASSERT_EQ(nested_tuple->opcode(), HloOpcode::kTuple);
  const HloInstruction* reconstructed_tuple = nested_tuple->operand(0);
  ASSERT_EQ(reconstructed_tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(reconstructed_tuple->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(reconstructed_tuple->operand(1)->opcode(), HloOpcode::kParameter);
}

TEST_F(CallOutlinerTest, OutlineCallWithNonTupleBeforeMarker) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before = f32[] custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    add = f32[] add(before, before)
    ROOT after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  // Verify that 'before' is gone.
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall) {
      EXPECT_NE(inst->custom_call_target(), kCallMarkerBeforeTarget);
    }
  }

  // Verify that 'add' now uses 'p0' directly.
  HloInstruction* call_a = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call_a, nullptr);

  // The outlined computation root should be an add of parameter 0 and parameter
  // 0.
  HloComputation* outlined_comp = call_a->to_apply();
  HloInstruction* root = outlined_comp->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kParameter);

  // The call instruction itself should have p0 as operand.
  EXPECT_EQ(call_a->operand(0)->opcode(), HloOpcode::kParameter);
}

TEST_F(CallOutlinerTest, OutlineCallWithMultipleOutputs) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    before = (f32[], f32[]) custom-call(p0, p1), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    gte0 = f32[] get-tuple-element(before), index=0
    gte1 = f32[] get-tuple-element(before), index=1
    add = f32[] add(gte0, gte1)
    sub = f32[] subtract(gte0, gte1)
    ROOT after = (f32[], f32[]) custom-call(add, sub), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

a {
  p0.1 = f32[] parameter(0)
  p1.1 = f32[] parameter(1)
  add.1 = f32[] add(p0.1, p1.1)
  sub.1 = f32[] subtract(p0.1, p1.1)
  ROOT tuple = (f32[], f32[]) tuple(add.1, sub.1)
}

ENTRY inline {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT call = (f32[], f32[]) call(p0, p1), to_apply=a
}

)";

  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, OutlineConsecutiveCallsWithSharedConstant) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before_a = f32[] custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    c1 = f32[] constant(1.0)
    add_a = f32[] add(before_a, c1)
    after_a = f32[] custom-call(add_a), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
    before_b = f32[] custom-call(after_a), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="b"}
    add_b = f32[] add(before_b, c1)
    ROOT after_b = f32[] custom-call(add_b), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="b"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  const absl::string_view expected_hlo =
      R"(HloModule inline_module, entry_computation_layout={(f32[])->f32[]}

a {
  p0.1 = f32[] parameter(0)
  c1.1 = f32[] constant(1)
  ROOT add_a.1 = f32[] add(p0.1, c1.1)
}

b {
  p0.2 = f32[] parameter(0)
  c1.clone = f32[] constant(1)
  ROOT add_b.1 = f32[] add(p0.2, c1.clone)
}

ENTRY inline {
  p0 = f32[] parameter(0)
  call = f32[] call(p0), to_apply=a
  ROOT call.1 = f32[] call(call), to_apply=b
}

)";
  EXPECT_EQ(module->ToString(HloPrintOptions::ShortParsable()), expected_hlo);
}

TEST_F(CallOutlinerTest, RetainOpMetadata) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY entry {
    c = f32[] constant(1)
    call = f32[] call(c), to_apply=a, metadata={op_type="my_op" op_name="my_name" source_file="my_file.py" source_line=123}
    ROOT tuple = (f32[], f32[]) tuple(call, c)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->metadata().op_type(), "my_op");
  EXPECT_EQ(call->metadata().op_name(), "my_name");
  EXPECT_EQ(call->metadata().source_file(), "my_file.py");
  EXPECT_EQ(call->metadata().source_line(), 123);
}

TEST_F(CallOutlinerTest, RetainFrontendAttributes) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY entry {
    c = f32[] constant(1)
    call = f32[] call(c), to_apply=a, frontend_attributes={key1="val1", key2="val2"}
    ROOT tuple = (f32[], f32[]) tuple(call, c)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);
  ASSERT_TRUE(call->has_frontend_attributes());
  EXPECT_EQ(call->frontend_attributes().map().at("key1"), "val1");
  EXPECT_EQ(call->frontend_attributes().map().at("key2"), "val2");
}

TEST_F(CallOutlinerTest, RetainBackendConfig) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module

  ENTRY inline {
    p0 = f32[] parameter(0)
    before = f32[] custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    add = f32[] add(before, before)
    ROOT after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}, backend_config="my_backend_config"
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->raw_backend_config_string(), "my_backend_config");
}

TEST_F(CallOutlinerTest, RetainSharding) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY entry {
    c = f32[] constant(1)
    call = f32[] call(c), to_apply=a, sharding={replicated}
    ROOT tuple = (f32[], f32[]) tuple(call, c)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);
  ASSERT_TRUE(call->has_sharding());
  EXPECT_TRUE(call->sharding().IsReplicated());
}

TEST_F(CallOutlinerTest, RetainControlDependencies) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY entry {
    c = f32[] constant(1)
    other1 = f32[] constant(2)
    call = f32[] call(c), to_apply=a, control-predecessors={other1}
    other2 = f32[] constant(3), control-predecessors={call}
    ROOT tuple = (f32[], f32[], f32[], f32[]) tuple(call, c, other1, other2)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);

  HloInstruction* other1 = FindInstruction(module.get(), "other1");
  ASSERT_NE(other1, nullptr);
  HloInstruction* other2 = FindInstruction(module.get(), "other2");
  ASSERT_NE(other2, nullptr);

  EXPECT_NE(std::find(call->control_predecessors().begin(),
                      call->control_predecessors().end(), other1),
            call->control_predecessors().end());
  EXPECT_NE(std::find(other2->control_predecessors().begin(),
                      other2->control_predecessors().end(), call),
            other2->control_predecessors().end());
}

TEST_F(CallOutlinerTest, OutlineWithExecutionThread) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  ENTRY entry {
    p0 = f32[] parameter(0)
    before = f32[] custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="a"}
    add = f32[] add(before, before)
    ROOT after = f32[] custom-call(add), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="a"}
  }, execution_thread="foo_thread")";

  // If we outline with execution_threads={"bar_thread"} (which does not
  // match the entry computation's execution thread "foo_thread"), it should not
  // outline.
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_string));
    CallOutliner call_outliner;
    ASSERT_OK_AND_ASSIGN(bool outlined,
                         call_outliner.Run(module.get(), {"bar_thread"}));
    EXPECT_FALSE(outlined);
  }

  // If we outline with execution_threads={"foo_thread"}, it should outline.
  // The newly created outlined computation should inherit "foo_thread"
  // as its execution thread.
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_string));
    CallOutliner call_outliner;
    ASSERT_OK_AND_ASSIGN(bool outlined,
                         call_outliner.Run(module.get(), {"foo_thread"}));
    EXPECT_TRUE(outlined);

    HloInstruction* call = FindCallByName(module->entry_computation(), "a");
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->to_apply()->execution_thread(), "foo_thread");
  }
}

TEST_F(CallOutlinerTest, RetainOriginalInstructionName) {
  const absl::string_view hlo_string = R"(
  HloModule outline

  a {
    p = f32[] parameter(0)
    ROOT add = f32[] add(p, p)
  }

  ENTRY entry {
    c = f32[] constant(1)
    attention_block = f32[] call(c), to_apply=a
    ROOT tuple = (f32[], f32[]) tuple(attention_block, c)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseInlineAndOutline(hlo_string));

  HloInstruction* call = FindCallByName(module->entry_computation(), "a");
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->name(), "attention_block");
}

TEST_F(CallOutlinerTest, OutlineRootCallPreservesEntryResultLayout) {
  const absl::string_view hlo_string = R"(
  HloModule inline_module, entry_computation_layout={()->f32[4,4]{0,1}}

  a {
    p = f32[4,4]{1,0} parameter(0)
    ROOT add = f32[4,4]{1,0} add(p, p)
  }

  ENTRY inline {
    c = f32[4,4]{1,0} constant(1)
    ROOT a = f32[4,4]{1,0} call(c), to_apply=a
  })";

  HloParserOptions parser_options;
  parser_options.set_keep_module_auto_layouts(true);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(hlo_string, GetModuleConfigForTest(),
                                   parser_options));
  CallInliner call_inliner;
  CallMarker call_marker(call_inliner);
  ASSERT_OK_AND_ASSIGN(bool marked, call_marker.Run(module.get()));
  EXPECT_TRUE(marked);

  ASSERT_OK_AND_ASSIGN(bool inlined, call_inliner.Run(module.get()));
  EXPECT_TRUE(inlined);

  CallOutliner call_outliner;
  ASSERT_OK_AND_ASSIGN(bool outlined, call_outliner.Run(module.get()));
  EXPECT_TRUE(outlined);

  EXPECT_EQ(module->entry_computation()->root_instruction()->shape().layout(),
            LayoutUtil::MakeLayout({1, 0}));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCall);
}

// Tests that CallOutliner safely skips instructions removed during earlier
// block outlining (e.g. in nested blocks).
//
// In post-order traversal, `after_inner` is visited before `gte_inner_1`
// because `gte_inner_1` only feeds `add_outer`. When `inner` is outlined, all
// users of `before_inner` (including `gte_inner_1`) are unlinked and removed
// from the computation (`parent_ = nullptr`). When the traversal subsequently
// visits `gte_inner_1`, CallOutliner must skip it to avoid accessing or cloning
// a detached instruction. If CallOutliner were to not skip/process
// `gte_inner_1`, it would result in a runtime crash.
TEST_F(CallOutlinerTest, OutlineNestedBlockWithGteUsedOutsideInnerBlock) {
  const absl::string_view hlo_string = R"(
  HloModule nested_gte_module

  ENTRY entry {
    p0 = f32[2,2]{1,0} parameter(0)
    p1 = f32[2,2]{1,0} parameter(1)

    before_outer = (f32[2,2]{1,0}) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="outer"}
    gte_outer = f32[2,2]{1,0} get-tuple-element(before_outer), index=0

    before_inner = (f32[2,2]{1,0}, f32[2,2]{1,0}) custom-call(gte_outer, p1), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="inner"}
    gte_inner_0 = f32[2,2]{1,0} get-tuple-element(before_inner), index=0
    add_inner = f32[2,2]{1,0} add(gte_inner_0, gte_inner_0)
    after_inner = f32[2,2]{1,0} custom-call(add_inner), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="inner"}

    gte_inner_1 = f32[2,2]{1,0} get-tuple-element(before_inner), index=1
    add_outer = f32[2,2]{1,0} add(after_inner, gte_inner_1)
    ROOT after_outer = f32[2,2]{1,0} custom-call(add_outer), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="outer"}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));
  EXPECT_EQ(CountCalls(module->entry_computation()), 1);
  HloInstruction* root_call = module->entry_computation()->root_instruction();
  EXPECT_EQ(root_call->opcode(), HloOpcode::kCall);
}

TEST_F(CallOutlinerTest,
       OutlineBlockWithSideEffectingInstructionRemovesCallerCopy) {
  const absl::string_view hlo_string = R"(
  HloModule side_effect_module

  ENTRY entry {
    p0 = f32[2,2]{1,0} parameter(0)

    before = (f32[2,2]{1,0}) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="callee"}
    gte = f32[2,2]{1,0} get-tuple-element(before), index=0
    side_effect_op = f32[2,2]{1,0} custom-call(gte), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true
    after = f32[2,2]{1,0} custom-call(side_effect_op), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="callee"}
    ROOT root = f32[2,2]{1,0} copy(after)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));
  EXPECT_EQ(CountCalls(module->entry_computation()), 1);

  // The caller entry computation should only contain parameter, call, and root
  // copy. The side_effect_op must be removed from the caller computation!
  for (HloInstruction* inst : module->entry_computation()->instructions()) {
    EXPECT_NE(inst->name(), "side_effect_op");
    EXPECT_NE(inst->opcode(), HloOpcode::kCustomCall)
        << "Unexpected custom call remaining in entry: " << inst->ToString();
  }

  // The outlined computation must contain the cloned side_effect_op.
  HloInstruction* call = FindCallByName(module->entry_computation(), "callee");
  ASSERT_NE(call, nullptr);
  bool found_side_effect_in_callee = false;
  for (HloInstruction* inst : call->to_apply()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall &&
        inst->custom_call_target() == "tpu_custom_call") {
      found_side_effect_in_callee = true;
    }
  }
  EXPECT_TRUE(found_side_effect_in_callee);
}

TEST_F(CallOutlinerTest,
       OutlineBlockWithSideEffectingInstructionReferencedOutsideViaTuple) {
  const absl::string_view hlo_string = R"(
  HloModule multi_output_side_effect_module

  ENTRY entry {
    p0 = f32[2,2]{1,0} parameter(0)

    before = (f32[2,2]{1,0}) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="callee"}
    gte = f32[2,2]{1,0} get-tuple-element(before), index=0
    side_effect_op = f32[2,2]{1,0} custom-call(gte), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true
    pure_op = f32[2,2]{1,0} negate(gte)
    after = (f32[2,2]{1,0}, f32[2,2]{1,0}) custom-call(side_effect_op, pure_op), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="callee"}
    gte0 = f32[2,2]{1,0} get-tuple-element(after), index=0
    gte1 = f32[2,2]{1,0} get-tuple-element(after), index=1
    add = f32[2,2]{1,0} add(gte0, gte1)
    ROOT root = f32[2,2]{1,0} copy(add)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));
  EXPECT_EQ(CountCalls(module->entry_computation()), 1);

  // The caller entry computation should NOT contain side_effect_op or pure_op.
  for (HloInstruction* inst : module->entry_computation()->instructions()) {
    EXPECT_NE(inst->name(), "side_effect_op");
    EXPECT_NE(inst->name(), "pure_op");
    EXPECT_NE(inst->opcode(), HloOpcode::kCustomCall)
        << "Unexpected custom call remaining in entry: " << inst->ToString();
  }

  // The callee must contain both side_effect_op and pure_op.
  HloInstruction* call = FindCallByName(module->entry_computation(), "callee");
  ASSERT_NE(call, nullptr);
  bool found_side_effect_in_callee = false;
  bool found_pure_op_in_callee = false;
  for (HloInstruction* inst : call->to_apply()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall &&
        inst->custom_call_target() == "tpu_custom_call") {
      found_side_effect_in_callee = true;
    }
    if (inst->opcode() == HloOpcode::kNegate) {
      found_pure_op_in_callee = true;
    }
  }
  EXPECT_TRUE(found_side_effect_in_callee);
  EXPECT_TRUE(found_pure_op_in_callee);
}

TEST_F(CallOutlinerTest,
       OutlineNestedBlockWithSideEffectingInstructionsRemovesCallerCopies) {
  const absl::string_view hlo_string = R"(
  HloModule nested_side_effect_module

  ENTRY entry {
    p0 = f32[2,2]{1,0} parameter(0)

    before_outer = (f32[2,2]{1,0}) custom-call(p0), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="outer"}
    gte_outer = f32[2,2]{1,0} get-tuple-element(before_outer), index=0
    side_effect_outer = f32[2,2]{1,0} custom-call(gte_outer), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true

    before_inner = (f32[2,2]{1,0}) custom-call(side_effect_outer), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="inner"}
    gte_inner = f32[2,2]{1,0} get-tuple-element(before_inner), index=0
    side_effect_inner = f32[2,2]{1,0} custom-call(gte_inner), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true
    after_inner = f32[2,2]{1,0} custom-call(side_effect_inner), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="inner"}

    after_outer = f32[2,2]{1,0} custom-call(after_inner), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="outer"}
    ROOT root = f32[2,2]{1,0} copy(after_outer)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));
  EXPECT_EQ(CountCalls(module->entry_computation()), 1);

  // The entry computation must NOT contain any custom-calls!
  for (HloInstruction* inst : module->entry_computation()->instructions()) {
    EXPECT_NE(inst->name(), "side_effect_outer");
    EXPECT_NE(inst->name(), "side_effect_inner");
    EXPECT_NE(inst->opcode(), HloOpcode::kCustomCall)
        << "Unexpected custom call remaining in entry: " << inst->ToString();
  }

  // The outer computation must contain call to inner and side_effect_outer.
  HloInstruction* outer_call =
      FindCallByName(module->entry_computation(), "outer");
  ASSERT_NE(outer_call, nullptr);
  EXPECT_EQ(CountCalls(outer_call->to_apply()), 1);

  bool found_outer_side_effect = false;
  for (HloInstruction* inst : outer_call->to_apply()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall &&
        inst->custom_call_target() == "tpu_custom_call") {
      found_outer_side_effect = true;
    }
  }
  EXPECT_TRUE(found_outer_side_effect);

  // The inner computation must contain side_effect_inner.
  HloInstruction* inner_call = FindCallByName(outer_call->to_apply(), "inner");
  ASSERT_NE(inner_call, nullptr);
  bool found_inner_side_effect = false;
  for (HloInstruction* inst : inner_call->to_apply()->instructions()) {
    if (inst->opcode() == HloOpcode::kCustomCall &&
        inst->custom_call_target() == "tpu_custom_call") {
      found_inner_side_effect = true;
    }
  }
  EXPECT_TRUE(found_inner_side_effect);
}

TEST_F(CallOutlinerTest, OutlineSiblingCallsWithControlAnchoredSideEffects) {
  const absl::string_view hlo_string = R"(
  HloModule sibling

  a {
    p = f32[] parameter(0)
    se = () custom-call(p), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true
    ROOT r = f32[] add(p, p), control-predecessors={se}
  }

  b {
    p = f32[] parameter(0)
    se = () custom-call(p), custom_call_target="tpu_custom_call", custom_call_has_side_effect=true
    ROOT r = f32[] negate(p), control-predecessors={se}
  }

  ENTRY entry {
    p = f32[] parameter(0)
    ca = f32[] call(p), to_apply=a
    cb = f32[] call(p), to_apply=b
    ROOT out = f32[] add(ca, cb)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CallInliner call_inliner;
  CallMarker call_marker(call_inliner);
  ASSERT_OK(call_marker.Run(module.get()));
  ASSERT_OK(call_inliner.Run(module.get()));

  // Append a new root copy after the inlined bodies, as layout assignment does.
  HloComputation* entry = module->entry_computation();
  HloInstruction* old_root = entry->root_instruction();
  entry->set_root_instruction(entry->AddInstruction(HloInstruction::CreateUnary(
      old_root->shape(), HloOpcode::kCopy, old_root)));

  CallOutliner call_outliner;
  ASSERT_OK(call_outliner.Run(module.get()));

  // Both calls are restored, each with its side effect back in the callee.
  EXPECT_EQ(CountCalls(entry), 2);
  for (const HloInstruction* inst : entry->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCustomCall) << inst->ToString();
  }
}

// The `_after` marker of the nested `inner` block precedes the `_after` marker
// of the unrelated `sibling` block, which precedes the `_after` marker of the
// enclosing `outer` block in the instruction list.
TEST_F(CallOutlinerTest, OutlineNestedCallWithSiblingMarkerBeforeOuterMarker) {
  const absl::string_view hlo_string = R"(
  HloModule m

  ENTRY entry {
    p = f32[] parameter(0)

    before_outer = (f32[]) custom-call(p), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="outer"}
    p_outer = f32[] get-tuple-element(before_outer), index=0
      before_inner = (f32[]) custom-call(p_outer), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="inner"}
      p_inner = f32[] get-tuple-element(before_inner), index=0
      inner_val = f32[] negate(p_inner)
      after_inner = f32[] custom-call(inner_val), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="inner"}

      before_sib = (f32[]) custom-call(p), custom_call_target="__xla_internal_call_marker_before", frontend_attributes={xla_call_marked_computation="sibling"}
      p_sib = f32[] get-tuple-element(before_sib), index=0
      sib_val = f32[] abs(p_sib)
      after_sib = f32[] custom-call(sib_val), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="sibling"}
    outer_val = f32[] add(after_inner, p_outer)
    after_outer = f32[] custom-call(outer_val), custom_call_target="__xla_internal_call_marker_after", frontend_attributes={xla_call_marked_computation="outer"}

    ROOT out = f32[] add(after_outer, after_sib)
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       OutlineModule(hlo_string));

  // The sibling call stays in the entry computation and is not pulled into the
  // outlined `outer` computation.
  HloComputation* entry = module->entry_computation();
  EXPECT_EQ(CountCalls(entry), 2);
  EXPECT_NE(FindCallByName(entry, "sibling"), nullptr);
  HloInstruction* outer_call = FindCallByName(entry, "outer");
  ASSERT_NE(outer_call, nullptr);
  EXPECT_EQ(outer_call->operand_count(), 1);
  EXPECT_EQ(CountCalls(outer_call->to_apply()), 1);
  EXPECT_NE(FindCallByName(outer_call->to_apply(), "inner"), nullptr);
}

}  // namespace
}  // namespace xla
