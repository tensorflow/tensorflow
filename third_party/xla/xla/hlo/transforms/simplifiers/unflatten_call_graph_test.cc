/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/unflatten_call_graph.h"

#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

class UnflattenCallGraphTest : public HloHardwareIndependentTestBase {
 protected:
  class TestableUnflattenCallGraph : public UnflattenCallGraph {
   public:
    using UnflattenCallGraph::CollectHloCalls;
    using UnflattenCallGraph::HloCalls;
    using UnflattenCallGraph::UnflattenCallGraph;
  };

  absl::StatusOr<bool> RunUnflattenCallGraph(HloModule* module) {
    UnflattenCallGraph unflatten;
    return unflatten.Run(module);
  }
};

// Tests that pass makes no changes when there are no duplicate computations.
// The graph is:
// main -> called_computation
TEST_F(UnflattenCallGraphTest, NoChange) {
  std::string hlo_string = R"(
HloModule NoChange

  %called_computation (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  ENTRY %main (a: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    ROOT %call = f32[] call(%a), to_apply=%called_computation
  }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 2);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_FALSE(result);
  ASSERT_EQ(module->computation_count(), 2);
}

// Tests that the pass merges simple duplicate computations.
// The initial graph is:
// main -> called_computation_1
//      -> called_computation_2
// where called_computation_1 and called_computation_2 are identical.
// The expected graph is:
// main -> called_computation_1
//      -> called_computation_1
TEST_F(UnflattenCallGraphTest, SimpleDuplicates) {
  std::string hlo_string =
      R"(HloModule SimpleDuplicates, entry_computation_layout={(f32[])->(f32[], f32[])}

  %called_computation_1 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  %called_computation_2 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  ENTRY %main (a: f32[], b: f32[]) -> (f32[], f32[]) {
    %a = f32[] parameter(0)
    %call1 = f32[] call(%a), to_apply=%called_computation_1
    %call2 = f32[] call(%a), to_apply=%called_computation_2
    ROOT %tuple = (f32[], f32[]) tuple(%call1, %call2)
  }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 3);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_TRUE(result);
  ASSERT_EQ(module->computation_count(), 2);

  // Check that call1 and call2 now point to the same computation.
  auto call1 = FindInstruction(module.get(), "call1");
  auto call2 = FindInstruction(module.get(), "call2");
  EXPECT_EQ(call1->to_apply(), call2->to_apply());

  // Check that one of the computations was removed.
  auto called_computation_1 =
      FindComputation(module.get(), "called_computation_1");
  auto called_computation_2 =
      FindComputation(module.get(), "called_computation_2");
  // Check that the only one computation is used and other is deleted
  ASSERT_NE(called_computation_1 == nullptr, called_computation_2 == nullptr);
}

// Tests that the pass merges duplicate while loops that are nested in a call.
// including the body and condition computations.
// The initial graph is:
// main -> called_computation -> while_cond, while_body
//      -> called_computation.clone -> while_cond.clone, while_body.clone
// where called_computation is identical to called_computation.clone,
// while_cond to while_cond.clone, and while_body to while_body.clone.
// The expected graph is:
// main -> called_computation -> while_cond, while_body
//      -> called_computation -> while_cond, while_body
TEST_F(UnflattenCallGraphTest, DuplicatesInWhile) {
  std::string hlo_string = R"(
HloModule WhileInCall, entry_computation_layout={(f32[4096]{0}, f32[4096]{0})->f32[4096]{0}}

%while_body (p: (f32[4096])) -> (f32[4096]) {
  ROOT %p = (f32[4096]{0}) parameter(0)
}

%while_cond (p.cond: (f32[4096])) -> pred[] {
  %p.cond = (f32[4096]{0}) parameter(0)
  ROOT %eq = pred[] constant(false)
}

%called_computation (arg: f32[4096]) -> f32[4096] {
  %arg = f32[4096]{0} parameter(0)
  %while_init = (f32[4096]{0}) tuple(%arg)
  %while = (f32[4096]{0}) while(%while_init), condition=%while_cond, body=%while_body
  ROOT %get-tuple-element = f32[4096]{0} get-tuple-element(%while), index=0
}

%while_body.clone (p.1: (f32[4096])) -> (f32[4096]) {
  ROOT %p.1 = (f32[4096]{0}) parameter(0)
}

%while_cond.clone (p.cond.1: (f32[4096])) -> pred[] {
  %p.cond.1 = (f32[4096]{0}) parameter(0)
  ROOT %eq.1 = pred[] constant(false)
}

%called_computation.clone (arg.1: f32[4096]) -> f32[4096] {
  %arg.1 = f32[4096]{0} parameter(0)
  %while_init.1 = (f32[4096]{0}) tuple(%arg.1)
  %while.1 = (f32[4096]{0}) while(%while_init.1), condition=%while_cond.clone, body=%while_body.clone
  ROOT %get-tuple-element.1 = f32[4096]{0} get-tuple-element(%while.1), index=0
}

ENTRY %main (a: f32[4096], b: f32[4096]) -> f32[4096] {
  %a = f32[4096]{0} parameter(0)
  %call0 = f32[4096]{0} call(%a), to_apply=%called_computation
  %b = f32[4096]{0} parameter(1)
  %call1 = f32[4096]{0} call(%b), to_apply=%called_computation.clone
  ROOT %multiply = f32[4096]{0} multiply(%call0, %call1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 7);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_TRUE(result);
  ASSERT_EQ(module->computation_count(), 4);

  // check that call0 and call1 now point to the same computation
  auto call0 = FindInstruction(module.get(), "call0");
  auto call1 = FindInstruction(module.get(), "call1");
  EXPECT_EQ(call0->to_apply(), call1->to_apply());
}

// Tests that the pass handles multi-level nested calls with duplicates
// at different levels.
// Initial graph:
// Entry -> A.1 -> Scalar.1
//       |      -> Scalar.2
//       -> A.2 -> Scalar.3
//              -> Scalar.4
// All Scalar.X are identical to each other and A.1 is identical to A.2.
//
// Example of one of the expected graph:
// Entry -> A.1 -> Scalar.1
//       |      -> Scalar.1
//       -> A.1 -> Scalar.1
//              -> Scalar.1
TEST_F(UnflattenCallGraphTest, DuplicatedMultilevelNestedCalls) {
  std::string hlo_string = R"(
HloModule NestedCalls, entry_computation_layout={(f32[])->f32[]}

%Scalar.1 (param0: f32[]) -> f32[] {
  %param0 = f32[] parameter(0)
  ROOT %negate = f32[] negate(%param0)
}

%Scalar.2 (param0.3: f32[]) -> f32[] {
  %param0.3 = f32[] parameter(0)
  ROOT %negate.1 = f32[] negate(%param0.3)
}

%Scalar.3 (param0.5: f32[]) -> f32[] {
  %param0.5 = f32[] parameter(0)
  ROOT %negate.2 = f32[] negate(%param0.5)
}

%Scalar.4 (param0.6: f32[]) -> f32[] {
  %param0.6 = f32[] parameter(0)
  ROOT %negate.3 = f32[] negate(%param0.6)
}

%A.2 (param0.1: f32[]) -> f32[] {
  %param0.1 = f32[] parameter(0)
  %call = f32[] call(%param0.1), to_apply=%Scalar.3
  ROOT %call.1 = f32[] call(%call), to_apply=%Scalar.4
}

%A.1 (param0.4: f32[]) -> f32[] {
  %param0.4 = f32[] parameter(0)
  %call.4 = f32[] call(%param0.4), to_apply=%Scalar.1
  ROOT %call.5 = f32[] call(%call.4), to_apply=%Scalar.2
}

ENTRY %FlattenCalls.Entry (param0.2: f32[]) -> f32[] {
  %param0.2 = f32[] parameter(0)
  %call.2 = f32[] call(%param0.2), to_apply=%A.1
  ROOT %call.3 = f32[] call(%call.2), to_apply=%A.2
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 7);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_TRUE(result);
  ASSERT_EQ(module->computation_count(), 3);

  // Check that A.1 and A.2 are deduplicated.
  auto A1 = FindComputation(module.get(), "A.1");
  auto A2 = FindComputation(module.get(), "A.2");
  EXPECT_NE(A1 == nullptr, A2 == nullptr);

  // Check that Scalar.X are deduplicated.
  std::vector<HloComputation*> deduped_computations = {
      FindComputation(module.get(), "Scalar.1"),
      FindComputation(module.get(), "Scalar.2"),
      FindComputation(module.get(), "Scalar.3"),
      FindComputation(module.get(), "Scalar.4")};
  EXPECT_EQ(absl::c_count(deduped_computations, nullptr), 3);
}

// Tests that the pass handles multi-level nested calls with duplicates
// at different levels, where merging at a lower level enables further
// merging at higher levels.
//
// Initial graph structure:
// main -> A -> C -> E -> terminal
//      -> B -> D -> F -> terminal
//
// Duplicates:
// - E and F are identical (call terminal).
// - C and D become identical after E and F are merged
//       (add, then call the same computation).
// - A and B become identical after C and D are merged
//       (multiply, then call the same computation).
//
// The pass should first merge E and F. This makes C and D equivalent,
// so they are merged. Finally, this makes A and B equivalent, leading
// to their merge.
//
// Expected computation count reduction from 8 to 5.
TEST_F(UnflattenCallGraphTest, DuplicatedMultilevelNestedCalls2) {
  std::string hlo_string = R"(
HloModule LinearChain, entry_computation_layout={(f32[])->f32[]}

%terminal (param0: f32[]) -> f32[] {
  %param0 = f32[] parameter(0)
  ROOT %negate = f32[] negate(%param0)
}

%F (param0: f32[]) -> f32[] {
  %Fparam0 = f32[] parameter(0)
  ROOT %Fterminal = f32[] call(%Fparam0), to_apply=%terminal
}

%E (param0: f32[]) -> f32[] {
  %Eparam0 = f32[] parameter(0)
  ROOT %Eterminal = f32[] call(%Eparam0), to_apply=%terminal
}

%D (param0: f32[]) -> f32[] {
  %Dparam0 = f32[] parameter(0)
  %Dadd = f32[] add(%Dparam0, %Dparam0)
  ROOT %call = f32[] call(%Dadd), to_apply=%F
}

%C (param0: f32[]) -> f32[] {
  %Cparam = f32[] parameter(0)
  %Cadd = f32[] add(%Cparam, %Cparam)
  ROOT %call = f32[] call(%Cadd), to_apply=%E
}

%B (param0: f32[]) -> f32[] {
  %notparam = f32[] parameter(0)
  %notmult = f32[] multiply(%notparam, %notparam)
  ROOT %call = f32[] call(%notmult), to_apply=%D
}

%A (param0: f32[]) -> f32[] {
  %param0 = f32[] parameter(0)
  %mult = f32[] multiply(%param0, %param0)
  ROOT %call = f32[] call(%mult), to_apply=%C
}

ENTRY %main (param0: f32[]) -> f32[] {
  %param0 = f32[] parameter(0)
  %call1 = f32[] call(%param0), to_apply=%A
  ROOT %call2 = f32[] call(%param0), to_apply=%B
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 8);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));

  EXPECT_TRUE(result);
  ASSERT_EQ(module->computation_count(), 5);

  auto F = FindComputation(module.get(), "F");
  auto E = FindComputation(module.get(), "E");
  auto D = FindComputation(module.get(), "D");
  auto C = FindComputation(module.get(), "C");
  auto B = FindComputation(module.get(), "B");
  auto A = FindComputation(module.get(), "A");

  // Check that following pairs are deduplicated (A and B, C and D, E and F)
  EXPECT_NE(A == nullptr, B == nullptr);
  EXPECT_NE(C == nullptr, D == nullptr);
  EXPECT_NE(E == nullptr, F == nullptr);
}

// Tests that the pass merges duplicate computations even if the argument names
// in the computations are different.
// The initial graph is:
// main -> called_computation_1 (param_A)
//      -> called_computation_2 (param_B)
// where called_computation_1 and called_computation_2 are structurally
// identical but use different parameter names.
// The expected graph is:
// main -> called_computation_1 (param_A)
//      -> called_computation_1 (param_A)
TEST_F(UnflattenCallGraphTest, DifferentArgumentNames) {
  std::string hlo_string =
      R"(HloModule DifferentArgumentNames, entry_computation_layout={(f32[])->(f32[], f32[])}

  %called_computation_1 (param_A: f32[]) -> f32[] {
    ROOT %param_A = f32[] parameter(0)
  }

  %called_computation_2 (param_B: f32[]) -> f32[] {
    ROOT %param_B = f32[] parameter(0)
  }

  ENTRY %main (a: f32[], b: f32[]) -> (f32[], f32[]) {
    %a = f32[] parameter(0)
    %call1 = f32[] call(%a), to_apply=%called_computation_1
    %call2 = f32[] call(%a), to_apply=%called_computation_2
    ROOT %tuple = (f32[], f32[]) tuple(%call1, %call2)
  }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 3);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_TRUE(result);
  ASSERT_EQ(module->computation_count(), 2);

  // Check that call1 and call2 now point to the same computation.
  auto call1 = FindInstruction(module.get(), "call1");
  auto call2 = FindInstruction(module.get(), "call2");
  EXPECT_EQ(call1->to_apply(), call2->to_apply());

  // Check that one of the computations was removed.
  auto called_computation_1 =
      FindComputation(module.get(), "called_computation_1");
  auto called_computation_2 =
      FindComputation(module.get(), "called_computation_2");
  ASSERT_NE(called_computation_1 == nullptr, called_computation_2 == nullptr);
}

// Tests that pass does not deduplicate conditional computations.
// The initial graph should not be changed.
TEST_F(UnflattenCallGraphTest, DontDeDuplicateInConditional) {
  std::string hlo_string = R"(
HloModule DuplicatesInConditional

  %branch_1 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  %branch_2 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  ENTRY %main (pred: pred[], a: f32[]) -> f32[] {
    %pred_0 = pred[] parameter(0)
    %a = f32[] parameter(1)
    ROOT %conditional = f32[] conditional(%pred_0, %a, %a), true_computation=%branch_1, false_computation=%branch_2
  }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 3);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  // No change expected.
  EXPECT_FALSE(result);
}

// Test that the pass only deduplicates computations that are only kCalled.
// The initial graph is:
// main -> called_computation_1 (kCalled)
//      -> if pred { called_computation_1 } (kControlFlow)
//      -> else { called_computation_2 } (kControlFlow)
//      -> called_computation_2 (kCalled)
//      -> called_computation_1 (kMap)
//      -> called_computation_2 (kMap)
// The expected graph should change kCalled called_computation_1 and
// called_computation_2 to the same computation, but not kControlFlow or kMap.
// main -> called_computation_1 (kCalled)
//      -> if pred { called_computation_1 } (kControlFlow)
//      -> else { called_computation_2 }  (kControlFlow)
//      -> called_computation_1 (kCalled)
//      -> called_computation_1 (kMap)
//      -> called_computation_2 (kMap)
TEST_F(UnflattenCallGraphTest, OnlyDeduplicateCalledComputations) {
  std::string hlo_string = R"(
HloModule OnlyDeduplicateCalledComputations

  %called_computation_1 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  %called_computation_2 (param_0: f32[]) -> f32[] {
    ROOT %param_0 = f32[] parameter(0)
  }

  ENTRY %main (pred: pred[], a: f32[]) -> (f32[], f32[]) {
    %pred_0 = pred[] parameter(0)
    %a = f32[] parameter(1)
    %call1 = f32[] call(%a), to_apply=%called_computation_1
    %conditional = f32[] conditional(%pred_0, %a, %call1), true_computation=%called_computation_1, false_computation=%called_computation_2
    %call2 = f32[] call(%a), to_apply=%called_computation_2
    %map1 = f32[] map(%a), to_apply=%called_computation_1
    %map2 = f32[] map(%a), to_apply=%called_computation_2
    ROOT %tuple = (f32[], f32[]) tuple(%conditional, %map1)
  }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_EQ(module->computation_count(), 3);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunUnflattenCallGraph(module.get()));
  EXPECT_TRUE(result);

  // Check that computations did not get removed.
  auto called_computation_1 =
      FindComputation(module.get(), "called_computation_1");
  auto called_computation_2 =
      FindComputation(module.get(), "called_computation_2");

  EXPECT_TRUE(called_computation_1 != nullptr);
  EXPECT_TRUE(called_computation_2 != nullptr);

  // %call1 and %call2's called_computation be deduplicated.
  // They should be calling the  same computation.
  auto call1 = FindInstruction(module.get(), "call1");
  auto call2 = FindInstruction(module.get(), "call2");
  EXPECT_EQ(call2->to_apply(), call1->to_apply());

  // Conditional should be unchanged and calling the same computations.
  auto conditional = FindInstruction(module.get(), "conditional");
  auto true_computation = conditional->called_computations()[0];
  auto false_computation = conditional->called_computations()[1];
  EXPECT_EQ(true_computation, called_computation_1);
  EXPECT_EQ(false_computation, called_computation_2);

  // %map1 and %map2 should be calling the same computations.
  auto map1 = FindInstruction(module.get(), "map1");
  EXPECT_EQ(map1->to_apply(), called_computation_1);
  auto map2 = FindInstruction(module.get(), "map2");
  EXPECT_EQ(map2->to_apply(), called_computation_2);
}

// Verify that CollectHloCalls counts unique target computations rather than
// call sites when pruning computations with unique instruction count or
// parameter count. A computation already shared across multiple call sites
// must be pruned if no other target computation shares both its instruction
// count and parameter count, and must not inflate the histogram counts for
// unrelated single-call computations.
TEST_F(UnflattenCallGraphTest, SharedCalleeCountedOnceInSizeHistogramPruning) {
  const std::string hlo_string = R"(
  HloModule SharedCalleeCountedOnce

  // 2 instructions, 1 parameter; called twice.
  %SharedCallee (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  // 2 instructions, 2 parameters; called once. Shares instruction_count=2 with
  // %SharedCallee, but has a unique num_parameters=2 across target
  // computations.
  %SameInstCountUniqueParamCount (x: f32[], y: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    %y = f32[] parameter(1)
  }

  // 3 instructions, 3 parameters; called once.
  %UniqueInstAndParamCount (x: f32[], y: f32[], z: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    %y = f32[] parameter(1)
    ROOT %z = f32[] parameter(2)
  }

  ENTRY %main (a: f32[]) -> (f32[], f32[], f32[], f32[]) {
    %a = f32[] parameter(0)
    %shared_call.0 = f32[] call(%a), to_apply=%SharedCallee
    %shared_call.1 = f32[] call(%a), to_apply=%SharedCallee
    %other_call.0 = f32[] call(%a, %a), to_apply=%SameInstCountUniqueParamCount
    %other_call.1 = f32[] call(%a, %a, %a), to_apply=%UniqueInstAndParamCount
    ROOT %t = (f32[], f32[], f32[], f32[]) tuple(
        %shared_call.0, %shared_call.1, %other_call.0, %other_call.1)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TestableUnflattenCallGraph unflatten;
  TestableUnflattenCallGraph::HloCalls calls =
      unflatten.CollectHloCalls(module.get(), /*execution_threads=*/{});
  EXPECT_TRUE(calls.targets.empty());
  EXPECT_TRUE(calls.call_sites.empty());

  TF_ASSERT_OK_AND_ASSIGN(bool changed, unflatten.Run(module.get()));
  EXPECT_FALSE(changed);

  // When another computation has the same instruction and parameter counts as
  // %SharedCallee, both computations and all three call sites are retained and
  // merged.
  const std::string merge_hlo_string = R"(
  HloModule SharedCalleeMergedWithDuplicate

  %SharedCallee (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  %DuplicateOfShared (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  ENTRY %main (a: f32[]) -> (f32[], f32[], f32[]) {
    %a = f32[] parameter(0)
    %shared_call.0 = f32[] call(%a), to_apply=%SharedCallee
    %shared_call.1 = f32[] call(%a), to_apply=%SharedCallee
    %dup_call = f32[] call(%a), to_apply=%DuplicateOfShared
    ROOT %t = (f32[], f32[], f32[]) tuple(
        %shared_call.0, %shared_call.1, %dup_call)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> merge_module,
                          ParseAndReturnVerifiedModule(merge_hlo_string));
  TestableUnflattenCallGraph::HloCalls merge_calls =
      unflatten.CollectHloCalls(merge_module.get(), /*execution_threads=*/{});
  EXPECT_EQ(merge_calls.targets.size(), 2);
  EXPECT_EQ(merge_calls.call_sites.size(), 3);

  TF_ASSERT_OK_AND_ASSIGN(bool merge_changed,
                          unflatten.Run(merge_module.get()));
  EXPECT_TRUE(merge_changed);
  EXPECT_EQ(merge_module->computation_count(), 2);
  EXPECT_EQ(FindInstruction(merge_module.get(), "shared_call.0")->to_apply(),
            FindInstruction(merge_module.get(), "dup_call")->to_apply());
}

TEST_F(UnflattenCallGraphTest, FilterCallsByPredicate) {
  const std::string hlo_string = R"(
  HloModule FilterCallsByPredicate

  %Late1 (a: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    ROOT %neg.1 = f32[] negate(%a)
  }

  %Late2 (a: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    ROOT %neg.2 = f32[] negate(%a)
  }

  %Regular1 (a: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    ROOT %neg.3 = f32[] negate(%a)
  }

  %Regular2 (a: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    ROOT %neg.4 = f32[] negate(%a)
  }

  ENTRY %main (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    %late_call1 = f32[] call(%x), to_apply=%Late1, frontend_attributes={inlineable="xla_late"}
    %late_call2 = f32[] call(%late_call1), to_apply=%Late2, frontend_attributes={inlineable="xla_late"}
    %reg_call1 = f32[] call(%late_call2), to_apply=%Regular1
    ROOT %reg_call2 = f32[] call(%reg_call1), to_apply=%Regular2
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  UnflattenCallGraph unflatten([](const HloInstruction* call) {
    return call->get_frontend_attribute("inlineable") == "xla_late";
  });
  TF_ASSERT_OK_AND_ASSIGN(bool changed, unflatten.Run(module.get()));
  ASSERT_TRUE(changed);
  EXPECT_EQ(module->computation_count(), 4);
  EXPECT_EQ(FindInstruction(module.get(), "late_call1")->to_apply(),
            FindInstruction(module.get(), "late_call2")->to_apply());
  EXPECT_NE(FindInstruction(module.get(), "reg_call1")->to_apply(),
            FindInstruction(module.get(), "reg_call2")->to_apply());
}

// Verify that computations with different metadata are not merged.
TEST_F(UnflattenCallGraphTest, DuplicatesWithDifferentMetadataNotMerged) {
  const std::string hlo_string = R"(
  HloModule DifferentMetadata

  %Duplicate1 (a: f32[], b: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    %b = f32[] parameter(1)
    ROOT %add.1 = f32[] add(f32[] %a, f32[] %b), metadata={op_type="add" op_name="block_0/add"}
  }

  %Duplicate2 (a: f32[], b: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    %b = f32[] parameter(1)
    ROOT %add.2 = f32[] add(f32[] %a, f32[] %b), metadata={op_type="add" op_name="block_1/add"}
  }

  ENTRY %main (x: f32[], y: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    %y = f32[] parameter(1)
    %call.1 = f32[] call(f32[] %x, f32[] %y), to_apply=%Duplicate1
    %call.2 = f32[] call(f32[] %call.1, f32[] %y), to_apply=%Duplicate2
    ROOT %add.0 = f32[] add(f32[] %call.1, f32[] %call.2)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunUnflattenCallGraph(module.get()));
  EXPECT_FALSE(changed);
  ASSERT_EQ(module->computation_count(), 3);
  EXPECT_NE(FindInstruction(module.get(), "call.1")->to_apply(),
            FindInstruction(module.get(), "call.2")->to_apply());
}

// Verify that two identical computations with identical metadata but different
// original_value annotations are merged.
TEST_F(UnflattenCallGraphTest, DuplicatesWithDifferentOriginalValueMerged) {
  const std::string hlo_string = R"(
  HloModule DifferentOriginalValue

  %Duplicate1 (a: f32[], b: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    %b = f32[] parameter(1)
    ROOT %add.1 = f32[] add(f32[] %a, f32[] %b), metadata={op_type="add" op_name="block/add"}, origin={{"block_0/add"}}
  }

  %Duplicate2 (a: f32[], b: f32[]) -> f32[] {
    %a = f32[] parameter(0)
    %b = f32[] parameter(1)
    ROOT %add.2 = f32[] add(f32[] %a, f32[] %b), metadata={op_type="add" op_name="block/add"}, origin={{"block_1/add"}}
  }

  ENTRY %main (x: f32[], y: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    %y = f32[] parameter(1)
    %call.1 = f32[] call(f32[] %x, f32[] %y), to_apply=%Duplicate1
    %call.2 = f32[] call(f32[] %call.1, f32[] %y), to_apply=%Duplicate2
    ROOT %add.0 = f32[] add(f32[] %call.1, f32[] %call.2)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunUnflattenCallGraph(module.get()));
  ASSERT_TRUE(changed);
  ASSERT_EQ(module->computation_count(), 2);
  EXPECT_EQ(FindInstruction(module.get(), "call.1")->to_apply(),
            FindInstruction(module.get(), "call.2")->to_apply());
}

// HloPrintOptions::Canonical() defaults to print_large_constants=false, which
// prints "{...}" for array constants with >10 elements. UnflattenCallGraph must
// print full constant literals so computations with identical metadata and
// different >10-element constants are not falsely merged.
TEST_F(UnflattenCallGraphTest, DifferentLargeArrayConstantsNotMerged) {
  const std::string hlo_string = R"(
  HloModule LargeConstantNoCollision

  %Layer0 (x: s32[16]) -> s32[16] {
    %x = s32[16]{0} parameter(0)
    %c = s32[16]{0} constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}), metadata={op_name="layer/const"}
    ROOT %add = s32[16]{0} add(%x, %c), metadata={op_name="layer/add"}
  }

  %Layer1 (x: s32[16]) -> s32[16] {
    %x = s32[16]{0} parameter(0)
    %c = s32[16]{0} constant({100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115}), metadata={op_name="layer/const"}
    ROOT %add = s32[16]{0} add(%x, %c), metadata={op_name="layer/add"}
  }

  ENTRY %main (p: s32[16]) -> (s32[16], s32[16]) {
    %p = s32[16]{0} parameter(0)
    %call.0 = s32[16]{0} call(%p), to_apply=%Layer0
    %call.1 = s32[16]{0} call(%p), to_apply=%Layer1
    ROOT %t = (s32[16]{0}, s32[16]{0}) tuple(%call.0, %call.1)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunUnflattenCallGraph(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->computation_count(), 3);
  EXPECT_NE(FindInstruction(module.get(), "call.0")->to_apply(),
            FindInstruction(module.get(), "call.1")->to_apply());
}

// HloConstantInstruction::PrintOperandsWithCanonicalNameMap also prints "{...}"
// for all non-array (tuple) constants when print_large_constants=false, even
// when the tuple has <=10 scalar elements. Verify that computations with
// identical metadata and different tuple constants are not falsely merged.
TEST_F(UnflattenCallGraphTest, DifferentTupleConstantsNotMerged) {
  const std::string hlo_string = R"(
  HloModule TupleConstantNoCollision

  %Layer0 (x: s32[]) -> (s32[], s32[]) {
    %x = s32[] parameter(0)
    ROOT %c = (s32[], s32[]) constant((1, 2)), metadata={op_name="layer/tup"}
  }

  %Layer1 (x: s32[]) -> (s32[], s32[]) {
    %x = s32[] parameter(0)
    ROOT %c = (s32[], s32[]) constant((3, 4)), metadata={op_name="layer/tup"}
  }

  ENTRY %main (p: s32[]) -> ((s32[], s32[]), (s32[], s32[])) {
    %p = s32[] parameter(0)
    %call.0 = (s32[], s32[]) call(%p), to_apply=%Layer0
    %call.1 = (s32[], s32[]) call(%p), to_apply=%Layer1
    ROOT %t = ((s32[], s32[]), (s32[], s32[])) tuple(%call.0, %call.1)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunUnflattenCallGraph(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->computation_count(), 3);
  EXPECT_NE(FindInstruction(module.get(), "call.0")->to_apply(),
            FindInstruction(module.get(), "call.1")->to_apply());
}

TEST_F(UnflattenCallGraphTest, DeterministicCanonicalSelection) {
  const std::string hlo_string = R"(
  HloModule DeterministicCanonicalSelection

  %dup_0 (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  %dup_1 (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  %dup_2 (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  %dup_3 (x: f32[]) -> f32[] {
    %x = f32[] parameter(0)
    ROOT %neg = f32[] negate(%x)
  }

  ENTRY %main (a: f32[]) -> (f32[], f32[], f32[], f32[]) {
    %a = f32[] parameter(0)
    %call.0 = f32[] call(%a), to_apply=%dup_0
    %call.1 = f32[] call(%a), to_apply=%dup_1
    %call.2 = f32[] call(%a), to_apply=%dup_2
    %call.3 = f32[] call(%a), to_apply=%dup_3
    ROOT %t = (f32[], f32[], f32[], f32[]) tuple(%call.0, %call.1, %call.2, %call.3)
  }
  )";

  std::string expected_hlo;
  for (int i = 0; i < 20; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                            ParseAndReturnVerifiedModule(hlo_string));
    TF_ASSERT_OK_AND_ASSIGN(bool changed, RunUnflattenCallGraph(module.get()));
    ASSERT_TRUE(changed);
    ASSERT_EQ(module->computation_count(), 2);
    EXPECT_NE(FindComputation(module.get(), "dup_0"), nullptr);
    EXPECT_EQ(FindComputation(module.get(), "dup_1"), nullptr);
    EXPECT_EQ(FindComputation(module.get(), "dup_2"), nullptr);
    EXPECT_EQ(FindComputation(module.get(), "dup_3"), nullptr);
    if (i == 0) {
      expected_hlo = module->ToString();
    } else {
      EXPECT_EQ(module->ToString(), expected_hlo);
    }
  }
}

}  // namespace
}  // namespace xla
