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

#include "xla/hlo/analysis/hlo_dataflow_analysis.h"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

// Test is parameterized on a bool which is whether the dataflow analysis is
// performed with SSA form.
class HloDataflowAnalysisTest : public HloHardwareIndependentTestBase,
                                public ::testing::WithParamInterface<bool> {
 protected:
  HloDataflowAnalysisTest() : module_(CreateNewVerifiedModule()) {}

  // Run dataflow analysis on the member module. For convenience returns a
  // reference to the generated analysis stored in analysis_.
  const HloDataflowAnalysis& RunAnalysis(bool ssa_form,
                                         bool bitcast_defines_value = false,
                                         bool run_dce = true) {
    if (run_dce) {
      HloDCE dce;
      EXPECT_TRUE(dce.Run(module_.get()).ok());
    }
    FlattenCallGraph flatten;
    EXPECT_TRUE(flatten.Run(module_.get()).ok());
    analysis_ =
        HloDataflowAnalysis::Run(*module_, ssa_form, bitcast_defines_value)
            .value();
    return *analysis_;
  }

  // Return a vector of the HloValues at the given program position.
  const std::vector<const HloValue*>& HloValuesAt(
      const HloInstruction* instruction, const ShapeIndex& index = {}) {
    CHECK(analysis_ != nullptr);
    return analysis_->GetValueSet(instruction, index).values();
  }

  // Returns true if the top-level values for instructions 'a' and 'b' may
  // interfere. Precondition: 'a' and 'b' define array-shaped values.
  bool InstructionsMayInterfere(const HloOrdering& ordering,
                                const HloInstruction* a,
                                const HloInstruction* b) {
    EXPECT_FALSE(a->shape().IsTuple());
    EXPECT_FALSE(b->shape().IsTuple());
    return ordering.MayInterfere(analysis_->GetValueDefinedAt(a),
                                 analysis_->GetValueDefinedAt(b), *analysis_,
                                 &alias_info_);
  }

  std::unique_ptr<HloComputation> CreateR0F32UnaryOpComputation(
      HloOpcode opcode) {
    HloComputation::Builder builder(
        absl::StrCat(TestName(), ".", HloOpcodeString(opcode)));
    HloInstruction* param0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape_, "param0"));
    builder.AddInstruction(
        HloInstruction::CreateUnary(scalar_shape_, opcode, param0));
    return builder.Build();
  }

  std::unique_ptr<HloModule> module_;
  std::unique_ptr<HloDataflowAnalysis> analysis_;
  AliasInfo alias_info_;

  const Shape scalar_shape_ = ShapeUtil::MakeShape(F32, {});
  const Shape vector_shape_ = ShapeUtil::MakeShape(F32, {42});
  const Shape tuple_shape_ = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(F32, {}), ShapeUtil::MakeShape(F32, {})});
};

TEST_P(HloDataflowAnalysisTest, BinaryOperation) {
  // Test the dataflow for a simple binary operation (Add).
  std::string hlo_str = R"(
HloModule BinaryOperation

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  ROOT add = f32[] add(const1, const2)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "const2");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  // Each instruction should define a single value.
  EXPECT_EQ(analysis.values().size(), 3);
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(add));

  // Verify the positions of the values. These positions are all trivial because
  // there are no instructions which forward values.
  EXPECT_THAT(analysis.GetValueDefinedAt(constant1).positions(),
              UnorderedElementsAre(HloPosition{constant1, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant2).positions(),
              UnorderedElementsAre(HloPosition{constant2, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(add).positions(),
              UnorderedElementsAre(HloPosition{add, {}}));

  // Verify the uses of the values.
  EXPECT_THAT(analysis.GetValueDefinedAt(constant1).GetUses(),
              UnorderedElementsAre(HloUse{add, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant2).GetUses(),
              UnorderedElementsAre(HloUse{add, 1, {}}));
  EXPECT_TRUE(analysis.GetValueDefinedAt(add).GetUses().empty());

  // Verify liveout values from the module.
  EXPECT_FALSE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
  EXPECT_FALSE(analysis.GetValueDefinedAt(constant2).live_out_of_module());
  EXPECT_TRUE(analysis.GetValueDefinedAt(add).live_out_of_module());

  // Check analysis ToString
  EXPECT_THAT(
      analysis.ToString(),
      testing::HasSubstr("HloDataflowAnalysis, module BinaryOperation"));
}

TEST_P(HloDataflowAnalysisTest, TupleAndGtes) {
  // Verify the dataflow through a Tuple and GetTupleElement instructions.
  std::string hlo_str = R"(
HloModule TupleAndGtes

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  tuple = (f32[], f32[]) tuple(p0, p1)
  gte0 = f32[] get-tuple-element(tuple), index=0
  gte1 = f32[] get-tuple-element(tuple), index=1
  ROOT add = f32[] add(gte0, gte1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* param0 = FindInstruction(module_.get(), "p0");
  HloInstruction* param1 = FindInstruction(module_.get(), "p1");
  HloInstruction* tuple = FindInstruction(module_.get(), "tuple");
  HloInstruction* gte0 = FindInstruction(module_.get(), "gte0");
  HloInstruction* gte1 = FindInstruction(module_.get(), "gte1");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  // The two params, tuple, and add should each define one value.
  EXPECT_EQ(analysis.values().size(), 4);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(param0));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(param1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{1}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(gte0));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(gte1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(add));

  // Verify the positions of the values.
  EXPECT_THAT(
      analysis.GetValueDefinedAt(param0).positions(),
      UnorderedElementsAre(HloPosition{param0, {}}, HloPosition{tuple, {0}},
                           HloPosition{gte0, {}}));
  EXPECT_THAT(
      analysis.GetValueDefinedAt(param1).positions(),
      UnorderedElementsAre(HloPosition{param1, {}}, HloPosition{tuple, {1}},
                           HloPosition{gte1, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(tuple).positions(),
              UnorderedElementsAre(HloPosition{tuple, {}}));

  // Verify uses. Of interest is that a GetTupleElement instruction is only a
  // use of the top-level value in the tuple operand.
  EXPECT_THAT(analysis.GetValueDefinedAt(param0).GetUses(),
              UnorderedElementsAre(HloUse{add, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(param1).GetUses(),
              UnorderedElementsAre(HloUse{add, 1, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(tuple, /*index=*/{}).GetUses(),
              UnorderedElementsAre(HloUse{gte0, 0, {}}, HloUse{gte1, 0, {}}));
  EXPECT_TRUE(analysis.GetValueDefinedAt(add).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, NestedTuple) {
  // Verify the dataflow through a nested tuple.
  std::string hlo_str = R"(
HloModule NestedTuple

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  tuple = (f32[], f32[]) tuple(const1, const2)
  nested_tuple = ((f32[], f32[]), (f32[], f32[]), f32[]) tuple(tuple, tuple, const1)
  gte_tuple = (f32[], f32[]) get-tuple-element(nested_tuple), index=1
  ROOT gte_out = f32[] get-tuple-element(gte_tuple), index=0
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "const2");
  HloInstruction* tuple = FindInstruction(module_.get(), "tuple");
  HloInstruction* nested_tuple = FindInstruction(module_.get(), "nested_tuple");
  HloInstruction* gte_tuple = FindInstruction(module_.get(), "gte_tuple");
  HloInstruction* gte_out = FindInstruction(module_.get(), "gte_out");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 4);

  // Verify positions and uses.
  EXPECT_THAT(
      analysis.GetValueDefinedAt(constant1).positions(),
      UnorderedElementsAre(
          HloPosition{constant1, {}}, HloPosition{tuple, {0}},
          HloPosition{nested_tuple, {0, 0}}, HloPosition{nested_tuple, {1, 0}},
          HloPosition{nested_tuple, {2}}, HloPosition{gte_tuple, {0}},
          HloPosition{gte_out, {}}));
  // Constant values should have only a single use, which is the root of the
  // computation.
  EXPECT_THAT(analysis.GetValueDefinedAt(constant1, /*index=*/{}).GetUses(),
              UnorderedElementsAre(HloUse{gte_out, 0, {0}}));
  EXPECT_TRUE(analysis.GetValueDefinedAt(constant2).GetUses().empty());

  // The top-level tuple values are used in GTE instructions.
  EXPECT_THAT(analysis.GetValueDefinedAt(tuple, /*index=*/{}).GetUses(),
              UnorderedElementsAre(HloUse{gte_out, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(nested_tuple, /*index=*/{}).GetUses(),
              UnorderedElementsAre(HloUse{gte_tuple, 0, {}}));

  EXPECT_TRUE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
  EXPECT_FALSE(analysis.GetValueDefinedAt(constant2).live_out_of_module());
  EXPECT_FALSE(
      analysis.GetValueDefinedAt(tuple, /*index=*/{}).live_out_of_module());
  EXPECT_FALSE(analysis.GetValueDefinedAt(nested_tuple, /*index=*/{})
                   .live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, SingleCall) {
  // Test a single call of a subcomputation. The subcomputation adds its two
  // array-shaped parameters.
  std::string hlo_str = R"(
HloModule SingleCall

Subcomputation {
  param0 = f32[] parameter(0)
  param1 = f32[] parameter(1)
  ROOT add = f32[] add(param0, param1)
}

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  ROOT call = f32[] call(const1, const2), to_apply=Subcomputation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* subparam0 = FindInstruction(module_.get(), "param0");
  HloInstruction* subparam1 = FindInstruction(module_.get(), "param1");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "const2");
  HloInstruction* call = FindInstruction(module_.get(), "call");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 3);

  // The parameters of the subcomputation and the call instruction itself should
  // not define values. Their values flow from elsewhere.
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(subparam0));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(subparam1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(add));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(call));

  EXPECT_EQ(analysis.GetUniqueValueAt(subparam0),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(subparam1),
            analysis.GetValueDefinedAt(constant2));
  EXPECT_EQ(analysis.GetUniqueValueAt(call), analysis.GetValueDefinedAt(add));

  EXPECT_THAT(analysis.GetValueDefinedAt(constant1).GetUses(),
              UnorderedElementsAre(HloUse{call, 0, {}}, HloUse{add, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant2).GetUses(),
              UnorderedElementsAre(HloUse{call, 1, {}}, HloUse{add, 1, {}}));

  EXPECT_TRUE(analysis.GetValueDefinedAt(add).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, NestedCalls) {
  std::string hlo_str = R"(
HloModule NestedCalls

InnerComputation {
  inner_p0 = f32[] parameter(0)
  inner_p1 = f32[] parameter(1)
  ROOT add = f32[] add(inner_p0, inner_p1)
}

OuterComputation {
  outer_p0 = f32[] parameter(0)
  outer_p1 = f32[] parameter(1)
  ROOT nested_call = f32[] call(outer_p1, outer_p0), to_apply=InnerComputation
}

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  ROOT call = f32[] call(const1, const2), to_apply=OuterComputation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* nested_call = FindInstruction(module_.get(), "nested_call");
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "const2");
  HloInstruction* call = FindInstruction(module_.get(), "call");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  // Only three values should be defined. Most instructions just pass through
  // their operand values.
  EXPECT_EQ(analysis.values().size(), 3);

  // Verify that the uses of the constants are properly swizzled by parameter
  // permutation in nested_call.
  EXPECT_THAT(
      analysis.GetValueDefinedAt(constant1).GetUses(),
      UnorderedElementsAre(HloUse{call, 0, {}}, HloUse{nested_call, 1, {}},
                           HloUse{add, 1, {}}));
  EXPECT_THAT(
      analysis.GetValueDefinedAt(constant2).GetUses(),
      UnorderedElementsAre(HloUse{call, 1, {}}, HloUse{nested_call, 0, {}},
                           HloUse{add, 0, {}}));

  EXPECT_TRUE(analysis.GetValueDefinedAt(add).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, CallInsideEmbeddedComputation) {
  // A kCall nested inside a computation called in an embedded context (here
  // the called computation of a custom-call) forwards the values of its
  // callee's root, even though parameters in that context define their own
  // values. The callee is additionally called from the entry computation so
  // that its instructions are visited after the embedded call in the dataflow
  // worklist (instructions reachable only through the custom-call get the
  // lowest priority). The embedded call therefore has to be revisited once the
  // callee's root value set is complete, otherwise its value set stays stale
  // (empty at index {0}).
  std::string hlo_str = R"(
HloModule CallInsideEmbeddedComputation

callee {
  constant = f32[] constant(1.0)
  ROOT tuple = (f32[]) tuple(constant)
}

embedded_computation {
  embedded_param = f32[] parameter(0)
  embedded_call = (f32[]) call(), to_apply=callee
  embedded_gte = f32[] get-tuple-element(embedded_call), index=0
  ROOT embedded_add = f32[] add(embedded_param, embedded_gte)
}

ENTRY main {
  param = f32[] parameter(0)
  entry_call = (f32[]) call(), to_apply=callee
  entry_gte = f32[] get-tuple-element(entry_call), index=0
  ROOT custom_call = f32[] custom-call(param, entry_gte), custom_call_target="foo", called_computations={embedded_computation}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  // Run the analysis directly, without flattening the call graph, so that the
  // callee keeps both of its callers.
  TF_ASSERT_OK_AND_ASSIGN(analysis_,
                          HloDataflowAnalysis::Run(*module_, ssa_form));
  const HloDataflowAnalysis& analysis = *analysis_;

  const HloInstruction* constant = FindInstruction(module_.get(), "constant");
  const HloInstruction* tuple = FindInstruction(module_.get(), "tuple");
  const HloInstruction* embedded_call =
      FindInstruction(module_.get(), "embedded_call");
  const HloInstruction* embedded_gte =
      FindInstruction(module_.get(), "embedded_gte");
  const HloInstruction* entry_call =
      FindInstruction(module_.get(), "entry_call");
  const HloInstruction* entry_gte = FindInstruction(module_.get(), "entry_gte");

  // Both calls forward the values of the callee's root.
  for (const HloInstruction* call : {embedded_call, entry_call}) {
    EXPECT_FALSE(analysis.ValueIsDefinedAt(call, /*index=*/{}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(call, /*index=*/{0}));
    EXPECT_THAT(HloValuesAt(call, /*index=*/{}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(tuple)));
    EXPECT_THAT(HloValuesAt(call, /*index=*/{0}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(constant)));
  }
  EXPECT_THAT(HloValuesAt(embedded_gte),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(constant)));
  EXPECT_THAT(HloValuesAt(entry_gte),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(constant)));
}

TEST_P(HloDataflowAnalysisTest, SingleWhile) {
  // Element 0 passes transparently through the body.
  std::string hlo_str = R"(
HloModule SingleWhile

body (tuple_param: (f32[], f32[])) -> (f32[], f32[]) {
  body_param = (f32[], f32[]) parameter(0)
  body_gte0 = f32[] get-tuple-element(body_param), index=0
  body_gte1 = f32[] get-tuple-element(body_param), index=1
  add = f32[] add(body_gte0, body_gte1)
  ROOT body_root = (f32[], f32[]) tuple(body_gte0, add)
}

condition (tuple_param: (f32[], f32[])) -> pred[] {
  cond_param = (f32[], f32[]) parameter(0)
  ROOT cond_constant = pred[] constant(false)
}

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  tuple = (f32[], f32[]) tuple(const1, const2)
  ROOT while_op = (f32[], f32[]) while(tuple), condition=condition, body=body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* body_param = FindInstruction(module_.get(), "body_param");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* body_root = FindInstruction(module_.get(), "body_root");
  HloInstruction* cond_param = FindInstruction(module_.get(), "cond_param");
  HloInstruction* cond_constant =
      FindInstruction(module_.get(), "cond_constant");
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  HloInstruction* xla_while = FindInstruction(module_.get(), "while_op");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_FALSE(analysis.GetValueDefinedAt(cond_constant).live_out_of_module());

  if (ssa_form) {
    // Element 0 of the tuple passed through the body so no phi value is
    // defined.
    EXPECT_FALSE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{0}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(body_param, /*index=*/{0}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{0}));

    // Element 1 of the tuple should be a phi value.
    EXPECT_TRUE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{1}).is_phi());
    EXPECT_TRUE(analysis.ValueIsDefinedAt(body_param, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(body_param, /*index=*/{1}).is_phi());
    EXPECT_TRUE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(cond_param, /*index=*/{1}).is_phi());

    EXPECT_THAT(
        analysis.GetValueDefinedAt(constant1).GetUses(),
        UnorderedElementsAre(HloUse{add, 0, {}}, HloUse{body_root, 0, {}},
                             HloUse{xla_while, 0, {0}}));

    // Constant1 passes through the body and out of the module.
    EXPECT_TRUE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{1})
                    .live_out_of_module());

    EXPECT_FALSE(analysis.GetValueDefinedAt(add).live_out_of_module());
  } else {
    // While instruction and subcomputation parameters should not define values
    // in non-ssa form.
    EXPECT_FALSE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{0}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{1}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(body_param, /*index=*/{0}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(body_param, /*index=*/{1}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{0}));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{1}));

    EXPECT_TRUE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(add).live_out_of_module());
  }
}

TEST_P(HloDataflowAnalysisTest, SequentialWhiles) {
  std::string hlo_str = R"(
HloModule SequentialWhiles

body {
  param = (f32[], f32[]) parameter(0)
  gte0 = f32[] get-tuple-element(param), index=0
  gte1 = f32[] get-tuple-element(param), index=1
  add = f32[] add(gte0, gte1)
  ROOT tuple = (f32[], f32[]) tuple(gte0, add)
}

condition {
  param = (f32[], f32[]) parameter(0)
  ROOT const = pred[] constant(false)
}

ENTRY main {
  const1 = f32[] constant(1.0)
  const2 = f32[] constant(2.0)
  tuple = (f32[], f32[]) tuple(const1, const2)
  while0 = (f32[], f32[]) while(tuple), condition=condition, body=body
  while1 = (f32[], f32[]) while(while0), condition=condition, body=body
  ROOT while2 = (f32[], f32[]) while(while1), condition=condition, body=body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* xla_while0 = FindInstruction(module_.get(), "while0");
  HloInstruction* xla_while1 = FindInstruction(module_.get(), "while1");
  HloInstruction* xla_while2 = FindInstruction(module_.get(), "while2");
  HloInstruction* constant1 = FindInstruction(module_.get(), "const1");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  // Element 0 is passed through all the while instructions and out of the
  // module..
  EXPECT_EQ(analysis.GetUniqueValueAt(xla_while0, /*index=*/{0}),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(xla_while1, /*index=*/{0}),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(xla_while2, /*index=*/{0}),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_TRUE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, MultiLevelNestedWhile) {
  std::string hlo_str = R"(
HloModule MultiLevelNestedWhile

condition {
  cond_param = (f32[]) parameter(0)
  ROOT cond_const = pred[] constant(false)
}

level0_body {
  level0_param = (f32[]) parameter(0)
  gte0 = f32[] get-tuple-element(level0_param), index=0
  ROOT level0_root = (f32[]) tuple(gte0)
}

level1_body {
  level1_param = (f32[]) parameter(0)
  ROOT level1_root = (f32[]) while(level1_param), condition=condition, body=level0_body
}

level2_body {
  level2_param = (f32[]) parameter(0)
  level2_while = (f32[]) while(level2_param), condition=condition, body=level1_body
  gte1 = f32[] get-tuple-element(level2_while), index=0
  negate = f32[] negate(gte1)
  ROOT level2_root = (f32[]) tuple(negate)
}

ENTRY main {
  const1 = f32[] constant(1.0)
  tuple = (f32[]) tuple(const1)
  ROOT main_while = (f32[]) while(tuple), condition=condition, body=level2_body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* level0_param = FindInstruction(module_.get(), "level0_param");
  HloInstruction* level0_root = FindInstruction(module_.get(), "level0_root");
  HloInstruction* level1_param = FindInstruction(module_.get(), "level1_param");
  HloInstruction* level1_root = FindInstruction(module_.get(), "level1_root");
  HloInstruction* level2_param = FindInstruction(module_.get(), "level2_param");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  if (!ssa_form) {
    return;
  }
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  // Phi node on inner parameters and roots should have been eliminated.
  EXPECT_FALSE(analysis.ValueIsDefinedAt(level1_param, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(level0_param, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(level1_root, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(level0_root, /*index=*/{0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(level2_param, /*index=*/{0}));
  EXPECT_EQ(HloValuesAt(level1_param, /*index=*/{0}),
            HloValuesAt(level2_param, /*index=*/{0}));
  EXPECT_EQ(HloValuesAt(level0_param, /*index=*/{0}),
            HloValuesAt(level2_param, /*index=*/{0}));
  EXPECT_EQ(HloValuesAt(level1_root, /*index=*/{0}),
            HloValuesAt(level2_param, /*index=*/{0}));
  EXPECT_EQ(HloValuesAt(level0_root, /*index=*/{0}),
            HloValuesAt(level2_param, /*index=*/{0}));
}

TEST_P(HloDataflowAnalysisTest, NestedWhiles) {
  // Test nested while instructions. The inner body passes through element 0 of
  // its parameter, and the outer body negates element 0 and passes it through
  // element 0 of the output.
  std::string hlo_str = R"(
HloModule NestedWhiles

condition {
  cond_param = (f32[], f32[]) parameter(0)
  ROOT cond_const = pred[] constant(false)
}

inner_body {
  inner_param = (f32[], f32[]) parameter(0)
  gte0 = f32[] get-tuple-element(inner_param), index=0
  gte1 = f32[] get-tuple-element(inner_param), index=1
  add = f32[] add(gte0, gte1)
  ROOT inner_root = (f32[], f32[]) tuple(gte0, add)
}

outer_body {
  outer_param = (f32[], f32[]) parameter(0)
  gte2 = f32[] get-tuple-element(outer_param), index=0
  negate = f32[] negate(gte2)
  gte3 = f32[] get-tuple-element(outer_param), index=1
  outer_tuple = (f32[], f32[]) tuple(negate, gte3)
  ROOT nested_while = (f32[], f32[]) while(outer_tuple), condition=condition, body=inner_body
}

ENTRY main {
  constant1 = f32[] constant(1.0)
  constant2 = f32[] constant(2.0)
  tuple = (f32[], f32[]) tuple(constant1, constant2)
  ROOT entry_while = (f32[], f32[]) while(tuple), condition=condition, body=outer_body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* inner_param = FindInstruction(module_.get(), "inner_param");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* nested_while = FindInstruction(module_.get(), "nested_while");
  HloInstruction* entry_while = FindInstruction(module_.get(), "entry_while");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_THAT(HloValuesAt(inner_param, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(negate)));
  if (ssa_form) {
    EXPECT_TRUE(analysis.ValueIsDefinedAt(inner_param, /*index=*/{1}));
    EXPECT_TRUE(
        analysis.GetValueDefinedAt(inner_param, /*index=*/{1}).is_phi());

    // Element 0 of the nested while is %negate.
    EXPECT_FALSE(analysis.ValueIsDefinedAt(nested_while, /*index=*/{0}));
    EXPECT_THAT(HloValuesAt(inner_param, /*index=*/{0}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(negate)));
    // Element 1 is a phi value (join of %add and %constant2).
    EXPECT_TRUE(analysis.ValueIsDefinedAt(nested_while, /*index=*/{1}));
    EXPECT_TRUE(
        analysis.GetValueDefinedAt(nested_while, /*index=*/{1}).is_phi());

    EXPECT_TRUE(analysis.ValueIsDefinedAt(entry_while, /*index=*/{0}));
    EXPECT_TRUE(
        analysis.GetValueDefinedAt(entry_while, /*index=*/{0}).is_phi());

    EXPECT_TRUE(analysis.ValueIsDefinedAt(entry_while, /*index=*/{1}));
    EXPECT_TRUE(
        analysis.GetValueDefinedAt(entry_while, /*index=*/{1}).is_phi());
  } else {
    EXPECT_THAT(HloValuesAt(inner_param, /*index=*/{1}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(add),
                                     &analysis.GetValueDefinedAt(constant2)));

    EXPECT_THAT(HloValuesAt(nested_while, /*index=*/{0}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(negate)));
    EXPECT_THAT(HloValuesAt(nested_while, /*index=*/{1}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(add),
                                     &analysis.GetValueDefinedAt(constant2)));

    EXPECT_THAT(HloValuesAt(entry_while, /*index=*/{0}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(negate),
                                     &analysis.GetValueDefinedAt(constant1)));
    EXPECT_THAT(HloValuesAt(entry_while, /*index=*/{1}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(add),
                                     &analysis.GetValueDefinedAt(constant2)));
  }
}

TEST_P(HloDataflowAnalysisTest, SwizzlingWhileSharedInput) {
  // Test a while instruction with a body which permutes it's tuple parameter
  // elements.
  std::string hlo_str = R"(
HloModule SwizzlingWhileSharedInput

condition {
  cond_param = (f32[], f32[]) parameter(0)
  ROOT cond_const = pred[] constant(false)
}

body {
  body_param = (f32[], f32[]) parameter(0)
  gte0 = f32[] get-tuple-element(body_param), index=0
  gte1 = f32[] get-tuple-element(body_param), index=1
  ROOT body_root = (f32[], f32[]) tuple(gte1, gte0)
}

ENTRY main {
  constant1 = f32[] constant(1.0)
  tuple = (f32[], f32[]) tuple(constant1, constant1)
  ROOT while = (f32[], f32[]) while(tuple), condition=condition, body=body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* body_param = FindInstruction(module_.get(), "body_param");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);
  EXPECT_FALSE(analysis.ValueIsDefinedAt(body_param, /*index=*/{0}));
}

TEST_P(HloDataflowAnalysisTest, SwizzlingWhile) {
  // Test a while instruction with a body which permutes it's tuple parameter
  // elements.
  //
  std::string hlo_str = R"(
HloModule SwizzlingWhile

condition {
  cond_param = (f32[], f32[]) parameter(0)
  ROOT cond_const = pred[] constant(false)
}

body {
  body_param = (f32[], f32[]) parameter(0)
  gte0 = f32[] get-tuple-element(body_param), index=0
  gte1 = f32[] get-tuple-element(body_param), index=1
  ROOT body_root = (f32[], f32[]) tuple(gte1, gte0)
}

ENTRY main {
  constant1 = f32[] constant(1.0)
  constant2 = f32[] constant(2.0)
  tuple = (f32[], f32[]) tuple(constant1, constant2)
  ROOT while = (f32[], f32[]) while(tuple), condition=condition, body=body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* body_param = FindInstruction(module_.get(), "body_param");
  HloInstruction* xla_while = FindInstruction(module_.get(), "while");
  HloInstruction* cond_param = FindInstruction(module_.get(), "cond_param");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  if (ssa_form) {
    // Element 0 and 1 in the while should both be phi values.
    EXPECT_TRUE(analysis.ValueIsDefinedAt(body_param, /*index=*/{0}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(body_param, /*index=*/{0}).is_phi());
    EXPECT_TRUE(analysis.ValueIsDefinedAt(body_param, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(body_param, /*index=*/{1}).is_phi());

    EXPECT_TRUE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{0}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{0}).is_phi());
    EXPECT_TRUE(analysis.ValueIsDefinedAt(xla_while, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{1}).is_phi());

    EXPECT_TRUE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{0}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(cond_param, /*index=*/{0}).is_phi());
    EXPECT_TRUE(analysis.ValueIsDefinedAt(cond_param, /*index=*/{1}));
    EXPECT_TRUE(analysis.GetValueDefinedAt(cond_param, /*index=*/{1}).is_phi());

    EXPECT_FALSE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
    EXPECT_FALSE(analysis.GetValueDefinedAt(constant2).live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{})
                    .live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{0})
                    .live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(xla_while, /*index=*/{1})
                    .live_out_of_module());
  } else {
    // Elements 0 and 1 have both constants as reaching definitions.
    EXPECT_THAT(HloValuesAt(xla_while, /*index=*/{0}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(constant1),
                                     &analysis.GetValueDefinedAt(constant2)));
    EXPECT_THAT(HloValuesAt(xla_while, /*index=*/{1}),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(constant1),
                                     &analysis.GetValueDefinedAt(constant2)));
    EXPECT_TRUE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(constant2).live_out_of_module());
  }
}

TEST_P(HloDataflowAnalysisTest, ArraySelect) {
  // Test a kSelect of an array value.
  std::string hlo_str = R"(
HloModule ArraySelect

ENTRY main {
  p0 = pred[] constant(false)
  constant1 = f32[] constant(1.0)
  constant2 = f32[] constant(2.0)
  ROOT select = f32[] select(p0, constant1, constant2)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* select = FindInstruction(module_.get(), "select");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(select));
  EXPECT_FALSE(analysis.GetValueDefinedAt(constant1).live_out_of_module());
  EXPECT_FALSE(analysis.GetValueDefinedAt(constant2).live_out_of_module());
  EXPECT_TRUE(analysis.GetValueDefinedAt(select).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, BitcastDefinesValue) {
  // Test the bitcast_defines_value flag to the dataflow analysis.
  std::string hlo_str = R"(
HloModule BitcastDefinesValue

ENTRY main {
  constant = f32[] constant(1.0)
  ROOT bitcast = f32[] bitcast(constant)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* constant = FindInstruction(module_.get(), "constant");
  HloInstruction* bitcast = FindInstruction(module_.get(), "bitcast");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  {
    const HloDataflowAnalysis& analysis =
        RunAnalysis(ssa_form, /*bitcast_defines_value=*/true);

    EXPECT_EQ(analysis.values().size(), 2);

    EXPECT_TRUE(analysis.ValueIsDefinedAt(constant));
    EXPECT_TRUE(analysis.ValueIsDefinedAt(bitcast));
    EXPECT_FALSE(analysis.GetValueDefinedAt(constant).live_out_of_module());
    EXPECT_TRUE(analysis.GetValueDefinedAt(bitcast).live_out_of_module());
  }
  {
    const HloDataflowAnalysis& analysis =
        RunAnalysis(ssa_form, /*bitcast_defines_value=*/false);
    EXPECT_EQ(analysis.values().size(), 1);

    EXPECT_TRUE(analysis.ValueIsDefinedAt(constant));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(bitcast));
    EXPECT_TRUE(analysis.GetValueDefinedAt(constant).live_out_of_module());
  }
}

TEST_P(HloDataflowAnalysisTest, LateBoundAsyncUpdateTypeSafety) {
  // Test that a late-bound async-update that expands an empty tuple slot
  // into a physical array tensor leaf does not pollute its value set with
  // the predecessor's dummy tuple value.
  std::string hlo_str = R"(
HloModule LateBoundAsyncUpdateTypeSafety, is_scheduled=true

InnerComputation (p0: f32[16]{0}) -> f32[16]{0} {
  p0 = f32[16]{0} parameter(0)
  ROOT add = f32[16]{0} add(p0, p0)
}

AsyncWrappedComputation (p0: f32[16]{0}) -> f32[16]{0} {
  p0 = f32[16]{0} parameter(0)
  ROOT call = f32[16]{0} call(p0), to_apply=InnerComputation
}

ENTRY main () -> f32[16]{0} {
  p = f32[16]{0} parameter(0)
  async-start = ((f32[16]{0}), (), s32[]{:S(2)}) async-start(p), calls=AsyncWrappedComputation
  async-update = ((f32[16]{0}), f32[16]{0}, s32[]{:S(2)}) async-update(async-start)
  ROOT async-done = f32[16]{0} async-done(async-update)
}
)";

  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* async_update = FindInstruction(module_.get(), "async-update");
  HloComputation* inner_comp =
      FindComputation(module_.get(), "InnerComputation");
  HloInstruction* add = inner_comp->root_instruction();
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis =
      RunAnalysis(ssa_form, /*bitcast_defines_value=*/false, /*run_dce=*/false);

  // The value set for the expanded leaf array output slot (index {1}) should
  // contain exactly ONE type-safe HloValue pointer originating from the wrapped
  // computation's root operation, and MUST NOT contain the predecessor's tuple
  // value!
  const HloValueSet& output_value_set = analysis.GetValueSet(async_update, {1});
  EXPECT_EQ(output_value_set.values().size(), 1);
  EXPECT_EQ(output_value_set.values().at(0)->defining_instruction(), add);
}

TEST_P(HloDataflowAnalysisTest, TupleCopy) {
  // Test that a tuple-shaped copy only copies (defines) the top-level value.
  std::string hlo_str = R"(
HloModule TupleCopy

ENTRY main {
  param0 = f32[] parameter(0)
  param1 = f32[] parameter(1)
  tuple = (f32[], f32[]) tuple(param0, param1)
  ROOT copy = (f32[], f32[]) copy(tuple)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module_.get(), "param0");
  HloInstruction* param1 = FindInstruction(module_.get(), "param1");
  HloInstruction* tuple = FindInstruction(module_.get(), "tuple");
  HloInstruction* copy = FindInstruction(module_.get(), "copy");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 4);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(param0));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(param1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(copy, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(copy, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(copy, /*index=*/{1}));

  EXPECT_THAT(HloValuesAt(copy, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param0)));
  EXPECT_THAT(HloValuesAt(copy, /*index=*/{1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param1)));
  EXPECT_TRUE(
      analysis.GetValueDefinedAt(copy, /*index=*/{}).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, OptimizationBarrier) {
  // Test that an optimization barrier is a nop.
  std::string hlo_str = R"(
HloModule OptimizationBarrier

ENTRY main {
  param0 = f32[] parameter(0)
  param1 = f32[] parameter(1)
  tuple = (f32[], f32[]) tuple(param0, param1)
  ROOT barrier = (f32[], f32[]) opt-barrier(tuple)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module_.get(), "param0");
  HloInstruction* param1 = FindInstruction(module_.get(), "param1");
  HloInstruction* tuple = FindInstruction(module_.get(), "tuple");
  HloInstruction* barrier = FindInstruction(module_.get(), "barrier");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 3);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(param0));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(param1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple, /*index=*/{1}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(barrier, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(barrier, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(barrier, /*index=*/{1}));

  EXPECT_THAT(HloValuesAt(barrier, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param0)));
  EXPECT_THAT(HloValuesAt(barrier, /*index=*/{1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param1)));
}

TEST_P(HloDataflowAnalysisTest, CopyStartAndCopyDone) {
  // Test that a CopyDone forwards its operand tuple element at {0} to the
  // output.
  std::string hlo_str = R"(
HloModule CopyStartAndCopyDone

ENTRY main {
  constant = f32[] constant(1.0)
  copy-start = (f32[], f32[], u32[]) copy-start(constant)
  ROOT copy-done = f32[] copy-done(copy-start)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* copy_start = FindInstruction(module_.get(), "copy-start");
  HloInstruction* copy_done = FindInstruction(module_.get(), "copy-done");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 4);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(copy_start, /*index=*/{}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(copy_start, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(copy_start, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(copy_start, /*index=*/{2}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(copy_done, /*index=*/{}));
  EXPECT_THAT(
      HloValuesAt(copy_done, /*index=*/{}),
      UnorderedElementsAre(&analysis.GetValueDefinedAt(copy_start, {0})));
  EXPECT_TRUE(analysis.GetValueDefinedAt(copy_start, /*index=*/{0})
                  .live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, AsyncOps) {
  std::string hlo_str = R"(
  HloModule module

  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(async-start)
    ROOT async-done = f32[2,3] custom-call-done(async-update)
  }
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* param =
      module_->entry_computation()->parameter_instruction(0);
  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");
  const HloInstruction* async_wrapped_instruction =
      async_start->async_wrapped_instruction();

  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_start, /*index=*/{0, 0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_start, /*index=*/{1}));
  EXPECT_THAT(HloValuesAt(async_start, {1}),
              UnorderedElementsAre(
                  &analysis.GetValueDefinedAt(async_wrapped_instruction, {})));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, /*index=*/{2}));
  EXPECT_THAT(HloValuesAt(async_start, /*index=*/{0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param, {})));
  EXPECT_TRUE(analysis.GetValueDefinedAt(async_wrapped_instruction, {})
                  .live_out_of_module());

  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_update, /*index=*/{0, 0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_update, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, /*index=*/{2}));
  EXPECT_THAT(HloValuesAt(async_update, /*index=*/{0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param, {})));
  EXPECT_THAT(HloValuesAt(async_update, /*index=*/{1}),
              UnorderedElementsAre(
                  &analysis.GetValueDefinedAt(async_wrapped_instruction, {})));

  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_done, /*index=*/{}));
  EXPECT_THAT(HloValuesAt(async_done, /*index=*/{}),
              UnorderedElementsAre(
                  &analysis.GetValueDefinedAt(async_wrapped_instruction, {})));
}

TEST_P(HloDataflowAnalysisTest, AsyncUpdateChainParameters) {
  std::string hlo_str = R"(
  HloModule module

  %async_computation {
    %async_param0 = f32[2,3] parameter(0)
    %async_param1 = f32[2,3] parameter(1)
    ROOT %custom = f32[2,3] add(%async_param0, %async_param1)
  }

  ENTRY entry {
    %p0 = f32[2,3] parameter(0)
    %p1 = f32[2,3] parameter(1)
    %start = ((f32[2,3]), f32[2,3], u32[]) call-start(%p0), to_apply=%async_computation
    %update = ((f32[2,3], f32[2,3]), f32[2,3], u32[]) call-update(%start, %p1)
    ROOT %done = f32[2,3] call-done(%update)
  }
)";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* p0 = FindInstruction(module_.get(), "p0");
  const HloInstruction* p1 = FindInstruction(module_.get(), "p1");
  const HloInstruction* async_param0 =
      FindInstruction(module_.get(), "async_param0");
  const HloInstruction* async_param1 =
      FindInstruction(module_.get(), "async_param1");

  EXPECT_THAT(HloValuesAt(async_param0, {}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(p0, {})));
  EXPECT_THAT(HloValuesAt(async_param1, {}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(p1, {})));
}

TEST_P(HloDataflowAnalysisTest, AsyncOpsWithTokenOutput) {
  // Test that token-typed values are correctly propagated through async
  // start/update/done. This is the pattern produced when the TPU compiler
  // outlines host-offloaded custom calls that return tokens.
  std::string hlo_str = R"(
  HloModule module

  %async_computation {
    %p0 = token[] parameter(0)
    %p1 = f32[] parameter(1)
    ROOT %custom = token[] custom-call(%p0, %p1), custom_call_target="foo", custom_call_has_side_effect=true
  }

  ENTRY entry {
    %tok = token[] after-all()
    %param = f32[] parameter(0)
    %start = ((token[], f32[]), token[], u32[]) call-start(%tok, %param), to_apply=%async_computation
    %update = ((token[], f32[]), token[], u32[]) call-update(%start)
    ROOT %done = token[] call-done(%update)
  }
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* tok = FindInstruction(module_.get(), "tok");
  const HloInstruction* param = FindInstruction(module_.get(), "param");
  const HloInstruction* start = FindInstruction(module_.get(), "start");
  const HloInstruction* update = FindInstruction(module_.get(), "update");
  const HloInstruction* done = FindInstruction(module_.get(), "done");
  const HloInstruction* custom = FindInstruction(module_.get(), "custom");

  // The token operand should be forwarded to async-start at {0, 0}.
  EXPECT_THAT(HloValuesAt(start, {0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(tok)));
  // The f32 operand should be forwarded to async-start at {0, 1}.
  EXPECT_THAT(HloValuesAt(start, {0, 1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param)));
  // The async-wrapped root (custom call producing token) should be
  // forwarded to async-start at {1}.
  EXPECT_FALSE(analysis.ValueIsDefinedAt(start, {1}));
  EXPECT_THAT(HloValuesAt(start, {1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(custom)));

  // The token at {1} should flow through async-update.
  EXPECT_FALSE(analysis.ValueIsDefinedAt(update, {1}));
  EXPECT_THAT(HloValuesAt(update, {1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(custom)));

  // The async-done output (token) should contain the custom call's
  // value. This is the critical check: without the fix, the value set
  // here would be empty, causing a crash in CopyInsertion.
  EXPECT_EQ(HloValuesAt(done).size(), 1);
  EXPECT_THAT(HloValuesAt(done),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(custom)));
}

TEST_P(HloDataflowAnalysisTest, AsyncCall) {
  std::string hlo_str = R"(
HloModule AsyncCall

%called_computation (param_0: f32[4096], param_1: f32[4096]) -> f32[4096] {
  %param_0 = f32[4096]{0} parameter(0)
  %param_1 = f32[4096]{0} parameter(1)
  %negate_0 = f32[4096]{0} negate(f32[4096]{0} %param_0)
  %negate_1 = f32[4096]{0} negate(f32[4096]{0} %param_1)
  ROOT %result.1 = f32[4096]{0} add(f32[4096]{0} %negate_0, f32[4096]{0} %negate_1)
}

ENTRY %main (a: f32[4096], b: f32[4096]) -> f32[4096] {
  %a = f32[4096]{0} parameter(0)
  %b = f32[4096]{0} parameter(1)
  %async-start = ((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) call-start(f32[4096]{0} %a, f32[4096]{0} %b), to_apply=%called_computation
  %negate_2 = f32[4096]{0} negate(f32[4096]{0} %a)
  %async-update = ((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) call-update(((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) %async-start)
  %negate_3 = f32[4096]{0} negate(f32[4096]{0} %b)
  %add_0 = f32[4096]{0} add(f32[4096]{0} %negate_2, f32[4096]{0} %negate_3)
  %async-done = f32[4096]{0} call-done(((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) %async-update)
  ROOT %add_1 = f32[4096]{0} add(f32[4096]{0} %add_0, f32[4096]{0} %async-done)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* a = FindInstruction(module_.get(), "a");
  const HloInstruction* b = FindInstruction(module_.get(), "b");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");
  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");

  // For each of the async operations, ensure the called computation
  // parameter/root instructions have the same HloValues as the callees.
  for (std::string async_name : {"async-start", "async-update", "async-done"}) {
    const HloInstruction* async_op = FindInstruction(module_.get(), async_name);
    const HloComputation* called_computation =
        async_op->async_wrapped_instruction()->called_computations()[0];
    const HloInstruction* parameter0 =
        called_computation->parameter_instruction(0);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(parameter0));
    EXPECT_THAT(HloValuesAt(parameter0),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
    const HloInstruction* parameter1 =
        called_computation->parameter_instruction(1);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(parameter1));
    EXPECT_THAT(HloValuesAt(parameter1),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(b)));
    const HloInstruction* root = called_computation->root_instruction();
    EXPECT_TRUE(analysis.ValueIsDefinedAt(root));
    EXPECT_THAT(HloValuesAt(async_done),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(root)));
  }

  // Track origin of all components for AsyncCall
  EXPECT_THAT(HloValuesAt(async_start, {0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
  EXPECT_THAT(HloValuesAt(async_start, {0, 1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(b)));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, {2}));

  EXPECT_THAT(HloValuesAt(async_update, {0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
  EXPECT_THAT(HloValuesAt(async_update, {0, 1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(b)));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, {2}));
}

// A while loop that prefetches the output of an async fusion one iteration
// ahead: the prologue start is in the entry computation, the body consumes the
// loop-carried async state and starts the next prefetch, and the epilogue done
// is after the loop. `$fusion_kind` and `$fused_root` select the wrapped
// fusion.
constexpr absl::string_view kLoopCrossingAsyncFusionHlo = R"(
HloModule LoopCrossingAsyncFusion

%fused_computation (p0: f32[8]) -> f32[8] {
  %p0 = f32[8]{0} parameter(0)
  ROOT %root.0 = f32[8]{0} $fused_root(%p0)
}

%fused_computation.1 (p1: f32[8]) -> f32[8] {
  %p1 = f32[8]{0} parameter(0)
  ROOT %root.1 = f32[8]{0} $fused_root(%p1)
}

%async_computation (a0: f32[8]) -> f32[8] {
  %a0 = f32[8]{0} parameter(0)
  ROOT %fusion.0 = f32[8]{0} fusion(%a0), kind=$fusion_kind, calls=%fused_computation
}

%async_computation.1 (a1: f32[8]) -> f32[8] {
  %a1 = f32[8]{0} parameter(0)
  ROOT %fusion.1 = f32[8]{0} fusion(%a1), kind=$fusion_kind, calls=%fused_computation.1
}

%cond (cond_state: (s32[], ((f32[8]), f32[8], s32[]), f32[8])) -> pred[] {
  %cond_state = (s32[], ((f32[8]{0}), f32[8]{0}, s32[]), f32[8]{0}) parameter(0)
  %cond_i = s32[] get-tuple-element(%cond_state), index=0
  %limit = s32[] constant(8)
  ROOT %lt = pred[] compare(%cond_i, %limit), direction=LT
}

%body (state: (s32[], ((f32[8]), f32[8], s32[]), f32[8])) -> (s32[], ((f32[8]), f32[8], s32[]), f32[8]) {
  %state = (s32[], ((f32[8]{0}), f32[8]{0}, s32[]), f32[8]{0}) parameter(0)
  %i = s32[] get-tuple-element(%state), index=0
  %prefetch = ((f32[8]{0}), f32[8]{0}, s32[]) get-tuple-element(%state), index=1
  %src = f32[8]{0} get-tuple-element(%state), index=2
  %body-done = f32[8]{0} async-done(%prefetch), calls=%async_computation.1
  %next-prefetch = ((f32[8]{0}), f32[8]{0}, s32[]) async-start(%src), calls=%async_computation.1
  %one = s32[] constant(1)
  %next_i = s32[] add(%i, %one)
  %sum = f32[8]{0} add(%src, %body-done)
  ROOT %next_state = (s32[], ((f32[8]{0}), f32[8]{0}, s32[]), f32[8]{0}) tuple(%next_i, %next-prefetch, %sum)
}

ENTRY %main (input: f32[8]) -> f32[8] {
  %input = f32[8]{0} parameter(0)
  %zero = s32[] constant(0)
  %prologue-start = ((f32[8]{0}), f32[8]{0}, s32[]) async-start(%input), calls=%async_computation
  %init = (s32[], ((f32[8]{0}), f32[8]{0}, s32[]), f32[8]{0}) tuple(%zero, %prologue-start, %input)
  %while = (s32[], ((f32[8]{0}), f32[8]{0}, s32[]), f32[8]{0}) while(%init), condition=%cond, body=%body
  %epilogue-state = ((f32[8]{0}), f32[8]{0}, s32[]) get-tuple-element(%while), index=1
  ROOT %epilogue-done = f32[8]{0} async-done(%epilogue-state), calls=%async_computation.1
}
)";

// An async cross_buffer_slice fusion whose start is loop-carried (e.g. a
// prefetch issued in the previous iteration by a while loop pipeliner) must
// forward the value of the loop-carried async state to its async-done, like an
// async dynamic-slice.
TEST_P(HloDataflowAnalysisTest,
       LoopCrossingAsyncCrossBufferSliceDoneForwardsState) {
  std::string hlo_str = absl::StrReplaceAll(
      kLoopCrossingAsyncFusionHlo,
      {{"$fusion_kind", "kCustom"},
       {"$fused_root", "custom-call"},
       {"(%p0)", "(%p0), custom_call_target=\"cross_buffer_slice\""},
       {"(%p1)", "(%p1), custom_call_target=\"cross_buffer_slice\""}});
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* prefetch = FindInstruction(module_.get(), "prefetch");
  const HloInstruction* body_done = FindInstruction(module_.get(), "body-done");
  const HloInstruction* epilogue_state =
      FindInstruction(module_.get(), "epilogue-state");
  const HloInstruction* epilogue_done =
      FindInstruction(module_.get(), "epilogue-done");

  // The async-dones read the in-flight output ({1}) of the loop-carried async
  // state, which holds the prologue start's output on the first iteration and
  // the previous iteration's start output afterwards.
  EXPECT_FALSE(analysis.ValueIsDefinedAt(body_done));
  EXPECT_EQ(analysis.GetValueSet(body_done),
            analysis.GetValueSet(prefetch, /*index=*/{1}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(epilogue_done));
  EXPECT_EQ(analysis.GetValueSet(epilogue_done),
            analysis.GetValueSet(epilogue_state, /*index=*/{1}));
}

// Other async fusions keep taking the value of the wrapped computation's root,
// even when their async state is loop-carried.
TEST_P(HloDataflowAnalysisTest,
       LoopCrossingAsyncLoopFusionDoesNotForwardState) {
  std::string hlo_str = absl::StrReplaceAll(
      kLoopCrossingAsyncFusionHlo,
      {{"$fusion_kind", "kLoop"}, {"$fused_root", "negate"}});
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* prefetch = FindInstruction(module_.get(), "prefetch");
  const HloInstruction* body_done = FindInstruction(module_.get(), "body-done");

  EXPECT_NE(analysis.GetValueSet(body_done),
            analysis.GetValueSet(prefetch, /*index=*/{1}));
}

TEST_P(HloDataflowAnalysisTest, AsyncCallExcludedThread) {
  std::string hlo_str = R"(
HloModule AsyncCall

%called_computation {
  %param_0 = f32[4096] parameter(0)
  %param_1 = f32[4096] parameter(1)
  %negate_0 = f32[4096] negate(%param_0)
  %negate_1 = f32[4096] negate(%param_1)
  ROOT %result.1 = f32[4096] add(%negate_0, %negate_1)
}

ENTRY %main {
  %a = f32[4096] parameter(0)
  %b = f32[4096] parameter(1)
  %async-start = ((f32[4096], f32[4096]), f32[4096], u32[]) call-start(%a, %b),
    to_apply=%called_computation, async_execution_thread="excluded_thread"
  %negate_2 = f32[4096] negate(f32[4096] %a)
  %async-update = ((f32[4096], f32[4096]), f32[4096], u32[]) call-update(%async-start)
  %async-done = f32[4096] call-done(%async-update)
  ROOT %add_1 = f32[4096] add(%negate_2, %async-done)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();

  // Run analysis with excluded thread.
  auto analysis_or = HloDataflowAnalysis::Run(
      *module_, ssa_form, /*bitcast_defines_value=*/false, {"main"});
  TF_ASSERT_OK(analysis_or.status());
  analysis_ = std::move(analysis_or).value();
  const HloDataflowAnalysis& analysis = *analysis_;

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  // AsyncStart defines a new value at {1} because the thread is excluded.
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, {1}));

  // AsyncUpdate at {1} should contain that new value (it forwards it).
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_update, {1}));
  EXPECT_THAT(
      HloValuesAt(async_update, {1}),
      UnorderedElementsAre(&analysis.GetValueDefinedAt(async_start, {1})));

  // AsyncDone output should contain that new value (it forwards it from
  // AsyncUpdate at {1}).
  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_done, {}));
  EXPECT_THAT(
      HloValuesAt(async_done, {}),
      UnorderedElementsAre(&analysis.GetValueDefinedAt(async_start, {1})));
}

TEST_P(HloDataflowAnalysisTest, AsyncCallWithConditional) {
  std::string hlo_str = R"(
HloModule AsyncCall

%cond_computation.1 (param_0: f32[4096]) -> f32[4096] {
  ROOT %param_0_t = f32[4096]{0} parameter(0)
}

%cond_computation.2 (param_1: f32[4096]) -> f32[4096] {
  %param_0_f = f32[4096]{0} parameter(0)
  ROOT %negate = f32[4096]{0} negate(f32[4096]{0} %param_0_f)
}

%called_computation (param_0: pred[], param_1: f32[4096]) -> f32[4096] {
  %param_0 = pred[] parameter(0)
  %param_1 = f32[4096]{0} parameter(1)
  ROOT %conditional = f32[4096]{0} conditional(pred[] %param_0, f32[4096]{0} %param_1, f32[4096]{0} %param_1), true_computation=%cond_computation.1, false_computation=%cond_computation.2
}

ENTRY %main (a: f32[4096], pred: pred[]) -> f32[4096] {
  %a = f32[4096]{0} parameter(1)
  %p = pred[] parameter(0)
  %async-start = ((pred[], f32[4096]{0}), f32[4096]{0}, u32[]) call-start(pred[] %p, f32[4096]{0} %a), to_apply=%called_computation
  ROOT %async-done = f32[4096]{0} call-done(%async-start)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* a = FindInstruction(module_.get(), "a");
  const HloInstruction* p = FindInstruction(module_.get(), "p");
  const HloInstruction* param_0_t = FindInstruction(module_.get(), "param_0_t");
  EXPECT_THAT(HloValuesAt(param_0_t),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
  const HloInstruction* param_0_f = FindInstruction(module_.get(), "param_0_f");
  EXPECT_THAT(HloValuesAt(param_0_f),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
  const HloInstruction* param_0 = FindInstruction(module_.get(), "param_0");
  EXPECT_THAT(HloValuesAt(param_0),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(p)));
  const HloInstruction* conditional =
      FindInstruction(module_.get(), "conditional");
  if (ssa_form) {
    EXPECT_EQ(HloValuesAt(conditional).size(), 1);
    EXPECT_TRUE(HloValuesAt(conditional)[0]->is_phi());
  } else {
    EXPECT_EQ(HloValuesAt(conditional).size(), 2);
  }

  for (std::string async_name : {"async-start", "async-done"}) {
    const HloInstruction* async_op = FindInstruction(module_.get(), async_name);
    const HloComputation* called_computation =
        async_op->async_wrapped_instruction()->called_computations()[0];
    const HloInstruction* parameter0 =
        called_computation->parameter_instruction(0);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(parameter0));
    EXPECT_THAT(HloValuesAt(parameter0),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(p)));
    const HloInstruction* parameter1 =
        called_computation->parameter_instruction(1);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(parameter1));
    EXPECT_THAT(HloValuesAt(parameter1),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(a)));
  }
}

TEST_P(HloDataflowAnalysisTest, TupleShapedAsyncOp) {
  std::string hlo_str = R"(
  HloModule module

  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), (f32[2,3], f32[2,3]), u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), (f32[2,3], f32[2,3]), u32[]) custom-call-update(async-start)
    ROOT async-done = (f32[2,3], f32[2,3]) custom-call-done(async-update)
  }
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_done));

  const HloInstruction* p0 = FindInstruction(module_.get(), "p0");
  EXPECT_THAT(HloValuesAt(async_start, {0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(p0)));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, {2}));

  EXPECT_THAT(HloValuesAt(async_update, {0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(p0)));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, {2}));
}

TEST_P(HloDataflowAnalysisTest, SendAndSendDone) {
  // Test that a Send forwards its operand to the output tuple at {0}.
  std::string hlo_str = R"(
HloModule SendAndSendDone

ENTRY main {
  param0 = f32[] parameter(0)
  tok0 = token[] after-all()
  send = (f32[], u32[], token[]) send(param0, tok0), channel_id=0
  ROOT send-done = token[] send-done(send), channel_id=0
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module_.get(), "param0");
  HloInstruction* send = FindInstruction(module_.get(), "send");
  HloInstruction* send_done = FindInstruction(module_.get(), "send-done");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 6);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(param));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(send, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(send, /*index=*/{0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(send, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(send, /*index=*/{2}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(send_done));
  EXPECT_THAT(HloValuesAt(send, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param)));
}

TEST_P(HloDataflowAnalysisTest, SetDimensionSizeCreatesValue) {
  std::string hlo_str = R"(
HloModule SetDimensionSizeCreatesValue

ENTRY main {
  param = f32[42] parameter(0)
  size = s32[] constant(3)
  ROOT sds = f32[42] set-dimension-size(param, size), dimensions={0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* sds = FindInstruction(module_.get(), "sds");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  {
    const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);
    EXPECT_EQ(analysis.values().size(), 3);

    EXPECT_TRUE(analysis.ValueIsDefinedAt(param));
    EXPECT_TRUE(analysis.ValueIsDefinedAt(sds));
    EXPECT_TRUE(analysis.GetValueDefinedAt(sds).live_out_of_module());
  }
}

TEST_P(HloDataflowAnalysisTest, RecvAndRecvDone) {
  // Test that a RecvDone forwards its operand tuple element at {0} to element
  // {0} of the output.
  std::string hlo_str = R"(
HloModule RecvAndRecvDone

ENTRY main {
  tok0 = token[] after-all()
  recv = (f32[], u32[], token[]) recv(tok0), channel_id=0
  ROOT recv-done = (f32[], token[]) recv-done(recv), channel_id=0
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* recv = FindInstruction(module_.get(), "recv");
  HloInstruction* recv_done = FindInstruction(module_.get(), "recv-done");
  SCOPED_TRACE(module_->ToString());

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  EXPECT_EQ(analysis.values().size(), 7);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv, /*index=*/{}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv, /*index=*/{0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv, /*index=*/{2}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv_done, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(recv_done, /*index=*/{0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(recv_done, /*index=*/{1}));
  EXPECT_THAT(HloValuesAt(recv_done, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(recv, {0})));
  EXPECT_TRUE(
      analysis.GetValueDefinedAt(recv, /*index=*/{0}).live_out_of_module());
}

TEST_P(HloDataflowAnalysisTest, ElementwiseChainInterference) {
  // A simple chain of elementwise operations. No values should interfere.
  //
  // param --> negate -> exp -> log
  //
  std::string hlo_str = R"(
HloModule ElementwiseChainInterference

ENTRY main {
  param = f32[42] parameter(0)
  negate = f32[42] negate(param)
  exp = f32[42] exponential(negate)
  ROOT log = f32[42] log(exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* log = FindInstruction(module_.get(), "log");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  DependencyHloOrdering ordering(module_.get());

  // No values should interfere.
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, log));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, negate, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, negate, log));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, log));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, log, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, log, exp));

  // Values should interfere with itself.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, exp, exp));
}

TEST_P(HloDataflowAnalysisTest, MultipleEntryParameters_Sequential) {
  // Two entry params, which interfere with each other.
  //
  // param0 --> negate ---------------\
  //                param1 --> exp --> add
  std::string hlo_str = R"(
HloModule MultipleEntryParameters_Sequential

ENTRY main {
  param0 = f32[42] parameter(0)
  param1 = f32[42] parameter(1)
  negate = f32[42] negate(param0)
  exp = f32[42] exponential(param1)
  ROOT add = f32[42] add(negate, exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloComputation* entry = module_->entry_computation();
  HloInstruction* param0 = FindInstruction(module_.get(), "param0");
  HloInstruction* param1 = FindInstruction(module_.get(), "param1");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  HloSchedule schedule(module_.get());
  schedule.set_sequence(entry, {param0, negate, param1, exp, add});
  TF_ASSERT_OK(schedule.Verify());
  SequentialHloOrdering ordering(schedule);

  // Entry parameters interfere as if they are defined simultaneously at
  // the very beginning.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, param0, param1));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param0, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param0, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param0, add));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, param1, param0));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, param1, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param1, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param1, add));

  // Negate and exp still interfere.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, negate, exp));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, exp, negate));

  // But {negate, add} and {exp, add} don't interfere.
  EXPECT_FALSE(InstructionsMayInterfere(ordering, negate, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, exp));
}

TEST_P(HloDataflowAnalysisTest, WhileParameters_Sequential) {
  // Similar to MultipleEntryParameters_Sequential, but the parameter is of
  // while body computation. Body computation in the sequential order:
  //
  //  %constant = Constant(...)
  //  %exp = Exp(%constant)
  //  %param = Param(0)
  //  %add = Add(%param, %exp)  ;; Root of body
  //  %dead_constant = Constant(...)
  //  %dead_negate = Negate(%dead_constant)
  //
  // %constant and its only use %exp are ordered before 'param'. However, the
  // %constant and %param values still interfere because the parameter is
  // considered live into the while body.
  //
  // Similarly, %dead_constant and %dead_negate are ordered after the root of
  // the body computation %add. However, %add is liveout of the computation so
  // %dead_constant and %add interfere.
  std::string hlo_str = R"(
HloModule WhileParameters_Sequential

%condition (cond_param: f32[]) -> pred[] {
  cond_param = f32[] parameter(0)
  ROOT cond_constant = pred[] constant(false)
}

%body (body_param: f32[]) -> f32[] {
  constant = f32[] constant(1.0)
  exp = f32[] exponential(constant)
  body_param = f32[] parameter(0)
  ROOT add = f32[] add(exp, body_param)
  dead_constant = f32[] constant(1.0)
  dead_negate = f32[] negate(dead_constant)
}

ENTRY main {
  param = f32[] parameter(0)
  ROOT while = f32[] while(param), condition=%condition, body=%body
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloComputation* entry = module_->entry_computation();
  HloComputation* condition = FindComputation(module_.get(), "condition");
  HloComputation* body = FindComputation(module_.get(), "body");

  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* xla_while = FindInstruction(module_.get(), "while");
  HloInstruction* cond_param = FindInstruction(module_.get(), "cond_param");
  HloInstruction* cond_constant =
      FindInstruction(module_.get(), "cond_constant");
  HloInstruction* body_param = FindInstruction(module_.get(), "body_param");
  HloInstruction* constant = FindInstruction(module_.get(), "constant");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* dead_constant =
      FindInstruction(module_.get(), "dead_constant");
  HloInstruction* dead_negate = FindInstruction(module_.get(), "dead_negate");
  SCOPED_TRACE(module_->ToString());
  bool ssa_form = GetParam();
  RunAnalysis(ssa_form, /*bitcast_defines_value=*/false,
              /*run_dce=*/false);

  HloSchedule schedule(module_.get());
  schedule.set_sequence(entry, {param, xla_while});
  schedule.set_sequence(condition, {cond_param, cond_constant});
  // Construct the order such that 'constant' and its use 'exp' are before
  // body_param.
  schedule.set_sequence(
      body, {constant, exp, body_param, add, dead_constant, dead_negate});
  TF_ASSERT_OK(schedule.Verify());

  SequentialHloOrdering ordering(schedule);

  // 'add' is live out of the body and will interfere with an later instructions
  // such as 'dead_constant' and 'dead_negate'.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, add, dead_constant));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, add, dead_negate));

  // The remaining checks test phi values defined by body and condition
  // parameters which only occur in the SSA form of the analysis.
  if (ssa_form) {
    // Though the ordering suggests 'constant' and 'param' should not interfere,
    // 'param' is live in and thus interferes with any earlier instruction of
    // the computation in the order (eg 'constant')'
    EXPECT_TRUE(InstructionsMayInterfere(ordering, body_param, constant));
    EXPECT_TRUE(InstructionsMayInterfere(ordering, body_param, exp));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, body_param, add));

    // The following values end up in the same buffer:
    //  (1) the init value: 'param'
    //  (2) the body parameter: 'body_param'
    //  (3) the condition parameter: 'cond_param'
    //  (4) the root value of the while body: 'add'
    //  (5) the while value: 'xla_while'
    // None should interfere.
    EXPECT_FALSE(InstructionsMayInterfere(ordering, param, body_param));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, param, cond_param));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, param, add));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, param, xla_while));

    EXPECT_FALSE(InstructionsMayInterfere(ordering, body_param, cond_param));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, body_param, add));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, body_param, xla_while));

    EXPECT_FALSE(InstructionsMayInterfere(ordering, cond_param, add));
    EXPECT_FALSE(InstructionsMayInterfere(ordering, cond_param, xla_while));

    EXPECT_FALSE(InstructionsMayInterfere(ordering, add, xla_while));
  }
}

TEST_P(HloDataflowAnalysisTest, NonElementwiseOperand) {
  // A chain of operations with two elementwise and one non-elementwise. The
  // elementwise op should not interfere with its operand, while the
  // non-elementwise op should interfere. Entry params always interfere.
  //
  // param --> exp -> negate -> reverse
  //
  std::string hlo_str = R"(
HloModule NonElementwiseOperand

ENTRY main {
  param = f32[42] parameter(0)
  exp = f32[42] exponential(param)
  negate = f32[42] negate(exp)
  ROOT reverse = f32[42] reverse(negate), dimensions={0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* reverse = FindInstruction(module_.get(), "reverse");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  DependencyHloOrdering ordering(module_.get());

  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, reverse));

  // Negate is elementwise, so doesn't interfere with its operand.
  // Reverse is non-elementwise, so does interfere with its operand.
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, negate));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, negate, reverse));
}

TEST_P(HloDataflowAnalysisTest, OverlappedValues) {
  // Verify simultaneously live values interfere (exp and negate).
  //
  // param --> negate -> add
  //     \---> exp -----/
  //
  std::string hlo_str = R"(
HloModule OverlappedValues

ENTRY main {
  param = f32[42] parameter(0)
  negate = f32[42] negate(param)
  exp = f32[42] exponential(param)
  ROOT add = f32[42] add(negate, exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  DependencyHloOrdering ordering(module_.get());

  EXPECT_TRUE(InstructionsMayInterfere(ordering, param, negate));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, param, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, add));

  // Negate and exp interfere with each other, but not with add.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, negate, exp));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, exp, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, negate, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, exp));
}

TEST_P(HloDataflowAnalysisTest, OverlappedValuesSequentialOrder) {
  // Identical to the test OverlappedValue but using a sequential ordering of
  // HLO instructions.
  //
  // param --> negate -> add
  //     \---> exp -----/
  //
  // Sequential order:
  //  param, negate, exp, add
  //
  // Liveness is identical to the DependencyHloOrdering.
  std::string hlo_str = R"(
HloModule OverlappedValuesSequentialOrder

ENTRY main {
  param = f32[42] parameter(0)
  negate = f32[42] negate(param)
  exp = f32[42] exponential(param)
  ROOT add = f32[42] add(negate, exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloComputation* entry = module_->entry_computation();
  HloInstruction* param = FindInstruction(module_.get(), "param");
  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  HloSchedule schedule(module_.get());
  schedule.set_sequence(entry, {param, negate, exp, add});
  TF_ASSERT_OK(schedule.Verify());
  SequentialHloOrdering ordering(schedule);

  EXPECT_TRUE(InstructionsMayInterfere(ordering, param, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, exp));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, param, add));

  // Negate and exp interfere with each other, but not with add.
  EXPECT_TRUE(InstructionsMayInterfere(ordering, negate, exp));
  EXPECT_TRUE(InstructionsMayInterfere(ordering, exp, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, negate, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, negate));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, add));
  EXPECT_FALSE(InstructionsMayInterfere(ordering, add, exp));
}

TEST_P(HloDataflowAnalysisTest, EmbeddedComputationInterference) {
  // Test MayInterfere() for embedded computation, specifically the interference
  // of values in different computations.
  //
  // embedded_computation:
  //   %embedded_param = Param(0)
  //   %embedded_log = Log(%embedded_param)
  //
  // entry computation:
  //   %param = Param(0)
  //   %negate = Negate(%param)
  //   %exp = Negate(%exp)
  //   %call = Call(embedded_computation, {%exp})
  //   %add = Add(%negate, %call)
  //
  // Note %negate is live across the call and should interfere with all values
  // in the embedded computation.
  std::string hlo_str = R"(
HloModule EmbeddedComputationInterference

embedded_computation {
  embedded_param = f32[42] parameter(0)
  ROOT embedded_log = f32[42] log(embedded_param)
}

ENTRY main {
  param = f32[42] parameter(0)
  negate = f32[42] negate(param)
  exp = f32[42] exponential(param)
  call = f32[42] call(exp), to_apply=embedded_computation
  ROOT add = f32[42] add(negate, call)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* negate = FindInstruction(module_.get(), "negate");
  HloInstruction* exp = FindInstruction(module_.get(), "exp");
  HloInstruction* embedded_log = FindInstruction(module_.get(), "embedded_log");
  SCOPED_TRACE(module_->ToString());
  RunAnalysis(GetParam());

  DependencyHloOrdering ordering(module_.get());

  // Exp only use is the call so it should not interfere with values inside
  // the embedded computation.
  EXPECT_FALSE(InstructionsMayInterfere(ordering, exp, embedded_log));

  // Negate is live across the call and should interfere with values in the
  // embedded computation
  EXPECT_TRUE(InstructionsMayInterfere(ordering, negate, embedded_log));
}

TEST_P(HloDataflowAnalysisTest, GetFlattenedValueSet) {
  const char* hlo_text = R"(
HloModule test_aliasing_module

ENTRY root {
  param = s32[1000] parameter(0)
  p0 = s32[1000] copy(param)
  p1 = s32[1000] copy(param)
  ROOT t = (s32[1000], s32[1000]) tuple(p0, p1)
  })";
  TF_ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_text));
  auto entry = module_->entry_computation();
  entry->GetInstructionWithName("t");
  auto& dataflow_analysis = RunAnalysis(GetParam());
  auto set = dataflow_analysis.GetFlattenedValueSet(
      entry->GetInstructionWithName("t"));
  EXPECT_EQ(set.values().size(), 3);
}

TEST_P(HloDataflowAnalysisTest, ConditionalWithIdentity) {
  // Test conditional with identity computations in both true and false cases.
  //
  // true_computation(F32[] %true_param):
  //   return %true_param
  //
  // false_computation(F32[] %false_param):
  //   return %false_param
  //
  // entry:
  //   %pred = Constant(true)
  //   %constant1 = Constant(56.0)
  //   %constant2 = Constant(12.0)
  //   return Conditional(%pred, %constant1, true_computation,
  //                      %constant2, false_computation)

  std::string hlo_str = R"(
HloModule ConditionalWithIdentity

true_computation {
  ROOT true_param = f32[] parameter(0)
}

false_computation {
  ROOT false_param = f32[] parameter(0)
}

ENTRY main {
  my_pred = pred[] constant(true)
  constant1 = f32[] constant(56)
  constant2 = f32[] constant(12)
  ROOT conditional = f32[] conditional(my_pred, constant1, constant2), true_computation=true_computation, false_computation=false_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* pred = FindInstruction(module_.get(), "my_pred");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  HloInstruction* conditional = FindInstruction(module_.get(), "conditional");
  HloInstruction* true_param = FindInstruction(module_.get(), "true_param");
  HloInstruction* false_param = FindInstruction(module_.get(), "false_param");
  SCOPED_TRACE(module_->ToString());

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  EXPECT_TRUE(analysis.ValueIsDefinedAt(pred));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2));

  EXPECT_FALSE(analysis.ValueIsDefinedAt(true_param));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(false_param));

  EXPECT_EQ(analysis.GetUniqueValueAt(true_param),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(false_param),
            analysis.GetValueDefinedAt(constant2));

  EXPECT_THAT(analysis.GetValueDefinedAt(pred).GetUses(),
              ElementsAre(HloUse{conditional, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant1).GetUses(),
              ElementsAre(HloUse{conditional, 1, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant2).GetUses(),
              ElementsAre(HloUse{conditional, 2, {}}));

  bool ssa_form = GetParam();
  if (ssa_form) {
    EXPECT_EQ(analysis.values().size(), 4);
    EXPECT_TRUE(analysis.ValueIsDefinedAt(conditional));
  } else {
    EXPECT_EQ(analysis.values().size(), 3);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(conditional));
    EXPECT_THAT(HloValuesAt(conditional),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(constant1),
                                     &analysis.GetValueDefinedAt(constant2)));
  }
}

TEST_P(HloDataflowAnalysisTest, ConditionalTakingTupleOperand) {
  // Test conditional with true and false computations taking a tuple operand.
  //
  // true_computation((F32[], F32[]) %true_param):
  //   %true_x = GetTupleElement(%true_param, 0)
  //   %true_y = GetTupleElement(%true_param, 1)
  //   return Add(%true_x, %true_y)
  //
  // false_computation((F32[], F32[]) %false_param):
  //   %false_x = GetTupleElement(%false_param, 0)
  //   %false_y = GetTupleElement(%false_param, 1)
  //   return Subtract(%false_x, %false_y)
  //
  // entry:
  //   %pred = Constant(true)
  //   %constant1 = Constant(56.0)
  //   %constant2 = Constant(12.0)
  //   %tuple_operand = Tuple(%constant1, %constant2)
  //   return Conditional(%pred, %tuple_operand, true_computation,
  //                      %tuple_operand, false_computation)

  std::string hlo_str = R"(
HloModule ConditionalTakingTupleOperand

true_computation {
  true_param = (f32[], f32[]) parameter(0)
  true_x = f32[] get-tuple-element(true_param), index=0
  true_y = f32[] get-tuple-element(true_param), index=1
  ROOT add = f32[] add(true_x, true_y)
}

false_computation {
  false_param = (f32[], f32[]) parameter(0)
  false_x = f32[] get-tuple-element(false_param), index=0
  false_y = f32[] get-tuple-element(false_param), index=1
  ROOT sub = f32[] subtract(false_x, false_y)
}

ENTRY main {
  my_pred = pred[] constant(true)
  constant1 = f32[] constant(56)
  constant2 = f32[] constant(12)
  tuple_operand = (f32[], f32[]) tuple(constant1, constant2)
  ROOT conditional = f32[] conditional(my_pred, tuple_operand, tuple_operand), true_computation=true_computation, false_computation=false_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* pred = FindInstruction(module_.get(), "my_pred");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  HloInstruction* tuple_operand =
      FindInstruction(module_.get(), "tuple_operand");
  HloInstruction* conditional = FindInstruction(module_.get(), "conditional");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* sub = FindInstruction(module_.get(), "sub");
  HloInstruction* true_param = FindInstruction(module_.get(), "true_param");
  HloInstruction* false_param = FindInstruction(module_.get(), "false_param");
  HloInstruction* true_x = FindInstruction(module_.get(), "true_x");
  HloInstruction* true_y = FindInstruction(module_.get(), "true_y");
  HloInstruction* false_x = FindInstruction(module_.get(), "false_x");
  HloInstruction* false_y = FindInstruction(module_.get(), "false_y");
  SCOPED_TRACE(module_->ToString());

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  EXPECT_TRUE(analysis.ValueIsDefinedAt(pred));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple_operand));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(add));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(sub));

  EXPECT_FALSE(analysis.ValueIsDefinedAt(true_param));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(false_param));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(true_x));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(true_y));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(false_x));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(false_y));

  EXPECT_EQ(analysis.GetUniqueValueAt(true_param),
            analysis.GetValueDefinedAt(tuple_operand));
  EXPECT_EQ(analysis.GetUniqueValueAt(false_param),
            analysis.GetValueDefinedAt(tuple_operand));
  EXPECT_EQ(analysis.GetUniqueValueAt(true_x),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(true_y),
            analysis.GetValueDefinedAt(constant2));
  EXPECT_EQ(analysis.GetUniqueValueAt(false_x),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(false_y),
            analysis.GetValueDefinedAt(constant2));

  EXPECT_THAT(analysis.GetValueDefinedAt(pred).GetUses(),
              ElementsAre(HloUse{conditional, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant1).GetUses(),
              UnorderedElementsAre(HloUse{conditional, 1, {0}},
                                   HloUse{conditional, 2, {0}},
                                   HloUse{add, 0, {}}, HloUse{sub, 0, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(constant2).GetUses(),
              UnorderedElementsAre(HloUse{conditional, 1, {1}},
                                   HloUse{conditional, 2, {1}},
                                   HloUse{add, 1, {}}, HloUse{sub, 1, {}}));
  EXPECT_THAT(analysis.GetValueDefinedAt(tuple_operand).GetUses(),
              UnorderedElementsAre(
                  HloUse{conditional, 1, {}}, HloUse{conditional, 2, {}},
                  HloUse{true_x, 0, {}}, HloUse{true_y, 0, {}},
                  HloUse{false_x, 0, {}}, HloUse{false_y, 0, {}}));

  bool ssa_form = GetParam();
  if (ssa_form) {
    EXPECT_EQ(analysis.values().size(), 7);
    EXPECT_TRUE(analysis.ValueIsDefinedAt(conditional));
  } else {
    EXPECT_EQ(analysis.values().size(), 6);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(conditional));
    EXPECT_THAT(HloValuesAt(conditional),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(add),
                                     &analysis.GetValueDefinedAt(sub)));
  }
}

TEST_P(HloDataflowAnalysisTest, NestedConditionals) {
  // computation1(F32[] %param1):
  //   %ceil = Ceil(%param1)
  //   return %ceil
  //
  // computation2(F32[] %param2):
  //   %floor = Floor(%param2)
  //   return %floor
  //
  // computation3(F32[] %param3):
  //   %negate = Negate(%param3)
  //   return %negate
  //
  // inner_conditional((PRED, F32[], F32[]) %param_cond):
  //   %pred_cond = GetTupleElement(%param_cond, 0)
  //   %true_operand_cond = GetTupleElement(%param_cond, 1)
  //   %false_operand_cond = GetTupleElement(%param_cond, 2)
  //   return Conditional(%pred_cond, %true_operand_cond, computation1,
  //                      %false_operand_cond, computation2)
  //
  // entry:
  //   %pred1 = Constant(true)
  //   %pred2 = Constant(false)
  //   %constant1 = Constant(1.1);
  //   %constant2 = Constant(2.2);
  //   %constant3 = Constant(3.3);
  //   return Conditional(%pred1, (%pred2, %constant1, %constant2),
  //                      inner_conditional, %constant3, computation3)

  std::string hlo_str = R"(
HloModule NestedConditionals

computation1 {
  comp1_param = f32[] parameter(0)
  ROOT comp1_ceil = f32[] ceil(comp1_param)
}

computation2 {
  comp2_param = f32[] parameter(0)
  ROOT comp2_floor = f32[] floor(comp2_param)
}

computation3 {
  comp3_param = f32[] parameter(0)
  ROOT comp3_negate = f32[] negate(comp3_param)
}

inner_conditional {
  param_cond = (pred[], f32[], f32[]) parameter(0)
  pred_cond = pred[] get-tuple-element(param_cond), index=0
  true_operand_cond = f32[] get-tuple-element(param_cond), index=1
  false_operand_cond = f32[] get-tuple-element(param_cond), index=2
  ROOT inner_conditional = f32[] conditional(pred_cond, true_operand_cond, false_operand_cond), true_computation=computation1, false_computation=computation2
}

ENTRY main {
  pred1 = pred[] constant(true)
  pred2 = pred[] constant(false)
  constant1 = f32[] constant(1.1)
  constant2 = f32[] constant(2.2)
  constant3 = f32[] constant(3.3)
  tuple_operand = (pred[], f32[], f32[]) tuple(pred2, constant1, constant2)
  ROOT conditional = f32[] conditional(pred1, tuple_operand, constant3), true_computation=inner_conditional, false_computation=computation3
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  HloInstruction* pred1 = FindInstruction(module_.get(), "pred1");
  HloInstruction* pred2 = FindInstruction(module_.get(), "pred2");
  HloInstruction* constant1 = FindInstruction(module_.get(), "constant1");
  HloInstruction* constant2 = FindInstruction(module_.get(), "constant2");
  HloInstruction* constant3 = FindInstruction(module_.get(), "constant3");
  HloInstruction* tuple_operand =
      FindInstruction(module_.get(), "tuple_operand");
  HloInstruction* comp1_ceil = FindInstruction(module_.get(), "comp1_ceil");
  HloInstruction* comp2_floor = FindInstruction(module_.get(), "comp2_floor");
  HloInstruction* comp3_negate = FindInstruction(module_.get(), "comp3_negate");
  HloInstruction* comp1_param = FindInstruction(module_.get(), "comp1_param");
  HloInstruction* comp2_param = FindInstruction(module_.get(), "comp2_param");
  HloInstruction* comp3_param = FindInstruction(module_.get(), "comp3_param");
  HloInstruction* param_cond = FindInstruction(module_.get(), "param_cond");
  HloInstruction* pred_cond = FindInstruction(module_.get(), "pred_cond");
  HloInstruction* true_operand_cond =
      FindInstruction(module_.get(), "true_operand_cond");
  HloInstruction* false_operand_cond =
      FindInstruction(module_.get(), "false_operand_cond");
  HloInstruction* conditional = FindInstruction(module_.get(), "conditional");
  HloInstruction* inner_conditional =
      FindInstruction(module_.get(), "inner_conditional");

  SCOPED_TRACE(module_->ToString());

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  EXPECT_TRUE(analysis.ValueIsDefinedAt(pred1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(pred2));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant3));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple_operand));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(comp1_ceil));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(comp2_floor));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(comp3_negate));

  HloInstruction* computation1_param = comp1_param;
  HloInstruction* computation2_param = comp2_param;
  HloInstruction* computation3_param = comp3_param;
  EXPECT_FALSE(analysis.ValueIsDefinedAt(computation1_param));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(computation2_param));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(computation3_param));
  EXPECT_EQ(analysis.GetUniqueValueAt(computation1_param),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(computation2_param),
            analysis.GetValueDefinedAt(constant2));
  EXPECT_EQ(analysis.GetUniqueValueAt(computation3_param),
            analysis.GetValueDefinedAt(constant3));

  EXPECT_FALSE(analysis.ValueIsDefinedAt(param_cond));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(pred_cond));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(true_operand_cond));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(false_operand_cond));
  EXPECT_EQ(analysis.GetUniqueValueAt(param_cond),
            analysis.GetValueDefinedAt(tuple_operand));
  EXPECT_EQ(analysis.GetUniqueValueAt(pred_cond),
            analysis.GetValueDefinedAt(pred2));
  EXPECT_EQ(analysis.GetUniqueValueAt(true_operand_cond),
            analysis.GetValueDefinedAt(constant1));
  EXPECT_EQ(analysis.GetUniqueValueAt(false_operand_cond),
            analysis.GetValueDefinedAt(constant2));

  bool ssa_form = GetParam();
  if (ssa_form) {
    EXPECT_EQ(analysis.values().size(), 11);
    EXPECT_TRUE(analysis.ValueIsDefinedAt(inner_conditional));
    EXPECT_TRUE(analysis.ValueIsDefinedAt(conditional));
  } else {
    EXPECT_EQ(analysis.values().size(), 9);
    EXPECT_FALSE(analysis.ValueIsDefinedAt(inner_conditional));
    EXPECT_FALSE(analysis.ValueIsDefinedAt(conditional));
    EXPECT_THAT(HloValuesAt(inner_conditional),
                UnorderedElementsAre(&analysis.GetValueDefinedAt(comp1_ceil),
                                     &analysis.GetValueDefinedAt(comp2_floor)));
    EXPECT_THAT(
        HloValuesAt(conditional),
        UnorderedElementsAre(&analysis.GetValueDefinedAt(comp1_ceil),
                             &analysis.GetValueDefinedAt(comp2_floor),
                             &analysis.GetValueDefinedAt(comp3_negate)));
  }
}

TEST_P(HloDataflowAnalysisTest, AddDependency) {
  std::string module_string = R"(
HloModule AddDependency
ENTRY %AddDependency (p: f32[3]) -> f32[3] {
  %p = f32[3] parameter(0)
  %token0 = token[] after-all()
  ROOT %add_dep = f32[3] add-dependency(f32[3] %p, token[] %token0)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(module_string, GetModuleConfigForTest()));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis,
                          HloDataflowAnalysis::Run(*module));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAddDependency);

  // The after-all and parameter should define a value. Add-dependency should
  // not.
  EXPECT_EQ(analysis->values().size(), 2);
  EXPECT_FALSE(analysis->ValueIsDefinedAt(root));
}

TEST_F(HloDataflowAnalysisTest, AllReduceStartAndDone) {
  const char* hlo_text = R"(
    HloModule test
    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY entry {
      p0 = f32[2] parameter(0)
      start = f32[2] all-reduce-start(p0), to_apply=add
      ROOT done = f32[2] all-reduce-done(start)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis,
                          HloDataflowAnalysis::Run(*module));

  HloInstruction* done = module->entry_computation()->root_instruction();
  HloInstruction* start = done->mutable_operand(0);
  HloInstruction* param0 = start->mutable_operand(0);

  EXPECT_TRUE(analysis->ValueIsDefinedAt(start, /*index=*/{}));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(done));

  EXPECT_THAT(analysis->GetValueDefinedAt(param0).GetUses(),
              UnorderedElementsAre(HloUse{start, 0, {}}));
  EXPECT_THAT(analysis->GetValueDefinedAt(start).GetUses(),
              UnorderedElementsAre(HloUse{done, 0, {}}));
}

TEST_F(HloDataflowAnalysisTest, AllReduceStartAndDoneTwoOperands) {
  const char* hlo_text = R"(
    HloModule test
    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY entry {
      p0 = f32[2] parameter(0)
      p1 = f32[2] parameter(1)
      start = (f32[2], f32[2]) all-reduce-start(p0, p1), to_apply=add
      ROOT done = (f32[2], f32[2]) all-reduce-done(start)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis,
                          HloDataflowAnalysis::Run(*module));

  HloInstruction* done = module->entry_computation()->root_instruction();
  HloInstruction* start = done->mutable_operand(0);
  HloInstruction* param0 = start->mutable_operand(0);
  HloInstruction* param1 = start->mutable_operand(1);

  EXPECT_TRUE(analysis->ValueIsDefinedAt(start, /*index=*/{}));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(start, /*index=*/{0}));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(start, /*index=*/{1}));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(done));

  EXPECT_THAT(analysis->GetValueDefinedAt(param0).GetUses(),
              UnorderedElementsAre(HloUse{start, 0, {}}));
  EXPECT_THAT(analysis->GetValueDefinedAt(param1).GetUses(),
              UnorderedElementsAre(HloUse{start, 1, {}}));
  EXPECT_THAT(analysis->GetValueDefinedAt(start, {}).GetUses(),
              UnorderedElementsAre(HloUse{done, 0, {}}));
}

TEST_F(HloDataflowAnalysisTest, CombinedCollectivePermuteStartAndDone) {
  const char* hlo_text = R"(
    HloModule test
    ENTRY entry {
      p0 = f32[2] parameter(0)
      p1 = f32[2] parameter(1)
      start = ((f32[2], f32[2]), (f32[2], f32[2])) collective-permute-start(p0, p1), source_target_pairs={{0,1},{1,0}}
      ROOT done = (f32[2], f32[2]) collective-permute-done(start)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_text));
  const HloDataflowAnalysis& analysis = RunAnalysis(/*ssa_form=*/false);
  absl::Status status = analysis.Verify();
  EXPECT_TRUE(status.ok()) << status;

  HloInstruction* done = module_->entry_computation()->root_instruction();
  HloInstruction* start = done->mutable_operand(0);
  HloInstruction* param0 = start->mutable_operand(0);
  HloInstruction* param1 = start->mutable_operand(1);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1, 0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1, 1}));

  EXPECT_TRUE(analysis.ValueIsDefinedAt(done, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(done, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(done, /*index=*/{1}));

  EXPECT_THAT(
      analysis.GetValueDefinedAt(param0).GetUses(),
      UnorderedElementsAre(HloUse{start, 0, {}}, HloUse{done, 0, {0, 0}}));
  EXPECT_THAT(
      analysis.GetValueDefinedAt(param1).GetUses(),
      UnorderedElementsAre(HloUse{start, 1, {}}, HloUse{done, 0, {0, 1}}));

  EXPECT_THAT(HloValuesAt(start, /*index=*/{0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param0, {})));
  EXPECT_THAT(HloValuesAt(start, /*index=*/{0, 1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param1, {})));
  EXPECT_THAT(HloValuesAt(done, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(start, {1, 0})));
  EXPECT_THAT(HloValuesAt(done, /*index=*/{1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(start, {1, 1})));
}

TEST_F(HloDataflowAnalysisTest, AllGatherStartAndDoneWithTuple) {
  const char* hlo_text = R"(
    HloModule test
    ENTRY entry {
      p0 = f32[2] parameter(0)
      p1 = bf16[2] parameter(1)
      start = ((f32[2], bf16[2]), (f32[4], bf16[4])) all-gather-start(p0, p1), dimensions={0}
      ROOT done = (f32[4], bf16[4]) all-gather-done(start)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_text));
  const HloDataflowAnalysis& analysis = RunAnalysis(/*ssa_form=*/false);
  absl::Status status = analysis.Verify();
  EXPECT_TRUE(status.ok()) << status;

  HloInstruction* done = module_->entry_computation()->root_instruction();
  HloInstruction* start = done->mutable_operand(0);
  HloInstruction* param0 = start->mutable_operand(0);
  HloInstruction* param1 = start->mutable_operand(1);

  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(start, /*index=*/{0, 0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(start, /*index=*/{0, 1}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1, 0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(start, /*index=*/{1, 1}));

  EXPECT_TRUE(analysis.ValueIsDefinedAt(done, /*index=*/{}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(done, /*index=*/{0}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(done, /*index=*/{1}));

  EXPECT_THAT(
      analysis.GetValueDefinedAt(param0).GetUses(),
      UnorderedElementsAre(HloUse{start, 0, {}}, HloUse{done, 0, {0, 0}}));
  EXPECT_THAT(
      analysis.GetValueDefinedAt(param1).GetUses(),
      UnorderedElementsAre(HloUse{start, 1, {}}, HloUse{done, 0, {0, 1}}));

  EXPECT_THAT(HloValuesAt(start, /*index=*/{0, 0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param0, {})));
  EXPECT_THAT(HloValuesAt(start, /*index=*/{0, 1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(param1, {})));
  EXPECT_THAT(HloValuesAt(done, /*index=*/{0}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(start, {1, 0})));
  EXPECT_THAT(HloValuesAt(done, /*index=*/{1}),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(start, {1, 1})));
}

TEST_F(HloDataflowAnalysisTest, OptimizePhiInNonSingletonValueSets) {
  // We have an identity while loop (i.e. just passes its parameter through),
  // that creates a phi value.
  // We then call a subcomputation with the while value and a constant.
  // The subcomputation therefore has a ValueSet with {phi, constant}.
  // The phi value should be optimized to the while's input (a constant).
  // The parameter ValueSet should then contain {constant1, constant2}.
  // Note that if when optimizing phi values, we skip non-singleton ValueSets,
  // then the phi value won't be optimized, and we'll try to return a dangling
  // pointer to the phi value.
  const char* kModule = R"(
    HloModule OptimizePhiInNonSingletonValueSets

    subcomp {
      sub_param = f32[] parameter(0)
      ROOT negate = f32[] negate(sub_param)
    }

    body {
      ROOT body_param = f32[] parameter(0)
    }

    condition {
      cond_param = f32[] parameter(0)
      ROOT cond_root = pred[] constant(false)
    }

    ENTRY entry {
      constant1 = f32[] constant(1.0)
      constant2 = f32[] constant(2.0)
      while = f32[] while(constant1), condition=condition, body=body
      call1 = f32[] call(while), to_apply=subcomp
      call2 = f32[] call(constant2), to_apply=subcomp
      ROOT tuple = (f32[], f32[]) tuple(call1, call2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModule));

  // We must not run FlattenCallGraph, otherwise the calls are inlined/cloned
  // and the parameter won't have two values in its ValueSet. So we call
  // HloDataflowAnalysis::Run directly.
  // Note that we can have more complex cases where we still have this situation
  // after FlattenCallGraph, for example, when calling subcomp from ENTRY as
  // above, and also from another computation, like another while body.
  TF_ASSERT_OK_AND_ASSIGN(auto analysis_ptr,
                          HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));
  const HloDataflowAnalysis& analysis = *analysis_ptr;

  const HloInstruction* sub_param = FindInstruction(module.get(), "sub_param");
  const HloInstruction* constant1 = FindInstruction(module.get(), "constant1");
  const HloInstruction* constant2 = FindInstruction(module.get(), "constant2");

  const HloValueSet& param_set = analysis.GetValueSet(sub_param);
  const HloValue& val1 = analysis.GetValueDefinedAt(constant1);
  const HloValue& val2 = analysis.GetValueDefinedAt(constant2);

  EXPECT_THAT(param_set.values(), UnorderedElementsAre(&val1, &val2));
}

TEST_F(HloDataflowAnalysisTest, PhiValueIdsDoNotDependOnAddresses) {
  // Instructions in a computation reached only through a custom call are not
  // visited by CalculatePostOrderSchedule and all get priority 0. The phi
  // value IDs for two while loops in that computation must follow unique_id
  // order rather than pointer address order.
  constexpr absl::string_view kModule = R"hlo(
    HloModule PhiValueIdsDoNotDependOnAddresses

    body_a {
      body_a_param = s32[] parameter(0)
      body_a_one = s32[] constant(1)
      ROOT body_a_root = s32[] add(body_a_param, body_a_one)
    }

    condition_a {
      condition_a_param = s32[] parameter(0)
      ROOT condition_a_root = pred[] constant(false)
    }

    body_b {
      body_b_param = s32[] parameter(0)
      body_b_one = s32[] constant(1)
      ROOT body_b_root = s32[] add(body_b_param, body_b_one)
    }

    condition_b {
      condition_b_param = s32[] parameter(0)
      ROOT condition_b_root = pred[] constant(false)
    }

    embedded {
      embedded_param = s32[] parameter(0)
      ROOT embedded_root = s32[] negate(embedded_param)
    }

    ENTRY entry {
      param = s32[] parameter(0)
      ROOT custom_call = s32[] custom-call(param), custom_call_target="foo", called_computations={embedded}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModule));

  // Add the two while loops programmatically so the instruction at the higher
  // address receives the lower unique_id, forcing address order and unique_id
  // order to disagree.
  HloComputation* embedded = FindComputation(module.get(), "embedded");
  ASSERT_NE(embedded, nullptr);
  HloInstruction* init = embedded->parameter_instruction(0);
  HloComputation* condition_a = FindComputation(module.get(), "condition_a");
  HloComputation* body_a = FindComputation(module.get(), "body_a");
  HloComputation* condition_b = FindComputation(module.get(), "condition_b");
  HloComputation* body_b = FindComputation(module.get(), "body_b");
  ASSERT_NE(condition_a, nullptr);
  ASSERT_NE(body_a, nullptr);
  ASSERT_NE(condition_b, nullptr);
  ASSERT_NE(body_b, nullptr);

  std::unique_ptr<HloInstruction> while_a =
      HloInstruction::CreateWhile(init->shape(), condition_a, body_a, init);
  std::unique_ptr<HloInstruction> while_b =
      HloInstruction::CreateWhile(init->shape(), condition_b, body_b, init);
  if (std::less<HloInstruction*>()(while_a.get(), while_b.get())) {
    std::swap(while_a, while_b);
  }
  HloInstruction* first = embedded->AddInstruction(std::move(while_a));
  HloInstruction* second = embedded->AddInstruction(std::move(while_b));
  embedded->set_root_instruction(
      embedded->AddInstruction(HloInstruction::CreateBinary(
          init->shape(), HloOpcode::kAdd, first, second)));
  ASSERT_LT(first->unique_id(), second->unique_id());
  ASSERT_TRUE(std::less<HloInstruction*>()(second, first));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis,
                       HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));

  ASSERT_TRUE(analysis->ValueIsDefinedAt(first));
  ASSERT_TRUE(analysis->ValueIsDefinedAt(second));
  const HloValue& first_value = analysis->GetValueDefinedAt(first);
  const HloValue& second_value = analysis->GetValueDefinedAt(second);
  EXPECT_TRUE(first_value.is_phi());
  EXPECT_TRUE(second_value.is_phi());
  EXPECT_LT(first_value.id(), second_value.id());
}

// Values flow through a while loop whose state tuple is wider than the operand
// table threshold of the use precomputation and whose while instruction has
// more users than the shared list threshold, so the values nested in the
// while share one list of its users while the copy, the init tuple and the
// pair, with one user each, are scanned directly; the wide body root is
// indexed instead of scanned once per value. Checks that every value gets the
// uses of the one at a time computation and pins the exact uses through
// get-tuple-element, copy and tuple users, computation roots, a narrow user
// with duplicate operands and a wide user with duplicate operands.
TEST_P(HloDataflowAnalysisTest, PrecomputedUsesOfValuesInWideWhileTuple) {
  constexpr int kWidth = 64;
  // Leaves 0 to kWidth - 3 are read by the body, leaf kWidth - 2 is only
  // written, leaf kWidth - 1 is a nested tuple.
  constexpr int kNumGtes = kWidth - 2;
  // Leaves read from the while in the entry computation, so that the while
  // has many users; the custom call consumes them after the while and the
  // copy.
  constexpr int kNumEntryGtes = 24;
  std::vector<std::string> leaf_shapes(kWidth - 1, "f32[]");
  leaf_shapes.push_back("(f32[], f32[])");
  const std::string state_shape =
      absl::StrCat("(", absl::StrJoin(leaf_shapes, ", "), ")");

  std::string hlo_str = absl::StrCat(R"(
HloModule WideWhileTuple

body {
  body_param = )",
                                     state_shape, " parameter(0)\n");
  for (int i = 0; i < kNumGtes; ++i) {
    absl::StrAppend(&hlo_str, "  gte", i,
                    " = f32[] get-tuple-element(body_param), index=", i, "\n");
  }
  std::vector<std::string> root_operands;
  for (int i = 0; i < kNumGtes; ++i) {
    root_operands.push_back(i == 1 ? "add" : absl::StrCat("gte", i));
  }
  root_operands.push_back("add");
  root_operands.push_back("pair");
  absl::StrAppend(&hlo_str, R"(  add = f32[] add(gte1, gte1)
  pair = (f32[], f32[]) tuple(gte4, gte5)
  ROOT body_root = )",
                  state_shape, " tuple(", absl::StrJoin(root_operands, ", "),
                  R"()
}

condition {
  cond_param = )",
                  state_shape, R"( parameter(0)
  ROOT cond_constant = pred[] constant(false)
}

ENTRY main {
)");
  std::vector<std::string> init_operands;
  for (int i = 0; i < kWidth - 1; ++i) {
    absl::StrAppend(&hlo_str, "  c", i, " = f32[] constant(", i, ")\n");
    init_operands.push_back(absl::StrCat("c", i));
  }
  init_operands.push_back("init_pair");
  absl::StrAppend(&hlo_str, R"(  ca = f32[] constant(-1)
  cb = f32[] constant(-2)
  init_pair = (f32[], f32[]) tuple(ca, cb)
  init = )",
                  state_shape, " tuple(", absl::StrJoin(init_operands, ", "),
                  R"()
  while_op = )",
                  state_shape, R"( while(init), condition=condition, body=body
  copy = )",
                  state_shape, " copy(while_op)\n");
  std::vector<std::string> cc_operands = {"while_op", "copy"};
  for (int i = 0; i < kNumEntryGtes; ++i) {
    absl::StrAppend(&hlo_str, "  entry_gte", i,
                    " = f32[] get-tuple-element(while_op), index=", i, "\n");
    cc_operands.push_back(absl::StrCat("entry_gte", i));
  }
  absl::StrAppend(
      &hlo_str, "  cc = f32[] custom-call(", absl::StrJoin(cc_operands, ", "),
      R"(), custom_call_target="Consume", custom_call_has_side_effect=true
  ROOT out = f32[] get-tuple-element(while_op), index=2
}
)");
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));
  HloInstruction* body_param = FindInstruction(module_.get(), "body_param");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* body_root = FindInstruction(module_.get(), "body_root");
  HloInstruction* init = FindInstruction(module_.get(), "init");
  HloInstruction* while_op = FindInstruction(module_.get(), "while_op");
  HloInstruction* copy = FindInstruction(module_.get(), "copy");
  HloInstruction* cc = FindInstruction(module_.get(), "cc");
  HloInstruction* out = FindInstruction(module_.get(), "out");
  std::vector<HloInstruction*> gtes;
  for (int i = 0; i < kNumGtes; ++i) {
    gtes.push_back(FindInstruction(module_.get(), absl::StrCat("gte", i)));
  }
  std::vector<HloInstruction*> entry_gtes;
  for (int i = 0; i < kNumEntryGtes; ++i) {
    entry_gtes.push_back(
        FindInstruction(module_.get(), absl::StrCat("entry_gte", i)));
  }
  auto constant = [&](int i) {
    return FindInstruction(module_.get(), absl::StrCat("c", i));
  };
  auto uses_at = [](const HloValue& value, const HloInstruction* user) {
    std::vector<HloUse> uses;
    for (const HloUse& use : value.GetUses()) {
      if (use.instruction == user) {
        uses.push_back(use);
      }
    }
    return uses;
  };
  // The custom call reads the while at operand 0, the copy at operand 1 and
  // entry_gte<i> at operand 2 + i.
  auto cc_leaf_operand = [](int i) { return 2 + i; };

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& lazy_analysis = RunAnalysis(ssa_form);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis_ptr,
      HloDataflowAnalysis::Run(
          *module_, ssa_form, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/[](const HloValue&) { return true; }));
  const HloDataflowAnalysis& analysis = *analysis_ptr;

  // Both analyses ran on the same module, so their values match by id. Run
  // populated every value, so ToString prints the uses without computing them.
  ASSERT_EQ(analysis.values().size(), lazy_analysis.values().size());
  for (const HloValue* value : analysis.values()) {
    SCOPED_TRACE(value->ToString());
    EXPECT_THAT(value->ToString(), HasSubstr(" uses:\n"));
    EXPECT_THAT(
        value->GetUses(),
        ElementsAreArray(lazy_analysis.GetValue(value->id()).GetUses()));
  }

  // Leaf 0 passes through the loop untouched. Its nested positions in the
  // init tuple, the while, the parameters and the copy see only the while and
  // the custom call; the body root is a use because it is a root; the entry
  // get-tuple-element hands it to the custom call at the top level.
  EXPECT_THAT(analysis.GetValueDefinedAt(constant(0)).GetUses(),
              UnorderedElementsAre(HloUse{while_op, 0, {0}}, HloUse{cc, 0, {0}},
                                   HloUse{cc, 1, {0}},
                                   HloUse{cc, cc_leaf_operand(0), {}},
                                   HloUse{body_root, 0, {}}));
  // Leaf 2 additionally reaches the entry root, so the root get-tuple-element
  // of the while is a use of it but of no other leaf.
  EXPECT_THAT(analysis.GetValueDefinedAt(constant(2)).GetUses(),
              UnorderedElementsAre(
                  HloUse{while_op, 0, {2}}, HloUse{cc, 0, {2}},
                  HloUse{cc, 1, {2}}, HloUse{cc, cc_leaf_operand(2), {}},
                  HloUse{body_root, 2, {}}, HloUse{out, 0, {2}}));
  // Leaf 4 is also nested in the pair, whose only user is the body root.
  std::vector<HloUse> leaf4_uses = {
      HloUse{while_op, 0, {4}}, HloUse{cc, 0, {4}},
      HloUse{cc, 1, {4}},       HloUse{cc, cc_leaf_operand(4), {}},
      HloUse{body_root, 4, {}}, HloUse{body_root, kWidth - 1, {0}}};
  if (!ssa_form) {
    // Without phis leaf 4 also flows around the loop inside the pair.
    leaf4_uses.push_back(HloUse{cc, 0, {kWidth - 1, 0}});
    leaf4_uses.push_back(HloUse{cc, 1, {kWidth - 1, 0}});
  }
  EXPECT_THAT(analysis.GetValueDefinedAt(constant(4)).GetUses(),
              UnorderedElementsAreArray(leaf4_uses));

  // The add appears twice among the many operands of the body root, in
  // ascending operand order.
  const HloValue& add_value = analysis.GetValueDefinedAt(add);
  EXPECT_THAT(
      uses_at(add_value, body_root),
      ElementsAre(HloUse{body_root, 1, {}}, HloUse{body_root, kWidth - 2, {}}));
  if (ssa_form) {
    EXPECT_THAT(add_value.GetUses(),
                ElementsAre(HloUse{body_root, 1, {}},
                            HloUse{body_root, kWidth - 2, {}}));
    // The phi at leaf 1 is used twice by the add, in ascending operand order.
    EXPECT_THAT(analysis.GetUniqueValueAt(gtes[1]).GetUses(),
                ElementsAre(HloUse{add, 0, {}}, HloUse{add, 1, {}}));
  } else {
    EXPECT_THAT(
        add_value.GetUses(),
        UnorderedElementsAre(
            HloUse{body_root, 1, {}}, HloUse{body_root, kWidth - 2, {}},
            HloUse{cc, 0, {1}}, HloUse{cc, 0, {kWidth - 2}}, HloUse{cc, 1, {1}},
            HloUse{cc, 1, {kWidth - 2}}, HloUse{cc, cc_leaf_operand(1), {}},
            HloUse{add, 0, {}}, HloUse{add, 1, {}}));
  }

  // The top level tuple values are used by every get-tuple-element, in users
  // order, by the copy and by the custom call; without phis the init tuple
  // value also reaches the while.
  std::vector<HloUse> gte_uses;
  for (HloInstruction* gte : gtes) {
    gte_uses.push_back(HloUse{gte, 0, {}});
  }
  std::vector<HloUse> while_uses = {HloUse{copy, 0, {}}};
  for (HloInstruction* entry_gte : entry_gtes) {
    while_uses.push_back(HloUse{entry_gte, 0, {}});
  }
  while_uses.push_back(HloUse{cc, 0, {}});
  while_uses.push_back(HloUse{out, 0, {}});
  if (ssa_form) {
    EXPECT_THAT(analysis.GetValueDefinedAt(body_param).GetUses(),
                ElementsAreArray(gte_uses));
    EXPECT_THAT(analysis.GetValueDefinedAt(while_op).GetUses(),
                ElementsAreArray(while_uses));
  } else {
    std::vector<HloUse> init_uses = {HloUse{while_op, 0, {}}};
    init_uses.insert(init_uses.end(), while_uses.begin(), while_uses.end());
    init_uses.insert(init_uses.end(), gte_uses.begin(), gte_uses.end());
    EXPECT_THAT(analysis.GetValueDefinedAt(init).GetUses(),
                UnorderedElementsAreArray(init_uses));
  }
  EXPECT_THAT(analysis.GetValueDefinedAt(copy).GetUses(),
              ElementsAre(HloUse{cc, 1, {}}));
}

// Run precomputes the uses of the values its predicate accepts and leaves the
// others to the lazy computation, which still yields their uses.
TEST_P(HloDataflowAnalysisTest, PrecomputesUsesOfAcceptedValuesOnly) {
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(R"(
HloModule AcceptedValuesOnly

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT pair = (f32[], s32[]) tuple(p0, p1)
}
)"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis,
      HloDataflowAnalysis::Run(
          *module_, GetParam(), /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/[](const HloValue& value) {
            return value.shape().element_type() == F32;
          }));
  HloInstruction* pair = FindInstruction(module_.get(), "pair");
  const HloValue& p0_value =
      analysis->GetValueDefinedAt(FindInstruction(module_.get(), "p0"));
  const HloValue& p1_value =
      analysis->GetValueDefinedAt(FindInstruction(module_.get(), "p1"));
  EXPECT_THAT(p0_value.ToString(), HasSubstr(" uses:\n"));
  EXPECT_THAT(p1_value.ToString(), HasSubstr("uses are not initialized yet"));
  EXPECT_THAT(p0_value.GetUses(), ElementsAre(HloUse{pair, 0, {}}));
  EXPECT_THAT(p1_value.GetUses(), ElementsAre(HloUse{pair, 1, {}}));
  EXPECT_THAT(p1_value.ToString(), HasSubstr(" uses:\n"));
}

INSTANTIATE_TEST_SUITE_P(HloDataflowAnalysisInstantiation,
                         HloDataflowAnalysisTest,
                         ::testing::Values(false, true));

std::unique_ptr<HloDataflowAnalysis> RunAnalysis(const HloModule& module) {
  return HloDataflowAnalysis::Run(module, /*ssa_form=*/false,
                                  /*bitcast_defines_value=*/false)
      .value();
}

using DoesNotUseOperandBufferTest = HloHardwareIndependentTestBase;

TEST_F(DoesNotUseOperandBufferTest, GetTupleElement) {
  std::string hlo_str = R"(
HloModule GetTupleElement

ENTRY main {
  my_tuple = (f32[8], f32[8]) parameter(0)
  gte0 = f32[8] get-tuple-element(my_tuple), index=0
  gte1 = f32[8] get-tuple-element(my_tuple), index=1
  ROOT add = f32[8] add(gte0, gte1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* tuple = FindInstruction(module.get(), "my_tuple");
  HloInstruction* gte0 = FindInstruction(module.get(), "gte0");
  HloInstruction* gte1 = FindInstruction(module.get(), "gte1");

  auto dataflow_analysis = RunAnalysis(*module);

  // GetTupleElement instructions only access the top-level buffer of their
  // operand.
  EXPECT_TRUE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {0}, gte0));
  EXPECT_TRUE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {1}, gte1));
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {}, gte0));
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {}, gte1));
}

TEST_F(DoesNotUseOperandBufferTest, FusedDynamicUpdateSlice) {
  std::string hlo_str = R"(
HloModule FusedDynamicUpdateSlice

fused_computation {
  p0 = (f32[8], f32[8]) parameter(0)
  gte1 = f32[8] get-tuple-element(p0), index=1
  p1 = f32[3] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dynamic_update_slice = f32[8] dynamic-update-slice(gte1, p1, p2)
}

ENTRY main {
  my_tuple = (f32[8], f32[8]) parameter(0)
  gte0 = f32[8] get-tuple-element(my_tuple), index=0
  starts = s32[] constant(2)
  update = f32[3] constant({2, 2, 2})
  fusion = f32[8] fusion(my_tuple, update, starts), kind=kLoop, calls=fused_computation
  ROOT result_tuple = (f32[8], f32[8]) tuple(gte0, fusion)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* tuple = FindInstruction(module.get(), "my_tuple");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  // The fusion instruction never uses tuple element 0, but does use element 1.
  EXPECT_TRUE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {0}, fusion));
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {1}, fusion));
}

// Similar to FusedDynamicUpdateSlice above, but tests indirect uses of the
// parameter tuple.
TEST_F(DoesNotUseOperandBufferTest, IndirectUses) {
  std::string hlo_str = R"(
HloModule IndirectUses

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[3] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dynamic_update_slice = f32[8] dynamic-update-slice(p0, p1, p2)
}

ENTRY main {
  tuple_param = (f32[8], f32[8]) parameter(0)
  t0 = f32[8] get-tuple-element(tuple_param), index=0
  t1 = f32[8] get-tuple-element(tuple_param), index=1
  my_tuple = (f32[8], f32[8]) tuple(t1, t0)
  gte0 = f32[8] get-tuple-element(my_tuple), index=0
  gte1 = f32[8] get-tuple-element(my_tuple), index=1
  starts = s32[] constant(2)
  update = f32[3] constant({2, 2, 2})
  fusion = f32[8] fusion(gte1, update, starts), kind=kLoop, calls=fused_computation
  ROOT result_tuple = (f32[8], f32[8]) tuple(gte0, fusion)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* tuple_param = FindInstruction(module.get(), "tuple_param");
  HloInstruction* tuple = FindInstruction(module.get(), "my_tuple");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  // The fusion instruction never uses tuple element 0, but does use element 1.
  EXPECT_TRUE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {0}, fusion));
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(tuple, {1}, fusion));
  // The same holds for the parameter tuple, except that the tuple elements
  // are swapped in 'tuple'.
  EXPECT_TRUE(
      dataflow_analysis->DoesNotUseOperandBuffer(tuple_param, {1}, fusion));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(tuple_param, {0}, fusion));
}

TEST_F(DoesNotUseOperandBufferTest, LoopFusionDeadAndLiveUsesOfSameValue) {
  absl::string_view hlo_str = R"hlo(
HloModule LoopFusionDeadAndLiveUsesOfSameValue

fused_tuple_use {
  p0 = (f32[8], f32[8]) parameter(0)
  gte1 = f32[8] get-tuple-element(p0), index=1
  ROOT neg = f32[8] negate(gte1)
}

fused_multi_operand_use {
  p0 = (f32[8], f32[8]) parameter(0)
  gte1 = f32[8] get-tuple-element(p0), index=1
  p1 = f32[8] parameter(1)
  ROOT add = f32[8] add(gte1, p1)
}

fused_dead_only {
  p0 = (f32[8], f32[8]) parameter(0)
  gte1 = f32[8] get-tuple-element(p0), index=1
  ROOT neg = f32[8] negate(gte1)
}

ENTRY main {
  x = f32[8] parameter(0)
  y = f32[8] parameter(1)
  tup_xx = (f32[8], f32[8]) tuple(x, x)
  fusion_tuple = f32[8] fusion(tup_xx), kind=kLoop, calls=fused_tuple_use
  tup_xy = (f32[8], f32[8]) tuple(x, y)
  bc = f32[8] bitcast(x)
  fusion_multi = f32[8] fusion(tup_xy, bc), kind=kLoop, calls=fused_multi_operand_use
  fusion_dead = f32[8] fusion(tup_xy), kind=kLoop, calls=fused_dead_only
  ROOT out = (f32[8], f32[8], f32[8]) tuple(fusion_tuple, fusion_multi, fusion_dead)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* y = FindInstruction(module.get(), "y");
  HloInstruction* tup_xx = FindInstruction(module.get(), "tup_xx");
  HloInstruction* fusion_tuple = FindInstruction(module.get(), "fusion_tuple");
  HloInstruction* tup_xy = FindInstruction(module.get(), "tup_xy");
  HloInstruction* bc = FindInstruction(module.get(), "bc");
  HloInstruction* fusion_multi = FindInstruction(module.get(), "fusion_multi");
  HloInstruction* fusion_dead = FindInstruction(module.get(), "fusion_dead");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  // Even though `x`'s first use at `fusion_tuple` (tuple index 0) is dead, `x`
  // is still read through tuple index 1.
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(x, {}, fusion_tuple));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(tup_xx, {0}, fusion_tuple));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(tup_xx, {1}, fusion_tuple));

  // Even though `x`'s first use at `fusion_multi` (operand 0, tuple index 0)
  // is dead, `x`'s buffer is still read through operand 1 (`bc`).
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(x, {}, fusion_multi));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(tup_xy, {0}, fusion_multi));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(bc, {}, fusion_multi));

  // When `x` is only passed in the dead tuple slot, its buffer is unused.
  EXPECT_TRUE(dataflow_analysis->DoesNotUseOperandBuffer(x, {}, fusion_dead));
  EXPECT_TRUE(
      dataflow_analysis->DoesNotUseOperandBuffer(tup_xy, {0}, fusion_dead));
  EXPECT_FALSE(dataflow_analysis->DoesNotUseOperandBuffer(y, {}, fusion_dead));
  EXPECT_FALSE(
      dataflow_analysis->DoesNotUseOperandBuffer(tup_xy, {1}, fusion_dead));
}

class CanShareOperandBufferWithUserTest
    : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

TEST_F(CanShareOperandBufferWithUserTest, ElementWiseSameShape) {
  std::string hlo_str = R"(
HloModule ElementWiseSameShape

ENTRY main {
  param = f32[8] parameter(0)
  exp = f32[8] exponential(param)
  ROOT log = f32[8] log(exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module.get(), "param");
  HloInstruction* exp = FindInstruction(module.get(), "exp");
  HloInstruction* log = FindInstruction(module.get(), "log");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param, {}, exp, {}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(exp, {}, log, {},
                                                               &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       NonElementwiseLoopFusionCantAliasOperandBuffer) {
  std::string hlo_str = R"(
HloModule NonElementwiseLoopFusionCantAliasOperandBuffer

fused_computation {
  p0 = f32[2,2] parameter(0)
  neg = f32[2,2] negate(p0)
  ROOT reverse = f32[2,2] reverse(neg), dimensions={0,1}
}

ENTRY main {
  param0 = f32[2,2] parameter(0)
  ROOT fusion = f32[2,2] fusion(param0), kind=kLoop, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       LoopFusionWithDuplicateOperandNonElementwiseOnSecondParamCantAlias) {
  std::string hlo_str = R"(
HloModule LoopFusionWithDuplicateOperandNonElementwiseOnSecondParamCantAlias

fused_computation {
  p0 = f32[2,2] parameter(0)
  p1 = f32[2,2] parameter(1)
  reverse = f32[2,2] reverse(p1), dimensions={0,1}
  ROOT add = f32[2,2] add(p0, reverse)
}

ENTRY main {
  param0 = f32[2,2] parameter(0)
  ROOT fusion = f32[2,2] fusion(param0, param0), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceDusFusionWithAliasedBitcastSecondParamCantShareValueBuffer) {
  absl::string_view hlo_str = R"(
HloModule InPlaceDusFusionWithAliasedBitcastSecondParamCantShareValueBuffer

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = s32[] parameter(2)
  rev = f32[8] reverse(p1), dimensions={0}
  slice = f32[3] slice(rev), slice={[0:3]}
  ROOT dus = f32[8] dynamic-update-slice(p0, slice, p2)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  bc = f32[8] bitcast(param0)
  starts = s32[] constant(2)
  ROOT fusion = f32[8] fusion(param0, bc, starts), kind=kLoop,
      calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* bc = FindInstruction(module.get(), "bc");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      bc, {}, fusion, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandValueBufferWithUser(
      dataflow_analysis->GetValueDefinedAt(param0), fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceDusFusionWithDuplicateOperandNonElementwiseCantAlias) {
  absl::string_view hlo_str = R"(
HloModule InPlaceDusFusionWithDuplicateOperandNonElementwiseCantAlias

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  p2 = s32[] parameter(2)
  rev = f32[8] reverse(p1), dimensions={0}
  slice = f32[3] slice(rev), slice={[0:3]}
  ROOT dus = f32[8] dynamic-update-slice(p0, slice, p2)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  starts = s32[] constant(2)
  ROOT fusion = f32[8] fusion(param0, param0, starts), kind=kLoop,
      calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandValueBufferWithUser(
      dataflow_analysis->GetValueDefinedAt(param0), fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceDusFusionSameParamAsBaseAndUpdateCantAlias) {
  absl::string_view hlo_str = R"(
HloModule InPlaceDusFusionSameParamAsBaseAndUpdateCantAlias

fused_computation {
  p0 = f32[8] parameter(0)
  zero = s32[] constant(0)
  ROOT dus = f32[8] dynamic-update-slice(p0, p0, zero)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  ROOT fusion = f32[8] fusion(param0), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceDusFusionMismatchedDynamicSliceCantAlias) {
  absl::string_view hlo_str = R"(
HloModule InPlaceDusFusionMismatchedDynamicSliceCantAlias

fused_computation {
  p0 = f32[8] parameter(0)
  zero = s32[] constant(0)
  one = s32[] constant(1)
  ds = f32[4] dynamic-slice(p0, one), dynamic_slice_sizes={4}
  neg = f32[4] negate(ds)
  ROOT dus = f32[8] dynamic-update-slice(p0, neg, zero)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  ROOT fusion = f32[8] fusion(param0), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceMultiOutputDusFusionWithExtraUseCantAlias) {
  absl::string_view hlo_str = R"(
HloModule InPlaceMultiOutputDusFusionWithExtraUseCantAlias

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[4] parameter(1)
  zero = s32[] constant(0)
  dus = f32[8] dynamic-update-slice(p0, p1, zero)
  neg = f32[8] negate(p0)
  ROOT out = (f32[8], f32[8]) tuple(dus, neg)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  param1 = f32[4] parameter(1)
  ROOT fusion = (f32[8], f32[8]) fusion(param0, param1), kind=kLoop,
      calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {0}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceDusFusionMatchingDynamicSliceCanAlias) {
  absl::string_view hlo_str = R"(
HloModule InPlaceDusFusionMatchingDynamicSliceCanAlias

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = s32[] parameter(1)
  ds = f32[4] dynamic-slice(p0, p1), dynamic_slice_sizes={4}
  neg = f32[4] negate(ds)
  ROOT dus = f32[8] dynamic-update-slice(p0, neg, p1)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  param1 = s32[] parameter(1)
  ROOT fusion = f32[8] fusion(param0, param1), kind=kLoop,
      calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceCollectivePermuteStartDuplicateOperandRequiresDisjointRegions) {
  absl::string_view hlo_str = R"(
HloModule InPlaceCollectivePermuteStartDuplicateOperand, replica_count=2

ENTRY main {
  buf0 = f32[128,128]{1,0} parameter(0)
  buf1 = f32[128,128]{1,0} parameter(1)
  zero = s32[] constant(0)
  sixty_four = s32[] constant(64)
  read_offset = (s32[], s32[]) tuple(zero, zero)
  write_offset = (s32[], s32[]) tuple(sixty_four, zero)
  cp_no_attr = (f32[128,128]{1,0}, f32[128,128]{1,0}, u32[], u32[])
      collective-permute-start(buf0, buf0, read_offset, write_offset),
      channel_id=1, source_target_pairs={{0,1}}, slice_sizes={{64,128}}
  done0 = f32[128,128]{1,0} collective-permute-done(cp_no_attr)
  cp_disjoint = (f32[128,128]{1,0}, f32[128,128]{1,0}, u32[], u32[])
      collective-permute-start(buf1, buf1, read_offset, write_offset),
      channel_id=2, source_target_pairs={{0,1}}, slice_sizes={{64,128}},
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  done1 = f32[128,128]{1,0} collective-permute-done(cp_disjoint)
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(done0, done1)
}
)";
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str, config));

  HloInstruction* buf0 = FindInstruction(module.get(), "buf0");
  HloInstruction* buf1 = FindInstruction(module.get(), "buf1");
  HloInstruction* cp_no_attr = FindInstruction(module.get(), "cp_no_attr");
  HloInstruction* cp_disjoint = FindInstruction(module.get(), "cp_disjoint");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      buf0, {}, cp_no_attr, {1}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      buf1, {}, cp_disjoint, {1}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       InPlaceAsyncStartDuplicateOperandChecksWrappedDisjointRegions) {
  absl::string_view hlo_str = R"hlo(
HloModule InPlaceAsyncStartDuplicateOperand

async_no_attr {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ROOT cc = f32[8] custom-call(p0, p1), custom_call_target="foo"
}

async_wrapped_disjoint {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  ROOT cc = f32[8] custom-call(p0, p1), custom_call_target="foo",
      frontend_attributes={xla_disjoint_read_write_regions="true"}
}

ENTRY main {
  buf0 = f32[8] parameter(0)
  buf1 = f32[8] parameter(1)
  start_no_attr = ((f32[8], f32[8]), f32[8], u32[])
      async-start(buf0, buf0), calls=async_no_attr,
      output_to_operand_aliasing={{1}: (0, {})}
  done0 = f32[8] async-done(start_no_attr)
  start_disjoint = ((f32[8], f32[8]), f32[8], u32[])
      async-start(buf1, buf1), calls=async_wrapped_disjoint,
      output_to_operand_aliasing={{1}: (0, {})}
  done1 = f32[8] async-done(start_disjoint)
  ROOT out = (f32[8], f32[8]) tuple(done0, done1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_str));

  HloInstruction* buf0 = FindInstruction(module.get(), "buf0");
  HloInstruction* buf1 = FindInstruction(module.get(), "buf1");
  HloInstruction* start_no_attr =
      FindInstruction(module.get(), "start_no_attr");
  HloInstruction* start_disjoint =
      FindInstruction(module.get(), "start_disjoint");

  std::unique_ptr<HloDataflowAnalysis> dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      buf0, {}, start_no_attr, {1}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      buf1, {}, start_disjoint, {1}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       MultiOutputFusionCanAliasOperandBuffer) {
  std::string hlo_str = R"(
HloModule MultiOutputFusionCanAliasOperandBuffer

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  copy0 = f32[8] copy(p0)
  copy1 = f32[8] copy(p1)
  ROOT result_tuple = (f32[8], f32[8]) tuple(copy1, copy0)
}

ENTRY main {
  param0 = f32[8] parameter(0)
  param1 = f32[8] parameter(1)
  ROOT fusion = (f32[8], f32[8]) fusion(param0, param1), kind=kLoop, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* param1 = FindInstruction(module.get(), "param1");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {0}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, fusion, {1}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param1, {}, fusion, {0}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param1, {}, fusion, {1}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       ElementwiseLoopFusionCantAliasOperandBuffer) {
  std::string hlo_str = R"(
HloModule ElementwiseLoopFusionCantAliasOperandBuffer

fused_computation {
  p0 = f32[2,2] parameter(0)
  neg = f32[2,2] negate(p0)
  ROOT exp = f32[2,2] exponential(neg)
}

ENTRY main {
  one = f32[] constant(1)
  operand = f32[2,2] broadcast(one), dimensions={}
  ROOT fusion = f32[2,2] fusion(operand), kind=kLoop, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* operand = FindInstruction(module.get(), "operand");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       CanShareOperandWhenDynamicUpdateSliceIsFedByDynamicSliceWithSameIndex) {
  std::string hlo_str = R"(
HloModule CanShareOperandWhenDynamicUpdateSliceIsFedByDynamicSliceWithSameIndex

fused_computation {
  p0 = f32[2,2] parameter(0)
  zero = s64[] constant(0)
  ds = f32[1,2] dynamic-slice(p0, zero, zero), dynamic_slice_sizes={1,2}
  ROOT dus = f32[2,2] dynamic-update-slice(p0, ds, zero, zero)
}

ENTRY main {
  param0 = f32[2,2] parameter(0)
  ROOT fusion = f32[2,2] fusion(param0), kind=kLoop, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module.get(), "param0");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, DUSWithSliceWithSameIndices) {
  const char* kModule = R"(
    HloModule test

    fused_computation {
      p0 = f32[10,20,30] parameter(0)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      slice = f32[1,1,30] dynamic-slice(p0, p1, p2, p3), dynamic_slice_sizes={1,1,30}
      ROOT dus = f32[10,20,30] dynamic-update-slice(p0, slice, p1, p2, p3)
    }

    ENTRY test {
      p0 = f32[10,20,30] parameter(0)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      ROOT fusion = f32[10,20,30] fusion(p0, p1, p2, p3), kind=kLoop, calls=fused_computation
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModule));
  auto* fusion = module->entry_computation()->root_instruction();
  auto* param = module->entry_computation()->parameter_instruction(0);

  auto dataflow_analysis = RunAnalysis(*module);
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, ElementWiseDifferentShape) {
  std::string hlo_str = R"(
HloModule ElementWiseDifferentShape

ENTRY main {
  param0 = f32[8] parameter(0)
  param1 = f32[8] parameter(1)
  ROOT result = pred[8] compare(param0, param1), direction=EQ
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param0 = FindInstruction(module.get(), "param0");
  HloInstruction* param1 = FindInstruction(module.get(), "param1");
  HloInstruction* result = FindInstruction(module.get(), "result");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param0, {}, result, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      param1, {}, result, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, CopyShares) {
  std::string hlo_str = R"(
HloModule CopyShares

ENTRY main {
  param = f32[8] parameter(0)
  exp = f32[8] exponential(param)
  ROOT copy = f32[8] copy(exp)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* param = FindInstruction(module.get(), "param");
  HloInstruction* exp = FindInstruction(module.get(), "exp");
  HloInstruction* copy = FindInstruction(module.get(), "copy");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      param, {}, exp, {}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      exp, {}, copy, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, FusedDynamicUpdateSlice) {
  std::string hlo_str = R"(
HloModule FusedDynamicUpdateSlice

fused_computation {
  p0 = (f32[8], f32[8]) parameter(0)
  gte1 = f32[8] get-tuple-element(p0), index=1
  p1 = f32[3] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dynamic_update_slice = f32[8] dynamic-update-slice(gte1, p1, p2)
}

ENTRY main {
  my_tuple = (f32[8], f32[8]) parameter(0)
  gte0 = f32[8] get-tuple-element(my_tuple), index=0
  starts = s32[] constant(2)
  update = f32[3] constant({2, 2, 2})
  fusion = f32[8] fusion(my_tuple, update, starts), kind=kLoop, calls=fused_computation
  ROOT result_tuple = (f32[8], f32[8]) tuple(gte0, fusion)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* tuple = FindInstruction(module.get(), "my_tuple");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  // The fusion instruction can share with tuple element 1.
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      tuple, {0}, fusion, {}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      tuple, {1}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       FusedDynamicUpdateSliceWithConvertCanShare) {
  std::string hlo_str = R"(
HloModule FusedDynamicUpdateSliceWithConvertCanShare

fused_computation {
  p0 = f32[8] parameter(0)
  convert1 = bf16[8] convert(p0)
  starts = s32[] constant(2)
  update = f32[3] constant({2, 2, 2})
  dynamic_update_slice = bf16[8] dynamic-update-slice(convert1, update, starts)
  ROOT convert2 = f32[8] convert(dynamic_update_slice)
}

ENTRY main {
  my_tuple = (f32[8], f32[8]) parameter(0)
  gte0 = f32[8] get-tuple-element(my_tuple), index=0
  gte1 = f32[8] get-tuple-element(my_tuple), index=1
  fusion = f32[8] fusion(gte1), kind=kLoop, calls=fused_computation
  ROOT result_tuple = (f32[8], f32[8]) tuple(gte0, fusion)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* gte1 = FindInstruction(module.get(), "gte1");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      gte1, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, DynamicUpdateSliceCanShare) {
  std::string hlo_str = R"(
HloModule DynamicUpdateSliceCanShare

ENTRY main {
  data = f32[1,8] parameter(0)
  update = f32[1,4] parameter(1)
  start = s32[2] parameter(2)
  ROOT dus = f32[1,8] dynamic-update-slice(data, update, start)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* data = FindInstruction(module.get(), "data");
  HloInstruction* update = FindInstruction(module.get(), "update");
  HloInstruction* start = FindInstruction(module.get(), "start");
  HloInstruction* dus = FindInstruction(module.get(), "dus");

  auto dataflow_analysis = RunAnalysis(*module);

  // The DynamicUpdateSlice instruction can share with the data operand, but not
  // with update or start.
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      data, {}, dus, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      update, {}, dus, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      start, {}, dus, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, ScatterCanShare) {
  const char* hlo_text = R"(
    HloModule TensorFlowScatterV1

    update_s32 (lhs: s32[], rhs: s32[]) -> s32[] {
      lhs = s32[] parameter(0)
      ROOT rhs = s32[] parameter(1)
    }

    ENTRY main {
      operand = s32[3,3] parameter(0)
      indices = s32[2] parameter(1)
      updates = s32[2,3] parameter(2)
      ROOT scatter = s32[3,3] scatter(operand, indices, updates),
          to_apply=update_s32,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto computation = module->entry_computation();
  auto dataflow_analysis = RunAnalysis(*module);

  HloInstruction* operand_param = computation->parameter_instruction(0);
  HloInstruction* indices_param = computation->parameter_instruction(1);
  HloInstruction* updates_param = computation->parameter_instruction(2);
  HloInstruction* scatter = computation->root_instruction();

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand_param, {}, scatter, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      indices_param, {}, scatter, {}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      updates_param, {}, scatter, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, MultioutputScatterCanShare) {
  const char* hlo_text = R"(
    HloModule MultioutputScatter

    update {
      lhs0 = s32[] parameter(0)
      lhs1 = f32[] parameter(1)
      rhs0 = s32[] parameter(2)
      rhs1 = f32[] parameter(3)
      ROOT tuple = tuple(rhs0, rhs1)
    }

    ENTRY main {
      operand0 = s32[3,3] parameter(0)
      operand1 = f32[3,3] parameter(1)
      indices = s32[2] parameter(2)
      updates0 = s32[2,3] parameter(3)
      updates1 = f32[2,3] parameter(4)
      ROOT scatter = (s32[3,3], f32[3,3])
      scatter(operand0, operand1, indices, updates0, updates1),
          to_apply=update,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto computation = module->entry_computation();
  auto dataflow_analysis = RunAnalysis(*module);

  HloInstruction* operand0_param = computation->parameter_instruction(0);
  HloInstruction* operand1_param = computation->parameter_instruction(1);
  HloInstruction* indices_param = computation->parameter_instruction(2);
  HloInstruction* updates0_param = computation->parameter_instruction(3);
  HloInstruction* updates1_param = computation->parameter_instruction(4);
  HloInstruction* scatter = computation->root_instruction();

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand0_param, {}, scatter, {0}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand0_param, {}, scatter, {1}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand1_param, {}, scatter, {0}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand1_param, {}, scatter, {1}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      indices_param, {}, scatter, {0}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      indices_param, {}, scatter, {1}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      updates0_param, {}, scatter, {0}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      updates0_param, {}, scatter, {1}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      updates1_param, {}, scatter, {0}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      updates1_param, {}, scatter, {1}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest,
       MultioutputScatterSameShapeOperandsMatchOutputIndex) {
  const char* hlo_text = R"(
    HloModule MultioutputScatterSameShape

    update {
      lhs0 = s32[] parameter(0)
      lhs1 = s32[] parameter(1)
      rhs0 = s32[] parameter(2)
      rhs1 = s32[] parameter(3)
      ROOT tuple = tuple(rhs0, rhs1)
    }

    ENTRY main {
      operand0 = s32[3,3] parameter(0)
      operand1 = s32[3,3] parameter(1)
      indices = s32[3] parameter(2)
      updates0 = s32[3,3] parameter(3)
      updates1 = s32[3,3] parameter(4)
      scatter = (s32[3,3], s32[3,3])
          scatter(operand0, operand1, indices, updates0, updates1),
          to_apply=update,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
      scatter_dup = (s32[3,3], s32[3,3])
          scatter(operand0, operand0, indices, updates0, updates1),
          to_apply=update,
          update_window_dims={1},
          inserted_window_dims={0},
          scatter_dims_to_operand_dims={0},
          index_vector_dim=1
      ROOT out = tuple(scatter, scatter_dup)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto computation = module->entry_computation();

  HloInstruction* operand0_param = computation->parameter_instruction(0);
  HloInstruction* operand1_param = computation->parameter_instruction(1);
  HloInstruction* updates0_param = computation->parameter_instruction(3);
  HloInstruction* updates1_param = computation->parameter_instruction(4);
  HloInstruction* scatter = FindInstruction(module.get(), "scatter");
  HloInstruction* scatter_dup = FindInstruction(module.get(), "scatter_dup");

  auto check_sharing = [&](HloDataflowAnalysis& analysis,
                           const AliasInfo& alias_info) {
    EXPECT_TRUE(analysis.CanShareOperandBufferWithUser(
        operand0_param, {}, scatter, {0}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        operand0_param, {}, scatter, {1}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        operand1_param, {}, scatter, {0}, &alias_info));
    EXPECT_TRUE(analysis.CanShareOperandBufferWithUser(
        operand1_param, {}, scatter, {1}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        updates0_param, {}, scatter, {0}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        updates0_param, {}, scatter, {1}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        updates1_param, {}, scatter, {0}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        updates1_param, {}, scatter, {1}, &alias_info));

    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        operand0_param, {}, scatter_dup, {0}, &alias_info));
    EXPECT_FALSE(analysis.CanShareOperandBufferWithUser(
        operand0_param, {}, scatter_dup, {1}, &alias_info));
  };

  auto dataflow_analysis = RunAnalysis(*module);
  check_sharing(*dataflow_analysis, alias_info_);

  class NoInPlaceScatterAliasInfo : public AliasInfo {
   protected:
    std::optional<std::vector<std::pair<HloOperandIndex, ShapeIndex>>>
    GetNonDefaultInPlaceInputOutputPairs(
        const HloInstruction* user) const override {
      if (user->opcode() == HloOpcode::kScatter) {
        return std::vector<std::pair<HloOperandIndex, ShapeIndex>>{};
      }
      return std::nullopt;
    }
  };
  NoInPlaceScatterAliasInfo no_in_place_alias_info;
  auto no_in_place_dataflow_analysis = RunAnalysis(*module);
  check_sharing(*no_in_place_dataflow_analysis, no_in_place_alias_info);
}

TEST_F(CanShareOperandBufferWithUserTest, TriangularSolveCanShare) {
  const char* hlo_text = R"(
    HloModule TensorFlowTriangularSolve

    ENTRY main {
      a = f32[4,4]{1,0} parameter(0)
      b = f32[3,4]{1,0} parameter(1)
      ROOT triangular-solve = f32[3,4]{1,0} triangular-solve(a, b), lower=true,
                                              transpose_a=NO_TRANSPOSE
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto computation = module->entry_computation();
  auto dataflow_analysis = RunAnalysis(*module);

  HloInstruction* lhs_param = computation->parameter_instruction(0);
  HloInstruction* rhs_param = computation->parameter_instruction(1);
  HloInstruction* triangular_solve = computation->root_instruction();

  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      lhs_param, {}, triangular_solve, {}, &alias_info_));
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      rhs_param, {}, triangular_solve, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, SortCanShare) {
  std::string hlo_str = R"(
HloModule SortCanShare

compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT cmp = pred[] compare(p0, p1), direction=LT
}

ENTRY main {
  keys = f32[8] parameter(0)
  ROOT sort = f32[8] sort(keys), dimensions={0}, to_apply=compare
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* keys = FindInstruction(module.get(), "keys");
  HloInstruction* sort = FindInstruction(module.get(), "sort");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      keys, {}, sort, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, SortCanShareWithTupleUser) {
  std::string hlo_str = R"(
HloModule SortCanShareWithTupleUser

compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  p3 = f32[] parameter(3)
  ROOT cmp = pred[] compare(p0, p2), direction=LT
}

ENTRY main {
  keys = f32[8] parameter(0)
  values = f32[8] parameter(1)
  ROOT sort = (f32[8], f32[8]) sort(keys, values), dimensions={0}, to_apply=compare
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* keys = FindInstruction(module.get(), "keys");
  HloInstruction* values = FindInstruction(module.get(), "values");
  HloInstruction* sort = FindInstruction(module.get(), "sort");

  auto dataflow_analysis = RunAnalysis(*module);

  // The buffer for the keys can be shared with the first tuple entry.
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      keys, {}, sort, {0}, &alias_info_));
  // The buffer for the values can be shared with the second tuple entry.
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      values, {}, sort, {1}, &alias_info_));
  // Verify that the buffers are not shared with the "wrong" tuple entry.
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      keys, {}, sort, {1}, &alias_info_));
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      values, {}, sort, {0}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, FusedDotAdd) {
  std::string hlo_str = R"(
HloModule FusedDotAdd

fused_computation {
  p0 = f32[2,2] parameter(0)
  p1 = f32[2,2] parameter(1)
  p2 = f32[2,2] parameter(2)
  dot = f32[2,2] dot(p1, p2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT add = f32[2,2] add(dot, p0)
}

ENTRY main {
  a = f32[2,2] constant({{1.0, 0.0}, {0.0, 1.0}})
  b = f32[2,2] constant({{2.0, 2.0}, {2.0, 2.0}})
  one = f32[] constant(1)
  add_operand = f32[2,2] broadcast(one), dimensions={}
  ROOT fusion = f32[2,2] fusion(add_operand, a, b), kind=kOutput, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* add_operand = FindInstruction(module.get(), "add_operand");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  // Output fused dot add should be able to share buffer with 'add_operand'.
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      add_operand, {}, fusion, {}, &alias_info_));
}

TEST_F(CanShareOperandBufferWithUserTest, OutputFusionCantAliasOperandBuffer) {
  std::string hlo_str = R"(
HloModule OutputFusionCantAliasOperandBuffer

fused_computation {
  p0 = f32[2,2] parameter(0)
  reverse = f32[2,2] reverse(p0), dimensions={0,1}
  two = f32[2,2] constant({{2.0, 2.0}, {2.0, 2.0}})
  ROOT add = f32[2,2] add(reverse, two)
}

ENTRY main {
  one = f32[] constant(1)
  operand = f32[2,2] broadcast(one), dimensions={}
  ROOT fusion = f32[2,2] fusion(operand), kind=kOutput, calls=fused_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* operand = FindInstruction(module.get(), "operand");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");

  auto dataflow_analysis = RunAnalysis(*module);

  // Output fused operand->reverse->add cannot alias operand buffer 'operand'.
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand, {}, fusion, {}, &alias_info_));
}

class CustomAliasInfo : public AliasInfo {
 public:
  std::optional<bool> MayAlias(const HloInstruction*, const ShapeIndex&,
                               const HloInstruction* fusion,
                               const ShapeIndex&) const override {
    return fusion->IsLoopFusion();
  }
};

TEST_F(CanShareOperandBufferWithUserTest,
       FusionCanShareBufferCustomizedAliasInfo) {
  auto builder = HloComputation::Builder(TestName());
  Shape data_shape = ShapeUtil::MakeShape(F32, {2, 2});

  auto one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto operand = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape, one, {}));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      data_shape, HloOpcode::kMultiply, operand, operand));
  auto two = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{2.0, 2.0}, {2.0, 2.0}})));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(data_shape, HloOpcode::kAdd, mul, two));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  auto fusion = computation->CreateFusionInstruction(
      {add, two, mul}, HloInstruction::FusionKind::kInput);
  auto dataflow_analysis = RunAnalysis(*module);

  CustomAliasInfo alias_info;
  EXPECT_FALSE(dataflow_analysis->CanShareOperandBufferWithUser(
      operand, {}, fusion, {}, &alias_info));
}

TEST_F(CanShareOperandBufferWithUserTest, WhileCanShare) {
  std::string hlo_str = R"(
HloModule WhileCanShare

and_computation {
  p0 = pred[] parameter(0)
  p1 = pred[] parameter(1)
  ROOT result = pred[] and(p0, p1)
}

cond_computation {
  cond_data = f32[8] parameter(0)
  compare = pred[8] compare(cond_data, cond_data), direction=EQ
  true_val = pred[] constant(true)
  ROOT reduce = pred[] reduce(compare, true_val), dimensions={0}, to_apply=and_computation
}

body_computation {
  body_data = f32[8] parameter(0)
  ROOT add = f32[8] add(body_data, body_data)
}

ENTRY main {
  main_data = f32[8] parameter(0)
  ROOT whil = f32[8] while(main_data), condition=cond_computation, body=body_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* data = FindInstruction(module.get(), "main_data");
  HloInstruction* whil = FindInstruction(module.get(), "whil");

  auto dataflow_analysis = RunAnalysis(*module);

  // The While instruction can share with the data operand.
  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      data, {}, whil, {}, &alias_info_));
}

// Tests that Call can alias operand buffer if the only use of the operand
// in the called computation is an elementwise instruction.
TEST_F(CanShareOperandBufferWithUserTest, CallToComputationWithFusionRoot) {
  std::string hlo_str = R"(
HloModule CallToComputationWithFusionRoot

fused_computation {
  p0 = f32[8] parameter(0)
  one = f32[] constant(1)
  ones = f32[8] broadcast(one), dimensions={}
  ROOT add = f32[8] add(p0, ones)
}

sub_computation {
  sub_param = f32[8] parameter(0)
  ROOT fusion = f32[8] fusion(sub_param), kind=kLoop, calls=fused_computation
}

ENTRY main {
  param = f32[8] parameter(0)
  reverse = f32[8] reverse(param), dimensions={0}
  ROOT call = f32[8] call(reverse), to_apply=sub_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                           hlo_str, GetModuleConfigForTest()));

  HloInstruction* reverse = FindInstruction(module.get(), "reverse");
  HloInstruction* call = FindInstruction(module.get(), "call");

  auto dataflow_analysis = RunAnalysis(*module);

  EXPECT_TRUE(dataflow_analysis->CanShareOperandBufferWithUser(
      reverse, {}, call, {}, &alias_info_));
}

// Test to check that the dataflow analysis works with a module that has scalar
// bitcast user.
TEST_P(HloDataflowAnalysisTest, b409416499) {
  const char* after_layout_bitcast = R"(
  HloModule jit__unnamed_wrapped_function_, entry_computation_layout={(s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)})->(s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)})}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, allow_spmd_sharding_propagation_to_output={true,true,true,true}, num_partitions=4
  %region_0.13_spmd (param.1: s32[]) -> s32[] {
    %param.1 = s32[]{:T(128)} parameter(0), metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/while"}
    %constant.1 = s32[]{:T(128)} constant(1)
    ROOT %add.0 = s32[]{:T(128)} add(%param.1, %constant.1), metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/while/body/add" source_file="third_party/py/jax/tests/shard_map_test.py" source_line=1052}
  }

  %region_1.17_spmd (param: s32[]) -> pred[] {
    %param = s32[]{:T(128)} parameter(0), metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/while"}
    %constant = s32[]{:T(128)} constant(1)
    ROOT %compare.0 = pred[]{:T(512)} compare(%param, %constant), direction=LT, metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/while/cond/lt" source_file="third_party/py/jax/tests/shard_map_test.py" source_line=1049}
  }

  ENTRY %main.44_spmd (param.2: s32[1], param.3: s32[1], param.4: s32[1], param.5: s32[1]) -> (s32[1], s32[1], s32[1], s32[1]) {
    %param.2 = s32[1]{0:T(128)} parameter(0), sharding={devices=[4]<=[4]}, metadata={op_name="args[0]"}
    %bitcast.2 = s32[]{:T(128)} bitcast(%param.2), metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/squeeze" source_file="third_party/py/jax/tests/shard_map_test.py" source_line=1053}
    %while.1 = s32[]{:T(128)} while(%bitcast.2), condition=%region_1.17_spmd, body=%region_0.13_spmd, metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/while" source_file="third_party/py/jax/tests/shard_map_test.py" source_line=1053}
    %bitcast.3 = s32[1]{0:T(128)} bitcast(%while.1), metadata={op_name="jit(<unnamed wrapped function>)/jit(main)/jit(shmap_body)/broadcast_in_dim" source_file="third_party/py/jax/tests/shard_map_test.py" source_line=1053}
    %param.3 = s32[1]{0:T(128)} parameter(1), sharding={devices=[4]<=[4]}, metadata={op_name="args[1]"}
    %param.4 = s32[1]{0:T(128)} parameter(2), sharding={devices=[4]<=[4]}, metadata={op_name="args[2]"}
    %param.5 = s32[1]{0:T(128)} parameter(3), sharding={devices=[4]<=[4]}, metadata={op_name="args[3]"}
    ROOT %tuple.1 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) tuple(%bitcast.3, %param.3, %param.4, %param.5)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto after_layout_bitcast_module,
                          ParseAndReturnVerifiedModule(after_layout_bitcast));
  TF_ASSERT_OK_AND_ASSIGN(auto analysis,
                          HloDataflowAnalysis::Run(*after_layout_bitcast_module,
                                                   /*ssa_form=*/false));
  HloInstruction* bitcast3 =
      FindInstruction(after_layout_bitcast_module.get(), "bitcast.3");
  HloInstruction* param2 =
      FindInstruction(after_layout_bitcast_module.get(), "param.2");
  HloComputation* while_body =
      FindComputation(after_layout_bitcast_module.get(), "region_0.13_spmd");
  HloInstruction* add0 = while_body->root_instruction();
  std::vector<HloInstruction*> defining_instructions;
  for (const HloValue* value : analysis->GetValueSet(bitcast3, {}).values()) {
    defining_instructions.push_back(value->defining_instruction());
  }
  EXPECT_THAT(defining_instructions, UnorderedElementsAre(param2, add0));
}

TEST_P(HloDataflowAnalysisTest, b409756077) {
  const char* after_layout_bitcast = R"(
  HloModule jit__unnamed_wrapped_function_, entry_computation_layout={(f32[1,256,256]{2,1,0:T(8,128)})->f32[1,256,256]{2,1,0:T(8,128)}}
  add_f32 {
    %add_lhs = f32[] parameter(0)
    %add_rhs = f32[] parameter(1)
    ROOT %add = f32[] add(%add_lhs, %add_rhs)
  }

  %while_body (param.1: f32[256,256]) -> f32[256,256] {
    %param.1 = f32[256,256]{1,0:T(8,128)} parameter(0)
    %constant.0 = f32[]{:T(8,128)} constant(1)
    %constant.1 = f32[256,256]{1,0:T(8,128)} broadcast(%constant.0), dimensions={}
    ROOT %add.0 = f32[256,256]{1,0:T(8,128)} add(%param.1, %constant.1)
  }

  %while_condition (param: f32[256,256]) -> pred[] {
    %param.0 = f32[256,256]{1,0:T(8,128)} parameter(0)
    %zero = f32[]{:T(8,128)} constant(0)
    %sum_of_values_in_param = f32[]{:T(8,128)} reduce(%param.0, %zero), dimensions={0,1}, to_apply=%add_f32
    %constant = f32[]{:T(8,128)} constant(512)
    ROOT %compare.0 = pred[] compare(%sum_of_values_in_param, %constant), direction=LT
  }

  ENTRY %main (param.2: f32[1,256,256]) -> f32[1,256,256] {
    %param.2 = f32[1,256,256]{2,1,0:T(8,128)} parameter(0)
    %bitcast.2 = f32[256,256]{1,0:T(8,128)} bitcast(%param.2)
    %while.1 = f32[256,256]{1,0:T(8,128)} while(%bitcast.2), condition=%while_condition, body=%while_body
    ROOT %bitcast.3 = f32[1,256,256]{2,1,0:T(8,128)} bitcast(%while.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto after_layout_bitcast_module,
                          ParseAndReturnVerifiedModule(after_layout_bitcast));
  TF_ASSERT_OK_AND_ASSIGN(auto analysis,
                          HloDataflowAnalysis::Run(*after_layout_bitcast_module,
                                                   /*ssa_form=*/false));
  HloInstruction* bitcast3 =
      FindInstruction(after_layout_bitcast_module.get(), "bitcast.3");
  HloInstruction* param2 =
      FindInstruction(after_layout_bitcast_module.get(), "param.2");
  HloComputation* while_body =
      FindComputation(after_layout_bitcast_module.get(), "while_body");
  HloInstruction* add0 = while_body->root_instruction();
  std::vector<HloInstruction*> defining_instructions;
  for (const HloValue* value : analysis->GetValueSet(bitcast3, {}).values()) {
    defining_instructions.push_back(value->defining_instruction());
  }
  EXPECT_THAT(defining_instructions, UnorderedElementsAre(param2, add0));
}

TEST_P(HloDataflowAnalysisTest, AsyncUpdateDropsContext) {
  std::string hlo_str = R"(
  HloModule module

  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), f32[2,3]) custom-call-update(async-start)
    ROOT async-done = f32[2,3] custom-call-done(async-update)
  }
)";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");

  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, /*index=*/{2}));
  EXPECT_FALSE(ShapeUtil::IndexIsValid(async_update->shape(), {2}));
}

TEST_P(HloDataflowAnalysisTest, AsyncUpdateAddsContext) {
  std::string hlo_str = R"(
  HloModule module

  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), f32[2,3], u32[]) custom-call-update(async-start)
    ROOT async-done = f32[2,3] custom-call-done(async-update)
  }
)";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");

  EXPECT_FALSE(ShapeUtil::IndexIsValid(async_start->shape(), {2}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, /*index=*/{2}));
}

TEST_P(HloDataflowAnalysisTest, AsyncUpdateChangesContext) {
  std::string hlo_str = R"(
  HloModule module

  ENTRY entry {
    p0 = f32[2,3] parameter(0)
    async-start = ((f32[2,3]), f32[2,3], u32[]) custom-call-start(p0), custom_call_target="foo"
    async-update = ((f32[2,3]), f32[2,3], f32[4]) custom-call-update(async-start)
    ROOT async-done = f32[2,3] custom-call-done(async-update)
  }
)";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(hlo_str, GetModuleConfigForTest()));

  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update =
      FindInstruction(module_.get(), "async-update");

  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, /*index=*/{2}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update, /*index=*/{2}));
}

TEST_P(HloDataflowAnalysisTest, LateBoundOperandDataflow) {
  // HLO program with two parameters bound incrementally using async-update.
  std::string hlo_text = R"hlo(
HloModule LateBoundOperandDataflow, is_scheduled=true

%Subcomputation (param0: f32[], param1: f32[]) -> f32[] {
  %param0 = f32[] parameter(0)
  %param1 = f32[] parameter(1)
  ROOT %add = f32[] add(%param0, %param1)
}

ENTRY %entry () -> f32[] {
  %constant.1 = f32[] constant(1)
  %constant.2 = f32[] constant(2)
  // Initially, no parameters are bound.
  %async-start = ((), f32[], s32[]{:S(2)}) async-start(),
      calls=%Subcomputation, async_execution_thread="sparsecore"
  // Bind the first parameter (param0).
  %async-update.0 = ((f32[]), f32[], s32[]{:S(2)}) async-update(%async-start, %constant.1)
  // Bind the second parameter (param1) incrementally.
  %async-update.1 = ((f32[], f32[]), f32[], s32[]{:S(2)}) async-update(%async-update.0, %constant.2)
  ROOT %async-done = f32[] async-done(%async-update.1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  const HloComputation* subcomputation =
      FindComputation(module_.get(), "Subcomputation");
  const HloInstruction* subparam0 = subcomputation->parameter_instruction(0);
  const HloInstruction* subparam1 = subcomputation->parameter_instruction(1);

  const HloInstruction* constant1 =
      FindInstruction(module_.get(), "constant.1");
  const HloInstruction* constant2 =
      FindInstruction(module_.get(), "constant.2");
  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  const HloInstruction* async_update_0 =
      FindInstruction(module_.get(), "async-update.0");
  const HloInstruction* async_update_1 =
      FindInstruction(module_.get(), "async-update.1");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  const HloInstruction* sub_add = FindInstruction(module_.get(), "add");

  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant1, {}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(constant2, {}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_start, {}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update_0, {}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(async_update_1, {}));

  EXPECT_FALSE(analysis.ValueIsDefinedAt(async_done, {}));

  EXPECT_TRUE(analysis.ValueIsDefinedAt(sub_add, {}));

  // Verify that constant1 correctly reaches param0 via the first async-update.
  EXPECT_EQ(analysis.GetUniqueValueAt(subparam0),
            analysis.GetValueDefinedAt(constant1));

  // Verify that constant2 correctly reaches param1 via the second async-update.
  EXPECT_EQ(analysis.GetUniqueValueAt(subparam1),
            analysis.GetValueDefinedAt(constant2));

  EXPECT_THAT(analysis.GetValueSet(async_done).values(),
              UnorderedElementsAre(&analysis.GetValueDefinedAt(sub_add)));
}

TEST_P(HloDataflowAnalysisTest, LateBoundOutputDataflow) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

async_computation {
  p0 = f32[10] parameter(0)
  ROOT custom-call = f32[10] custom-call(p0), custom_call_target="foo"
}

ENTRY main {
  p = f32[10] parameter(0)
  async-start = ((f32[10]), (), s32[]) async-start(p), calls=async_computation
  async-update = ((f32[10]), f32[10], s32[]) async-update(async-start)
  ROOT async-done = f32[10] async-done(async-update)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  const HloInstruction* custom_call =
      FindInstruction(module_.get(), "custom-call");
  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  const HloValueSet& async_done_values = analysis.GetValueSet(async_done);
  const HloValue& cc_value = analysis.GetValueDefinedAt(custom_call);

  EXPECT_TRUE(absl::c_linear_search(async_done_values.values(), &cc_value));
}

TEST_P(HloDataflowAnalysisTest, AliasInfoPropagation) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

Subcomputation (param0: f32[]) -> f32[] {
  ROOT p0 = f32[] parameter(0)
}

ENTRY main {
  constant = f32[] constant(1)
  async-start = ((f32[]), (), s32[]) async-start(constant), calls=Subcomputation
  async-update = ((f32[]), f32[], s32[]) async-update(async-start)
  ROOT async-done = f32[] async-done(async-update)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  HloInstruction* async_start = FindInstruction(module_.get(), "async-start");
  HloInstruction* constant = FindInstruction(module_.get(), "constant");

  // Programmatically set output-to-operand aliasing on AsyncStart.
  auto* async_start_concrete = Cast<HloAsyncStartInstruction>(async_start);

  std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
  aliasing.push_back({ShapeIndex({0, 0}), {0, ShapeIndex({})}});
  async_start_concrete->set_output_to_operand_aliasing(aliasing);

  // Run HloAliasAnalysis
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module_.get(), &alias_info_));

  // Verify that constant and async-start at {0, 0} are in the same buffer!
  const HloBuffer& constant_buffer =
      alias_analysis->GetUniqueBufferAt(constant);
  const HloBuffer& async_start_buffer =
      alias_analysis->GetUniqueBufferAt(async_start, {0, 0});
  EXPECT_EQ(constant_buffer.id(), async_start_buffer.id());
}

TEST_P(HloDataflowAnalysisTest, AsyncStartValueSet) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

Subcomputation (param0: f32[]) -> f32[] {
  ROOT p0 = f32[] parameter(0)
}

ENTRY main {
  constant = f32[] constant(1)
  async-start = ((f32[]), (), s32[]) async-start(constant), calls=Subcomputation
  async-update = ((f32[]), f32[], s32[]) async-update(async-start)
  ROOT async-done = f32[] async-done(async-update)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  // Programmatically set output-to-operand aliasing on AsyncStart.
  HloInstruction* async_start_non_const =
      FindInstruction(module_.get(), "async-start");
  auto* async_start_concrete =
      Cast<HloAsyncStartInstruction>(async_start_non_const);

  std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
  aliasing.push_back({ShapeIndex({0, 0}), {0, ShapeIndex({})}});
  async_start_concrete->set_output_to_operand_aliasing(aliasing);

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");

  const HloValueSet& value_set = analysis.GetValueSet(async_start, {0, 0});

  EXPECT_EQ(value_set.values().size(), 1);
}

TEST_P(HloDataflowAnalysisTest, LateBoundOutputBufferDataflow) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

async_computation {
  p0 = f32[10] parameter(0)
  ROOT custom-call = f32[10] custom-call(p0), custom_call_target="foo"
}

ENTRY main {
  p = f32[10] parameter(0)
  async-start = ((f32[10]), (), s32[]) async-start(p), calls=async_computation
  async-update = ((f32[10]), f32[10], s32[]) async-update(async-start)
  ROOT async-done = f32[10] async-done(async-update)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  const HloValueSet& async_done_values = analysis.GetValueSet(async_done);

  EXPECT_FALSE(async_done_values.values().empty());
}

TEST_P(HloDataflowAnalysisTest, LateBoundNestedTupleOutputDataflow) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

async_computation {
  p0 = f32[10] parameter(0)
  ROOT tuple = (f32[10], f32[10]) tuple(p0, p0)
}

ENTRY main {
  p = f32[10] parameter(0)
  async-start = ((f32[10]), (), s32[]) async-start(p), calls=async_computation
  // The output shape starts empty {}, and gets bound later.
  async-update = ((f32[10]), (f32[10], f32[10]), s32[]) async-update(async-start)
  ROOT async-done = (f32[10], f32[10]) async-done(async-update)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  const HloDataflowAnalysis& analysis = RunAnalysis(GetParam());

  const HloInstruction* async_done =
      FindInstruction(module_.get(), "async-done");

  const HloValueSet& async_done_values_0 =
      analysis.GetValueSet(async_done, {0});

  const HloInstruction* async_start =
      FindInstruction(module_.get(), "async-start");
  LOG(ERROR) << "async_start shape: " << async_start->shape().ToString();

  LOG(ERROR) << "async_done_values_0: " << async_done_values_0.ToString();
  EXPECT_FALSE(async_done_values_0.values().empty());
}
TEST_P(HloDataflowAnalysisTest, DUSAndAsyncInLoop) {
  std::string hlo_text = R"hlo(
HloModule Module, is_scheduled=true

async_computation {
  p0 = f32[10] parameter(0)
  ROOT bitcast = f32[10] bitcast(p0)
}

body {
  state = (s32[], f32[10]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  val = f32[10] get-tuple-element(state), index=1

  one = s32[] constant(1)
  next_iter = s32[] add(iter, one)

  async-start = ((f32[10]), (), s32[]) async-start(val), calls=async_computation
  async-update = ((f32[10]), f32[10], s32[]) async-update(async-start)
  async-done = f32[10] async-done(async-update)

  updates = f32[2] constant({1, 2})
  start_index = s32[] constant(0)
  dus = f32[10] dynamic-update-slice(async-done, updates, start_index)

  ROOT next_state = (s32[], f32[10]) tuple(next_iter, dus)
}

condition {
  state = (s32[], f32[10]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(10)
  ROOT cond = pred[] compare(iter, limit), direction=LT
}

ENTRY main {
  iter_init = s32[] constant(0)
  val_init = f32[10] parameter(0)
  state_init = (s32[], f32[10]) tuple(iter_init, val_init)
  ROOT while = (s32[], f32[10]) while(state_init), condition=condition, body=body
}
)hlo";

  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  // Run Alias Analysis to trigger the crash.
  auto alias_analysis_or = HloAliasAnalysis::Run(module_.get(), &alias_info_);
  EXPECT_OK(alias_analysis_or.status());
}

TEST_F(HloDataflowAnalysisTest, DisableCallPropagationCrashesOnMixedCallers) {
  const char* hlo_text = R"(
HloModule module

subcomp {
  param = f32[] parameter(0)
  ROOT add = f32[] add(param, param)
}

while_cond {
  param = f32[] parameter(0)
  limit = f32[] constant(10.0)
  ROOT cond = pred[] compare(param, limit), direction=LT
}

ENTRY main {
  p0 = f32[] parameter(0)
  call = f32[] call(p0), to_apply=subcomp
  ROOT while = f32[] while(call), condition=while_cond, body=subcomp
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  EXPECT_DEATH(
      (void)HloDataflowAnalysis::Run(*module_, /*ssa_form=*/true,
                                     /*bitcast_defines_value=*/false,
                                     /*execution_threads=*/{},
                                     /*propagate_through_calls=*/false),
      "is_regular_call_computation");
}

TEST_F(HloDataflowAnalysisTest, DataflowCallArgumentToParameter) {
  const char* hlo_text = R"(
HloModule module

subcomp {
  param = f32[] parameter(0)
  ROOT add = f32[] add(param, param)
}

ENTRY main {
  const0 = f32[] constant(1.0)
  ROOT call = f32[] call(const0), to_apply=subcomp
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* const0 = FindInstruction(module_.get(), "const0");
  HloInstruction* param = FindInstruction(module_.get(), "param");

  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(param));
    const HloValueSet& param_value_set = analysis->GetValueSet(param);
    EXPECT_THAT(param_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(param)));
    EXPECT_THAT(param_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/true));
    EXPECT_FALSE(analysis->ValueIsDefinedAt(param));
    const HloValueSet& param_value_set = analysis->GetValueSet(param);
    EXPECT_THAT(param_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const0)));
  }
}

TEST_F(HloDataflowAnalysisTest, DataflowCalledComputationRootToCallResult) {
  const char* hlo_text = R"(
HloModule module

subcomp {
  param = f32[] parameter(0)
  ROOT add = f32[] add(param, param)
}

ENTRY main {
  const0 = f32[] constant(1.0)
  ROOT call = f32[] call(const0), to_apply=subcomp
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* call = FindInstruction(module_.get(), "call");
  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(call));
    const HloValueSet& call_value_set = analysis->GetValueSet(call);
    EXPECT_THAT(call_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(call)));
    EXPECT_THAT(
        call_value_set.values(),
        ::testing::Not(::testing::Contains(&analysis->GetValueDefinedAt(add))));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/true));
    EXPECT_FALSE(analysis->ValueIsDefinedAt(call));
    const HloValueSet& call_value_set = analysis->GetValueSet(call);
    EXPECT_THAT(call_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(add)));
  }
}

TEST_F(HloDataflowAnalysisTest, DataflowCallArgumentToCallResult) {
  const char* hlo_text = R"(
HloModule module

subcomp {
  ROOT param = f32[] parameter(0)
}

ENTRY main {
  const0 = f32[] constant(42.0)
  ROOT call = f32[] call(const0), to_apply=subcomp
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* const0 = FindInstruction(module_.get(), "const0");
  HloInstruction* call = FindInstruction(module_.get(), "call");

  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));
    const HloValueSet& call_value_set = analysis->GetValueSet(call);
    EXPECT_THAT(call_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/true));
    const HloValueSet& call_value_set = analysis->GetValueSet(call);
    EXPECT_THAT(call_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const0)));
  }
}

TEST_F(HloDataflowAnalysisTest,
       DataflowCallArgumentToCallResultSameFunctionCalledTwice) {
  const char* hlo_text = R"(
HloModule module

subcomp {
  ROOT param = f32[] parameter(0)
}

ENTRY main {
  const0 = f32[] constant(42.0)
  const1 = f32[] constant(43.0)
  call.0 = f32[] call(const0), to_apply=subcomp
  call.1 = f32[] call(const1), to_apply=subcomp
  ROOT add = f32[] add(call.0, call.1)
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* const0 = FindInstruction(module_.get(), "const0");
  HloInstruction* const1 = FindInstruction(module_.get(), "const1");
  HloInstruction* call0 = FindInstruction(module_.get(), "call.0");
  HloInstruction* call1 = FindInstruction(module_.get(), "call.1");

  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/false));
    const HloValueSet& call0_value_set = analysis->GetValueSet(call0);
    const HloValueSet& call1_value_set = analysis->GetValueSet(call1);
    EXPECT_THAT(call0_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
    EXPECT_THAT(call0_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const1))));
    EXPECT_THAT(call1_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
    EXPECT_THAT(call1_value_set.values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const1))));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(
                                            *module_, /*ssa_form=*/true,
                                            /*bitcast_defines_value=*/false,
                                            /*execution_threads=*/{},
                                            /*propagate_through_calls=*/true));
    const HloValueSet& call0_value_set = analysis->GetValueSet(call0);
    const HloValueSet& call1_value_set = analysis->GetValueSet(call1);
    EXPECT_THAT(call0_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const0)));
    EXPECT_THAT(call0_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const1)));
    EXPECT_THAT(call1_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const0)));
    EXPECT_THAT(call1_value_set.values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const1)));
  }
}

TEST_F(HloDataflowAnalysisTest, DisablePropagateThroughControlFlow) {
  const char* hlo_text = R"hlo(
HloModule module

callee {
  ROOT call_param = f32[] parameter(0)
}

while_cond {
  param = f32[] parameter(0)
  ROOT cond = pred[] constant(false)
}

while_body {
  param = f32[] parameter(0)
  ROOT add = f32[] add(param, param)
}

ENTRY main {
  const0 = f32[] constant(1.0)
  call_inst = f32[] call(const0), to_apply=callee
  ROOT while_inst = f32[] while(call_inst), condition=while_cond, body=while_body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* const0 = FindInstruction(module_.get(), "const0");
  HloInstruction* call_inst = FindInstruction(module_.get(), "call_inst");
  HloInstruction* call_param =
      module_->GetComputationWithName("callee")->parameter_instruction(0);
  HloInstruction* while_inst = FindInstruction(module_.get(), "while_inst");
  HloInstruction* body_param =
      module_->GetComputationWithName("while_body")->parameter_instruction(0);

  {
    ASSERT_OK_AND_ASSIGN(
        auto analysis,
        HloDataflowAnalysis::Run(
            *module_, /*ssa_form=*/false, /*bitcast_defines_value=*/false,
            /*execution_threads=*/{}, /*propagate_through_calls=*/false,
            /*precompute_uses=*/std::nullopt,
            /*propagate_through_control_flow=*/false));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(call_inst));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(call_param));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(while_inst));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(body_param));
    EXPECT_THAT(analysis->GetValueSet(body_param).values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
  }
  {
    ASSERT_OK_AND_ASSIGN(
        auto analysis,
        HloDataflowAnalysis::Run(
            *module_, /*ssa_form=*/false, /*bitcast_defines_value=*/false,
            /*execution_threads=*/{}, /*propagate_through_calls=*/true,
            /*precompute_uses=*/std::nullopt,
            /*propagate_through_control_flow=*/false));
    EXPECT_FALSE(analysis->ValueIsDefinedAt(call_inst));
    EXPECT_FALSE(analysis->ValueIsDefinedAt(call_param));
    EXPECT_THAT(analysis->GetValueSet(call_inst).values(),
                ::testing::Contains(&analysis->GetValueDefinedAt(const0)));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(while_inst));
    EXPECT_TRUE(analysis->ValueIsDefinedAt(body_param));
    EXPECT_THAT(analysis->GetValueSet(body_param).values(),
                ::testing::Not(
                    ::testing::Contains(&analysis->GetValueDefinedAt(const0))));
  }
}

TEST_F(HloDataflowAnalysisTest,
       DisablePropagateThroughCallsAndControlFlowMixedCallContexts) {
  const char* hlo_text = R"hlo(
HloModule module

shared_callee {
  param = f32[] parameter(0)
  ROOT neg = f32[] negate(param)
}

false_branch {
  param = f32[] parameter(0)
  ROOT id = f32[] copy(param)
}

async_comp {
  param = f32[] parameter(0)
  ROOT neg = f32[] negate(param)
}

ENTRY main {
  const0 = f32[] constant(1.0)
  pred0 = pred[] constant(true)
  tup = (f32[]) tuple(const0)
  gte = f32[] get-tuple-element(tup), index=0
  mapped = f32[] map(gte), to_apply=shared_callee
  called = f32[] call(gte), to_apply=shared_callee
  cond = f32[] conditional(pred0, gte, called), true_computation=shared_callee, false_computation=false_branch
  async_start = ((f32[]), f32[], u32[]) async-start(cond), calls=async_comp
  async_update = ((f32[]), f32[], u32[]) async-update(async_start)
  ROOT async_done = f32[] async-done(async_update)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* const0 = FindInstruction(module_.get(), "const0");
  HloInstruction* gte = FindInstruction(module_.get(), "gte");
  HloInstruction* called = FindInstruction(module_.get(), "called");
  HloInstruction* cond = FindInstruction(module_.get(), "cond");
  HloInstruction* async_start = FindInstruction(module_.get(), "async_start");
  HloInstruction* async_done = FindInstruction(module_.get(), "async_done");
  HloInstruction* shared_param =
      module_->GetComputationWithName("shared_callee")
          ->parameter_instruction(0);
  HloInstruction* false_param =
      module_->GetComputationWithName("false_branch")->parameter_instruction(0);
  HloInstruction* async_param =
      module_->GetComputationWithName("async_comp")->parameter_instruction(0);

  ASSERT_OK_AND_ASSIGN(
      auto analysis,
      HloDataflowAnalysis::Run(
          *module_, /*ssa_form=*/false, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/false,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/false));
  EXPECT_EQ(&analysis->GetUniqueValueAt(gte),
            &analysis->GetValueDefinedAt(const0));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(shared_param));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(false_param));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(async_param));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(called));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(cond));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(async_start, {1}));
  EXPECT_EQ(&analysis->GetUniqueValueAt(async_done),
            &analysis->GetValueDefinedAt(async_start, {1}));
}

TEST_F(HloDataflowAnalysisTest, CallMarkerCustomCalls) {
  const char* hlo_text = R"hlo(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  before = (f32[4], f32[4]) custom-call(p0, p1), custom_call_target="__xla_internal_call_marker_before"
  gte0 = f32[4] get-tuple-element(before), index=0
  gte1 = f32[4] get-tuple-element(before), index=1
  add = f32[4] add(gte0, gte1)
  ROOT after = f32[4] custom-call(add), custom_call_target="__xla_internal_call_marker_after"
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  HloInstruction* p0 = FindInstruction(module_.get(), "p0");
  HloInstruction* p1 = FindInstruction(module_.get(), "p1");
  HloInstruction* before = FindInstruction(module_.get(), "before");
  HloInstruction* add = FindInstruction(module_.get(), "add");
  HloInstruction* after = FindInstruction(module_.get(), "after");

  ASSERT_OK_AND_ASSIGN(auto analysis, HloDataflowAnalysis::Run(*module_));
  EXPECT_TRUE(analysis->ValueIsDefinedAt(before, {}));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(before, {0}));
  EXPECT_EQ(&analysis->GetUniqueValueAt(before, {0}),
            &analysis->GetValueDefinedAt(p0));
  EXPECT_EQ(&analysis->GetUniqueValueAt(before, {1}),
            &analysis->GetValueDefinedAt(p1));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(after));
  EXPECT_EQ(&analysis->GetUniqueValueAt(after),
            &analysis->GetValueDefinedAt(add));
}

class TagPropagation final : public HloDataflowPropagation {
 public:
  explicit TagPropagation(const HloDataflowAnalysis* analysis)
      : HloDataflowPropagation(analysis) {}

  void SetTag(const HloInstruction* inst, const ShapeIndex& index, int tag) {
    for (const HloValue* val :
         dataflow_analysis().GetValueSet(inst, index).values()) {
      tags_[val->id()] = tag;
    }
  }

  std::optional<int> GetTag(const HloInstruction* inst,
                            const ShapeIndex& index = {}) const {
    std::optional<int> result;
    for (const HloValue* val :
         dataflow_analysis().GetValueSet(inst, index).values()) {
      auto it = tags_.find(val->id());
      if (it == tags_.end()) {
        return std::nullopt;
      }
      if (result.has_value() && *result != it->second) {
        return std::nullopt;
      }
      result = it->second;
    }
    return result;
  }

 protected:
  bool HasValueAt(const HloInstruction* instruction,
                  const ShapeIndex& index) const override {
    return GetTag(instruction, index).has_value();
  }

  absl::Status PropagateAcrossEdge(const HloInstruction* src_instruction,
                                   const ShapeIndex& src_index,
                                   const HloInstruction* dst_instruction,
                                   const ShapeIndex& dst_index,
                                   bool allow_override,
                                   bool* changed) override {
    std::optional<int> src_tag = GetTag(src_instruction, src_index);
    if (!src_tag.has_value()) {
      return absl::OkStatus();
    }
    for (const HloValue* val :
         dataflow_analysis().GetValueSet(dst_instruction, dst_index).values()) {
      auto it = tags_.find(val->id());
      if (it == tags_.end() || (allow_override && it->second != *src_tag)) {
        tags_[val->id()] = *src_tag;
        if (changed != nullptr) {
          *changed = true;
        }
      }
    }
    return absl::OkStatus();
  }

 private:
  absl::flat_hash_map<HloValue::Id, int> tags_;
};

TEST_F(HloDataflowAnalysisTest, DataflowPropagationCallBoundaries) {
  const char* hlo_text = R"hlo(
HloModule module

callee {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT sum = f32[4] add(p0, p1)
}

true_branch {
  ROOT tp = f32[4] parameter(0)
}

false_branch {
  ROOT fp = f32[4] parameter(0)
}

while_cond {
  wp = f32[4] parameter(0)
  ROOT c = pred[] constant(false)
}

while_body {
  wbp = f32[4] parameter(0)
  ROOT wbs = f32[4] negate(wbp)
}

async_comp {
  ap = f32[4] parameter(0)
  ROOT aneg = f32[4] negate(ap)
}

fused_comp {
  fp0 = f32[4] parameter(0)
  ROOT fneg = f32[4] negate(fp0)
}

ENTRY main {
  x = f32[4] parameter(0)
  y = f32[4] parameter(1)
  pred_val = pred[] parameter(2)
  call_inst = f32[4] call(x, y), to_apply=callee
  cond_inst = f32[4] conditional(pred_val, call_inst, y), true_computation=true_branch, false_computation=false_branch
  while_inst = f32[4] while(cond_inst), condition=while_cond, body=while_body
  async_start = ((f32[4]), f32[4], u32[]) async-start(while_inst), calls=async_comp
  async_done = f32[4] async-done(async_start)
  ROOT fusion_inst = f32[4] fusion(async_done), kind=kLoop, calls=fused_comp
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  HloInstruction* call_inst = FindInstruction(module_.get(), "call_inst");
  HloInstruction* cond_inst = FindInstruction(module_.get(), "cond_inst");
  HloInstruction* while_inst = FindInstruction(module_.get(), "while_inst");
  HloInstruction* async_start = FindInstruction(module_.get(), "async_start");
  HloInstruction* fusion_inst = FindInstruction(module_.get(), "fusion_inst");

  std::vector<HloInstruction*> called_params;
  HloDataflowPropagation::ForEachCalledParameter(
      call_inst, 1,
      [&](HloInstruction* param) { called_params.push_back(param); });
  EXPECT_THAT(
      called_params,
      ::testing::ElementsAre(
          module_->GetComputationWithName("callee")->parameter_instruction(1)));

  called_params.clear();
  HloDataflowPropagation::ForEachCalledParameter(
      cond_inst, 0,
      [&](HloInstruction* param) { called_params.push_back(param); });
  EXPECT_TRUE(called_params.empty());

  HloDataflowPropagation::ForEachCalledParameter(
      cond_inst, 2,
      [&](HloInstruction* param) { called_params.push_back(param); });
  EXPECT_THAT(called_params, ::testing::ElementsAre(
                                 module_->GetComputationWithName("false_branch")
                                     ->parameter_instruction(0)));

  called_params.clear();
  HloDataflowPropagation::ForEachCalledParameter(
      while_inst, 0,
      [&](HloInstruction* param) { called_params.push_back(param); });
  EXPECT_THAT(called_params, ::testing::ElementsAre(
                                 module_->GetComputationWithName("while_cond")
                                     ->parameter_instruction(0),
                                 module_->GetComputationWithName("while_body")
                                     ->parameter_instruction(0)));

  HloDataflowPropagation::ForEachCallBoundary(
      async_start, [&](const HloCallBoundary& boundary) {
        EXPECT_EQ(boundary.CallerOutputIndex({}), ShapeIndex({1}));
        EXPECT_EQ(boundary.CalleeRootIndex({1}),
                  std::optional<ShapeIndex>(ShapeIndex{}));
        EXPECT_EQ(boundary.CalleeRootIndex({0}), std::nullopt);
      });

  int fusion_boundaries = 0;
  HloDataflowPropagation::ForEachCallBoundary(
      fusion_inst, [&](const HloCallBoundary&) { ++fusion_boundaries; });
  EXPECT_EQ(fusion_boundaries, 1);
  HloDataflowPropagation::ForEachCallBoundary(
      fusion_inst, [&](const HloCallBoundary&) { ++fusion_boundaries; },
      HloCallBoundaryOptions(/*include_calls_in=*/true,
                             /*include_control_flow_in=*/true,
                             /*include_fusions_in=*/false));
  EXPECT_EQ(fusion_boundaries, 1);

  std::vector<const HloInstruction*> while_boundary_insts;
  HloDataflowPropagation::ForEachWhileBoundaryInstruction(
      while_inst, [&](const HloInstruction* inst) {
        while_boundary_insts.push_back(inst);
      });
  EXPECT_EQ(while_boundary_insts.size(), 5);

  HloInstruction* x = FindInstruction(module_.get(), "x");
  std::vector<HloComputation*> computations =
      module_->MakeComputationPostOrder();
  for (bool propagate_through_calls : {false, true}) {
    for (bool propagate_through_control_flow : {false, true}) {
      ASSERT_OK_AND_ASSIGN(
          auto analysis,
          HloDataflowAnalysis::Run(
              *module_, /*ssa_form=*/false, /*bitcast_defines_value=*/false,
              /*execution_threads=*/{}, propagate_through_calls,
              /*precompute_uses=*/std::nullopt,
              propagate_through_control_flow));

      TagPropagation prop(analysis.get());
      prop.SetTag(x, {}, 42);
      ASSERT_OK(prop.Run(computations));
      EXPECT_EQ(prop.GetTag(module_->GetComputationWithName("callee")
                                ->parameter_instruction(0)),
                42);
    }
  }
}

TEST_F(HloDataflowAnalysisTest, PropagateForValueCachesHighFanoutUsers) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule wide_tuple_prop

callee {
  p = (f32[], f32[], f32[]) parameter(0)
  ROOT g0 = f32[] get-tuple-element(p), index=0
}

while_cond {
  p = (f32[], f32[], f32[]) parameter(0)
  ROOT c = pred[] constant(false)
}

while_body {
  ROOT p = (f32[], f32[], f32[]) parameter(0)
}

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  wide = (f32[], f32[], f32[]) tuple(p0, p1, p2)
  call_inst = f32[] call(wide), to_apply=callee
  while_inst = (f32[], f32[], f32[]) while(wide),
      condition=while_cond, body=while_body
  local_wide = (f32[], f32[], f32[]) tuple(p0, p1, p2)
  ROOT out = (f32[], (f32[], f32[], f32[]), (f32[], f32[], f32[]))
      tuple(call_inst, while_inst, local_wide)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));

  HloComputation* entry = module_->entry_computation();
  HloInstruction* wide = FindInstruction(module_.get(), "wide");
  HloInstruction* local_wide = FindInstruction(module_.get(), "local_wide");
  // Add >8 non-call users so both tuples exercise the user-list cache.
  for (int i = 0; i < 9; ++i) {
    entry->AddInstruction(HloInstruction::CreateGetTupleElement(wide, i % 3));
    entry->AddInstruction(
        HloInstruction::CreateGetTupleElement(local_wide, i % 3));
  }

  auto run_analysis = [&]() {
    return HloDataflowAnalysis::Run(*module_, /*ssa_form=*/false,
                                    /*bitcast_defines_value=*/false,
                                    /*execution_threads=*/{},
                                    /*propagate_through_calls=*/false,
                                    /*precompute_uses=*/std::nullopt,
                                    /*propagate_through_control_flow=*/false);
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis,
                       run_analysis());
  TagPropagation prop(analysis.get());
  HloInstruction* callee_param =
      module_->GetComputationWithName("callee")->parameter_instruction(0);
  HloInstruction* while_body_param =
      module_->GetComputationWithName("while_body")->parameter_instruction(0);
  HloInstruction* while_inst = FindInstruction(module_.get(), "while_inst");

  // Two values populate and then hit the cache on `wide` and `local_wide`.
  for (int64_t i = 0; i < 2; ++i) {
    HloInstruction* param = entry->parameter_instruction(i);
    const int tag = 100 + static_cast<int>(i);
    prop.SetTag(param, {}, tag);
    ASSERT_OK(prop.PropagateForValue(analysis->GetUniqueValueAt(param)));
    EXPECT_EQ(prop.GetTag(callee_param, {i}), tag);
    EXPECT_EQ(prop.GetTag(while_body_param, {i}), tag);
    EXPECT_EQ(prop.GetTag(while_inst, {i}), tag);
  }

  // Re-binding a fresh analysis invalidates cached call-boundary user lists.
  HloInstruction* p2 = entry->parameter_instruction(2);
  HloComputation* extra_callee = module_->AddEmbeddedComputation(
      module_->GetComputationWithName("callee")->Clone("extra_callee"));
  entry->AddInstruction(
      HloInstruction::CreateCall(p2->shape(), {wide}, extra_callee));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloDataflowAnalysis> analysis2,
                       run_analysis());
  prop.set_dataflow_analysis(analysis2.get());
  prop.SetTag(p2, {}, 200);
  ASSERT_OK(prop.PropagateForValue(analysis2->GetUniqueValueAt(p2)));
  EXPECT_EQ(prop.GetTag(callee_param, {2}), 200);
  EXPECT_EQ(prop.GetTag(extra_callee->parameter_instruction(0), {2}), 200);
  EXPECT_EQ(prop.GetTag(while_body_param, {2}), 200);
  EXPECT_EQ(prop.GetTag(while_inst, {2}), 200);
}

TEST_F(HloDataflowAnalysisTest,
       ForEachCallBoundaryRespectsOptionsAndExecutionThreads) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule boundary_options_threads

callee_main {
  ROOT p = f32[4] parameter(0)
}

async_aux {
  ROOT p = f32[4] parameter(0)
}, execution_thread="aux"

ENTRY main {
  x = f32[4] parameter(0)
  called = f32[4] call(x), to_apply=callee_main
  async_start = ((f32[4]), f32[4], u32[]) async-start(called),
      async_execution_thread="aux", calls=async_aux
  async_done = f32[4] async-done(async_start)
  ROOT out = f32[4] add(called, async_done)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));

  HloInstruction* called = FindInstruction(module_.get(), "called");
  HloInstruction* async_start = FindInstruction(module_.get(), "async_start");
  HloInstruction* out = FindInstruction(module_.get(), "out");

  auto count_boundaries = [](const HloInstruction* inst,
                             const HloCallBoundaryOptions& options) {
    int count = 0;
    HloDataflowPropagation::ForEachCallBoundary(
        inst, [&](const HloCallBoundary&) { ++count; }, options);
    return count;
  };

  EXPECT_EQ(count_boundaries(out, HloCallBoundaryOptions()), 0);
  EXPECT_EQ(count_boundaries(called, HloCallBoundaryOptions(
                                         /*include_calls_in=*/false,
                                         /*include_control_flow_in=*/true,
                                         /*include_fusions_in=*/true)),
            0);
  EXPECT_EQ(count_boundaries(async_start, HloCallBoundaryOptions(
                                              /*include_calls_in=*/true,
                                              /*include_control_flow_in=*/false,
                                              /*include_fusions_in=*/true)),
            0);

  auto with_threads =
      [](const absl::flat_hash_set<absl::string_view>& threads) {
        return HloCallBoundaryOptions(/*include_calls_in=*/true,
                                      /*include_control_flow_in=*/true,
                                      /*include_fusions_in=*/true,
                                      /*include_associative_scans_in=*/true,
                                      /*execution_threads_in=*/&threads);
      };

  absl::flat_hash_set<absl::string_view> empty_threads;
  EXPECT_EQ(count_boundaries(async_start, with_threads(empty_threads)), 1);

  absl::flat_hash_set<absl::string_view> main_only = {"main"};
  EXPECT_EQ(count_boundaries(called, with_threads(main_only)), 1);
  EXPECT_EQ(count_boundaries(async_start, with_threads(main_only)), 0);

  absl::flat_hash_set<absl::string_view> aux_only = {"aux"};
  EXPECT_EQ(count_boundaries(called, with_threads(aux_only)), 0);

  absl::flat_hash_set<absl::string_view> main_and_aux = {"main", "aux"};
  EXPECT_EQ(count_boundaries(async_start, with_threads(main_and_aux)), 1);
}

TEST_P(HloDataflowAnalysisTest, LateBoundAsyncStartWrappingDynamicUpdateSlice) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule late_bound_async_dus

dus_wrapped {
  dst = f32[2,4]{1,0} parameter(0)
  upd = f32[1,4]{1,0} parameter(1)
  idx = s32[] parameter(2)
  ROOT updated = f32[2,4]{1,0} dynamic-update-slice(dst, upd, idx, idx)
}

ENTRY main {
  dst = f32[2,4]{1,0} parameter(0)
  upd = f32[1,4]{1,0} parameter(1)
  c0 = s32[] constant(0)
  start = ((), (), (f32[2,4]{1,0})) async-start(), calls=dus_wrapped
  update = ((f32[2,4]{1,0}, f32[1,4]{1,0}, s32[]), f32[2,4]{1,0}, (f32[2,4]{1,0})) async-update(start, dst, upd, c0)
  ROOT done = f32[2,4]{1,0} async-done(update)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(kHlo));
  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);
  const HloInstruction* start = FindInstruction(module_.get(), "start");
  const HloInstruction* updated = FindInstruction(module_.get(), "updated");
  const HloInstruction* root = module_->entry_computation()->root_instruction();
  EXPECT_THAT(HloValuesAt(start, /*index=*/{1}),
              ElementsAre(&analysis.GetValueDefinedAt(start, /*index=*/{1})));
  EXPECT_THAT(HloValuesAt(root),
              ElementsAre(&analysis.GetValueDefinedAt(updated)));
}

// An async-start wrapping dynamic-update-slice writes into its destination in
// place, so its output {1} holds the destination operand rather than the
// wrapped root. Otherwise a loop-carried start feeds the wrapped result back
// into the shared destination parameter, which then has two values and breaks
// in place aliasing.
TEST_P(HloDataflowAnalysisTest,
       AsyncStartWrappingDynamicUpdateSliceForwardsDestination) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule async_dus

dus_wrapped {
  dst = f32[2,4]{1,0} parameter(0)
  upd = f32[1,4]{1,0} parameter(1)
  idx = s32[] parameter(2)
  ROOT updated = f32[2,4]{1,0} dynamic-update-slice(dst, upd, idx, idx)
}

ENTRY main {
  dst = f32[2,4]{1,0} parameter(0)
  upd = f32[1,4]{1,0} parameter(1)
  c0 = s32[] constant(0)
  start = ((f32[2,4]{1,0}, f32[1,4]{1,0}, s32[]), f32[2,4]{1,0}, s32[]) async-start(dst, upd, c0), calls=dus_wrapped
  ROOT done = f32[2,4]{1,0} async-done(start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(kHlo));
  bool ssa_form = GetParam();
  const HloDataflowAnalysis& analysis = RunAnalysis(ssa_form);
  const HloInstruction* dst =
      module_->entry_computation()->parameter_instruction(0);
  const HloInstruction* start = FindInstruction(module_.get(), "start");
  EXPECT_THAT(HloValuesAt(start, /*index=*/{1}),
              ElementsAre(&analysis.GetValueDefinedAt(dst)));
}

// Verifies that configuring `is_passthrough` forwards operand values across
// stacked, unused, and root passthrough custom calls while filtering non root
// passthroughs out of HloValue::GetUses (including across wide tuple user lists
// via UseCache::NestedValueUsers) and unwrapping passthrough operands in
// CanShareOperandBufferWithUser and CanShareOperandValueBufferWithUser.
TEST_F(HloDataflowAnalysisTest,
       PassthroughPredicateForwardsValuesAndFiltersUses) {
  absl::string_view hlo_str = R"(
HloModule PassthroughTest

callee {
  cp = f32[8] parameter(0)
  neg_cp = f32[8] negate(cp)
  ROOT m_callee = f32[8] custom-call(neg_cp), custom_call_target="passthrough"
}

inplace_fus_comp {
  fp0 = f32[8] parameter(0)
  fp1 = f32[8] parameter(1)
  fu = f32[2] parameter(2)
  fidx = s32[] parameter(3)
  fdus = f32[8] dynamic-update-slice(fp0, fu, fidx)
  fneg = f32[8] negate(fp1)
  ROOT fout = (f32[8], f32[8]) tuple(fdus, fneg)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p_call = f32[8] parameter(1)
  u = f32[2] parameter(2)
  c0 = f32[8] constant({0, 1, 2, 3, 4, 5, 6, 7})
  z = s32[] constant(0)
  a = f32[8] add(p0, p0)
  m1 = f32[8] custom-call(a), custom_call_target="passthrough"
  m2 = f32[8] custom-call(m1), custom_call_target="passthrough"
  unused_m = f32[8] custom-call(a), custom_call_target="passthrough",
      custom_call_has_side_effect=true
  tanh_a = f32[8] tanh(m2)
  mc = f32[8] custom-call(c0), custom_call_target="passthrough"
  neg_c = f32[8] negate(mc)
  msort = f32[8] custom-call(a), custom_call_target="passthrough"
  sorted = f32[8] sort(msort), dimensions={0}, to_apply={
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT lt = pred[] compare(lhs, rhs), direction=LT
  }
  mdus0 = f32[8] custom-call(a), custom_call_target="passthrough"
  mdus1 = f32[8] custom-call(a), custom_call_target="passthrough"
  dus_same = f32[8] dynamic-update-slice(mdus0, mdus1, z)
  dus_disjoint = f32[8] dynamic-update-slice(a, mdus1, z),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  fus_inplace = (f32[8], f32[8]) fusion(mdus0, mdus1, u, z),
      kind=kLoop, calls=inplace_fus_comp
  called = f32[8] call(p_call), to_apply=callee
  out_tuple = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8], (f32[8], f32[8]))
      tuple(tanh_a, neg_c, sorted, dus_same, dus_disjoint, called, fus_inplace)
  gte0 = f32[8] get-tuple-element(out_tuple), index=0
  gte1 = f32[8] get-tuple-element(out_tuple), index=1
  gte2 = f32[8] get-tuple-element(out_tuple), index=2
  gte3 = f32[8] get-tuple-element(out_tuple), index=3
  gte4 = f32[8] get-tuple-element(out_tuple), index=4
  gte5 = f32[8] get-tuple-element(out_tuple), index=5
  nonroot_tup_m0 = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8],
                    (f32[8], f32[8]))
      custom-call(out_tuple), custom_call_target="passthrough",
      custom_call_has_side_effect=true
  nonroot_tup_m1 = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8],
                    (f32[8], f32[8]))
      custom-call(out_tuple), custom_call_target="passthrough",
      custom_call_has_side_effect=true
  nonroot_tup_m2 = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8],
                    (f32[8], f32[8]))
      custom-call(out_tuple), custom_call_target="passthrough",
      custom_call_has_side_effect=true
  ROOT root_m = (f32[8], f32[8], f32[8], f32[8], f32[8], f32[8],
                 (f32[8], f32[8]))
      custom-call(out_tuple), custom_call_target="passthrough"
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_str));
  auto is_passthrough = [](const HloInstruction* inst) {
    return inst->IsCustomCall("passthrough");
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis,
      HloDataflowAnalysis::Run(
          *module_, /*ssa_form=*/true, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true, is_passthrough));

  HloInstruction* a = FindInstruction(module_.get(), "a");
  HloInstruction* p_call = FindInstruction(module_.get(), "p_call");
  HloInstruction* m1 = FindInstruction(module_.get(), "m1");
  HloInstruction* m2 = FindInstruction(module_.get(), "m2");
  HloInstruction* unused_m = FindInstruction(module_.get(), "unused_m");
  HloInstruction* tanh_a = FindInstruction(module_.get(), "tanh_a");
  HloInstruction* mc = FindInstruction(module_.get(), "mc");
  HloInstruction* neg_c = FindInstruction(module_.get(), "neg_c");
  HloInstruction* msort = FindInstruction(module_.get(), "msort");
  HloInstruction* sorted = FindInstruction(module_.get(), "sorted");
  HloInstruction* mdus0 = FindInstruction(module_.get(), "mdus0");
  HloInstruction* mdus1 = FindInstruction(module_.get(), "mdus1");
  HloInstruction* dus_same = FindInstruction(module_.get(), "dus_same");
  HloInstruction* dus_disjoint = FindInstruction(module_.get(), "dus_disjoint");
  HloInstruction* fus_inplace = FindInstruction(module_.get(), "fus_inplace");
  HloInstruction* called = FindInstruction(module_.get(), "called");
  HloInstruction* out_tuple = FindInstruction(module_.get(), "out_tuple");
  HloInstruction* nonroot_tup_m0 =
      FindInstruction(module_.get(), "nonroot_tup_m0");
  HloInstruction* root_m = FindInstruction(module_.get(), "root_m");

  EXPECT_TRUE(analysis->ValueIsDefinedAt(a));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(m1));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(m2));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(unused_m));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(root_m, {}));
  EXPECT_FALSE(analysis->ValueIsDefinedAt(root_m, {0}));

  const HloValue& val_a = analysis->GetValueDefinedAt(a);
  EXPECT_EQ(&analysis->GetUniqueValueAt(m2), &val_a);
  EXPECT_THAT(val_a.GetUses(),
              UnorderedElementsAre(
                  HloUse{tanh_a, 0, {}}, HloUse{sorted, 0, {}},
                  HloUse{dus_same, 0, {}}, HloUse{dus_same, 1, {}},
                  HloUse{dus_disjoint, 0, {}}, HloUse{dus_disjoint, 1, {}},
                  HloUse{fus_inplace, 0, {}}, HloUse{fus_inplace, 1, {}}));

  // `out_tuple` has 10 users (> kMaxUsersToScan = 8); non root tuple
  // passthroughs (`nonroot_tup_m0..2`) are filtered out by
  // UseCache::NestedValueUsers while `root_m` is kept as the computation root.
  const HloValue& val_tanh = analysis->GetValueDefinedAt(tanh_a);
  EXPECT_TRUE(val_tanh.live_out_of_module());
  EXPECT_THAT(val_tanh.GetUses(), ElementsAre(HloUse{root_m, 0, {0}}));
  EXPECT_EQ(&analysis->GetUniqueValueAt(root_m, {}),
            &analysis->GetValueDefinedAt(out_tuple, {}));

  AliasInfo alias_info;
  // Unwraps passthrough around a constant: constants cannot share buffers.
  EXPECT_FALSE(
      analysis->CanShareOperandBufferWithUser(mc, {}, neg_c, {}, &alias_info));
  // Unwraps passthrough chain to detect that `a` has multiple users, so `sort`
  // cannot share `a`'s buffer in place.
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(msort, {}, sorted, {},
                                                       &alias_info));
  // Unwraps distinct passthrough operands (`mdus0`, `mdus1`) to detect that
  // `dus_same` and `fus_inplace` read the same underlying producer `a` in two
  // operand slots.
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(mdus0, {}, dus_same, {},
                                                       &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(mdus1, {}, dus_same, {},
                                                       &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(mdus0, {}, fus_inplace,
                                                       {0}, &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(mdus1, {}, fus_inplace,
                                                       {0}, &alias_info));
  // When `xla_disjoint_read_write_regions` is set, both the direct in place
  // operand (`a`) and the passthrough operand (`mdus1`) can share with
  // `dus_disjoint`.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(a, {}, dus_disjoint, {},
                                                      &alias_info));
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(mdus1, {}, dus_disjoint,
                                                      {}, &alias_info));
  // Unwraps `m_callee` on `callee`'s root so `kCall` sees the elementwise root.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(p_call, {}, called, {},
                                                      &alias_info));
  // Tuple passthroughs only share buffers at matching tuple indices, and
  // non root passthroughs return false from CanShareOperandValueBufferWithUser.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(out_tuple, {0}, root_m,
                                                      {0}, &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(out_tuple, {0}, root_m,
                                                       {1}, &alias_info));
  EXPECT_TRUE(analysis->CanShareOperandValueBufferWithUser(val_tanh, root_m,
                                                           {0}, &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandValueBufferWithUser(val_tanh, root_m,
                                                            {1}, &alias_info));
  EXPECT_FALSE(analysis->CanShareOperandValueBufferWithUser(
      val_tanh, nonroot_tup_m0, {0}, &alias_info));
}

// Verifies loop-crossing `async-start` / `async-update` / `async-done` value
// forwarding across passthroughs on the async chain operands.
TEST_F(HloDataflowAnalysisTest, PassthroughUnwrapsLoopCrossingAsync) {
  absl::string_view async_hlo = R"(
HloModule AsyncLoopCrossingPassthrough

async_dus_comp {
  p0 = f32[8] parameter(0)
  u = f32[2] parameter(1)
  c0 = s32[] constant(0)
  ROOT dus = f32[8] dynamic-update-slice(p0, u, c0)
}, execution_thread="parallel"

body {
  state = (((f32[8], f32[2]), f32[8])) parameter(0)
  prev_chain = ((f32[8], f32[2]), f32[8]) get-tuple-element(state),
      index=0
  m_upd = ((f32[8], f32[2]), f32[8]) custom-call(prev_chain),
      custom_call_target="Sharding"
  upd = ((f32[8], f32[2]), f32[8]) async-update(m_upd),
      async_execution_thread="parallel", calls=async_dus_comp
  ROOT next = (((f32[8], f32[2]), f32[8])) tuple(upd)
}

cond {
  state = (((f32[8], f32[2]), f32[8])) parameter(0)
  ROOT done_pred = pred[] constant(false)
}

ENTRY main {
  p = f32[8] parameter(0)
  u = f32[2] parameter(1)
  start = ((f32[8], f32[2]), f32[8]) async-start(p, u),
      async_execution_thread="parallel", calls=async_dus_comp
  init = (((f32[8], f32[2]), f32[8])) tuple(start)
  loop = (((f32[8], f32[2]), f32[8])) while(init),
      condition=cond, body=body
  loop_chain = ((f32[8], f32[2]), f32[8]) get-tuple-element(loop),
      index=0
  m_done = ((f32[8], f32[2]), f32[8]) custom-call(loop_chain),
      custom_call_target="Sharding"
  ROOT done = f32[8] async-done(m_done),
      async_execution_thread="parallel", calls=async_dus_comp
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> async_mod,
                       ParseAndReturnVerifiedModule(async_hlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> async_analysis,
      HloDataflowAnalysis::Run(
          *async_mod, /*ssa_form=*/false, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true,
          [](const HloInstruction* inst) {
            return inst->IsCustomCall("Sharding");
          }));
  HloInstruction* p = FindInstruction(async_mod.get(), "p");
  HloInstruction* start = FindInstruction(async_mod.get(), "start");
  HloInstruction* upd = FindInstruction(async_mod.get(), "upd");
  HloInstruction* done = FindInstruction(async_mod.get(), "done");
  const HloValue& p_val = async_analysis->GetValueDefinedAt(p);
  EXPECT_EQ(&async_analysis->GetUniqueValueAt(start, {1}), &p_val);
  EXPECT_EQ(&async_analysis->GetUniqueValueAt(upd, {1}), &p_val);
  EXPECT_EQ(&async_analysis->GetUniqueValueAt(done, {}), &p_val);
}

// Verifies custom AliasInfo::MayAlias handling when multiple operand slots
// unwrap through passthroughs to the same producer.
TEST_F(HloDataflowAnalysisTest, PassthroughCustomMayAliasMultiSlot) {
  class TestMayAliasInfo : public AliasInfo {
   public:
    std::optional<bool> MayAlias(const HloInstruction* operand,
                                 const ShapeIndex& operand_index,
                                 const HloInstruction* user,
                                 const ShapeIndex& user_index) const override {
      if (user->opcode() == HloOpcode::kAllReduce) {
        return user->OperandIndices(operand).size() == 1;
      }
      if (user->IsCustomCall("nullopt_then_false")) {
        if (user->operand(1) == operand) {
          return false;
        }
        return std::nullopt;
      }
      if (user->name() == "cond_shape_diff" ||
          (user->name() == "async_disjoint_start" &&
           user_index == ShapeIndex{1})) {
        return true;
      }
      if (user->opcode() == HloOpcode::kFusion && !user->IsCustomFusion()) {
        return absl::c_all_of(
            user->OperandIndices(operand), [&](int64_t op_num) {
              return op_num == 0 || user->name() == "fus_both_ok";
            });
      }
      return std::nullopt;
    }
  };

  absl::string_view alias_hlo = R"(
HloModule PassthroughCustomMayAliasMultiSlot

sum {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

fus_both_ok_comp {
  p0 = f32[8]{0:S(1)} parameter(0)
  p1 = f32[8]{0:S(1)} parameter(1)
  ROOT add = f32[8]{0:S(1)} add(p0, p1)
}

fus_second_bad_comp {
  p0 = f32[8]{0:S(1)} parameter(0)
  p1 = f32[8]{0:S(1)} parameter(1)
  ROOT sub = f32[8]{0:S(1)} subtract(p0, p1)
}

cond_true_comp {
  cp = f32[8]{0} parameter(0)
  ROOT neg = f32[8]{0} negate(cp)
}

cond_false_comp {
  cp = f32[8]{0} parameter(0)
  ROOT exp = f32[8]{0} exponential(cp)
}

cond_true_2d_comp {
  cp = f32[8]{0} parameter(0)
  ROOT bc = f32[2,4]{1,0} bitcast(cp)
}

cond_false_2d_comp {
  cp = f32[8]{0} parameter(0)
  neg = f32[8]{0} negate(cp)
  ROOT bc = f32[2,4]{1,0} bitcast(neg)
}

async_disjoint_comp {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  ROOT disjoint_op = f32[2,4]{1,0} custom-call(p0, p1),
      custom_call_target="disjoint_kernel",
      frontend_attributes={xla_disjoint_read_write_regions="true"}
}, execution_thread="parallel"

ENTRY main {
  a = f32[8]{0} parameter(0)
  b = f32[8]{0} parameter(1)
  a_s1 = f32[8]{0:S(1)} parameter(2)
  pred_in = pred[] parameter(3)
  m0 = f32[8]{0} custom-call(a), custom_call_target="passthrough"
  m1 = f32[8]{0} custom-call(a), custom_call_target="passthrough"
  add_wrapped = f32[8]{0} add(m0, m1)
  add_unwrapped = f32[8]{0} add(b, b)
  cond_wrapped = f32[8]{0} conditional(pred_in, m0, m1),
      true_computation=cond_true_comp, false_computation=cond_false_comp
  cond_shape_diff = f32[2,4]{1,0} conditional(pred_in, m0, m1),
      true_computation=cond_true_2d_comp, false_computation=cond_false_2d_comp
  veto_second = f32[8]{0} custom-call(m0, m1),
      custom_call_target="nullopt_then_false"
  ar_single = f32[8]{0} all-reduce(m0), replica_groups={}, to_apply=sum
  ar_both_wrapped = (f32[8]{0}, f32[8]{0}) all-reduce(m0, m1),
      replica_groups={}, to_apply=sum
  ar_mixed = (f32[8]{0}, f32[8]{0}) all-reduce(a, m0),
      replica_groups={}, to_apply=sum
  ms0 = f32[8]{0:S(1)} custom-call(a_s1), custom_call_target="passthrough"
  ms1 = f32[8]{0:S(1)} custom-call(a_s1), custom_call_target="passthrough"
  fus_both_ok = f32[8]{0:S(1)} fusion(ms0, ms1),
      kind=kLoop, calls=fus_both_ok_comp
  fus_second_bad = f32[8]{0:S(1)} fusion(ms0, ms1),
      kind=kLoop, calls=fus_second_bad_comp
  async_disjoint_start = ((f32[8]{0}, f32[8]{0}), f32[2,4]{1,0}, s32[])
      async-start(m0, m1), async_execution_thread="parallel",
      calls=async_disjoint_comp
  async_disjoint_done = f32[2,4]{1,0} async-done(async_disjoint_start),
      async_execution_thread="parallel", calls=async_disjoint_comp
  ROOT out = (f32[8]{0}, f32[8]{0}, f32[8]{0}, f32[2,4]{1,0}, f32[8]{0},
              f32[8]{0}, (f32[8]{0}, f32[8]{0}), (f32[8]{0}, f32[8]{0}),
              f32[8]{0:S(1)}, f32[8]{0:S(1)}, f32[2,4]{1,0})
      tuple(add_wrapped, add_unwrapped, cond_wrapped, cond_shape_diff,
            veto_second, ar_single, ar_both_wrapped, ar_mixed, fus_both_ok,
            fus_second_bad, async_disjoint_done)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> alias_mod,
                       ParseAndReturnVerifiedModule(alias_hlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis,
      HloDataflowAnalysis::Run(
          *alias_mod, /*ssa_form=*/true, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true,
          [](const HloInstruction* inst) {
            return inst->IsCustomCall("passthrough");
          }));

  TestMayAliasInfo test_alias_info;
  HloInstruction* a = FindInstruction(alias_mod.get(), "a");
  HloInstruction* b = FindInstruction(alias_mod.get(), "b");
  HloInstruction* m0 = FindInstruction(alias_mod.get(), "m0");
  HloInstruction* add_wrapped = FindInstruction(alias_mod.get(), "add_wrapped");
  HloInstruction* add_unwrapped =
      FindInstruction(alias_mod.get(), "add_unwrapped");
  HloInstruction* cond_wrapped =
      FindInstruction(alias_mod.get(), "cond_wrapped");
  HloInstruction* cond_shape_diff =
      FindInstruction(alias_mod.get(), "cond_shape_diff");
  HloInstruction* veto_second = FindInstruction(alias_mod.get(), "veto_second");
  HloInstruction* ar_single = FindInstruction(alias_mod.get(), "ar_single");
  HloInstruction* ar_both_wrapped =
      FindInstruction(alias_mod.get(), "ar_both_wrapped");
  HloInstruction* ar_mixed = FindInstruction(alias_mod.get(), "ar_mixed");
  HloInstruction* ms0 = FindInstruction(alias_mod.get(), "ms0");
  HloInstruction* fus_both_ok = FindInstruction(alias_mod.get(), "fus_both_ok");
  HloInstruction* fus_second_bad =
      FindInstruction(alias_mod.get(), "fus_second_bad");
  HloInstruction* async_disjoint_start =
      FindInstruction(alias_mod.get(), "async_disjoint_start");

  // Multi-operand elementwise and conditional instructions fall through
  // `query_may_alias` to standard sharing rules, `query_may_alias` combines
  // `true` hints for `kConditional` and `HasDisjointReadWriteRegions`, and
  // explicit `false` on a later slot vetoes sharing after an earlier
  // `std::nullopt` slot.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(m0, {}, add_wrapped, {},
                                                      &test_alias_info));
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(b, {}, add_unwrapped, {},
                                                      &test_alias_info));
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(m0, {}, cond_wrapped, {},
                                                      &test_alias_info));
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(m0, {}, cond_shape_diff,
                                                      {}, &test_alias_info));
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(
      m0, {}, async_disjoint_start, {1}, &test_alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(m0, {}, veto_second, {},
                                                       &test_alias_info));

  // Single-slot MayAlias allows `ar_single(m0)` and rejects both
  // `ar_both_wrapped(m0, m1)` and `ar_mixed(a, m0)`.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(m0, {}, ar_single, {},
                                                      &test_alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(m0, {}, ar_both_wrapped,
                                                       {0}, &test_alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(a, {}, ar_mixed, {0},
                                                       &test_alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(m0, {}, ar_mixed, {1},
                                                       &test_alias_info));

  // Multi-operand fusion MayAlias checks every shared operand slot.
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(ms0, {}, fus_both_ok, {},
                                                      &test_alias_info));
  EXPECT_FALSE(analysis->CanShareOperandBufferWithUser(ms0, {}, fus_second_bad,
                                                       {}, &test_alias_info));
}

// Verifies that `kCall` unwraps passthrough wrappers on the callee root when
// checking buffer sharing for tuple operands.
TEST_F(HloDataflowAnalysisTest, PassthroughCallTupleUnwrapping) {
  absl::string_view hlo_str = R"(
HloModule PassthroughCallTupleUnwrapping

callee_tup {
  cp = (f32[8]{0}) parameter(0)
  gte = f32[8]{0} get-tuple-element(cp), index=0
  m_in = f32[8]{0} custom-call(gte), custom_call_target="passthrough"
  neg = f32[8]{0} negate(m_in)
  ROOT m_out = f32[8]{0} custom-call(neg), custom_call_target="passthrough"
}

ENTRY main {
  p_tup = (f32[8]{0}) parameter(0)
  ROOT call_tup = f32[8]{0} call(p_tup), to_apply=callee_tup
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_str));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis,
      HloDataflowAnalysis::Run(
          *module_, /*ssa_form=*/true, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true,
          [](const HloInstruction* inst) {
            return inst->IsCustomCall("passthrough");
          }));
  AliasInfo alias_info;
  HloInstruction* p_tup = FindInstruction(module_.get(), "p_tup");
  HloInstruction* call_tup = FindInstruction(module_.get(), "call_tup");
  EXPECT_TRUE(analysis->CanShareOperandBufferWithUser(p_tup, {0}, call_tup, {},
                                                      &alias_info));
}

// Verifies that `IsPassthrough` respects `execution_threads` filtering.
TEST_F(HloDataflowAnalysisTest, PassthroughRespectsExecutionThreads) {
  absl::string_view hlo_str = R"(
HloModule PassthroughRespectsExecutionThreads

// `parallel_comp` is an async wrapped computation where passthroughs are
// forbidden by `REQUIRES:`, so `m_par` lives in `parallel_callee` (a regular
// computation on the excluded "parallel" thread).
parallel_callee {
  pp = f32[8]{0} parameter(0)
  ROOT m_par = f32[8]{0} custom-call(pp), custom_call_target="passthrough"
}, execution_thread="parallel"

parallel_comp {
  pp = f32[8]{0} parameter(0)
  ROOT call_par = f32[8]{0} call(pp), to_apply=parallel_callee
}, execution_thread="parallel"

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  m_main = f32[8]{0} custom-call(p0), custom_call_target="passthrough"
  async_start = ((f32[8]{0}), f32[8]{0}, s32[]) async-start(m_main),
      async_execution_thread="parallel", calls=parallel_comp
  ROOT async_done = f32[8]{0} async-done(async_start),
      async_execution_thread="parallel", calls=parallel_comp
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_str));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> main_analysis,
      HloDataflowAnalysis::Run(
          *module_, /*ssa_form=*/true, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{HloInstruction::kMainExecutionThread},
          /*propagate_through_calls=*/true, /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true,
          [](const HloInstruction* inst) {
            return inst->IsCustomCall("passthrough");
          }));
  HloInstruction* m_main = FindInstruction(module_.get(), "m_main");
  HloInstruction* m_par = FindInstruction(module_.get(), "m_par");
  EXPECT_TRUE(main_analysis->IsPassthrough(m_main));
  EXPECT_FALSE(main_analysis->IsPassthrough(m_par));
}

// Verifies that passing a non-null `is_passthrough` predicate on a module where
// no instruction matches leaves `IsPassthrough` false and still executes
// `PrecomputeUses`.
TEST_F(HloDataflowAnalysisTest,
       NonMatchingPassthroughPredicatePrecomputesUses) {
  absl::string_view hlo_str = R"(
HloModule NonMatchingPassthroughPredicate

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  neg = f32[8]{0} negate(p0)
  ROOT out = f32[8]{0} tanh(neg)
}
)";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(hlo_str));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> analysis,
      HloDataflowAnalysis::Run(
          *module_, /*ssa_form=*/true, /*bitcast_defines_value=*/false,
          /*execution_threads=*/{}, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true,
          [](const HloInstruction* inst) {
            return inst->IsCustomCall("passthrough");
          }));

  HloInstruction* p0 = FindInstruction(module_.get(), "p0");
  HloInstruction* neg = FindInstruction(module_.get(), "neg");
  HloInstruction* out = FindInstruction(module_.get(), "out");

  EXPECT_FALSE(analysis->IsPassthrough(p0));
  EXPECT_FALSE(analysis->IsPassthrough(neg));
  EXPECT_FALSE(analysis->IsPassthrough(out));

  EXPECT_THAT(analysis->GetValueDefinedAt(p0).GetUses(),
              ElementsAre(HloUse{neg, 0, {}}));
  EXPECT_THAT(analysis->GetValueDefinedAt(neg).GetUses(),
              ElementsAre(HloUse{out, 0, {}}));
}

// Check that forwarded outputs of `instruction` as specified by
// GetForwardedInputOutputPairs do not define new values in analysis, and that
// their value sets match their corresponding operands.
void ExpectForwardedPairsMatchAnalysis(const HloDataflowAnalysis& analysis,
                                       const HloInstruction* instruction) {
  for (const auto& [hlo_operand_index, output_prefix] :
       GetForwardedInputOutputPairs(instruction)) {
    const HloInstruction* operand_instruction =
        instruction->operand(hlo_operand_index.operand_number);

    const Shape& output_subtree =
        ShapeUtil::GetSubshape(instruction->shape(), output_prefix);

    ShapeUtil::ForEachSubshape(
        output_subtree, [&](const Shape& subshape, const ShapeIndex& index) {
          if (!subshape.IsArray()) {
            return;
          }

          ShapeIndex output_index = output_prefix;
          output_index.insert(output_index.end(), index.begin(), index.end());
          ShapeIndex operand_index = hlo_operand_index.operand_index;
          operand_index.insert(operand_index.end(), index.begin(), index.end());

          EXPECT_FALSE(analysis.ValueIsDefinedAt(instruction, output_index));
          EXPECT_TRUE(analysis.GetValueSet(instruction, output_index) ==
                      analysis.GetValueSet(operand_instruction, operand_index));
        });
  }
}

TEST_P(HloDataflowAnalysisTest, GetForwardedInputOutputPairsBasic) {
  const char* hlo_text = R"hlo(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)

  tuple0 = (f32[4]) tuple(p0)
  tuple1 = ((f32[4]), f32[4]) tuple(tuple0, p1)
  barrier = ((f32[4]), f32[4]) opt-barrier(tuple1)

  tuple0_gte = (f32[4]) get-tuple-element(barrier), index=0
  p0_gte = f32[4] get-tuple-element(tuple0_gte), index=0
  p1_gte = f32[4] get-tuple-element(barrier), index=1

  tok = token[] after-all()
  dep = f32[4] add-dependency(p1_gte, tok)
  before = (f32[4], f32[4]) custom-call(p0_gte, dep),
    custom_call_target="__xla_internal_call_marker_before",
    custom_call_has_side_effect=true,
    frontend_attributes={xla_call_marked_computation="marked_add"}
  before_gte0 = f32[4] get-tuple-element(before), index=0
  before_gte1 = f32[4] get-tuple-element(before), index=1
  marked = f32[4] add(before_gte0, before_gte1)
  ROOT after = f32[4] custom-call(marked),
    custom_call_target="__xla_internal_call_marker_after",
    custom_call_has_side_effect=true,
    frontend_attributes={xla_call_marked_computation="marked_add",
                         xla_call_marked_instruction_name="call"}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));

  // For all instructions, the analysis respects forwarding rules.
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // Check specific instructions' forwarded (operand, output) pairs.
  const HloInstruction* p0 = FindInstruction(module_.get(), "p0");
  EXPECT_THAT(GetForwardedInputOutputPairs(p0), IsEmpty());

  const HloInstruction* tuple0 = FindInstruction(module_.get(), "tuple0");
  EXPECT_THAT(GetForwardedInputOutputPairs(tuple0),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));

  const HloInstruction* tuple1 = FindInstruction(module_.get(), "tuple1");
  EXPECT_THAT(GetForwardedInputOutputPairs(tuple1),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0}),
                          Pair(HloOperandIndex{1, {}}, ShapeIndex{1})));

  const HloInstruction* barrier = FindInstruction(module_.get(), "barrier");
  EXPECT_THAT(GetForwardedInputOutputPairs(barrier),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{})));

  const HloInstruction* tuple0_gte =
      FindInstruction(module_.get(), "tuple0_gte");
  EXPECT_THAT(GetForwardedInputOutputPairs(tuple0_gte),
              ElementsAre(Pair(HloOperandIndex{0, {0}}, ShapeIndex{})));

  const HloInstruction* p1_gte = FindInstruction(module_.get(), "p1_gte");
  EXPECT_THAT(GetForwardedInputOutputPairs(p1_gte),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  const HloInstruction* dep = FindInstruction(module_.get(), "dep");
  EXPECT_THAT(GetForwardedInputOutputPairs(dep),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{})));

  const HloInstruction* before = FindInstruction(module_.get(), "before");
  EXPECT_THAT(GetForwardedInputOutputPairs(before),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0}),
                          Pair(HloOperandIndex{1, {}}, ShapeIndex{1})));

  const HloInstruction* marked = FindInstruction(module_.get(), "marked");
  EXPECT_THAT(GetForwardedInputOutputPairs(marked), IsEmpty());

  const HloInstruction* after = FindInstruction(module_.get(), "after");
  EXPECT_THAT(GetForwardedInputOutputPairs(after),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{})));
}

TEST_P(HloDataflowAnalysisTest, GetForwardedInputOutputPairsSendRecv) {
  const char* hlo_text = R"hlo(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  tok = token[] after-all()

  recv = (f32[4], u32[], token[]) recv(tok), channel_id=1,
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
  send = (f32[4], u32[], token[]) send(p0, tok), channel_id=1,
    control-predecessors={recv},
    frontend_attributes={_xla_send_recv_source_target_pairs={{0,1}}}
  recv_done = (f32[4], token[]) recv-done(recv), channel_id=1
  send_done = token[] send-done(send), channel_id=1,
    control-predecessors={recv_done}
  ROOT recv_data = f32[4] get-tuple-element(recv_done), index=0
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(
                   hlo_text, GetModuleConfigForTest(/*replica_count=*/2)));

  // For all instructions, the analysis respects forwarding rules.
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // Check specific instructions' forwarded (operand, output) pairs.
  const HloInstruction* send = FindInstruction(module_.get(), "send");
  EXPECT_THAT(GetForwardedInputOutputPairs(send),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));

  const HloInstruction* send_done = FindInstruction(module_.get(), "send_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(send_done), IsEmpty());

  const HloInstruction* recv = FindInstruction(module_.get(), "recv");
  EXPECT_THAT(GetForwardedInputOutputPairs(recv), IsEmpty());

  const HloInstruction* recv_done = FindInstruction(module_.get(), "recv_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(recv_done),
              ElementsAre(Pair(HloOperandIndex{0, {0}}, ShapeIndex{0})));
}

TEST_P(HloDataflowAnalysisTest, GetForwardedInputOutputPairsCopy) {
  const char* hlo_text = R"hlo(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[2] parameter(1)
  array_copy = f32[4] copy(p0)

  inner = (f32[4], f32[2]) tuple(p0, p1)
  outer = (f32[4], (f32[4], f32[2])) tuple(array_copy, inner)
  ROOT tuple_copy = (f32[4], (f32[4], f32[2])) copy(outer)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);

  // For all instructions, the analysis respects forwarding rules.
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // An array copy defines a new value and forwards nothing.
  const HloInstruction* array_copy =
      FindInstruction(module_.get(), "array_copy");
  EXPECT_TRUE(analysis.ValueIsDefinedAt(array_copy));
  EXPECT_THAT(GetForwardedInputOutputPairs(array_copy), IsEmpty());

  // A tuple copy defines only its top-level tuple and forwards each element,
  // including nested tuples.
  const HloInstruction* tuple_copy =
      FindInstruction(module_.get(), "tuple_copy");
  EXPECT_TRUE(analysis.ValueIsDefinedAt(tuple_copy, {}));
  EXPECT_FALSE(analysis.ValueIsDefinedAt(tuple_copy, {1}));
  EXPECT_THAT(GetForwardedInputOutputPairs(tuple_copy),
              ElementsAre(Pair(HloOperandIndex{0, {0}}, ShapeIndex{0}),
                          Pair(HloOperandIndex{0, {1}}, ShapeIndex{1})));
}

TEST_P(HloDataflowAnalysisTest, GetForwardedInputOutputPairsAsyncCollectives) {
  const char* hlo_text = R"hlo(
HloModule module

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[2] parameter(0)
  p1 = bf16[2] parameter(1)
  p2 = f32[2] parameter(2)

  ag_start = (f32[2], f32[4]) all-gather-start(p0), dimensions={0}
  ag_done = f32[4] all-gather-done(ag_start)

  ag_tuple_start = ((f32[2], bf16[2]), (f32[4], bf16[4]))
    all-gather-start(p0, p1), dimensions={0}
  ag_tuple_done = (f32[4], bf16[4]) all-gather-done(ag_tuple_start)

  ar_start = f32[2] all-reduce-start(p0), to_apply=add
  ar_done = f32[2] all-reduce-done(ar_start)
  ar_tuple_start = (f32[2], f32[2]) all-reduce-start(p0, p2), to_apply=add
  ar_tuple_done = (f32[2], f32[2]) all-reduce-done(ar_tuple_start)

  copy_start = (f32[2], f32[2], u32[]) copy-start(p0)
  ROOT copy_done = f32[2] copy-done(copy_start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(
                   hlo_text, GetModuleConfigForTest(/*replica_count=*/2)));
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);

  // For all instructions, the analysis respects forwarding rules.
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // Check specific instructions' forwarded (operand, output) pairs.
  const HloInstruction* ag_start = FindInstruction(module_.get(), "ag_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(ag_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));

  const HloInstruction* ag_done = FindInstruction(module_.get(), "ag_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(ag_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  const HloInstruction* ag_tuple_start =
      FindInstruction(module_.get(), "ag_tuple_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(ag_tuple_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0, 0}),
                          Pair(HloOperandIndex{1, {}}, ShapeIndex{0, 1})));

  const HloInstruction* ag_tuple_done =
      FindInstruction(module_.get(), "ag_tuple_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(ag_tuple_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  // All-reduce-start defines its output instead of forwarding its operands.
  const HloInstruction* ar_start = FindInstruction(module_.get(), "ar_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(ar_start), IsEmpty());

  const HloInstruction* ar_done = FindInstruction(module_.get(), "ar_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(ar_done),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{})));

  const HloInstruction* ar_tuple_start =
      FindInstruction(module_.get(), "ar_tuple_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(ar_tuple_start), IsEmpty());

  const HloInstruction* ar_tuple_done =
      FindInstruction(module_.get(), "ar_tuple_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(ar_tuple_done),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{})));

  const HloInstruction* copy_start =
      FindInstruction(module_.get(), "copy_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(copy_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{1})));

  const HloInstruction* copy_done = FindInstruction(module_.get(), "copy_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(copy_done),
              ElementsAre(Pair(HloOperandIndex{0, {0}}, ShapeIndex{})));
}

TEST_P(HloDataflowAnalysisTest,
       GetForwardedInputOutputPairsCollectivePermuteStartDone) {
  const char* hlo_text = R"hlo(
HloModule module

ENTRY main {
  p0 = f32[2] parameter(0)
  p1 = f32[2] parameter(1)

  cp_start = (f32[2], f32[2], u32[], u32[]) collective-permute-start(p0),
    source_target_pairs={{0,1},{1,0}}
  cp_done = f32[2] collective-permute-done(cp_start)

  cp_combined_start = ((f32[2], f32[2]), (f32[2], f32[2]))
    collective-permute-start(p0, p1), source_target_pairs={{0,1},{1,0}}
  cp_combined_done = (f32[2], f32[2]) collective-permute-done(cp_combined_start)

  buf_in = f32[8,8] parameter(2)
  buf_out = f32[8,8] parameter(3)
  zero = s32[] constant(0)
  four = s32[] constant(4)
  read_offset = (s32[], s32[]) tuple(zero, zero)
  write_offset = (s32[], s32[]) tuple(four, zero)
  cp_inplace_start = (f32[8,8], f32[8,8], u32[], u32[])
    collective-permute-start(buf_in, buf_out, read_offset, write_offset),
    channel_id=1, source_target_pairs={{0,1}}, slice_sizes={{4,8}}
  cp_inplace_done = f32[8,8] collective-permute-done(cp_inplace_start)

  bufs_in = (f32[8,8], f32[8,8]) tuple(buf_in, buf_in)
  bufs_out = (f32[8,8], f32[8,8]) tuple(buf_out, buf_out)
  read_offsets = ((s32[], s32[]), (s32[], s32[]))
    tuple(read_offset, read_offset)
  write_offsets = ((s32[], s32[]), (s32[], s32[]))
    tuple(write_offset, write_offset)
  cp_inplace_tuple_start = ((f32[8,8], f32[8,8]), (f32[8,8], f32[8,8]),
                            u32[], u32[])
    collective-permute-start(bufs_in, bufs_out, read_offsets, write_offsets),
    channel_id=2, source_target_pairs={{0,1}}, slice_sizes={{4,8},{4,8}}
  ROOT cp_inplace_tuple_done = (f32[8,8], f32[8,8])
    collective-permute-done(cp_inplace_tuple_start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      module_, ParseAndReturnVerifiedModule(
                   hlo_text, GetModuleConfigForTest(/*replica_count=*/2)));
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);

  // For all instructions, the analysis respects forwarding rules.
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // One operand, not in-place: the operand is forwarded to {0}.
  const HloInstruction* cp_start = FindInstruction(module_.get(), "cp_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));

  const HloInstruction* cp_done = FindInstruction(module_.get(), "cp_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  // Several operands, not in-place: operand i is forwarded to {0, i}.
  const HloInstruction* cp_combined_start =
      FindInstruction(module_.get(), "cp_combined_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_combined_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0, 0}),
                          Pair(HloOperandIndex{1, {}}, ShapeIndex{0, 1})));

  const HloInstruction* cp_combined_done =
      FindInstruction(module_.get(), "cp_combined_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_combined_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  // In-place: only the source operand is forwarded. The output buffer
  // (operand 1) must alias {1}, but {1} is a new value since it is written.
  const HloInstruction* cp_inplace_start =
      FindInstruction(module_.get(), "cp_inplace_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_inplace_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(cp_inplace_start, {1}));

  const HloInstruction* cp_inplace_done =
      FindInstruction(module_.get(), "cp_inplace_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_inplace_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  // In-place with tuple buffers: the source tuple is forwarded to {0}, and
  // each element of the output buffers tuple is a new value.
  const HloInstruction* cp_inplace_tuple_start =
      FindInstruction(module_.get(), "cp_inplace_tuple_start");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_inplace_tuple_start),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0})));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(cp_inplace_tuple_start, {1, 0}));
  EXPECT_TRUE(analysis.ValueIsDefinedAt(cp_inplace_tuple_start, {1, 1}));

  const HloInstruction* cp_inplace_tuple_done =
      FindInstruction(module_.get(), "cp_inplace_tuple_done");
  EXPECT_THAT(GetForwardedInputOutputPairs(cp_inplace_tuple_done),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));
}

TEST_P(HloDataflowAnalysisTest,
       GetForwardedInputOutputPairsBasicAsyncStartDone) {
  const char* hlo_text = R"hlo(
HloModule module

async_comp1 {
  q0 = f32[2,3] parameter(0)
  ROOT cc = f32[2,3] custom-call(q0), custom_call_target="foo"
}

async_comp2 {
  q0 = f32[2,3] parameter(0)
  q1 = (f32[2,3], f32[4]) parameter(1)
  ROOT cc = f32[2,3] custom-call(q0, q1), custom_call_target="foo"
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[4] parameter(1)
  tup = (f32[2,3], f32[4]) tuple(p0, p1)

  start1 = ((f32[2,3]), f32[2,3], u32[]) async-start(p0), calls=async_comp1
  done1 = f32[2,3] async-done(start1)

  start2 = ((f32[2,3], (f32[2,3], f32[4])), f32[2,3], u32[]) async-start(p0, tup), calls=async_comp2
  done2 = f32[2,3] async-done(start2)

  ROOT out = (f32[2,3], f32[2,3]) tuple(done1, done2)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);

  // For all instructions, the analysis respects forwarding rules.
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // Check specific instructions' forwarded (operand, output) pairs.
  const HloInstruction* start1 = FindInstruction(module_.get(), "start1");
  EXPECT_THAT(GetForwardedInputOutputPairs(start1),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0, 0})));

  const HloInstruction* done1 = FindInstruction(module_.get(), "done1");
  EXPECT_THAT(GetForwardedInputOutputPairs(done1),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));

  const HloInstruction* start2 = FindInstruction(module_.get(), "start2");
  EXPECT_THAT(GetForwardedInputOutputPairs(start2),
              ElementsAre(Pair(HloOperandIndex{0, {}}, ShapeIndex{0, 0}),
                          Pair(HloOperandIndex{1, {}}, ShapeIndex{0, 1})));

  const HloInstruction* done2 = FindInstruction(module_.get(), "done2");
  EXPECT_THAT(GetForwardedInputOutputPairs(done2),
              ElementsAre(Pair(HloOperandIndex{0, {1}}, ShapeIndex{})));
}

TEST_P(HloDataflowAnalysisTest,
       GetForwardedInputOutputPairsLateBoundAsyncOutputs) {
  const char* hlo_text = R"hlo(
HloModule module

async_comp1 {
  q0 = f32[2,3] parameter(0)
  ROOT cc = f32[2,3] custom-call(q0), custom_call_target="cc_1"
}

async_comp2 {
  q0 = f32[2,3] parameter(0)
  ROOT cc = (f32[2,3]) custom-call(q0), custom_call_target="cc_2"
}

async_comp3 {
  q0 = f32[2,3] parameter(0)
  ROOT cc = ((f32[2,3], f32[8]), f16[2], f32[4]) custom-call(q0),
    custom_call_target="cc_3"
}

async_comp4 {
  q0 = f32[2,3] parameter(0)
  ROOT cc = ((f32[2,3], f32[8]), f16[2], f32[4]) custom-call(q0),
    custom_call_target="cc_4"
}

ENTRY main {
  p0 = f32[2,3] parameter(0)

  start1 = ((f32[2,3]), (), u32[]) async-start(p0),
    calls=async_comp1
  done1 = f32[2,3] async-done(start1)

  start2 = ((f32[2,3]), (), u32[]) async-start(p0),
    calls=async_comp2
  done2 = (f32[2,3]) async-done(start2)

  start3 = ((f32[2,3]), ((f32[2,3], f32[8]), f16[2]), u32[]) async-start(p0),
    calls=async_comp3
  done3 = ((f32[2,3], f32[8]), f16[2], f32[4]) async-done(start3)

  start4 = ((f32[2,3]), ((f32[2,3], ()), f16[2]), u32[]) async-start(p0),
    calls=async_comp4
  done4 = ((f32[2,3], f32[8]), f16[2], f32[4]) async-done(start4)

  ROOT out = (((f32[2,3], f32[8]), f16[2], f32[4]),
              ((f32[2,3], f32[8]), f16[2], f32[4])) tuple(done3, done4)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnVerifiedModule(
                                    hlo_text, GetModuleConfigForTest()));
  const HloDataflowAnalysis& analysis =
      RunAnalysis(GetParam(), /*bitcast_defines_value=*/false,
                  /*run_dce=*/false);

  // For all instructions, the analysis respects forwarding rules.
  for (const HloComputation* computation : module_->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      ExpectForwardedPairsMatchAnalysis(analysis, instruction);
    }
  }

  // Check specific instructions' forwarded (operand, output) pairs.
  const HloInstruction* done1 = FindInstruction(module_.get(), "done1");
  EXPECT_THAT(GetForwardedInputOutputPairs(done1), IsEmpty());

  const HloInstruction* done2 = FindInstruction(module_.get(), "done2");
  EXPECT_THAT(GetForwardedInputOutputPairs(done2), IsEmpty());

  const HloInstruction* done3 = FindInstruction(module_.get(), "done3");
  EXPECT_THAT(GetForwardedInputOutputPairs(done3),
              ElementsAre(Pair(HloOperandIndex{0, {1, 0, 0}}, ShapeIndex{0, 0}),
                          Pair(HloOperandIndex{0, {1, 0, 1}}, ShapeIndex{0, 1}),
                          Pair(HloOperandIndex{0, {1, 1}}, ShapeIndex{1})));

  const HloInstruction* done4 = FindInstruction(module_.get(), "done4");
  EXPECT_THAT(GetForwardedInputOutputPairs(done4),
              ElementsAre(Pair(HloOperandIndex{0, {1, 0, 0}}, ShapeIndex{0, 0}),
                          Pair(HloOperandIndex{0, {1, 1}}, ShapeIndex{1})));
}

}  // namespace
}  // namespace xla
