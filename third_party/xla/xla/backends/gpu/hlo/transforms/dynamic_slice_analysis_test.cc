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

#include "xla/backends/gpu/hlo/transforms/dynamic_slice_analysis.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::gpu {
namespace {

using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::SizeIs;
using ::testing::VariantWith;

using Linear = DynamicSliceDescriptor::Linear;
using Table = DynamicSliceDescriptor::Table;

using DynamicSliceAnalysisTest = HloHardwareIndependentTestBase;

// Helper: runs AnalyzeDynamicSlice on an instruction by name in the "body"
// computation.
absl::StatusOr<std::optional<DynamicSliceDescriptor>> AnalyzeByName(
    HloModule* module, absl::string_view name) {
  auto* instr =
      module->GetComputationWithName("body")->GetInstructionWithName(name);
  return AnalyzeDynamicSlice(instr, /*enable_table_offsets=*/true);
}

// DS with init=0, step=1 on dim0 of s32[4,8,8].
// dim0 byte_stride = 8*8*4 = 256. offset = 0*256 = 0, stride = 1*256 = 256.
TEST_F(DynamicSliceAnalysisTest, DsForwardStep1) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 256)));
}

// DUS with init=0, step=1, offset at dim0 (ivar) and dim1=constant(1).
// s32[4,8,8]: dim0 stride=256, dim1 stride=32. offset=0+1*32=32, stride=256.
TEST_F(DynamicSliceAnalysisTest, DusForwardStep1) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      val = s32[1,1,8] constant({{{1,2,3,4,5,6,7,8}}})
      c1 = s32[] constant(1)
      c0 = s32[] constant(0)
      updated = s32[4,8,8] dynamic-update-slice(input, val, ivar, c1, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, updated)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "updated"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(32, 256)));
}

// DS with init=2, step=3 on s32[8,8,8]. dim0 stride=256.
// offset = 2*256 = 512, stride = 3*256 = 768.
TEST_F(DynamicSliceAnalysisTest, NonTrivialInitAndStep) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[8,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      c3 = s32[] constant(3)
      next_ivar = s32[] add(ivar, c3)
      ROOT result = (s32[], s32[8,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c8 = s32[] constant(8)
      ROOT cmp = pred[] compare(ivar, c8), direction=LT
    }

    ENTRY main {
      input = s32[8,8,8] parameter(0)
      c2 = s32[] constant(2)
      tuple = (s32[], s32[8,8,8]) tuple(c2, input)
      ROOT while = (s32[], s32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"2"},
                          "known_init_step":{"init":"2","step":"3"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(2 * 256, 3 * 256)));
}

// A prefetch counter (tuple index 2) runs one ahead of the induction variable,
// as CollectivePipeliner creates when it peels the first iteration. Its init is
// not a constant, so the trip count annotator leaves its init/step unset.
std::string PrefetchCounterHlo(absl::string_view dynamic_variables) {
  return std::string(R"(
    body {
      p0 = (s32[], s32[8,8,8], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[8,8,8] get-tuple-element(p0), index=1
      next = s32[] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, next, c0, c0),
          dynamic_slice_sizes={1,8,8}
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      next_next = s32[] add(next_ivar, c1)
      ROOT result = (s32[], s32[8,8,8], s32[]) tuple(next_ivar, input,
          next_next)
    }

    condition {
      p0 = (s32[], s32[8,8,8], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c7 = s32[] constant(7)
      ROOT cmp = pred[] compare(ivar, c7), direction=LT
    }

    ENTRY main {
      input = s32[8,8,8] parameter(0)
      start = s32[] parameter(1)
      c1 = s32[] constant(1)
      next = s32[] add(start, c1)
      tuple = (s32[], s32[8,8,8], s32[]) tuple(start, input, next)
      ROOT while = (s32[], s32[8,8,8], s32[]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"6"},
                          "known_init_step":{"init":"1","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"},
                          "dynamic_variables":[)") +
         std::string(dynamic_variables) + "]}\n    }";
}

// The analysis must not assume an unresolved dynamic variable equals the
// induction variable: that reads the slice of the wrong iteration.
TEST_F(DynamicSliceAnalysisTest, UnresolvedDynamicVariableIsNotAnalyzed) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(PrefetchCounterHlo(
                           R"({"tuple_index":"0"},{"tuple_index":"2"})")));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  EXPECT_FALSE(desc.has_value());
}

// With its init/step resolved, the prefetch counter starts one ahead:
// offset = 2*256 = 512, stride = 256.
TEST_F(DynamicSliceAnalysisTest, ResolvedDynamicVariableUsesItsInitAndStep) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(PrefetchCounterHlo(
          R"({"tuple_index":"0"},{"init":"2","step":"1","tuple_index":"2"})")));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(2 * 256, 256)));
}

// A non-induction variable needs both init and step. A partial entry is not
// completed from the induction variable's known_init_step. The HloVerifier
// rejects such entries, so the module is left unverified to exercise the
// analysis' defensive handling.
TEST_F(DynamicSliceAnalysisTest, PartialDynamicVariableIsNotAnalyzed) {
  for (absl::string_view entry : {R"({"init":"2","tuple_index":"2"})",
                                  R"({"step":"1","tuple_index":"2"})"}) {
    SCOPED_TRACE(entry);
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnUnverifiedModule(PrefetchCounterHlo(
            std::string(R"({"tuple_index":"0"},)") + std::string(entry))));
    ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
    EXPECT_FALSE(desc.has_value());
  }
}

// DS indexed by the induction variable, init=2, step=3 on s32[8,8,8], with a
// `dynamic_variables` entry for the induction variable itself.
std::string InductionVariableSliceHlo(absl::string_view dynamic_variables) {
  return std::string(R"(
    body {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[8,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      c3 = s32[] constant(3)
      next_ivar = s32[] add(ivar, c3)
      ROOT result = (s32[], s32[8,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c8 = s32[] constant(8)
      ROOT cmp = pred[] compare(ivar, c8), direction=LT
    }

    ENTRY main {
      input = s32[8,8,8] parameter(0)
      c2 = s32[] constant(2)
      tuple = (s32[], s32[8,8,8]) tuple(c2, input)
      ROOT while = (s32[], s32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"2"},
                          "known_init_step":{"init":"2","step":"3"},
                          "known_induction_variable":{"tuple_index":"0"},
                          "dynamic_variables":[)") +
         std::string(dynamic_variables) + "]}\n    }";
}

// An induction variable entry that agrees with known_init_step, or sets
// neither init nor step, does not change the result: offset = 2*256,
// stride = 3*256.
TEST_F(DynamicSliceAnalysisTest, InductionVariableEntryAgreeingIsAnalyzed) {
  for (absl::string_view entry :
       {R"({"init":"2","step":"3","tuple_index":"0"})",
        R"({"tuple_index":"0"})"}) {
    SCOPED_TRACE(entry);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                          InductionVariableSliceHlo(entry)));
    ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
    ASSERT_TRUE(desc.has_value());
    EXPECT_THAT(desc->offsets,
                VariantWith<Linear>(FieldsAre(2 * 256, 3 * 256)));
  }
}

// Backward: init=3, step=-1 on s32[4,8,8]. dim0 stride=256.
// offset = 3*256 = 768, stride = -1*256 = -256.
TEST_F(DynamicSliceAnalysisTest, BackwardStep) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      cn1 = s32[] constant(-1)
      next_ivar = s32[] add(ivar, cn1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c0 = s32[] constant(0)
      ROOT cmp = pred[] compare(ivar, c0), direction=GE
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c3 = s32[] constant(3)
      tuple = (s32[], s32[4,8,8]) tuple(c3, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"3","step":"-1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(3 * 256, -256)));
}

// Forward step=2: init=0, step=2 on s32[8,8,8]. stride = 2*256 = 512.
TEST_F(DynamicSliceAnalysisTest, ForwardStepTwo) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[8,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      c2 = s32[] constant(2)
      next_ivar = s32[] add(ivar, c2)
      ROOT result = (s32[], s32[8,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c8 = s32[] constant(8)
      ROOT cmp = pred[] compare(ivar, c8), direction=LT
    }

    ENTRY main {
      input = s32[8,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[8,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"2"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 2 * 256)));
}

// Backward step=-2: init=6, step=-2 on s32[8,8,8].
// offset = 6*256 = 1536, stride = -2*256 = -512.
TEST_F(DynamicSliceAnalysisTest, BackwardStepTwo) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[8,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      cn2 = s32[] constant(-2)
      next_ivar = s32[] add(ivar, cn2)
      ROOT result = (s32[], s32[8,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c0 = s32[] constant(0)
      ROOT cmp = pred[] compare(ivar, c0), direction=GE
    }

    ENTRY main {
      input = s32[8,8,8] parameter(0)
      c6 = s32[] constant(6)
      tuple = (s32[], s32[8,8,8]) tuple(c6, input)
      ROOT while = (s32[], s32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"6","step":"-2"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(6 * 256, -2 * 256)));
}

// Staggered induction variable after loop pipelining. DUS offset comes from
// tuple index 3 which carries the previous iteration's ivar value.
// f32[4,4]: dim0 stride=16. Staggered init=0, step=1. offset=0, stride=16.
TEST_F(DynamicSliceAnalysisTest, StaggeredInductionVariable) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8] get-tuple-element(p0), index=1
      output = f32[4,4] get-tuple-element(p0), index=2
      prev_ivar = s32[] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      val = f32[1,4] constant({{1,2,3,4}})
      dus = f32[4,4] dynamic-update-slice(output, val, prev_ivar, c0)
      ROOT result = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(next_ivar, input, dus, ivar)
    }

    condition {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8] parameter(0)
      c0 = f32[] constant(0)
      output = f32[4,4] broadcast(c0), dimensions={}
      c0_s32 = s32[] constant(0)
      c1 = s32[] constant(1)
      tuple = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(c1, input, output, c0_s32)
      ROOT while = (s32[], f32[4,8], f32[4,4], s32[]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"1","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 16)));
}

// Same as StaggeredInductionVariable, but the staggered slot starts at 1, the
// induction variable's init, instead of init - step = 0. Its values are then
// 1, 1, 2, which init=1, step=1 does not describe, so it is not analyzed.
TEST_F(DynamicSliceAnalysisTest, StaggeredInductionVariableWrongInit) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8] get-tuple-element(p0), index=1
      output = f32[4,4] get-tuple-element(p0), index=2
      prev_ivar = s32[] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      val = f32[1,4] constant({{1,2,3,4}})
      dus = f32[4,4] dynamic-update-slice(output, val, prev_ivar, c0)
      ROOT result = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(next_ivar, input, dus, ivar)
    }

    condition {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8] parameter(0)
      c0 = f32[] constant(0)
      output = f32[4,4] broadcast(c0), dimensions={}
      c1 = s32[] constant(1)
      tuple = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(c1, input, output, c1)
      ROOT while = (s32[], f32[4,8], f32[4,4], s32[]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"1","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus"));
  EXPECT_FALSE(desc.has_value());
}

// Same as StaggeredInductionVariable, but the DUS offset reaches the
// staggered slot through a copy, as copy-insertion can leave it.
TEST_F(DynamicSliceAnalysisTest, StaggeredInductionVariableThroughCopy) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8] get-tuple-element(p0), index=1
      output = f32[4,4] get-tuple-element(p0), index=2
      prev_ivar = s32[] get-tuple-element(p0), index=3
      prev_copy = s32[] copy(prev_ivar)
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      val = f32[1,4] constant({{1,2,3,4}})
      dus = f32[4,4] dynamic-update-slice(output, val, prev_copy, c0)
      ROOT result = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(next_ivar, input, dus, ivar)
    }

    condition {
      p0 = (s32[], f32[4,8], f32[4,4], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8] parameter(0)
      c0 = f32[] constant(0)
      output = f32[4,4] broadcast(c0), dimensions={}
      c0_s32 = s32[] constant(0)
      c1 = s32[] constant(1)
      tuple = (s32[], f32[4,8], f32[4,4], s32[])
          tuple(c1, input, output, c0_s32)
      ROOT while = (s32[], f32[4,8], f32[4,4], s32[]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"1","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 16)));
}

// DS with all constant offsets inside a while loop body returns a static
// descriptor (stride=0, no loop).
TEST_F(DynamicSliceAnalysisTest, AllConstantOffsetsInLoop) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      slice = s32[1,8,8] dynamic-slice(input, c1, c0, c0),
          dynamic_slice_sizes={1,8,8}
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_FALSE(desc->while_loop.has_value());
  EXPECT_FALSE(desc->loop_index.has_value());
  // s32[4,8,8] dim0 byte_stride = 8*8*4 = 256. offset = 1*256 = 256.
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(256, 0)));
}

// DUS with all constant offsets inside a while loop body returns a static
// descriptor.
TEST_F(DynamicSliceAnalysisTest, AllConstantDusOffsetsInLoop) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      updated = s32[4,8] dynamic-update-slice(buf, val, c1, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, updated)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "updated"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_FALSE(desc->while_loop.has_value());
  EXPECT_FALSE(desc->loop_index.has_value());
  // s32[4,8] dim0 byte_stride = 8*4 = 32. offset = 1*32 = 32.
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(32, 0)));
}

// DS with constant offsets (not in a while loop) returns a static descriptor.
TEST_F(DynamicSliceAnalysisTest, StaticDsOutsideLoop) {
  constexpr absl::string_view kHlo = R"(
    ENTRY main {
      input = s32[4,8] parameter(0)
      c1 = s32[] constant(1)
      c0 = s32[] constant(0)
      ROOT slice = s32[1,8] dynamic-slice(input, c1, c0),
          dynamic_slice_sizes={1,8}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* slice = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      auto desc, AnalyzeDynamicSlice(slice, /*enable_table_offsets=*/true));
  ASSERT_TRUE(desc.has_value());
  EXPECT_FALSE(desc->while_loop.has_value());
  EXPECT_FALSE(desc->loop_index.has_value());
  // s32[4,8] dim0 byte_stride = 8*4 = 32. offset = 1*32 = 32.
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(32, 0)));
}

// DS with data-dependent offset (not an ivar) returns nullopt.
TEST_F(DynamicSliceAnalysisTest, DataDependentDsReturnsNullopt) {
  constexpr absl::string_view kHlo = R"(
    ENTRY main {
      input = s32[4,8] parameter(0)
      offset = s32[] parameter(1)
      c0 = s32[] constant(0)
      ROOT slice = s32[1,8] dynamic-slice(input, offset, c0),
          dynamic_slice_sizes={1,8}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* slice = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      auto desc, AnalyzeDynamicSlice(slice, /*enable_table_offsets=*/true));
  EXPECT_FALSE(desc.has_value());
}

//===-----------------------------------------------------------------------===/
// FindDynamicSliceChain
//===-----------------------------------------------------------------------===/

// DS and DUS on the same parameter are collected into one set.
TEST_F(DynamicSliceAnalysisTest, FindSetDsAndDusSameBuffer) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      slice = s32[1,8] dynamic-slice(buf, ivar, c0),
          dynamic_slice_sizes={1,8}
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      updated = s32[4,8] dynamic-update-slice(buf, val, ivar, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, updated)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* body = module->GetComputationWithName("body");
  auto* slice = body->GetInstructionWithName("slice");
  auto* updated = body->GetInstructionWithName("updated");

  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(slice));
  EXPECT_EQ(chain.slices.size(), 1);
  EXPECT_EQ(chain.updates.size(), 1);
  EXPECT_NE(std::find(chain.slices.begin(), chain.slices.end(),
                      Cast<HloDynamicSliceInstruction>(slice)),
            chain.slices.end());
  EXPECT_NE(std::find(chain.updates.begin(), chain.updates.end(),
                      Cast<HloDynamicUpdateSliceInstruction>(updated)),
            chain.updates.end());
  EXPECT_EQ(chain.result, updated);
}

// DS on one buffer does not include DUS on a different buffer.
TEST_F(DynamicSliceAnalysisTest, FindSetSeparateBuffers) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf0 = s32[4,8] get-tuple-element(p0), index=1
      buf1 = s32[4,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      slice = s32[1,8] dynamic-slice(buf0, ivar, c0),
          dynamic_slice_sizes={1,8}
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      updated = s32[4,8] dynamic-update-slice(buf1, val, ivar, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8], s32[4,8]) tuple(next_ivar, buf0, updated)
    }

    condition {
      p0 = (s32[], s32[4,8], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input0 = s32[4,8] parameter(0)
      input1 = s32[4,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8], s32[4,8]) tuple(c0, input0, input1)
      ROOT while = (s32[], s32[4,8], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* body = module->GetComputationWithName("body");
  auto* slice = body->GetInstructionWithName("slice");

  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(slice));
  EXPECT_EQ(chain.slices.size(), 1);
  EXPECT_EQ(chain.updates.size(), 0);
  EXPECT_EQ(chain.result, nullptr);
}

// Two DUS operations chained on the same buffer: DUS(DUS(buf, v1, off1), v2,
// off2). Both are collected and `result` points to the last one.
TEST_F(DynamicSliceAnalysisTest, FindSetDusChain) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c4 = s32[] constant(4)
      c1 = s32[] constant(1)
      val = s32[1,4] constant({{1,2,3,4}})
      dus0 = s32[4,8] dynamic-update-slice(buf, val, ivar, c0)
      dus1 = s32[4,8] dynamic-update-slice(dus0, val, ivar, c4)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, dus1)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* body = module->GetComputationWithName("body");
  auto* dus0 = body->GetInstructionWithName("dus0");
  auto* dus1 = body->GetInstructionWithName("dus1");

  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  EXPECT_EQ(chain.updates.size(), 2);
  EXPECT_NE(std::find(chain.updates.begin(), chain.updates.end(),
                      Cast<HloDynamicUpdateSliceInstruction>(dus0)),
            chain.updates.end());
  EXPECT_NE(std::find(chain.updates.begin(), chain.updates.end(),
                      Cast<HloDynamicUpdateSliceInstruction>(dus1)),
            chain.updates.end());
  EXPECT_EQ(chain.result, dus1);
}

//===-----------------------------------------------------------------------===/
// IsNonOverlapping
//===-----------------------------------------------------------------------===/

// DS and DUS on the same range: non-overlapping because only DUS writes are
// checked (DS reads are allowed to alias with DUS writes).
TEST_F(DynamicSliceAnalysisTest, DsAndDusSameRangeIsNonOverlapping) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      slice = s32[1,8] dynamic-slice(buf, ivar, c0),
          dynamic_slice_sizes={1,8}
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      updated = s32[4,8] dynamic-update-slice(buf, val, ivar, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, updated)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* slice =
      module->GetComputationWithName("body")->GetInstructionWithName("slice");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(slice));
  auto result = IsNonOverlapping(chain);
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(*result);
}

// Two DUS writing to different offsets (constant dim1 differs) are
// non-overlapping.
TEST_F(DynamicSliceAnalysisTest, NonOverlappingTwoDus) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c4 = s32[] constant(4)
      c1 = s32[] constant(1)
      val = s32[1,4] constant({{1,2,3,4}})
      dus0 = s32[4,8] dynamic-update-slice(buf, val, ivar, c0)
      dus1 = s32[4,8] dynamic-update-slice(buf, val, ivar, c4)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, dus1)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* dus0 =
      module->GetComputationWithName("body")->GetInstructionWithName("dus0");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  EXPECT_EQ(chain.updates.size(), 2);
  auto result = IsNonOverlapping(chain);
  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(*result);
}

// Two DUS writing to the same offset — overlapping.
TEST_F(DynamicSliceAnalysisTest, OverlappingTwoDus) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      dus0 = s32[4,8] dynamic-update-slice(buf, val, ivar, c0)
      dus1 = s32[4,8] dynamic-update-slice(dus0, val, ivar, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, dus1)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* dus0 =
      module->GetComputationWithName("body")->GetInstructionWithName("dus0");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  EXPECT_EQ(chain.updates.size(), 2);
  auto result = IsNonOverlapping(chain);
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(*result);
}

// Caller passes a function of the induction variable (n-1-i), not the
// induction variable itself, to a called computation.
TEST_F(DynamicSliceAnalysisTest, ParameterIsFunctionOfInductionVariable) {
  constexpr absl::string_view kHlo = R"(
    async_slice {
      p_input = s32[4,8,8] parameter(0)
      p_index = s32[] parameter(1)
      p_zero = s32[] parameter(2)
      ROOT slice = s32[1,8,8] dynamic-slice(p_input, p_index, p_zero, p_zero),
          dynamic_slice_sizes={1,8,8}
    }

    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c3 = s32[] constant(3)
      reversed = s32[] subtract(c3, ivar)
      start = ((s32[4,8,8], s32[], s32[]), s32[1,8,8], u32[])
          async-start(input, reversed, c0), calls=async_slice
      done = s32[1,8,8] async-done(start)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* slice = module->GetComputationWithName("async_slice")
                    ->GetInstructionWithName("slice");
  ASSERT_OK_AND_ASSIGN(
      auto desc, AnalyzeDynamicSlice(slice, /*enable_table_offsets=*/true));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(3 * 256, -256)));
}

TEST_F(DynamicSliceAnalysisTest,
       ResolvesNestedCallsAndRejectsUnsafeDependencies) {
  constexpr absl::string_view kHlo = R"(
    plus_one {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      one = s32[] constant(1)
      sum = s32[] add(p0, one)
      ROOT result = (s32[], s32[]) tuple(sum, p1)
    }

    identity {
      ROOT p0 = s32[] parameter(0)
    }

    remainder {
      p0 = s32[] parameter(0)
      four = s32[] constant(4)
      ROOT result = s32[] remainder(p0, four)
    }

    call_body {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      sum = s32[] add(p0, p2)
      nested = (s32[], s32[]) fusion(p1, sum),
          kind=kLoop, calls=plus_one
      ROOT result = s32[] get-tuple-element(nested), index=0
    }

    body {
      p0 = (s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      side_effect = s32[] custom-call(), custom_call_target=""
      derived = s32[] fusion(ivar), kind=kLoop, calls=remainder
      nested_call = s32[] call(side_effect, derived, ivar),
          to_apply=call_body
      invalid = s32[] fusion(side_effect), kind=kLoop, calls=identity
      partition_id = u32[] partition-id()
      partition_id_s32 = s32[] convert(partition_id)
      partition_offset = s32[] add(ivar, partition_id_s32)
      replica_id = u32[] replica-id()
      replica_id_s32 = s32[] convert(replica_id)
      replica_offset = s32[] add(ivar, replica_id_s32)
      one = s32[] constant(1)
      next_ivar = s32[] add(ivar, one)
      use = s32[] add(nested_call, invalid)
      ROOT result = (s32[], s32[]) tuple(next_ivar, use)
    }

    condition {
      p0 = (s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      five = s32[] constant(5)
      ROOT result = pred[] compare(ivar, five), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[], s32[]) tuple(zero, zero)
      ROOT while = (s32[], s32[]) while(init),
          condition=condition, body=body,
          backend_config={"known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloComputation* body = module->GetComputationWithName("body");
  HloComputation* plus_one = module->GetComputationWithName("plus_one");
  HloComputation* call_body = module->GetComputationWithName("call_body");
  HloInstruction* loop = module->entry_computation()->root_instruction();

  auto dependency = ResolveFunctionalDependencyOnInductionVariable(
      plus_one->GetInstructionWithName("sum"));
  ASSERT_TRUE(dependency.has_value());
  EXPECT_EQ(dependency->loop, loop);
  EXPECT_EQ(dependency->induction_var, body->GetInstructionWithName("ivar"));
  EXPECT_THAT(dependency->required_parameters, SizeIs(2));
  EXPECT_THAT(dependency->required_parameters[plus_one],
              ElementsAre(true, false));
  EXPECT_THAT(dependency->required_parameters[call_body],
              ElementsAre(false, true, false));

  EXPECT_FALSE(
      ResolveFunctionalDependencyOnInductionVariable(
          module->GetComputationWithName("identity")->root_instruction())
          .has_value());
  EXPECT_FALSE(ResolveFunctionalDependencyOnInductionVariable(
                   body->GetInstructionWithName("partition_offset"))
                   .has_value());
  EXPECT_FALSE(ResolveFunctionalDependencyOnInductionVariable(
                   body->GetInstructionWithName("replica_offset"))
                   .has_value());

  loop->clear_backend_config();
  EXPECT_FALSE(ResolveFunctionalDependencyOnInductionVariable(
                   plus_one->GetInstructionWithName("sum"))
                   .has_value());
}

TEST_F(DynamicSliceAnalysisTest, HandlesInternalTuples) {
  constexpr absl::string_view kHlo = R"(
    make_tuple {
      p0 = s32[] parameter(0)
      one = s32[] constant(1)
      two = s32[] constant(2)
      plus_one = s32[] add(p0, one)
      plus_two = s32[] add(p0, two)
      ROOT result = (s32[], s32[]) tuple(plus_one, plus_two)
    }

    consume {
      p0 = s32[] parameter(0)
      ROOT result = s32[] add(p0, p0)
    }

    body {
      p0 = (s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      values = (s32[], s32[]) fusion(ivar),
          kind=kLoop, calls=make_tuple
      value = s32[] get-tuple-element(values), index=1
      consumed = s32[] call(value), to_apply=consume
      one = s32[] constant(1)
      next_ivar = s32[] add(ivar, one)
      ROOT result = (s32[], s32[]) tuple(next_ivar, consumed)
    }

    condition {
      p0 = (s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      five = s32[] constant(5)
      ROOT result = pred[] compare(ivar, five), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[], s32[]) tuple(zero, zero)
      ROOT while = (s32[], s32[]) while(init),
          condition=condition, body=body,
          backend_config={"known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloComputation* body = module->GetComputationWithName("body");
  HloComputation* consume = module->GetComputationWithName("consume");
  HloInstruction* loop = module->entry_computation()->root_instruction();

  auto dependency = ResolveFunctionalDependencyOnInductionVariable(
      consume->root_instruction());
  ASSERT_TRUE(dependency.has_value());
  EXPECT_EQ(dependency->loop, loop);
  EXPECT_EQ(dependency->induction_var, body->GetInstructionWithName("ivar"));
  EXPECT_THAT(dependency->required_parameters, SizeIs(1));
  EXPECT_THAT(dependency->required_parameters[consume], ElementsAre(true));
}

TEST_F(DynamicSliceAnalysisTest, ClassifiesLoopCarriedVariables) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[], s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      dynamic0 = s32[] get-tuple-element(p0), index=1
      dynamic1 = s32[] get-tuple-element(p0), index=2
      regular = s32[] get-tuple-element(p0), index=3
      one = s32[] constant(1)
      next_ivar = s32[] add(ivar, one)
      from_dynamic0 = s32[] add(dynamic0, one)
      from_dynamic1 = s32[] add(dynamic1, one)
      from_regular = s32[] add(regular, one)
      ROOT result = (s32[], s32[], s32[], s32[]) tuple(
          next_ivar, from_dynamic0, from_dynamic1, from_regular)
    }

    condition {
      p0 = (s32[], s32[], s32[], s32[]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      five = s32[] constant(5)
      ROOT result = pred[] compare(ivar, five), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[], s32[], s32[], s32[]) tuple(zero, zero, zero, zero)
      ROOT while = (s32[], s32[], s32[], s32[]) while(init),
          condition=condition, body=body,
          backend_config={
            "known_induction_variable":{"tuple_index":"0"},
            "dynamic_variables":[{"tuple_index":"1"},{"tuple_index":"2"}]}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloComputation* body = module->GetComputationWithName("body");

  EXPECT_TRUE(ResolveFunctionalDependencyOnInductionVariable(
                  body->GetInstructionWithName("next_ivar"))
                  .has_value());
  EXPECT_TRUE(ResolveFunctionalDependencyOnInductionVariable(
                  body->GetInstructionWithName("from_dynamic0"))
                  .has_value());
  EXPECT_TRUE(ResolveFunctionalDependencyOnInductionVariable(
                  body->GetInstructionWithName("from_dynamic1"))
                  .has_value());
  EXPECT_FALSE(ResolveFunctionalDependencyOnInductionVariable(
                   body->GetInstructionWithName("from_regular"))
                   .has_value());
}

TEST_F(DynamicSliceAnalysisTest, ConstantOffsetsClampedPerDimension) {
  constexpr absl::string_view kHlo = R"(
    ENTRY main {
      p0 = s32[3,1,33] parameter(0)
      p1 = s32[1,1,8] parameter(1)
      c1 = s32[] constant(1)
      c31 = s32[] constant(31)
      ROOT dus = s32[3,1,33] dynamic-update-slice(p0, p1, c1, c1, c31)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* dus = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto desc,
                       AnalyzeDynamicSlice(dus, /*enable_table_offsets=*/true));
  ASSERT_TRUE(desc.has_value());
  EXPECT_EQ(desc->loop_index, std::nullopt);
  // dim 0: min(1, 3 - 1) = 1 (stride 33 * 4 = 132)
  // dim 1: min(1, 1 - 1) = 0 (stride 33 * 4 = 132)
  // dim 2: min(31, 33 - 8) = 25 (stride 4)
  // Total byte offset = 1 * 132 + 0 * 132 + 25 * 4 = 232.
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(232, 0)));
}

TEST_F(DynamicSliceAnalysisTest,
       LoopDependentWithOutOfBoundsConstantOffsetClamped) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,1,33]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,1,33] get-tuple-element(p0), index=1
      upd = s32[1,1,8] broadcast(s32[] constant(7)), dimensions={}
      c1 = s32[] constant(1)
      c31 = s32[] constant(31)
      dus = s32[4,1,33] dynamic-update-slice(buf, upd, ivar, c1, c31)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,1,33]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], s32[4,1,33]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,1,33] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,1,33]) tuple(c0, input)
      ROOT while = (s32[], s32[4,1,33]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  // At iter 0: dim 0 = 0, dim 1 = min(1, 0) = 0, dim 2 = min(31, 25) = 25 ->
  // 100
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(100, 132)));
}

TEST_F(DynamicSliceAnalysisTest,
       UsesTableWhen1DClampMismatchesPerDimensionClamp) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8], s32[1,1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c1 = s32[] constant(1)
      slice = s32[1,1,8] dynamic-slice(input, ivar, c1, c1),
          dynamic_slice_sizes={1,1,8}
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8], s32[1,1,8])
          tuple(next_ivar, input, slice)
    }

    condition {
      p0 = (s32[], s32[4,8,8], s32[1,1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c6 = s32[] constant(6)
      ROOT cmp = pred[] compare(ivar, c6), direction=LT
    }

    ENTRY main {
      p0 = s32[4,8,8] parameter(0)
      p1 = s32[1,1,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8], s32[1,1,8]) tuple(c0, p0, p1)
      ROOT while = (s32[], s32[4,8,8], s32[1,1,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"6"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  EXPECT_THAT(
      desc->offsets,
      VariantWith<Table>(FieldsAre(ElementsAre(32, 288, 544, 800, 800, 800))));
}

// DS whose loop-dependent offset clamps to the same value on every iteration is
// loop-invariant: zero stride and no loop.
TEST_F(DynamicSliceAnalysisTest, LoopDependentOffsetClampedToConstant) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      slice = s32[4,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={4,8,8}
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_FALSE(desc->while_loop.has_value());
  EXPECT_FALSE(desc->loop_index.has_value());
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 0)));
}

TEST_F(DynamicSliceAnalysisTest,
       ClampedOffsetsLinearWhenDynamicInnerDimensionAlwaysClampsToMax) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,1,33]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,1,33] get-tuple-element(p0), index=1
      upd = s32[1,1,8] broadcast(s32[] constant(7)), dimensions={}
      c1 = s32[] constant(1)
      c31 = s32[] constant(31)
      dyn_oob = s32[] add(ivar, c31)
      dus = s32[4,1,33] dynamic-update-slice(buf, upd, ivar, c1, dyn_oob)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,1,33]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], s32[4,1,33]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = s32[4,1,33] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,1,33]) tuple(c0, input)
      ROOT while = (s32[], s32[4,1,33]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->loop_index, ::testing::Optional(0));
  // dyn_oob = ivar + 31 clamps to 25 on all 4 iterations, so the clamped byte
  // offsets are 100 + iter * 132.
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(100, 132)));
}

TEST_F(DynamicSliceAnalysisTest, NonLinearDusOffsets) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[3,5]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[3,5] get-tuple-element(p0), index=1
      val = s32[1,1] constant({{7}})
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      square = s32[] multiply(ivar, ivar)
      dus0 = s32[3,5] dynamic-update-slice(buf, val, ivar, ivar)
      dus1 = s32[3,5] dynamic-update-slice(dus0, val, c1, square)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[3,5]) tuple(next_ivar, dus1)
    }
    condition {
      p0 = (s32[], s32[3,5]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c6 = s32[] constant(6)
      ROOT cmp = pred[] compare(ivar, c6), direction=LT
    }
    ENTRY main {
      input = s32[3,5] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[3,5]) tuple(c0, input)
      ROOT while = (s32[], s32[3,5]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"6"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc0, AnalyzeByName(module.get(), "dus0"));
  ASSERT_TRUE(desc0.has_value());
  EXPECT_THAT(
      desc0->offsets,
      VariantWith<Table>(FieldsAre(ElementsAre(0, 24, 48, 52, 56, 56))));

  ASSERT_OK_AND_ASSIGN(auto desc1, AnalyzeByName(module.get(), "dus1"));
  ASSERT_TRUE(desc1.has_value());
  EXPECT_THAT(
      desc1->offsets,
      VariantWith<Table>(FieldsAre(ElementsAre(20, 24, 36, 36, 36, 36))));

  auto* dus0 =
      module->GetComputationWithName("body")->GetInstructionWithName("dus0");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  // The updates are disjoint at iteration zero, but both write (1, 1) at
  // iteration one.
  EXPECT_THAT(IsNonOverlapping(chain), ::testing::Optional(false));
}

TEST_F(DynamicSliceAnalysisTest, OverlappingTwoDusAfterClamping) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      c2 = s32[] constant(2)
      idx0 = s32[] multiply(ivar, c2)
      idx1 = s32[] add(idx0, c1)
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      dus0 = s32[4,8] dynamic-update-slice(buf, val, idx0, c0)
      dus1 = s32[4,8] dynamic-update-slice(dus0, val, idx1, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, dus1)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(ivar, c3), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "dus0"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 64)));
  auto* dus0 =
      module->GetComputationWithName("body")->GetInstructionWithName("dus0");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  EXPECT_EQ(chain.updates.size(), 2);
  // On iter 2, idx0 = 4 and idx1 = 5 both clamp to row 3 of s32[4,8], so the
  // two DUS updates overlap after clamping.
  auto result = IsNonOverlapping(chain);
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(*result);
}

// A loop-invariant DUS (constant offsets) and a loop-dependent DUS on the same
// buffer: the loop-invariant update writes row 3 on every iteration, while the
// loop-dependent update writes rows 0..2.
TEST_F(DynamicSliceAnalysisTest,
       NonOverlappingLoopInvariantAndLoopDependentDus) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = s32[4,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      c3 = s32[] constant(3)
      val = s32[1,8] constant({{1,2,3,4,5,6,7,8}})
      dus0 = s32[4,8] dynamic-update-slice(buf, val, c3, c0)
      dus1 = s32[4,8] dynamic-update-slice(dus0, val, ivar, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s32[4,8]) tuple(next_ivar, dus1)
    }

    condition {
      p0 = (s32[], s32[4,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(ivar, c3), direction=LT
    }

    ENTRY main {
      input = s32[4,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8]) tuple(c0, input)
      ROOT while = (s32[], s32[4,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc0, AnalyzeByName(module.get(), "dus0"));
  ASSERT_TRUE(desc0.has_value());
  EXPECT_FALSE(desc0->while_loop.has_value());
  auto* dus0 =
      module->GetComputationWithName("body")->GetInstructionWithName("dus0");
  ASSERT_OK_AND_ASSIGN(auto chain, FindDynamicSliceChain(dus0));
  EXPECT_EQ(chain.updates.size(), 2);
  EXPECT_THAT(IsNonOverlapping(chain), ::testing::Optional(true));
}

// A sub-byte row that does not fill a whole number of bytes (s4[3,15]: each
// row is 15*4=60 bits) has no byte stride for dim0, so the analysis cannot
// describe the slice. It must return std::nullopt (the annotation only
// enables an optimization) instead of failing compilation. Regression test
// for https://github.com/openxla/xla/issues/55638.
TEST_F(DynamicSliceAnalysisTest, SubByteNonByteAlignedRowReturnsNullopt) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s4[3,15]{1,0:E(4)}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s4[3,15]{1,0:E(4)} get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s4[1,15]{1,0:E(4)} dynamic-slice(input, ivar, c0),
          dynamic_slice_sizes={1,15}
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s4[3,15]{1,0:E(4)}) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s4[3,15]{1,0:E(4)}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(ivar, c3), direction=LT
    }

    ENTRY main {
      input = s4[3,15]{1,0:E(4)} parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s4[3,15]{1,0:E(4)}) tuple(c0, input)
      ROOT while = (s32[], s4[3,15]{1,0:E(4)}) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  EXPECT_FALSE(desc.has_value());
}

// Byte-aligned sub-byte rows (s4[3,16]: each row is 16*4/8=8 bytes) are
// still analyzed: offset=0, byte_stride=8.
TEST_F(DynamicSliceAnalysisTest, SubByteByteAlignedRowIsAnalyzed) {
  constexpr absl::string_view kHlo = R"(
    body {
      p0 = (s32[], s4[3,16]{1,0:E(4)}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s4[3,16]{1,0:E(4)} get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      slice = s4[1,16]{1,0:E(4)} dynamic-slice(input, ivar, c0),
          dynamic_slice_sizes={1,16}
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], s4[3,16]{1,0:E(4)}) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], s4[3,16]{1,0:E(4)}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(ivar, c3), direction=LT
    }

    ENTRY main {
      input = s4[3,16]{1,0:E(4)} parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], s4[3,16]{1,0:E(4)}) tuple(c0, input)
      ROOT while = (s32[], s4[3,16]{1,0:E(4)}) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto desc, AnalyzeByName(module.get(), "slice"));
  ASSERT_TRUE(desc.has_value());
  EXPECT_THAT(desc->offsets, VariantWith<Linear>(FieldsAre(0, 8)));
}

}  // namespace
}  // namespace xla::gpu
