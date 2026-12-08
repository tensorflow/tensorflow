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

#include "xla/hlo/transforms/simplifiers/reshape_mover.h"

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/pattern_matcher.h"
#include "xla/side_effect_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

namespace m = xla::match;

using ::absl_testing::IsOkAndHolds;

class ReshapeMoverTest : public HloHardwareIndependentTestBase {
 protected:
  static ReshapeMoverOptions KeepRearrangeBeforeWideningConvertOptions() {
    ReshapeMoverOptions options;
    options.keep_rearrange_before_widening_convert = true;
    return options;
  }

  // ReshapeMover relies on algsimp for cleanup.
  absl::Status RunPass(HloModule* module, bool change_expected,
                       ReshapeMoverOptions options = ReshapeMoverOptions{},
                       bool run_algsimp = false) {
    ABSL_ASSIGN_OR_RETURN(bool changed, RunHloPass(ReshapeMover(options), module));
    SCOPED_TRACE(module->ToString());
    EXPECT_EQ(changed, change_expected);
    TF_EXPECT_OK(RunHloPass(HloVerifier(HloVerifierOpts()), module).status());
    if (run_algsimp) {
      TF_EXPECT_OK(RunHloPass(HloPassFix<AlgebraicSimplifier>(
                                  AlgebraicSimplifierOptions()),
                              module)
                       .status());
    }
    return absl::OkStatus();
  }
};

TEST_F(ReshapeMoverTest, ReshapesWithDifferentInputShapesNotMoved) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      reshape0 = f32[8,7] reshape(f32[1,8,1,7] parameter(0))
      reshape1 = f32[8,7] reshape(f32[1,8,7,1] parameter(1))
      ROOT add = add(reshape0, reshape1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, OneConstantAndOneReshapesOnRngNotMoved) {
  // The reshape should not be moved, since rng0 is trivially reshapable and
  // therefore there are no nontrivial reshapes to move.
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      rng = f32[1,8,1,7,1] rng(f32[] constant(0), f32[] constant(1)), distribution=rng_uniform
      ROOT add = add(f32[8,7] reshape(rng), f32[8,7] constant({...}))
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, EquivalentReshapesMoved) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      reshape0 = f32[8,7] reshape(f32[1,8,1,7] parameter(0))
      reshape1 = f32[8,7] reshape(f32[1,8,1,7] parameter(1))
      ROOT add = f32[8,7] add(reshape0, reshape1)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Add(m::Parameter(0), m::Parameter(1)))));
}

TEST_F(ReshapeMoverTest, SinkReshapeBelowSelect) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      ROOT select = f32[2,3] select(
        pred[2,3] reshape(pred[6] parameter(0)),
        f32[2,3] reshape(f32[6] parameter(1)),
        f32[2,3] reshape(f32[6] parameter(2)))
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Select(m::Parameter(0), m::Parameter(1),
                                              m::Parameter(2)))));
}

TEST_F(ReshapeMoverTest, SinkReshapeBelowSelectWithConstant) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      ROOT select = f32[2,3] select(
        pred[2,3] reshape(pred[6] parameter(0)),
        f32[2,3] reshape(f32[6] parameter(1)),
        f32[2,3] constant({...}))
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Select(m::Parameter(0), m::Parameter(1),
                                              m::Reshape(m::Constant())))));
}

TEST_F(ReshapeMoverTest, OneParameterAndOneReshapeNotMoved) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      reshape0 = f32[8,7] reshape(f32[1,8,1,7] parameter(0))
      ROOT add = add(reshape0, f32[8,7] parameter(1))
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, DontSinkReshapesOfConstants) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      ROOT select = select(
        pred[3,2] parameter(0),
        f32[3,2] reshape(f32[2,3] constant({...})),
        f32[3,2] reshape(f32[2,3] constant({...})))
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, OneNontrivialReshapeMoved) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      ROOT add = add(
        f32[3,2] reshape(f32[2,3] parameter(0)),
        f32[3,2] constant({...}))
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(
                  m::Add(m::Parameter(0), m::Reshape(m::Constant())))));
}

TEST_F(ReshapeMoverTest, MultipleReshapes) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      add0 = f32[8,7,1] add(
        f32[8,7,1] reshape(f32[1,8,1,7] parameter(0)),
        f32[8,7,1] reshape(f32[1,8,1,7] parameter(1)))
      ROOT add1 = f32[8,7] add(
        f32[8,7] reshape(add0),
        f32[8,7] reshape(f32[8,7,1] parameter(2)))
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(
                  m::Add(m::Reshape(m::Add(m::Parameter(0), m::Parameter(1))),
                         m::Parameter(2)))));
}

TEST_F(ReshapeMoverTest, SinkTransposeAcrossBroadcastScalar) {
  const std::string hlo_string = R"(
    HloModule TransposeMulInversedTransposeModule
    ENTRY TransposeMulInversedTranspose {
      src0 = f32[20,8]{1,0} parameter(0)
      transpose0 = f32[8,20]{1,0} transpose(src0), dimensions={1,0}
      src1 = f32[] parameter(1)
      broadcast0 = f32[8,20]{1,0} broadcast(src1), dimensions={}
      ROOT multiply0 = f32[8,20]{1,0} multiply(transpose0, broadcast0)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true,
                       /*options=*/ReshapeMoverOptions{},
                       /*run_algsimp=*/true));
  SCOPED_TRACE(m->ToString());

  // ReshapeMover transforms to transpose(broadcast(param(1))), and then algsimp
  // transforms to broadcast'(param(1)).
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Multiply(
                  m::Parameter(0), m::Broadcast(m::Parameter(1))))));
}

TEST_F(ReshapeMoverTest, ReshapeWithUsersOutsideCandidatesNotSink) {
  const std::string hlo_string = R"(
    HloModule ReshapeWithUsersOutsideCandidates
    ENTRY ReshapeWithMultipleUsers {
      param0 = f32[20,8]{1,0} parameter(0)
      reshape0 = f32[8,20]{1,0} reshape(param0)
      param1 = f32[] parameter(1)
      broadcast0 = f32[8,20]{1,0} broadcast(param1), dimensions={}
      param2 = f32[20,8]{1,0} parameter(2)
      reshape1 = f32[8,20]{1,0} reshape(param2)
      param3 = f32[20,8]{1,0} parameter(3)
      reshape2 = f32[8,20]{1,0} reshape(param3)
      param4 = f32[8,20]{1,0} parameter(4)
      add0 = f32[8,20]{1,0} add(reshape0, broadcast0)
      add1 = f32[8,20]{1,0} add(reshape0, reshape1)
      add2 = f32[8,20]{1,0} add(reshape1, param4)
      ROOT tuple = (f32[8,20]{1,0},f32[8,20]{1,0},
        f32[8,20]{1,0}) tuple(add0, add1, add2)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, ReshapeNoUsersOutsideCandidatesSink1) {
  const std::string hlo_string = R"(
    HloModule ReshapeNoUsersOutsideCandidates1
    ENTRY ReshapeWithMultipleUsers1 {
      param0 = f32[20,8]{1,0} parameter(0)
      reshape0 = f32[8,20]{1,0} reshape(param0)
      param1 = f32[] parameter(1)
      broadcast0 = f32[8,20]{1,0} broadcast(param1), dimensions={}
      param2 = f32[20,8]{1,0} parameter(2)
      reshape1 = f32[8,20]{1,0} reshape(param2)
      param3 = f32[20,8]{1,0} parameter(3)
      reshape2 = f32[8,20]{1,0} reshape(param3)
      add0 = f32[8,20]{1,0} add(reshape0, broadcast0)
      add1 = f32[8,20]{1,0} add(reshape0, reshape1)
      add2 = f32[8,20]{1,0} add(reshape1, reshape2)
      ROOT tuple = (f32[8,20]{1,0},f32[8,20]{1,0},
        f32[8,20]{1,0}) tuple(add0, add1, add2)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true,
                       /*options=*/ReshapeMoverOptions{},
                       /*run_algsimp=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(
          m::Reshape(m::Add(m::Parameter(0), m::Broadcast(m::Parameter(1)))),
          m::Reshape(m::Add(m::Parameter(0), m::Parameter(2))),
          m::Reshape(m::Add(m::Parameter(2), m::Parameter(3))))));
}

TEST_F(ReshapeMoverTest, ReshapeNoUsersOutsideCandidatesSink2) {
  const std::string hlo_string = R"(
    HloModule ReshapeNoUsersOutsideCandidates2
    ENTRY ReshapeWithMultipleUsers2 {
      param0 = f32[20,8]{1,0} parameter(0)
      reshape0 = f32[8,20]{1,0} reshape(param0)
      ROOT add0 = f32[8,20]{1,0} add(reshape0, reshape0)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Add())));
}

TEST_F(ReshapeMoverTest, ReshapeOfRank1BroadcastIsNotTrivial) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3] broadcast(f32[2] parameter(0)), dimensions={0}
      b = f32[2,3] reshape(f32[6] parameter(1))
      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, ReshapeOfRank1BroadcastIsTrivial) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3] broadcast(f32[2] parameter(0)), dimensions={0}
      b = f32[2,3] reshape(f32[6] parameter(1))
      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

  ReshapeMoverOptions options;
  options.reshape_of_1d_broadcast_is_cheap = true;
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true, options));

  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(
          m::Add(m::Reshape(m::Broadcast(m::Parameter(0))), m::Parameter(1)))));
}

TEST_F(ReshapeMoverTest, ReshapeOfRank2BroadcastIsAllowed) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3,35] broadcast(f32[2,3] parameter(0)), dimensions={0,1}
      b = f32[2,3,35] reshape(f32[2,3,5,7] parameter(1))
      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ReshapeMoverOptions options;
  options.reshape_of_1d_broadcast_is_cheap = true;
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true,
                       /*options=*/options,
                       /*run_algsimp=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(
                  m::Add(m::Broadcast(m::Parameter(0)), m::Parameter(1)))));
}

TEST_F(ReshapeMoverTest, SinkDisallowedIfReshapeChangesBroadcastDims) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3,35] broadcast(f32[2,3] parameter(0)), dimensions={0,1}
      b = f32[2,3,35] reshape(f32[6,5,7] parameter(1))
      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, TransposeOfBroadcastIsAllowed) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3] broadcast(f32[2] parameter(0)), dimensions={0}
      b = f32[2,3] transpose(f32[3,2] parameter(1)), dimensions={1,0}

      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true,
                       /*options=*/ReshapeMoverOptions{},
                       /*run_algsimp=*/true));
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(
                  m::Add(m::Broadcast(m::Parameter(0)), m::Parameter(1)))));
}

TEST_F(ReshapeMoverTest, TransposeReordersBroadcastDims) {
  const std::string hlo_string = R"(
    HloModule test
    ENTRY test {
      a = f32[2,3,5] broadcast(f32[2,3] parameter(0)), dimensions={0,1}
      b = f32[2,3,5] transpose(f32[3,2,5] parameter(1)), dimensions={1,0,2}

      ROOT add0 = add(a, b)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/false));
}

TEST_F(ReshapeMoverTest, ShardingConsistencyPreservation) {
  const std::string hlo_string = R"(
    HloModule module

    ENTRY entry {
      copy.2424 = bf16[3,16,128]{2,1,0} parameter(0), sharding={replicated}
      dot.987 = bf16[3,16,128,4096]{3,2,1,0} parameter(1), sharding={devices=[1,8,1,1]0,1,2,3,4,5,6,7}
      reshape.5843 = bf16[3,16,128,1,4096]{4,3,2,1,0} reshape(dot.987), sharding={devices=[1,8,1,1,1]0,1,2,3,4,5,6,7}
      transpose.21172 = bf16[3,1,4096,16,128]{2,1,4,3,0} transpose(reshape.5843), dimensions={0,3,4,1,2}, sharding={devices=[1,1,1,8,1]0,1,2,3,4,5,6,7}
      reshape.291 = bf16[3,16,128]{2,1,0} reshape(copy.2424), sharding={devices=[1,8,1]0,1,2,3,4,5,6,7}
      broadcast.21176 = bf16[3,1,4096,16,128]{4,3,2,1,0} broadcast(reshape.291), dimensions={0,3,4}, sharding={devices=[1,1,1,8,1]0,1,2,3,4,5,6,7}
      multiply.21177 = bf16[3,1,4096,16,128]{2,1,4,3,0} multiply(transpose.21172, broadcast.21176), sharding={devices=[1,1,1,8,1]0,1,2,3,4,5,6,7}
      ROOT slice.21180 = bf16[1,1,4096,16,128]{4,3,2,1,0} slice(multiply.21177), slice={[1:2], [0:1], [0:4096], [0:16], [0:128]}, sharding={devices=[1,1,1,8,1]0,1,2,3,4,5,6,7}
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK(RunPass(m.get(), /*change_expected=*/true));
  auto elementwise_op = FindInstruction(m.get(), HloOpcode::kMultiply);
  EXPECT_FALSE(elementwise_op->has_sharding());
}

TEST_F(ReshapeMoverTest, InspectionDoesNotCrossCallBoundaries) {
  const std::string hlo_string = R"(
    HloModule test

    callee {
      p = f32[1,8,1,7] parameter(0)
      ROOT r = f32[8,7] reshape(p)
    }

    ENTRY test {
      p0 = f32[1,8,1,7] parameter(0)
      p1 = f32[1,8,1,7] parameter(1)
      r0 = f32[8,7] reshape(p0)
      call0 = f32[8,7] call(p1), to_apply=callee
      ROOT add = f32[8,7] add(r0, call0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest,
       DoesNotSinkRearrangeAcrossAllowedCallFrontendAttributes) {
  std::vector<absl::string_view> attr_keys(
      AllowedCallFrontendAttributes().begin(),
      AllowedCallFrontendAttributes().end());
  absl::c_sort(attr_keys);
  for (absl::string_view attr_key : attr_keys) {
    SCOPED_TRACE(attr_key);
    const std::string suffix =
        absl::StrCat("frontend_attributes={", attr_key, "=\"1\"}");
    const std::string user_reshape_hlo = std::string(R"hlo(
      HloModule test
      ENTRY test {
        p0 = f32[4,4,128] parameter(0)
        b1 = f32[16,128] broadcast(f32[] constant(1)), dimensions={}
        ROOT add = f32[16,128] add(f32[16,128] reshape(p0), b1), )hlo") +
                                         suffix + "\n}\n";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> user_reshape_module,
                         ParseAndReturnVerifiedModule(user_reshape_hlo));
    EXPECT_THAT(ReshapeMover().Run(user_reshape_module.get()),
                IsOkAndHolds(false));

    const std::string user_transpose_hlo = std::string(R"hlo(
      HloModule test
      ENTRY test {
        t0 = f32[16,128] transpose(f32[128,16] parameter(0)), dimensions={1,0}
        ROOT neg = f32[16,128] negate(t0), )hlo") +
                                           suffix + "\n}\n";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> user_transpose_module,
                         ParseAndReturnVerifiedModule(user_transpose_hlo));
    EXPECT_THAT(ReshapeMover().Run(user_transpose_module.get()),
                IsOkAndHolds(false));

    const std::string operand_reshape_hlo = std::string(R"hlo(
      HloModule test
      ENTRY test {
        r0 = f32[16,128] reshape(f32[2,8,128] parameter(0)), )hlo") +
                                            suffix + R"hlo(
        ROOT s0 = f32[16,128] sine(r0)
      }
    )hlo";
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> operand_reshape_module,
                         ParseAndReturnVerifiedModule(operand_reshape_hlo));
    EXPECT_THAT(ReshapeMover().Run(operand_reshape_module.get()),
                IsOkAndHolds(false));
  }

  constexpr absl::string_view kUninhibitedAttrHlo = R"hlo(
    HloModule test
    ENTRY test {
      r0 = bf16[16,128] reshape(bf16[4,4,128] parameter(0))
      b1 = bf16[16,128] broadcast(bf16[] constant(1)), dimensions={}
      ROOT a0 = bf16[16,128] add(r0, b1),
          frontend_attributes={allow_excess_precision="false"}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> uninhibited_module,
                       ParseAndReturnVerifiedModule(kUninhibitedAttrHlo));
  EXPECT_THAT(ReshapeMover().Run(uninhibited_module.get()), IsOkAndHolds(true));
  ASSERT_THAT(uninhibited_module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Add())));
}

TEST_F(ReshapeMoverTest, SinkingDoesNotCrossCallBoundaries) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %callee (
    // CHECK-DAG: %[[p0:.+]] = f32[1,8,1,7]{{.*}} parameter(0)
    // CHECK-DAG: %[[p1:.+]] = f32[1,8,1,7]{{.*}} parameter(1)
    // CHECK: %[[add:.+]] = f32[1,8,1,7]{{.*}} add(%[[p0]], %[[p1]])
    // CHECK: ROOT %[[r:.+]] = f32[8,7]{{.*}} reshape(%[[add]])
    callee {
      p0 = f32[1,8,1,7] parameter(0)
      p1 = f32[1,8,1,7] parameter(1)
      r0 = f32[8,7] reshape(p0)
      r1 = f32[8,7] reshape(p1)
      ROOT add = f32[8,7] add(r0, r1)
    }

    // CHECK-LABEL: ENTRY %test (
    // CHECK-DAG: %[[p0:.+]] = f32[1,8,1,7]{{.*}} parameter(0)
    // CHECK-DAG: %[[p1:.+]] = f32[1,8,1,7]{{.*}} parameter(1)
    // CHECK: ROOT %[[call:.+]] = f32[8,7]{{.*}} call(%[[p0]], %[[p1]]), to_apply=%callee
    ENTRY test {
      p0 = f32[1,8,1,7] parameter(0)
      p1 = f32[1,8,1,7] parameter(1)
      ROOT call = f32[8,7] call(p0, p1), to_apply=callee
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(ReshapeMoverTest, SinkingDoesNotCrossCallBoundariesFromCaller) {
  const std::string hlo_string = R"(
    HloModule test

    callee {
      p0 = f32[8,7] parameter(0)
      ROOT negate = f32[8,7] negate(p0)
    }

    ENTRY test {
      p0 = f32[1,8,1,7] parameter(0)
      r0 = f32[8,7] reshape(p0)
      ROOT call = f32[8,7] call(r0), to_apply=callee
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, DoesNotTargetCallOps) {
  const std::string hlo_string = R"(
    HloModule test

    callee {
      p0 = f32[8,7] parameter(0)
      p1 = f32[8,7] parameter(1)
      ROOT add = f32[8,7] add(p0, p1)
    }

    ENTRY test {
      p0 = f32[1,8,1,7] parameter(0)
      p1 = f32[1,8,1,7] parameter(1)
      r0 = f32[8,7] reshape(p0)
      r1 = f32[8,7] reshape(p1)
      ROOT call = f32[8,7] call(r0, r1), to_apply=callee
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest,
       SinkNonTrivialReshapeAndTransposeAcrossWideningConvertByDefault) {
  const std::string reshape_hlo = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024,6144] parameter(0)
      r0 = bf16[1,1024,4,6144] reshape(p0)
      ROOT c0 = f32[1,1024,4,6144] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto reshape_module,
                       ParseAndReturnVerifiedModule(reshape_hlo));
  EXPECT_THAT(ReshapeMover().Run(reshape_module.get()), IsOkAndHolds(true));
  EXPECT_THAT(reshape_module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::Parameter(0)))));

  const std::string transpose_hlo = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      t0 = bf16[1024,4] transpose(p0), dimensions={1,0}
      ROOT c0 = f32[1024,4] convert(t0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto transpose_module,
                       ParseAndReturnVerifiedModule(transpose_hlo));
  ASSERT_OK(RunPass(transpose_module.get(), /*change_expected=*/true,
                    ReshapeMoverOptions{}, /*run_algsimp=*/true));
  EXPECT_THAT(transpose_module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Convert(m::Parameter(0)))));
}

TEST_F(ReshapeMoverTest, DoNotSinkNonTrivialReshapeAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024,6144] parameter(0)
      r0 = bf16[1,1024,4,6144] reshape(p0)
      ROOT c0 = f32[1,1024,4,6144] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, DoNotSinkTransposeAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      t0 = bf16[1024,4] transpose(p0), dimensions={1,0}
      ROOT c0 = f32[1024,4] convert(t0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, SinkSizeOneDimReshapeAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[1,1024,1,6144] parameter(0)
      r0 = bf16[1024,6144] reshape(p0)
      ROOT c0 = f32[1024,6144] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::Parameter(0)))));
}

TEST_F(ReshapeMoverTest, SinkSizeOneDimTransposeAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[1,1024,6144] parameter(0)
      t0 = bf16[1024,1,6144] transpose(p0), dimensions={1,0,2}
      ROOT c0 = f32[1024,1,6144] convert(t0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(
                  m::Convert(m::Transpose(m::Transpose(m::Parameter(0)))))));
}

TEST_F(ReshapeMoverTest, SinkReshapeAcrossNarrowingConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = f32[4,1024] parameter(0)
      r0 = f32[1024,4] reshape(p0)
      ROOT c0 = bf16[1024,4] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::Parameter(0)))));
}

TEST_F(ReshapeMoverTest, SinkReshapeAcrossSameWidthConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = s32[4,1024] parameter(0)
      r0 = s32[1024,4] reshape(p0)
      ROOT c0 = f32[1024,4] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::Parameter(0)))));
}

TEST_F(ReshapeMoverTest, SinkReshapeUpToWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      r0 = bf16[1024,4] reshape(p0)
      n0 = bf16[1024,4] negate(r0)
      ROOT c0 = f32[1024,4] convert(n0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ReshapeMover pass(KeepRearrangeBeforeWideningConvertOptions());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Convert(m::Reshape(m::Negate(m::Parameter(0))))));
}

TEST_F(ReshapeMoverTest, SinkReshapeOfConvolutionAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      lhs = bf16[1024,256,1,1] parameter(0)
      rhs = bf16[2,8,256,256] parameter(1)
      conv = bf16[1024,2,8,256] convolution(lhs, rhs),
          window={size=2x8 pad=1_1x7_7 rhs_reversal=1x1},
          dim_labels=bf01_01io->b01f
      r0 = bf16[2,1,1024,8,256] reshape(conv)
      ROOT c0 = f32[2,1,1024,8,256] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(
                  m::Convolution(m::Parameter(0), m::Parameter(1))))));
}

TEST_F(ReshapeMoverTest, SinkTransposeOfDotAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      lhs = bf16[4,128] parameter(0)
      rhs = bf16[128,1024] parameter(1)
      dot = bf16[4,1024] dot(lhs, rhs),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
      t0 = bf16[1024,4] transpose(dot), dimensions={1,0}
      ROOT c0 = f32[1024,4] convert(t0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK(RunPass(module.get(), /*change_expected=*/true,
                    KeepRearrangeBeforeWideningConvertOptions(),
                    /*run_algsimp=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(
                  m::Convert(m::Dot(m::Parameter(0), m::Parameter(1))))));
}

TEST_F(ReshapeMoverTest,
       SinkReshapeOfConvertedConvolutionAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      lhs = bf16[1024,256,1,1] parameter(0)
      rhs = bf16[2,8,256,256] parameter(1)
      conv = f32[1024,2,8,256] convolution(lhs, rhs),
          window={size=2x8 pad=1_1x7_7 rhs_reversal=1x1},
          dim_labels=bf01_01io->b01f
      c_narrow = bf16[1024,2,8,256] convert(conv)
      r0 = bf16[2,1,1024,8,256] reshape(c_narrow)
      ROOT c_wide = f32[2,1,1024,8,256] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::Convert(
                  m::Convolution(m::Parameter(0), m::Parameter(1)))))));
}

TEST_F(ReshapeMoverTest, DoNotSinkReshapeOfConvertedAddAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = f32[4,1024] parameter(0)
      p1 = f32[4,1024] parameter(1)
      a0 = f32[4,1024] add(p0, p1)
      c_narrow = bf16[4,1024] convert(a0)
      r0 = bf16[1024,4] reshape(c_narrow)
      ROOT c_wide = f32[1024,4] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, SinkReshapeAcrossWideningConvertIntoRearrangeUser) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      r0 = bf16[1024,4] reshape(p0)
      c0 = f32[1024,4] convert(r0)
      ROOT r1 = f32[4,1024] reshape(c0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK(RunPass(module.get(), /*change_expected=*/true,
                    KeepRearrangeBeforeWideningConvertOptions(),
                    /*run_algsimp=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Convert(m::Parameter(0))));
}

TEST_F(ReshapeMoverTest,
       SinkReshapeOfReducedPrecisionRaggedDotAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      lhs = bf16[2,4,128] parameter(0)
      rhs = bf16[2,128,1024] parameter(1)
      group_sizes = s32[2] parameter(2)
      rdot = f32[2,4,1024] ragged-dot(lhs, rhs, group_sizes),
          lhs_contracting_dims={2}, rhs_contracting_dims={1},
          lhs_ragged_dims={1}, rhs_group_dims={0}
      c_narrow = bf16[2,4,1024] convert(rdot)
      rp = bf16[2,4,1024] reduce-precision(c_narrow),
          exponent_bits=8, mantissa_bits=7
      r0 = bf16[8,1024] reshape(rp)
      ROOT c_wide = f32[8,1024] convert(r0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(m::ReducePrecision(
                  m::Convert(m::Op().WithOpcode(HloOpcode::kRaggedDot)))))));
}

TEST_F(ReshapeMoverTest, DoNotSinkReshapeAcrossWideningConvertWithMixedUsers) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      p1 = f32[1024,4] parameter(1)
      r0 = bf16[1024,4] reshape(p0)
      c0 = f32[1024,4] convert(r0)
      r1 = f32[4,1024] reshape(c0)
      a0 = f32[1024,4] add(c0, p1)
      ROOT out = (f32[4,1024], f32[1024,4]) tuple(r1, a0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest,
       DoNotSinkReshapeAcrossRootWideningConvertWithRearrangeUser) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[4,1024] parameter(0)
      r0 = bf16[1024,4] reshape(p0)
      ROOT c0 = f32[1024,4] convert(r0)
      r1 = f32[4,1024] reshape(c0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, DoNotSinkReshapeAcrossPredAndComplexWideningConverts) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = pred[4,1024] parameter(0)
      r0 = pred[1024,4] reshape(p0)
      c0 = f32[1024,4] convert(r0)
      r1 = f32[4,1024] reshape(c0)
      c1 = c64[4,1024] convert(r1)
      ROOT out = (f32[1024,4], c64[4,1024]) tuple(c0, c1)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(false));
}

TEST_F(ReshapeMoverTest, SinkReshapeAcrossWideningConvertIntoCustomCallUser) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[512,2,8,256] parameter(0)
      r0 = bf16[512,2,16,128] reshape(p0)
      c0 = f32[512,2,16,128] convert(r0)
      ROOT cc = f32[512,2,16,128] custom-call(c0), custom_call_target="foo"
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::CustomCall(m::Reshape(m::Convert(m::Parameter(0))))));
}

TEST_F(ReshapeMoverTest, SinkReshapeOfSliceAcrossWideningConvert) {
  const std::string hlo_string = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[512,2,256] parameter(0)
      s0 = bf16[512,2,192] slice(p0), slice={[0:512], [0:2], [0:192]}
      r0 = bf16[512,2,3,64] reshape(s0)
      c0 = f32[512,2,3,64] convert(r0)
      ROOT n0 = f32[512,2,3,64] negate(c0)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(ReshapeMover(KeepRearrangeBeforeWideningConvertOptions())
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Negate(m::Reshape(m::Convert(m::Slice(m::Parameter(0)))))));
}

}  // namespace
}  // namespace xla
