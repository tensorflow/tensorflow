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

#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/memory_annotations.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/shape_inference.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
namespace m = match;
namespace op = xla::testing::opcode_matchers;

class AlgebraicSimplifierTest : public HloHardwareIndependentTestBase {
 public:
  AlgebraicSimplifierTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/true,
            LayoutAssignment::InstructionCanChangeLayout) {
    // For testing, we don't run to fixed point so that we can test the
    // simplification of each op handling in isolation.
    default_options_.set_run_to_fixed_point(false);
  }

 protected:
  AlgebraicSimplifierOptions default_options_;
};

// clang-format off
const char* non_neg_ops[] = {"abs(p0)",
                             "constant(0.0)",
                             "constant(0.1)",
                             "constant(inf)",
                             "exponential(p0)",
                             "maximum(p0, a1)",
                             "maximum(a1, p0)",
                             "minimum(a0, a1)",
                             "multiply(p0, p0)",
                             "power(a0, p1)",
                             "select(pred0, a0, a1)",
                             "select(pred0, a1, a0)"};

const char* arb_sign_ops[] = {"constant(-0.0)",
                              "constant(-0.1)",
                              "constant(-inf)",
                              "constant(nan)",
                              "cosine(p0)",
                              "custom-call(a1), custom_call_target=\"foobar\"",
                              "maximum(p0, p1)",
                              "maximum(p1, p0)",
                              "minimum(a0, p1)",
                              "minimum(p0, a1)",
                              "minimum(p0, p1)",
                              "multiply(p0, a1)",
                              "multiply(a1, p0)",
                              "negate(p0)",
                              "power(p0, p1)",
                              "select(pred0, a1, p0)",
                              "select(pred0, p0, a1)"};
// clang-format on

// Test that the result of particular operations is always non-negative
TEST_F(AlgebraicSimplifierTest, IsNonNegative_Op) {
  for (const auto* op : non_neg_ops) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = f32[] parameter(0)
        a0 = f32[] abs(p0)
        p1 = f32[] parameter(1)
        a1 = f32[] abs(p1)
        pred0 = pred[] parameter(2)
        ROOT y = f32[] %s
      }
    )",
                                            op);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_TRUE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

// Test that the result of particular operations might be negative
TEST_F(AlgebraicSimplifierTest, IsNonNegative_Op_NegativeTestCase) {
  for (const auto op : arb_sign_ops) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = f32[] parameter(0)
        a0 = f32[] abs(p0)
        p1 = f32[] parameter(1)
        a1 = f32[] abs(p1)
        pred0 = pred[] parameter(2)
        ROOT y = f32[] %s
      }
    )",
                                            op);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

TEST_F(AlgebraicSimplifierTest,
       IsNonNegativeSignedIntegerOverflowNegativeTestCase) {
  for (const auto op : {"abs(p0)", "multiply(p0, p0)"}) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = s8[] parameter(0)
        ROOT y = s8[] %s
      }
    )",
                                            op);
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    EXPECT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

TEST_F(AlgebraicSimplifierTest, IsNonNegativeSignedIntegerPowerCanOverflow) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY test {
      base = s8[] constant(7)
      exponent = s8[] constant(7)
      ROOT power = s8[] power(base, exponent)
    }
  )"));
  EXPECT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
      m->entry_computation()->root_instruction(), default_options_));
}

TEST_F(AlgebraicSimplifierTest, IsNonNegativeSignedIntegerIotaCanOverflow) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY test {
      ROOT iota = s8[129] iota(), iota_dimension=0
    }
  )"));
  ASSERT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
      m->entry_computation()->root_instruction(), default_options_));
}

TEST_F(AlgebraicSimplifierTest, IsNonNegativeSignedIntegerIotaFitsRange) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY test {
      ROOT iota = s8[128] iota(), iota_dimension=0
    }
  )"));
  ASSERT_TRUE(AlgebraicSimplifierVisitor::IsNonNegative(
      m->entry_computation()->root_instruction(), default_options_));
}

TEST_F(AlgebraicSimplifierTest,
       IsNonNegativeSignedIntegerAbsOfNonNegativeOperand) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY test {
      iota = s8[128] iota(), iota_dimension=0
      ROOT abs = s8[128] abs(iota)
    }
  )"));
  ASSERT_TRUE(AlgebraicSimplifierVisitor::IsNonNegative(
      m->entry_computation()->root_instruction(), default_options_));
}

// Test that the result of Broadcast is non-negative if its operand is
// non-negative
TEST_F(AlgebraicSimplifierTest, IsNonNegative_Broadcast) {
  for (const auto op : non_neg_ops) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = f32[] parameter(0)
        a0 = f32[] abs(p0)
        p1 = f32[] parameter(1)
        a1 = f32[] abs(p1)
        pred0 = pred[] parameter(2)
        y = f32[] %s
        ROOT b = f32[4,8] broadcast(y), dimensions={}
      }
    )",
                                            op);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_TRUE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

// Test that the result of Broadcast might be negative if its oprand is
// not non-negative
TEST_F(AlgebraicSimplifierTest, IsNonNegative_Broadcast_NegativeTestCase) {
  for (const auto op : arb_sign_ops) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = f32[] parameter(0)
        a0 = f32[] abs(p0)
        p1 = f32[] parameter(1)
        a1 = f32[] abs(p1)
        pred0 = pred[] parameter(2)
        y = f32[] %s
        ROOT b = f32[4,8] broadcast(y), dimensions={}
      }
    )",
                                            op);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

// Test that the result #2 of custom-call batchNormalizationForwardTraining is
// non-negative
TEST_F(AlgebraicSimplifierTest,
       IsNonNegative_CustomCall_BatchNormalizationForwardTraining) {
  const auto kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[128,32,2,112] parameter(0)
      p1 = f32[32] parameter(1)
      p2 = f32[32] parameter(2)
      c0 = f32[] constant(0.001)
      c1 = s64[] constant(1)
      cc0 = (f32[128,32,2,112], f32[32], f32[32]) custom-call(p0, p1, p2, c0, c1), custom_call_target="__cudnn$batchNormalizationForwardTraining"
      ROOT t2 = f32[32] get-tuple-element(cc0), index=2
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  default_options_.set_cudnn_batchnorm_forward_training_metadata(
      "__cudnn$batchNormalizationForwardTraining");
  ASSERT_TRUE(AlgebraicSimplifierVisitor::IsNonNegative(
      m->entry_computation()->root_instruction(), default_options_));
}

// Test that the results #0 and #1 of custom-call
// batchNormalizationForwardTraining can have arbitrary sign
TEST_F(
    AlgebraicSimplifierTest,
    IsNonNegative_CustomCall_BatchNormalizationForwardTraining_NegativeTestCase_index1) {  // NOLINT(whitespace/line_length)
  for (const auto op : {"f32[128,32,2,112] get-tuple-element(cc0), index=0",
                        "f32[32] get-tuple-element(cc0), index=1"}) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = f32[128,32,2,112] parameter(0)
        p1 = f32[32] parameter(1)
        p2 = f32[32] parameter(2)
        c0 = f32[] constant(0.001)
        c1 = s64[] constant(1)
        cc0 = (f32[128,32,2,112], f32[32], f32[32]) custom-call(p0, p1, p2, c0, c1), custom_call_target="__cudnn$batchNormalizationForwardTraining"
        ROOT t1 = %s
      }
    )",
                                            op);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    default_options_.set_cudnn_batchnorm_forward_training_metadata(
        "__cudnn$batchNormalizationForwardTraining");
    ASSERT_FALSE(AlgebraicSimplifierVisitor::IsNonNegative(
        m->entry_computation()->root_instruction(), default_options_));
  }
}

// Test that A + 0 is simplified to A
TEST_F(AlgebraicSimplifierTest, AddZero) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

TEST_F(AlgebraicSimplifierTest, AddSubSame) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      sub = f32[] subtract(y, x)
      ROOT add = f32[] add(x, sub)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  // By default enable_fast_math is false.
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());

  // Set enable_fast_math to true.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, AddSubSameCommutative) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      sub = f32[] subtract(y, x)
      ROOT add = f32[] add(sub, x)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, AddSubSameInt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = s32[] parameter(0)
      y = s32[] parameter(1)
      sub = s32[] subtract(y, x)
      ROOT add = s32[] add(x, sub)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SubSubSame) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      sub_inner = f32[] subtract(x, y)
      ROOT sub = f32[] subtract(x, sub_inner)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SubAddSame) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      add = f32[] add(x, y)
      ROOT sub = f32[] subtract(x, add)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Negate(m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, AddSubSame2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      add = f32[] add(x, y)
      ROOT sub = f32[] subtract(add, x)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, FactorIntegerAddition) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[8] parameter(0)
      p1 = s32[8] parameter(1)
      p2 = s32[8] parameter(2)
      x = s32[8] multiply(p0, p2)
      y = s32[8] multiply(p1, p2)
      ROOT sum = s32[8] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MultiplyAnyOrder(
          m::AddAnyOrder(m::Parameter(0), m::Parameter(1)), m::Parameter(2))));
}

// A*C + B*C => (A+B)*C if C is a floating-point power of 2.
TEST_F(AlgebraicSimplifierTest, FactorFpAddition) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      c = f32[] constant(0.125)
      x = f32[] multiply(p0, c)
      y = f32[] multiply(p1, c)
      ROOT sum = f32[] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::AddAnyOrder(m::Parameter(0), m::Parameter(1)),
                  m::ConstantScalar(0.125))));
}

// Reshape-transpose chain is eliminated since effective transposes
// compose to identity permutation.
TEST_F(AlgebraicSimplifierTest, EliminateReshapeTransposeChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
       %param = f32[224,4,1,4096] parameter(0)
  %transpose.7800 = f32[224,4096,4,1] transpose(%param), dimensions={0,3,1,2}
  %reshape.96335 = f32[224,4096,4] reshape(%transpose.7800)
  %transpose.8665 = f32[224,4,4096] transpose(%reshape.96335), dimensions={0,2,1}
  ROOT %reshape.96336 = f32[224,4,1,4096] reshape(%transpose.8665)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier(default_options_).Run(m.get()).value();
  VLOG(2) << "Module after: " << m->ToString();
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, EliminateBitcastTransposeChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = f32[10, 20] parameter(0)
      transpose = f32[20, 10] transpose(param), dimensions={1, 0}
      bitcast = f32[1, 20, 10] reshape(transpose)
      transpose2 = f32[1, 10, 20] transpose(bitcast), dimensions={0, 2, 1}
      ROOT bitcast2 = f32[10, 20] reshape(transpose2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, EliminateBitcastTransposeChain_DifferentTypes) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = f32[10, 20] parameter(0)
      transpose = f32[20, 10] transpose(param), dimensions={1, 0}
      bitcast = s32[1, 20, 10] bitcast(transpose)
      transpose2 = s32[1, 10, 20] transpose(bitcast), dimensions={0, 2, 1}
      ROOT bitcast2 = f32[10, 20] bitcast(transpose2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, BitcastTransposeChainReshapeIsBitcast) {
  const std::string hlo_string = R"(
    HloModule m
    ENTRY test {
      p0 = bf16[512,16,3072]{2,1,0} parameter(0)
      transpose.3 = bf16[512,3072,16]{2,1,0} transpose(p0), dimensions={0,2,1}
      bitcast = bf16[1,512,3072,16]{3,2,1,0} bitcast(transpose.3)
      transpose.2 = bf16[1,512,16,3072]{3,2,1,0} transpose(bitcast), dimensions={0,1,3,2}
      ROOT bitcast.1 = bf16[8192,3072]{1,0} bitcast(transpose.2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, LayoutSensitive_EqualShapes_StartTranspose) {
  const std::string hlo_string = R"(
    HloModule m
    ENTRY test {
      p0 = f32[2,3]{1,0} parameter(0)
      t1 = f32[3,2]{1,0} transpose(p0), dimensions={1,0}
      b1 = f32[1,3,2]{2,1,0} bitcast(t1)
      t2 = f32[1,2,3]{2,1,0} transpose(b1), dimensions={0,2,1}
      ROOT b2 = f32[2,3]{1,0} bitcast(t2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

// Reshape-transpose chain is not eliminated since effective transposes
// do not compose to identity permutation.
TEST_F(AlgebraicSimplifierTest, NotEliminateReshapeTransposeChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      %param = f32[4,4,1,4] parameter(0)
      %transpose.7800 = f32[4,4,4,1] transpose(%param), dimensions={1,0,3,2}
      %reshape.96335 = f32[4,4,4] reshape(%transpose.7800)
      %transpose.8665 = f32[4,4,4] transpose(%reshape.96335), dimensions={0,2,1}
      ROOT %reshape.96336 = f32[4,4,1,4] reshape(%transpose.8665)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// Reshape-transpose chain is not eliminated since the transpose is identity
// permutation.
TEST_F(AlgebraicSimplifierTest, NotEliminateReshapeTransposeChain2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      %param = f32[4,4,1,4] parameter(0)
      %reshape.96335 = f32[4,4,4] reshape(%param)
      %transpose.8665 = f32[4,4,4] transpose(%reshape.96335), dimensions={0,1,2}
      ROOT %reshape.96336 = f32[4,4,1,4] reshape(%transpose.8665)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape()));
  VLOG(2) << "Module after: " << m->ToString();
}

// (Abs(A)) * (Abs(A)) => (A*A)
TEST_F(AlgebraicSimplifierTest, SquareOfAbs) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = f32[] parameter(0)
      a = f32[] abs(p)
      ROOT z = f32[] multiply(a, a)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(0))));
}

// (A*C1) * (B*C2) => (A*B)*(C1*C2)
TEST_F(AlgebraicSimplifierTest, MultiplyChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      c = f32[] constant(2)
      d = f32[] constant(4)
      x = f32[] multiply(p0, c)
      y = f32[] multiply(p1, d)
      ROOT z = f32[] multiply(x, y)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MultiplyAnyOrder(
          m::MultiplyAnyOrder(m::Parameter(0), m::Parameter(1)),
          m::MultiplyAnyOrder(m::ConstantScalar(2), m::ConstantScalar(4)))));
}

// (a*C1)*C2 => a*(C1*C2)
TEST_F(AlgebraicSimplifierTest, MultiplyChain2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      a = f32[] constant(2)
      b = f32[] constant(4)
      c = f32[] multiply(p0, a)
      ROOT y = f32[] multiply(c, b)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::Parameter(0), m::MultiplyAnyOrder(m::ConstantScalar(2),
                                                       m::ConstantScalar(4)))));
}

// MUL(MUL(X, BROADCAST(constant)), BROADCAST(Y)) ==>
// MUL(X, BROADCAST(MUL(Y, BROADCAST(constant))))
TEST_F(AlgebraicSimplifierTest, MultiplyBroadcastReassoc) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[2,2] parameter(0)
      p1 = f32[] parameter(1)
      b = f32[] constant(2)
      c = f32[2, 2] broadcast(b), dimensions={}
      x = f32[2,2] multiply(p0, c)
      y = f32[2,2] broadcast(p1), dimensions={}
      ROOT z = f32[2,2] multiply(y, x)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::Parameter(0), m::Broadcast(m::MultiplyAnyOrder(
                                       m::Parameter(1), m::Constant())))));
}

// Mul(Add(Conv(input, filter), bias), Broadcast(constant)) => Conv(input,
// Mul(filter, Broadcast(constant))), Mul(bias, Broadcast(constant)))
TEST_F(AlgebraicSimplifierTest, ReorderConvAddMul) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      input = f32[5,4,4,1] parameter(0)
      filter = f32[2,2,1,2] constant({{{{1.1, 1.2}}, {{2.1, 2.2}}},
                                      {{{3.1, 3.2}}, {{4.1, 4.2}}}})
      conv = f32[5,3,3,2] convolution(input, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      bias = f32[5,3,3,2] parameter(1)
      add = f32[5,3,3,2] add(conv, bias)
      constant = f32[2] constant({1.0, 1.1})
      bcast = f32[5,3,3,2] broadcast(constant), dimensions={3}
      ROOT multiply = f32[5,3,3,2] multiply(add, bcast)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_conv_add_multiply_reorder(true);
  ASSERT_TRUE(AlgebraicSimplifier(opts).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::AddAnyOrder(
                  m::Convolution(
                      m::Parameter(0),
                      m::Multiply(m::Constant(), m::Broadcast(m::Constant()))),
                  m::Multiply(m::Parameter(1), m::Broadcast(m::Constant())))));
}

TEST_F(AlgebraicSimplifierTest, DoNotReorderConvAddMulWhenDisabled) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      input = f32[5,4,4,1] parameter(0)
      filter = f32[2,2,1,2] constant({{{{1.1, 1.2}}, {{2.1, 2.2}}},
                                      {{{3.1, 3.2}}, {{4.1, 4.2}}}})
      conv = f32[5,3,3,2] convolution(input, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      bias = f32[5,3,3,2] parameter(1)
      add = f32[5,3,3,2] add(conv, bias)
      constant = f32[2] constant({1.0, 1.1})
      bcast = f32[5,3,3,2] broadcast(constant), dimensions={3}
      ROOT multiply = f32[5,3,3,2] multiply(add, bcast)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_conv_add_multiply_reorder(false);
  EXPECT_FALSE(AlgebraicSimplifier(opts).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       DoNotReorderConvAddMulWithUnmatchingOutputFeatureDimension) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      input = f32[5,3,3,1] parameter(0)
      filter = f32[2,2,1,2] constant({{{{1.1, 1.2}}, {{2.1, 2.2}}},
                                      {{{3.1, 3.2}}, {{4.1, 4.2}}}})
      conv = f32[5,2,2,2] convolution(input, filter),
               window={size=2x2}, dim_labels=b01f_01io->b01f
      bias = f32[5,2,2,2] parameter(1)
      add = f32[5,2,2,2] add(conv, bias)
      constant = f32[2] constant({1.0, 1.1})
      bcast = f32[5,2,2,2] broadcast(constant), dimensions={2}
      ROOT multiply = f32[5,2,2,2] multiply(add, bcast)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_conv_add_multiply_reorder(true);
  EXPECT_FALSE(AlgebraicSimplifier(opts).Run(m.get()).value());
}

// A*C + B*C => (A+B)*C if C is a broadcast of a floating-point power of 2.
TEST_F(AlgebraicSimplifierTest, FactorFpAdditionWithBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      c = f32[] constant(0.125)
      b = f32[4] broadcast(c), dimensions={}
      x = f32[4] multiply(p0, b)
      y = f32[4] multiply(p1, b)
      ROOT sum = f32[4] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::AddAnyOrder(m::Parameter(0), m::Parameter(1)),
                  m::Broadcast(m::ConstantScalar(0.125)))));
}

// A*C + B*C => (A+B)*C simplification should not happen if C is not a
// floating-point power of 2.
TEST_F(AlgebraicSimplifierTest, FactorFpAdditionNotPowerOf2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      c = f32[] constant(0.3)
      x = f32[] multiply(p0, c)
      y = f32[] multiply(p1, c)
      ROOT sum = f32[] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// A*C + B*C => (A+B)*C simplification should not happen if A, B, and C are
// complex numbers.
TEST_F(AlgebraicSimplifierTest, FactorFpAdditionComplex) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = c64[8] parameter(0)
      p1 = c64[8] parameter(1)
      p2 = c64[8] parameter(2)
      x = c64[8] multiply(p0, p2)
      y = c64[8] multiply(p1, p2)
      ROOT sum = c64[8] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// A*C + B*C => (A+B)*C simplification is OK if A, B, and C are complex.
TEST_F(AlgebraicSimplifierTest, FactorFpAdditionBfloat16) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[4] parameter(0)
      p1 = bf16[4] parameter(1)
      c = bf16[] constant(0.125)
      b = bf16[4] broadcast(c), dimensions={}
      x = bf16[4] multiply(p0, b)
      y = bf16[4] multiply(p1, b)
      ROOT sum = bf16[4] add(x, y)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::AddAnyOrder(m::Parameter(0), m::Parameter(1)),
                  m::Broadcast(m::ConstantScalar(0.125)))));
}

TEST_F(AlgebraicSimplifierTest, UnsignedDivideByPowerOf2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = u32[4] parameter(0)
      c = u32[] constant(8)
      b = u32[4] broadcast(c), dimensions={}
      ROOT d = u32[4] divide(p, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ShiftRightLogical(
                  m::Parameter(0), m::Broadcast(m::ConstantScalar(3)))));
}

TEST_F(AlgebraicSimplifierTest, SignedDivideByPowerOf2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = s32[4] parameter(0)
      c = s32[] constant(8)
      b = s32[4] broadcast(c), dimensions={}
      ROOT d = s32[4] divide(p, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto match_dividend_is_negative =
      m::Lt(m::Parameter(0), m::Broadcast(m::ConstantScalar(0)));
  auto match_abs = m::Select(match_dividend_is_negative,
                             m::Negate(m::Parameter(0)), m::Parameter(0));
  auto match_shift =
      m::ShiftRightLogical(match_abs, m::Broadcast(m::ConstantScalar(3)));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Select(match_dividend_is_negative,
                                   m::Negate(match_shift), match_shift)));
}

TEST_F(AlgebraicSimplifierTest, UnsignedRemainderByPowerOf2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = u32[4] parameter(0)
      c = u32[] constant(8)
      b = u32[4] broadcast(c), dimensions={}
      ROOT r = u32[4] remainder(p, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::AndAnyOrder(m::Parameter(0),
                                        m::Broadcast(m::ConstantScalar(7)))));
}

TEST_F(AlgebraicSimplifierTest, SignedRemainderByPowerOf2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = s32[4] parameter(0)
      c = s32[] constant(8)
      b = s32[4] broadcast(c), dimensions={}
      ROOT r = s32[4] remainder(p, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto match_dividend_is_negative =
      m::Lt(m::Parameter(0), m::Broadcast(m::ConstantScalar(0)));
  auto match_abs = m::Select(match_dividend_is_negative,
                             m::Negate(m::Parameter(0)), m::Parameter(0));
  auto match_and =
      m::AndAnyOrder(match_abs, m::Broadcast(m::ConstantScalar(7)));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Select(match_dividend_is_negative,
                                   m::Negate(match_and), match_and)));
}

// Test that A * 0 is simplified to 0
TEST_F(AlgebraicSimplifierTest, MulZero) {
  auto m = CreateNewVerifiedModule();
  Shape r0s32 = ShapeUtil::MakeShape(S32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0s32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0s32, HloOpcode::kMultiply, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_EQ(computation->root_instruction(), zero);
}

TEST_F(AlgebraicSimplifierTest, FastMulZero) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kMultiply, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_EQ(computation->root_instruction(), zero);
}

TEST_F(AlgebraicSimplifierTest, MultiplyReassociateMergeConstants) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      c0 = f32[] constant(2.0)
      c1 = f32[] constant(3.0)
      multiply0 = f32[] multiply(p0, c0)
      ROOT multiply1 = f32[] multiply(multiply0, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0),
                                     m::Multiply(m::ConstantScalar(2.0),
                                                 m::ConstantScalar(3.0)))));
}

TEST_F(AlgebraicSimplifierTest, MultiplyReassociateMergeBroadcastedConstants) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(2.0)
      c1 = f32[] constant(3.0)
      b0 = f32[4] broadcast(c0), dimensions={}
      b1 = f32[4] broadcast(c1), dimensions={}
      multiply0 = f32[4] multiply(p0, b0)
      ROOT multiply1 = f32[4] multiply(multiply0, b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Multiply(
          m::Parameter(0), m::Broadcast(m::Multiply(m::ConstantScalar(2.0),
                                                    m::ConstantScalar(3.0))))));
}

TEST_F(AlgebraicSimplifierTest, ElementwiseSinkMultipleBroadcastsScalar) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      b0 = f32[4] broadcast(p0), dimensions={}
      b1 = f32[4] broadcast(p1), dimensions={}
      ROOT multiply = f32[4] multiply(b1, b0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Broadcast(m::Multiply(m::Broadcast(m::Parameter(1)),
                                          m::Broadcast(m::Parameter(0))))));
}

TEST_F(AlgebraicSimplifierTest, ElementwiseSinkMultipleBroadcastsConstantMix) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(2.0)
      b0 = f32[4,2] broadcast(c0), dimensions={}
      b1 = f32[4,2] broadcast(p0), dimensions={0}
      ROOT multiply = f32[4,2] multiply(b1, b0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Multiply(
                  m::Parameter(0), m::Broadcast(m::ConstantScalar(2.0))))));
}

TEST_F(AlgebraicSimplifierTest, ElementwiseSinkMultipleBroadcastsNonScalar) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      b0 = f32[4,2] broadcast(p0), dimensions={0}
      b1 = f32[4,2] broadcast(p1), dimensions={0}
      ROOT multiply = f32[4,2] multiply(b1, b0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Broadcast(m::Multiply(m::Parameter(1), m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, ElementwiseNoSinkBroadcastsDifferentDims) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      p1 = f32[8] parameter(1)
      b0 = f32[4,8] broadcast(p0), dimensions={0}
      b1 = f32[4,8] broadcast(p1), dimensions={1}
      ROOT multiply = f32[4,8] multiply(b1, b0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Broadcast(m::Parameter(1)),
                                     m::Broadcast(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest,
       MultiplyReassociateMultiplyOfConstantAndBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      c0 = f32[4] constant({2.0, 3.0, 4.0, 5.0})
      c1 = f32[] constant(3.0)
      c2 = f32[] constant(4.0)
      b0 = f32[4] broadcast(c1), dimensions={}
      b1 = f32[4] broadcast(c2), dimensions={}
      multiply0 = f32[4] multiply(c0, b0)
      ROOT multiply1 = f32[4] multiply(multiply0, b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Multiply(
          m::Constant(), m::Broadcast(m::Multiply(m::ConstantScalar(3.0),
                                                  m::ConstantScalar(4.0))))));
}

// Test that select(true, a, b) is simplified to a
TEST_F(AlgebraicSimplifierTest, SelectTrue) {
  Shape r0s32 = ShapeUtil::MakeShape(S32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0s32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0s32, "param1"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0s32, HloOpcode::kSelect, one, param0, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_EQ(computation->root_instruction(), param0);
}

// Test that select(true, a, b) is not simplified to a when mixed precision
TEST_F(AlgebraicSimplifierTest, SelectTrueMixedPrecision) {
  Shape r0bf16 = ShapeUtil::MakeShape(BF16, {});
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0bf16, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0f32, HloOpcode::kSelect, one, param0, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

// Test that select(false, a, b) is simplified to b
TEST_F(AlgebraicSimplifierTest, SelectFalse) {
  Shape r0s32 = ShapeUtil::MakeShape(S32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0s32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0s32, "param1"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0s32, HloOpcode::kSelect, zero, param0, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_EQ(computation->root_instruction(), param1);
}

// Test that select(false a, b) is not simplified to a when mixed precision
TEST_F(AlgebraicSimplifierTest, SelectFalseMixedPrecision) {
  Shape r0bf16 = ShapeUtil::MakeShape(BF16, {});
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0bf16, "param1"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0f32, HloOpcode::kSelect, one, param0, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

// The degenerate broadcast becomes a reshape before the select is visited, so
// the select must see through the reshape (and other element-subset ops) to
// simplify in a single pass.
TEST_F(AlgebraicSimplifierTest, SelectTrueDegenerateBroadcastInSinglePass) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1,2] parameter(0)
      p1 = f32[1,2] parameter(1)
      idx = s32[] parameter(2)
      zero = s32[] constant(0)
      c_true = pred[] constant(true)
      b_true = pred[] broadcast(c_true), dimensions={}
      r_true = pred[3,2] broadcast(b_true), dimensions={}
      t_true = pred[2,3] transpose(r_true), dimensions={1,0}
      rev_true = pred[2,3] reverse(t_true), dimensions={0}
      cp_true = pred[2,3] copy(rev_true)
      sl_true = pred[2,2] slice(cp_true), slice={[0:2], [0:2]}
      ds_true = pred[1,2] dynamic-slice(sl_true, idx, zero), dynamic_slice_sizes={1,2}
      ROOT sel = f32[1,2] select(ds_true, p0, p1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

// Test that select(a, b, b) is simplified to b
TEST_F(AlgebraicSimplifierTest, SelectIdentical) {
  Shape r0s32 = ShapeUtil::MakeShape(S32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0s32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0s32, "param1"));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0s32, HloOpcode::kSelect, param0, param1, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_EQ(computation->root_instruction(), param1);
}

// Test that select(a, b, b) is not simplified to a when mixed precision
TEST_F(AlgebraicSimplifierTest, SelectIdenticalMixedPrecision) {
  Shape r0bf16 = ShapeUtil::MakeShape(BF16, {});
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0bf16, "param1"));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0f32, HloOpcode::kSelect, param0, param1, param1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

// Test that select(not(pred), a, b) is simplified to select(pred, b, a)
TEST_F(AlgebraicSimplifierTest, SelectWithNotPred) {
  Shape pred_ty = ShapeUtil::MakeShape(PRED, {});
  Shape r0s32 = ShapeUtil::MakeShape(S32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, pred_ty, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0s32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r0s32, "param2"));
  HloInstruction* pred_instr = builder.AddInstruction(
      HloInstruction::CreateUnary(pred_ty, HloOpcode::kNot, param0));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0s32, HloOpcode::kSelect, pred_instr, param1, param2));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  const auto& operands = computation->root_instruction()->operands();
  EXPECT_EQ(operands[0], param0);
  EXPECT_EQ(operands[1], param2);
  EXPECT_EQ(operands[2], param1);
}

// Test that select(a, true, false) is simplified to a
TEST_F(AlgebraicSimplifierTest, SelectPredPred) {
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0pred, HloOpcode::kSelect, param0, one, zero));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_EQ(computation->root_instruction(), param0);
}

// Test that select(a, false, true) is simplified to not(a)
TEST_F(AlgebraicSimplifierTest, SelectPredPred2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateTernary(
      r0pred, HloOpcode::kSelect, param0, zero, one));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Not(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, SelectPredPredScalarCondition) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p = pred[] parameter(0)
  on_true = pred[2,3] constant({{true, true, true}, {true, true, true}})
  on_false = pred[2,3] constant({{false, false, false}, {false, false, false}})
  ROOT select = pred[2,3] select(p, on_true, on_false)
})"));
  const Shape result_shape =
      module->entry_computation()->root_instruction()->shape();

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunHloPass(AlgebraicSimplifier(default_options_), module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Broadcast(m::Parameter(0)).WithShapeEqualTo(&result_shape)));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());
}

TEST_F(AlgebraicSimplifierTest, SelectPredPredScalarConditionInverted) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p = pred[] parameter(0)
  on_true = pred[2,3] constant({{false, false, false}, {false, false, false}})
  on_false = pred[2,3] constant({{true, true, true}, {true, true, true}})
  ROOT select = pred[2,3] select(p, on_true, on_false)
})"));
  const Shape result_shape =
      module->entry_computation()->root_instruction()->shape();

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunHloPass(AlgebraicSimplifier(default_options_), module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Not(m::Parameter(0)))
                             .WithShapeEqualTo(&result_shape)));
  EXPECT_THAT(verifier().Run(module.get()), absl_testing::IsOk());
}

// select(compare(a, b, GT/GE), a, b) => or(a, b),   a,b ∈ PRED
TEST_F(AlgebraicSimplifierTest, SelectGtCompare) {
  for (const auto cmp_dir : {"GT", "GE"}) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = pred[8]{0} parameter(0)
        p1 = pred[8]{0} parameter(1)
        compare = pred[8]{0} compare(p0, p1), direction=%s
        ROOT select = pred[8]{0} select(compare, p0, p1)
      }
    )",
                                            cmp_dir);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
    EXPECT_THAT(m->entry_computation()->root_instruction(),
                GmockMatch(m::Or(m::Parameter(0), m::Parameter(1))));
  }
}

// select(compare(a, b, LT/LE), a, b) => and(a, b),   a,b ∈ PRED
TEST_F(AlgebraicSimplifierTest, SelectLtCompare) {
  for (const auto cmp_dir : {"LT", "LE"}) {
    const auto kModuleStr = absl::StrFormat(R"(
      HloModule m
      test {
        p0 = pred[8]{0} parameter(0)
        p1 = pred[8]{0} parameter(1)
        compare = pred[8]{0} compare(p0, p1), direction=%s
        ROOT select = pred[8]{0} select(compare, p0, p1)
      }
    )",
                                            cmp_dir);
    TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
    ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
    EXPECT_THAT(m->entry_computation()->root_instruction(),
                GmockMatch(m::And(m::Parameter(0), m::Parameter(1))));
  }
}

// select(compare(a, b, EQ), a, b) => b,   a,b ∈ PRED
TEST_F(AlgebraicSimplifierTest, SelectEqCompare) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[8]{0} parameter(0)
      p1 = pred[8]{0} parameter(1)
      compare = pred[8]{0} compare(p0, p1), direction=EQ
      ROOT select = pred[8]{0} select(compare, p0, p1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

// select(compare(a, b, NE), a, b) => a,   a,b ∈ PRED
TEST_F(AlgebraicSimplifierTest, SelectNeCompare) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[8]{0} parameter(0)
      p1 = pred[8]{0} parameter(1)
      compare = pred[8]{0} compare(p0, p1), direction=NE
      ROOT select = pred[8]{0} select(compare, p0, p1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

// select(compare(a, b, NE), b, a) ≠> a - wrong operands order
TEST_F(AlgebraicSimplifierTest, SelectNeCompare_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[8]{0} parameter(0)
      p1 = pred[8]{0} parameter(1)
      compare = pred[8]{0} compare(p0, p1), direction=NE
      ROOT select = pred[8]{0} select(compare, p1, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// Test that select(pred, xs, dynamic_update_slice(xs, x, i)) is simplified
// to dynamic_update_slice(xs, select(pred, dynamic_slice(xs, i), x), i)
TEST_F(AlgebraicSimplifierTest, SelectDUSWithShapedPred) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = pred[8] parameter(0)
      xs = f32[8] parameter(1)
      x = f32[2] parameter(2)
      i = u32[] parameter(3)
      dus = f32[8] dynamic-update-slice(xs, x, i)
      ROOT out = f32[8] select(p, dus, xs)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice(
                  m::Parameter(1),
                  m::Select(m::DynamicSlice(m::Parameter(0), m::Parameter(3)),
                            m::Parameter(2),
                            m::DynamicSlice(m::Parameter(1), m::Parameter(3))),
                  m::Parameter(3))));
}

TEST_F(AlgebraicSimplifierTest, ReverseSelectDUSWithShapedPred) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = pred[8] parameter(0)
      xs = f32[8] parameter(1)
      x = f32[2] parameter(2)
      i = u32[] parameter(3)
      dus = f32[8] dynamic-update-slice(xs, x, i)
      ROOT out = f32[8] select(p, xs, dus)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice(
                  m::Parameter(1),
                  m::Select(m::DynamicSlice(m::Parameter(0), m::Parameter(3)),
                            m::DynamicSlice(m::Parameter(1), m::Parameter(3)),
                            m::Parameter(2)),
                  m::Parameter(3))));
}

TEST_F(AlgebraicSimplifierTest, SelectDUSNotTriggering) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = pred[8] parameter(0)
      xs = f32[8] parameter(1)
      x = f32[2] parameter(2)
      i = u32[] parameter(3)
      ys = f32[8] parameter(4)
      dus = f32[8] dynamic-update-slice(xs, x, i)
      ROOT out = f32[8] select(p, dus, ys)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Select(
                  m::Parameter(0),
                  m::DynamicUpdateSlice(m::Parameter(1), m::Parameter(2),
                                        m::Parameter(3)),
                  m::Parameter(4))));
}

// Test that Reduce(Reduce(A)) -> Reduce(A)
TEST_F(AlgebraicSimplifierTest, TwoReducesToOne) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  // Create add computation.
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }
  Shape r4f32 = ShapeUtil::MakeShape(F32, {4, 5, 6, 7});
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r4f32, "param"));
  std::vector<int64_t> dims0({0});
  Shape r3f32 = ShapeUtil::MakeShape(F32, {5, 6, 7});
  HloInstruction* reduce0 = builder.AddInstruction(
      HloInstruction::CreateReduce(r3f32, param, zero, dims0, add_computation));
  std::vector<int64_t> dims1({1, 2});
  Shape r1f32 = ShapeUtil::MakeShape(F32, {5});
  builder.AddInstruction(HloInstruction::CreateReduce(r1f32, reduce0, zero,
                                                      dims1, add_computation));
  m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Reduce(m::Parameter(0), m::Op().Is(zero))));
  EXPECT_EQ(root->dimensions(), std::vector<int64_t>({0, 2, 3}));
}

TEST_F(AlgebraicSimplifierTest, ReduceOfMergeNoncontractingDims) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
      p = f32[3,5,7] parameter(0)
      reshape = f32[15,7] reshape(p)
      ROOT reduce = f32[15] reduce(reshape, f32[] constant(0)), dimensions={1}, to_apply=add_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_unconditionally_simplify_reduce_of_transpose_or_reshape(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(m::Reduce()
                                .WithShape(F32, {3, 5})
                                .WithPredicate([](const HloInstruction* instr) {
                                  return instr->dimensions() ==
                                         std::vector<int64_t>({2});
                                }))
                     .WithShape(F32, {15})));
}

TEST_F(AlgebraicSimplifierTest, ReduceOfSplitNoncontractingDims) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
      p = f32[3,35] parameter(0)
      reshape = f32[3,5,7] reshape(p)
      ROOT reduce = f32[5,7] reduce(reshape, f32[] constant(0)), dimensions={0}, to_apply=add_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_unconditionally_simplify_reduce_of_transpose_or_reshape(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(m::Reduce().WithShape(F32, {35}).WithPredicate(
                                [](const HloInstruction* instr) {
                                  return instr->dimensions() ==
                                         std::vector<int64_t>({0});
                                }))
                     .WithShape(F32, {5, 7})));
}

TEST_F(AlgebraicSimplifierTest,
       ReduceOfReshapeOfContractingAndNoncontractingDims) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
      ROOT reduce = f32[8] reduce(
        f32[8,4] reshape(f32[32] parameter(0)), f32[] constant(0)),
        dimensions={1}, to_apply=add_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_unconditionally_simplify_reduce_of_transpose_or_reshape(true);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, ReduceOfNegate) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
      p = f32[15,7] parameter(0)
      n = negate(p)
      ROOT reduce = f32[15] reduce(n, f32[] constant(0)), dimensions={1}, to_apply=add_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_unconditionally_simplify_reduce_of_transpose_or_reshape(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Negate(m::Reduce(m::Parameter(0), m::ConstantScalar(0)))));
}

TEST_F(AlgebraicSimplifierTest, ReduceOfNegateDerivesShardingFromReduce) {
  static constexpr absl::string_view kHlo = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    ENTRY test {
      p = f32[4,8,6] parameter(0), sharding={devices=[2,1,1]<=[2]}
      n = negate(p)$N
      ROOT r = f32[4,8] reduce(n, f32[] constant(0)), dimensions={2}, to_apply=add_f32$R
    })";
  static constexpr absl::string_view kExpected[] = {"{devices=[2,1]<=[2]}",
                                                    "{replicated}", ""};
  for (absl::string_view expected : kExpected) {
    // Shard negate only when reduce is unsharded to cover both dropping
    // reduce's sharding and copying negate's sharding.
    const absl::string_view negate_attr =
        expected.empty() ? ", sharding={devices=[2,1,1]<=[2]}" : "";
    const std::string reduce_attr =
        expected.empty() ? "" : absl::StrCat(", sharding=", expected);
    ASSERT_OK_AND_ASSIGN(
        auto m,
        RunAndCheckHloRewrite(kHlo, AlgebraicSimplifier(default_options_),
                              /*expect_change=*/true,
                              {{"$N", negate_attr}, {"$R", reduce_attr}}));
    EXPECT_THAT(
        m->entry_computation()->root_instruction(),
        AllOf(GmockMatch(
                  m::Negate(m::Reduce(m::Parameter(0), m::ConstantScalar(0)))),
              expected.empty() ? op::NoSharding() : op::Sharding(expected)));
  }
}

TEST_F(AlgebraicSimplifierTest, ReduceBroadcastOfScalar) {
  // Test Reduce(Broadcast(x), a, Max)
  constexpr absl::string_view kModuleStrForMax = R"(
    HloModule m
    max_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] maximum(p0, p1)
    }

    ENTRY test {
      p = f32[] parameter(0)
      b = f32[1000,1000] broadcast(p), dimensions={}
      ROOT reduce = f32[] reduce(b, f32[] constant(0)), dimensions={0,1}, to_apply=max_f32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m,
                          ParseAndReturnVerifiedModule(kModuleStrForMax));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MaximumAnyOrder(m::Parameter(0), m::ConstantScalar(0))));

  // Test Reduce(Broadcast(x), a, And)
  constexpr absl::string_view kModuleStrForAnd = R"(
    HloModule m
    and_u4 {
      p0 = u4[] parameter(0)
      p1 = u4[] parameter(1)
      ROOT r = u4[] and(p0, p1)
    }

    ENTRY test {
      p = u4[] parameter(0)
      b = u4[1000,1000] broadcast(p), dimensions={}
      ROOT reduce = u4[] reduce(b, u4[] constant(0)), dimensions={0,1}, to_apply=and_u4
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(m, ParseAndReturnVerifiedModule(kModuleStrForAnd));
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::AndAnyOrder(m::Parameter(0), m::ConstantScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, ReduceArgMaxBroadcastOfScalarConstant) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    argmax_apply (p0: bf16[], p1: s32[], p2: bf16[], p3: s32[]) -> (bf16[], s32[]) {
      c_false = pred[] constant(false)
      p0 = bf16[] parameter(0)
      p2 = bf16[] parameter(2)
      gt = pred[] compare(p0, p2), direction=GT
      ne = pred[] compare(p0, p0), direction=NE
      or1 = pred[] or(gt, ne)
      sel1 = bf16[] select(or1, p0, p2)
      eq = pred[] compare(p0, p2), direction=EQ
      p1 = s32[] parameter(1)
      p3 = s32[] parameter(3)
      lt = pred[] compare(p1, p3), direction=LT
      and = pred[] and(eq, lt)
      or2 = pred[] or(or1, and)
      sel2 = s32[] select(or2, p1, p3)
      ROOT tuple = (bf16[], s32[]) tuple(sel1, sel2)
    }

    ENTRY test {
      c = bf16[] constant(42)
      b = bf16[10,10] broadcast(c), dimensions={}
      i = s32[10,10] iota(), iota_dimension=1
      c_inf = bf16[] constant(-inf)
      c_zero = s32[] constant(0)
      ROOT reduce = (bf16[10], s32[10]) reduce(b, i, c_inf, c_zero), dimensions={1}, to_apply=argmax_apply
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kTuple);
  EXPECT_THAT(root->operand(0),
              GmockMatch(m::Broadcast(m::ConstantScalar(42.0))));
  EXPECT_THAT(root->operand(1), GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, ReduceArgMinBroadcastOfScalarConstant) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    argmin_apply (p0: bf16[], p1: s32[], p2: bf16[], p3: s32[]) -> (bf16[], s32[]) {
      c_false = pred[] constant(false)
      p0 = bf16[] parameter(0)
      p2 = bf16[] parameter(2)
      lt = pred[] compare(p0, p2), direction=LT
      ne = pred[] compare(p0, p0), direction=NE
      or1 = pred[] or(lt, ne)
      sel1 = bf16[] select(or1, p0, p2)
      eq = pred[] compare(p0, p2), direction=EQ
      p1 = s32[] parameter(1)
      p3 = s32[] parameter(3)
      lt_idx = pred[] compare(p1, p3), direction=LT
      and = pred[] and(eq, lt_idx)
      or2 = pred[] or(or1, and)
      sel2 = s32[] select(or2, p1, p3)
      ROOT tuple = (bf16[], s32[]) tuple(sel1, sel2)
    }

    ENTRY test {
      c = bf16[] constant(42)
      b = bf16[10,10] broadcast(c), dimensions={}
      i = s32[10,10] iota(), iota_dimension=1
      c_inf = bf16[] constant(inf)
      c_zero = s32[] constant(0)
      ROOT reduce = (bf16[10], s32[10]) reduce(b, i, c_inf, c_zero), dimensions={1}, to_apply=argmin_apply
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kTuple);
  EXPECT_THAT(root->operand(0),
              GmockMatch(m::Broadcast(m::ConstantScalar(42.0))));
  EXPECT_THAT(root->operand(1), GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, ReduceWindowCumSumBroadcastOfConstant) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[] constant(1.0)
      b = f32[10,10] broadcast(c), dimensions={}
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10,10] reduce-window(b, c_zero), window={size=1x10 pad=0_0x9_0}, to_apply=add_f32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithBitcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[] constant(1.0)
      b = f32[10,10] broadcast(c), dimensions={}
      bitcast = f32[10,10] bitcast(b)
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10,10] reduce-window(bitcast, c_zero), window={size=1x10 pad=0_0x9_0}, to_apply=add_f32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithMultipleReshapes) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[] constant(1.0)
      b = f32[10,10] broadcast(c), dimensions={}
      reshape1 = f32[100] reshape(b)
      reshape2 = f32[10,10] reshape(reshape1)
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10,10] reduce-window(reshape2, c_zero), window={size=1x10 pad=0_0x9_0}, to_apply=add_f32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstant_Size1DimPadding) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[] constant(1.0)
      b = f32[10,10] broadcast(c), dimensions={}
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[12,10] reduce-window(b, c_zero), window={size=1x10 pad=1_1x9_0}, to_apply=add_f32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kReduceWindow);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithConvertAndReshape) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_bf16 {
      p0 = bf16[] parameter(0)
      p1 = bf16[] parameter(1)
      ROOT a = bf16[] add(p0, p1)
    }

    ENTRY test {
      c = f32[] constant(1.0)
      b = f32[10,10] broadcast(c), dimensions={}
      reshape = f32[100] reshape(b)
      convert = bf16[100] convert(reshape)
      c_zero = bf16[] constant(0.0)
      ROOT rw = bf16[100] reduce-window(convert, c_zero), window={size=100 pad=99_0}, to_apply=add_bf16
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithSlice) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_bf16 {
      p0 = bf16[] parameter(0)
      p1 = bf16[] parameter(1)
      ROOT a = bf16[] add(p0, p1)
    }

    ENTRY test {
      c = bf16[] constant(1.0)
      b = bf16[20,20] broadcast(c), dimensions={}
      slice = bf16[10,10] slice(b), slice={[5:15], [5:15]}
      reshape = bf16[100] reshape(slice)
      c_zero = bf16[] constant(0.0)
      ROOT rw = bf16[100] reduce-window(reshape, c_zero), window={size=100 pad=99_0}, to_apply=add_bf16
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithComplexScalarChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_s32 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT a = s32[] add(p0, p1)
    }

    ENTRY test {
      c = pred[] constant(true)
      b1 = pred[] broadcast(c), dimensions={}
      conv = s32[] convert(b1)
      b2 = s32[100] broadcast(conv), dimensions={}
      c_zero = s32[] constant(0)
      ROOT rw = s32[100] reduce-window(b2, c_zero), window={size=100 pad=99_0}, to_apply=add_s32
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithReshapeToScalar) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[1] constant({1.0})
      c_scalar = f32[] reshape(c)
      b = f32[10,10] broadcast(c_scalar), dimensions={}
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10,10] reduce-window(b, c_zero), window={size=1x10 pad=0_0x9_0}, to_apply=add_f32
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_OK(AlgebraicSimplifier(options).Run(m.get()));

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithNarrowingAndNonScalarConvert) {
  constexpr absl::string_view kNarrowingModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = f32[1] constant({1.5})
      c_scalar = f32[] reshape(c)
      c_s32 = s32[] convert(c_scalar)
      c_f32 = f32[] convert(c_s32)
      b = f32[10] broadcast(c_f32), dimensions={}
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10] reduce-window(b, c_zero), window={size=10 pad=9_0}, to_apply=add_f32
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m1,
                       ParseAndReturnVerifiedModule(kNarrowingModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m1.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m1->entry_computation()->root_instruction(),
      GmockMatch(m::Multiply(m::Broadcast(m::ConstantScalar(1.0f)), m::Op())));

  constexpr absl::string_view kNonScalarConvertModuleStr = R"(
    HloModule m
    add_bf16 {
      p0 = bf16[] parameter(0)
      p1 = bf16[] parameter(1)
      ROOT a = bf16[] add(p0, p1)
    }

    ENTRY test {
      c = f32[1] constant({1.0})
      c_scalar = f32[] reshape(c)
      conv = bf16[] convert(c_scalar)
      b = bf16[10] broadcast(conv), dimensions={}
      c_zero = bf16[] constant(0.0)
      ROOT rw = bf16[10] reduce-window(b, c_zero), window={size=10 pad=9_0}, to_apply=add_bf16
    }
  )";

  ASSERT_OK_AND_ASSIGN(
      auto m2, ParseAndReturnVerifiedModule(kNonScalarConvertModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m2.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m2->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Broadcast(m::Constant()), m::Op())));
}

// A bitcast that changes the element type reinterprets bits and may change the
// element count, so the cumsum rewrite must not look through it.
TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantWithElementTypeChangingBitcast) {
  constexpr absl::string_view kBitcastBelowBroadcastModuleStr = R"(
    HloModule m
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }

    ENTRY test {
      c = s32[] constant(1065353216)
      c_f32 = f32[] bitcast(c)
      b = f32[10] broadcast(c_f32), dimensions={}
      c_zero = f32[] constant(0.0)
      ROOT rw = f32[10] reduce-window(b, c_zero), window={size=10 pad=9_0}, to_apply=add_f32
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      auto m1, ParseAndReturnVerifiedModule(kBitcastBelowBroadcastModuleStr));
  ASSERT_OK(AlgebraicSimplifier(default_options_).Run(m1.get()));
  EXPECT_THAT(m1->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow()));

  constexpr absl::string_view kBitcastAboveBroadcastModuleStr = R"(
    HloModule m
    add_s16 {
      p0 = s16[] parameter(0)
      p1 = s16[] parameter(1)
      ROOT a = s16[] add(p0, p1)
    }

    ENTRY test {
      c = s32[] constant(1)
      b = s32[20] broadcast(c), dimensions={}
      b_s16 = s16[40] bitcast(b)
      c_zero = s16[] constant(0)
      ROOT rw = s16[40] reduce-window(b_s16, c_zero), window={size=40 pad=39_0}, to_apply=add_s16
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      auto m2, ParseAndReturnVerifiedModule(kBitcastAboveBroadcastModuleStr));
  ASSERT_OK(AlgebraicSimplifier(default_options_).Run(m2.get()));
  EXPECT_THAT(m2->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow()));
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantLargeReductionDimUsesS64Iota) {
  constexpr absl::string_view kModuleTemplate = R"(
    HloModule m
    add_fn {
      p0 = %s[] parameter(0)
      p1 = %s[] parameter(1)
      ROOT a = %s[] add(p0, p1)
    }

    ENTRY test {
      c = %s[] constant(%s)
      b = %s[2147483648] broadcast(c), dimensions={}
      c_zero = %s[] constant(%s)
      ROOT rw = %s[2147483648] reduce-window(b, c_zero),
        window={size=2147483648 pad=2147483647_0}, to_apply=add_fn
    }
  )";

  struct TestCase {
    absl::string_view type;
    absl::string_view value;
    absl::string_view zero;
  };
  const TestCase kCases[] = {
      {"f32", "1.0", "0.0"}, {"f64", "1.0", "0.0"}, {"bf16", "1.0", "0.0"},
      {"u32", "1", "0"},     {"u64", "1", "0"},     {"s32", "1", "0"},
  };

  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.type);
    std::string hlo =
        absl::StrFormat(kModuleTemplate, tc.type, tc.type, tc.type, tc.type,
                        tc.value, tc.type, tc.type, tc.zero, tc.type);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> m,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(
        m->entry_computation()->root_instruction(),
        GmockMatch(m::Multiply(
            m::Broadcast(m::Constant()),
            m::Convert(
                m::Add(m::Iota().WithShape(m::Shape().WithElementType(S64)),
                       m::Broadcast(m::ConstantScalar(1)))
                    .WithShape(m::Shape().WithElementType(S64))))));
  }
}

TEST_F(AlgebraicSimplifierTest,
       ReduceWindowCumSumBroadcastOfConstantMaxS32ReductionDimStaysS32Iota) {
  // Keep S32 iota when the reduction dimension fits in S32, including at
  // INT32_MAX and when a non-reduction dimension exceeds INT32_MAX.
  constexpr absl::string_view kModules[] = {
      R"(
        HloModule m
        add_f32 {
          p0 = f32[] parameter(0)
          p1 = f32[] parameter(1)
          ROOT a = f32[] add(p0, p1)
        }

        ENTRY test {
          c = f32[] constant(1.0)
          b = f32[2147483647] broadcast(c), dimensions={}
          c_zero = f32[] constant(0.0)
          ROOT rw = f32[2147483647] reduce-window(b, c_zero),
            window={size=2147483647 pad=2147483646_0}, to_apply=add_f32
        }
      )",
      R"(
        HloModule m
        add_f32 {
          p0 = f32[] parameter(0)
          p1 = f32[] parameter(1)
          ROOT a = f32[] add(p0, p1)
        }

        ENTRY test {
          c = f32[] constant(1.0)
          b = f32[2147483648,10] broadcast(c), dimensions={}
          c_zero = f32[] constant(0.0)
          ROOT rw = f32[2147483648,10] reduce-window(b, c_zero),
            window={size=1x10 pad=0_0x9_0}, to_apply=add_f32
        }
      )",
  };

  for (absl::string_view hlo : kModules) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> m,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(
        m->entry_computation()->root_instruction(),
        GmockMatch(m::Multiply(
            m::Broadcast(m::Constant()),
            m::Convert(
                m::Add(m::Iota().WithShape(m::Shape().WithElementType(S32)),
                       m::Broadcast(m::ConstantScalar(1)))
                    .WithShape(m::Shape().WithElementType(S32))))));
  }
}

// Test that Const + A is canonicalized to A + Const.
TEST_F(AlgebraicSimplifierTest, AddConstOnLHS) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(42.0f)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, constant, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Parameter(0), m::Constant())));
}

// Test that [(A + C1) + C2] => [A + (C1 + C2)] for constants C1 and C2.
TEST_F(AlgebraicSimplifierTest, AddReassociateMergeConstants) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(42.0f)));
  HloInstruction* constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(3.14159f)));

  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, param0, constant1));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, add1, constant2));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(
                        m::Op().Is(param0),
                        m::Add(m::Op().Is(constant1), m::Op().Is(constant2)))));
}

TEST_F(AlgebraicSimplifierTest, AddReassociateMergeConstantsComplex) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = c64[] parameter(0)
      c0 = c64[] constant((1.0, 2.0))
      c1 = c64[] constant((3.0, 4.0))
      add0 = c64[] add(p0, c0)
      ROOT add1 = c64[] add(add0, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Parameter(0),
                                m::Add(m::Constant(), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, AddReassociateMergeConstantsInt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[] parameter(0)
      c0 = s32[] constant(42)
      c1 = s32[] constant(3)
      add0 = s32[] add(p0, c0)
      ROOT add1 = s32[] add(add0, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Add(m::Parameter(0),
                        m::Add(m::ConstantScalar(42), m::ConstantScalar(3)))));
}

TEST_F(AlgebraicSimplifierTest, AddReassociateMergeBroadcastedConstants) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(1.0)
      c1 = f32[] constant(2.0)
      b0 = f32[4] broadcast(c0), dimensions={}
      b1 = f32[4] broadcast(c1), dimensions={}
      add0 = f32[4] add(p0, b0)
      ROOT add1 = f32[4] add(add0, b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Parameter(0),
                                m::Broadcast(m::Add(m::ConstantScalar(1.0),
                                                    m::ConstantScalar(2.0))))));
}

TEST_F(AlgebraicSimplifierTest, AddReassociateMergeBroadcastedConstantsInt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[4] parameter(0)
      c0 = s32[] constant(1)
      c1 = s32[] constant(2)
      b0 = s32[4] broadcast(c0), dimensions={}
      b1 = s32[4] broadcast(c1), dimensions={}
      add0 = s32[4] add(p0, b0)
      ROOT add1 = s32[4] add(add0, b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Parameter(0),
                                m::Broadcast(m::Add(m::ConstantScalar(1),
                                                    m::ConstantScalar(2))))));
}

TEST_F(AlgebraicSimplifierTest, ReplaceSubtractOfEqualOperandsWithZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      ROOT sub = f32[] subtract(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ConstantScalar(0.0)));
}

TEST_F(AlgebraicSimplifierTest,
       ReplaceSubtractOfEqualOperandsWithBroadcastZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[512,20] parameter(0)
      ROOT sub = f32[512,20] subtract(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast()));
}

TEST_F(AlgebraicSimplifierTest, SubAddReassociateMergeConstants) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      c0 = f32[] constant(1.0)
      c1 = f32[] constant(2.0)
      sub = f32[] subtract(c0, p0)
      ROOT add = f32[] add(sub, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Subtract(
                  m::Add(m::ConstantScalar(1.0), m::ConstantScalar(2.0)),
                  m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, ExpOfZero) {
  const char* m = R"(
  HloModule m
    ENTRY main{
      %constant = bf16[] constant(0)
      %broadcast = bf16[6,512]{1,0} broadcast(bf16[] %constant), dimensions={}
      ROOT exponential.11278 = bf16[6,512] exponential(%broadcast)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(m));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(1.0))));
}

TEST_F(AlgebraicSimplifierTest, SubAddReassociateMergeBroadcastedConstants) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(1.0)
      c1 = f32[] constant(2.0)
      b0 = f32[4] broadcast(c0), dimensions={}
      b1 = f32[4] broadcast(c1), dimensions={}
      sub = f32[4] subtract(b0, p0)
      ROOT add = f32[4] add(sub, b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Subtract(
          m::Broadcast(m::Add(m::ConstantScalar(1.0), m::ConstantScalar(2.0))),
          m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, AddBroadcastZeroR0Operand) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {3, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  HloInstruction* bcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(r2f32, zero, {0, 1}));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, bcast, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

TEST_F(AlgebraicSimplifierTest, InlineTrivialMap) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  // Create add computation.
  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }
  Shape r2f32 = ShapeUtil::MakeShape(F32, {32, 1});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  builder.AddInstruction(HloInstruction::CreateMap(
      r2f32,
      {param0, builder.AddInstruction(
                   HloInstruction::CreateBroadcast(r2f32, zero, {}))},
      add_computation));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMap);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Parameter(0),
                                      m::Broadcast(m::Op().Is(zero)))));
}

TEST_F(AlgebraicSimplifierTest, KeepNontrivialMap) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    fusion {
      x = f32[] parameter(0)
      c = f32[] constant(42)
      m = f32[] multiply(x, x)
      ROOT a = f32[] add(m, c)
    }

    map {
      x = f32[] parameter(0)
      ROOT f = f32[] fusion(x), kind=kLoop, calls=fusion
    }

    ENTRY test {
      p = f32[2,2] parameter(0)
      ROOT map = f32[2,2] map(p), dimensions={0,1}, to_apply=map
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, AddBroadcastZeroR1Operand) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {3, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({0, 0, 0})));
  HloInstruction* bcast =
      builder.AddInstruction(HloInstruction::CreateBroadcast(r2f32, zero, {1}));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, bcast, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

TEST_F(AlgebraicSimplifierTest, ConstantToBroadcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({3.14f, 3.14f, 3.14f})));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
  EXPECT_EQ(3.14f, root->operand(0)->literal().GetFirstElement<float>());
}

TEST_F(AlgebraicSimplifierTest, ConstantNotToBroadcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({3.14, 3.14, 4})));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
}

TEST_F(AlgebraicSimplifierTest, IotaToBroadcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({0.0f, 1.0f, 2.0f})));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Iota()));
}

// Test that A - 0 is simplified to A
TEST_F(AlgebraicSimplifierTest, SubZero) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kSubtract, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSubtract);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that A - Const is canonicalized to A + (-Const).
TEST_F(AlgebraicSimplifierTest, SubConstCanonicalization) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  builder.AddInstruction(HloInstruction::CreateBinary(
      r0f32, HloOpcode::kSubtract, param0, constant));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSubtract);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Parameter(0),
                                      m::Negate(m::Op().Is(constant)))));
}

// Test that A - Broadcast(Const) is canonicalized to A + Broadcast(-Const).
TEST_F(AlgebraicSimplifierTest, SubBroadcastConstCanonicalization) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c = f32[] constant(0.125)
      b = f32[4] broadcast(c), dimensions={}
      ROOT sub = f32[4] subtract(p0, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Add(m::Parameter(0),
                        m::Broadcast(m::Negate(m::ConstantScalar(0.125))))));
}

// Test that A - A is simplified to 0.
TEST_F(AlgebraicSimplifierTest, SubSame) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[2] parameter(0)
      ROOT sub = s32[2] subtract(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

// Test that Broadcast(x) where x has degenerate dimensions first removes the
// degenerate dimensions.
TEST_F(AlgebraicSimplifierTest, DegenerateDimsInOperandRemovedFromBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      c = f32[1,4] parameter(0)
      ROOT b = f32[5,1,4,3] broadcast(c), dimensions={1,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

// Test to catch a crash where we were overshooting the reshaped_dimensions
// vector.
TEST_F(AlgebraicSimplifierTest, ArrayOvershootTest) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param0 = f32[18,18,2,1,1,128]{1,0,5,2,4,3} parameter(0)
      cpy1 = f32[18,18,2,1,1,128]{5,2,1,0,4,3} copy(f32[18,18,2,1,1,128]{1,0,5,2,4,3} param0)
      bitcast = f32[648,128,1,1]{3,2,1,0} bitcast(cpy1)
      ROOT cpy2 = f32[648,128,1,1]{3,2,0,1} copy(f32[648,128,1,1]{3,2,1,0} bitcast)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  // Assert false because algebraic simplifier - at the time of adding this
  // test - does not change anything. Motivation of the test to make sure it
  // does not crash the compiler.
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

// Test that (A/B)/C is simplified to A/(B*C).
TEST_F(AlgebraicSimplifierTest, LhsDivOfDiv) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r0f32, "param2"));
  HloInstruction* div = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, param0, param1));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, div, param2));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Divide(m::Divide(m::Parameter(0), m::Parameter(1)),
                                   m::Parameter(2))));

  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(0),
                           m::Multiply(m::Parameter(1), m::Parameter(2)))));
}

// Test that A/(B/C) is simplified to (A*C)/B.
TEST_F(AlgebraicSimplifierTest, RhsDivOfDiv) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r0f32, "param2"));
  HloInstruction* div = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, param1, param2));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, param0, div));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(0),
                           m::Divide(m::Parameter(1), m::Parameter(2)))));

  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Multiply(m::Parameter(0), m::Parameter(2)),
                           m::Parameter(1))));
}

// Test that (A/B)/(C/D) is simplified to (A*D)/(B*C).
TEST_F(AlgebraicSimplifierTest, DivOfDivAndDiv) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {42, 123});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r2f32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r2f32, "param2"));
  HloInstruction* param3 = builder.AddInstruction(
      HloInstruction::CreateParameter(3, r2f32, "param3"));
  HloInstruction* div0 = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kDivide, param0, param1));
  HloInstruction* div1 = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kDivide, param2, param3));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kDivide, div0, div1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Divide(m::Parameter(0), m::Parameter(1)),
                           m::Divide(m::Parameter(2), m::Parameter(3)))));

  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Multiply(m::Parameter(0), m::Parameter(3)),
                           m::Multiply(m::Parameter(1), m::Parameter(2)))));
}

// Test that A/exp(B) is simplified only with fast-math.
TEST_F(AlgebraicSimplifierTest, DivOfExp) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* exp = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param1));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, param0, exp));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Divide(m::Parameter(0), m::Exp(m::Parameter(1)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Divide(m::Parameter(0), m::Exp(m::Parameter(1)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier fast_math_simplifier(options);
  ASSERT_TRUE(fast_math_simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0),
                                     m::Exp(m::Negate(m::Parameter(1))))));
}

// Test that A/pow(B,C) is simplified to A*pow(B,-C) only with fast math.
TEST_F(AlgebraicSimplifierTest, DivOfPower) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY test {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      c = f32[] parameter(2)
      p = f32[] power(b, c)
      ROOT d = f32[] divide(a, p)
    }
  )hlo"));

  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(default_options_), m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(0),
                           m::Power(m::Parameter(1), m::Parameter(2)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(options), m.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(
                  m::Parameter(0),
                  m::Power(m::Parameter(1), m::Negate(m::Parameter(2))))));
}

// Test that an integer A/pow(B,C) is kept: pow(B,-C) is not a reciprocal for
// integers. The parameter is whether fast math is enabled.
class IntegerDivOfPowerTest : public AlgebraicSimplifierTest,
                              public ::testing::WithParamInterface<bool> {};

TEST_P(IntegerDivOfPowerTest, IsKept) {
  const char* kModuleStr = R"hlo(
    HloModule m
    test {
      a = s32[] parameter(0)
      b = s32[] parameter(1)
      c = s32[] parameter(2)
      p = s32[] power(b, c)
      ROOT d = s32[] divide(a, p)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(GetParam());
  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(options), m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(0),
                           m::Power(m::Parameter(1), m::Parameter(2)))));
}

INSTANTIATE_TEST_SUITE_P(All, IntegerDivOfPowerTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "FastMath" : "NoFastMath";
                         });

// Test that broadcasting is done on the right step when simplifying A/pow(B,C)
// to A*pow(B,-C).
TEST_F(AlgebraicSimplifierTest, DivOfBroadcastingPower) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY test {
      a = f32[7] parameter(0)
      b = f32[7] parameter(1)
      c = f32[7] parameter(2)
      p = f32[7] power(b, c)
      ROOT d = f32[7] divide(a, p)
    }
  )hlo"));

  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(default_options_), m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(0),
                           m::Power(m::Parameter(1), m::Parameter(2)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(options), m.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(
                  m::Parameter(0),
                  m::Power(m::Parameter(1), m::Negate(m::Parameter(2))))));
}

// A / Const => A * InvertedConst
TEST_F(AlgebraicSimplifierTest, DivideByConstant) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {3});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* constant =
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR1<float>({1.f, 2.f, 3.f})));
  builder.AddInstruction(HloInstruction::CreateBinary(r1f32, HloOpcode::kDivide,
                                                      param0, constant));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Constant())));
}

// A / Broadcast(Const) => A * Broadcast(InvertedConst)
TEST_F(AlgebraicSimplifierTest, DivideByBroadcastedConstant) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = f32[4] parameter(0)
      c = f32[] constant(256.0)
      b = f32[4] broadcast(c), dimensions={}
      ROOT d = f32[4] divide(p, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());

  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(
                  m::Parameter(0),
                  m::Broadcast(m::Op().IsConstantScalar(1.0f / 256.0f)))));
}

// pow(pow(A, X), Y) => pow(A, X*Y)
TEST_F(AlgebraicSimplifierTest, PowerOfPower) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {7});
  HloComputation::Builder builder(TestName());
  HloInstruction* base = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r1f32, "param1"));
  HloInstruction* exp2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r1f32, "param2"));
  HloInstruction* inner_power = builder.AddInstruction(
      HloInstruction::CreateBinary(r1f32, HloOpcode::kPower, base, exp1));
  builder.AddInstruction(HloInstruction::CreateBinary(r1f32, HloOpcode::kPower,
                                                      inner_power, exp2));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

// Don't simplify pow(pow(A, X), Y) => pow(A, X*Y) if X and Y are complex
// numbers.
TEST_F(AlgebraicSimplifierTest, PowerOfPowerComplex) {
  auto m = CreateNewVerifiedModule();
  Shape r1c64 = ShapeUtil::MakeShape(C64, {7});
  HloComputation::Builder builder(TestName());
  HloInstruction* base = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1c64, "param0"));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r1c64, "param1"));
  HloInstruction* exp2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r1c64, "param2"));
  HloInstruction* inner_power = builder.AddInstruction(
      HloInstruction::CreateBinary(r1c64, HloOpcode::kPower, base, exp1));
  builder.AddInstruction(HloInstruction::CreateBinary(r1c64, HloOpcode::kPower,
                                                      inner_power, exp2));

  m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

// Test that A/1 is simplified to A for a scalar.
TEST_F(AlgebraicSimplifierTest, DivOneScalar) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  HloInstruction* div = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, param0, one));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, div);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that A/1 is simplified to A for an array.
TEST_F(AlgebraicSimplifierTest, DivOneArray) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* one = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 1.0}, {1.0, 1.0}})));
  HloInstruction* div = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kDivide, param0, one));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, div);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that complex(real(c), imag(c)) is simplified to c.
TEST_F(AlgebraicSimplifierTest, ComplexOfRealImagC) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  Shape r2c64 = ShapeUtil::MakeShape(C64, {2, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2c64, "param0"));
  HloInstruction* real = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kReal, param0));
  HloInstruction* imag = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kImag, param0));
  HloInstruction* cplx = builder.AddInstruction(
      HloInstruction::CreateBinary(r2c64, HloOpcode::kComplex, real, imag));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, cplx);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that real(complex(r,i)) is simplified to r.
TEST_F(AlgebraicSimplifierTest, RealOfComplex) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r2f32, "param1"));
  HloInstruction* cplx = builder.AddInstruction(
      HloInstruction::CreateBinary(ShapeUtil::ChangeElementType(r2f32, C64),
                                   HloOpcode::kComplex, param0, param1));
  HloInstruction* real = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kReal, cplx));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, real);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that imag(complex(r,i)) is simplified to i.
TEST_F(AlgebraicSimplifierTest, ImagOfComplex) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r2f32, "param1"));
  HloInstruction* cplx = builder.AddInstruction(
      HloInstruction::CreateBinary(ShapeUtil::ChangeElementType(r2f32, C64),
                                   HloOpcode::kComplex, param0, param1));
  HloInstruction* imag = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kImag, cplx));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, imag);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param1);
}

// Test that get_element(make_tuple({A,B}),1) is simplified to B
TEST_F(AlgebraicSimplifierTest, SelectMakeTuple) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r0f32, "param2"));
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({param0, param1}));
  HloInstruction* get = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(r0f32, tuple, 1));
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, get, param2));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, add);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Parameter(1), m::Parameter(2))));
}

// Test that exp(A)/exp(B) is simplified only with fast-math.
TEST_F(AlgebraicSimplifierTest, ExpDiv) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param1));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, exp0, exp1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Exp(m::Parameter(0)), m::Exp(m::Parameter(1)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Divide(m::Exp(m::Parameter(0)), m::Exp(m::Parameter(1)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier fast_math_simplifier(options);
  ASSERT_TRUE(fast_math_simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Exp(m::Subtract(m::Parameter(0), m::Parameter(1)))));
}

// Test that exp(A)*exp(B) is simplified only with fast-math.
TEST_F(AlgebraicSimplifierTest, ExpMul) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param1));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kMultiply, exp0, exp1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Exp(m::Parameter(0)),
                                     m::Exp(m::Parameter(1)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Exp(m::Parameter(0)),
                                     m::Exp(m::Parameter(1)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier fast_math_simplifier(options);
  ASSERT_TRUE(fast_math_simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Exp(m::Add(m::Parameter(0), m::Parameter(1)))));
}

// Test that pow(exp(A), B) is simplified only with fast-math.
TEST_F(AlgebraicSimplifierTest, PowExp) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, exp0, param1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Exp(m::Parameter(0)), m::Parameter(1))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Exp(m::Parameter(0)), m::Parameter(1))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier fast_math_simplifier(options);
  ASSERT_TRUE(fast_math_simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Exp(m::Multiply(m::Parameter(0), m::Parameter(1)))));
}

// Test that ln(pow(A, B)) is simplified to ln(A)*B
TEST_F(AlgebraicSimplifierTest, LnPow) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* pow = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, param1));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, pow));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Power(m::Parameter(0), m::Parameter(1)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Select(
          m::Eq(m::Parameter(1), m::ConstantScalar(0.0f)),
          m::ConstantScalar(0.0f),
          m::Multiply(m::Log(m::Abs(m::Parameter(0))), m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, LnPowNotFoldedByDefault) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* pow = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, param1));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, pow));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(false));

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Power(m::Parameter(0), m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, LnSqrt) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* sqrt = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kSqrt, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, sqrt));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Sqrt(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Multiply(m::Log(m::Parameter(0)), m::ConstantScalar(0.5))));
}

TEST_F(AlgebraicSimplifierTest, LnRsqrt) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* rsqrt = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kRsqrt, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, rsqrt));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Rsqrt(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Log(m::Parameter(0)),
                                     m::ConstantScalar(-0.5))));
}

TEST_F(AlgebraicSimplifierTest,
       LnSqrtAndLnRsqrtSkipWhenOperandHasResultAccuracy) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      x = f32[4] parameter(0)
      s_hi = f32[4] sqrt(x), result_accuracy={mode=highest}
      l0 = f32[4] log(s_hi)
      r_hi = f32[4] rsqrt(x), result_accuracy={mode=highest}
      l1 = f32[4] log(r_hi)
      s_tol = f32[4] sqrt(x), result_accuracy={tolerance={atol=0,rtol=0.0001,ulps=1}}
      l2 = f32[4] log(s_tol)
      r_tol = f32[4] rsqrt(x), result_accuracy={tolerance={atol=0,rtol=0.0001,ulps=1}}
      l3 = f32[4] log(r_tol)
      ROOT out = (f32[4], f32[4], f32[4], f32[4]) tuple(l0, l1, l2, l3)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest,
       LnSqrtAndLnRsqrtRewritePreservesLogResultAccuracy) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      s = f32[4] sqrt(a), result_accuracy={mode=default}
      l0 = f32[4] log(s), result_accuracy={mode=highest}, frontend_attributes={log_tag="keep"}, metadata={op_name="ln_sqrt"}
      r = f32[4] rsqrt(b)
      l1 = f32[4] log(r), result_accuracy={mode=highest}
      ROOT out = (f32[4], f32[4]) tuple(l0, l1)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* new_log0 = nullptr;
  const HloInstruction* new_log1 = nullptr;
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(
                  m::MultiplyAnyOrder(m::Log(&new_log0, m::Parameter(0)),
                                      m::Broadcast(m::ConstantScalar(0.5))),
                  m::MultiplyAnyOrder(m::Log(&new_log1, m::Parameter(1)),
                                      m::Broadcast(m::ConstantScalar(-0.5))))));
  ASSERT_NE(new_log0, nullptr);
  ASSERT_NE(new_log1, nullptr);
  EXPECT_EQ(new_log0->result_accuracy().mode(), ResultAccuracy::HIGHEST);
  EXPECT_EQ(new_log1->result_accuracy().mode(), ResultAccuracy::HIGHEST);
  EXPECT_EQ(new_log0->get_frontend_attribute("log_tag"), "keep");
  EXPECT_EQ(new_log0->metadata().op_name(), "ln_sqrt");
}

// Test that ln(exp(A)) is simplified to A
TEST_F(AlgebraicSimplifierTest, LnExp) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, exp0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Exp(m::Parameter(0)))));

  // ln(exp(A)) => A optimization is gated behind fast math flag.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_EQ(computation->root_instruction(), param0);
}

TEST_F(AlgebraicSimplifierTest, LnExpNotFoldedByDefault) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, exp0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).ok());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Exp(m::Parameter(0)))));
}

// Test that ln(exp(A)/exp(B)) is simplified to A-B
TEST_F(AlgebraicSimplifierTest, LnExpDiv) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param0));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kExp, param1));
  HloInstruction* div = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kDivide, exp0, exp1));
  builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32, HloOpcode::kLog, div));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Log(m::Divide(m::Exp(m::Parameter(0)),
                                          m::Exp(m::Parameter(1))))));

  // ln(exp(A)) => A optimization is gated behind fast math flag.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Subtract(m::Parameter(0), m::Parameter(1))));
}

// Test that pow(A, 0) where A is a scalar is simplified to the scalar
// constant 1.
TEST_F(AlgebraicSimplifierTest, Pow0Scalar) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(zero))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  EXPECT_EQ(root->literal().GetFirstElement<float>(), 1);
}

// Test that pow(A, 0) where A is not a scalar is simplified to broadcast(1).
TEST_F(AlgebraicSimplifierTest, Pow0Vector) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {42});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r1f32, HloOpcode::kPower, param0, zero));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(zero))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast()));
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), r1f32))
      << ShapeUtil::HumanString(root->shape());
  EXPECT_EQ(root->dimensions().size(), 0);
  EXPECT_TRUE(ShapeUtil::IsScalar(root->operand(0)->shape()));
  EXPECT_EQ(root->operand(0)->literal().GetFirstElement<float>(), 1);
}

// Test that pow(A, 1) is simplified to A.
TEST_F(AlgebraicSimplifierTest, Pow1) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, one));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(one))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_EQ(computation->root_instruction(), param0);
}

// Test that pow(A, 2) is simplified to A*A.
TEST_F(AlgebraicSimplifierTest, Pow2) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* two = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, two));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(two))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(0))));
}

// Test that pow(A, 3) is simplified to A*A*A.
TEST_F(AlgebraicSimplifierTest, Pow3) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* three = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(3)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kPower, param0, three));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(three))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Multiply(m::Parameter(0),
                             m::Multiply(m::Parameter(0), m::Parameter(0)))));
}

// Test that pow(A, -1) is simplified to 1/A.
TEST_F(AlgebraicSimplifierTest, PowNegative1) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  HloInstruction* negative_one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(-1)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0f32, HloOpcode::kPower,
                                                      param0, negative_one));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::Op().Is(negative_one))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Divide(m::Constant(), m::Parameter(0))));
  EXPECT_EQ(root->operand(0)->literal().GetFirstElement<float>(), 1);
}

// Test that an integer pow(A, -1) is not simplified to 1/A because integer
// pow(0, -1) is 0 while integer 1/0 is -1.
TEST_F(AlgebraicSimplifierTest, IntegerPowNegative1NotSimplified) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = s32[] parameter(0)
      minus_one = s32[] constant(-1)
      ROOT p = s32[] power(a, minus_one)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       AlgebraicSimplifier(default_options_).Run(m.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Power(m::Parameter(0), m::ConstantScalar(-1))));
}

// pow(A, 0.5) => sqrt(A), for A >= 0
TEST_F(AlgebraicSimplifierTest, PowHalf) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      c0 = f32[] constant(0.5)
      br0 = f32[1,32] broadcast(f32[] c0), dimensions={}
      abs0 = f32[1,32] abs(p0)
      ROOT pow = f32[1,32] power(abs0, br0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Sqrt(m::Abs(m::Parameter(0)))));
}

// pow(A, 0.5) ≠> sqrt(A)
// if A is arbitrary number - no simplification
TEST_F(AlgebraicSimplifierTest, PowHalf_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      c0 = f32[] constant(0.5)
      br0 = f32[1,32] broadcast(f32[] c0), dimensions={}
      ROOT pow = f32[1,32] power(p0, br0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, ZeroSizedConvolution) {
  auto m = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {3, 3, 0}), "lhs"));

  HloInstruction* rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {3, 0, 3}), "rhs"));

  ConvolutionDimensionNumbers dnums;
  dnums.set_input_batch_dimension(0);
  dnums.add_input_spatial_dimensions(1);
  dnums.set_input_feature_dimension(2);

  dnums.set_output_batch_dimension(0);
  dnums.add_output_spatial_dimensions(1);
  dnums.set_output_feature_dimension(2);

  dnums.add_kernel_spatial_dimensions(0);
  dnums.set_kernel_input_feature_dimension(1);
  dnums.set_kernel_output_feature_dimension(2);
  Window window;
  WindowDimension* dim = window.add_dimensions();
  dim->set_size(3);
  dim->set_padding_low(0);
  dim->set_padding_high(0);
  dim->set_stride(1);
  dim->set_window_dilation(1);
  dim->set_base_dilation(1);
  dim->set_window_reversal(false);
  // Create add computation.
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeUtil::MakeShape(F32, {3, 3, 3}), {lhs, rhs},
      /*feature_group_count=*/1,
      /*batch_group_count=*/1, window, dnums, DefaultPrecisionConfig(2),
      SparsityConfig()));
  m->AddEntryComputationWithLayouts(builder.Build());
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Convolution(m::Op().Is(lhs), m::Op().Is(rhs))));
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ReduceWindowIsReduceAndReshape) {
  auto m = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 2, 3, 4}), "param"));
  Window window;
  for (int64_t i = 0; i < 4; ++i) {
    WindowDimension* dim = window.add_dimensions();
    // Makes 1x2x3x1 window.
    dim->set_size((i % 3) + 1);
    dim->set_stride(1);
    dim->set_padding_low(0);
    dim->set_padding_high(0);
    dim->set_window_dilation(1);
    dim->set_base_dilation(1);
  }
  // Create add computation.
  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }
  builder.AddInstruction(HloInstruction::CreateReduceWindow(
      ShapeUtil::MakeShape(F32, {1, 1, 1, 4}), param,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f))),
      window, add_computation));
  m->AddEntryComputationWithLayouts(builder.Build());
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(m::Reduce(m::Parameter(0), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, ZeroSizedReduceWindow) {
  auto m = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {3, 0}), "op"));
  Window window;
  for (int64_t i = 0; i < 2; ++i) {
    WindowDimension* dim = window.add_dimensions();
    dim->set_size(1);
    dim->set_padding_low(1);
    dim->set_padding_high(1);
    dim->set_window_dilation(1);
    dim->set_base_dilation(1);
  }
  // Create add computation.
  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }
  builder.AddInstruction(HloInstruction::CreateReduceWindow(
      ShapeUtil::MakeShape(F32, {5, 2}), param,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f))),
      window, add_computation));
  m->AddEntryComputationWithLayouts(builder.Build());
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ZeroSizedVariadicReduceWindow) {
  constexpr absl::string_view hlo_string = R"(
HloModule ZeroSizedVariadicReduceWindow

ZeroSizedVariadicReduceWindow.add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  p3 = f32[] parameter(3)
  add.0 = f32[] add(p0, p1)
  add.1 = f32[] add(p2, p3)
  ROOT r = tuple(add.0, add.1)
}

ENTRY ZeroSizedReduceWindow {
  op = f32[3,0] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = (f32[5,2], f32[5,2]) reduce-window(op, op, constant, constant), window={size=1x1 pad=1_1x1_1}, to_apply=ZeroSizedVariadicReduceWindow.add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Parameter(0),
                                         m::Constant(), m::Constant())));
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(m::Constant()),
                                  m::Broadcast(m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, NopMax) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY test {
  p_s8   = s8[]   parameter(0)
  p_u8   = u8[]   parameter(1)
  p_s16  = s16[]  parameter(2)
  p_u16  = u16[]  parameter(3)
  p_s32  = s32[]  parameter(4)
  p_u32  = u32[]  parameter(5)
  p_s64  = s64[]  parameter(6)
  p_u64  = u64[]  parameter(7)
  p_f16  = f16[]  parameter(8)
  p_bf16 = bf16[] parameter(9)
  p_f32  = f32[]  parameter(10)
  p_f64  = f64[]  parameter(11)

  const_s8   = s8[]   constant(-128)
  const_u8   = u8[]   constant(0)
  const_s16  = s16[]  constant(-32768)
  const_u16  = u16[]  constant(0)
  const_s32  = s32[]  constant(-2147483648)
  const_u32  = u32[]  constant(0)
  const_s64  = s64[]  constant(-9223372036854775808)
  const_u64  = u64[]  constant(0)
  const_f16  = f16[]  constant(-inf)
  const_bf16 = bf16[] constant(-inf)
  const_f32  = f32[]  constant(-inf)
  const_f64  = f64[]  constant(-inf)

  max_s8   = s8[]   maximum(p_s8, const_s8)
  max_u8   = u8[]   maximum(p_u8, const_u8)
  max_s16  = s16[]  maximum(p_s16, const_s16)
  max_u16  = u16[]  maximum(p_u16, const_u16)
  max_s32  = s32[]  maximum(p_s32, const_s32)
  max_u32  = u32[]  maximum(p_u32, const_u32)
  max_s64  = s64[]  maximum(p_s64, const_s64)
  max_u64  = u64[]  maximum(p_u64, const_u64)
  max_f16  = f16[]  maximum(p_f16, const_f16)
  max_bf16 = bf16[] maximum(p_bf16, const_bf16)
  max_f32  = f32[]  maximum(p_f32, const_f32)
  max_f64  = f64[]  maximum(p_f64, const_f64)

  max2_s8   = s8[]   maximum(const_s8, p_s8)
  max2_u8   = u8[]   maximum(const_u8, p_u8)
  max2_s16  = s16[]  maximum(const_s16, p_s16)
  max2_u16  = u16[]  maximum(const_u16, p_u16)
  max2_s32  = s32[]  maximum(const_s32, p_s32)
  max2_u32  = u32[]  maximum(const_u32, p_u32)
  max2_s64  = s64[]  maximum(const_s64, p_s64)
  max2_u64  = u64[]  maximum(const_u64, p_u64)
  max2_f16  = f16[]  maximum(const_f16, p_f16)
  max2_bf16 = bf16[] maximum(const_bf16, p_bf16)
  max2_f32  = f32[]  maximum(const_f32, p_f32)
  max2_f64  = f64[]  maximum(const_f64, p_f64)

  ROOT tuple = tuple(max_s8, max_u8, max_s16, max_u16, max_s32, max_u32,
                     max_s64, max_u64, max_f16, max_bf16, max_f32, max_f64,
                     max2_s8, max2_u8, max2_s16, max2_u16, max2_s32, max2_u32,
                     max2_s64, max2_u64, max2_f16, max2_bf16, max2_f32, max2_f64)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  // We can't write GmockMatch(m::Tuple(m::Parameter(0), m::Parameter(1), ...)
  // because this generates a template expression that's too complicated for our
  // MSVC to compile.  :(
  SCOPED_TRACE(m->ToString());
  const HloInstruction* root;
  ASSERT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(
          m::Op(&root).WithOpcode(HloOpcode::kTuple).WithNumOperands(24)));
  for (int i = 0; i < root->operand_count(); i++) {
    SCOPED_TRACE(absl::StrCat("operand ", i));
    const HloInstruction* operand = root->operand(i);
    ASSERT_EQ(operand->opcode(), HloOpcode::kParameter);
    EXPECT_EQ(operand->parameter_number(), i % 12);
  }
}

TEST_F(AlgebraicSimplifierTest, NopMin) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY test {
  p_s8   = s8[]   parameter(0)
  p_u8   = u8[]   parameter(1)
  p_s16  = s16[]  parameter(2)
  p_u16  = u16[]  parameter(3)
  p_s32  = s32[]  parameter(4)
  p_u32  = u32[]  parameter(5)
  p_s64  = s64[]  parameter(6)
  p_u64  = u64[]  parameter(7)
  p_f16  = f16[]  parameter(8)
  p_bf16 = bf16[] parameter(9)
  p_f32  = f32[]  parameter(10)
  p_f64  = f64[]  parameter(11)

  const_s8   = s8[]   constant(127)
  const_u8   = u8[]   constant(255)
  const_s16  = s16[]  constant(32767)
  const_u16  = u16[]  constant(65535)
  const_s32  = s32[]  constant(2147483647)
  const_u32  = u32[]  constant(4294967295)
  const_s64  = s64[]  constant(9223372036854775807)
  const_u64  = u64[]  constant(18446744073709551615)
  const_f16  = f16[]  constant(inf)
  const_bf16 = bf16[] constant(inf)
  const_f32  = f32[]  constant(inf)
  const_f64  = f64[]  constant(inf)

  min_s8   = s8[]   minimum(p_s8, const_s8)
  min_u8   = u8[]   minimum(p_u8, const_u8)
  min_s16  = s16[]  minimum(p_s16, const_s16)
  min_u16  = u16[]  minimum(p_u16, const_u16)
  min_s32  = s32[]  minimum(p_s32, const_s32)
  min_u32  = u32[]  minimum(p_u32, const_u32)
  min_s64  = s64[]  minimum(p_s64, const_s64)
  min_u64  = u64[]  minimum(p_u64, const_u64)
  min_f16  = f16[]  minimum(p_f16, const_f16)
  min_bf16 = bf16[] minimum(p_bf16, const_bf16)
  min_f32  = f32[]  minimum(p_f32, const_f32)
  min_f64  = f64[]  minimum(p_f64, const_f64)

  min2_s8   = s8[]   minimum(const_s8, p_s8)
  min2_u8   = u8[]   minimum(const_u8, p_u8)
  min2_s16  = s16[]  minimum(const_s16, p_s16)
  min2_u16  = u16[]  minimum(const_u16, p_u16)
  min2_s32  = s32[]  minimum(const_s32, p_s32)
  min2_u32  = u32[]  minimum(const_u32, p_u32)
  min2_s64  = s64[]  minimum(const_s64, p_s64)
  min2_u64  = u64[]  minimum(const_u64, p_u64)
  min2_f16  = f16[]  minimum(const_f16, p_f16)
  min2_bf16 = bf16[] minimum(const_bf16, p_bf16)
  min2_f32  = f32[]  minimum(const_f32, p_f32)
  min2_f64  = f64[]  minimum(const_f64, p_f64)

  ROOT tuple = tuple(min_s8, min_u8, min_s16, min_u16, min_s32, min_u32,
                     min_s64, min_u64, min_f16, min_bf16, min_f32, min_f64,
                     min2_s8, min2_u8, min2_s16, min2_u16, min2_s32, min2_u32,
                     min2_s64, min2_u64, min2_f16, min2_bf16, min2_f32, min2_f64)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  SCOPED_TRACE(m->ToString());

  // We can't write GmockMatch(m::Tuple(m::Parameter(0), m::Parameter(1), ...)
  // because this generates a template expression that's too complicated for our
  // MSVC to compile.  :(
  SCOPED_TRACE(m->ToString());
  const HloInstruction* root;
  ASSERT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(
          m::Op(&root).WithOpcode(HloOpcode::kTuple).WithNumOperands(24)));
  for (int i = 0; i < root->operand_count(); i++) {
    SCOPED_TRACE(absl::StrCat("operand ", i));
    const HloInstruction* operand = root->operand(i);
    ASSERT_EQ(operand->opcode(), HloOpcode::kParameter);
    EXPECT_EQ(operand->parameter_number(), i % 12);
  }
}

TEST_F(AlgebraicSimplifierTest, MinimumWithInfinityLhs) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f16[] constant(inf)
  y = f32[] parameter(0)
  ROOT min = f32[] minimum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, MinimumWithInfinityLhsAndRhsF16Type) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f32[] constant(inf)
  y = f16[] parameter(0)
  ROOT min = f32[] minimum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, MinimumWithInfinityRhs) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f16[] constant(inf)
  ROOT min = f32[] minimum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, MinimumWithInfinityRhsAndLhsF16Type) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f16[] parameter(0)
  y = f32[] constant(inf)
  ROOT min = f32[] minimum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, MinimumOfMinimum1) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  min1 = f32[] minimum(x, y)
  ROOT min = f32[] minimum(min1, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Minimum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, MinimumOfMinimum2) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  min1 = f32[] minimum(x, y)
  ROOT min = f32[] minimum(min1, x)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Minimum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, MinimumOfMinimum3) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  min1 = f32[] minimum(x, y)
  ROOT min = f32[] minimum(y, min1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Minimum(m::Parameter(1), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, MinimumOfMinimum4) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  min1 = f32[] minimum(x, y)
  ROOT min = f32[] minimum(x, min1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Minimum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, MaximumWithNegativeInfinityLhs) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f16[] constant(-inf)
  y = f32[] parameter(0)
  ROOT max = f32[] maximum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, MaximumWithNegativeInfinityLhsAndRhsF16Type) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f32[] constant(-inf)
  y = f16[] parameter(0)
  ROOT max = f32[] maximum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, MaximumWithNegativeInfinityRhs) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f16[] constant(-inf)
  ROOT max = f32[] maximum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, MaximumWithNegativeInfinityRhsAndLhsF16Type) {
  constexpr absl::string_view kHloString = R"(
HloModule test

ENTRY main {
  x = f16[] parameter(0)
  y = f32[] constant(-inf)
  ROOT max = f32[] maximum(x, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, MaximumOfMaximum1) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  max1 = f32[] maximum(x, y)
  ROOT max = f32[] maximum(max1, y)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, MaximumOfMaximum2) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  max1 = f32[] maximum(x, y)
  ROOT max = f32[] maximum(max1, x)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, MaximumOfMaximum3) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  max1 = f32[] maximum(x, y)
  ROOT max = f32[] maximum(y, max1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Parameter(1), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, MaximumOfMaximum4) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  max1 = f32[] maximum(x, y)
  ROOT max = f32[] maximum(x, max1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindow_Add) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = reduce-window(p, constant), window={size=1x1}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::AddAnyOrder(m::Parameter(),
                                m::Broadcast(m::ConstantEffectiveScalar(0)))));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindow_Min) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

min {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT min = f32[] minimum(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(inf)
  ROOT reduce-window = reduce-window(p, constant), window={size=1x1}, to_apply=min
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MinimumAnyOrder(
          m::Parameter(), m::Broadcast(m::ConstantEffectiveScalar(
                              std::numeric_limits<float>::infinity())))));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindow_Max) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(-inf)
  ROOT reduce-window = reduce-window(p, constant), window={size=1x1}, to_apply=max
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MaximumAnyOrder(
          m::Parameter(), m::Broadcast(m::ConstantEffectiveScalar(
                              -std::numeric_limits<float>::infinity())))));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindowWithPad) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(-inf)
  ROOT reduce-window = reduce-window(p, constant), window={size=1x1 pad=1_2x3_4}, to_apply=max
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Pad(
          m::MaximumAnyOrder(m::Parameter(),
                             m::Broadcast(m::ConstantEffectiveScalar(
                                 -std::numeric_limits<float>::infinity()))),
          m::ConstantEffectiveScalar(
              -std::numeric_limits<float>::infinity()))));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindowWithNegativePad) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[15,30] reduce-window(p, constant), window={size=1x1 pad=-1_0x0_-2}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(
          m::Slice(m::AddAnyOrder(m::Parameter(),
                                  m::Broadcast(m::ConstantEffectiveScalar(0))))
              .WithShape(F32, {15, 30})));
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindowWithMixedSignPad) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[15,35] reduce-window(p, constant), window={size=1x1 pad=-2_1x0_3}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(
          m::Pad(m::Slice(m::AddAnyOrder(
                              m::Parameter(),
                              m::Broadcast(m::ConstantEffectiveScalar(0))))
                     .WithShape(F32, {14, 32}),
                 m::ConstantEffectiveScalar(0))
              .WithShape(F32, {15, 35})));
}

TEST_F(AlgebraicSimplifierTest,
       TrivialReduceWindowWithNegativePadExceedingDimension) {
  // The low crop removes more elements than the dimension has, so the whole
  // output lies in the (high) padding and equals the init value.
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[2] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[1] reduce-window(p, constant), window={size=1 pad=-3_2}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(
          m::Broadcast(m::ConstantEffectiveScalar(0)).WithShape(F32, {1})));
}

TEST_F(AlgebraicSimplifierTest,
       TrivialReduceWindowWithNegativeHighPadExceedingDimension) {
  // Same with a high crop of exactly the dimension size, in a dimension of a
  // multi-dimensional operand.
  constexpr absl::string_view hlo_string = R"(
HloModule test

max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

ENTRY test {
  p = f32[2,4] parameter(0)
  constant = f32[] constant(-inf)
  ROOT reduce-window = f32[1,4] reduce-window(p, constant), window={size=1x1 pad=1_-2x0_0}, to_apply=max
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Broadcast(m::ConstantEffectiveScalar(
                                  -std::numeric_limits<float>::infinity()))
                     .WithShape(F32, {1, 4})));
}

TEST_F(AlgebraicSimplifierTest,
       TrivialReduceWindowWithNegativePadOnDynamicDimension) {
  // The crop applies to the runtime size of the dynamic dimension, which a
  // static slice cannot express, so the reduce-window must stay.
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[<=16,32] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[<=15,32] reduce-window(p, constant), window={size=1x1 pad=-1_0x0_0}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0),
                                         m::ConstantEffectiveScalar(0))));
}

TEST_F(AlgebraicSimplifierTest,
       TrivialReduceWindowWithNegativePadAndUncroppedDynamicDimension) {
  // The slice that applies the crop covers every dimension, so a dynamic
  // dimension without a crop still rules out the rewrite.
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[16,<=32] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[15,<=32] reduce-window(p, constant), window={size=1x1 pad=-1_0x0_0}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0),
                                         m::ConstantEffectiveScalar(0))));
}

TEST_F(AlgebraicSimplifierTest,
       TrivialReduceWindowWithNegativePadFeedingPaddedReduceWindow) {
  // The crop must not be folded into the padding of the consumer.
  constexpr absl::string_view hlo_string = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(0)
  crop = f32[15,32] reduce-window(p, constant), window={size=1x1 pad=-1_0x0_0}, to_apply=add
  ROOT reduce-window = f32[15,32] reduce-window(crop, constant), window={size=2x1 pad=1_0x0_0}, to_apply=add
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  const HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::ReduceWindow(m::Slice().WithShape(F32, {15, 32}),
                                         m::ConstantEffectiveScalar(0))));
  EXPECT_EQ(root->window().dimensions(0).padding_low(), 1);
}

TEST_F(AlgebraicSimplifierTest, TrivialReduceWindowWithUnsupported) {
  constexpr absl::string_view hlo_string = R"(
HloModule test

max {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

unsupported_fn {
  p0 = f32[] parameter(0)
  ROOT p1 = f32[] parameter(1)
}

ENTRY test {
  p = f32[16,32] parameter(0)
  constant = f32[] constant(-inf)
  a = reduce-window(p, constant), window={size=1x1 pad=1_2x3_4 stride=1x2}, to_apply=max
  b = reduce-window(p, constant), window={size=1x1 pad=1_2x3_4 lhs_dilate=2x1}, to_apply=max
  c = reduce-window(p, constant), window={size=1x1 pad=1_2x3_4 rhs_dilate=2x1}, to_apply=max
  d = reduce-window(p, constant), window={size=1x1 pad=1_2x3_4 rhs_reversal=1x1}, to_apply=max
  e = reduce-window(p, constant), window={size=1x1}, to_apply=unsupported_fn
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(RunHloPass(&simplifier, m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, ZeroSizedPad) {
  auto m = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {3, 0}), "op"));
  PaddingConfig padding;
  for (int i = 0; i < 2; ++i) {
    PaddingConfig::PaddingConfigDimension* dimension = padding.add_dimensions();
    dimension->set_edge_padding_low(1);
    dimension->set_edge_padding_high(1);
    dimension->set_interior_padding(0);
  }
  builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {5, 2}), param,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0(0.0f))),
      padding));
  m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Constant())));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ReshapeBroadcast) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});

  auto builder = HloComputation::Builder(TestName());
  auto op = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {3, 2}), "op"));
  auto reshape1 = builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {6}), op));
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {1, 6}), reshape1, {1}));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {3, 2}), broadcast));

  auto computation = builder.Build();
  m->AddEntryComputationWithLayouts(std::move(computation));

  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Reshape(m::Op().Is(op))))));

  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(m->entry_computation()->root_instruction(), op);
}

// Test that convert(A, $TYPE) is simplified to A if A is of type $TYPE.
TEST_F(AlgebraicSimplifierTest, ConvertBetweenSameType) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  builder.AddInstruction(
      HloInstruction::CreateConvert(ShapeUtil::MakeShape(F32, {}), input));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert(m::Op().Is(input))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), input);
}

// Test that convert(convert(A, $TYPE1), $TYPE2) is simplified to A if A is of
// $TYPE2 and convert(A, $TYP1) is an upcast.
TEST_F(AlgebraicSimplifierTest, EliminateConvertPairUpCast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F16, {1, 14, 14, 64}, {3, 2, 1, 0}),
                                      "param"));
  HloInstruction* convert_1 =
      builder.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(input->shape(), F32), input));
  builder.AddInstruction(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(convert_1->shape(), F16), convert_1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert(m::Convert(m::Op().Is(input)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), input);
}

// Test that convert(convert(A, $TYPE1), $TYPE2) is NOT simplified to A even if
// A is of $TYPE2 since convert(A, $TYP1) is a downcast.
TEST_F(AlgebraicSimplifierTest, DoNotEliminateConvertPairDownCast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F32, {1, 14, 14, 64}, {3, 2, 1, 0}),
                                      "param"));
  HloInstruction* convert_1 =
      builder.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(input->shape(), F16), input));
  builder.AddInstruction(HloInstruction::CreateConvert(
      ShapeUtil::ChangeElementType(convert_1->shape(), F32), convert_1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert(m::Convert(m::Op().Is(input)))));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert(m::Convert(m::Op().Is(input)))));
}

// Test that Tuple(convert(A, $TYPE1) , floor(convert(convert(A, $TYPE1),
// $TYPE2)), convert(convert(A, $TYPE1), $TYPE2)) is simplified to
// Tuple(convert(A, $TYPE1) , floor(A), A) showing a case where the first
// convert has a fan-out.
TEST_F(AlgebraicSimplifierTest, EliminateConvertPairMultiOut) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F16, {1, 14, 14, 64}, {3, 2, 1, 0}),
                                      "param"));
  HloInstruction* convert_1 =
      builder.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(input->shape(), F32), input));
  HloInstruction* convert_2 =
      builder.AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(convert_1->shape(), F16), convert_1));

  HloInstruction* floor = builder.AddInstruction(HloInstruction::CreateUnary(
      convert_2->shape(), HloOpcode::kFloor, convert_2));

  // Collect all the reshapes into a tuple so they are not dead.
  builder.AddInstruction(
      HloInstruction::CreateTuple({convert_1, convert_2, floor}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Op().Is(convert_1), m::Op().Is(convert_2),
                                  m::Op().Is(floor))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Op().Is(convert_1), m::Op().Is(input),
                                  m::Floor(m::Op().Is(input)))));
}

// Test that copies are removed.
TEST_F(AlgebraicSimplifierTest, RemoveCopy) {
  auto m = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "param0"));
  builder.AddInstruction(
      HloInstruction::CreateUnary(param0->shape(), HloOpcode::kCopy, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), param0);
}

TEST_F(AlgebraicSimplifierTest, CopyOfReshapeOfCopyEqualsBitcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F32, {1, 14, 14, 64}, {3, 2, 1, 0}),
                                      "param"));
  HloInstruction* copy = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 14, 14, 64}, {0, 1, 2, 3}),
      HloOpcode::kCopy, param));
  HloInstruction* reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShapeWithDenseLayout(F32, {14 * 14, 64}, {0, 1}),
          copy));
  builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {14 * 14, 64}, {1, 0}),
      HloOpcode::kCopy, reshape));
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Reshape(m::Copy(m::Parameter(0))))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  // Verify that the copy of reshape of copy is replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, ReshapeOfCopyEqualsBitcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F32, {1, 14, 14, 64}, {3, 2, 1, 0}),
                                      "param"));
  HloInstruction* copy = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 14, 14, 64}, {0, 1, 2, 3}),
      HloOpcode::kCopy, param));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {14 * 14, 64}, {1, 0}), copy));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Copy(m::Parameter(0)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  // Verify that the copy of reshape of copy is replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, CopyEqualsBitcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0,
                                      ShapeUtil::MakeShapeWithDenseLayout(
                                          F32, {1, 14, 14, 64}, {0, 1, 2, 3}),
                                      "param"));
  builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 14, 14, 64}, {1, 2, 0, 3}),
      HloOpcode::kCopy, param));
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier1(options);
  ASSERT_FALSE(simplifier1.Run(m.get()).value());
  // Verify that the copy is not replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifierOptions options2;
  options2.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier2(options2);
  ASSERT_THAT(simplifier2.Run(m.get()), absl_testing::IsOkAndHolds(true));
  // Verify that the copy is replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

// Test that unary concatenates are removed.
TEST_F(AlgebraicSimplifierTest, RemoveUnaryConcatenate) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {100});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  builder.AddInstruction(
      HloInstruction::CreateConcatenate(param0->shape(), {param0}, 0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), param0);
}

// Test that unary concatenates are removed.
TEST_F(AlgebraicSimplifierTest, DoNotRemoveUnaryConcatenateWithCtrlDep) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {100});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r1f32, "param1"));

  HloInstruction* concat = builder.AddInstruction(
      HloInstruction::CreateConcatenate(param0->shape(), {param0}, 0));
  TF_ASSERT_OK(param1->AddControlDependencyTo(concat));
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, SliceReverse) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY test {
  param = f32[6,7,32] parameter(0)
  constant = f32[] constant(0)
  pad = f32[8,7,32] pad(param, constant), padding=1_1x0_0x0_0
  rev = f32[8,7,32] reverse(pad), dimensions={0,2}
  slice = f32[1,7,32] slice(rev), slice={[2:3:1], [0:7:1], [0:32:1]}
  ROOT tuple = (f32[1,7,32]) tuple(slice)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  HloComputation* computation = module->entry_computation();
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Reverse(m::Slice(m::Pad())))));
  const HloInstruction* slice =
      computation->root_instruction()->operand(0)->operand(0);
  EXPECT_TRUE(
      ShapeUtil::Equal(slice->shape(), ShapeUtil::MakeShape(F32, {1, 7, 32})));
  // slice start,limit of 0th and 2nd dimensions are changed
  // while 1st dimension's slice start, limit remains the same since
  // it is not reversed.
  EXPECT_EQ(slice->slice_starts(0), 5);
  EXPECT_EQ(slice->slice_limits(0), 6);
  EXPECT_EQ(slice->slice_starts(1), 0);
  EXPECT_EQ(slice->slice_limits(1), 7);
  EXPECT_EQ(slice->slice_starts(2), 0);
  EXPECT_EQ(slice->slice_limits(2), 32);
  EXPECT_EQ(slice->slice_strides(0), 1);
  EXPECT_EQ(slice->slice_strides(1), 1);
  EXPECT_EQ(slice->slice_strides(2), 1);
}

TEST_F(AlgebraicSimplifierTest, SliceReverseNonUnitEvenOddStrides) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY test {
  param = f32[6,7,32] parameter(0)
  constant = f32[] constant(0)
  pad = f32[8,7,32] pad(param, constant), padding=1_1x0_0x0_0
  rev = f32[8,7,32] reverse(pad), dimensions={0,1,2}
  slice = f32[1,2,7] slice(rev), slice={[2:3:2], [0:7:4], [0:32:5]}
  ROOT tuple = (f32[1,2,7]) tuple(slice)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  HloComputation* computation = module->entry_computation();
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Reverse(m::Slice(m::Pad())))));
  const HloInstruction* slice =
      computation->root_instruction()->operand(0)->operand(0);
  EXPECT_TRUE(
      ShapeUtil::Equal(slice->shape(), ShapeUtil::MakeShape(F32, {1, 2, 7})));
  // slice start,limit of all dimensions are changed
  EXPECT_EQ(slice->slice_starts(0), 5);
  EXPECT_EQ(slice->slice_limits(0), 6);
  EXPECT_EQ(slice->slice_starts(1), 2);
  EXPECT_EQ(slice->slice_limits(1), 7);
  EXPECT_EQ(slice->slice_starts(2), 1);
  EXPECT_EQ(slice->slice_limits(2), 32);
  EXPECT_EQ(slice->slice_strides(0), 2);
  EXPECT_EQ(slice->slice_strides(1), 4);
  EXPECT_EQ(slice->slice_strides(2), 5);
}

TEST_F(AlgebraicSimplifierTest, SliceRedundantStrides) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY test {
  param.0 = f32[6,7,32] parameter(0)
  param.1 = f32[6,7,32,187] parameter(1)
  slice.0 = f32[1,2,7] slice(param.0), slice={[2:3:2], [0:7:4], [0:32:5]}
  slice.1 = f32[2,2,7] slice(param.0), slice={[2:6:3], [0:7:4], [0:32:5]}
  slice.2 = f32[2,2,1] slice(param.0), slice={[2:6:3], [0:7:4], [0:32:32]}
  slice.3 = f32[2,2,1,1] slice(param.1), slice={[2:6:3], [0:7:4], [0:32:32], [3:187:187]}
  ROOT tuple = (f32[1,2,7], f32[2,2,7], f32[2,2,1], f32[2,2,1,1]) tuple(slice.0, slice.1, slice.2, slice.3)
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHloString));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  const HloInstruction* slice_0 = FindInstruction(module.get(), "slice.0");
  EXPECT_EQ(slice_0->slice_starts(0), 2);
  EXPECT_EQ(slice_0->slice_limits(0), 3);
  EXPECT_EQ(slice_0->slice_strides(0), 1);

  // No change to slice.1.
  const HloInstruction* slice_1 = FindInstruction(module.get(), "slice.1");
  EXPECT_EQ(slice_1->slice_starts(0), 2);
  EXPECT_EQ(slice_1->slice_limits(0), 6);
  EXPECT_EQ(slice_1->slice_strides(0), 3);

  const HloInstruction* slice_2 = FindInstruction(module.get(), "slice.2");
  EXPECT_EQ(slice_2->slice_starts(2), 0);
  EXPECT_EQ(slice_2->slice_limits(2), 1);
  EXPECT_EQ(slice_2->slice_strides(2), 1);

  const HloInstruction* slice_3 = FindInstruction(module.get(), "slice.3");
  EXPECT_EQ(slice_3->slice_starts(2), 0);
  EXPECT_EQ(slice_3->slice_limits(2), 1);
  EXPECT_EQ(slice_3->slice_strides(2), 1);
  EXPECT_EQ(slice_3->slice_starts(3), 3);
  EXPECT_EQ(slice_3->slice_limits(3), 4);
  EXPECT_EQ(slice_3->slice_strides(3), 1);
}

// Test that empty operands of concatenates are removed.
TEST_F(AlgebraicSimplifierTest, RemoveEmptyConcatenateOperands) {
  auto m = CreateNewVerifiedModule();
  const int kParamLength = 100;
  Shape r1f32 = ShapeUtil::MakeShape(F32, {kParamLength});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r1f32, "param1"));
  HloInstruction* empty_literal = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({})));
  HloInstruction* empty_slice =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(F32, {0}), param1, {42}, {42}, {1}));
  Shape result_shape = ShapeUtil::MakeShape(F32, {3 * kParamLength});
  builder.AddInstruction(HloInstruction::CreateConcatenate(
      result_shape, {empty_literal, param0, param0, empty_slice, param1}, 0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Concatenate(
                  m::Op().Is(empty_literal), m::Parameter(0), m::Parameter(0),
                  m::Op().Is(empty_slice), m::Parameter(1))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(0),
                                        m::Parameter(1))));
}

// Test that reduce of concat is simplified.
TEST_F(AlgebraicSimplifierTest, SimplifyReduceOfConcat) {
  auto m = CreateNewVerifiedModule();
  const int kParamLength = 100;
  Shape r3f32 =
      ShapeUtil::MakeShape(F32, {kParamLength, kParamLength, kParamLength});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r3f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r3f32, "param1"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, r3f32, "param2"));
  Shape concat_shape =
      ShapeUtil::MakeShape(F32, {kParamLength, 3 * kParamLength, kParamLength});
  HloInstruction* Concatenate =
      builder.AddInstruction(HloInstruction::CreateConcatenate(
          concat_shape, {param0, param1, param2}, 1));
  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }
  Shape r4f32 = ShapeUtil::MakeShape(F32, {4, 5, 6, 7});
  Shape reduce_shape = ShapeUtil::MakeShape(F32, {kParamLength});

  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0)));
  builder.AddInstruction(HloInstruction::CreateReduce(
      reduce_shape, Concatenate, zero, {1, 2}, add_computation));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Map(m::Map(m::Reduce(m::Parameter(0), m::Op().Is(zero)),
                               m::Reduce(m::Parameter(1), m::Op().Is(zero))),
                        m::Reduce(m::Parameter(2), m::Op().Is(zero)))));
}

// Test that reduce of concat is simplified if the concat operand shapes
// differ and enable_unconditional_reduce_of_concat_replacement() is true.
TEST_F(AlgebraicSimplifierTest, SimplifyReduceOfConcatWithDifferentShapes) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }
    ENTRY test {
      p0 = f32[100,100,100]{2,1,0} parameter(0)
      p1 = f32[100,100,100]{2,1,0} parameter(1)
      p2 = f32[100,90,100]{2,1,0} parameter(2)
      cat = f32[100,290,100]{2,1,0} concatenate(p0, p1, p2), dimensions={1}
      cst = f32[] constant(0)
      ROOT reduce = f32[100]{0} reduce(cat, cst), dimensions={1,2}, to_apply=add
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());

  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Map(m::Map(m::Reduce(m::Parameter(0), m::Constant()),
                               m::Reduce(m::Parameter(1), m::Constant())),
                        m::Reduce(m::Parameter(2), m::Constant()))));
}

// Test that reduce of concat is not simplified if the concat operand shapes
// differ and enable_unconditional_reduce_of_concat_replacement() is false.
TEST_F(AlgebraicSimplifierTest,
       DoNotSimplifyReduceOfConcatBecauseShapesDiffer) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }
    ENTRY test {
      p0 = f32[100,100,100]{2,1,0} parameter(0)
      p1 = f32[100,100,100]{2,1,0} parameter(1)
      p2 = f32[100,90,100]{2,1,0} parameter(2)
      cat = f32[100,290,100]{2,1,0} concatenate(p0, p1, p2), dimensions={1}
      cst = f32[] constant(0)
      ROOT reduce = f32[100]{0} reduce(cat, cst), dimensions={1,2}, to_apply=add
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_unconditional_reduce_of_concat_replacement(false);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

// Test a concatenate with only empty operands is removed.
TEST_F(AlgebraicSimplifierTest, OnlyEmptyConcatenateOperands) {
  auto m = CreateNewVerifiedModule();
  const int kParamLength = 100;
  Shape r1f32 = ShapeUtil::MakeShape(F32, {kParamLength});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* empty_literal = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({})));
  HloInstruction* empty_slice =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(F32, {0}), param0, {42}, {42}, {1}));
  Shape result_shape = ShapeUtil::MakeShape(F32, {0});
  builder.AddInstruction(HloInstruction::CreateConcatenate(
      result_shape, {empty_literal, empty_slice}, 0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Concatenate(m::Op().Is(empty_literal),
                                        m::Op().Is(empty_slice))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_EQ(computation->root_instruction(), empty_literal);
}

// Test that concat with a scalar broadcast becomes a pad.
TEST_F(AlgebraicSimplifierTest, ConcatenateOfBroadcastBecomesPad) {
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {100});
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32, "param1"));
  HloInstruction* broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(r1f32, param1, {}));
  builder.AddInstruction(HloInstruction::CreateConcatenate(
      ShapeUtil::MakeShape(F32, {200}), {broadcast, param0}, 0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SimplifyConcatenateOfSlices) {
  auto m = CreateNewVerifiedModule();
  Shape r2f32 = ShapeUtil::MakeShape(F32, {100, 99});
  Shape concat_shape = ShapeUtil::MakeShape(F32, {50, 90});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, r2f32, "param1"));

  HloInstruction* slice0 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{0, 0},
      /*limit_indices=*/{50, 10}, /*strides=*/{1, 1}));

  // Cannot merge 'slice0' and 'slice1' because of different start indices in
  // dimension 0.
  HloInstruction* slice1 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 10},
      /*limit_indices=*/{100, 20}, /*strides=*/{1, 1}));

  // Cannot merge 'slice1' and 'slice2' because of stride in dimension 2.
  HloInstruction* slice2 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 20},
      /*limit_indices=*/{100, 40}, /*strides=*/{1, 2}));

  // Cannot merge 'slice2' and 'slice3' because of stride in dimension 2.
  HloInstruction* slice3 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 40},
      /*limit_indices=*/{100, 50}, /*strides=*/{1, 1}));

  // Can merge 'slice3' and 'slice4'.
  HloInstruction* slice4 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 50},
      /*limit_indices=*/{100, 60}, /*strides=*/{1, 1}));

  // Can merge 'slice4' and 'slice5'.
  HloInstruction* slice5 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 60},
      /*limit_indices=*/{100, 70}, /*strides=*/{1, 1}));

  // Cannot merge 'slice5' and 'slice6' because of overlap.
  HloInstruction* slice6 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param0, /*start_indices=*/{50, 69},
      /*limit_indices=*/{100, 79}, /*strides=*/{1, 1}));

  // Cannot merge 'slice6' and 'slice7' because of slicing from a different
  // parameter.
  HloInstruction* slice7 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param1, /*start_indices=*/{50, 79},
      /*limit_indices=*/{100, 89}, /*strides=*/{1, 1}));
  // Can merge 'slice7' and 'slice8'.
  HloInstruction* slice8 = builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {50, 10}), param1, /*start_indices=*/{50, 89},
      /*limit_indices=*/{100, 99}, /*strides=*/{1, 1}));

  builder.AddInstruction(HloInstruction::CreateConcatenate(
      concat_shape,
      {slice0, slice1, slice2, slice3, slice4, slice5, slice6, slice7, slice8},
      1));
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  auto s = m::Slice(m::Parameter(0));
  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Concatenate(s, s, s, s, s, m::Slice(m::Parameter(1)))));
  // The operand 3 should be a merge of 'slice3', 'slice4' and 'slice5', so its
  // shape should have dimensions {50, 30}.
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->operand(3)->shape(),
                       ShapeUtil::MakeShape(F32, {50, 30})));
  EXPECT_EQ(computation->root_instruction()->operand(3)->slice_starts(1), 40);

  // The operand 6 should be  merge of 'slice7' and 'slice8', so its
  // shape should have dimensions {50, 20}
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->operand(5)->shape(),
                       ShapeUtil::MakeShape(F32, {50, 20})));
}

// Test that a simplification which changes layouts is not performed if layout
// sensitive is true.
TEST_F(AlgebraicSimplifierTest, CopyWithDifferentLayout) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));
  HloInstruction* copy = builder.AddInstruction(
      HloInstruction::CreateUnary(param0->shape(), HloOpcode::kCopy, param0));

  // Set to different layouts.
  *param0->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});
  *copy->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({1, 0});

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  // Copy has not been removed.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));
}

// Test that a simplification which preserves layouts is performed if layout
// sensitive is true.
TEST_F(AlgebraicSimplifierTest, CopyWithSameLayout) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));
  HloInstruction* copy = builder.AddInstruction(
      HloInstruction::CreateUnary(param0->shape(), HloOpcode::kCopy, param0));

  // Set to same layouts.
  *param0->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});
  *copy->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  // Copy has been removed.
  EXPECT_THAT(computation->root_instruction(), param0);
}

// Test that a simplification which changes copy to a bitcast is not performed
// if layout sensitive is true.
TEST_F(AlgebraicSimplifierTest, CopyWithDifferentMemorySpaces) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));
  HloInstruction* copy = builder.AddInstruction(
      HloInstruction::CreateUnary(param0->shape(), HloOpcode::kCopy, param0));

  // Set to different memory spaces.
  param0->mutable_shape()->mutable_layout()->set_memory_space(0);
  copy->mutable_shape()->mutable_layout()->set_memory_space(123);

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  // Copy has not been removed.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));
}

// Test that a reshape which could be replaced with a bitcast is not if
// add_bitcasts is false.
TEST_F(AlgebraicSimplifierTest, NoBitcastAdded) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));
  HloInstruction* reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1, 2, 1, 1, 2, 1}), param0));

  *param0->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});
  *reshape->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({0, 1, 2, 3, 4, 5});

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));

  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  // Reshape is not replaced with a bitcast.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));
}

// Test transforming reshapes and transposes of rng.
TEST_F(AlgebraicSimplifierTest, ReshapeOfTransposeOfRngToRng) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  HloInstruction* one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  HloInstruction* rng0 = builder.AddInstruction(
      HloInstruction::CreateRng(ShapeUtil::MakeShape(F32, {2, 2}),
                                RandomDistribution::RNG_UNIFORM, {zero, one}));

  HloInstruction* transpose = builder.AddInstruction(
      HloInstruction::CreateTranspose(rng0->shape(), rng0, {1, 0}));
  Shape reshape_shape = builder
                            .AddInstruction(HloInstruction::CreateReshape(
                                ShapeUtil::MakeShape(F32, {4}), transpose))
                            ->shape();

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  // Verify that reshape(transpose(rng)) is replace by a single rng of the
  // same shape as the reshape.
  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Rng()));
  EXPECT_TRUE(ShapeUtil::Equal(computation->root_instruction()->shape(),
                               reshape_shape));
}

// Test transforming reshapes to bitcasts under various conditions.
TEST_F(AlgebraicSimplifierTest, ReshapeReplacedWithBitcast) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));
  *param0->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});

  // Reshape which can be transformed into a bitcast.
  HloInstruction* transformable_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1, 2, 1, 1, 2, 1}), param0));
  *transformable_reshape->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({0, 1, 2, 3, 4, 5});

  // Reshape does not just add degenerate dimensions.
  HloInstruction* dimensions_wrong_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1, 4, 1, 1, 1, 1}), param0));
  *dimensions_wrong_reshape->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({0, 1, 2, 3, 4, 5});

  // Reshape has wrong layout.
  HloInstruction* layout_wrong_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1, 2, 1, 1, 2, 1}), param0));
  *layout_wrong_reshape->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({5, 4, 3, 2, 1, 0});

  // Collect all the reshapes into a tuple so they are not dead.
  builder.AddInstruction(HloInstruction::CreateTuple(
      {transformable_reshape, dimensions_wrong_reshape, layout_wrong_reshape}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Op().Is(transformable_reshape),
                                  m::Op().Is(dimensions_wrong_reshape),
                                  m::Op().Is(layout_wrong_reshape))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  // Verify that only the first reshape is replaced.
  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Tuple(m::Bitcast(), m::Op().Is(dimensions_wrong_reshape),
                          m::Op().Is(layout_wrong_reshape))));
}

// Regression test for a bug where if we failed to sink a reshape, we'd set the
// 'changed' bit in AlgebraicSimplifier to false.
TEST_F(AlgebraicSimplifierTest, FailureToSinkReshapeDoesntAffectChangedBit) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  // This add (param0 + 0) can be simplified.
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  HloInstruction* add = builder.AddInstruction(HloInstruction::CreateBinary(
      shape, HloOpcode::kAdd,
      builder.AddInstruction(
          HloInstruction::CreateParameter(0, shape, "param0")),
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR2<float>({{0, 0}, {0, 0}})))));

  builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {4}), add));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  m->AddEntryComputationWithLayouts(builder.Build());
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
}

// Regression test for a bug where if we failed to sink a reshape, we'd set the
// 'changed' bit in AlgebraicSimplifier to false.
TEST_F(AlgebraicSimplifierTest, FailureToSinkBroadcastDoesntAffectChangedBit) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  // This add (param0 + 0) can be simplified.
  Shape shape = ShapeUtil::MakeShape(F32, {2, 2});
  HloInstruction* add = builder.AddInstruction(HloInstruction::CreateBinary(
      shape, HloOpcode::kAdd,
      builder.AddInstruction(
          HloInstruction::CreateParameter(0, shape, "param0")),
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR2<float>({{0, 0}, {0, 0}})))));

  builder.AddInstruction(
      HloInstruction::CreateBroadcast(ShapeUtil::MakeShape(F32, {2, 2, 2}), add,
                                      /*broadcast_dimensions=*/{0, 1}));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  m->AddEntryComputationWithLayouts(builder.Build());
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
}

TEST_F(AlgebraicSimplifierTest, TransposeEqualsBitcast1) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {50, 14, 14, 64}), "param"));
  *param->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({1, 2, 0, 3});

  HloInstruction* transpose =
      builder.AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(F32, {14, 14, 50, 64}), param, {1, 2, 0, 3}));
  *transpose->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({0, 1, 2, 3});

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Transpose(m::Parameter(0))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  // Verify that the transpose is replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, TransposeEqualsBitcast2) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {5, 2, 3, 4}), "param"));
  *param->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({1, 2, 3, 0});

  HloInstruction* transpose =
      builder.AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(F32, {5, 3, 4, 2}), param, {0, 2, 3, 1}));
  *transpose->mutable_shape()->mutable_layout() =
      LayoutUtil::MakeLayout({3, 1, 2, 0});

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Transpose(m::Parameter(0))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  // Verify that the transpose is replaced.
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, ReshapesMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param0"));

  HloInstruction* reshape1 =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {2, 1, 2}), param0));

  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {1, 2, 1, 1, 2, 1}), reshape1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, CopiesMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShapeWithDescendingLayout(F32, {2, 2, 2}),
          "param0"));

  HloInstruction* copy1 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2, 2}, {0, 1, 2}),
      HloOpcode::kCopy, param0));

  builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2, 2}, {0, 2, 1}),
      HloOpcode::kCopy, copy1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Copy(m::Parameter(0)))));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Copy(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, TransposesMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 3, 4}), "param0"));

  HloInstruction* transpose1 =
      builder.AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(F32, {3, 4, 2}), param0, {1, 2, 0}));

  builder.AddInstruction(HloInstruction::CreateTranspose(
      ShapeUtil::MakeShape(F32, {4, 3, 2}), transpose1, {1, 0, 2}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Transpose(m::Op().Is(transpose1))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Transpose(m::Parameter(0))));
  EXPECT_EQ(std::vector<int64_t>({2, 1, 0}),
            computation->root_instruction()->dimensions());
}

TEST_F(AlgebraicSimplifierTest, SliceOfBroadcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p0 = f32[10,20] parameter(0)
      b = f32[10,30,20] broadcast(p0), dimensions={0,2}
      ROOT s = f32[5,5,5] slice(b), slice={[0:5:1], [5:25:4], [5:15:2]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Slice(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfBroadcastPreserveLayout) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p0 = f32[10,20] parameter(0)
      b = f32[10,30,20]{2,0,1:T(256)} broadcast(p0), dimensions={0,2}
      ROOT s = f32[5,5,5]{2,0,1:T(256)} slice(b), slice={[0:5:1], [5:25:4], [5:15:2]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  const Shape original_slice_shape =
      module->entry_computation()->root_instruction()->shape();
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Slice(m::Parameter(0)))));
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), original_slice_shape));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfBroadcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p0 = f32[10,20] parameter(0)
      i0 = s32[] parameter(1)
      i1 = s32[] parameter(2)
      i2 = s32[] parameter(3)
      b = f32[10,30,20] broadcast(p0), dimensions={0,2}
      ROOT ds = f32[5,5,5] dynamic-slice(b, i0, i1, i2), dynamic_slice_sizes={5,5,5}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::DynamicSlice(
                        m::Parameter(0), m::Parameter(1), m::Parameter(3)))));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfBroadcastPreserveLayout) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p0 = f32[10,20] parameter(0)
      i0 = s32[] parameter(1)
      i1 = s32[] parameter(2)
      i2 = s32[] parameter(3)
      b = f32[10,30,20]{2,0,1:T(256)} broadcast(p0), dimensions={0,2}
      ROOT ds = f32[5,5,5]{2,0,1:T(256)} dynamic-slice(b, i0, i1, i2), dynamic_slice_sizes={5,5,5}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  const Shape original_dynslice_shape =
      module->entry_computation()->root_instruction()->shape();
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::DynamicSlice(
                        m::Parameter(0), m::Parameter(1), m::Parameter(3)))));
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), original_dynslice_shape));
}

TEST_F(AlgebraicSimplifierTest, TransposeIsReshape) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[10] parameter(0)
      reshaped = f32[1,1,10] reshape(f32[10] param)
      transposed = f32[10,1,1] transpose(f32[1,1,10] reshaped), dimensions={2,1,0}
      ROOT reshaped_again = f32[10] reshape(f32[10,1,1] transposed)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter()));
}

// Test merging reshape and broadcast.
TEST_F(AlgebraicSimplifierTest, ReshapeAndBroadcastMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {5}), "param0"));
  auto reshape1 = builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {1, 5, 1}), param0));
  builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {1, 2, 3, 5, 1}), reshape1, {0, 3, 4}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))));
}

// Test merging broadcast and reshape.
TEST_F(AlgebraicSimplifierTest, BroadcastAndReshapeMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 3}), "param0"));
  auto broadcast1 = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {1, 2, 3, 7, 12, 1}), param0, {1, 2}));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {2, 3, 7, 2, 1, 3, 2}), broadcast1));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndReshape_1_3x1_3) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {1}), "param"));
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {3, 1}), param, {1}));
  builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {3}), broadcast));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndReshape_4_3x2x4_6x1x1x4) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {4}), "param"));
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {3, 2, 4}), param, {2}));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {6, 1, 1, 4}), broadcast));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))));
  EXPECT_THAT(computation->root_instruction()->dimensions(),
              ::testing::ElementsAre(3));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndReshape_1_3x2x1_6x1x1x1) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {1}), "param"));
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {3, 2, 1}), param, {2}));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {6, 1, 1, 1}), broadcast));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
  EXPECT_EQ(0, computation->root_instruction()->dimensions().size());
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndReshape_4_3x2x4x2_6x8) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {4}), "param"));
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {3, 2, 4, 2}), param, {2}));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {6, 8}), broadcast));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Broadcast(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshapeMerged) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(HloInstruction::CreateIota(
      ShapeUtil::MakeShape(F32, {1, 2, 3, 7, 12, 1}), 2));
  Shape result_shape = ShapeUtil::MakeShape(F32, {2, 3, 7, 2, 1, 3, 2});
  builder.AddInstruction(HloInstruction::CreateReshape(result_shape, iota));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Iota()));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), result_shape));
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshapeToMixedRadix) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {21}), 0));
  Shape result_shape = ShapeUtil::MakeShape(F32, {7, 3});
  builder.AddInstruction(HloInstruction::CreateReshape(result_shape, iota));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Add(
                  m::Iota(),
                  m::Multiply(m::Iota(), m::Broadcast(m::ConstantScalar())))));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), result_shape));
}
TEST_F(AlgebraicSimplifierTest, IotaAndReshapeToMixedRadixExtraDims) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {42, 24, 15}), 1));
  Shape result_shape = ShapeUtil::MakeShape(F32, {3, 14, 4, 3, 2, 5, 3});
  builder.AddInstruction(HloInstruction::CreateReshape(result_shape, iota));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Add(
          m::Add(m::Iota(),
                 m::Multiply(m::Iota(), m::Broadcast(m::ConstantScalar()))),
          m::Multiply(m::Iota(), m::Broadcast(m::ConstantScalar())))));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), result_shape));
}
TEST_F(AlgebraicSimplifierTest, IotaEffectiveScalar) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {1, 1}), 0));
  auto result_shape = iota->shape();

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Iota()));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  auto root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
  EXPECT_EQ(0.0f, root->operand(0)->literal().GetFirstElement<float>());
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), result_shape));
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshape_1_3x2_6) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {3, 2}), 1));
  builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {6}), iota));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshape_4_3x2x4_6x1x1x4) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {3, 2, 4}), 2));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {6, 1, 1, 4}), iota));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Iota()));
  EXPECT_EQ(Cast<HloIotaInstruction>(computation->root_instruction())
                ->iota_dimension(),
            3);
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshape_1_3x2x2_6x1x1x2) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {3, 2, 2}), 2));
  builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(F32, {6, 1, 1, 2}), iota));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Iota()));
  const int64_t iota_dim =
      Cast<HloIotaInstruction>(computation->root_instruction())
          ->iota_dimension();
  EXPECT_THAT(iota_dim, ::testing::AnyOf(1, 2, 3));
}

TEST_F(AlgebraicSimplifierTest, IotaAndReshape_4_3x2x4x2_6x8) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  auto iota = builder.AddInstruction(
      HloInstruction::CreateIota(ShapeUtil::MakeShape(F32, {3, 2, 4, 2}), 2));
  builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {6, 8}), iota));

  HloComputation* computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));

  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(m.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Iota())));
}

TEST_F(AlgebraicSimplifierTest, RemoveNoopPad) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  PaddingConfig no_padding;
  for (int i = 0; i < 2; ++i) {
    auto dimension = no_padding.add_dimensions();
    dimension->set_edge_padding_low(0);
    dimension->set_edge_padding_high(0);
    dimension->set_interior_padding(0);
  }
  builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {2, 2}), param, zero, no_padding));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Op().Is(zero))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(), param);
}

TEST_F(AlgebraicSimplifierTest, RemoveNoopSliceOfPad) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 2}), "param"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  PaddingConfig no_padding;
  for (int i = 0; i < 2; ++i) {
    auto dimension = no_padding.add_dimensions();
    dimension->set_edge_padding_low(2);
    dimension->set_edge_padding_high(0);
    dimension->set_interior_padding(1);
  }
  auto pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {5, 5}), param, zero, no_padding));
  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {2, 2}), pad, /*start_indices=*/{2, 2},
      /*limit_indices=*/{5, 5}, /*strides=*/{2, 2}));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Pad(m::Parameter(0), m::Op().Is(zero)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(), param);
}

TEST_F(AlgebraicSimplifierTest, NegativePadding) {
  // Verify that a pad instruction with negative padding is replaced with a
  // pad with non-negative padding followed by a slice. Also verify that the
  // type of the operand and the result can be different.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {10, 10}), "param"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  PaddingConfig padding;
  int64_t low_padding[2] = {-1, -2};
  int64_t high_padding[2] = {2, -3};
  for (int i = 0; i < 2; ++i) {
    auto dimension = padding.add_dimensions();
    dimension->set_edge_padding_low(low_padding[i]);
    dimension->set_edge_padding_high(high_padding[i]);
    dimension->set_interior_padding(0);
  }
  HloInstruction* pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(BF16, {11, 5}), param, zero, padding));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);

  auto has_negative_padding = [](const HloInstruction* pad) {
    for (auto& padding_dimension : pad->padding_config().dimensions()) {
      if (padding_dimension.edge_padding_low() < 0 ||
          padding_dimension.edge_padding_high() < 0) {
        return true;
      }
    }
    return false;
  };

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Op().Is(zero))));
  EXPECT_TRUE(has_negative_padding(pad));

  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Pad(m::Parameter(0), m::Op().Is(zero)))));
  EXPECT_FALSE(
      has_negative_padding(computation->root_instruction()->operand(0)));
}

TEST_F(AlgebraicSimplifierTest, BroadcastSinking) {
  constexpr absl::string_view kModuleStr = R"(
      HloModule m

      main {
        p0 = u32[2]{0} parameter(0)
        p1 = u32[2]{0} parameter(1)
        b0 = u32[1024,1,2]{2,1,0} broadcast(p0), dimensions={2}
        b1 = u32[1024,1,2]{2,1,0} broadcast(p1), dimensions={2}
        ROOT o = u32[1024,1,2]{2,1,0} or(b0, b1)
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Broadcast(op::Or(op::Parameter(0), op::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, CanDisableBroadcastSinking) {
  // Some broadcasts can be sunk (or delayed). This test verifies that we can
  // disable this behavior when necessary.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {}), "scalar"));
  HloInstruction* broadcast =
      builder.AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::MakeShape(F32, {512, 16}), param, {}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {512, 16}), HloOpcode::kNegate, broadcast));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Negate(m::Broadcast(m::Parameter(0)))));

  // Verify that we can disable the broadcast sinking optimization.
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_sink_broadcast(false);
  AlgebraicSimplifier simplifier(opts);

  // Nothing has changed since broadcast sinking is disabled.
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, CanDisableNegativePadding) {
  // Verify that a pad instruction with negative padding is replaced with a
  // pad with non-negative padding followed by a slice.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {10, 10}), "param"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  PaddingConfig padding;
  int64_t low_padding[2] = {-1, -2};
  int64_t high_padding[2] = {2, -3};
  for (int i = 0; i < 2; ++i) {
    auto dimension = padding.add_dimensions();
    dimension->set_edge_padding_low(low_padding[i]);
    dimension->set_edge_padding_high(high_padding[i]);
    dimension->set_interior_padding(0);
  }
  HloInstruction* pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {11, 5}), param, zero, padding));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  // Verify that we can disable the negative padding optimization.
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_negative_padding_replacement(false);

  AlgebraicSimplifier simplifier(opts);

  auto has_negative_padding = [](const HloInstruction* pad) {
    for (auto& padding_dimension : pad->padding_config().dimensions()) {
      if (padding_dimension.edge_padding_low() < 0 ||
          padding_dimension.edge_padding_high() < 0) {
        return true;
      }
    }
    return false;
  };

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Op().Is(zero))));
  EXPECT_TRUE(has_negative_padding(pad));

  // Nothing has changed since the negative padding replacement is disabled.
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, TrivialInteriorPadding) {
  // Verify that a pad instruction with interior padding on one-sized
  // dimensions, removes the interior padding.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 1}), "param"));
  HloInstruction* zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  PaddingConfig padding;
  for (int i = 0; i < 2; ++i) {
    auto dimension = padding.add_dimensions();
    dimension->set_edge_padding_low(3);
    dimension->set_edge_padding_high(3);
    dimension->set_interior_padding(i * 3);
  }
  HloInstruction* pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeUtil::MakeShape(F32, {8, 7}), param, zero, padding));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);

  ASSERT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Op().Is(zero))));
  ASSERT_TRUE(HasInteriorPadding(pad->padding_config()));

  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Pad(m::Parameter(0), m::Op().Is(zero))));
  EXPECT_FALSE(
      HasInteriorPadding(computation->root_instruction()->padding_config()));
}

TEST_F(AlgebraicSimplifierTest, RemoveNoopReshape) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 3}), "param"));
  builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {2, 3}), param));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(), param);
}

TEST_F(AlgebraicSimplifierTest, RemoveNoopSlice) {
  HloComputation::Builder builder(TestName());
  const int64_t dim0 = 2;
  const int64_t dim1 = 3;
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {dim0, dim1}), "param"));
  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {dim0, dim1}), param, /*start_indices=*/{0, 0},
      /*limit_indices=*/{dim0, dim1}, /*strides=*/{1, 1}));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(0))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(), param);
}

TEST_F(AlgebraicSimplifierTest, SliceOfSliceToSlice) {
  HloComputation::Builder builder(TestName());
  const int64_t dim0 = 11;
  const int64_t dim1 = 12;
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {dim0, dim1}), "param"));
  HloInstruction* original_slice =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(F32, {dim0 - 2, dim1 - 4}), param,
          /*start_indices=*/{1, 2},
          /*limit_indices=*/{dim0 - 1, dim1 - 2}, /*strides=*/{1, 1}));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {dim0 - 5, dim1 - 9}), original_slice,
      /*start_indices=*/{2, 3},
      /*limit_indices=*/{dim0 - 3, dim1 - 6}, /*strides=*/{1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Slice(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(0))));
  EXPECT_EQ(computation->root_instruction()->slice_starts(0), 3);
  EXPECT_EQ(computation->root_instruction()->slice_starts(1), 5);
  EXPECT_EQ(computation->root_instruction()->slice_limits(0), dim0 - 2);
  EXPECT_EQ(computation->root_instruction()->slice_limits(1), dim1 - 4);
}

TEST_F(AlgebraicSimplifierTest, SliceOfBroadcastToBroadcast) {
  HloComputation::Builder builder(TestName());
  const int64_t dim0 = 11;
  const int64_t dim1 = 12;
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {dim0}), "param"));
  HloInstruction* broadcast =
      builder.AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::MakeShape(F32, {dim0, dim1}), param, {0}));
  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {dim0, dim1 - 9}), broadcast,
      /*start_indices=*/{0, 3},
      /*limit_indices=*/{dim0, dim1 - 6}, /*strides=*/{1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Broadcast(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfReshapeToReshapeOfSlice) {
  HloComputation::Builder builder(TestName());
  const int64_t dim0 = 11;
  const int64_t dim1 = 12;
  const int64_t dim2 = 13;
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {dim0 * dim1, dim2}), "param"));
  HloInstruction* original_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {dim0, dim1, dim2}), param));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {dim0 - 2, dim1, dim2}), original_reshape,
      /*start_indices=*/{0, 0, 0},
      /*limit_indices=*/{dim0 - 2, dim1, dim2}, /*strides=*/{1, 1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Slice(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfReshapeToReshapeOfSliceNonZeroStart) {
  HloComputation::Builder builder(TestName());
  const int64_t dim0 = 11;
  const int64_t dim1 = 12;
  const int64_t dim2 = 13;
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {dim0 * dim1, dim2}), "param"));
  HloInstruction* original_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {dim0, dim1, dim2}), param));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {5, dim1, dim2}), original_reshape,
      /*start_indices=*/{2, 0, 0},
      /*limit_indices=*/{7, dim1, dim2}, /*strides=*/{1, 1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
  EXPECT_TRUE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Slice(m::Parameter(0)))));
  HloInstruction* slice_inst =
      computation->root_instruction()->mutable_operand(0);
  EXPECT_EQ(slice_inst->slice_starts(0), 2 * dim1);
  EXPECT_EQ(slice_inst->slice_limits(0), 7 * dim1);
}

TEST_F(AlgebraicSimplifierTest,
       SliceOfReshapeToReshapeOfSliceNonZeroStartMisaligned) {
  // Test that misaligned non-zero start slice of reshape is not reordered.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {8, 100, 64}), "param"));
  HloInstruction* original_reshape = builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {51200}), param));
  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {3200}), original_reshape,
      /*start_indices=*/{7040},
      /*limit_indices=*/{10240}, /*strides=*/{1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest,
       SliceOfReshapeToReshapeOfSliceNonZeroStartAligned) {
  // Test that aligned non-zero start slice of reshape is successfully
  // reordered.
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {2, 28, 4, 4}), "param"));
  HloInstruction* original_reshape = builder.AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(F32, {896}), param));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {448}), original_reshape,
      /*start_indices=*/{448},
      /*limit_indices=*/{896}, /*strides=*/{1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
  EXPECT_TRUE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Slice(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfReshapeToReshapeOfSliceSqueezeDims) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 64, 64}), "param"));
  HloInstruction* original_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {64, 64}), param));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {1, 64}), original_reshape,
      /*start_indices=*/{0, 0},
      /*limit_indices=*/{1, 64}, /*strides=*/{1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
  EXPECT_TRUE(changed);

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Slice(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfReshapeUnchanged) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1, 144, 25, 1, 512}), "param"));
  HloInstruction* original_reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {3600, 512}), param));

  builder.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(F32, {960, 512}), original_reshape,
      /*start_indices=*/{0, 0},
      /*limit_indices=*/{960, 512}, /*strides=*/{1, 1}));
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Reshape(m::Parameter(0)))));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, RemoveNoopSort) {
  auto builder = HloComputation::Builder(TestName());
  auto module = CreateNewVerifiedModule();

  Shape keys_shape = ShapeUtil::MakeShape(F32, {1});
  auto keys = builder.AddInstruction(
      HloInstruction::CreateParameter(0, keys_shape, "keys"));
  TF_ASSERT_OK(MakeSortHlo(keys_shape, {keys}, 0, /*is_stable=*/false, &builder,
                           module.get())
                   .status());
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(), keys);
}

TEST_F(AlgebraicSimplifierTest, ReplaceEffectiveScalarKeyValueSortWithTuple) {
  auto builder = HloComputation::Builder(TestName());
  auto module = CreateNewVerifiedModule();

  Shape keys_shape = ShapeUtil::MakeShape(F32, {5, 0});
  Shape values_shape = ShapeUtil::MakeShape(S32, {5, 0});
  auto keys = builder.AddInstruction(
      HloInstruction::CreateParameter(0, keys_shape, "keys"));
  auto values0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, values_shape, "values0"));
  auto values1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, values_shape, "values1"));
  TF_ASSERT_OK(MakeSortHlo(ShapeUtil::MakeTupleShape(
                               {keys_shape, values_shape, values_shape}),
                           {keys, values0, values1}, 0, /*is_stable=*/false,
                           &builder, module.get())
                   .status());
  HloComputation* computation =
      module->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Op().Is(keys), m::Op().Is(values0),
                                  m::Op().Is(values1))));
}

// Test that A && True is simplified to A
TEST_F(AlgebraicSimplifierTest, AndTrue) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kAnd,
                                                      param0, const_true));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAnd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that True && A is simplified to A
TEST_F(AlgebraicSimplifierTest, AndTrue2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kAnd,
                                                      const_true, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAnd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that A && False is simplified to False
TEST_F(AlgebraicSimplifierTest, AndFalse) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kAnd,
                                                      param0, const_false));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAnd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, const_false);
}

// Test that False && A is simplified to False
TEST_F(AlgebraicSimplifierTest, AndFalse2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kAnd,
                                                      const_false, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAnd);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, const_false);
}

// Test that A || True is simplified to True
TEST_F(AlgebraicSimplifierTest, OrTrue) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0pred, HloOpcode::kOr, param0, const_true));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kOr);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, const_true);
}

// Test that True || A is simplified to True
TEST_F(AlgebraicSimplifierTest, OrTrue2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(
      HloInstruction::CreateBinary(r0pred, HloOpcode::kOr, const_true, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kOr);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, const_true);
}

// Test that A || False is simplified to A
TEST_F(AlgebraicSimplifierTest, OrFalse) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kOr,
                                                      param0, const_false));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kOr);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that False || A is simplified to A
TEST_F(AlgebraicSimplifierTest, OrFalse2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateBinary(r0pred, HloOpcode::kOr,
                                                      const_false, param0));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kOr);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that A ^ A is simplified to 0 for predicates.
TEST_F(AlgebraicSimplifierTest, XorSamePred) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[2] parameter(0)
      ROOT xor = pred[2] xor(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

// Test that A ^ A is simplified to 0 for integers.
TEST_F(AlgebraicSimplifierTest, XorSameInt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[2] parameter(0)
      ROOT xor = s32[2] xor(p0, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

// Test that xor of two distinct but identical instructions is simplified to
// 0 (the form CSE would produce, but before CSE has run).
TEST_F(AlgebraicSimplifierTest, XorIdenticalOperands) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[2] parameter(0)
      z = s32[] constant(0)
      b = s32[2] broadcast(z), dimensions={}
      ne1 = pred[2] compare(p0, b), direction=NE
      ne2 = pred[2] compare(p0, b), direction=NE
      ROOT xor = pred[2] xor(ne1, ne2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(0))));
}

// Test that xor of two identically-configured rng instructions is NOT
// simplified: they produce different values.
TEST_F(AlgebraicSimplifierTest, XorOfRngsNotSimplified) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      lo = s32[] constant(0)
      hi = s32[] constant(100)
      rng1 = s32[2] rng(lo, hi), distribution=rng_uniform
      rng2 = s32[2] rng(lo, hi), distribution=rng_uniform
      ROOT xor = s32[2] xor(rng1, rng2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// Test that A ^ False is simplified to A.
TEST_F(AlgebraicSimplifierTest, XorFalse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[2] parameter(0)
      f = pred[] constant(false)
      b = pred[2] broadcast(f), dimensions={}
      ROOT xor = pred[2] xor(p0, b)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

// Test that False ^ A is simplified to A.
TEST_F(AlgebraicSimplifierTest, XorFalse2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[2] parameter(0)
      z = s32[] constant(0)
      b = s32[2] broadcast(z), dimensions={}
      ROOT xor = s32[2] xor(b, p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

// Used for TEST_Ps that test merging (or not) of a kPad instruction into a
// convolution's Window.
struct ConvPaddingTestcase {
  ConvPaddingTestcase(absl::string_view padding,
                      absl::string_view orig_conv_window,
                      absl::string_view expected_conv_window)
      : ConvPaddingTestcase(padding, orig_conv_window, expected_conv_window,
                            /*pad_value=*/0) {}

  ConvPaddingTestcase(absl::string_view padding,
                      absl::string_view orig_conv_window,
                      absl::string_view expected_conv_window, float pad_value)
      : padding(padding),
        orig_conv_window(orig_conv_window),
        expected_conv_window(expected_conv_window),
        pad_value(pad_value) {}

  std::string ToString() const {
    return absl::StrFormat(
        "padding=%s, orig_conv_window=%s, expected_conv_window=%s, "
        "pad_value=%f",
        padding, orig_conv_window, expected_conv_window, pad_value);
  }

  std::string padding;
  std::string orig_conv_window;
  std::string expected_conv_window;
  float pad_value;
};

// ConvInputPaddingTest (and its one associated TEST_P testcase) checks that a
// computation that does
//
//   conv(pad(param0, padding=padding), param1), window=orig_conv_window
//
// gets transformed by AlgebraicSimplifier to
//
//   conv(param0, param1), window=expected_conv_window
//
// or, if expected_conv_window is the empty string, checks that
// AlgebraicSimplifier does *not* transform the original convolution.
class ConvInputPaddingTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<ConvPaddingTestcase> {};

INSTANTIATE_TEST_SUITE_P(
    ConvInputPaddingTestCases, ConvInputPaddingTest,
    ::testing::ValuesIn(std::vector<ConvPaddingTestcase>{
        // Merge this edge padding into the conv.
        {"0_0x0_0x1_1x2_2", "", "pad=1_1x2_2"},
        // Merge this edge padding with the conv's edge padding.
        {"0_0x0_0x1_2x3_4", "pad=10_10x20_20", "pad=11_12x23_24"},
        // Merge this interior-padded kPad with the unpadded conv.  The 3x6
        // interior padding gets transformed to 4x7 conv lhs dilation.
        {"0_0x0_0x1_2_3x4_5_6", "", "pad=1_2x4_5 lhs_dilate=4x7"},
        // kPad has dilation on one dim, conv has it on the other; merge them.
        {"0_0x0_0x0_0_1x0_0_0", "lhs_dilate=1x10", "lhs_dilate=2x10"},
        // kPad has dilation and edge padding on one dim, conv has them on the
        // other; merge them.
        {"0_0x0_0x0_1_1x0_0_0", "pad=0_0x3_0 lhs_dilate=1x10",
         "pad=0_1x3_0 lhs_dilate=2x10"},

        // Don't transform if the pad value is nonzero.
        {"0_0x0_0x1_1x2_2", "", "", /*pad_value=*/1},

        // We refuse to transform the following because on some dimension, one
        // of the kPad and conv has dilation and the other has some sort of
        // padding.
        {"0_0x0_0x0_0_1x0_0", "pad=1_0x0_0", ""},
        {"0_0x0_0x0_0_1x0_0", "pad=0_1x0_0", ""},
        {"0_0x0_0x0_0_1x0_0", "lhs_dilate=2x1", ""},
        {"0_0x0_0x1_0_0x0_0", "lhs_dilate=2x1", ""},
        {"0_0x0_0x0_1_0x0_0", "lhs_dilate=2x1", ""},
        {"0_0x0_0x0_0_1x0_0", "lhs_dilate=2x1", ""},

        // We can't merge feature or batch padding into the conv.
        {"1_0x0_0x0_0x0_0", "", ""},
        {"0_0x1_0x0_0x0_0", "", ""},
    }));

TEST_P(ConvInputPaddingTest, DoTest) {
  ConvPaddingTestcase testcase = GetParam();

  // It would be better to put the testcase's ToString into the test name, but
  // gUnit has constraints on what can go into test names, and any reasonable
  // implementation of ToString() seems to violate them.
  SCOPED_TRACE(testcase.ToString());

  auto builder = HloComputation::Builder(TestName());
  auto* input = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {1024, 128, 100, 100}),  // bf01
      "input"));
  auto* pad_value = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR0(testcase.pad_value)));

  PaddingConfig padding_config = ParsePaddingConfig(testcase.padding).value();
  auto* lhs_pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeInference::InferPadShape(input->shape(), pad_value->shape(),
                                    padding_config)
          .value(),
      input, pad_value, padding_config));

  auto* filter = builder.AddInstruction(HloInstruction::CreateParameter(
      1,
      ShapeUtil::MakeShape(
          F32, {lhs_pad->shape().dimensions(1), 256, 3, 3}),  // io01
      "input"));

  ConvolutionDimensionNumbers dnums =
      ParseConvolutionDimensionNumbers("bf01_io01->bf01").value();
  Window window =
      ParseWindow(absl::StrCat("size=3x3 ", testcase.orig_conv_window)).value();
  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          lhs_pad->shape(), filter->shape(),
          /*feature_group_count=*/1,
          /*batch_group_count=*/1, window, dnums,
          /*sparsity_config=*/SparsityConfig(),
          /*preferred_element_type=*/std::nullopt)
          .value(),
      {lhs_pad, filter}, /*feature_group_count=*/1, /*batch_group_count=*/1,
      window, dnums, DefaultPrecisionConfig(2), SparsityConfig()));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  if (testcase.expected_conv_window.empty()) {
    ASSERT_FALSE(simplifier.Run(module.get()).value());
  } else {
    ASSERT_TRUE(simplifier.Run(module.get()).value());
    auto* conv = module->entry_computation()->root_instruction();
    SCOPED_TRACE(module->ToString());
    ASSERT_THAT(conv,
                GmockMatch(m::Convolution(m::Parameter(), m::Parameter())));
    EXPECT_EQ(window_util::ToString(conv->window()),
              absl::StrCat("size=3x3 ", testcase.expected_conv_window));
  }
}

// Test that a pad with negative (cropping) edge padding is not folded into
// the convolution's window padding: a crop followed by window padding on the
// same side is not the sum of the two amounts.
TEST_F(AlgebraicSimplifierTest, DoNotFoldNegativePadIntoConvolution) {
  const std::string& hlo_string = R"(
HloModule test
ENTRY entry {
  input = f32[1,1,4,1] parameter(0)
  filter = f32[1,2,1,1] parameter(1)
  zero = f32[] constant(0)
  pad = f32[1,1,3,1] pad(input, zero), padding=0_0x0_0x-1_0x0_0
  ROOT conv = f32[1,1,3,1] convolution(pad, filter), window={size=1x2 pad=0_0x1_0}, dim_labels=b01f_01io->b01f
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  // Keep the negative pad instead of rewriting it into pad + slice.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_negative_padding_replacement(false);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(RunHloPass(&simplifier, module.get()).value());
}

// ConvFilterPaddingTest (and its one associated TEST_P) checks that a
// computation that does
//
//   conv(param0, pad(param1, padding=padding)), window=orig_conv_window
//
// gets transformed by AlgebraicSimplifier to
//
//   conv(param0, param1), window=expected_conv_window
//
// or, if expected_conv_window is the empty string, checks that
// AlgebraicSimplifier does *not* transform the original convolution.
class ConvFilterPaddingTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<ConvPaddingTestcase> {};

INSTANTIATE_TEST_SUITE_P(
    ConvFilterPaddingTestCases, ConvFilterPaddingTest,
    ::testing::ValuesIn(std::vector<ConvPaddingTestcase>{
        // Can only merge interior padding on the filter's spatial dimensions;
        // all
        // other paddings (edge padding and interior padding on the channel
        // dims)
        // should be rejected out of hand.
        {"1_0_0x0_0_0x0_0x0_0", "", ""},
        {"0_1_0x0_0_0x0_0x0_0", "", ""},
        {"0_0_1x0_0_0x0_0x0_0", "", ""},
        {"0_0_0x1_0_0x0_0x0_0", "", ""},
        {"0_0_0x0_1_0x0_0x0_0", "", ""},
        {"0_0_0x0_0_1x0_0x0_0", "", ""},
        {"0_0_0x0_0_0x1_0x0_0", "", ""},
        {"0_0_0x0_0_0x0_1x0_0", "", ""},
        {"0_0_0x0_0_0x0_0x1_0", "", ""},
        {"0_0_0x0_0_0x0_0x0_1", "", ""},

        // Interior padding on channel dims can be merged into the conv, so long
        // as the conv and pad don't have interior padding on the same dim.
        {"0_0x0_0x0_0_5x0_0", "", "rhs_dilate=6x1"},
        {"0_0x0_0x0_0x0_0_10", "", "rhs_dilate=1x11"},
        {"0_0x0_0x0_0_10x0_0_100", "", "rhs_dilate=11x101"},
        {"0_0x0_0x0_0_1x0_0", "rhs_dilate=1x10", "rhs_dilate=2x10"},
        {"0_0x0_0x0_0x0_0_5", "rhs_dilate=10x1", "rhs_dilate=10x6"},

        // Can't merge if for a given dim there's interior padding on both the
        // pad and conv.
        {"0_0x0_0x0_0_1x0_0", "rhs_dilate=2x10", ""},
        {"0_0x0_0x0_0x0_0_5", "rhs_dilate=10x2", ""},

        // Don't transform if the pad value is nonzero.
        {"0_0x0_0x0_0_5x0_0", "", "", /*pad_value=*/1},
    }));

TEST_P(ConvFilterPaddingTest, DoIt) {
  ConvPaddingTestcase testcase = GetParam();

  // It would be better to put the testcase's ToString into the test name, but
  // gUnit has constraints on what can go into test names, and any reasonable
  // implementation of ToString() seems to violate them.
  SCOPED_TRACE(testcase.ToString());

  auto builder = HloComputation::Builder(TestName());
  auto* pad_value = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR0(testcase.pad_value)));
  auto* filter = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {128, 256, 3, 3}),  // io01
      "input"));
  PaddingConfig padding_config = ParsePaddingConfig(testcase.padding).value();
  auto* rhs_pad = builder.AddInstruction(HloInstruction::CreatePad(
      ShapeInference::InferPadShape(filter->shape(), pad_value->shape(),
                                    padding_config)
          .value(),
      filter, pad_value, padding_config));

  auto* input = builder.AddInstruction(HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeShape(
          F32, {1024, rhs_pad->shape().dimensions(0), 100, 100}),  // bf01
      "input"));

  ConvolutionDimensionNumbers dnums =
      ParseConvolutionDimensionNumbers("bf01_io01->bf01").value();
  Window window = ParseWindow(absl::StrFormat("size=%dx%d %s",
                                              rhs_pad->shape().dimensions(2),
                                              rhs_pad->shape().dimensions(3),
                                              testcase.orig_conv_window))
                      .value();

  // Add a PrecisionConfig and check that AlgebraicSimplifier keeps it in place
  // after the transformation.
  PrecisionConfig precision_config;
  precision_config.add_operand_precision(PrecisionConfig::HIGH);
  precision_config.add_operand_precision(PrecisionConfig::HIGHEST);

  builder.AddInstruction(HloInstruction::CreateConvolve(
      ShapeInference::InferConvolveShape(
          input->shape(), rhs_pad->shape(),
          /*feature_group_count=*/1,
          /*batch_group_count=*/1, window, dnums,
          /*sparsity_config=*/SparsityConfig(),
          /*preferred_element_type=*/std::nullopt)
          .value(),
      {input, rhs_pad}, /*feature_group_count=*/1, /*batch_group_count=*/1,
      window, dnums, precision_config));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  if (testcase.expected_conv_window.empty()) {
    ASSERT_FALSE(simplifier.Run(module.get()).value());
  } else {
    ASSERT_TRUE(simplifier.Run(module.get()).value());
    auto* conv = module->entry_computation()->root_instruction();
    SCOPED_TRACE(module->ToString());
    ASSERT_THAT(conv,
                GmockMatch(m::Convolution(m::Parameter(), m::Parameter())));
    EXPECT_EQ(window_util::ToString(conv->window()),
              absl::StrFormat("size=%dx%d %s",
                              conv->operand(1)->shape().dimensions(2),
                              conv->operand(1)->shape().dimensions(3),
                              testcase.expected_conv_window));
    EXPECT_THAT(Cast<HloConvolutionInstruction>(conv)
                    ->precision_config()
                    .operand_precision(),
                ElementsAre(PrecisionConfig::HIGH, PrecisionConfig::HIGHEST));
  }
}

TEST_F(AlgebraicSimplifierTest, ConvertConvToMatmul) {
  struct ConvTestOptions {
    int in_batch = 10;
    int in_height = 2;
    int in_width = 2;
    int in_channels = 3;
    int f_width = 1;
    int f_height = 1;
    int f_output_channels = 10;
    int row_stride = 1;
    int row_padding = 0;
    int col_stride = 1;
    int col_padding = 0;
    bool input_minor_to_major_layout = false;
    bool filter_minor_to_major_layout = false;
    bool output_minor_to_major_layout = false;

    const char* dim_order = "NHWC";         // can use chars NHWC in any order.
    const char* kernel_dim_order = "HWIO";  // can use chars HWIO in any order.

    ConvTestOptions& Reset() {
      *this = ConvTestOptions();
      return *this;
    }
  };

  ConvTestOptions options;

  // Builds a convolution from <options> and runs algebraic simplification on
  // the computation. Returns a string description of the result of
  // simplification.
  auto build_and_simplify = [&]() -> std::string {
    HloComputation::Builder b(TestName());

    Window window;
    auto* f_dim_1 = window.add_dimensions();
    f_dim_1->set_size(options.f_height);
    f_dim_1->set_stride(options.row_stride);
    f_dim_1->set_padding_low(options.row_padding);
    f_dim_1->set_padding_high(options.row_padding);
    f_dim_1->set_window_dilation(1);
    f_dim_1->set_base_dilation(1);
    auto* f_dim_2 = window.add_dimensions();
    f_dim_2->set_size(options.f_width);
    f_dim_2->set_stride(options.col_stride);
    f_dim_2->set_padding_low(options.col_padding);
    f_dim_2->set_padding_high(options.col_padding);
    f_dim_2->set_window_dilation(1);
    f_dim_2->set_base_dilation(1);

    ConvolutionDimensionNumbers dnums;
    std::vector<int64_t> in_dims;
    int in_channel_idx = -1;
    // filled in later
    dnums.add_input_spatial_dimensions(-1);
    dnums.add_output_spatial_dimensions(-1);
    dnums.add_input_spatial_dimensions(-1);
    dnums.add_output_spatial_dimensions(-1);
    for (int i = 0; i < strlen(options.dim_order); ++i) {
      char ch = options.dim_order[i];
      if (ch == 'N') {
        dnums.set_input_batch_dimension(i);
        dnums.set_output_batch_dimension(i);
        in_dims.push_back(options.in_batch);
      } else if (ch == 'H') {
        dnums.set_input_spatial_dimensions(0, i);
        dnums.set_output_spatial_dimensions(0, i);
        in_dims.push_back(options.in_height);
      } else if (ch == 'W') {
        dnums.set_input_spatial_dimensions(1, i);
        dnums.set_output_spatial_dimensions(1, i);
        in_dims.push_back(options.in_width);
      } else if (ch == 'C') {
        dnums.set_input_feature_dimension(i);
        dnums.set_output_feature_dimension(i);
        in_dims.push_back(options.in_channels);
        in_channel_idx = i;
      }
    }

    std::vector<int64_t> f_dims;
    dnums.add_kernel_spatial_dimensions(-1);  // filled in later
    dnums.add_kernel_spatial_dimensions(-1);  // filled in later
    for (int i = 0; i < strlen(options.kernel_dim_order); ++i) {
      char ch = options.kernel_dim_order[i];
      if (ch == 'H') {
        dnums.set_kernel_spatial_dimensions(0, i);
        f_dims.push_back(options.f_height);
      } else if (ch == 'W') {
        dnums.set_kernel_spatial_dimensions(1, i);
        f_dims.push_back(options.f_width);
      } else if (ch == 'I') {
        dnums.set_kernel_input_feature_dimension(i);
        f_dims.push_back(options.in_channels);
      } else if (ch == 'O') {
        dnums.set_kernel_output_feature_dimension(i);
        f_dims.push_back(options.f_output_channels);
      }
    }

    auto make_shape = [](absl::Span<const int64_t> dims,
                         bool minor_to_major_layout) {
      if (minor_to_major_layout) {
        return ShapeUtil::MakeShapeWithDenseLayout(F32, dims, {0, 1, 2, 3});
      }
      return ShapeUtil::MakeShape(F32, dims);
    };
    auto in_shape = make_shape(in_dims, options.input_minor_to_major_layout);
    auto f_shape = make_shape(f_dims, options.filter_minor_to_major_layout);

    HloInstruction* input =
        b.AddInstruction(HloInstruction::CreateParameter(0, in_shape, "input"));
    HloInstruction* filter =
        b.AddInstruction(HloInstruction::CreateParameter(1, f_shape, "filter"));
    Shape out_shape = ShapeInference::InferConvolveShape(
                          in_shape, f_shape, /*feature_group_count=*/1,
                          /*batch_group_count=*/1, window, dnums,
                          /*sparsity_config=*/SparsityConfig(),
                          /*preferred_element_type=*/std::nullopt)
                          .value();
    if (options.output_minor_to_major_layout) {
      out_shape = ShapeUtil::MakeShapeWithDenseLayout(
          F32, out_shape.dimensions(), {0, 1, 2, 3});
    }

    b.AddInstruction(HloInstruction::CreateConvolve(
        out_shape, {input, filter},
        /*feature_group_count=*/1, /*batch_group_count=*/1, window, dnums,
        DefaultPrecisionConfig(2)));

    auto module = CreateNewVerifiedModule();
    auto* computation = module->AddEntryComputationWithLayouts(b.Build());

    AlgebraicSimplifierOptions simplifier_options;
    simplifier_options.set_is_layout_sensitive(true);
    AlgebraicSimplifier simplifier(simplifier_options);
    if (!simplifier.Run(module.get()).value()) {
      return "NO_CHANGE";
    }
    auto* root = computation->root_instruction();
    if (root->opcode() == HloOpcode::kBitcast &&
        root->operand(0)->opcode() == HloOpcode::kDot) {
      auto lhs_shape = root->operand(0)->operand(0)->shape();
      auto rhs_shape = root->operand(0)->operand(1)->shape();
      return absl::StrCat(absl::StrJoin(lhs_shape.dimensions(), "x"), " DOT ",
                          absl::StrJoin(rhs_shape.dimensions(), "x"));
    }
    return "UNEXPECTED CHANGE";
  };

  // Default options are the simplest case and succeed.
  options.Reset();
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());

  // Swapping dim spatial and batch order works.
  options.Reset().dim_order = "NWHC";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());
  options.Reset().dim_order = "WHNC";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());
  // Channel dimension earlier fails.
  options.Reset().dim_order = "HWCN";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().dim_order = "CHWN";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // Filtering dims spatial dims can be anywhere, since they are 1x1.
  options.Reset().kernel_dim_order = "WHIO";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());
  options.Reset().kernel_dim_order = "IWOH";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());
  options.Reset().kernel_dim_order = "IWHO";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());
  // But moving output channel before input channel fails.
  options.Reset().kernel_dim_order = "HWOI";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().kernel_dim_order = "WHOI";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().kernel_dim_order = "OWIH";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().kernel_dim_order = "OWHI";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // Combine different dim and kernel dim orders.
  options.Reset().kernel_dim_order = "IWHO";
  options.dim_order = "WHNC";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());

  // Test invalid cases from wrong filter size, strides, or padding.
  options.Reset().f_width = 2;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().f_height = 2;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().row_stride = 2;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().col_stride = 2;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().col_padding = 1;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
  options.Reset().row_padding = 1;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // The default dim_order is "NHWC". Col-major layout makes C the most major.
  options.Reset().input_minor_to_major_layout = true;
  options.output_minor_to_major_layout = true;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // The input and output have different layouts.
  options.Reset().input_minor_to_major_layout = true;
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // C is most minor, and I is more major than O.
  options.Reset().input_minor_to_major_layout = true;
  options.filter_minor_to_major_layout = true;
  options.output_minor_to_major_layout = true;
  options.dim_order = "CHWN";
  options.kernel_dim_order = "OIHW";
  EXPECT_EQ("40x3 DOT 3x10", build_and_simplify());

  // C is not the most minor dimension.
  options.Reset().input_minor_to_major_layout = true;
  options.filter_minor_to_major_layout = true;
  options.output_minor_to_major_layout = true;
  options.dim_order = "HWNC";
  options.kernel_dim_order = "OIHW";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());

  // I is more minor than O.
  options.Reset().input_minor_to_major_layout = true;
  options.filter_minor_to_major_layout = true;
  options.output_minor_to_major_layout = true;
  options.dim_order = "CHWN";
  options.kernel_dim_order = "IOHW";
  EXPECT_EQ("NO_CHANGE", build_and_simplify());
}

struct ConvTestOptions {
  int input_width = 4;
  int input_height = 2;
  int input_features = 10;
  int input_batch = 1;
  int kernel_width = 1;
  int kernel_height = 1;
  int kernel_input_channels = 1;
  int kernel_output_channels = 10;
  int feature_group_count = 10;
  absl::string_view input_order = "bf01";
  absl::string_view kernel_order = "io01";
  absl::string_view output_order = "bf01";
  PrimitiveType input_type = F32;
  PrimitiveType kernel_type = F32;
  PrimitiveType output_type = F32;
  struct WindowOptions {
    int col_stride = 1;
    int col_padding = 0;
    int col_dilation = 1;
    bool col_reversal = false;
    int row_stride = 1;
    int row_padding = 0;
    int row_dilation = 1;
    bool row_reversal = false;
  } window_options;

  std::unique_ptr<HloComputation> Build(const std::string& test_name) const {
    auto create_dimension = [](int size, int stride, int padding, int dilation,
                               bool reversal) {
      WindowDimension dim;
      dim.set_size(size);
      dim.set_stride(stride);
      dim.set_padding_low(padding);
      dim.set_padding_high(padding);
      dim.set_window_dilation(dilation);
      dim.set_base_dilation(dilation);
      dim.set_window_reversal(reversal);
      return dim;
    };
    auto vertical = create_dimension(
        kernel_height, window_options.row_stride, window_options.row_padding,
        window_options.row_dilation, window_options.row_reversal);
    auto horizontal = create_dimension(
        kernel_width, window_options.col_stride, window_options.col_padding,
        window_options.col_dilation, window_options.col_reversal);
    bool width_first = kernel_order.find('0') < kernel_order.find('1');
    Window window;
    *window.add_dimensions() = width_first ? horizontal : vertical;
    *window.add_dimensions() = width_first ? vertical : horizontal;

    auto create_shape = [this](PrimitiveType type, absl::string_view order,
                               int width, int height) {
      DimensionVector dim;
      for (char ch : order) {
        if (ch == '0') {
          dim.push_back(width);
        } else if (ch == '1') {
          dim.push_back(height);
        } else if (ch == 'f') {
          dim.push_back(input_features);
        } else if (ch == 'b') {
          dim.push_back(input_batch);
        } else if (ch == 'i') {
          dim.push_back(kernel_input_channels);
        } else if (ch == 'o') {
          dim.push_back(kernel_output_channels);
        } else {
          LOG(FATAL) << "Incorrect order value: " << ch;
        }
      }
      return ShapeUtil::MakeShape(type, dim);
    };
    Shape input_shape =
        create_shape(input_type, input_order, input_width, input_height);
    Shape kernel_shape =
        create_shape(kernel_type, kernel_order, kernel_width, kernel_height);

    ConvolutionDimensionNumbers dnums =
        ParseConvolutionDimensionNumbers(
            absl::StrCat(input_order, "_", kernel_order, "->", output_order))
            .value();
    SparsityConfig sparsity_config;
    Shape inferred_shape = ShapeInference::InferConvolveShape(
                               input_shape, kernel_shape, feature_group_count,
                               /*batch_group_count=*/1, window, dnums,
                               sparsity_config, output_type)
                               .value();

    HloComputation::Builder b(test_name);
    HloInstruction* input = b.AddInstruction(
        HloInstruction::CreateParameter(0, input_shape, "input"));
    HloInstruction* kernel = b.AddInstruction(
        HloInstruction::CreateParameter(1, kernel_shape, "kernel"));
    b.AddInstruction(HloInstruction::CreateConvolve(
        inferred_shape, {input, kernel}, feature_group_count,
        /*batch_group_count=*/1, window, dnums,
        HloHardwareIndependentTestBase::DefaultPrecisionConfig(2)));
    return b.Build();
  }
};

class ConvTestBase : public HloHardwareIndependentTestBase {
 public:
  std::unique_ptr<HloModule> Simplify(ConvTestOptions options) {
    auto module = CreateNewVerifiedModule();
    module->AddEntryComputationWithLayouts(options.Build(TestName()));
    AlgebraicSimplifierOptions simplifier_options;
    simplifier_options.set_run_to_fixed_point(false);
    AlgebraicSimplifier simplifier{simplifier_options};
    bool result = simplifier.Run(module.get()).value();
    return result ? std::move(module) : nullptr;
  }

  template <typename T>
  void ExpectSimplifyMatch(ConvTestOptions options, const T& match) {
    auto module = Simplify(std::move(options));
    ASSERT_NE(module.get(), nullptr);
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(match));
  }

  void ExpectSimplifyNoMatch(ConvTestOptions options) {
    auto module = Simplify(std::move(options));
    EXPECT_EQ(module.get(), nullptr);
  }
};

TEST_F(ConvTestBase, DefaultOptions) {
  ExpectSimplifyMatch(
      ConvTestOptions{},
      m::Multiply(m::Parameter(0), m::Broadcast(m::Reshape(m::Parameter(1)))));
}

TEST_F(ConvTestBase, FeatureDimension) {
  ExpectSimplifyNoMatch(
      ConvTestOptions{.kernel_input_channels = 2, .feature_group_count = 5});
}

TEST_F(ConvTestBase, ContractedDimension) {
  ExpectSimplifyMatch(
      ConvTestOptions{.kernel_height = 2},
      m::Reshape(m::Reduce(m::Multiply(m::Parameter(0), m::Broadcast()),
                           m::Convert(m::Constant()))));
}

TEST_F(ConvTestBase, ContractedDimensionWithWindowReversal) {
  ExpectSimplifyMatch(
      ConvTestOptions{.kernel_height = 2,
                      .window_options = {.row_reversal = true}},
      m::Reshape(m::Reduce(
          m::Multiply(m::Parameter(0),
                      m::Broadcast(m::Reshape(
                          m::Reverse(m::Parameter(1))
                              .WithPredicate([](const HloInstruction* inst) {
                                return inst->dimensions() ==
                                       std::vector<int64_t>{3};
                              })))),
          m::Convert(m::Constant()))));
}

TEST_F(ConvTestBase, TrivialDimensionWithWindowReversal) {
  ExpectSimplifyMatch(
      ConvTestOptions{
          .window_options = {.col_reversal = true, .row_reversal = true}},
      m::Multiply(m::Parameter(0), m::Broadcast(m::Reshape(m::Parameter(1)))));
}

TEST_F(ConvTestBase, InputConvert) {
  ExpectSimplifyMatch(ConvTestOptions{.input_type = F16},
                      m::Multiply(m::Convert(m::Parameter(0)),
                                  m::Broadcast(m::Reshape(m::Parameter(1)))));
}

TEST_F(ConvTestBase, KernelConvert) {
  ExpectSimplifyMatch(
      ConvTestOptions{.kernel_type = F16},
      m::Multiply(m::Parameter(0),
                  m::Broadcast(m::Reshape(m::Convert(m::Parameter(1))))));
}

TEST_F(ConvTestBase, OutputConvert) {
  ExpectSimplifyMatch(
      ConvTestOptions{.output_type = F16},
      m::Convert(m::Multiply(m::Parameter(0),
                             m::Broadcast(m::Reshape(m::Parameter(1))))));
}

TEST_F(ConvTestBase, NarrowAndMixedPrecisionSimplifyConvToMultiply) {
  struct TestCase {
    absl::string_view name;
    PrimitiveType out_type;
    PrimitiveType lhs_type;
    PrimitiveType rhs_type;
    PrimitiveType mul_type;
    PrimitiveType reduce_type;
    int width = 1;
    int feature_groups = 1;
    absl::string_view suffix = "";
  };
  constexpr PrimitiveType kNone = PRIMITIVE_TYPE_INVALID;
  constexpr absl::string_view kHi = ", operand_precision={highest,highest}";
  static constexpr TestCase kCases[] = {
      {"f32_f16_w1", F16, F32, F32, F32, kNone},
      {"f32_bf16_hi_w1", BF16, F32, F32, F32, kNone, 1, 1, kHi},
      {"bf16_f32_out_w1", F32, BF16, BF16, F32, kNone},
      {"bf16_f16_w1", F16, BF16, BF16, F32, kNone},
      {"f16_bf16_w1", BF16, F16, F16, F32, kNone},
      {"e5m2_e4m3_w1", F8E4M3FN, F8E5M2, F8E5M2, F32, kNone},
      {"e8m0_bf16_w1", F8E8M0FNU, F8E8M0FNU, BF16, F32, kNone},
      {"f32_f4_w1", F4E2M1FN, F32, F4E2M1FN, F32, kNone},
      {"bf16_same_w1", BF16, BF16, BF16, BF16, kNone},
      {"e8m0_same_w1", F8E8M0FNU, F8E8M0FNU, F8E8M0FNU, F8E8M0FNU, kNone},
      {"f64_f32_f16", F16, F64, F32, F64, kNone},
      {"s16_bf16_w1", BF16, S16, S16, F32, kNone},
      {"s32_s8_w1", S8, S32, S32, S32, kNone},
      {"u8_s8_s16_w1", S16, U8, S8, S16, kNone},
      {"pred_same_w1", PRED, PRED, PRED, PRED, kNone},
      {"pred_u1_w1", U1, PRED, PRED, S8, kNone},
      {"u8_pred_w1", PRED, U8, U8, PRED, kNone},
      {"f32_bf16_hi_w4", BF16, F32, F32, F32, F32, 4, 1, kHi},
      {"bf16_f32_out_w4", F32, BF16, BF16, F32, F32, 4},
      {"f16_same_w4", F16, F16, F16, F32, F32, 4},
      {"bf16_dw_w4", BF16, BF16, BF16, F32, F32, 4, 8,
       ", feature_group_count=8"},
      {"e4m3_same_w4", F8E4M3FN, F8E4M3FN, F8E4M3FN, F32, F32, 4},
      {"e5m2_e4m3_w4", F8E4M3FN, F8E5M2, F8E5M2, F32, F32, 4},
      {"e8m0_same_w4", F8E8M0FNU, F8E8M0FNU, F8E8M0FNU, F32, F32, 4},
      {"f4_same_w4", F4E2M1FN, F4E2M1FN, F4E2M1FN, F32, F32, 4},
      {"f64_same_w4", F64, F64, F64, F64, F64, 4},
      {"s32_s8_w4", S8, S32, S32, S32, S32, 4},
      {"pred_same_w4", PRED, PRED, PRED, PRED, PRED, 4},
      {"u1_pred_w4", PRED, U1, U1, PRED, PRED, 4},
      {"u1_pred_w256", PRED, U1, U1, PRED, PRED, 256},
      {"alg_tf32_skip", F32, F32, F32, kNone, kNone, 4, 1,
       ", algorithm=dot_tf32_tf32_f32"},
      {"alg_bf16x3_skip", F32, F32, F32, kNone, kNone, 4, 1,
       ", algorithm=dot_bf16_bf16_f32_x3"},
      {"alg_f32_ok", F32, F32, F32, F32, F32, 4, 1,
       ", algorithm=dot_f32_f32_f32"},
  };
  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    const bool should_simplify = tc.mul_type != kNone;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(absl::StrCat(
            "HloModule m\nENTRY e {\n  p0 = ",
            primitive_util::LowercasePrimitiveTypeName(tc.lhs_type), "[2,",
            tc.feature_groups, ",", tc.width, "] parameter(0)\n  p1 = ",
            primitive_util::LowercasePrimitiveTypeName(tc.rhs_type), "[",
            tc.feature_groups, ",1,", tc.width, "] parameter(1)\n  ROOT c = ",
            primitive_util::LowercasePrimitiveTypeName(tc.out_type), "[2,",
            tc.feature_groups, ",1] convolution(p0, p1), window={size=",
            tc.width, "}, dim_labels=bf0_oi0->bf0", tc.suffix, "\n}")));
    AlgebraicSimplifierOptions opts;
    opts.set_run_to_fixed_point(false);
    ASSERT_THAT(AlgebraicSimplifier(opts).Run(module.get()),
                absl_testing::IsOkAndHolds(should_simplify));
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    if (!should_simplify) {
      EXPECT_THAT(root, GmockMatch(m::Convolution()));
      continue;
    }
    auto expect_root = [&](auto inner, PrimitiveType inner_type) {
      if (inner_type == tc.out_type) {
        EXPECT_THAT(root, GmockMatch(std::move(inner)));
      } else {
        EXPECT_THAT(root,
                    GmockMatch(m::Convert(inner).WithElementType(tc.out_type)));
      }
    };
    auto mul = m::Multiply(m::Op(), m::Op()).WithElementType(tc.mul_type);
    if (tc.reduce_type == kNone) {
      expect_root(std::move(mul), tc.mul_type);
    } else {
      auto red = m::Reduce(mul, m::Op().WithElementType(tc.reduce_type))
                     .WithElementType(tc.reduce_type);
      expect_root(m::Reshape(red).WithElementType(tc.reduce_type),
                  tc.reduce_type);
    }
  }
}

TEST_F(ConvTestBase, PreservesNarrowOutputConvertBeforeUpcast) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m
ENTRY e {
  p0 = f32[2,1,4] parameter(0)
  p1 = f32[1,1,4] parameter(1)
  c = bf16[2,1,1] convolution(p0, p1), window={size=4}, dim_labels=bf0_oi0->bf0
  ROOT u = f32[2,1,1] convert(c)
}
)hlo"));
  ASSERT_THAT(
      AlgebraicSimplifier(AlgebraicSimplifierOptions{}).Run(module.get()),
      absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Convert(m::Convert(m::Reshape(m::Reduce().WithElementType(F32)))
                         .WithElementType(BF16))
              .WithElementType(F32)));
}

class ConvTestTranspose : public ConvTestBase,
                          public ::testing::WithParamInterface<const char*> {};

TEST_P(ConvTestTranspose, InputLayout) {
  ExpectSimplifyMatch(ConvTestOptions{.input_order = GetParam()},
                      m::Multiply(m::Transpose(m::Parameter(0)),
                                  m::Broadcast(m::Reshape(m::Parameter(1)))));
}

TEST_P(ConvTestTranspose, KernelLayout) {
  ExpectSimplifyMatch(
      ConvTestOptions{.kernel_order = absl::StrReplaceAll(
                          GetParam(), {{"b", "i"}, {"f", "o"}})},
      m::Multiply(m::Parameter(0),
                  m::Broadcast(m::Reshape(m::Transpose(m::Parameter(1))))));
}

TEST_P(ConvTestTranspose, OutputLayout) {
  ExpectSimplifyMatch(
      ConvTestOptions{.output_order = GetParam()},
      m::Multiply(m::Transpose(m::Parameter(0)),
                  m::Broadcast(m::Reshape(m::Transpose(m::Parameter(1))))));
}

INSTANTIATE_TEST_SUITE_P(
    ConvTestSuite, ConvTestTranspose,
    ::testing::ValuesIn({"10fb", "10bf", "1fb0", "1f0b", "1bf0", "1b0f",
                         "01fb", "01bf", "0fb1", "0f1b", "0bf1", "0b1f",
                         "fb01", "fb10", "f01b", "f0b1", "f10b", "f1b0",
                         "b01f", "b0f1", "b10f", "b1f0", "bf10"}));

class ConvTestWindow : public ConvTestBase,
                       public ::testing::WithParamInterface<ConvTestOptions> {};

TEST_P(ConvTestWindow, NoMatch) { ExpectSimplifyNoMatch(GetParam()); }

INSTANTIATE_TEST_SUITE_P(
    ConvTestSuite, ConvTestWindow,
    ::testing::ValuesIn({
        ConvTestOptions{.kernel_width = 3},
        ConvTestOptions{.kernel_height = 3},
        ConvTestOptions{.window_options = {.col_stride = 2}},
        ConvTestOptions{.window_options = {.col_padding = 1}},
        ConvTestOptions{.window_options = {.col_dilation = 2}},
        ConvTestOptions{.window_options = {.row_stride = 2}},
        ConvTestOptions{.window_options = {.row_padding = 1}},
        ConvTestOptions{.window_options = {.row_dilation = 2}},
    }));

// Test that slice(broadcast(/*scalar value*/)) simplifies to a single
// broadcast.
TEST_F(AlgebraicSimplifierTest, ScalarBroadcastToSlice) {
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* scalar_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32, "scalar_param"));

  Shape broadcast_shape = ShapeUtil::MakeShape(F32, {4, 5, 6, 7});
  HloInstruction* broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(broadcast_shape, scalar_param, {}));

  Shape slice_shape = ShapeUtil::MakeShape(F32, {2, 2, 3, 3});
  HloInstruction* slice = builder.AddInstruction(HloInstruction::CreateSlice(
      slice_shape, broadcast, {0, 1, 2, 3}, {2, 3, 5, 6}, {1, 1, 1, 1}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());

  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, slice);
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), slice_shape));

  AlgebraicSimplifier simplifier(default_options_);

  ASSERT_TRUE(simplifier.Run(module.get()).value());

  // Running simplification again should not result in any further changes.
  ASSERT_FALSE(simplifier.Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Op().Is(scalar_param))
                             .WithShapeEqualTo(&slice_shape)));
}

// Test that reshape(transpose(broadcast(/*scalar value*/))) simplifies to a
// single broadcast.
TEST_F(AlgebraicSimplifierTest, ScalarBroadcastToTransposeReshape) {
  HloComputation::Builder builder(TestName());
  HloInstruction* forty_two = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));

  Shape broadcast_shape = ShapeUtil::MakeShape(F32, {4, 5, 6});
  HloInstruction* broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(broadcast_shape, forty_two, {}));

  HloInstruction* transpose =
      builder.AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(F32, {6, 5, 4}), broadcast, {2, 1, 0}));

  Shape reshape_shape = ShapeUtil::MakeShape(F32, {30, 1, 4});
  HloInstruction* reshape = builder.AddInstruction(
      HloInstruction::CreateReshape(reshape_shape, transpose));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());

  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root, reshape);
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), reshape_shape));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Broadcast(m::Op().Is(forty_two))
                             .WithShapeEqualTo(&reshape_shape)));
}

// Test that a depth-to-space transformation expressed as
// reshape(transpose(reshape(op))) can simplify to
// reshape(concat(slice(op), ..., slice(op))).
TEST_F(AlgebraicSimplifierTest, TransposeReshapeToConcatSlice) {
  const std::string& hlo_string = R"(
HloModule TransposeReshapeDepthToSpace

ENTRY entry {
  %param = f32[8,14,14,128] parameter(0)
  %reshape.1 = f32[8,14,14,2,64] reshape(%param)
  %transpose = transpose(%reshape.1), dimensions={0,1,3,2,4}
  ROOT %reshape.2 = f32[8,28,14,64] reshape(%transpose)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  Shape result_shape = ShapeUtil::MakeShape(F32, {8, 28, 14, 64});
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Concatenate(m::Slice(m::Parameter(0)),
                                                   m::Slice(m::Parameter(0))))
                             .WithShapeEqualTo(&result_shape)));
}

// Test that the transformation above doesn't happen when disabled.
TEST_F(AlgebraicSimplifierTest, DisabledTransposeReshapeToConcatSlice) {
  const std::string& hlo_string = R"(
HloModule TransposeReshapeDepthToSpace

ENTRY entry {
  %param = f32[8,14,14,128] parameter(0)
  %reshape.1 = f32[8,14,14,2,64] reshape(%param)
  %transpose = transpose(%reshape.1), dimensions={0,1,3,2,4}
  ROOT %reshape.2 = f32[8,28,14,64] reshape(%transpose)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_rewrite_reshape_transpose_as_slice_concatenate(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(module.get()).value());

  Shape result_shape = ShapeUtil::MakeShape(F32, {8, 28, 14, 64});
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(m::Transpose(m::Reshape(m::Parameter(0))))));
}

// Test that a depth-to-space transformation expressed as
// reshape(transpose(reshape(op))) with a large number of chunks
// is not rewritten.
TEST_F(AlgebraicSimplifierTest, TransposeReshapeTooLarge) {
  const std::string& hlo_string = R"(
HloModule TransposeReshapeDepthToSpaceBig

ENTRY entry {
  %param = f32[8,14,14,128] parameter(0)
  %reshape.1 = f32[8,14,14,8,16] reshape(%param)
  %transpose = transpose(%reshape.1), dimensions={0,1,3,2,4}
  ROOT %reshape.2 = f32[8,112,14,16] reshape(%transpose)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

// Test that a reshape(transpose(reshape(op))) that does not constitute a
// depth-to-space transformation is not rewritten.
TEST_F(AlgebraicSimplifierTest, TransposeReshapeNotDepthToSpace) {
  const std::string& hlo_string = R"(
HloModule TransposeReshapeDepthToSpace

ENTRY entry {
  %param = f32[8,14,14,128] parameter(0)
  %reshape.1 = f32[8,14,14,2,64] reshape(%param)
  %transpose = transpose(%reshape.1), dimensions={0,3,1,2,4}
  ROOT %reshape.2 = f32[8,28,14,64] reshape(%transpose)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

// Test that ReduceWindow(Pad(op, x), y) can simplify to ReduceWindow(op, x).
TEST_F(AlgebraicSimplifierTest, FoldPadIntoReduceWindow) {
  const std::string& hlo_string = R"(
HloModule test
fn {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
ENTRY entry {
  param = f32[1,2,3,4] parameter(0)
  const = f32[] constant(5)
  pad = pad(param, const), padding=0_0x1_0x0_0x0_2
  ROOT r = reduce-window(pad, const), to_apply=fn, window={size=2x2x2x2 lhs_dilate=1x1x1x3 pad=10_100x10_100x10_100x10_100}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(RunHloPass(&simplifier, module.get()).value());
  // Running simplification again should not result in any further changes.
  ASSERT_FALSE(RunHloPass(&simplifier, module.get()).value());

  // Verify the result
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
  EXPECT_EQ(root->window().dimensions(0).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(1).padding_low(), 11);
  EXPECT_EQ(root->window().dimensions(2).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(3).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(0).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(1).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(2).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(3).padding_high(), 106);
}

// Test that a pad with negative (cropping) edge padding is not folded into
// ReduceWindow: a crop followed by window padding on the same side is not the
// sum of the two amounts.
TEST_F(AlgebraicSimplifierTest, DoNotFoldNegativePadIntoReduceWindow) {
  const std::string& hlo_string = R"(
HloModule test
fn {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
ENTRY entry {
  param = f32[1,2] parameter(0)
  const = f32[] constant(0)
  pad = f32[1,1] pad(param, const), padding=0_0x-1_0
  ROOT r = f32[1,1] reduce-window(pad, const), to_apply=fn, window={size=1x2 pad=0_0x1_0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  // Keep the negative pad instead of rewriting it into pad + slice.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_negative_padding_replacement(false);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(RunHloPass(&simplifier, module.get()).value());
}

// Test that ReduceWindow(Convert(Pad(op, x)), y) can simplify to
// ReduceWindow(Convert(op), x).
TEST_F(AlgebraicSimplifierTest, FoldConvertedPadIntoReduceWindow) {
  const std::string& hlo_string = R"(
HloModule test
fn {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
ENTRY entry {
  param = bf16[1,2,3,4] parameter(0)
  const = bf16[] constant(5)
  pad = pad(param, const), padding=0_0x1_0x0_0x0_2
  converted = f32[1,3,3,6] convert(pad)
  ROOT r = reduce-window(converted, const), to_apply=fn, window={size=2x2x2x2 pad=10_100x10_100x10_100x10_100}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(RunHloPass(&simplifier, module.get()).value());
  // Running simplification again should not result in any further changes.
  ASSERT_FALSE(RunHloPass(&simplifier, module.get()).value());

  // Verify the result
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::ReduceWindow(m::Convert(m::Parameter(0)),
                                               m::Constant())));
  EXPECT_EQ(root->window().dimensions(0).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(1).padding_low(), 11);
  EXPECT_EQ(root->window().dimensions(2).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(3).padding_low(), 10);
  EXPECT_EQ(root->window().dimensions(0).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(1).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(2).padding_high(), 100);
  EXPECT_EQ(root->window().dimensions(3).padding_high(), 102);
}

// Test that ReduceWindow(Convert(Pad(op, x)), y) can simplify to
// ReduceWindow(Convert(op), x) if the padding is small avoid merging.
TEST_F(AlgebraicSimplifierTest,
       FoldingConvertedPadIntoReduceWindowEnableRewriter) {
  const std::string& hlo_string = R"(
HloModule test
fn {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
ENTRY entry {
  param = bf16[32, 24575] parameter(0)
  const = bf16[] constant(5)
  pad = pad(param, const), padding=0_0x1_0
  converted = f32[32, 24576] convert(pad)
  ROOT r = reduce-window(converted, const), to_apply=fn, window={size=1x24576 pad=0_0x24575_0}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(RunHloPass(&simplifier, module.get()).value());
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::ReduceWindow(
                        m::Convert(m::Pad(m::Parameter(0), m::Constant())),
                        m::Constant())));
}

// Test that ReduceWindow(Convert(Pad(op, x)), y) can simplify to
// ReduceWindow(Convert(op), x) if the padding is large enough enable
// simplifier.
TEST_F(AlgebraicSimplifierTest,
       FoldingConvertedPadIntoReduceWindowDisableRewriter) {
  const std::string& hlo_string = R"(
HloModule test
fn {
p0 = f32[] parameter(0)
p1 = f32[] parameter(1)
ROOT add = f32[] add(p0, p1)
}
ENTRY entry {
param = bf16[32, 20096] parameter(0)
const = bf16[] constant(5)
pad = pad(param, const), padding=0_0x4480_0
converted = f32[32, 24576] convert(pad)
ROOT r = reduce-window(converted, const), to_apply=fn, window={size=1x24576 pad=0_0x24575_0}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(RunHloPass(&simplifier, module.get()).value());
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::ReduceWindow(m::Convert(m::Parameter(0)),
                                               m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ReversalOfTrivialDimensionsToBitcast) {
  HloComputation::Builder builder(TestName());
  const Shape shape = ShapeUtil::MakeShape(F32, {448, 2048, 1, 1});
  HloInstruction* a =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "a"));
  builder.AddInstruction(
      HloInstruction::CreateReverse(shape, a, /*dimensions=*/{2, 3}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(a, root);
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), shape));
}

TEST_F(AlgebraicSimplifierTest, IteratorInvalidation) {
  // Dots add computations to the parent module. Test that, when the HloModule's
  // computations are updated, then iterator invalidation doesn't occur
  // when running on subsequent computations.
  auto m = CreateNewVerifiedModule();
  Shape r1f32 = ShapeUtil::MakeShape(F32, {1});
  HloComputation::Builder builder(TestName() + ".Dot");
  HloInstruction* x =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r1f32, "x"));
  HloInstruction* y =
      builder.AddInstruction(HloInstruction::CreateParameter(1, r1f32, "y"));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_batch_dimensions(0);
  dot_dnums.add_rhs_batch_dimensions(0);
  builder.AddInstruction(HloInstruction::CreateDot(r1f32, x, y, dot_dnums,
                                                   DefaultPrecisionConfig(2)));
  std::unique_ptr<HloComputation> dot_computation(builder.Build());

  HloComputation::Builder call_builder(TestName() + ".Call");
  HloInstruction* zero = call_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({0.0f})));
  HloInstruction* one = call_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({1.0f})));
  call_builder.AddInstruction(
      HloInstruction::CreateCall(r1f32, {zero, one}, dot_computation.get()));

  m->AddEmbeddedComputation(std::move(dot_computation));
  m->AddEntryComputationWithLayouts(call_builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
}

// Test that a constant with tuple shape becomes a tuple of constants.
TEST_F(AlgebraicSimplifierTest, ConstantTupleBecomesTupleOfConstants) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  const float constant_scalar = 7.3f;
  std::initializer_list<float> constant_vector = {1.1f, 2.0f, 3.3f};
  Literal elements[] = {LiteralUtil::CreateR0<float>(constant_scalar),
                        LiteralUtil::CreateR1<float>(constant_vector)};
  Literal value = LiteralUtil::MakeTuple({&elements[0], &elements[1]});
  builder.AddInstruction(HloInstruction::CreateConstant(std::move(value)));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Tuple(m::Constant(), m::Constant())));
}

// A dynamic-slice is trivial if its start indices are all zeroes and the size
// of its input equals the size of its output.  In this case, the dynamic slice
// is equal to its input.
TEST_F(AlgebraicSimplifierTest, TrivialDynamicSlice) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  Shape shape = ShapeUtil::MakeShape(F32, {10, 100, 1000});
  std::vector<HloInstruction*> params;
  for (int i = 0; i < 3; ++i) {
    params.push_back(builder.AddInstruction(HloInstruction::CreateParameter(
        i + 1, ShapeUtil::MakeShape(U32, {}), "slice_indices")));
  }
  builder.AddInstruction(HloInstruction::CreateDynamicSlice(
      shape,
      builder.AddInstruction(
          HloInstruction::CreateParameter(0, shape, "slice_from")),
      params,
      /*slice_sizes=*/{10, 100, 1000}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Parameter()));
}

TEST_F(AlgebraicSimplifierTest, ConstantDynamicSlice) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  Shape shape = ShapeUtil::MakeShape(F32, {10, 100, 1000});
  std::vector<HloInstruction*> params;
  for (int i = 0; i < 3; ++i) {
    params.push_back(builder.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0<int32_t>(2 << (i + 1)))));
  }
  Shape ds_shape = ShapeUtil::MakeShape(F32, {2, 20, 200});
  builder.AddInstruction(HloInstruction::CreateDynamicSlice(
      ds_shape,
      builder.AddInstruction(
          HloInstruction::CreateParameter(0, shape, "operand")),
      params,
      /*slice_sizes=*/{2, 20, 200}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Slice(m::Parameter())));
}

// A dynamic-update-slice is trivial if its start indices are all zeroes and the
// size of its "update" equals the size of its output.  In this case, the
// dynamic-update-slice is equal to its update.
TEST_F(AlgebraicSimplifierTest, TrivialDynamicUpdateSlice) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  Shape full_shape = ShapeUtil::MakeShape(F32, {10, 100, 1000});
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10, 1, 1000});

  std::vector<HloInstruction*> slice_indices, update_indices;
  for (int i = 0; i < 3; ++i) {
    slice_indices.push_back(
        builder.AddInstruction(HloInstruction::CreateParameter(
            i + 1, ShapeUtil::MakeShape(U32, {}), "slice_indices")));
    update_indices.push_back(
        builder.AddInstruction(HloInstruction::CreateParameter(
            i + 5, ShapeUtil::MakeShape(U32, {}), "update_indices")));
  }
  HloInstruction* slice =
      builder.AddInstruction(HloInstruction::CreateDynamicSlice(
          slice_shape,
          builder.AddInstruction(
              HloInstruction::CreateParameter(0, full_shape, "slice_from")),
          slice_indices,
          /*slice_sizes=*/{10, 1, 1000}));

  builder.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      slice_shape,
      builder.AddInstruction(
          HloInstruction::CreateParameter(4, slice_shape, "to_update")),
      slice, update_indices));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::DynamicSlice(m::Parameter(), m::Constant(),
                                         m::Parameter(), m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, SliceOfDynamicUpdateSliceMatching) {
  constexpr absl::string_view hlo_string = R"(
HloModule SliceOfDynamicUpdateSliceMatching

ENTRY main {
  operand = f32[10,20] parameter(0)
  update = f32[3,5] parameter(1)
  c0 = s32[] constant(2)
  c1 = s32[] constant(4)
  dus = f32[10,20] dynamic-update-slice(operand, update, c0, c1)
  ROOT slice = f32[3,5] slice(dus), slice={[2:5], [4:9]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SliceOfDynamicUpdateSliceClampedMatching) {
  constexpr absl::string_view hlo_string = R"(
HloModule SliceOfDynamicUpdateSliceClampedMatching

ENTRY main {
  operand = f32[10,20] parameter(0)
  update = f32[3,5] parameter(1)
  c0 = s32[] constant(-5)
  c1 = s32[] constant(100)
  dus = f32[10,20] dynamic-update-slice(operand, update, c0, c1)
  ROOT slice = f32[3,5] slice(dus), slice={[0:3], [15:20]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SliceOfDynamicUpdateSliceSubslice) {
  constexpr absl::string_view hlo_string = R"(
HloModule SliceOfDynamicUpdateSliceSubslice

ENTRY main {
  operand = f32[10,20] parameter(0)
  update = f32[4,6] parameter(1)
  c0 = s32[] constant(2)
  c1 = s32[] constant(3)
  dus = f32[10,20] dynamic-update-slice(operand, update, c0, c1)
  ROOT slice = f32[2,3] slice(dus), slice={[3:5], [4:7]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfDynamicUpdateSliceStrided) {
  constexpr absl::string_view hlo_string = R"(
HloModule SliceOfDynamicUpdateSliceStrided

ENTRY main {
  operand = f32[10,20] parameter(0)
  update = f32[4,6] parameter(1)
  c0 = s32[] constant(2)
  c1 = s32[] constant(3)
  dus = f32[10,20] dynamic-update-slice(operand, update, c0, c1)
  ROOT slice = f32[2,6] slice(dus), slice={[2:6:2], [3:9:1]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfDynamicUpdateSliceNotMatching) {
  constexpr absl::string_view hlo_string = R"(
HloModule SliceOfDynamicUpdateSliceNotMatching

ENTRY main {
  operand = f32[10,20] parameter(0)
  update = f32[3,5] parameter(1)
  c0 = s32[] constant(2)
  c1 = s32[] constant(4)
  dus = f32[10,20] dynamic-update-slice(operand, update, c0, c1)
  ROOT slice = f32[3,5] slice(dus), slice={[1:4], [4:9]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfPadToConcatHigh) {
  constexpr absl::string_view hlo_string = R"(
HloModule DynamicUpdateSliceOfPadToConcatHigh

ENTRY main {
  x = f32[4,1] parameter(0)
  nan_val = f32[] constant(nan)
  pad = f32[4,2] pad(x, nan_val), padding=0_0x0_1
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  ROOT dus = f32[4,2] dynamic-update-slice(pad, x, c0, c1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest,
       DynamicUpdateSliceOfPadToConcatHighDifferentUpdate) {
  constexpr absl::string_view hlo_string = R"(
HloModule DynamicUpdateSliceOfPadToConcatHighDifferentUpdate

ENTRY main {
  x = f32[4,3] parameter(0)
  y = f32[4,2] parameter(1)
  zero = f32[] constant(0.0)
  pad = f32[4,5] pad(x, zero), padding=0_0x0_2
  c0 = s32[] constant(0)
  c1 = s32[] constant(3)
  ROOT dus = f32[4,5] dynamic-update-slice(pad, y, c0, c1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfPadToConcatLow) {
  constexpr absl::string_view hlo_string = R"(
HloModule DynamicUpdateSliceOfPadToConcatLow

ENTRY main {
  x = f32[4,3] parameter(0)
  y = f32[4,2] parameter(1)
  zero = f32[] constant(0.0)
  pad = f32[4,5] pad(x, zero), padding=0_0x2_0
  c0 = s32[] constant(0)
  c1 = s32[] constant(0)
  ROOT dus = f32[4,5] dynamic-update-slice(pad, y, c0, c1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(1), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfPadNotOverwritingPadding) {
  constexpr absl::string_view hlo_string = R"(
HloModule DynamicUpdateSliceOfPadNotOverwritingPadding

ENTRY main {
  x = f32[4,3] parameter(0)
  y = f32[4,1] parameter(1)
  zero = f32[] constant(0.0)
  pad = f32[4,5] pad(x, zero), padding=0_0x0_2
  c0 = s32[] constant(0)
  c1 = s32[] constant(3)
  ROOT dus = f32[4,5] dynamic-update-slice(pad, y, c0, c1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              Not(GmockMatch(m::Concatenate())));
}

// Test that two consecutive broadcasts can be merged to one.
TEST_F(AlgebraicSimplifierTest, MergeBroadcasts) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloInstruction* input_array = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({3, 4})));
  HloInstruction* inner_bcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(r2f32, input_array, {1}));
  Shape r3f32 = ShapeUtil::MakeShape(F32, {2, 2, 2});
  builder.AddInstruction(
      HloInstruction::CreateBroadcast(r3f32, inner_bcast, {0, 2}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
  EXPECT_THAT(root->dimensions(), ElementsAre(2));
}

// Test that two consecutive broadcasts can be merged to one.
TEST_F(AlgebraicSimplifierTest, MergeBroadcasts2) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 3});
  Shape r3f32 = ShapeUtil::MakeShape(F32, {2, 5, 3});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r2f32, "param0"));
  // The initial dimensions go to places 0 and 2 in the 3-dim array,
  // and to places 1 and 3 in the 4-dim array,
  HloInstruction* inner_bcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(r3f32, param0, {0, 2}));
  Shape r4f32 = ShapeUtil::MakeShape(F32, {4, 2, 5, 3});
  builder.AddInstruction(
      HloInstruction::CreateBroadcast(r4f32, inner_bcast, {1, 2, 3}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Parameter(0))));
  EXPECT_THAT(root->dimensions(), ElementsAre(1, 3));
}

// Test that a broadcast of an iota can be merged to one iota.
TEST_F(AlgebraicSimplifierTest, MergeBroadcastAndIota) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloInstruction* iota =
      builder.AddInstruction(HloInstruction::CreateIota(r2f32, 1));
  Shape r3f32 = ShapeUtil::MakeShape(F32, {2, 2, 2});
  builder.AddInstruction(HloInstruction::CreateBroadcast(r3f32, iota, {0, 2}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Iota()));
  EXPECT_EQ(Cast<HloIotaInstruction>(root)->iota_dimension(), 2);
}

// Test that a broadcast of an iota can be merged to one iota.
TEST_F(AlgebraicSimplifierTest, MergeBroadcastAndIota2) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape r3f32 = ShapeUtil::MakeShape(F32, {2, 5, 3});
  HloInstruction* iota =
      builder.AddInstruction(HloInstruction::CreateIota(r3f32, 1));
  Shape r4f32 = ShapeUtil::MakeShape(F32, {4, 2, 5, 3});
  builder.AddInstruction(
      HloInstruction::CreateBroadcast(r4f32, iota, {1, 2, 3}));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Iota()));
  EXPECT_EQ(Cast<HloIotaInstruction>(root)->iota_dimension(), 2);
}

TEST_F(AlgebraicSimplifierTest, TransposeOfDot) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[3,4,5] parameter(0)
      rhs = f32[6,3,4] parameter(1)
      dot = f32[5,6] dot(lhs,rhs), lhs_contracting_dims={0,1}, rhs_contracting_dims={1,2}, operand_precision={highest,high}
      ROOT transpose = f32[6,5] transpose(dot), dimensions={1,0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  const HloInstruction* dot;
  ASSERT_THAT(root, GmockMatch(m::Dot(&dot, m::Parameter(1), m::Parameter(0))));
  EXPECT_EQ(dot->precision_config().operand_precision()[0],
            PrecisionConfig::HIGH);
  EXPECT_EQ(dot->precision_config().operand_precision()[1],
            PrecisionConfig::HIGHEST);
}

TEST_F(AlgebraicSimplifierTest, DotAssociativeReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[2,3,4,5] parameter(0)
        b = f32[6,7,5] parameter(1)
        c = f32[4,7] parameter(2)
        inner_dot = f32[2,3,4,6,7] dot(a,b),
                    lhs_contracting_dims={3},
                    rhs_contracting_dims={2}
        ROOT outer_dot = f32[2,3,6] dot(inner_dot,c),
                         lhs_contracting_dims={2,4},
                         rhs_contracting_dims={0,1}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.5);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Parameter(0),
                                m::Dot(m::Parameter(1), m::Parameter(2)))));
}

TEST_F(AlgebraicSimplifierTest, DotLeftDotSharedBatchReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[5,150,5] parameter(0)
        b = f32[5,5,5] parameter(1)
        c = f32[5,5,5] parameter(2)

        inner = f32[5,150,5] dot(a,b),
                lhs_batch_dims={0}, lhs_contracting_dims={2},
                rhs_batch_dims={0}, rhs_contracting_dims={2}
        ROOT outer = f32[5,150,5] dot(inner,c),
                lhs_batch_dims={0}, lhs_contracting_dims={2},
                rhs_batch_dims={0}, rhs_contracting_dims={2}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.5);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Parameter(0),
                                m::Dot(m::Parameter(1), m::Parameter(2)))));
}

TEST_F(AlgebraicSimplifierTest, DotRightDotSharedBatchReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[2,3,3] parameter(0)
        b = f32[2,3,3] parameter(1)
        c = f32[2,3,16] parameter(2)

        inner = f32[2,3,16] dot(b,c),
                lhs_batch_dims={0}, lhs_contracting_dims={2},
                rhs_batch_dims={0}, rhs_contracting_dims={1}
        ROOT outer = f32[2,3,16] dot(a,inner),
                lhs_batch_dims={0}, lhs_contracting_dims={2},
                rhs_batch_dims={0}, rhs_contracting_dims={1}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.5);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Dot(m::Parameter(0), m::Parameter(1)),
                                m::Parameter(2))));
}

TEST_F(AlgebraicSimplifierTest, DotRightDotContractBatchReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      a = f32[80,38,1536] parameter(0)
      b = f32[80,38,4] parameter(1)
      c = f32[80,4,1536] parameter(2)
      inner = f32[80,38,1536] dot(b, c),
              lhs_batch_dims={0},
              lhs_contracting_dims={2},
              rhs_batch_dims={0},
              rhs_contracting_dims={1}
      ROOT outer = f32[1536,1536] dot(a, inner),
                  lhs_contracting_dims={0,1},
                  rhs_contracting_dims={0,1}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.5);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotReverseLeftReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[512,8] parameter(0)
        b = f32[8,2] parameter(1)
        reverse = f32[512,8] reverse(a), dimensions={1}
        ROOT dot = f32[512,2] dot(reverse,b),
                         lhs_contracting_dims={1},
                         rhs_contracting_dims={0}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Parameter(0), m::Reverse(m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, DotReverseRightReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[3,2048] parameter(0)
        b = f32[2048,2048] parameter(1)
        reverse = f32[2048,2048] reverse(b), dimensions={0,1}
        ROOT dot = f32[3,2048] dot(a, reverse),
                   lhs_contracting_dims={1},
                   rhs_contracting_dims={0}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Reverse(m::Parameter(0)),
                                m::Reverse(m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, DotPadLeftReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        zero = f32[] constant(0.0)
        a = f32[8,5] parameter(0)
        b = f32[10,6] parameter(1)
        pad = f32[8,10] pad(a,zero), padding=0_0x0_5
        ROOT dot = f32[8,6] dot(pad,b),
                         lhs_contracting_dims={1},
                         rhs_contracting_dims={0}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Parameter(0), m::Slice(m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, DotPadRightReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        zero = f32[] constant(0.0)
        a = f32[16,384] parameter(0)
        b = f32[128,128] parameter(1)
        pad = f32[384,384] pad(b,zero), padding=128_128x128_128
        ROOT dot = f32[16,384] dot(a,pad),
                         lhs_contracting_dims={1},
                         rhs_contracting_dims={0}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Slice(m::Parameter(0)),
                                m::Pad(m::Parameter(1), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, AssociativeReorderDotPadNonZeroOrInteriorPad) {
  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  options.set_enable_negative_padding_replacement(false);
  AlgebraicSimplifier simplifier(options);

  // Nonzero pad value on a contracting dimension must not be dropped.
  constexpr absl::string_view kNonZeroPadHlo = R"(
    HloModule nonzero_pad
    ENTRY test {
      one = f32[] constant(1.0)
      a = f32[8,5] parameter(0)
      b = f32[10,6] parameter(1)
      pad = f32[8,10] pad(a, one), padding=0_0x0_5
      ROOT dot = f32[8,6] dot(pad, b),
                 lhs_contracting_dims={1},
                 rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto nonzero_module,
                       ParseAndReturnVerifiedModule(kNonZeroPadHlo));
  EXPECT_THAT(simplifier.Run(nonzero_module.get()),
              absl_testing::IsOkAndHolds(false));

  // Negative edge padding combined with positive padding on a contracting
  // dimension must not be reordered into an invalid slice.
  constexpr absl::string_view kNegativeEdgePadHlo = R"(
    HloModule negative_edge_pad
    ENTRY test {
      zero = f32[] constant(0.0)
      a = f32[8,5] parameter(0)
      b = f32[10,6] parameter(1)
      pad = f32[8,10] pad(a, zero), padding=0_0x-1_6
      ROOT dot = f32[8,6] dot(pad, b),
                 lhs_contracting_dims={1},
                 rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto neg_edge_module,
                       ParseAndReturnVerifiedModule(kNegativeEdgePadHlo));
  EXPECT_THAT(simplifier.Run(neg_edge_module.get()),
              absl_testing::IsOkAndHolds(false));

  // Interior padding on a noncontracting dimension must be preserved in the
  // residual pad when contracting dimension padding is reordered to a slice.
  constexpr absl::string_view kInteriorPadNonContractingHlo = R"(
    HloModule interior_pad_non_contracting
    ENTRY test {
      zero = f32[] constant(0.0)
      a = f32[4,5] parameter(0)
      b = f32[20,6] parameter(1)
      pad = f32[7,20] pad(a, zero), padding=0_0_1x0_15_0
      ROOT dot = f32[7,6] dot(pad, b),
                 lhs_contracting_dims={1},
                 rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      auto interior_module,
      ParseAndReturnVerifiedModule(kInteriorPadNonContractingHlo));
  ASSERT_THAT(simplifier.Run(interior_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(interior_module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Pad(m::Parameter(0), m::Constant()),
                                m::Slice(m::Parameter(1)))));
}

// This pattern appears in translate_inference_bnmt_v15_vf_lite_execution_test
TEST_F(AlgebraicSimplifierTest, DotBroadcastLeftReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[] parameter(0)
        b = f32[1024,1024] parameter(1)
        broadcast = f32[4,8,1024] broadcast(a), dimensions={}
        ROOT dot = f32[4,8,1024] dot(broadcast,b),
                         lhs_contracting_dims={2},
                         rhs_contracting_dims={0}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Broadcast(m::Parameter(0)),
                                m::Reduce(m::Parameter(1), m::Constant()))));
}

// This pattern appears in waymo_bp_omnipath_vf_lite_execution_test
TEST_F(AlgebraicSimplifierTest, DotBroadcastRightReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[128,200,4] parameter(0)
        b = f32[128,128] parameter(1)
        broadcast = f32[128,200,128] broadcast(b), dimensions={0,2}
        ROOT dot = f32[4,128] dot(a,broadcast),
                         lhs_contracting_dims={0,1},
                         rhs_contracting_dims={0,1}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_use_associative_reordering(true);
  options.set_associative_reordering_threshold(1.1);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Reduce(m::Parameter(0), m::Constant()),
                                m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, ReduceDotReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
        a = f32[2,3,128,5] parameter(0)
        b = f32[3,5,256] parameter(1)
        inner_dot = f32[2,128,256] dot(a,b),
                    lhs_contracting_dims={1,3},
                    rhs_contracting_dims={0,1}
        c = f32[] constant(0)
        ROOT reduce = f32[2,256] reduce(inner_dot, c),
                      dimensions={1}, to_apply=add
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_raise_slice_and_reduce_through_dot(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Dot(m::Reduce(m::Parameter(0), m::ConstantScalar(0)),
                        m::Reduce(m::Parameter(1), m::ConstantScalar(0)))));
}

TEST_F(AlgebraicSimplifierTest, SliceDotReorder) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[2048,2] parameter(0)
        b = f32[2,2048] parameter(1)
        dot = f32[2048,2048] dot(a,b),
              lhs_contracting_dims={1},
              rhs_contracting_dims={0}
        ROOT slice = f32[128,2048] slice(dot), slice={[0:128],[0:2048]}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_raise_slice_and_reduce_through_dot(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Slice(m::Parameter(0)), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SliceDotReorderWithStrides) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = f32[2048,2] parameter(0)
        b = f32[2,2048] parameter(1)
        dot = f32[2048,2048] dot(a,b),
              lhs_contracting_dims={1},
              rhs_contracting_dims={0}
        ROOT slice = f32[16,256] slice(dot), slice={[0:128:8],[0:2048:8]}
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_raise_slice_and_reduce_through_dot(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Dot(m::Slice(m::Parameter(0)), m::Slice(m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest, TransposeOfBatchDot) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40]{3,2,1,0} parameter(0)
      rhs = f32[10,20,50,30]{3,2,1,0} parameter(1)
      dot = f32[10,20,40,50]{3,2,1,0} dot(lhs,rhs),
              lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
              lhs_contracting_dims={2}, rhs_contracting_dims={3},
              operand_precision={high, default}
      ROOT transpose = f32[10,20,50,40]{2,3,1,0} transpose(dot),
              dimensions={0,1,3,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* dot;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(&dot, m::Parameter(1), m::Parameter(0))));
  DotDimensionNumbers dnums = dot->dot_dimension_numbers();
  EXPECT_THAT(dnums.lhs_batch_dimensions(), ElementsAre(0, 1));
  EXPECT_THAT(dnums.rhs_batch_dimensions(), ElementsAre(0, 1));
  EXPECT_THAT(dnums.lhs_contracting_dimensions(), ElementsAre(3));
  EXPECT_THAT(dnums.rhs_contracting_dimensions(), ElementsAre(2));
  EXPECT_EQ(dot->precision_config().operand_precision()[0],
            PrecisionConfig::DEFAULT);
  EXPECT_EQ(dot->precision_config().operand_precision()[1],
            PrecisionConfig::HIGH);
}

TEST_F(AlgebraicSimplifierTest, TransposeOfBatchDimsInBatchDotCantSimplify) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40] parameter(0)
      rhs = f32[10,20,50,30] parameter(1)
      dot = dot(lhs,rhs), lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                          lhs_contracting_dims={2}, rhs_contracting_dims={3}
      ROOT transpose = transpose(dot), dimensions={1,0,3,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto options = default_options_;

  options.set_supports_non_canonical_dots(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(false));

  options.set_supports_non_canonical_dots(true);
  AlgebraicSimplifier simplifier2(options);
  ASSERT_THAT(RunHloPass(&simplifier2, module.get()),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(AlgebraicSimplifierTest, TransposeOfNonCanonicalBatchDotCantSimplify) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p0 = f32[13,11,2,3] parameter(0)
      p1 = f32[13,11,3,7,5] parameter(1)
      dot1 = dot(p0, p1), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
      dot2 = dot(p1, p0), rhs_batch_dims={0,1}, rhs_contracting_dims={3}, lhs_batch_dims={0,1}, lhs_contracting_dims={2}
      trans1 = transpose(dot1), dimensions={0,1,2,4,3}
      trans2 = transpose(dot2), dimensions={0,1,2,4,3}
      ROOT root = tuple(trans1, trans2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfTranspose) {
  // This test is without layouts so we have to set the verifier to be layout
  // insensitive.
  set_verifier_layout_sensitive(false);
  set_instruction_can_change_layout_func({});

  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[12,10,8] parameter(0)
      i0 = s32[] parameter(1)
      i1 = s32[] parameter(2)
      i2 = s32[] parameter(3)
      transpose = f32[12,8,10] transpose(param), dimensions={0,2,1}
      ROOT slice = f32[2,3,5] dynamic-slice(transpose, i0, i1, i2),
        dynamic_slice_sizes={2,3,5}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Transpose(
                        m::DynamicSlice(m::Parameter(0), m::Parameter(1),
                                        m::Parameter(3), m::Parameter(2)))));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfTrivialReshape) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[12,10,1,8] parameter(0)
      i0 = s32[] parameter(1)
      i1 = s32[] parameter(2)
      i2 = s32[] parameter(3)
      z = s32[] constant(0)
      reshape = f32[1,12,10,8] reshape(param)
      ROOT slice = f32[1,2,3,5] dynamic-slice(reshape, z, i0, i1, i2),
        dynamic_slice_sizes={1,2,3,5}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Reshape(m::DynamicSlice(
                        m::Parameter(0), m::Parameter(1), m::Parameter(2),
                        m::Constant(), m::Parameter(3)))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadLow) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[3,4] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[3,4] param, f32[] constant), padding=3_2x1_5
      ROOT slice = f32[1,1] slice(f32[8,10] pad), slice={[2:3],[0:1]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadHigh) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[3,4] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[3,4] param, f32[] constant), padding=3_2x1_5
      ROOT slice = f32[1,1] slice(f32[8,10] pad), slice={[6:7],[9:10]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadMidNonScalar) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[3,4] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[3,4] param, f32[] constant), padding=3_2x1_5
      ROOT slice = f32[1,1] slice(f32[8,10] pad), slice={[5:6],[4:5]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPad) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[3,4] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[3,4] param, f32[] constant), padding=3_2x1_5
      ROOT slice = f32[2,3] slice(f32[8,10] pad), slice={[4:6],[2:5]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Slice(m::Parameter(0))));
  EXPECT_THAT(root->slice_starts(), ElementsAre(1, 1));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadMidScalarConstant) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[3,4] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[3,4] param, f32[] constant), padding=3_2x1_5
      ROOT slice = f32[1,1] slice(f32[8,10] pad), slice={[5:6],[9:10]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadMidScalar) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param = f32[1,1] parameter(0)
      constant = f32[] constant(0.0)
      pad = f32[8,10] pad(f32[1,1] param, f32[] constant), padding=3_4x4_5
      ROOT slice = f32[1,1] slice(f32[8,10] pad), slice={[3:4],[4:5]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter()));
}

TEST_F(AlgebraicSimplifierTest, SliceOfPadSomeDimsInPadding) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY entry () -> f32[1]{0} {
      constant.val = f32[] constant(4)
      constant.pad = f32[] constant(-7)
      reshape.1 = f32[1,1,1]{2,1,0} reshape(f32[] constant.val)
      pad = f32[3,3,3]{2,1,0} pad(f32[1,1,1]{2,1,0} reshape.1, f32[] constant.pad), padding=0_2x0_2x2_0
      slice = f32[1,1,1]{2,1,0} slice(f32[3,3,3]{2,1,0} pad), slice={[0:1], [0:1], [0:1]}
      ROOT reshape.2 = f32[1]{0} reshape(f32[1,1,1]{2,1,0} slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::ConstantScalar(-7.0))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfConcatScalarInput) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param.0 = f32[2] parameter(0)
      param.1 = f32[1] parameter(1)
      param.2 = f32[3] parameter(2)
      concat = f32[6] concatenate(param.0, param.1, param.2), dimensions={0}
      ROOT slice = f32[1] slice(concat), slice={[2:3]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SliceOfConcatNonScalarInput) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param.0 = f32[2] parameter(0)
      param.1 = f32[1] parameter(1)
      param.2 = f32[3] parameter(2)
      concat = f32[6] concatenate(param.0, param.1, param.2), dimensions={0}
      ROOT slice = f32[1] slice(concat), slice={[4:5]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Slice(m::Parameter(2))));
  EXPECT_EQ(root->slice_starts(0), 1);
  EXPECT_EQ(root->slice_limits(0), 2);
}

TEST_F(AlgebraicSimplifierTest, SliceOfReduceWindowOneReduceDim) {
  constexpr absl::string_view hlo = R"(
    HloModule m
    Add.1 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT r = s32[] add(p0, p1)
    }
    ENTRY test {
      p0 = s32[2,8] parameter(0)
      c0 = s32[] constant(0)
      r = s32[2,8] reduce-window(s32[2,8] p0, s32[] c0), window={size=1x8 pad=0_0x7_0}, to_apply=Add.1
      ROOT s = s32[2,1] slice(s32[2,8] r), slice={[0:2], [7:8]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  auto root = m->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Reshape(m::Reduce(m::Parameter(0), m::Constant())
                                .WithShape(S32, {2})
                                .WithPredicate([](const HloInstruction* instr) {
                                  return instr->dimensions() ==
                                         std::vector<int64_t>({1});
                                }))
                     .WithShape(S32, {2, 1})));
}

TEST_F(AlgebraicSimplifierTest, SliceOfReduceWindowTwoReduceDims) {
  constexpr absl::string_view hlo = R"(
    HloModule m
    Add.1 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT r = s32[] add(p0, p1)
    }
    ENTRY test {
      p0 = s32[3,4,2] parameter(0)
      c0 = s32[] constant(0)
      r = s32[3,4,2] reduce-window(s32[3,4,2] p0, s32[] c0), window={size=1x4x2 pad=0_0x3_0x1_0}, to_apply=Add.1
      ROOT s = s32[3,1,1] slice(s32[3,4,2] r), slice={[0:3], [3:4], [1:2]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  auto root = m->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Reshape(m::Reduce(m::Parameter(0), m::Constant())
                                .WithShape(S32, {3})
                                .WithPredicate([](const HloInstruction* instr) {
                                  return instr->dimensions() ==
                                         std::vector<int64_t>({1, 2});
                                }))
                     .WithShape(S32, {3, 1, 1})));
}

TEST_F(AlgebraicSimplifierTest, ConcatToBroadcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p = f32[2,1,4] parameter(0)
      ROOT concat = f32[2,6,4] concatenate(p,p,p,p,p,p), dimensions={1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, BinaryConcatToBroadcast) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      p = f32[2,1,4] parameter(0)
      ROOT concat = f32[2,2,4] concatenate(p,p), dimensions={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, NegateNegate) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param.0 = f32[2] parameter(0)
      neg.0 = f32[2] negate(param.0)
      ROOT neg.1 = f32[2] negate(neg.0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, NotNot) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      param.0 = pred[2] parameter(0)
      not.0 = pred[2] not(param.0)
      ROOT not.1 = pred[2] not(not.0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, BatchDotTransposeOperands) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40] parameter(0)
      rhs = f32[10,20,50,30] parameter(1)
      lhs_t = transpose(lhs), dimensions={0,1,3,2}
      rhs_t = transpose(rhs), dimensions={0,1,3,2}
      ROOT root = dot(lhs_t, rhs_t),
                  lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                  lhs_contracting_dims={3}, rhs_contracting_dims={2},
                  operand_precision={default, high}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* dot;
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Dot(&dot, m::Parameter(1), m::Parameter(0)))));
  EXPECT_EQ(dot->precision_config().operand_precision()[0],
            PrecisionConfig::HIGH);
  EXPECT_EQ(dot->precision_config().operand_precision()[1],
            PrecisionConfig::DEFAULT);
}

TEST_F(AlgebraicSimplifierTest, BatchDotTransposeBatchDims) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,40,30] parameter(0)
      rhs = f32[10,20,30,50] parameter(1)
      lhs_t = transpose(lhs), dimensions={1,0,2,3}
      rhs_t = transpose(rhs), dimensions={1,0,2,3}
      ROOT root = dot(lhs_t, rhs_t),
                  lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                  lhs_contracting_dims={3}, rhs_contracting_dims={2},
                  operand_precision={default, high}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* dot;
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Dot(&dot, m::Parameter(0), m::Parameter(1)))));
  EXPECT_EQ(dot->precision_config().operand_precision()[0],
            PrecisionConfig::DEFAULT);
  EXPECT_EQ(dot->precision_config().operand_precision()[1],
            PrecisionConfig::HIGH);
}

TEST_F(AlgebraicSimplifierTest, BatchDotTransposeBatchDimsAndOperands) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40] parameter(0)
      rhs = f32[10,20,50,30] parameter(1)
      lhs_t = transpose(lhs), dimensions={1,0,3,2}
      rhs_t = transpose(rhs), dimensions={1,0,3,2}
      ROOT root = dot(lhs_t, rhs_t),
                  lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                  lhs_contracting_dims={3}, rhs_contracting_dims={2},
                  operand_precision={high, default}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* dot;
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Dot(&dot, m::Parameter(1), m::Parameter(0)))));
  EXPECT_EQ(dot->precision_config().operand_precision()[0],
            PrecisionConfig::DEFAULT);
  EXPECT_EQ(dot->precision_config().operand_precision()[1],
            PrecisionConfig::HIGH);
}

TEST_F(AlgebraicSimplifierTest, BatchDotTransposeNonCommutingBatchDims) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[2,3,5,7,11] parameter(0)
      rhs = f32[2,3,5,11,13] parameter(1)
      lhs_t = f32[3,2,5,7,11] transpose(lhs), dimensions={1,0,2,3,4}
      rhs_t = f32[3,2,5,11,13] transpose(rhs), dimensions={1,0,2,3,4}
      ROOT root = f32[3,5,2,7,13] dot(lhs_t, rhs_t),
                  lhs_batch_dims={0,2,1}, rhs_batch_dims={0,2,1},
                  lhs_contracting_dims={4}, rhs_contracting_dims={3}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* dot;
  ASSERT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Dot(&dot, m::Parameter(0), m::Parameter(1))
                                  .WithShape(F32, {2, 3, 5, 7, 13}))
                     .WithShape(F32, {3, 5, 2, 7, 13})));
  EXPECT_THAT(module->entry_computation()->root_instruction()->dimensions(),
              ElementsAre(1, 2, 0, 3, 4));
  EXPECT_THAT(dot->dot_dimension_numbers().lhs_batch_dimensions(),
              ElementsAre(0, 1, 2));
  EXPECT_THAT(dot->dot_dimension_numbers().rhs_batch_dimensions(),
              ElementsAre(0, 1, 2));
}

TEST_F(AlgebraicSimplifierTest, DotIsAnnotatedWithUnreducedSharding) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40] parameter(0)
      rhs = f32[10,20,50,30] parameter(1)
      lhs_t = transpose(lhs), dimensions={1,0,3,2}
      rhs_t = transpose(rhs), dimensions={1,0,3,2}
      dot = dot(lhs_t, rhs_t), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_contracting_dims={2}
      ROOT root = f32[20,10,40,50] custom-call(dot), custom_call_target="Sharding", sharding={unreduced}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={\"x\"}>]>"}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, DotIsAnnotatedWithUnreducedShardingV3) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      lhs = f32[10,20,30,40] parameter(0)
      rhs = f32[10,20,50,30] parameter(1)
      lhs_t = transpose(lhs), dimensions={1,0,3,2}
      rhs_t = transpose(rhs), dimensions={1,0,3,2}
      dot = dot(lhs_t, rhs_t), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_contracting_dims={2}
      ROOT root = f32[20,10,40,50] custom-call(dot), custom_call_target="Sharding", sharding={mesh['x'=1,'y'=2], [{}, {}, {}, {}], unreduced={'x'}}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(RunHloPass(&simplifier, module.get()),
              absl_testing::IsOkAndHolds(false));
}

struct PadReduceWindowEffectiveBroadcastCase {
  std::vector<int64_t> input_spatials;
  std::vector<int64_t> symmetric_pad_spatials;
  std::vector<int64_t> reduce_window_spatials;
  // Whether to use `B F S0 S1` form vs `B S0 S1 F` form.
  //
  // This doesn't test any different functionality but is useful for making sure
  // kBroadcast nodes are well formed.
  bool prepend_a;
  bool should_become_broadcast;

  std::string ToTestCaseName() const {
    return absl::StrCat(absl::StrJoin(input_spatials, ","), ";",
                        absl::StrJoin(symmetric_pad_spatials, ","), ";",
                        absl::StrJoin(reduce_window_spatials, ","), ";",
                        prepend_a, ";", should_become_broadcast);
  }
};

class PadReduceWindowEffectiveBroadcastTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<
          PadReduceWindowEffectiveBroadcastCase> {};

TEST_P(PadReduceWindowEffectiveBroadcastTest, DoIt) {
  auto m = CreateNewVerifiedModule();
  const auto& param = GetParam();

  // a and b are parallel bounds we can either turn into a B F S0 S1 or
  // `B S0 S1 F` kind of pattern.
  auto decorate_spatials = [&param](absl::Span<const int64_t> spatials,
                                    int64_t a, int64_t b) {
    std::vector<int64_t> result;
    if (param.prepend_a) {
      result.push_back(a);
    }
    for (int64_t s : spatials) {
      result.push_back(s);
    }
    if (!param.prepend_a) {
      result.push_back(a);
    }
    result.push_back(b);
    return result;
  };

  HloComputation::Builder builder(TestName());
  const Shape input_shape = ShapeUtil::MakeShape(
      F32, decorate_spatials(param.input_spatials, 128, 2048));
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input_shape, "input"));

  PaddingConfig padding = window_util::MakeSymmetricPadding(
      decorate_spatials(param.symmetric_pad_spatials, 0, 0));
  TF_ASSERT_OK_AND_ASSIGN(
      const Shape pad_shape,
      ShapeInference::InferPadShape(input->shape(),
                                    ShapeUtil::MakeShape(F32, {}), padding));
  HloInstruction* pad = builder.AddInstruction(HloInstruction::CreatePad(
      pad_shape, input,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0(0.0f))),
      padding));

  HloComputation* add_computation = nullptr;
  {
    HloComputation::Builder builder(TestName() + ".add");
    const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "p0"));
    HloInstruction* p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, scalar_shape, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(scalar_shape, HloOpcode::kAdd, p0, p1));
    add_computation = m->AddEmbeddedComputation(builder.Build());
  }

  Window window = window_util::MakeWindow(
      decorate_spatials(param.reduce_window_spatials, 1, 1));
  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  TF_ASSERT_OK_AND_ASSIGN(const Shape output_shape,
                          ShapeInference::InferReduceWindowShape(
                              pad->shape(), zero->shape(), window,
                              add_computation->ComputeProgramShape()));
  builder.AddInstruction(HloInstruction::CreateReduceWindow(
      output_shape, pad, zero, window, add_computation));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool run_successful, simplifier.Run(m.get()));
  ASSERT_TRUE(run_successful);
  SCOPED_TRACE(m->ToString());

  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), output_shape));

  if (param.should_become_broadcast) {
    EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Broadcast()));
  } else {
    EXPECT_THAT(computation->root_instruction(),
                GmockMatch(m::ReduceWindow(m::Op(), m::Op().Is(zero))));
  }
}

const std::vector<PadReduceWindowEffectiveBroadcastCase>&
PadReduceWindowEffectiveBroadcastCases() {
  static auto* cases = new std::vector<PadReduceWindowEffectiveBroadcastCase>{
      {/*input_spatials=*/{1, 1}, /*symmetric_pad_amount=*/{6, 6},
       /*reduce_window_spatials=*/{7, 7}, /*prepend_a=*/true,
       /*should_become_broadcast=*/true},  //
      {/*input_spatials=*/{1, 1}, /*symmetric_pad_amount=*/{6, 6},
       /*reduce_window_spatials=*/{7, 7}, /*prepend_a=*/false,
       /*should_become_broadcast=*/true},  //
      {/*input_spatials=*/{2, 2}, /*symmetric_pad_amount=*/{6, 6},
       /*reduce_window_spatials=*/{7, 7}, /*prepend_a=*/true,
       /*should_become_broadcast=*/false},  //
      {/*input_spatials=*/{1, 1}, /*symmetric_pad_amount=*/{2, 2},
       /*reduce_window_spatials=*/{2, 2}, /*prepend_a=*/true,
       /*should_become_broadcast=*/false},  //
      {/*input_spatials=*/{5, 1}, /*symmetric_pad_amount=*/{0, 2},
       /*reduce_window_spatials=*/{2, 5}, /*prepend_a=*/true,
       /*should_become_broadcast=*/false},  //
  };
  return *cases;
}

INSTANTIATE_TEST_SUITE_P(
    PadReduceWindowEffectiveBroadcastInstantiation,
    PadReduceWindowEffectiveBroadcastTest,
    ::testing::ValuesIn(PadReduceWindowEffectiveBroadcastCases()));

TEST_F(AlgebraicSimplifierTest,
       PadReduceWindowWithWindowPaddingNotEffectiveBroadcast) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[1,1] parameter(0)
  zero = s32[] constant(0)
  p = s32[5,1] pad(x, zero), padding=2_2x0_0
  ROOT rw = s32[5,1] reduce-window(p, zero), window={size=3x1 pad=2_0x0_0}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root,
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
  EXPECT_EQ(root->window().dimensions(0).padding_low(), 4);
  EXPECT_EQ(root->window().dimensions(0).padding_high(), 2);
}

TEST_F(AlgebraicSimplifierTest,
       PadReduceWindowWithPaddedLargerDimNotEffectiveBroadcast) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[5,1] parameter(0)
  zero = s32[] constant(0)
  p = s32[5,5] pad(x, zero), padding=0_0x2_2
  ROOT rw = s32[7,1] reduce-window(p, zero), window={size=1x5 pad=1_1x0_0}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
}

TEST_F(AlgebraicSimplifierTest,
       PadReduceWindowWithWindowDilationNotEffectiveBroadcast) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[1] parameter(0)
  zero = s32[] constant(0)
  p = s32[7] pad(x, zero), padding=3_3
  ROOT rw = s32[1] reduce-window(p, zero), window={size=4 rhs_dilate=2}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::ReduceWindow(m::Parameter(0), m::Constant())));
}

TEST_F(AlgebraicSimplifierTest,
       PadReduceWindowAsymmetricCoveredEffectiveBroadcast) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[1] parameter(0)
  zero = s32[] constant(0)
  p = s32[4] pad(x, zero), padding=1_2
  ROOT rw = s32[2] reduce-window(p, zero), window={size=3}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest,
       PadReduceWindowAlreadyEffectiveBroadcastWithoutFoldingPad) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[1,1] parameter(0)
  zero = s32[] constant(0)
  p = s32[5,1] pad(x, zero), padding=2_2x0_0
  ROOT rw = s32[5,4] reduce-window(p, zero), window={size=1x4 pad=0_0x3_3}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(
                  m::Reshape(m::Pad(m::Parameter(0), m::Constant())))));
}

TEST_F(AlgebraicSimplifierTest,
       PadAndReduceWindowOrthogonalEffectiveBroadcastDims) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT r = s32[] add(p0, p1)
}
ENTRY main {
  x = s32[1,1] parameter(0)
  zero = s32[] constant(0)
  p = s32[5,1] pad(x, zero), padding=2_2x0_0
  ROOT rw = s32[3,4] reduce-window(p, zero), window={size=3x4 pad=0_0x3_3}, to_apply=add
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

class BatchDotStrengthReductionTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<
          ::testing::tuple<int, int, int, PrimitiveType>> {};
TEST_P(BatchDotStrengthReductionTest, BatchDotStrengthReduction) {
  auto module = CreateNewVerifiedModule();
  int m, k, n;
  PrimitiveType element_type;
  std::tie(m, k, n, element_type) = GetParam();
  std::vector<int64_t> lhs_dims = {2, 3, 5};
  std::vector<int64_t> rhs_dims = lhs_dims;
  std::vector<int64_t> output_dims = lhs_dims;
  if (m > 0) {
    lhs_dims.push_back(m);
    output_dims.push_back(m);
  }
  if (k > 0) {
    lhs_dims.push_back(k);
    rhs_dims.push_back(k);
  }
  if (n > 0) {
    rhs_dims.push_back(n);
    output_dims.push_back(n);
  }
  Shape dot_shape = ShapeUtil::MakeShape(element_type, output_dims);
  Shape lhs_shape = ShapeUtil::MakeShape(element_type, lhs_dims);
  Shape rhs_shape = ShapeUtil::MakeShape(element_type, rhs_dims);
  HloComputation::Builder builder(TestName());

  auto lhs = builder.AddInstruction(
      HloInstruction::CreateParameter(0, lhs_shape, "lhs"));
  auto rhs = builder.AddInstruction(
      HloInstruction::CreateParameter(1, rhs_shape, "rhs"));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_batch_dimensions(0);
  dot_dnums.add_lhs_batch_dimensions(1);
  dot_dnums.add_lhs_batch_dimensions(2);
  dot_dnums.add_rhs_batch_dimensions(0);
  dot_dnums.add_rhs_batch_dimensions(1);
  dot_dnums.add_rhs_batch_dimensions(2);
  if (k > 0) {
    dot_dnums.add_lhs_contracting_dimensions(m > 0 ? 4 : 3);
    dot_dnums.add_rhs_contracting_dimensions(3);
  }
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
  const bool dot_should_be_transformed =
      m == 1 || k == 1 || n == 1 || m == -1 || k == -1 || n == -1;
  EXPECT_EQ(changed, dot_should_be_transformed);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOk());
  bool has_no_dot = true;
  for (const auto& hlo : computation->instructions()) {
    if (hlo->opcode() == HloOpcode::kDot) {
      has_no_dot = false;
      break;
    }
  }
  EXPECT_EQ(has_no_dot, dot_should_be_transformed);
}

INSTANTIATE_TEST_SUITE_P(
    BatchDotStrengthReductionTestInstantiation, BatchDotStrengthReductionTest,
    ::testing::Combine(::testing::Values(-1, 1, 2), ::testing::Values(-1, 1, 2),
                       ::testing::Values(-1, 1, 2),
                       ::testing::Values(C128, C64, F64, F32, BF16)));

TEST_F(AlgebraicSimplifierTest, CpuDotStrengthReductionVectorVector) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape lhs_shape = ShapeUtil::MakeShape(F32, {2048, 2048});
  Shape rhs_shape = ShapeUtil::MakeShape(F32, {2048, 2048});
  Shape output_shape = ShapeUtil::MakeShape(F32, {2048});

  auto lhs = builder.AddInstruction(
      HloInstruction::CreateParameter(0, lhs_shape, "lhs"));
  auto rhs = builder.AddInstruction(
      HloInstruction::CreateParameter(1, rhs_shape, "rhs"));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_batch_dimensions(0);
  dot_dnums.add_rhs_batch_dimensions(0);
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(1);

  builder.AddInstruction(HloInstruction::CreateDot(
      output_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifierOptions options = default_options_;
  options.set_executing_on_cpu(true);
  options.set_enable_dot_strength_reduction(true);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          AlgebraicSimplifier(options).Run(module.get()));
  EXPECT_TRUE(changed);

  EXPECT_THAT(computation->instructions(), ::testing::Each(Not(op::Dot())));
}

TEST_F(AlgebraicSimplifierTest, CpuDotStrengthReductionGEMV) {
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  Shape lhs_shape = ShapeUtil::MakeShape(F32, {2048, 2048});
  Shape rhs_shape = ShapeUtil::MakeShape(F32, {2048, 2048, 10});
  Shape output_shape = ShapeUtil::MakeShape(F32, {2048, 10});

  auto lhs = builder.AddInstruction(
      HloInstruction::CreateParameter(0, lhs_shape, "lhs"));
  auto rhs = builder.AddInstruction(
      HloInstruction::CreateParameter(1, rhs_shape, "rhs"));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_batch_dimensions(0);
  dot_dnums.add_rhs_batch_dimensions(0);
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(1);

  builder.AddInstruction(HloInstruction::CreateDot(
      output_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifierOptions options = default_options_;
  options.set_executing_on_cpu(true);
  options.set_enable_dot_strength_reduction(true);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          AlgebraicSimplifier(options).Run(module.get()));
  EXPECT_FALSE(changed);

  EXPECT_THAT(computation->instructions(), ::testing::Contains(op::Dot()));
}

class DotStrengthReductionTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<
          ::testing::tuple<int, int, int, bool, bool, PrimitiveType>> {};
TEST_P(DotStrengthReductionTest, DotStrengthReduction) {
  auto module = CreateNewVerifiedModule();
  int m, k, n;
  bool transpose_lhs, transpose_rhs;
  PrimitiveType element_type;
  std::tie(m, k, n, transpose_lhs, transpose_rhs, element_type) = GetParam();

  Shape dot_shape = ShapeUtil::MakeShape(element_type, {m, n});
  Shape lhs_shape = ShapeUtil::MakeShape(element_type, {m, k});
  Shape transposed_lhs_shape = ShapeUtil::MakeShape(element_type, {k, m});
  Shape rhs_shape = ShapeUtil::MakeShape(element_type, {k, n});
  Shape transposed_rhs_shape = ShapeUtil::MakeShape(element_type, {n, k});
  HloComputation::Builder builder(TestName());

  auto lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, transpose_lhs ? transposed_lhs_shape : lhs_shape, "lhs"));
  if (transpose_lhs) {
    lhs = builder.AddInstruction(
        HloInstruction::CreateTranspose(lhs_shape, lhs, {1, 0}));
  }
  auto rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, transpose_rhs ? transposed_rhs_shape : rhs_shape, "rhs"));
  if (transpose_rhs) {
    rhs = builder.AddInstruction(
        HloInstruction::CreateTranspose(rhs_shape, rhs, {1, 0}));
  }
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));
  auto computation = module->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  // First pass of algebraic simplifier will remove degenerate dimensions
  // and optimize dot(transpose(x),transpose(y))
  const bool dot_should_be_transformed = m == 1 || k == 1 || n == 1;
  const bool computation_should_be_modified =
      dot_should_be_transformed || (transpose_lhs && transpose_rhs);
  ASSERT_THAT(simplifier.Run(module.get()),
              absl_testing::IsOkAndHolds(computation_should_be_modified));
  // The second pass of algebraic simplifier will remove dots without
  // non-contracting dimensions or contracting dimensions.
  ASSERT_THAT(simplifier.Run(module.get()),
              absl_testing::IsOkAndHolds(computation_should_be_modified));
  bool has_no_dot = true;
  for (const auto& hlo : computation->instructions()) {
    if (hlo->opcode() == HloOpcode::kDot) {
      has_no_dot = false;
      break;
    }
  }
  EXPECT_EQ(has_no_dot, dot_should_be_transformed);
}

INSTANTIATE_TEST_SUITE_P(
    DotStrengthReductionTestInstantiation, DotStrengthReductionTest,
    ::testing::Combine(::testing::Values(1, 2), ::testing::Values(1, 2),
                       ::testing::Values(1, 2), ::testing::Bool(),
                       ::testing::Bool(),
                       ::testing::Values(C128, C64, F64, F32, BF16)));

struct DotOfConcatTestSpec {
  int64_t m;
  int64_t k;
  int64_t n;
};

class DotOfConcatSimplificationTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<DotOfConcatTestSpec> {};

// Test that we transform
//  dot(const, concat(A, B, C))
// to
//  add(dot(const_0, A), dot(const_1, B),  dot(const_2, C))
TEST_P(DotOfConcatSimplificationTest, ConstantLHS) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  DotOfConcatTestSpec spec = GetParam();

  ASSERT_GE(spec.k, 3);

  int64_t k0 = spec.k / 3;
  int64_t k1 = spec.k / 3;
  int64_t k2 = spec.k - k0 - k1;

  Shape lhs_shape = ShapeUtil::MakeShape(F32, {spec.m, spec.k});
  auto* lhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/spec.m, /*cols=*/spec.k)));

  Shape rhs0_shape = ShapeUtil::MakeShape(F32, {k0, spec.n});
  Shape rhs1_shape = ShapeUtil::MakeShape(F32, {k1, spec.n});
  Shape rhs2_shape = ShapeUtil::MakeShape(F32, {k2, spec.n});

  HloInstruction* rhs0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, rhs0_shape, "rhs0"));
  HloInstruction* rhs1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, rhs1_shape, "rhs1"));
  HloInstruction* rhs2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, rhs2_shape, "rhs2"));

  Shape rhs_shape = ShapeUtil::MakeShape(F32, {spec.k, spec.n});
  HloInstruction* rhs = builder.AddInstruction(
      HloInstruction::CreateConcatenate(rhs_shape, {rhs0, rhs1, rhs2}, 0));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);

  Shape dot_shape = ShapeUtil::MakeShape(F32, {spec.m, spec.n});
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), dot_shape));

  auto match_dot_0 = m::Dot(m::Slice(m::Constant()), m::Parameter(0));
  auto match_dot_1 = m::Dot(m::Slice(m::Constant()), m::Parameter(1));
  auto match_dot_2 = m::Dot(m::Slice(m::Constant()), m::Parameter(2));
  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Add(m::Add(match_dot_0, match_dot_1), match_dot_2)));
}

// Test that we transform
//  dot(concat(A, B, C), const)
// to
//  add(dot(A, const_0), dot(B, const_1),  dot(C, const_2))
TEST_P(DotOfConcatSimplificationTest, ConstantRHS) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  DotOfConcatTestSpec spec = GetParam();

  ASSERT_GE(spec.k, 4);

  int64_t k0 = spec.k / 4;
  int64_t k1 = spec.k / 4;
  int64_t k2 = spec.k / 4;
  int64_t k3 = spec.k - k0 - k1 - k2;

  Shape lhs0_shape = ShapeUtil::MakeShape(F32, {spec.m, k0});
  Shape lhs1_shape = ShapeUtil::MakeShape(F32, {spec.m, k1});
  Shape lhs2_shape = ShapeUtil::MakeShape(F32, {spec.m, k2});
  Shape lhs3_shape = ShapeUtil::MakeShape(F32, {spec.m, k3});

  HloInstruction* lhs0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, lhs0_shape, "lhs0"));
  HloInstruction* lhs1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, lhs1_shape, "lhs1"));
  HloInstruction* lhs2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, lhs2_shape, "lhs2"));
  HloInstruction* lhs3 = builder.AddInstruction(
      HloInstruction::CreateParameter(3, lhs3_shape, "lhs3"));

  Shape lhs_shape = ShapeUtil::MakeShape(F32, {spec.m, spec.k});
  HloInstruction* lhs =
      builder.AddInstruction(HloInstruction::CreateConcatenate(
          lhs_shape, {lhs0, lhs1, lhs2, lhs3}, 1));

  Shape rhs_shape = ShapeUtil::MakeShape(F32, {spec.k, spec.n});
  auto* rhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/spec.k, /*cols=*/spec.n)));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);

  Shape dot_shape = ShapeUtil::MakeShape(F32, {spec.m, spec.n});
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, lhs, rhs, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), dot_shape));

  auto match_dot_0 = m::Dot(m::Parameter(0), m::Slice(m::Constant()));
  auto match_dot_1 = m::Dot(m::Parameter(1), m::Slice(m::Constant()));
  auto match_dot_2 = m::Dot(m::Parameter(2), m::Slice(m::Constant()));
  auto match_dot_3 = m::Dot(m::Parameter(3), m::Slice(m::Constant()));
  EXPECT_THAT(
      computation->root_instruction(),
      GmockMatch(m::Add(m::Add(m::Add(match_dot_0, match_dot_1), match_dot_2),
                        match_dot_3)));
}

DotOfConcatTestSpec kDotOfConcatTestSpecs[] = {
    {/*m=*/3, /*k=*/9, /*n=*/3},    //
    {/*m=*/3, /*k=*/20, /*n=*/3},   //
    {/*m=*/1, /*k=*/18, /*n=*/5},   //
    {/*m=*/20, /*k=*/20, /*n=*/1},  //
    {/*m=*/1, /*k=*/16, /*n=*/1},   //
};

TEST_F(DotOfConcatSimplificationTest, ConcatIntoScalarDot) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param0 = f32[4] parameter(0)
      param1 = f32[1] parameter(1)
      constant = f32[5] constant({-0.38, 0.07, -0.62, 0.66, 0.20})
      concat = f32[5] concatenate(param0, param1), dimensions={0}
      ROOT dot = f32[] dot(concat, constant), lhs_contracting_dims={0},
                                              rhs_contracting_dims={0}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_dot_strength_reduction(false);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

TEST_F(DotOfConcatSimplificationTest, UnnestConcatenate) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[2,10] parameter(0)
      p1 = f32[3,10] parameter(1)
      p2 = f32[4,10] parameter(2)
      c0 = f32[5,10] concatenate(p0, p1), dimensions={0}
      ROOT c1 = f32[9,10] concatenate(c0, p2), dimensions={0}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(RunHloPass(&simplifier, m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1),
                                        m::Parameter(2))));
}

// Test that DynamicUpdateSlice update param with any dimension equal to zero
// gets removed.
TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceZeroUpdate) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  const Shape dslice_shape = ShapeUtil::MakeShape(F32, {10});
  HloInstruction* const operand = builder.AddInstruction(
      HloInstruction::CreateParameter(0, dslice_shape, "operand"));
  const Shape update_shape = ShapeUtil::MakeShape(F32, {0});
  HloInstruction* const update = builder.AddInstruction(
      HloInstruction::CreateParameter(1, update_shape, "update"));
  HloInstruction* const start_indices = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>({})));
  builder.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      dslice_shape, operand, update,
      std::initializer_list<HloInstruction*>({start_indices})));
  const HloComputation* const computation =
      m->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(computation->root_instruction(), operand);
}

// Test that dynamic-update-slice with a scalar broadcast becomes a pad.
TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfBroadcastToPad) {
  constexpr absl::string_view hlo_string = R"(
HloModule AddBroadcastZeroWithDynamicSlice

ENTRY AddBroadcastZeroWithDynamicSlice {
  param0 = f32[1800,12,512]{2,1,0} parameter(0)
  constant = f32[] constant(0)
  broadcast = f32[1800,12,512]{2,1,0} broadcast(constant), dimensions={}
  param1 = f32[1,12,512]{2,1,0} parameter(1)
  constant.1 = s32[] constant(0)
  dynamic-update-slice = f32[1800,12,512]{2,1,0} dynamic-update-slice(broadcast, param1, constant.1, constant.1, constant.1)
  ROOT add = f32[1800,12,512]{2,1,0} add(param0, dynamic-update-slice)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root->opcode(), HloOpcode::kAdd);
  EXPECT_THAT(root->operand(1)->opcode(), HloOpcode::kPad);
}

// Test that dynamic-update-slice with a scalar broadcast does not become a pad
// if the dynamic-update-slice is for host memory offload.
TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfBroadcastToPadHostOffload) {
  const std::string hlo_string = absl::StrFormat(
      R"(
HloModule DynamicUpdateSliceOfBroadcastToPadHostOffload

ENTRY DynamicUpdateSliceOfBroadcastToPadHostOffload {
  constant_bf16_0 = bf16[] constant(0)
  broadcast_0 = bf16[56,2,2048,2,128] broadcast(constant_bf16_0), dimensions={}
  param_0 = bf16[1,2,2048,2,128] parameter(0)
  custom_call = bf16[1,2,2048,2,128] custom-call(param_0), custom_call_target="%s"
  constant_s32_0 = s32[] constant(0)
  ROOT dynamic_update_slice = bf16[56,2,2048,2,128] dynamic-update-slice(broadcast_0, custom_call, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0)
}
)",
      memory_annotations::kMoveToHostCustomCallTarget);
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  // Look for the following pattern:
  // constant(0)   param(0)
  //      |           |
  // broadcast   custom-call  constant(0)
  //      |           |      /
  //      |           |     /
  //      |           |    /
  //      |           |   /
  //      |           |  /
  // dynamic-update-slice
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::DynamicUpdateSlice(
          m::Broadcast(m::ConstantScalar(0)),
          m::CustomCall({memory_annotations::kMoveToHostCustomCallTarget},
                        m::Parameter(0)),
          m::ConstantScalar(0), m::ConstantScalar(0), m::ConstantScalar(0),
          m::ConstantScalar(0), m::ConstantScalar(0))));
}

// Test that dynamic-update-slice with a scalar broadcast does not become a pad
// if the dynamic-update-slice is for host memory offload. Also disable
// optimization if there is a reshape between the custom-call and the
// dynamic-update-slice.
TEST_F(AlgebraicSimplifierTest,
       DynamicUpdateSliceOfBroadcastToPadHostOffloadWithReshape) {
  const std::string hlo_string = absl::StrFormat(
      R"(
HloModule DynamicUpdateSliceOfBroadcastToPadHostOffloadWithReshape

ENTRY DynamicUpdateSliceOfBroadcastToPadHostOffloadWithReshape {
  constant_bf16_0 = bf16[] constant(0)
  broadcast_0 = bf16[56,2,2048,2,128] broadcast(constant_bf16_0), dimensions={}
  param_0 = bf16[2,2048,2,128] parameter(0)
  custom_call = bf16[2,2048,2,128] custom-call(param_0), custom_call_target="%s"
  reshape = bf16[1,2,2048,2,128] reshape(custom_call)
  constant_s32_0 = s32[] constant(0)
  ROOT dynamic_update_slice = bf16[56,2,2048,2,128] dynamic-update-slice(broadcast_0, reshape, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0)
}
)",
      memory_annotations::kMoveToHostCustomCallTarget);
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  // Look for the following pattern:
  //              param(0)
  //                  |
  // constant(0)  custom-call
  //      |           |
  // broadcast    reshape   constant(0)
  //      |           |     /
  //      |           |    /
  //      |           |   /
  //      |           |  /
  // dynamic-update-slice
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::DynamicUpdateSlice(
          m::Broadcast(m::ConstantScalar(0)),
          m::Reshape(
              m::CustomCall({memory_annotations::kMoveToHostCustomCallTarget},
                            m::Parameter(0))),
          m::ConstantScalar(0), m::ConstantScalar(0), m::ConstantScalar(0),
          m::ConstantScalar(0), m::ConstantScalar(0))));
}

// Test that dynamic-update-slice with a scalar broadcast does not become a pad
// if the dynamic-update-slice is for host memory offload. Also disable
// optimization if there is a bitcast between the custom-call and the
// dynamic-update-slice.
TEST_F(AlgebraicSimplifierTest,
       DynamicUpdateSliceOfBroadcastToPadHostOffloadWithBitcast) {
  const std::string hlo_string = absl::StrFormat(
      R"(
HloModule DynamicUpdateSliceOfBroadcastToPadHostOffloadWithBitcast

ENTRY DynamicUpdateSliceOfBroadcastToPadHostOffloadWithBitcast {
  constant_bf16_0 = bf16[] constant(0)
  broadcast_0 = bf16[56,2,2048,2,128] broadcast(constant_bf16_0), dimensions={}
  param_0 = bf16[2,2048,2,128] parameter(0)
  custom_call = bf16[2,2048,2,128] custom-call(param_0), custom_call_target="%s"
  bitcast = bf16[1,2,2048,2,128] bitcast(custom_call)
  constant_s32_0 = s32[] constant(0)
  ROOT dynamic_update_slice = bf16[56,2,2048,2,128] dynamic-update-slice(broadcast_0, bitcast, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0)
}
)",
      memory_annotations::kMoveToHostCustomCallTarget);
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  // Look for the following pattern:
  //              param(0)
  //                  |
  // constant(0)  custom-call
  //      |           |
  // broadcast    bitcast   constant(0)
  //      |           |     /
  //      |           |    /
  //      |           |   /
  //      |           |  /
  // dynamic-update-slice
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::DynamicUpdateSlice(
          m::Broadcast(m::ConstantScalar(0)),
          m::Bitcast(
              m::CustomCall({memory_annotations::kMoveToHostCustomCallTarget},
                            m::Parameter(0))),
          m::ConstantScalar(0), m::ConstantScalar(0), m::ConstantScalar(0),
          m::ConstantScalar(0), m::ConstantScalar(0))));
}

// Test that dynamic-update-slice with a scalar broadcast does not become a pad
// if the dynamic-update-slice is for host memory offload. Also disable
// optimization if there are multiple formatting ops between the custom-call and
// the dynamic-update-slice.
TEST_F(AlgebraicSimplifierTest,
       DynamicUpdateSliceOfBroadcastToPadHostOffloadMultiLevel) {
  const std::string hlo_string = absl::StrFormat(
      R"(
HloModule DynamicUpdateSliceOfBroadcastToPadHostOffloadMultiLevel

ENTRY DynamicUpdateSliceOfBroadcastToPadHostOffloadMultiLevel {
  constant_bf16_0 = bf16[] constant(0)
  broadcast_0 = bf16[56,2,2048,2,128]{4,3,2,1,0} broadcast(constant_bf16_0), dimensions={}
  param_0 = bf16[2,2048,2,128]{1,2,3,0} parameter(0)
  custom_call = bf16[2,2048,2,128]{1,2,3,0} custom-call(param_0), custom_call_target="%s"
  copy = bf16[2,2048,2,128]{3,2,1,0} copy(custom_call)
  bitcast = bf16[1,2,2048,2,128]{4,3,2,1,0} bitcast(copy)
  constant_s32_0 = s32[] constant(0)
  ROOT dynamic_update_slice = bf16[56,2,2048,2,128]{4,3,2,1,0} dynamic-update-slice(broadcast_0, bitcast, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0, constant_s32_0)
}
)",
      memory_annotations::kMoveToHostCustomCallTarget);
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  // Look for the following pattern:
  //              param(0)
  //                  |
  // constant(0)  custom-call
  //      |           |
  //      |         copy
  //      |           |
  // broadcast    bitcast   constant(0)
  //      |           |     /
  //      |           |    /
  //      |           |   /
  //      |           |  /
  // dynamic-update-slice
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::DynamicUpdateSlice(
          m::Broadcast(m::ConstantScalar(0)),
          m::Bitcast(m::Copy(
              m::CustomCall({memory_annotations::kMoveToHostCustomCallTarget},
                            m::Parameter(0)))),
          m::ConstantScalar(0), m::ConstantScalar(0), m::ConstantScalar(0),
          m::ConstantScalar(0), m::ConstantScalar(0))));
}

// Test of dynamic-update-slice with dims where update and result have the same
// size so we can replace indices to 0.
TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceTrivialIndices) {
  constexpr absl::string_view hlo_string = R"(
HloModule DynamicUpdateSliceTrivialIndices

ENTRY DynamicUpdateSliceTrivialIndices {
  param0 = f32[1800,12,512] parameter(0)
  param1 = f32[1,12,512] parameter(1)
  param2 = u32[] parameter(2)
  ROOT dynamic-update-slice = f32[1800,12,512] dynamic-update-slice(
    param0, param1, param2, param2, param2)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite\n" << module->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice(m::Parameter(0), m::Parameter(1),
                                               m::Parameter(2), m::Constant(),
                                               m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, AddDynamicUpdateSliceToAddSlice) {
  constexpr absl::string_view hlo_string = R"(
HloModule AddDynamicUpdateSliceToAddSlice

ENTRY AddDynamicUpdateSliceToAddSlice {
  param0 = f32[1,4,12,512,1,1] parameter(0)
  constant = f32[] constant(0)
  broadcast = f32[4,12,512] broadcast(constant), dimensions={}
  param1 = f32[1,12,512] parameter(1)
  param2 = s32[] parameter(2)
  constant.1 = s32[] constant(0)
  dynamic-update-slice = f32[4,12,512] dynamic-update-slice(
    broadcast, param1, param2, constant.1, constant.1)
  reshape = f32[1,4,12,512,1,1] reshape(dynamic-update-slice)
  ROOT add = f32[1,4,12,512,1,1] add(param0, reshape)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite reshape\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite to add slice\n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::DynamicUpdateSlice(
          m::Parameter(0),
          m::Add(m::DynamicSlice(m::Parameter(0), m::Constant(),
                                 m::Parameter(2), m::Constant(), m::Constant(),
                                 m::Constant(), m::Constant()),
                 m::Reshape(m::Parameter(1))),
          m::Constant(), m::Parameter(2), m::Constant(), m::Constant(),
          m::Constant(), m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, AddDynamicUpdateSliceToAddSliceOnLhs) {
  constexpr absl::string_view hlo_string = R"(
HloModule AddDynamicUpdateSliceToAddSlice

ENTRY AddDynamicUpdateSliceToAddSlice {
  param0 = f32[4,12,512] parameter(0)
  constant = f32[] constant(0)
  broadcast = f32[4,12,512] broadcast(constant), dimensions={}
  param1 = f32[1,12,512] parameter(1)
  param2 = s32[] parameter(2)
  constant.1 = s32[] constant(0)
  dynamic-update-slice = f32[4,12,512] dynamic-update-slice(
    broadcast, param1, param2, constant.1, constant.1)
  ROOT add = f32[4,12,512] add(dynamic-update-slice, param0)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite to add slice\n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::DynamicUpdateSlice(
                        m::Parameter(0),
                        m::Add(m::DynamicSlice(m::Parameter(0), m::Parameter(2),
                                               m::Constant(), m::Constant()),
                               m::Parameter(1)),
                        m::Parameter(2), m::Constant(), m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ScalarMultiplyReduction) {
  constexpr absl::string_view hlo_string = R"(
HloModule ConstScalarMultiply
ENTRY ConstScalarMultiply {
  param0 = f32[16,512,4096]{2,1,0} parameter(0)
  constant.0 = f32[] constant(0.5)
  broadcast.0 = f32[16,512,4096] broadcast(constant.0), dimensions={}
  multiply.0 = f32[16,512,4096]{2,1,0} multiply(param0, broadcast.0)
  param1 = f32[16,512,4096]{2,1,0} parameter(1)
  multiply.1 = f32[16,512,4096]{2,1,0} multiply(multiply.0, param1)
  param2 = f32[16,512,1024]{2,1,0} parameter(2)
  constant.1 = f32[] constant(1.109)
  broadcast.1 = f32[16,512,1024] broadcast(constant.1), dimensions={}
  multiply.2 = f32[16,512,1024]{2,1,0} multiply(param2, broadcast.1)
  ROOT convolution = f32[4096,1024,1]{1,0,2} convolution(multiply.1, multiply.2), window={size=16}, dim_labels=0fb_0io->bf0
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_scalar_multiply_reduction(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  auto root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kMultiply);
  EXPECT_THAT(root,
              GmockMatch(m::MultiplyAnyOrder(
                  m::Op(), m::Broadcast(m::ConstantScalar(0.5f * 1.109f)))));
}

TEST_F(AlgebraicSimplifierTest, ScalarMultiplyReductionMultiUser) {
  constexpr absl::string_view hlo_string = R"(
HloModule ConstScalarMultiply
ENTRY ConstScalarMultiply {
  param0 = f32[16,512,1024] parameter(0)
  param1 = f32[4096,1024,1] parameter(1)
  convolution = f32[16,512,4096] convolution(param0, param1), window={size=1}, dim_labels=0bf_oi0->0bf
  constant.1 = f32[] constant(0.5)
  broadcast.1 = f32[16,512,4096] broadcast(constant.1), dimensions={}
  multiply.1 = f32[16,512,4096] multiply(convolution, broadcast.1)
  param2 = f32[16,512,4096] parameter(2)
  multiply.2 = f32[16,512,4096] multiply(convolution, param2)
  ROOT add.1 = f32[16,512,4096] add(multiply.1, multiply.2)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_scalar_multiply_reduction(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(DotOfConcatSimplificationTest, DotOfConcatRank3LhsRank1Rhs) {
  const char* hlo_string = R"(
HloModule m
ENTRY e {
  p0 = f32[10,4,2] parameter(0)
  p1 = f32[10,4,1] parameter(1)
  concat = f32[10,4,3] concatenate(p0, p1), dimensions={2}
  rhs = f32[3] constant({0.5, 0.5, 0.1})
  ROOT dot = f32[10,4] dot(concat, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  // workaround to induce the same path shardy takes
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_dot_strength_reduction(false);

  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&simplifier, module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Concatenate(), m::Constant())));
}

INSTANTIATE_TEST_SUITE_P(DotOfConcatSimplificationTestInstantiation,
                         DotOfConcatSimplificationTest,
                         ::testing::ValuesIn(kDotOfConcatTestSpecs));

struct DotOfGatherTestSpec {
  int64_t m;
  int64_t k;
  int64_t n;
  int s;  // start index for dynamic slice on the non-contracting dimension
  int64_t lcd;  // left contracting dimension
  int64_t rcd;  // right contracting dimension
  bool neg;     // is negative testcase
};

class DotOfGatherSimplificationTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<DotOfGatherTestSpec> {};

// input: dot(DS(ctA), ctB))
// where DS(ctA) = DS({M x K}, {s, 0}, {1, K}) and ctB = {K x N}.
// => input dimensions: dot({1 x K}, {K x N}) => {1 x N}.
// output: DS(dot(ctA, ctB))
// => output dimensions: DS ({M x N}, {s, 0}, {1, N}) => {1 x N}.
TEST_P(DotOfGatherSimplificationTest, ConstantRHS) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  DotOfGatherTestSpec spec = GetParam();

  ASSERT_LE(spec.s, spec.m);

  // For negative tests, increase k of the dynamic slice argument to prevent the
  // optimization (constants ctA, ctB must have equal contracting dimensions).
  int64_t k_increase = spec.neg ? 5 : 0;
  int64_t lhs_rows = (spec.lcd == 0) ? (spec.k + k_increase) : spec.m;
  int64_t lhs_cols = (spec.lcd == 0) ? spec.m : (spec.k + k_increase);
  Shape lhs_shape = ShapeUtil::MakeShape(F32, {lhs_rows, lhs_cols});
  auto* lhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/lhs_rows,
          /*cols=*/lhs_cols)));

  int32_t start_row = (spec.lcd == 0) ? 0 : spec.s;
  int32_t start_col = (spec.lcd == 0) ? spec.s : 0;
  std::vector<HloInstruction*> start_indices = {
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(start_row))),
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(start_col)))};
  int64_t slice_row_size = (spec.lcd == 0) ? spec.k : 1;
  int64_t slice_col_size = (spec.lcd == 0) ? 1 : spec.k;
  std::vector<int64_t> slice_sizes = {slice_row_size, slice_col_size};
  Shape ds_shape = ShapeUtil::MakeShape(F32, slice_sizes);
  auto* ds = builder.AddInstruction(HloInstruction::CreateDynamicSlice(
      ds_shape, lhs, start_indices, slice_sizes));

  int64_t rhs_rows = (spec.rcd == 0) ? spec.k : spec.n;
  int64_t rhs_cols = (spec.rcd == 0) ? spec.n : spec.k;
  Shape rhs_shape = ShapeUtil::MakeShape(F32, {rhs_rows, rhs_cols});
  auto* rhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/rhs_rows,
          /*cols=*/rhs_cols)));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(spec.lcd);
  dot_dnums.add_rhs_contracting_dimensions(spec.rcd);

  int64_t dot_row_size = 1;
  int64_t dot_col_size = spec.n;
  Shape dot_shape = ShapeUtil::MakeShape(F32, {dot_row_size, dot_col_size});
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, ds, rhs, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), dot_shape));

  if (spec.neg) {
    EXPECT_NE(computation->root_instruction()->opcode(),
              HloOpcode::kDynamicSlice);
  } else {
    EXPECT_THAT(computation->root_instruction(),
                GmockMatch(m::DynamicSlice(m::Dot(m::Constant(), m::Constant()),
                                           m::Constant(), m::Constant())));
  }
}

// input: dot(ctA, DS(ctB))
// where ctA = {M x K} and DS(ctB) = DS({K x N}, {0, s}, {K, 1}).
// => input dimensions: dot({M x K}, {K x 1}) => {M x 1}.
// output: DS(dot(ctA, ctB))
// => output dimensions: DS ({M x N}, {0, s}, {M, 1}) => {M x 1}.
TEST_P(DotOfGatherSimplificationTest, ConstantLHS) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  DotOfGatherTestSpec spec = GetParam();

  ASSERT_LE(spec.s, spec.n);

  int64_t lhs_rows = (spec.lcd == 0) ? spec.k : spec.m;
  int64_t lhs_cols = (spec.lcd == 0) ? spec.m : spec.k;
  Shape lhs_shape = ShapeUtil::MakeShape(F32, {lhs_rows, lhs_cols});
  auto* lhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/lhs_rows,
          /*cols=*/lhs_cols)));

  // For negative tests increase k of the dynamic slice argument to prevent the
  // optimization
  int64_t k_increase = spec.neg ? 5 : 0;
  int64_t rhs_rows = (spec.rcd == 0) ? (spec.k + k_increase) : spec.n;
  int64_t rhs_cols = (spec.rcd == 0) ? spec.n : (spec.k + k_increase);
  Shape rhs_shape = ShapeUtil::MakeShape(F32, {rhs_rows, rhs_cols});
  auto* rhs = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/10.0, /*to=*/10000.0, /*rows=*/rhs_rows,
          /*cols=*/rhs_cols)));

  int32_t start_row = (spec.rcd == 0) ? 0 : spec.s;
  int32_t start_col = (spec.rcd == 0) ? spec.s : 0;
  std::vector<HloInstruction*> start_indices = {
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(start_row))),
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(start_col)))};
  int64_t slice_row_size = (spec.rcd == 0) ? spec.k : 1;
  int64_t slice_col_size = (spec.rcd == 0) ? 1 : spec.k;
  std::vector<int64_t> slice_sizes = {slice_row_size, slice_col_size};
  Shape ds_shape = ShapeUtil::MakeShape(F32, slice_sizes);
  auto* ds = builder.AddInstruction(HloInstruction::CreateDynamicSlice(
      ds_shape, rhs, start_indices, slice_sizes));

  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(spec.lcd);
  dot_dnums.add_rhs_contracting_dimensions(spec.rcd);

  int64_t dot_row_size = spec.m;
  int64_t dot_col_size = 1;
  Shape dot_shape = ShapeUtil::MakeShape(F32, {dot_row_size, dot_col_size});
  builder.AddInstruction(HloInstruction::CreateDot(
      dot_shape, lhs, ds, dot_dnums, DefaultPrecisionConfig(2)));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(
      ShapeUtil::Equal(computation->root_instruction()->shape(), dot_shape));

  if (spec.neg) {
    EXPECT_NE(computation->root_instruction()->opcode(),
              HloOpcode::kDynamicSlice);
  } else {
    EXPECT_THAT(computation->root_instruction(),
                GmockMatch(m::DynamicSlice(m::Dot(m::Constant(), m::Constant()),
                                           m::Constant(), m::Constant())));
  }
}

std::vector<DotOfGatherTestSpec> DotOfGatherPositiveNegativeTests() {
  std::vector<DotOfGatherTestSpec> positives = {
      // "Classical dot", i.e. matrix multiply:
      {/*m=*/10, /*k=*/10, /*n=*/5, /*s=*/0, /*lcd=*/1, /*rcd=*/0,
       /*neg=*/false},
      {/*m=*/20, /*k=*/20, /*n=*/3, /*s=*/2, /*lcd=*/1, /*rcd=*/0,
       /*neg=*/false},
      {/*m=*/10, /*k=*/3, /*n=*/10, /*s=*/9, /*lcd=*/1, /*rcd=*/0,
       /*neg=*/false},
      // Note: testing for m=1 and n=1 is unnecessary, as this optimizes to
      // dot(ct, ct) before DotOfGather optimization kicks in.
      // Contract on rows:
      {/*m=*/10, /*k=*/10, /*n=*/5, /*s=*/0, /*lcd=*/0, /*rcd=*/0,
       /*neg=*/false},
      {/*m=*/20, /*k=*/20, /*n=*/3, /*s=*/2, /*lcd=*/0, /*rcd=*/0,
       /*neg=*/false},
      {/*m=*/10, /*k=*/3, /*n=*/10, /*s=*/9, /*lcd=*/0, /*rcd=*/0,
       /*neg=*/false},
      // Reverse matrix multiply:
      {/*m=*/10, /*k=*/10, /*n=*/5, /*s=*/0, /*lcd=*/0, /*rcd=*/1,
       /*neg=*/false},
      {/*m=*/20, /*k=*/20, /*n=*/3, /*s=*/2, /*lcd=*/0, /*rcd=*/1,
       /*neg=*/false},
      {/*m=*/10, /*k=*/3, /*n=*/10, /*s=*/9, /*lcd=*/0, /*rcd=*/1,
       /*neg=*/false},
      // Contract on columns:
      {/*m=*/10, /*k=*/10, /*n=*/5, /*s=*/0, /*lcd=*/1, /*rcd=*/1,
       /*neg=*/false},
      {/*m=*/20, /*k=*/20, /*n=*/3, /*s=*/2, /*lcd=*/1, /*rcd=*/1,
       /*neg=*/false},
      {/*m=*/10, /*k=*/3, /*n=*/10, /*s=*/9, /*lcd=*/1, /*rcd=*/1,
       /*neg=*/false},
  };
  std::vector<DotOfGatherTestSpec> all;
  const std::vector<DotOfGatherTestSpec>::size_type positives_size =
      positives.size();
  all.reserve(positives_size * 2);
  for (std::vector<DotOfGatherTestSpec>::size_type i = 0; i < positives_size;
       i++) {
    DotOfGatherTestSpec positive_test = positives[i];
    all.push_back(positive_test);
    DotOfGatherTestSpec negative_test = positive_test;
    negative_test.neg = true;
    all.push_back(negative_test);
  }
  return all;
}

INSTANTIATE_TEST_SUITE_P(
    DotOfGatherSimplificationTestInstantiation, DotOfGatherSimplificationTest,
    ::testing::ValuesIn(DotOfGatherPositiveNegativeTests()));

class SymbolicConstantSimplifierVisitor : public AlgebraicSimplifierVisitor {
 public:
  using AlgebraicSimplifierVisitor::AlgebraicSimplifierVisitor;

  absl::Status HandleConstant(HloInstruction* constant) override {
    if (!Cast<HloConstantInstruction>(constant)->HasLiteral()) {
      return absl::OkStatus();
    }
    return AlgebraicSimplifierVisitor::HandleConstant(constant);
  }
};

TEST_F(AlgebraicSimplifierTest, DotOfGatherLargeDimensionsConstantRHS) {
  constexpr int64_t kOverInt32Max = (int64_t{1} << 31) + 3;
  constexpr int64_t kOverUint32Max = (int64_t{1} << 32) + 5;
  for (const auto [m_dim, n_dim] : {std::pair{int64_t{3}, kOverUint32Max},
                                    std::pair{kOverInt32Max, int64_t{3}}}) {
    HloModule module(TestName(), GetModuleConfigForTest());
    HloComputation::Builder builder(TestName());

    constexpr int64_t kContractingDim = 2;
    auto* lhs = builder.AddInstruction(std::make_unique<HloConstantInstruction>(
        ShapeUtil::MakeShape(F32, {m_dim, kContractingDim})));
    auto* start = builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(S64, {}), "start"));
    auto* zero = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int64_t>(0)));
    auto* ds = builder.AddInstruction(HloInstruction::CreateDynamicSlice(
        ShapeUtil::MakeShape(F32, {1, kContractingDim}), lhs, {start, zero},
        {1, kContractingDim}));
    auto* rhs = builder.AddInstruction(std::make_unique<HloConstantInstruction>(
        ShapeUtil::MakeShape(F32, {kContractingDim, n_dim})));

    DotDimensionNumbers dot_dnums;
    dot_dnums.add_lhs_contracting_dimensions(1);
    dot_dnums.add_rhs_contracting_dimensions(0);
    Shape dot_shape = ShapeUtil::MakeShape(F32, {1, n_dim});
    builder.AddInstruction(HloInstruction::CreateDot(
        dot_shape, ds, rhs, dot_dnums, DefaultPrecisionConfig(2)));

    HloComputation* computation =
        module.AddEntryComputationWithLayouts(builder.Build());
    AlgebraicSimplifier simplifier(default_options_);
    SymbolicConstantSimplifierVisitor visitor(default_options_, &simplifier);
    ASSERT_TRUE(visitor.Run(computation, default_options_, &simplifier));

    const HloInstruction* root = computation->root_instruction();
    ASSERT_THAT(root,
                GmockMatch(m::DynamicSlice(m::Dot(m::Constant(), m::Constant()),
                                           m::Parameter(0), m::Constant())));
    EXPECT_THAT(root->shape().dimensions(), ElementsAre(1, n_dim));
    EXPECT_THAT(root->operand(0)->shape().dimensions(),
                ElementsAre(m_dim, n_dim));
    EXPECT_THAT(root->dynamic_slice_sizes(), ElementsAre(1, n_dim));
  }
}

TEST_F(AlgebraicSimplifierTest, DotOfGatherLargeDimensionsConstantLHS) {
  constexpr int64_t kOverInt32Max = (int64_t{1} << 31) + 3;
  constexpr int64_t kOverUint32Max = (int64_t{1} << 32) + 5;
  for (const auto [m_dim, n_dim] : {std::pair{kOverUint32Max, int64_t{3}},
                                    std::pair{int64_t{3}, kOverInt32Max}}) {
    HloModule module(TestName(), GetModuleConfigForTest());
    HloComputation::Builder builder(TestName());

    constexpr int64_t kContractingDim = 2;
    auto* lhs = builder.AddInstruction(std::make_unique<HloConstantInstruction>(
        ShapeUtil::MakeShape(F32, {m_dim, kContractingDim})));
    auto* rhs = builder.AddInstruction(std::make_unique<HloConstantInstruction>(
        ShapeUtil::MakeShape(F32, {kContractingDim, n_dim})));
    auto* zero = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int64_t>(0)));
    auto* start = builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(S64, {}), "start"));
    auto* ds = builder.AddInstruction(HloInstruction::CreateDynamicSlice(
        ShapeUtil::MakeShape(F32, {kContractingDim, 1}), rhs, {zero, start},
        {kContractingDim, 1}));

    DotDimensionNumbers dot_dnums;
    dot_dnums.add_lhs_contracting_dimensions(1);
    dot_dnums.add_rhs_contracting_dimensions(0);
    Shape dot_shape = ShapeUtil::MakeShape(F32, {m_dim, 1});
    builder.AddInstruction(HloInstruction::CreateDot(
        dot_shape, lhs, ds, dot_dnums, DefaultPrecisionConfig(2)));

    HloComputation* computation =
        module.AddEntryComputationWithLayouts(builder.Build());
    AlgebraicSimplifier simplifier(default_options_);
    SymbolicConstantSimplifierVisitor visitor(default_options_, &simplifier);
    ASSERT_TRUE(visitor.Run(computation, default_options_, &simplifier));

    const HloInstruction* root = computation->root_instruction();
    ASSERT_THAT(root,
                GmockMatch(m::DynamicSlice(m::Dot(m::Constant(), m::Constant()),
                                           m::Constant(), m::Parameter(0))));
    EXPECT_THAT(root->shape().dimensions(), ElementsAre(m_dim, 1));
    EXPECT_THAT(root->operand(0)->shape().dimensions(),
                ElementsAre(m_dim, n_dim));
    EXPECT_THAT(root->dynamic_slice_sizes(), ElementsAre(m_dim, 1));
  }
}

TEST_F(AlgebraicSimplifierTest, GatherOfScalarToBroadcast) {
  constexpr absl::string_view hlo_string = R"(
  HloModule repeat

  ENTRY main {
    o = f32[1,1] parameter(0)
    i = s32[100,2] parameter(1)
    ROOT g = f32[100] gather(o, i), collapsed_slice_dims={0,1},
                                  start_index_map={0,1},
                                  index_vector_dim=1,
                                  offset_dims={},
                                  slice_sizes={1,1}
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Reshape(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, GatherOfPad) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY %entry {
  par.0 = f32[25165824,32]{1,0} parameter(0)
  constant.0 = f32[] constant(0)
  pad = f32[25165824,128]{1,0} pad(par.0, constant.0), padding=0_0x0_96
  start_indices = s32[20447232,1]{1,0} parameter(1)
  gather = f32[20447232,128]{1,0} gather(pad, start_indices),
    offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
    index_vector_dim=1, slice_sizes={1,128}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(2) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  const HloInstruction* gather_instr;
  EXPECT_THAT(root, GmockMatch(m::Pad(m::Gather(&gather_instr, m::Parameter(0),
                                                m::Parameter(1)),
                                      m::ConstantScalar(0))));
  EXPECT_THAT(Cast<HloGatherInstruction>(gather_instr)->gather_slice_sizes(),
              ElementsAre(1, 32));
}

TEST_F(AlgebraicSimplifierTest, GatherOfPadWithBatchDims) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY %entry {
  iota = s32[4,1]{1,0} iota(), iota_dimension=0
  constant.0 = s32[] constant(0)
  pad = s32[4,2]{1,0} pad(iota, constant.0), padding=0_0x0_1
  start_indices = s32[4,40,1]{2,1,0} parameter(0)
  gather = s32[4,40,2]{2,1,0} gather(pad, start_indices),
    offset_dims={2}, collapsed_slice_dims={}, start_index_map={0},
    operand_batching_dims={0}, start_indices_batching_dims={0},
    index_vector_dim=2, slice_sizes={1,2}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(2) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  const HloInstruction* gather_instr;
  EXPECT_THAT(root, GmockMatch(m::Pad(
                        m::Gather(&gather_instr, m::Iota(), m::Parameter(0)),
                        m::ConstantScalar(0))));
  auto gather = Cast<HloGatherInstruction>(gather_instr);
  EXPECT_THAT(gather->gather_slice_sizes(), ElementsAre(1, 1));
  EXPECT_THAT(gather->gather_dimension_numbers().operand_batching_dims(),
              ElementsAre(0));
  EXPECT_THAT(gather->gather_dimension_numbers().start_indices_batching_dims(),
              ElementsAre(0));
}

TEST_F(AlgebraicSimplifierTest, GatherOfPadStartIndicesPaddedMoreDims) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY %entry {
    par0 = f32[98,3,38,150,197] parameter(0)
    f0 = f32[] constant(0)
    operand = f32[100,3,40,150,200] pad(par0, f0), padding=2_0x0_0x0_2x0_0x2_1
    par1 = s32[197,98,16,150] parameter(1)
    s0 = s32[] constant(0)
    indices = s32[200,100,20,150] pad(par1, s0), padding=2_1x2_0x4_0x0_0
    ROOT gather = f32[200,40,100,20,150] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={1},
      start_index_map={1},
      index_vector_dim=4,
      slice_sizes={1,1,40,1,1},
      operand_batching_dims={0,3,4},
      start_indices_batching_dims={1,3,0}
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, GatherOfPadStartIndicesPaddedDifferently) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY %entry {
    par0 = f32[98,3,38,150,197] parameter(0)
    f0 = f32[] constant(0)
    operand = f32[100,3,40,150,200] pad(par0, f0), padding=2_0x0_0x0_2x0_0x2_1
    par1 = s32[197,98,20,150] parameter(1)
    s0 = s32[] constant(0)
    indices = s32[200,100,20,150] pad(par1, s0), padding=1_2x2_0x0_0x0_0
    ROOT gather = f32[200,40,100,20,150] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={1},
      start_index_map={1},
      index_vector_dim=4,
      slice_sizes={1,1,40,1,1},
      operand_batching_dims={0,3,4},
      start_indices_batching_dims={1,3,0}
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, GatherOfPadWithPaddedBatchDims) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY %entry {
    par0 = f32[98,3,38,150,197] parameter(0)
    f0 = f32[] constant(0)
    operand = f32[100,3,40,150,200] pad(par0, f0), padding=2_0x0_0x0_2x0_0x2_1
    par1 = s32[197,98,20,150] parameter(1)
    s0 = s32[] constant(0)
    indices = s32[200,100,20,150] pad(par1, s0), padding=2_1x2_0x0_0x0_0
    ROOT gather = f32[200,40,100,20,150] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={1},
      start_index_map={1},
      index_vector_dim=4,
      slice_sizes={1,1,40,1,1},
      operand_batching_dims={0,3,4},
      start_indices_batching_dims={1,3,0}
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(2) << "After rewrite \n" << module->ToString();

  auto root = module->entry_computation()->root_instruction();
  const HloInstruction* pad_instr;
  const HloInstruction* gather_instr;
  EXPECT_THAT(root, GmockMatch(m::Pad(&pad_instr,
                                      m::Gather(&gather_instr, m::Parameter(0),
                                                m::Parameter(1)),
                                      m::ConstantScalar(0))));
  auto gather = Cast<HloGatherInstruction>(gather_instr);
  EXPECT_THAT(gather->gather_slice_sizes(), ElementsAre(1, 1, 38, 1, 1));
  EXPECT_THAT(gather->gather_dimension_numbers().operand_batching_dims(),
              ElementsAre(0, 3, 4));
  EXPECT_THAT(gather->gather_dimension_numbers().start_indices_batching_dims(),
              ElementsAre(1, 3, 0));
  EXPECT_EQ(PaddingConfigToString(pad_instr->padding_config()),
            "2_1x0_2x2_0x0_0x0_0");
}

TEST_F(AlgebraicSimplifierTest, GatherOfReshapeOfPad) {
  constexpr absl::string_view hlo_string = R"(
ENTRY %entry {
  reshape.17992 = f32[64,393216,32]{2,1,0} parameter(0)
  constant.31700 = f32[] constant(0)
  pad.921 = f32[64,393216,128]{2,1,0} pad(reshape.17992, constant.31700), padding=0_0x0_0x0_96
  reshape.100261 = f32[25165824,128]{1,0} reshape(pad.921)
  reshape.40561 = s32[20447232,1]{1,0} parameter(1)
  gather.100277 = f32[20447232,128]{1,0} gather(reshape.100261, reshape.40561),
    offset_dims={1}, collapsed_slice_dims={0}, start_index_map={0},
    index_vector_dim=1, slice_sizes={1,128}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(2) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Pad(
                        m::Gather(m::Reshape(m::Parameter(0)), m::Parameter(1)),
                        m::ConstantScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, GatherOfReshapeOfPad2) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY %entry {
  iota.3 = s32[2,4,1]{2,1,0} iota(), iota_dimension=0
  constant.36 = s32[] constant(0)
  pad = s32[2,4,2]{2,1,0} pad(iota.3, constant.36), padding=0_0x0_0x0_1
  reshape = s32[8,2]{1,0} reshape(pad)
  reshape.300 = s32[3,40,1]{2,1,0} parameter(0)
  gather.363 = s32[3,40,2]{2,1,0} gather(reshape, reshape.300),
    offset_dims={2}, collapsed_slice_dims={0}, start_index_map={0},
    index_vector_dim=2, slice_sizes={1,2}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(2) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root, GmockMatch(m::Pad(m::Gather(m::Reshape(m::Iota()), m::Parameter(0)),
                              m::ConstantScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, GatherOfReshapeOfPad3) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY %entry {
  parameter.0 = f32[2,4256]{1,0} parameter(0)
  constant = f32[] constant(0)
  pad.264 = f32[2,4480]{1,0} pad(parameter.0, constant), padding=0_0x0_224
  slice.267 = f32[2,4480]{1,0} slice(pad.264), slice={[0:2], [0:4480]}
  reshape.269 = f32[2,28,160]{2,1,0} reshape(slice.267)
  parameter.1 = s32[27,2]{1,0} parameter(1)
  ROOT gather.271 = f32[2,27,2,160]{3,2,1,0} gather(reshape.269, parameter.1), offset_dims={0,3}, collapsed_slice_dims={1}, start_index_map={1}, index_vector_dim=2, slice_sizes={2,1,160}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  VLOG(2) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Gather(
          m::Reshape(m::Slice(m::Pad(m::Parameter(0), m::ConstantScalar(0)))),
          m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, GatherOfReshapeOfPad4) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY %entry {
  dot.165 = bf16[2048,8192]{1,0} parameter(0)
  constant.16 = bf16[] constant(0)
  reshape.60 = s32[16,1]{1,0} parameter(1)
  pad.6 = bf16[4096,8192]{1,0} pad(
    bf16[2048,8192]{1,0} %dot.165, bf16[] %constant.16), padding=0_2048x0_0
  reshape.170 = bf16[4096,16,512]{2,1,0} reshape(bf16[4096,8192]{1,0} %pad.6)
  gather.175 = bf16[4096,16,512]{2,1,0} gather(
    bf16[4096,16,512]{2,1,0} %reshape.170, s32[16,1]{1,0} %reshape.60),
    offset_dims={0,2}, collapsed_slice_dims={1}, start_index_map={1},
    index_vector_dim=1, slice_sizes={4096,1,512}
})";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  VLOG(0) << "After rewrite \n" << module->ToString();
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Pad(m::Gather(m::Reshape(), m::Parameter(1)),
                                      m::ConstantScalar(0))));
  EXPECT_EQ(root->padding_config().dimensions(0).edge_padding_high(), 2048);
  EXPECT_EQ(root->padding_config().dimensions(1).edge_padding_high(), 0);
  EXPECT_EQ(root->padding_config().dimensions(2).edge_padding_high(), 0);
}

TEST_F(AlgebraicSimplifierTest, TupleReduceReshape) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

reducer {
  parameter.1 = f32[] parameter(0)
  parameter.3 = f32[] parameter(2)
  add.2 = f32[] add(parameter.1, parameter.3)
  parameter.0 = f32[] parameter(1)
  parameter.2 = f32[] parameter(3)
  add.3 = f32[] add(parameter.0, parameter.2)
  ROOT tuple.4 = (f32[], f32[]) tuple(add.2, add.3)
}

ENTRY entry {
  parameter.6 = (f32[], f32[]) parameter(0)
  get-tuple-element.10 = f32[] get-tuple-element(parameter.6), index=0
  get-tuple-element.11 = f32[] get-tuple-element(parameter.6), index=1
  constant = f32[] constant(0)
  ROOT reduce = (f32[], f32[]) reduce(get-tuple-element.10, get-tuple-element.11, constant, constant), dimensions={}, to_apply=reducer
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Tuple(
                        m::Reshape(m::GetTupleElement(m::Parameter(), 0)),
                        m::Reshape(m::GetTupleElement(m::Parameter(), 1)))));
}

TEST_F(AlgebraicSimplifierTest, TupleReduceBroadcast) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

reducer {
  parameter.1 = f32[] parameter(0)
  parameter.3 = f32[] parameter(2)
  mul.2 = f32[] add(parameter.1, parameter.3)
  parameter.0 = f32[] parameter(1)
  parameter.2 = f32[] parameter(3)
  add.3 = f32[] add(parameter.0, parameter.2)
  ROOT tuple.4 = (f32[], f32[]) tuple(mul.2, add.3)
}

ENTRY entry {
  parameter.6 = (f32[0, 10, 10], f32[0, 10, 10]) parameter(0)
  get-tuple-element.10 = f32[0, 10, 10] get-tuple-element(parameter.6), index=0
  get-tuple-element.11 = f32[0, 10, 10] get-tuple-element(parameter.6), index=1
  constant.0 = f32[] constant(0)
  constant.1 = f32[] constant(1)
  ROOT reduce = (f32[10, 10], f32[10, 10]) reduce(get-tuple-element.10, get-tuple-element.11, constant.0, constant.1), dimensions={0}, to_apply=reducer
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Tuple(m::Broadcast(m::ConstantScalar(0)),
                                        m::Broadcast(m::ConstantScalar(1)))));
}

TEST_F(AlgebraicSimplifierTest, ZeroSizedReshapeWithoutLayout) {
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {1}), "param"));
  HloInstruction* broadcast =
      builder.AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::MakeShape(F32, {0, 1}), param, {1}));

  // Create a reshape with zero sized result and without layout.
  Shape reshaped_shape = ShapeUtil::MakeShape(F32, {0});
  reshaped_shape.clear_layout();
  builder.AddInstruction(
      HloInstruction::CreateReshape(reshaped_shape, broadcast));

  std::unique_ptr<VerifiedHloModule> module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
}

TEST_F(AlgebraicSimplifierTest, DividedByConstantInstructionWithoutLayout) {
  // This test is without layouts so we have to set the verifier to be layout
  // insensitive.
  set_verifier_layout_sensitive(false);
  set_instruction_can_change_layout_func({});

  Shape shape = ShapeUtil::MakeShape(F32, {});
  shape.clear_layout();
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "param"));

  HloInstruction* const_value = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(20.0f)));
  builder.AddInstruction(HloInstruction::CreateBinary(shape, HloOpcode::kDivide,
                                                      param, const_value));

  std::unique_ptr<VerifiedHloModule> module = CreateNewVerifiedModule();
  module->AddEntryComputationWithLayouts(builder.Build());

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Multiply()));
}

// Test that 1/sqrt(X) is simplified to rsqrt(X).
TEST_F(AlgebraicSimplifierTest, RecipSqrt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      sqrt = f32[] sqrt(p0)
      ROOT div = f32[] divide(p1, sqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(m::Parameter(1),
                                             m::Rsqrt(m::Parameter(0)))));
}

// Test that 1/rsqrt(X) is simplified to sqrt(X).
TEST_F(AlgebraicSimplifierTest, RecipRsqrt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      rsqrt = f32[] rsqrt(p0)
      ROOT div = f32[] divide(p1, rsqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(m::Parameter(1),
                                             m::Sqrt(m::Parameter(0)))));
}

// A / broadcast(B) is not rewritten without fast math.
TEST_F(AlgebraicSimplifierTest, DivideByBroadcastWithoutFastMath) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[8] parameter(1)
      broadcast_p0 = f32[8] broadcast(p0)
      ROOT div = f32[8] divide(p1, broadcast_p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_executing_on_cpu(true);
  options.set_enable_fast_math(false);

  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());

  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Divide(m::Parameter(1), m::Broadcast(m::Parameter(0)))));
}

// A / broadcast(B) is rewritten to A * broadcast(1 / B) with fast math.
TEST_F(AlgebraicSimplifierTest, DivideByBroadcastWithFastMath) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[8] parameter(1)
      broadcast_p0 = f32[8] broadcast(p0)
      ROOT div = f32[8] divide(p1, broadcast_p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_executing_on_cpu(true);
  options.set_enable_fast_math(true);

  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());

  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::MultiplyAnyOrder(
                  m::Parameter(1), m::Broadcast(m::Divide(m::ConstantScalar(1),
                                                          m::Parameter(0))))));
}

TEST_F(AlgebraicSimplifierTest, CopyReshape) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[168,168,48,48]{3,2,1,0} parameter(0)
      r0 = f32[1,168,168,2304]{3,2,1,0} reshape(p0)
      ROOT c0 = f32[1,168,168,2304]{3,0,2,1} copy(r0)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  Shape result_shape = m->entry_computation()->root_instruction()->shape();
  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_is_layout_sensitive(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(m::Parameter(0)).WithShapeEqualTo(&result_shape)));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_RL) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[6, 2] constant({{1, 2},{3, 4},{5, 6},{1, 1},{1, 1},{1, 1}})
      t0 = f32[2, 2, 3] parameter(0)
      t1 = f32[2, 3, 2] transpose(t0), dimensions={0, 2, 1}
      lhs = f32[2, 6] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {2, 6});
  auto shape2 = ShapeUtil::MakeShape(F32, {3, 2, 2});
  auto shape3 = ShapeUtil::MakeShape(F32, {2, 3, 2});
  // The transformation of moving transpose and reshape to the constant side
  // is layout insensitive. We ignore layout when checking shapes.
  const HloInstruction* transpose;
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(
                  m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
                  m::Reshape(m::Transpose(&transpose,
                                          m::Reshape(m::Constant())
                                              .WithShapeCompatibleTo(&shape2))
                                 .WithShapeCompatibleTo(&shape3)))));
  EXPECT_THAT(transpose->dimensions(), ElementsAre(1, 0, 2));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_RR) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[2, 6] constant({{1, 2, 3, 4, 5, 6},
                                {1, 1, 1, 1, 1, 1}})
      t0 = f32[2, 2, 3] parameter(0)
      t1 = f32[2, 3, 2] transpose(t0), dimensions={0, 2, 1}
      lhs = f32[2, 6] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {2, 6});
  auto shape2 = ShapeUtil::MakeShape(F32, {2, 3, 2});
  auto shape3 = ShapeUtil::MakeShape(F32, {2, 2, 3});
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(
                  m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
                  m::Reshape(m::Transpose(m::Reshape(m::Constant())
                                              .WithShapeCompatibleTo(&shape2))
                                 .WithShapeCompatibleTo(&shape3)))));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_LR) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[2, 6] constant({{1, 2, 3, 4, 5, 6},
                                {1, 1, 1, 1, 1, 1}})
      t0 = f32[2, 3, 2] parameter(0)
      t1 = f32[3, 2, 2] transpose(t0), dimensions={1, 0, 2}
      lhs = f32[6, 2] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={0}, rhs_contracting_dims={1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {6, 2});
  auto shape2 = ShapeUtil::MakeShape(F32, {2, 3, 2});
  auto shape3 = ShapeUtil::MakeShape(F32, {2, 2, 3});
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(
                  m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
                  m::Reshape(m::Transpose(m::Reshape(m::Constant())
                                              .WithShapeCompatibleTo(&shape2))
                                 .WithShapeCompatibleTo(&shape3)))));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_LR2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[8, 2] constant({{1, 1},{2, 2},{3, 3},{4, 4},{5, 5},{6, 6},{7, 7},{8, 8}})
      t0 = f32[2, 2, 2, 2] parameter(0)
      t1 = f32[2, 2, 2, 2] transpose(t0), dimensions={0, 2, 3, 1}
      lhs = f32[2, 8] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1},
                                            rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {2, 8});
  auto shape2 = ShapeUtil::MakeShape(F32, {2, 2, 2, 2});
  const HloInstruction* transpose;
  ASSERT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Dot(
          m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
          m::Reshape(m::Transpose(
              &transpose,
              m::Reshape(m::Constant()).WithShapeCompatibleTo(&shape2))))));
  EXPECT_THAT(transpose->dimensions(), ElementsAre(2, 0, 1, 3));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_MM) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[2, 6, 2] constant({{{1, 1},{2, 2},{3, 3},{4, 4},{5, 5},{6, 6}},
                                   {{1, 1},{2, 2},{3, 3},{4, 4},{5, 5},{6, 6}}})
      t0 = f32[2, 2, 3, 2] parameter(0)
      t1 = f32[2, 3, 2, 2] transpose(t0), dimensions={0, 2, 1, 3}
      lhs = f32[2, 6, 2] reshape(t1)
      ROOT dot.5 = f32[2, 2, 2] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={1},
                                               rhs_batch_dims={0}, rhs_contracting_dims={1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {2, 6, 2});
  auto shape2 = ShapeUtil::MakeShape(F32, {2, 3, 2, 2});
  auto shape3 = ShapeUtil::MakeShape(F32, {2, 2, 3, 2});
  const HloInstruction* transpose;
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(
                  m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
                  m::Reshape(m::Transpose(&transpose,
                                          m::Reshape(m::Constant())
                                              .WithShapeCompatibleTo(&shape2))
                                 .WithShapeCompatibleTo(&shape3)))));
  EXPECT_THAT(transpose->dimensions(), ElementsAre(0, 2, 1, 3));
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_NegTranspose) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[12, 2] constant({{1, 1},{2, 2},{3, 3},{4, 4},{5, 5},{6, 6},{1, 1},{2, 2},{3, 3},{4, 4},{5, 5},{6, 6}})
      t0 = f32[3, 4, 2] parameter(0)
      t1 = f32[2, 3, 4] transpose(t0), dimensions={2, 0, 1}
      lhs = f32[2, 12] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // Transpose affects non-contracting dimension. The transpose and reshape
  // should not be moved to the constant side.
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_NegReshape) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[8, 2] constant({{1, 1},{2, 2},{3, 3},{4, 4},{1, 1},{2, 2},{3, 3},{4, 4}})
      t0 = f32[2, 4, 3] parameter(0)
      t1 = f32[2, 3, 4] transpose(t0), dimensions={0, 2, 1}
      lhs = f32[3, 8] reshape(t1)
      ROOT dot.5 = f32[3, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // Reshape affects non-contracting dimensions. The transpose and reshape
  // should not be moved to the constant side.
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_NegConstant) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      t0 = f32[2, 3, 4] parameter(0)
      t1 = f32[2, 4, 3] transpose(t0), dimensions={0, 2, 1}
      lhs = f32[2, 12] reshape(t1)
      rhs = f32[12, 2] parameter(1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // Both operands are non-constant, so the optimization should not happen.
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_NegLayout) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      rhs = f32[6, 2] constant({{1, 2},{3, 4},{5, 6},{1, 1},{1, 1},{1, 1}})
      t0 = f32[2, 2, 3] parameter(0)
      t1 = f32[2, 3, 2] transpose(t0), dimensions={0, 2, 1}
      lhs = f32[2, 6] reshape(t1)
      ROOT dot.5 = f32[2, 2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // We disable converting reshape to bitcast to make sure algsimp pass does
  // not catch the reshape in this test, then we can simply check if algsimp
  // pass does not make any change.
  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_is_layout_sensitive(true);
  // The transformation of moving transpose and reshape to the constant side is
  // layout insensitive. It should not happen if AlgebraicSimplifier is set up
  // to be layout sensitive.
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_SizeOneDimsNoChange) {
  // This isn't transformed (notice that the relative order of the `2` and `3`
  // dims doesn't change, so there's no opportunity here), but it's nonetheless
  // an interesting testcase because of the presence of the size-1 dimensions.
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
     param = f32[1,2,5,3] parameter(0)
     transpose = f32[1,5,2,3] transpose(param), dimensions={0,2,1,3}
     reshape = f32[5,6] reshape(transpose)
     constant = f32[6,4] constant({{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4}})
     ROOT dot = f32[5,4] dot(reshape, constant),
       lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DotContractingReorder_SizeOneDims) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
     param = f32[1,2,3,5] parameter(0)
     transpose = f32[1,3,2,5] transpose(param), dimensions={0,2,1,3}
     reshape = f32[6,5] reshape(transpose)
     constant = f32[6,4] constant({{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4}})
     ROOT dot = f32[5,4] dot(reshape, constant),
       lhs_contracting_dims={0}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  auto shape1 = ShapeUtil::MakeShape(F32, {6, 5});
  auto shape2 = ShapeUtil::MakeShape(F32, {1, 3, 2, 4});
  auto shape3 = ShapeUtil::MakeShape(F32, {1, 2, 3, 4});
  const HloInstruction* transpose;
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(
                  m::Reshape(m::Parameter(0)).WithShapeCompatibleTo(&shape1),
                  m::Reshape(m::Transpose(&transpose,
                                          m::Reshape(m::Constant())
                                              .WithShapeCompatibleTo(&shape2))
                                 .WithShapeCompatibleTo(&shape3)))));
  EXPECT_THAT(transpose->dimensions(), ElementsAre(0, 2, 1, 3));
}

TEST_F(AlgebraicSimplifierTest,
       DotContractingReorder_NoChangeInContractingDimsOrder) {
  // No optimization opportunity here because the transpose does not reorder the
  // contracting dims.
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = f32[2,5,1,3] parameter(0)
      transpose = f32[1,5,2,3] transpose(param), dimensions={2,1,0,3}
      reshape = f32[5,6] reshape(transpose)
      constant = f32[6,4] constant({{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4}})
      ROOT dot = f32[5,4] dot(reshape, constant),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, CompareGtMaxA) {
  // Gt(Max(a,b), a) -> Gt(b,a)
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      m0 = f32[4] maximum(a, b)
      ROOT compare = pred[4] compare(m0, a), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Parameter(1), m::Parameter(0))
                     .WithComparisonDirection(ComparisonDirection::kGt)));
}

TEST_F(AlgebraicSimplifierTest, CompareGtMaxB) {
  // Gt(Max(a,b), b) -> Gt(a,b)
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      m0 = f32[4] maximum(a, b)
      ROOT compare = pred[4] compare(m0, b), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Parameter(0), m::Parameter(1))
                     .WithComparisonDirection(ComparisonDirection::kGt)));
}

TEST_F(AlgebraicSimplifierTest, CompareGtAMin) {
  // Gt(a, Min(a,b)) -> Gt(a,b)
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      m0 = f32[4] minimum(a, b)
      ROOT compare = pred[4] compare(a, m0), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Parameter(0), m::Parameter(1))
                     .WithComparisonDirection(ComparisonDirection::kGt)));
}

TEST_F(AlgebraicSimplifierTest, CompareGtBMin) {
  // Gt(b, Min(a,b)) -> Gt(b,a)
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      m0 = f32[4] minimum(a, b)
      ROOT compare = pred[4] compare(b, m0), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Parameter(1), m::Parameter(0))
                     .WithComparisonDirection(ComparisonDirection::kGt)));
}

TEST_F(AlgebraicSimplifierTest, CompareIota) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      zero = s32[] constant(0)
      iota = s32[128] iota(), iota_dimension=0
      broad = s32[128] broadcast(zero), dimensions={}
      ge = pred[128] compare(iota, broad), direction=GE
      le = pred[128] compare(broad, iota), direction=LE
      lt = pred[128] compare(iota, broad), direction=LT
      gt = pred[128] compare(broad, iota), direction=GT
      ROOT result = (pred[128], pred[128], pred[128], pred[128]) tuple(ge, le, lt, gt)
    })hlo";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(default_options_), m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(m::ConstantScalar(true)),
                                  m::Broadcast(m::ConstantScalar(true)),
                                  m::Broadcast(m::ConstantScalar(false)),
                                  m::Broadcast(m::ConstantScalar(false)))));
}

// The parameter is the opcode of the non-negative operand.
class CompareNonNegativeFloatWithZeroTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<const char*> {};

TEST_P(CompareNonNegativeFloatWithZeroTest, IsKept) {
  const std::string hlo = absl::StrFormat(R"hlo(
    HloModule m
    ENTRY test {
      p = f32[5] parameter(0)
      nonnegative = f32[5] %s(p)
      zero = f32[] constant(0)
      broad = f32[5] broadcast(zero), dimensions={}
      ge = pred[5] compare(nonnegative, broad), direction=GE
      le = pred[5] compare(broad, nonnegative), direction=LE
      lt = pred[5] compare(nonnegative, broad), direction=LT
      gt = pred[5] compare(broad, nonnegative), direction=GT
      ROOT result = (pred[5], pred[5], pred[5], pred[5]) tuple(ge, le, lt, gt)
    })hlo",
                                          GetParam());
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
  ASSERT_THAT(RunHloPass(AlgebraicSimplifier(default_options_), m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Ge(), m::Le(), m::Lt(), m::Gt())));
}

INSTANTIATE_TEST_SUITE_P(All, CompareNonNegativeFloatWithZeroTest,
                         ::testing::Values("abs", "exponential"),
                         [](const ::testing::TestParamInfo<const char*>& info) {
                           return std::string(info.param);
                         });

TEST_F(AlgebraicSimplifierTest, DoesNotFoldSignedIntegerAbsLtZero) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
m {
  p = s8[] parameter(0)
  a = s8[] abs(p)
  z = s8[] constant(0)
  ROOT r = pred[] compare(a, z), direction=LT
})"));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Lt(m::Abs(m::Parameter(0)),
                               m::ConstantEffectiveScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, CompareLtZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(param, zero), direction=LT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ConstantScalar(false)));
}

TEST_F(AlgebraicSimplifierTest, CompareLeZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(param, zero), direction=LE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Le(m::Parameter(0), m::ConstantEffectiveScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, CompareGeZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(param, zero), direction=GE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ConstantScalar(true)));
}

TEST_F(AlgebraicSimplifierTest, CompareGtZero) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(param, zero), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Gt(m::Parameter(0), m::ConstantEffectiveScalar(0))));
}

TEST_F(AlgebraicSimplifierTest, CompareZeroGt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(zero, param), direction=GT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ConstantScalar(false)));
}

TEST_F(AlgebraicSimplifierTest, CompareZeroGe) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(zero, param), direction=GE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Ge(m::ConstantEffectiveScalar(0), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, CompareZeroLe) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(zero, param), direction=LE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::ConstantScalar(true)));
}

TEST_F(AlgebraicSimplifierTest, CompareZeroLt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      zero = u32[] constant(0)
      param = u32[] parameter(0)
      ROOT compare = pred[] compare(zero, param), direction=LT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Lt(m::ConstantEffectiveScalar(0), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, CompareSame) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = s32[123] parameter(0)
      ROOT compare = pred[123] compare(param, param), direction=GE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(true))));
}

TEST_F(AlgebraicSimplifierTest, CompareSimplified) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = s32[] parameter(0)
      c1 = s32[] constant(10)
      c2 = s32[] constant(100)
      cmp1 = pred[] compare(param, c1), direction=LT
      cmp2 = pred[] compare(param, c2), direction=LT
      ROOT out = pred[] and(cmp1, cmp2)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Op(), m::Op().IsConstantScalar(10))
                     .WithComparisonDirection(ComparisonDirection::kLt)));
}

TEST_F(AlgebraicSimplifierTest, CompareSimplifiedReversed) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param = s32[] parameter(0)
      c1 = s32[] constant(10)
      c2 = s32[] constant(100)
      cmp1 = pred[] compare(param, c1), direction=LT
      cmp2 = pred[] compare(c2, param), direction=GT
      ROOT out = pred[] and(cmp1, cmp2)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Op(), m::Op().IsConstantScalar(10))
                     .WithComparisonDirection(ComparisonDirection::kLt)));
}

// Test that A != False is simplified to A
TEST_F(AlgebraicSimplifierTest, NeFalse) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateCompare(
      r0pred, param0, const_false, ComparisonDirection::kNe));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that False != A is simplified to A
TEST_F(AlgebraicSimplifierTest, NeFalse2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_false = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateCompare(
      r0pred, const_false, param0, ComparisonDirection::kNe));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that A == True is simplified to A
TEST_F(AlgebraicSimplifierTest, EqTrue) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateCompare(
      r0pred, param0, const_true, ComparisonDirection::kEq));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

// Test that True == A is simplified to A
TEST_F(AlgebraicSimplifierTest, EqTrue2) {
  auto m = CreateNewVerifiedModule();
  Shape r0pred = ShapeUtil::MakeShape(PRED, {});
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0pred, "param0"));
  HloInstruction* const_true = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  builder.AddInstruction(HloInstruction::CreateCompare(
      r0pred, const_true, param0, ComparisonDirection::kEq));

  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  root = computation->root_instruction();
  EXPECT_EQ(root, param0);
}

TEST_F(AlgebraicSimplifierTest, CompareSelectCompare) {
  // Causal mask suboptimal HLO simplification
  // Ne(select(Ge(a, b), ones, zeros), zeros) -> Ge(a, b)
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = s32[4,4] parameter(0)
      b = s32[4,4] parameter(1)
      %cmp0 = pred[4,4] compare(a, b), direction=GE
      %c1 = f32[] constant(1)
      %ones = f32[4,4] broadcast(f32[] %c1)
      %c0 = f32[] constant(0)
      %zeros = f32[4,4] broadcast(f32[] %c0)
      %sel0 = f32[4,4] select(%cmp0, %ones, %zeros)
      ROOT %cmp1 = pred[4,4] compare(%sel0, %zeros), direction=NE
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Compare(m::Parameter(0), m::Parameter(1))
                     .WithComparisonDirection(ComparisonDirection::kGe)));
}

TEST_F(AlgebraicSimplifierTest, CanDisableDotToMultiplyRewrite) {
  // Some backends may have better performance by treating an outer product as a
  // Dot, rather than a broadcast Multiply
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      param1 = f32[64] parameter(0)
      param2 = f32[64] parameter(1)
      ROOT compare = f32[64, 64] dot(param1, param2),
        lhs_contracting_dims={}, rhs_contracting_dims={}
    })";

  // Verify that the default is to re-write
  TF_ASSERT_OK_AND_ASSIGN(auto m1, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m1.get()).value());
  EXPECT_THAT(m1->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Op(), m::Op())));

  // Verify that we can disable the re-write
  AlgebraicSimplifierOptions opts = default_options_;
  opts.set_enable_dot_to_multiply_rewrite(false);
  TF_ASSERT_OK_AND_ASSIGN(auto m2, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(opts).Run(m2.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       NoDotToMultiplyRewriteWithPrecisionConfigAlgorithm) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test
ENTRY dot {
 a = f32[128]{0} parameter(0)
 b = f32[128]{0} parameter(1)
 ROOT dot = f32[128,128]{1,0} dot(a, b), algorithm=dot_tf32_tf32_f32
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       NoDotToMultiplyRewriteZeroContractingDimWithPrecisionConfigAlgorithm) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule test
    ENTRY dot {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT dot = f32[] dot(a, b), algorithm=dot_tf32_tf32_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, RemainderOfIota) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      iota = s32[5,1000] iota(), iota_dimension=0
      five = s32[] constant(5)
      five_bcast = s32[5,1000] broadcast(s32[] five), dimensions={}
      ROOT remainder = s32[5,1000] remainder(iota, s32[5,1000] five_bcast)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Iota()));
}

TEST_F(AlgebraicSimplifierTest, RemainderOfNPlusIota) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      iota = s32[5,1000] iota(), iota_dimension=0
      five = s32[] constant(5)
      five_bcast = s32[5,1000] broadcast(five), dimensions={}
      sum = s32[5,1000] add(iota, five_bcast)
      ROOT remainder = s32[5,1000] remainder(sum, s32[5,1000] five_bcast)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Remainder(m::Iota(), m::Broadcast())));
}

// No simplification because 125 + 5 overflows S8.
TEST_F(AlgebraicSimplifierTest, RemainderOfNPlusIotaOverflow) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      iota = s8[126] iota(), iota_dimension=0
      five = s8[] constant(5)
      five_bcast = s8[126] broadcast(five), dimensions={}
      sum = s8[126] add(iota, five_bcast)
      ROOT remainder = s8[126] remainder(sum, s8[126] five_bcast)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, RemainderOfNegativeNPlusIotaNotSimplified) {
  constexpr absl::string_view kNegativeNModuleStr = R"(
    HloModule m
    test {
      iota = s32[5] iota(), iota_dimension=0
      neg_three = s32[] constant(-3)
      bcast = s32[5] broadcast(neg_three), dimensions={}
      sum = s32[5] add(iota, bcast)
      ROOT remainder = s32[5] remainder(sum, bcast)
    })";
  ASSERT_OK_AND_ASSIGN(auto m1,
                       ParseAndReturnVerifiedModule(kNegativeNModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m1.get()).value());

  constexpr absl::string_view kNarrowIotaModuleStr = R"(
    HloModule m
    test {
      iota = s8[200] iota(), iota_dimension=0
      n = s8[] constant(-100)
      bcast = s8[200] broadcast(n), dimensions={}
      sum = s8[200] add(iota, bcast)
      ROOT remainder = s8[200] remainder(sum, bcast)
    })";
  ASSERT_OK_AND_ASSIGN(auto m2,
                       ParseAndReturnVerifiedModule(kNarrowIotaModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m2.get()).value());

  constexpr absl::string_view kRank1EffectiveScalarModuleStr = R"(
    HloModule m
    test {
      iota = s32[5,1] iota(), iota_dimension=0
      five = s32[1] constant({5})
      five_bcast = s32[5,1] broadcast(five), dimensions={1}
      ROOT remainder = s32[5,1] remainder(iota, five_bcast)
    })";
  ASSERT_OK_AND_ASSIGN(
      auto m3, ParseAndReturnVerifiedModule(kRank1EffectiveScalarModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_broadcast_degenerate_dimension(false);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m3.get()).value());
  EXPECT_THAT(m3->entry_computation()->root_instruction(),
              GmockMatch(m::Iota()));
}

TEST_F(AlgebraicSimplifierTest, RepeatedRemainder) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = s32[1000] parameter(0)
      q = s32[1000] parameter(1)
      r = s32[1000] remainder(p, q)
      ROOT rr = s32[1000] remainder(r, q)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Remainder(m::Parameter(), m::Parameter())));
}

TEST_F(AlgebraicSimplifierTest, SlicePadLayout) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      %param.0 = f32[128,9,9,1024]{0,3,2,1} parameter(0)
      %param.1 = f32[] parameter(1)
      %slice = f32[128,9,9,1024]{0,3,2,1} slice(%param.0),
        slice={[0:128], [0:9], [0:9], [0:1024]}
      ROOT %pad = f32[128,8,9,1024]{0,3,2,1} pad(%slice, %param.1),
        padding=0_0x-1_0x0_0x0_0
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  const Shape root_shape = m->entry_computation()->root_instruction()->shape();
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Slice().WithShapeEqualTo(&root_shape)));
}

TEST_F(AlgebraicSimplifierTest, MinOfMaxToClamp) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(3.0)
      c1 = f32[] constant(4.0)
      b0 = f32[4] broadcast(c0), dimensions={}
      b1 = f32[4] broadcast(c1), dimensions={}
      m0 = f32[4] maximum(b0, p0)
      ROOT m1 = f32[4] minimum(m0, b1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Clamp(m::Broadcast(m::ConstantScalar(3.0)), m::Parameter(0),
                          m::Broadcast(m::ConstantScalar(4.0)))));
}

TEST_F(AlgebraicSimplifierTest, MaxOfMinToClamp) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(3.0)
      c1 = f32[] constant(4.0)
      b0 = f32[4] broadcast(c0), dimensions={}
      b1 = f32[4] broadcast(c1), dimensions={}
      m0 = f32[4] minimum(p0, b1)
      ROOT m1 = f32[4] maximum(b0, m0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Clamp(m::Broadcast(m::ConstantScalar(3.0)), m::Parameter(0),
                          m::Broadcast(m::ConstantScalar(4.0)))));
}

TEST_F(AlgebraicSimplifierTest, ClampOfClamp) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      c0 = f32[] clamp(p0, p1, p2)
      ROOT c1 = f32[] clamp(p0, c0, p2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Clamp(m::Parameter(0), m::Parameter(1), m::Parameter(2))));
}

TEST_F(AlgebraicSimplifierTest, MaxOfClamp) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      lower = f32[] constant(0)
      upper = f32[] constant(6)
      c0 = f32[] clamp(lower, p0, upper)
      ROOT m0 = f32[] maximum(lower, c0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Clamp(m::ConstantScalar(0), m::Parameter(0),
                                  m::ConstantScalar(6))));
}

TEST_F(AlgebraicSimplifierTest, MaxOfClampWithBroadcastBounds) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[4] parameter(0)
      lower = f32[] constant(0)
      lower_bcast = f32[4] broadcast(lower), dimensions={}
      upper = f32[] constant(6)
      upper_bcast = f32[4] broadcast(upper), dimensions={}
      c0 = f32[4] clamp(lower_bcast, p0, upper_bcast)
      ROOT m0 = f32[4] maximum(c0, lower_bcast)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Clamp(m::Broadcast(m::ConstantScalar(0)), m::Parameter(0),
                          m::Broadcast(m::ConstantScalar(6)))));
}

// clamp(lower, x, upper) with lower > upper is upper for every x, so
// maximum(lower, clamp(lower, x, upper)) is lower, not the clamp.
TEST_F(AlgebraicSimplifierTest, MaxOfClampWithUnorderedBounds) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[] parameter(0)
      lower = s32[] constant(10)
      upper = s32[] constant(0)
      c0 = s32[] clamp(lower, p0, upper)
      ROOT m0 = s32[] maximum(c0, lower)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Clamp(), m::ConstantScalar(10))));
}

TEST_F(AlgebraicSimplifierTest, MaxOfClampWithParameterBounds) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      c0 = f32[] clamp(p0, p1, p2)
      ROOT m0 = f32[] maximum(p0, c0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Parameter(0), m::Clamp())));
}

// +0.0 <= -0.0 holds, but maximum(+0.0, -0.0) is +0.0 while the clamp is -0.0.
TEST_F(AlgebraicSimplifierTest, MaxOfClampWithSignedZeroBounds) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      lower = f32[] constant(0.0)
      upper = f32[] constant(-0.0)
      c0 = f32[] clamp(lower, p0, upper)
      ROOT m0 = f32[] maximum(lower, c0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::ConstantScalar(0), m::Clamp())));
}

TEST_F(AlgebraicSimplifierTest, MaxOfClampWithComplexBounds) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = c64[] parameter(0)
      lower = c64[] constant((1.0, 2.0))
      upper = c64[] constant((3.0, 4.0))
      c0 = c64[] clamp(lower, p0, upper)
      ROOT m0 = c64[] maximum(lower, c0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Maximum(m::Constant(), m::Clamp())));
}

TEST_F(AlgebraicSimplifierTest, SliceOfConcat) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[100,50] parameter(0)
      p1 = f32[50,50] parameter(1)
      c0 = f32[150,50] concatenate(p0, p1), dimensions={0}
      ROOT s0 = f32[50,50] slice(c0), slice={[100:150], [0:50]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(AlgebraicSimplifierTest, SliceOfMultipleConcatOperands) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[50,50] parameter(0)
      p1 = f32[50,50] parameter(1)
      p2 = f32[50,50] parameter(2)
      p3 = f32[50,50] parameter(3)
      c0 = f32[200,50] concatenate(p0, p1, p2, p3), dimensions={0}
      ROOT s0 = f32[98,50] slice(c0), slice={[51:149], [0:50]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Slice(m::Concatenate(m::Parameter(1), m::Parameter(2)))));
  EXPECT_THAT(m->entry_computation()->root_instruction()->slice_starts(),
              ElementsAre(1, 0));
  EXPECT_THAT(m->entry_computation()->root_instruction()->slice_limits(),
              ElementsAre(99, 50));
}

TEST_F(AlgebraicSimplifierTest, SqrtOfSelfMultiply) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[32]{0} parameter(0)
      m0 = f32[32]{0} multiply(f32[32]{0} p0, f32[32]{0} p0)
      ROOT s0 = f32[32]{0} sqrt(f32[32]{0} m0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Abs(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, ReduceOfBatchDotToContractingDimension) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    a {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    test {
      p0 = f32[32,8,5,6] parameter(0)
      p1 = f32[8,32,6,7] parameter(1)
      d = f32[32,8,5,7] dot(p0, p1),
        lhs_batch_dims={0,1},
        rhs_batch_dims={1,0},
        rhs_contracting_dims={2},
        lhs_contracting_dims={3}
     c = f32[] constant(0)
     ROOT r = f32[8,5,7] reduce(d,c), dimensions={0}, to_apply=a
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Dot(m::Parameter(0), m::Parameter(1))));
}

// Same test as above, but with the option supports_non_canonical_dots set to
// false.
TEST_F(AlgebraicSimplifierTest,
       ReduceOfBatchDotToContractingDimensionDisabled) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    a {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    test {
      p0 = f32[32,8,5,6] parameter(0)
      p1 = f32[8,32,6,7] parameter(1)
      d = f32[32,8,5,7] dot(p0, p1),
        lhs_batch_dims={0,1},
        rhs_batch_dims={1,0},
        rhs_contracting_dims={2},
        lhs_contracting_dims={3}
     c = f32[] constant(0)
     ROOT r = f32[8,5,7] reduce(d,c), dimensions={0}, to_apply=a
    }
  )";
  AlgebraicSimplifierOptions options = default_options_;
  options.set_supports_non_canonical_dots(false);
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, ReduceAddIsCommutative) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    fn1 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    fn2 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p1, p0)
    }
    test {
      p0 = f32[10,10,10] parameter(0)
      zero = f32[] constant(0)
      r1 = f32[10,10] reduce(p0, zero), dimensions={0}, to_apply=fn1
      ROOT r2 = f32[10] reduce(r1, zero), dimensions={0}, to_apply=fn2
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Reduce(m::Parameter(0), m::ConstantScalar(0))));
}

// rsqrt(pow(x, -2)) => x, for x >= 0
TEST_F(AlgebraicSimplifierTest, RsqrtOfRPower2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs0 = f32[1,32] abs(p0)
      c1 = f32[] constant(-2.0)
      broadcast = f32[1,32] broadcast(c1), dimensions={}
      power = f32[1,32] power(abs0, broadcast)
      ROOT rsqrt = f32[1, 32] rsqrt(power)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Abs(m::Parameter(0))));
}

// rsqrt(pow(x, -2)) => x
// if x is arbitrary number - no simplification
TEST_F(AlgebraicSimplifierTest, RsqrtOfRPower2_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      c1 = f32[] constant(-2.0)
      broadcast = f32[1,32] broadcast(c1), dimensions={}
      power = f32[1,32] power(p0, broadcast)
      ROOT rsqrt = f32[1, 32] rsqrt(power)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// rsqrt(1/x) => sqrt(x), for x >= 0
TEST_F(AlgebraicSimplifierTest, RsqrtDivide) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs0 = f32[1,32] abs(p0)
      c1 = f32[] constant(1.0)
      broadcast.1 = f32[1,32] broadcast(c1), dimensions={}
      divide = f32[1,32] divide(broadcast.1, abs0)
      ROOT rsqrt = f32[1,32] rsqrt(divide)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Sqrt(m::Abs(m::Parameter(0)))));
}

// rsqrt(1/x) => sqrt(x)
// if x is arbitrary number - no simplification
TEST_F(AlgebraicSimplifierTest, RsqrtDivide_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      c1 = f32[] constant(1.0)
      broadcast.1 = f32[1,32] broadcast(c1), dimensions={}
      divide = f32[1,32] divide(broadcast.1, p0)
      ROOT rsqrt = f32[1,32] rsqrt(divide)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// sqrt(x) * sqrt(x) => x, for x >= 0
TEST_F(AlgebraicSimplifierTest, MultiplySelfSqrt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs0 = f32[1,32] abs(p0)
      sqrt = f32[1,32] sqrt(abs0)
      ROOT mul = f32[1,32] multiply(sqrt, sqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Abs(m::Parameter(0))));
}

// sqrt(x) * sqrt(y) is not simplified.
TEST_F(AlgebraicSimplifierTest, MultiplySqrtDifferentOperands) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs = f32[1,32] abs(p0)
      exp = f32[1,32] exponential(p0)
      sqrt = f32[1,32] sqrt(abs)
      sqrt2 = f32[1,32] sqrt(exp)
      ROOT mul = f32[1,32] multiply(sqrt, sqrt2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// sqrt(x) * sqrt(x) ≠> x
// if x is arbitrary number - no simplification
TEST_F(AlgebraicSimplifierTest, MultiplySelfSqrt_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      sqrt = f32[1,32] sqrt(p0)
      ROOT mul = f32[1,32] multiply(sqrt, sqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// rsqrt(x) * rsqrt(x) -> 1/x, for x >= 0
TEST_F(AlgebraicSimplifierTest, MultiplySelfRsqrt) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs0 = f32[1,32] abs(p0)
      rsqrt = f32[1,32] rsqrt(abs0)
      ROOT mul = f32[1,32] multiply(rsqrt, rsqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Divide(m::Broadcast(m::ConstantScalar(1.0)),
                                   m::Abs(m::Parameter(0)))));
}

// rsqrt(x) * rsqrt(y) is not simplified.
TEST_F(AlgebraicSimplifierTest, MultiplyRsqrtDifferentOperands) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      abs = f32[1,32] abs(p0)
      exp = f32[1,32] exponential(p0)
      rsqrt = f32[1,32] rsqrt(abs)
      rsqrt2 = f32[1,32] rsqrt(exp)
      ROOT mul = f32[1,32] multiply(rsqrt, rsqrt2)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

// rsqrt(x) * rsqrt(x) -> 1/x
// if x is arbitrary number - no simplification
TEST_F(AlgebraicSimplifierTest, MultiplySelfRsqrt_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[1,32] parameter(0)
      rsqrt = f32[1,32] rsqrt(p0)
      ROOT mul = f32[1,32] multiply(rsqrt, rsqrt)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, MultiplyNegateNegate) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      neg0 = f32[] negate(p0)
      neg1 = f32[] negate(p1)
      ROOT mul = f32[] multiply(neg0, neg1)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, AbsEliminationBatchnormTraining) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[128,32,2,112]{3,2,1,0} parameter(0)
      p1 = f32[32]{0} parameter(1)
      p2 = f32[32]{0} parameter(2)
      constant = f32[] constant(0.001)
      constant.1 = s64[] constant(1)
      custom-call.1 = (f32[128,32,2,112]{3,2,1,0}, f32[32]{0}, f32[32]{0}) custom-call(p0, p1, p2, constant, constant.1), custom_call_target="__cudnn$batchNormalizationForwardTraining"
      get-tuple-element.1 = f32[128,32,2,112]{3,2,1,0} get-tuple-element(custom-call.1), index=0
      get-tuple-element.2 = f32[32]{0} get-tuple-element(custom-call.1), index=1
      get-tuple-element = f32[32]{0} get-tuple-element(custom-call.1), index=2
      abs = f32[32]{0} abs(get-tuple-element)
      ROOT %tuple = (f32[128,32,2,112]{3,2,1,0}, f32[32]{0}, f32[32]{0}) tuple(get-tuple-element.1, get-tuple-element.2, abs)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  default_options_.set_cudnn_batchnorm_forward_training_metadata(
      "__cudnn$batchNormalizationForwardTraining");
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Verify that the module doesn't have any abs node.
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kAbs), nullptr);
  EXPECT_EQ(m->entry_computation()->root_instruction()->operand(2)->opcode(),
            HloOpcode::kGetTupleElement);
}

TEST_F(AlgebraicSimplifierTest,
       AbsEliminationBatchnormTraining_NegativeTestCase) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[128,32,2,112]{3,2,1,0} parameter(0)
      p1 = f32[32]{0} parameter(1)
      p2 = f32[32]{0} parameter(2)
      constant = f32[] constant(0.001)
      constant.1 = s64[] constant(1)
      custom-call.1 = (f32[128,32,2,112]{3,2,1,0}, f32[32]{0}, f32[32]{0}) custom-call(p0, p1, p2, constant, constant.1), custom_call_target="__cudnn$batchNormalizationForwardTraining"
      get-tuple-element.1 = f32[128,32,2,112]{3,2,1,0} get-tuple-element(custom-call.1), index=0
      get-tuple-element.2 = f32[32]{0} get-tuple-element(custom-call.1), index=1
      get-tuple-element = f32[32]{0} get-tuple-element(custom-call.1), index=2
      abs = f32[32]{0} abs(get-tuple-element)
      ROOT %tuple = (f32[128,32,2,112]{3,2,1,0}, f32[32]{0}, f32[32]{0}) tuple(get-tuple-element.1, get-tuple-element.2, abs)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  default_options_.set_cudnn_batchnorm_forward_training_metadata(
      "__cudnn$batchNormalizationForwardInference");
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_NE(FindInstruction(m.get(), HloOpcode::kAbs), nullptr);
}

TEST_F(AlgebraicSimplifierTest, AbsEliminationMultiply) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p = f32[32]{0} parameter(0)
      m = f32[32]{0} multiply(p, p)
      ROOT a = f32[32]{0} abs(m)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, AbsEliminationPower2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[32]{0} parameter(0)
      c0 = f32[] constant(2)
      b0 = f32[32]{0} broadcast(c0), dimensions={}
      pow = f32[32]{0} power(p0, b0)
      ROOT a = f32[32]{0} abs(pow)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Pow(A, 2) is transformed to AA. As a result, Abs(Power(A, 2)) is
  // transformed to AA.
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Parameter(0), m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombined) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[100,4] broadcast(z), dimensions={}
    shared = f32[100,4] parameter(0)
    index0 = s32[20] parameter(1)
    index1 = s32[10] parameter(2)
    update0 = f32[20,4] parameter(3)
    update1 = f32[10,4] parameter(4)
    scatter.0 = f32[100,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=1
    scatter.1 = f32[100,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=1
    add.0 = f32[100,4] add(shared, scatter.0)
    ROOT add.1 = f32[100,4] add(add.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Optimize Add with 0
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Scatter(m::Parameter(0),
                            m::Concatenate(m::Parameter(1), m::Parameter(2)),
                            m::Concatenate(m::Parameter(3), m::Parameter(4)))));
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombinedSwapped) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[100,4] broadcast(z), dimensions={}
    shared = f32[100,4] parameter(0)
    index0 = s32[20] parameter(1)
    index1 = s32[10] parameter(2)
    update0 = f32[20,4] parameter(3)
    update1 = f32[10,4] parameter(4)
    scatter.0 = f32[100,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=1
    scatter.1 = f32[100,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=1
    add.0 = f32[100,4] add(shared, scatter.0)
    ROOT add.1 = f32[100,4] add(scatter.1, add.0)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Optimize Add with 0
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Scatter(m::Parameter(0),
                            m::Concatenate(m::Parameter(2), m::Parameter(1)),
                            m::Concatenate(m::Parameter(4), m::Parameter(3)))));
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombinedWeirdDnums) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[100,4] broadcast(z), dimensions={}
    shared = f32[100,4] parameter(0)
    index0 = s32[1,4,5] parameter(1)
    index1 = s32[1,2,5] parameter(2)
    update0 = f32[4,4,5] parameter(3)
    update1 = f32[2,4,5] parameter(4)
    scatter.0 = f32[100,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=0
    scatter.1 = f32[100,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=0
    ROOT add.1 = f32[100,4] add(scatter.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Simplify Add
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Scatter(m::Broadcast(),
                            m::Concatenate(m::Parameter(1), m::Parameter(2)),
                            m::Concatenate(m::Parameter(3), m::Parameter(4)))));
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombinedWeirdDnums2) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[100,4] broadcast(z), dimensions={}
    shared = f32[100,4] parameter(0)
    index0 = s32[4,3,1] parameter(1)
    index1 = s32[4,5,1] parameter(2)
    update0 = f32[4,4,3] parameter(3)
    update1 = f32[4,4,5] parameter(4)
    scatter.0 = f32[100,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={0},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=2
    scatter.1 = f32[100,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={0},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=2
    ROOT add.1 = f32[100,4] add(scatter.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Simplify Add
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Scatter(m::Broadcast(),
                            m::Concatenate(m::Parameter(1), m::Parameter(2)),
                            m::Concatenate(m::Parameter(3), m::Parameter(4)))));
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombinedWithBatchDim) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[3,100,4] broadcast(z), dimensions={}
    index0 = s32[3,1,4,5] parameter(0)
    index1 = s32[3,1,2,5] parameter(1)
    update0 = f32[3,4,4,5] parameter(2)
    update1 = f32[3,2,4,5] parameter(3)
    scatter.0 = f32[3,100,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={2},
              inserted_window_dims={1},
              scatter_dims_to_operand_dims={1},
              index_vector_dim=1,
              input_batching_dims={0},
              scatter_indices_batching_dims={0}
    scatter.1 = f32[3,100,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={2},
              inserted_window_dims={1},
              scatter_dims_to_operand_dims={1},
              index_vector_dim=1,
              input_batching_dims={0},
              scatter_indices_batching_dims={0}
    ROOT add.1 = f32[3,100,4] add(scatter.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Simplify Add
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  const HloInstruction* concat1;
  const HloInstruction* concat2;
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Scatter(
                  m::Broadcast(),
                  m::Concatenate(&concat1, m::Parameter(0), m::Parameter(1)),
                  m::Concatenate(&concat2, m::Parameter(2), m::Parameter(3)))));
  EXPECT_EQ(Cast<HloConcatenateInstruction>(concat1)->concatenate_dimension(),
            2);
  EXPECT_EQ(Cast<HloConcatenateInstruction>(concat2)->concatenate_dimension(),
            1);
}

TEST_F(AlgebraicSimplifierTest, ScatterAddCombinedWithBatchDim2) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
   test {
    z  = f32[] constant(0)
    init = f32[100,3,4] broadcast(z), dimensions={}
    index0 = s32[4,3,5,1] parameter(0)
    index1 = s32[2,3,5,1] parameter(1)
    update0 = f32[4,3,4,5] parameter(2)
    update1 = f32[2,3,4,5] parameter(3)
    scatter.0 = f32[100,3,4] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={2},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=3,
              input_batching_dims={1},
              scatter_indices_batching_dims={1}
    scatter.1 = f32[100,3,4] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={2},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=3,
              input_batching_dims={1},
              scatter_indices_batching_dims={1}
    ROOT add.1 = f32[100,3,4] add(scatter.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  // Simplify Add
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  const HloInstruction* concat1;
  const HloInstruction* concat2;
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Scatter(
                  m::Broadcast(),
                  m::Concatenate(&concat1, m::Parameter(0), m::Parameter(1)),
                  m::Concatenate(&concat2, m::Parameter(2), m::Parameter(3)))));
  EXPECT_EQ(Cast<HloConcatenateInstruction>(concat1)->concatenate_dimension(),
            0);
  EXPECT_EQ(Cast<HloConcatenateInstruction>(concat2)->concatenate_dimension(),
            0);
}

TEST_F(AlgebraicSimplifierTest, ScalarScatter) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  apply {
   a = f32[] parameter(0)
   b = f32[] parameter(1)
   ROOT c = f32[] add(a, b)
  }
  test {
    z  = f32[] constant(0)
    init = f32[100,4,20] broadcast(z), dimensions={}
    shared = f32[100,4,20] parameter(0)
    index0 = s32[1] parameter(1)
    index1 = s32[1] parameter(2)
    update0 = f32[4,20] parameter(3)
    update1 = f32[4,20] parameter(4)
    scatter.0 = f32[100,4,20] scatter(init, index0, update0),
              to_apply=apply,
              update_window_dims={0, 1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=0
    scatter.1 = f32[100,4,20] scatter(init, index1, update1),
              to_apply=apply,
              update_window_dims={0, 1},
              inserted_window_dims={0},
              scatter_dims_to_operand_dims={0},
              index_vector_dim=0
    ROOT add.1 = f32[100,4,20] add(scatter.0, scatter.1)
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       ScatterAddNotCombinedWhenToApplyRepeatsParameter) {
  constexpr absl::string_view kRepeatedParamHlo = R"hlo(
HloModule RepeatedParamScatters
dp0 { p0 = f32[] parameter(0) p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p0) }
dp1 { p0 = f32[] parameter(0) p1 = f32[] parameter(1)
      ROOT r = f32[] add(p1, p1) }
ENTRY main {
  op0 = f32[8] parameter(0) ix0 = s32[2,1] parameter(1)
  up0 = f32[2] parameter(2) op1 = f32[8] parameter(3)
  ix1 = s32[2,1] parameter(4) up1 = f32[2] parameter(5)
  s_lhs0 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp0
  a_lhs0 = f32[8] add(s_lhs0, op1)
  s_lhs1 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp1
  a_lhs1 = f32[8] add(s_lhs1, op1)
  s_rhs0 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp0
  a_rhs0 = f32[8] add(op1, s_rhs0)
  s_rhs1 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp1
  a_rhs1 = f32[8] add(op1, s_rhs1)
  s_cat0 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp0
  s_cat1 = f32[8] scatter(op1, ix1, up1), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp1
  a_cat = f32[8] add(s_cat0, s_cat1)
  ROOT out = (f32[8], f32[8], f32[8], f32[8], f32[8]) tuple(
      a_lhs0, a_lhs1, a_rhs0, a_rhs1, a_cat)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> repeated,
                       ParseAndReturnVerifiedModule(kRepeatedParamHlo));
  ASSERT_OK_AND_ASSIGN(
      bool repeated_changed,
      AlgebraicSimplifier(default_options_).Run(repeated.get()));
  EXPECT_FALSE(repeated_changed);
  for (const HloInstruction* item :
       repeated->entry_computation()->root_instruction()->operands()) {
    EXPECT_EQ(item->opcode(), HloOpcode::kAdd);
  }

  constexpr absl::string_view kMixedAndCommutedHlo = R"hlo(
HloModule MixedAndCommutedScatters
dp0 { p0 = f32[] parameter(0) p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p0) }
cadd { p0 = f32[] parameter(0) p1 = f32[] parameter(1)
       ROOT r = f32[] add(p1, p0) }
ENTRY main {
  op0 = f32[8] parameter(0) ix0 = s32[2,1] parameter(1)
  up0 = f32[2] parameter(2) op1 = f32[8] parameter(3)
  ix1 = s32[2,1] parameter(4) up1 = f32[2] parameter(5)
  sc0 = f32[8] scatter(op0, ix0, up0), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=dp0
  sc1 = f32[8] scatter(op1, ix1, up1), update_window_dims={}, index_vector_dim=1,
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, to_apply=cadd
  ROOT out = f32[8] add(sc0, sc1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kMixedAndCommutedHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       AlgebraicSimplifier(default_options_).Run(m.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Scatter(
                  m::AddAnyOrder(m::Scatter(m::Parameter(0), m::Parameter(1),
                                            m::Parameter(2)),
                                 m::Parameter(3)),
                  m::Parameter(4), m::Parameter(5))));
}

TEST_F(AlgebraicSimplifierTest, SwapConvOperands) {
  constexpr absl::string_view hlo_string = R"(
  HloModule m
  test {
    a = f32[3,3,160,160] parameter(0)
    b = f32[128,32,32,160] parameter(1)
    ROOT c = f32[128,32,32,160] convolution(a,b),
     window={size=32x32 pad=30_30x30_30 rhs_reversal=1x1},
     dim_labels=01bf_o01i->f01b
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  // Combine Scatters
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  const HloInstruction* conv = m->entry_computation()->root_instruction();
  EXPECT_THAT(conv,
              GmockMatch(m::Convolution(m::Parameter(1), m::Parameter(0))));
  EXPECT_EQ(conv->window().dimensions(0).size(), 3);
  EXPECT_EQ(conv->window().dimensions(1).size(), 3);
  EXPECT_EQ(conv->window().dimensions(0).window_reversal(), true);
  EXPECT_EQ(conv->window().dimensions(1).window_reversal(), true);
  EXPECT_EQ(conv->window().dimensions(0).padding_low(), 1);
  EXPECT_EQ(conv->window().dimensions(1).padding_low(), 1);
  EXPECT_EQ(conv->window().dimensions(0).padding_high(), 1);
  EXPECT_EQ(conv->window().dimensions(1).padding_high(), 1);
}

TEST_F(AlgebraicSimplifierTest, ScalarDividePredicate) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = pred[2] parameter(0)
      cvt = f32[2] convert(p0)
      p1 = f32[] parameter(1)
      bcast = f32[2] broadcast(p1), dimensions={}
      ROOT div = f32[2] divide(cvt, bcast)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_executing_on_cpu(true);
  options.set_enable_fast_math(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::MultiplyAnyOrder(
          m::Convert(m::Parameter(0)),
          m::Broadcast(m::Divide(m::ConstantScalar(1), m::Parameter(1))))));
}

TEST_F(AlgebraicSimplifierTest, MultipleDotStrengthReductions) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule test
    ENTRY test {
      a = c64[2,2] parameter(0)
      b = c64[2] parameter(1)
      cd = c64[2] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      c = f64[2,2] parameter(2)
      d = f64[2] parameter(3)
      dd = f64[2] dot(c, d), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT tuple = (c64[2], f64[2]) tuple(cd, dd)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_EQ(3, m->computation_count());
}

TEST_F(AlgebraicSimplifierTest,
       NoDotStrengthReductionWithPrecisionConfigAlgorithm) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule test
    ENTRY dot {
      a = f32[128,2]{1,0} parameter(0)
      b = f32[2]{0} parameter(1)
      ROOT dot = f32[128]{0} dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_tf32_tf32_f32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, UnaryVariadicReduce) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    fn {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      a = f32[] add(p0, p1)
      ROOT t = (f32[]) tuple(a)
    }
    test {
      p0 = f32[32,8,6,7] parameter(0)
      c = f32[] constant(0)
      ROOT r = (f32[8,6,7]) reduce(p0, c), dimensions={0}, to_apply=fn
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  ASSERT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Reduce(m::Parameter(0), m::ConstantScalar(0)))));
  ASSERT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(0)
                ->called_computations()
                .size(),
            1);
  EXPECT_THAT(m->entry_computation()
                  ->root_instruction()
                  ->operand(0)
                  ->called_computations()[0]
                  ->root_instruction(),
              GmockMatch(m::Add(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, ReplaceReduceSumOfConstantBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule ReplaceReduceSumOfConstantBroadcast

  add_f32 {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT r = f32[] add(p0, p1)
  }

  ENTRY main {
    init_value = f32[] constant(0)
    const_value = f32[] constant(1)
    const_bcast = f32[8, 128] broadcast(f32[] const_value), dimensions={}
    ROOT reduce = f32[8] reduce(f32[8, 128] const_bcast, f32[] init_value), dimensions={1}, to_apply=add_f32
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect no Reduce operation after simplification.
  EXPECT_EQ(0, reduce_count);
}

TEST_F(AlgebraicSimplifierTest, ReplaceReduceMaxWithReduceArgMax) {
  constexpr absl::string_view kModuleStr = R"(
HloModule ReplaceReduceMaxWithReduceArgMax

%reduction_computation__1.25287 (parameter.25288: bf16[], parameter.25289: s32[], parameter.25290: bf16[], parameter.25291: s32[]) -> (bf16[], s32[]) {
  %constant.25292 = pred[] constant(false)
  %parameter.25288 = bf16[] parameter(0)
  %parameter.25290 = bf16[] parameter(2)
  %compare.25293 = pred[] compare(bf16[] %parameter.25288, bf16[] %parameter.25290), direction=GT
  %compare.25294 = pred[] compare(bf16[] %parameter.25288, bf16[] %parameter.25288), direction=NE
  %or.25295 = pred[] or(pred[] %compare.25293, pred[] %compare.25294)
  %select.25300 = bf16[] select(pred[] %or.25295, bf16[] %parameter.25288, bf16[] %parameter.25290)
  %compare.25296 = pred[] compare(bf16[] %parameter.25288, bf16[] %parameter.25290), direction=EQ
  %parameter.25289 = s32[] parameter(1)
  %parameter.25291 = s32[] parameter(3)
  %compare.25297 = pred[] compare(s32[] %parameter.25289, s32[] %parameter.25291), direction=LT
  %and.25298 = pred[] and(pred[] %compare.25296, pred[] %compare.25297)
  %or.25299 = pred[] or(pred[] %or.25295, pred[] %and.25298)
  %select.25301 = s32[] select(pred[] %or.25299, s32[] %parameter.25289, s32[] %parameter.25291)
  ROOT %tuple.25302 = (bf16[], s32[]) tuple(bf16[] %select.25300, s32[] %select.25301)
}

%primitive_computation_max.25303 (parameter.25304: bf16[], parameter.25305: bf16[]) -> bf16[] {
  %parameter.25304 = bf16[] parameter(0), metadata={op_type="max" op_name="max"}
  %parameter.25305 = bf16[] parameter(1), metadata={op_type="max" op_name="max"}
  ROOT %maximum.25306 = bf16[] maximum(bf16[] %parameter.25304, bf16[] %parameter.25305), metadata={op_type="max" op_name="max"}
}

ENTRY %main {
  %p0 = bf16[384,128,19392]{2,1,0} parameter(0)

  // Variadic Reduce (ArgMax)
  %iota.25376 = s32[384,128,19392] iota(), iota_dimension=2
  %constant.25377 = bf16[] constant(-inf)
  %constant.25378 = s32[] constant(0)
  %reduce.25379 = (bf16[384,128]{1,0}, s32[384,128]{1,0}) reduce(bf16[384,128,19392]{2,1,0} %p0, s32[384,128,19392] %iota.25376, bf16[] %constant.25377, s32[] %constant.25378), dimensions={2}, to_apply=%reduction_computation__1.25287

  %get-tuple-element.25381 = s32[384,128]{1,0} get-tuple-element((bf16[384,128]{1,0}, s32[384,128]{1,0}) %reduce.25379), index=1

  // Reduce (Max)
  %constant.25382 = bf16[] constant(-inf)
  %reduce.25383 = bf16[384,128]{1,0} reduce(bf16[384,128,19392]{2,1,0} %p0, bf16[] %constant.25382), dimensions={2}, to_apply=%primitive_computation_max.25303

  ROOT %tuple.0 = (bf16[384,128]{1,0}, s32[384,128]{1,0}) tuple(%reduce.25383, %get-tuple-element.25381)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect one Reduce operation after simplification.
  EXPECT_EQ(1, reduce_count);
  auto variadic_reduce = m::Reduce().WithShape(m::Shape().IsTuple());
  auto root = m->entry_computation()->root_instruction();
  // Expect that both outputs are fed by 'variadic_reduce'.
  ASSERT_THAT(root,
              GmockMatch(m::Tuple(m::GetTupleElement(variadic_reduce, 0),
                                  m::GetTupleElement(variadic_reduce, 1))));
}

TEST_F(AlgebraicSimplifierTest, ReplaceReduceMinWithReduceArgMin) {
  constexpr absl::string_view kModuleStr = R"(
HloModule ReplaceReduceMinWithReduceArgMin

%region_3.84 (Arg_0.85: bf16[], Arg_1.86: s32[], Arg_2.87: bf16[], Arg_3.88: s32[]) -> (bf16[], s32[]) {
  %Arg_3.88 = s32[]{:T(256)} parameter(3)
  %Arg_2.87 = bf16[]{:T(512)} parameter(2)
  %Arg_1.86 = s32[]{:T(256)} parameter(1)
  %compare.93 = pred[]{:T(1024)S(6)} compare(s32[]{:T(256)} %Arg_1.86, s32[]{:T(256)} %Arg_3.88), direction=LT, metadata={op_name="lt" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %Arg_0.85 = bf16[]{:T(512)} parameter(0)
  %compare.92 = pred[]{:T(1024)S(6)} compare(bf16[]{:T(512)} %Arg_0.85, bf16[]{:T(512)} %Arg_2.87), direction=EQ, metadata={op_name="eq" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %and.94 = pred[]{:T(1024)S(6)} and(pred[]{:T(1024)S(6)} %compare.92, pred[]{:T(1024)S(6)} %compare.93), metadata={op_name="and" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %compare.90 = pred[]{:T(1024)S(6)} compare(bf16[]{:T(512)} %Arg_0.85, bf16[]{:T(512)} %Arg_0.85), direction=NE, metadata={op_name="ne" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %compare.89 = pred[]{:T(1024)S(6)} compare(bf16[]{:T(512)} %Arg_0.85, bf16[]{:T(512)} %Arg_2.87), direction=LT, metadata={op_name="lt" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %or.91 = pred[]{:T(1024)S(6)} or(pred[]{:T(1024)S(6)} %compare.89, pred[]{:T(1024)S(6)} %compare.90), metadata={op_name="or" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %select.96 = bf16[]{:T(512)} select(pred[]{:T(1024)S(6)} %or.91, bf16[]{:T(512)} %Arg_0.85, bf16[]{:T(512)} %Arg_2.87), metadata={op_name="select_n" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %or.95 = pred[]{:T(1024)S(6)} or(pred[]{:T(1024)S(6)} %or.91, pred[]{:T(1024)S(6)} %and.94), metadata={op_name="or" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %select.97 = s32[]{:T(256)} select(pred[]{:T(1024)S(6)} %or.95, s32[]{:T(256)} %Arg_1.86, s32[]{:T(256)} %Arg_3.88), metadata={op_name="select_n" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  ROOT %tuple.98 = (bf16[]{:T(512)}, s32[]{:T(256)}) tuple(bf16[]{:T(512)} %select.96, s32[]{:T(256)} %select.97)
}

%region_0.8 (Arg_0.9: bf16[], Arg_1.10: bf16[]) -> bf16[] {
  %Arg_1.10 = bf16[]{:T(512)} parameter(1)
  %Arg_0.9 = bf16[]{:T(512)} parameter(0)
  ROOT %minimum.11 = bf16[]{:T(512)} minimum(bf16[]{:T(512)} %Arg_0.9, bf16[]{:T(512)} %Arg_1.10), metadata={op_name="jit(ScaMTPUTopK)/jit(main)/jit(ScaMTPUTopK)/jit(jit_ScaMTPUTopK)/reduce_min[axes=(2,)]" source_file="<ipython-input-4-4f3bd086a82e>" source_line=8}
}

ENTRY %main {
  %param_0.3 = bf16[1024,1024,2048]{2,0,1:T(8,128)(2,1)} parameter(0)

  // ArgMin
  %iota.5.clone.1 = s32[1024,1024,2048]{2,0,1:T(8,128)} iota(), iota_dimension=2, metadata={op_name="jit(ScaMTPUTopK)/jit(main)/jit(ScaMTPUTopK)/jit(jit_ScaMTPUTopK)/iota[dtype=int32 shape=(1024, 1024, 2048) dimension=2]" source_file="<ipython-input-4-4f3bd086a82e>" source_line=12}
  %constant.24 = bf16[]{:T(512)} constant(inf)
  %constant.23 = s32[]{:T(256)} constant(0)
  %reduce.3 = (bf16[1024,1024]{0,1:T(8,128)(2,1)}, s32[1024,1024]{0,1:T(8,128)}) reduce(bf16[1024,1024,2048]{2,0,1:T(8,128)(2,1)} %param_0.3, s32[1024,1024,2048]{2,0,1:T(8,128)} %iota.5.clone.1, bf16[]{:T(512)} %constant.24, s32[]{:T(256)} %constant.23), dimensions={2}, to_apply=%region_3.84

  %gte.0 = s32[1024,1024]{0,1:T(8,128)} get-tuple-element(%reduce.3), index=1

  // ReduceMin
  %constant.25 = bf16[]{:T(512)} constant(inf)
  %reduce.4 = bf16[1024,1024]{0,1:T(8,128)(2,1)} reduce(bf16[1024,1024,2048]{2,0,1:T(8,128)(2,1)} %param_0.3, bf16[]{:T(512)} %constant.25), dimensions={2}, to_apply=%region_0.8

  ROOT %tuple.0 = (bf16[1024,1024]{0,1:T(8,128)(2,1)}, s32[1024,1024]{0,1:T(8,128)}) tuple(%reduce.4, %gte.0)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect one Reduce operation after simplification.
  EXPECT_EQ(1, reduce_count);
  auto variadic_reduce = m::Reduce().WithShape(m::Shape().IsTuple());
  auto root = m->entry_computation()->root_instruction();
  // Expect that both outputs are fed by 'variadic_reduce'.
  ASSERT_THAT(root,
              GmockMatch(m::Tuple(m::GetTupleElement(variadic_reduce, 0),
                                  m::GetTupleElement(variadic_reduce, 1))));
}

TEST_F(AlgebraicSimplifierTest, UnaryVariadicReduceWindow) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    fn {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      a = f32[] add(p0, p1)
      ROOT t = (f32[]) tuple(a)
    }
    test {
      p0 = f32[32,8,6,7] parameter(0)
      c = f32[] constant(0)
      ROOT r = (f32[32,8,6,7]) reduce-window(p0, c), to_apply=fn, window={size=1x1x1x1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::ReduceWindow(m::Parameter(0), m::ConstantScalar(0)))));
  ASSERT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(0)
                ->called_computations()
                .size(),
            1);
  EXPECT_THAT(m->entry_computation()
                  ->root_instruction()
                  ->operand(0)
                  ->called_computations()[0]
                  ->root_instruction(),
              GmockMatch(m::Add(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndPadReorder) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      c1 = pred[] constant(true)
      b2 = pred[32,1,768]{2,1,0} broadcast(pred[] c1), dimensions={}
      c3 = pred[] constant(false)
      ROOT p4 = pred[4096,1,768]{2,1,0} pad(pred[32,1,768]{2,1,0} b2, pred[] c3), padding=0_4064x0_0x0_0
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(
                  m::Pad(m::Broadcast(m::Constant()), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndPadReorderWithUse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      c1 = pred[] constant(true)
      b2 = pred[1,768,32]{2,1,0} broadcast(pred[] c1), dimensions={}
      c3 = pred[] constant(false)
      p4 = pred[1,768,4096]{2,1,0} pad(pred[1,768,32]{2,1,0} b2, pred[] c3), padding=0_0x0_0x0_4064
      ROOT p5 = (pred[1,768,4096]{2,1,0}) tuple(pred[1,768,4096]{2,1,0} p4)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(
                  m::Pad(m::Broadcast(m::Constant()), m::Constant())))));
}

TEST_F(AlgebraicSimplifierTest, BroadcastAndPadReorderWithNonScalar) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      c1 = pred[32] parameter(0)
      b2 = pred[1,768,32]{2,1,0} broadcast(pred[32] c1), dimensions={2}
      c3 = pred[] constant(false)
      p4 = pred[1,768,4096]{2,1,0} pad(pred[1,768,32]{2,1,0} b2, pred[] c3), padding=0_0x0_0x0_4064
      ROOT p5 = (pred[1,768,4096]{2,1,0}) tuple(pred[1,768,4096]{2,1,0} p4)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(
                  m::Pad(m::Broadcast(m::Parameter()), m::Constant())))));
}

// Test that dynamic-update-slice with a scalar broadcast becomes a pad when the
// start_indices are too big.
TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfBroadcastToPadOob) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  constant.546 = f32[] constant(0)
  broadcast.467 = f32[2]{0} broadcast(constant.546), dimensions={}
  parameter.1 = f32[1]{0} parameter(0)
  constant.551 = s32[] constant(2)
  ROOT dynamic-update-slice.44 = f32[2]{0} dynamic-update-slice(broadcast.467, parameter.1, constant.551)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  VLOG(2) << "Before rewrite dus->pad\n" << module->ToString();
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite dus->pad\n" << module->ToString();
  auto* pad = module->entry_computation()->root_instruction();
  EXPECT_THAT(pad,
              GmockMatch(m::Pad(m::Parameter(0), m::ConstantScalar(0.0f))));
  EXPECT_FALSE(HasInteriorPadding(pad->padding_config()));
  ASSERT_EQ(pad->padding_config().dimensions_size(), 1);
  EXPECT_EQ(pad->padding_config().dimensions(0).edge_padding_low(), 1);
  EXPECT_EQ(pad->padding_config().dimensions(0).edge_padding_high(), 0);
}

// Test folding of dynamic_slice(iota, index) -> clamp(index, 0, size-1)
TEST_F(AlgebraicSimplifierTest, DynamicSliceOfIota) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  %cst = s32[2]{0} constant({0, 1})
  %index = u32[] parameter(0)
  ROOT %dynamic-slice = s32[1]{0} dynamic-slice(s32[2]{0} %cst, u32[] %index),
                                  dynamic_slice_sizes={1}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite \n" << module->ToString();

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Convert(
                  m::Clamp(m::Constant(), m::Parameter(0), m::Constant())))));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfLargeIotaS32Index) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule module

ENTRY main {
  iota = s32[2147483653]{0} iota(), iota_dimension=0
  index = s32[] parameter(0)
  ROOT ds = s32[1]{0} dynamic-slice(iota, index), dynamic_slice_sizes={1}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Clamp(
                  m::ConstantScalar(0), m::Parameter(0),
                  m::ConstantScalar(std::numeric_limits<int32_t>::max())))));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfLargeIotaU32Index) {
  constexpr absl::string_view kHloString = R"hlo(
HloModule module

ENTRY main {
  iota = u32[4294967301]{0} iota(), iota_dimension=0
  index = u32[] parameter(0)
  ROOT ds = u32[1]{0} dynamic-slice(iota, index), dynamic_slice_sizes={1}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Clamp(
                  m::ConstantScalar(0U), m::Parameter(0),
                  m::ConstantScalar(std::numeric_limits<uint32_t>::max())))));
}

// Test of converting dynamic-slice indices to zeros on dims with the full size.
TEST_F(AlgebraicSimplifierTest, DynamicSliceTrivialIndices) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  %operand = s32[2,2] parameter(0)
  %index = u32[] parameter(1)
  ROOT %dynamic-slice = s32[2,1] dynamic-slice(%operand, %index, %index),
    dynamic_slice_sizes={2,1}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite \n" << module->ToString();

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicSlice(m::Parameter(0), m::Constant(),
                                         m::Parameter(1))));
}

// Test folding of clamp(pid, 0, limit) -> pid
TEST_F(AlgebraicSimplifierTest, ClampOfPartitionId) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  %pid = u32[] partition-id()
  %low = u32[] constant(0)
  %high = u32[] constant(5)
  ROOT %c = u32[] clamp(%low, %pid, %high)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/1,
                                                /*num_partitions=*/6));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite \n" << module->ToString();

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::PartitionId()));
}

TEST_F(AlgebraicSimplifierTest, ConstantToIota) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  %cst = s32[4] constant({0, 25, 50, 75})
  ROOT %s = s32[4] copy(s32[4] %cst)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite \n" << module->ToString();

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Multiply(m::Iota(), m::Broadcast())));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfStridedIota) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY f {
  %cst = s32[4] constant({0, 25, 50, 75})
  %index = u32[] parameter(0)
  ROOT %dynamic-slice = s32[1]{0} dynamic-slice(s32[4]{0} %cst, u32[] %index),
                                  dynamic_slice_sizes={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());
  VLOG(2) << "After rewrite \n" << module->ToString();

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(
                  m::Multiply(m::Convert(m::Clamp()), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, AbsEliminationSelMaxBcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[32]{0} parameter(0)
      p1 = pred[32]{0} parameter(1)
      zero = f32[] constant(0.0)
      bcast = f32[32] broadcast(zero), dimensions={}
      m = f32[32]{0} maximum(p0, bcast)
      s = f32[32]{0} select(p1, bcast, m)
      ROOT a = f32[32]{0} abs(s)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Select(
                  m::Parameter(1), m::Broadcast(m::ConstantScalar()),
                  m::MaximumAnyOrder(m::Parameter(0),
                                     m::Broadcast(m::ConstantScalar())))));
}

TEST_F(AlgebraicSimplifierTest, AbsEliminationIota) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    e {
      i = s32[3,2] iota(), iota_dimension=0
      ROOT a = s32[3,2] abs(i)
    }
  )"));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Iota()));
}

TEST_F(AlgebraicSimplifierTest, DoesNotFoldSignedIntegerSquareAbsSelect) {
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY test {
      p0 = s8[4]{0} parameter(0)
      mul = s8[4]{0} multiply(p0, p0)
      zero = s8[] constant(0)
      bcast = s8[4]{0} broadcast(zero), dimensions={}
      cmp = pred[4]{0} compare(mul, bcast), direction=LT
      abs = s8[4]{0} abs(mul)
      ROOT select = s8[4]{0} select(cmp, abs, mul)
    }
  )"));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());

  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kSelect);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kCompare);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kAbs);
  EXPECT_EQ(root->operand(2)->opcode(), HloOpcode::kMultiply);
  EXPECT_EQ(root->operand(0)->operand(0), root->operand(2));
  EXPECT_EQ(root->operand(1)->operand(0), root->operand(2));
}

TEST_F(AlgebraicSimplifierTest, SimplifyRedundantBitcastConvert) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      p1 = s32[10] parameter(1)
      b0 = u32[10] bitcast-convert(p0)
      b1 = u32[10] bitcast-convert(p1)
      c = u32[20] concatenate(b0, b1), dimensions={0}
      ROOT out = s32[20] bitcast-convert(c)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SimplifyTautologicalBitcastConvert) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = bf16[10] parameter(0)
      ROOT out = bf16[10] bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest,
       SimplifyBitcastConvertWithSameShapeIgnoringElementType) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      ROOT out = u32[10] bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options;
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
  options.set_is_layout_sensitive(true);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
  options.set_rewrite_no_op_bitcast_convert_to_bitcast(true);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast()));
}

class SimplifyNoOpBitcastConvertTest : public AlgebraicSimplifierTest {
  void SetUp() override {
    AlgebraicSimplifierTest::SetUp();
    default_options_.set_is_layout_sensitive(true);
    default_options_.set_rewrite_no_op_bitcast_convert_to_bitcast(true);
  }
};

TEST_F(SimplifyNoOpBitcastConvertTest,
       SimplifyBitcastConvertToNarrowerBitwidth) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      ROOT out = s16[10,2] bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast()));
}

TEST_F(SimplifyNoOpBitcastConvertTest,
       SimplifyBitcastConvertFromPredToNarrowerBitwidth) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      ROOT out = pred[10,4] bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast()));
}

TEST_F(SimplifyNoOpBitcastConvertTest,
       DoNotSimplifyBitcastConvertToNonMinorDim) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10]{0} parameter(0)
      ROOT out = s16[10,2]{0,1} bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(SimplifyNoOpBitcastConvertTest,
       DoNotSimplifyBitcastConvertFromNonPackedDim) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s4[5,2]{1,0:E(8)} parameter(0)
      ROOT out = s8[5]{0} bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(SimplifyNoOpBitcastConvertTest, SimplifyBitcastConvertToWiderBitwidth) {
  constexpr absl::string_view kModuleStr = R"(
m {
  a = s4[3,5,2]{2,1,0:E(4)} parameter(0)
  b = s8[3,5]{1,0} bitcast-convert(a)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast()));
}

TEST_F(SimplifyNoOpBitcastConvertTest,
       SimplifyBitcastConvertFromPredToWiderBitwidth) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = pred[10,4] parameter(0)
      ROOT out = s32[10] bitcast-convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast()));
}

TEST_F(AlgebraicSimplifierTest, SimplifyBitcastConvertChain) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s16[10] parameter(0)
      b1 = bf16[10] bitcast-convert(p0)
      b2 = u16[10] bitcast-convert(b1)
      b3 = f16[10] bitcast-convert(b2)
      ROOT out = s16[10] bitcast-convert(b3)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::BitcastConvert(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest,
       DoNotSimplifyBitcastConvertChainWithDifferentBitWidths) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[2] parameter(0)
      b1 = s16[2,2] bitcast-convert(p0)
      ROOT out = u8[2,2,2] bitcast-convert(b1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       DoNotSimplifyRedundantBitcastConvertWithControlDep) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      p1 = s32[10] parameter(1)
      p2 = s32[10] parameter(2)
      p3 = s32[10] parameter(3)
      add0 = s32[10] add(p2, p3)
      b0 = s32[1, 10] bitcast(p0)
      ROOT b1 = s32[1, 1, 10] bitcast(b0), control-predecessors={add0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // b1 has a control dep, we don't expect the graph to change.
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       DoNotSimplifyRedundantBitcastWithControlSuccessor) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      p1 = s32[10] parameter(1)
      p2 = s32[10] parameter(2)
      b0 = s32[1, 10] bitcast(p0)
      b1 = s32[1, 1, 10] bitcast(b0)
      add0 = s32[10] add(p1, p2), control-predecessors={b1}
      ROOT t = (s32[1, 1, 10], s32[10]) tuple(b1, add0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  // Folding b1 into b0 would drop the b1 -> add0 ordering edge.
  ASSERT_OK_AND_ASSIGN(bool changed,
                       AlgebraicSimplifier(default_options_).Run(m.get()));
  EXPECT_FALSE(changed);
  ASSERT_OK(verifier().Run(m.get()).status());
  HloInstruction* b1 = FindInstruction(m.get(), "b1");
  HloInstruction* add0 = FindInstruction(m.get(), "add0");
  ASSERT_NE(b1, nullptr);
  EXPECT_THAT(b1, GmockMatch(m::Bitcast(m::Bitcast(m::Parameter(0)))));
  EXPECT_THAT(b1->control_successors(), ElementsAre(add0));
  EXPECT_EQ(m->entry_computation()->root_instruction()->operand(0), b1);
}

TEST_F(AlgebraicSimplifierTest, SimplifyOptimizationBarrier) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY entry {
      param.0 = f32[] parameter(0)
      param.1 = f32[] parameter(1)
      add.0 = f32[] add(param.0, param.1)
      sub.0 = f32[] subtract(param.0, param.1)
      mul.0 = f32[] multiply(param.0, param.1)
      tuple.0 = (f32[], f32[], f32[]) tuple(mul.0, sub.0, add.0)
      b = (f32[], f32[], f32[]) opt-barrier(tuple.0)
      gte.0 = f32[] get-tuple-element(b), index=1
      ROOT  t = (f32[], f32[]) tuple(mul.0,gte.0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(1)
                ->operand(0)
                ->operand(0)
                ->operand_count(),
            3);
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(1)
                ->operand(0)
                ->operand(0)
                ->operand_count(),
            2);
}

TEST_F(AlgebraicSimplifierTest, SimplifyOptimizationBarrierWithOriginalValue) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY entry {
      param.0 = f32[] parameter(0)
      param.1 = f32[] parameter(1)
      add.0 = f32[] add(param.0, param.1)
      sub.0 = f32[] subtract(param.0, param.1)
      mul.0 = f32[] multiply(param.0, param.1)
      tuple.0 = (f32[], f32[], f32[]) tuple(mul.0, sub.0, add.0), origin={({"mul.0"}, {"sub.0"}, {"add.0"})}
      b = (f32[], f32[], f32[]) opt-barrier(tuple.0), origin={({"b" {0}}, {"b" {1}}, {"b" {2}})}
      gte.0 = f32[] get-tuple-element(b), index=1
      ROOT t = (f32[]) tuple(gte.0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       AlgebraicSimplifier(default_options_).Run(m.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(verifier().Run(m.get()), absl_testing::IsOk());
  const HloInstruction* b = FindInstruction(m.get(), "b");
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(b->shape().tuple_shapes().size(), 1);
  ASSERT_NE(b->original_value(), nullptr);
  EXPECT_EQ(b->original_value()->original_array({0})->instruction_name, "b");
  EXPECT_EQ(b->original_value()->original_array({0})->shape_index,
            ShapeIndex({1}));
}

TEST_F(AlgebraicSimplifierTest, DoNotSimplifyOptimizationBarrierSideEffects) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY entry {
      param.0 = f32[] parameter(0)
      param.1 = f32[] parameter(1)
      sub.0 = f32[] subtract(param.0, param.1)
      mul.0 = f32[] multiply(param.0, param.1)
      effect = f32[] custom-call(), custom_call_target="Dummy", custom_call_has_side_effect=true
      tuple.0 = (f32[], f32[], f32[]) tuple(mul.0, sub.0, effect)
      b = (f32[], f32[], f32[]) opt-barrier(tuple.0)
      gte.0 = f32[] get-tuple-element(b), index=1
      ROOT  t = (f32[], f32[]) tuple(mul.0,gte.0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(1)
                ->operand(0)
                ->operand(0)
                ->operand_count(),
            3);
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, SimplifyOptimizationBarrierTokens) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY entry {
      param.0 = f32[] parameter(0)
      param.1 = f32[] parameter(1)
      add.0 = f32[] add(param.0, param.1)
      sub.0 = f32[] subtract(param.0, param.1)
      mul.0 = f32[] multiply(param.0, param.1)
      tok = token[] after-all()
      tuple.0 = (f32[], f32[], f32[], token[]) tuple(mul.0, sub.0, add.0, tok)
      b = (f32[], f32[], f32[], token[]) opt-barrier(tuple.0)
      gte.0 = f32[] get-tuple-element(b), index=1
      ROOT  t = (f32[], f32[]) tuple(mul.0,gte.0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(1)
                ->operand(0)
                ->operand(0)
                ->operand_count(),
            4);
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_EQ(m->entry_computation()
                ->root_instruction()
                ->operand(1)
                ->operand(0)
                ->operand(0)
                ->operand_count(),
            3);
}

TEST_F(AlgebraicSimplifierTest, GTETupleShardingLoss) {
  // Verify the gte(tuple) folding does not happen if it loses sharding info.
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0), sharding={devices=[2]0,1}
      t = (s32[10]) tuple(p0)
      ROOT %gte = s32[10] get-tuple-element(t), index=0, sharding={replicated}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceShapeLayout) {
  // Verify we maintain layout when optimizing dynamic-slice
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = u32[]{:T(128)} parameter(0)
      %constant.1 = s32[4]{0:T(128)} constant({0, 16, 32, 48})
      %dynamic-slice = s32[1]{0:T(128)} dynamic-slice(s32[4]{0:T(128)} %constant.1, u32[] %p0), dynamic_slice_sizes={1}
      ROOT t = (s32[1]{0:T(128)}) tuple(dynamic-slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  const Shape& slice_shape =
      m->entry_computation()->root_instruction()->operand(0)->shape();
  EXPECT_TRUE(slice_shape.has_layout());
  EXPECT_EQ(slice_shape.layout().tiles().size(), 1);
}

// Fold a sequence of copy bitcast copy
TEST_F(AlgebraicSimplifierTest, CopyBitcastCopy) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
     fusion.1235 = bf16[1600,50,512]{2,0,1:T(8,128)(2,1)} parameter(0)
     copy.3038 = bf16[1600,50,512]{0,2,1:T(8,128)(2,1)} copy(fusion.1235)
     bitcast.8 = bf16[1600,50,16,32]{0,3,2,1:T(8,128)(2,1)} bitcast(copy.3038)
     copy.3045 = bf16[1600,50,16,32]{1,3,2,0:T(8,128)(2,1)} copy(bitcast.8)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Copy(m::Parameter()))));
}

TEST_F(AlgebraicSimplifierTest, CopyBitcastCopyDimSize1) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
     param.8 = f32[9, 1, 12]{2,1,0} parameter(0)
     transpose.1 = f32[1,12,9]{1,0,2} transpose(param.8), dimensions={1,2,0}
     copy.4 = f32[1,12,9]{2,1,0} copy(transpose.1)
     bitcast.15 = f32[1,108]{1,0} bitcast(copy.4)
     copy.1 = f32[1,108]{0,1} copy(bitcast.15)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Bitcast(m::Copy(m::Parameter())))));
}

TEST_F(AlgebraicSimplifierTest, CopyBitcastCopy2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m

    ENTRY test {
     %Arg_0.1 = f32[8,3,3,7,7]{4,0,3,2,1:T(8,128)} parameter(0)
     %copy.1 = f32[8,3,3,7,7]{4,3,2,1,0:T(8,128)} copy(f32[8,3,3,7,7]{4,0,3,2,1:T(8,128)} %Arg_0.1)
     %bitcast = f32[1,72,7,7]{3,2,1,0:T(8,128)} bitcast(f32[8,3,3,7,7]{4,3,2,1,0:T(8,128)} %copy.1)
     %copy.2 = f32[1,72,7,7]{1,3,2,0:T(8,128)} copy(f32[1,72,7,7]{3,2,1,0:T(8,128)} %bitcast)
    }
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, CopyReshapeCopy3) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m

  ENTRY main {
  p = f32[2,3]{0,1} parameter(0)
  copy = f32[2,3]{1,0} copy(p)
  reshape = f32[3,2]{1,0} bitcast(copy)
  ROOT copy.1 = f32[3,2]{0,1} copy(reshape)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  VLOG(3) << "Module " << m->ToString();
}

TEST_F(AlgebraicSimplifierTest, CopyReshapeCopy4) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m

  ENTRY main {
    p = f32[6,2,3]{0,1,2} parameter(0)
    copy.0 = f32[6,2,3]{0,2,1} copy(p)
    reshape = f32[2,3,6]{1,0,2} bitcast(copy.0)
    ROOT copy.1 = f32[2,3,6]{0,1,2} copy(reshape)
})";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_FALSE(simplifier.Run(m.get()).value());
  VLOG(3) << "Module " << m->ToString();
}

TEST_F(AlgebraicSimplifierTest, BitcastCopyChain) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m

  ENTRY main {
   p.0 = f32[4,32,32,1]{2,3,1,0} parameter(0)
   reshape.30 = f32[4,32,1,1,32]{4,1,0,3,2} reshape(p.0)
   transpose.1757 = f32[4,1,1,32,32]{3,4,0,1,2} transpose(reshape.30), dimensions={0,3,2,4,1}
   copy.3 = f32[4,1,1,32,32]{4,3,0,2,1} copy(transpose.1757)
   reshape.1758 = f32[4,1,1,1024]{3,2,1,0} reshape(copy.3)
   transpose.61 = f32[1024,4,1,1]{0,3,2,1} transpose(reshape.1758), dimensions={3,0,1,2}
   copy.4 = f32[1024,4,1,1]{0,1,3,2} copy(transpose.61)
   ROOT reshape.107 = f32[1024,4]{0,1} reshape(copy.4)
   })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE(m->ToString());
  ASSERT_TRUE(result);
  EXPECT_NE(FindInstruction(m.get(), "copy.3"), nullptr);
}

// Make sure that the following copy-bitcast-copy is not transformed via
// SwapCopyBitcastCopy function. If SwapCopyBitcastCopy does not fire, in this
// case, the last copy will be turned into a bitcast by HandleCopy.
TEST_F(AlgebraicSimplifierTest, BitcastCopyChainSmall) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   ENTRY %main (para.0: f32[4,1,1,32,32]) -> f32[1024,4,1,1] {
    %para.0 = f32[4,1,1,32,32]{3,4,0,1,2} parameter(0)
    %copy.0 = f32[4,1,1,32,32]{4,3,0,2,1} copy(%para.0)
    %bitcast.0 = f32[1024,4,1,1]{0,3,2,1} bitcast(%copy.0)
    ROOT %copy.1 = f32[1024,4,1,1]{0,1,3,2} copy(%bitcast.0)
  }

  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  SCOPED_TRACE(m->ToString());
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE(m->ToString());
  ASSERT_TRUE(result);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Bitcast(m::Copy(m::Parameter(0))))));
}

TEST_F(AlgebraicSimplifierTest, BitcastUndoesBitcast) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   ENTRY %main (p0: f32[32]) -> f32[1, 32, 32] {
    %p0 = f32[32]{0} parameter(0)
    %bitcast.0 = f32[1,32]{1, 0} bitcast(%p0)
    %bitcast.1 = f32[32]{0} bitcast(%bitcast.0)
    ROOT %broadcast = f32[1, 32, 32]{2, 1, 0} broadcast(%bitcast.1), dimensions={1}
  }

  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  SCOPED_TRACE(m->ToString());
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE(m->ToString());
  ASSERT_TRUE(result);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, BitcastUnaryBitcast) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(e {
    p0 = f32[10, 20] parameter(0)
    b1 = f32[200] bitcast(p0)
    neg = f32[200] negate(b1)
    b2 = f32[20, 10] bitcast(neg)
    t = tuple(b1, b2)
  })"));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  ASSERT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Bitcast(m::Parameter(0)),
                                  m::Bitcast(m::Negate(m::Parameter(0))))));
}

TEST_F(AlgebraicSimplifierTest, BitcastElementwiseFusionBitcast) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
  HloModule test

  wrapped_negate {
    param0 = f32[200] parameter(0)
    ROOT negate = f32[200] negate(param0)
  }

  ENTRY main {
    p0 = f32[10, 20] parameter(0)
    b1 = f32[200] bitcast(p0)
    fusion = f32[200] fusion(b1), kind=kLoop, calls=wrapped_negate
    b2 = f32[20, 10] bitcast(fusion)
    t = tuple(b1, b2)
  })"));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, BitcastUnaryBitcast_MultiUser) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(e {
    p0 = f32[10, 20] parameter(0)
    b1 = f32[200] bitcast(p0)
    neg = f32[200] negate(b1)
    b2 = f32[20, 10] bitcast(neg)
    t = (f32[20, 10], f32[200]) tuple(b2, neg)
  })"));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, BitcastUnaryBitcast_ElementTypeChange) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(e {
    p0 = f32[10, 20] parameter(0)
    b1 = s32[200] bitcast(p0)
    neg = s32[200] negate(b1)
    b2 = f32[20, 10] bitcast(neg)
    ROOT t = f32[20, 10] bitcast(neg)
  })"));
  // Should not simplify because bitcasts change element type.
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, BitcastUnaryBitcast_TilingChange) {
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(R"(
    e {
      p0 = s32[2,512]{1,0:T(2,128)} parameter(0)
      b1 = s32[512,2]{1,0:T(8,128)} bitcast(p0)
      neg = s32[512,2]{1,0:T(8,128)} negate(b1)
      b2 = s32[2,512]{1,0:T(2,128)} bitcast(neg)
    }
  )"));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  ASSERT_FALSE(AlgebraicSimplifier(options).Run(m.get()).value());
}

// Reverse(Reverse(A)) ==> A.
TEST_F(AlgebraicSimplifierTest, RemoveIdenticalNestedReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[100,1,100,512] parameter(0)
      r0 = bf16[100,1,100,512] reverse(p0), dimensions={1,2}
      ROOT r1 = bf16[100,1,100,512] reverse(r0), dimensions={1,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(0)));
}

// Reverse(Reverse(A)) ==> Reverse(A).
TEST_F(AlgebraicSimplifierTest, ShrinkNestedReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[100,1,100,512] parameter(0)
      r0 = bf16[100,1,100,512] reverse(p0), dimensions={1,2,3}
      ROOT r1 = bf16[100,1,100,512] reverse(r0), dimensions={1,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Reverse(m::Parameter(0))));
}

// reverse(ElementWiseBinOp(x, constant)) ==> ElementWiseBinOp(reverse(x),
// constant)
TEST_F(AlgebraicSimplifierTest, SwapConstantEwboWithReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[100,1,100,512] parameter(0)
      constant0 = bf16[] constant(1)
      const = bf16[100,1,100,512] broadcast(constant0), dimensions={}
      ewbo0 = bf16[100,1,100,512] add(p0, const)
      ROOT r0 = bf16[100,1,100,512] reverse(ewbo0), dimensions={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Reverse(m::Parameter(0)),
                                      m::Broadcast(m::Constant()))));
}

// reverse(ElementWiseBinOp(constant, x)) ==> ElementWiseBinOp(constant,
// reverse(x))
TEST_F(AlgebraicSimplifierTest, SwapConstantEwboWithReverse2) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[100,1,100,512] parameter(0)
      constant0 = bf16[] constant(1)
      const = bf16[100,1,100,512] broadcast(constant0), dimensions={}
      ewbo0 = bf16[100,1,100,512] add(const, p0)
      ROOT r0 = bf16[100,1,100,512] reverse(ewbo0), dimensions={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Add(m::Broadcast(m::Constant()),
                                      m::Reverse(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SwapConstantMapWithReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    mapped_computation {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      mul = bf16[] multiply(lhs, rhs)
      ROOT add = bf16[] add(mul, rhs)
    }
    ENTRY test {
      p0 = bf16[100,1,100,512] parameter(0)
      constant0 = bf16[] constant(1)
      const = bf16[100,1,100,512] broadcast(constant0), dimensions={}
      map0 = bf16[100,1,100,512] map(const, p0), dimensions={0,1,2,3},
          to_apply=mapped_computation
      ROOT r0 = bf16[100,1,100,512] reverse(map0), dimensions={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Map(m::Broadcast(m::Constant()),
                                      m::Reverse(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, DoNotSwapConstantFusionWithReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    fused_computation {
      lhs = f32[4] parameter(0)
      rhs = f32[4] parameter(1)
      c = f32[4] constant({1, 2, 3, 4})
      add0 = f32[4] add(lhs, rhs)
      ROOT add1 = f32[4] add(add0, c)
    }
    ENTRY test {
      p0 = f32[4] parameter(0)
      c0 = f32[] constant(1)
      b0 = f32[4] broadcast(c0), dimensions={}
      fusion = f32[4] fusion(b0, p0), kind=kLoop, calls=fused_computation
      ROOT r0 = f32[4] reverse(fusion), dimensions={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, simplifier.Run(m.get()));
  EXPECT_FALSE(result);
}

TEST_F(AlgebraicSimplifierTest, FullSliceScatterFollowedByReverse) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    update_computation {
      lhs = f32[] parameter(0)
      ROOT rhs = f32[] parameter(1)
    }
    ENTRY main {
      p0 = f32[4] parameter(0)
      zero = f32[] constant(0)
      operand = f32[4] broadcast(zero), dimensions={}
      indices = s32[0] constant({})
      scatter = f32[4] scatter(operand, indices, p0),
          update_window_dims={0},
          inserted_window_dims={},
          scatter_dims_to_operand_dims={},
          index_vector_dim=0,
          to_apply=update_computation
      ROOT reverse = f32[4] reverse(scatter), dimensions={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, simplifier.Run(m.get()));
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Reverse(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, SquaredComplexSqrtIsFloat) {
  const absl::string_view kModuleStr = R"(
  HloModule module

  ENTRY entry {
    arg = c64[7]{0} parameter(0)
    multiply = c64[7]{0} multiply(arg, arg)
    ROOT sqrt = c64[7]{0} sqrt(multiply)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  // sqrt(A*A) => |A| optimization is gated behind fast math flag.
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Convert(m::Abs(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest, SquaredSqrtIsAbsUnderFastMath) {
  const absl::string_view kModuleStr = R"(
  HloModule module

  ENTRY entry {
    arg = f32[7]{0} parameter(0)
    multiply = f32[7]{0} multiply(arg, arg)
    ROOT sqrt = f32[7]{0} sqrt(multiply)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fast_math(true);
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  ASSERT_TRUE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Abs(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, SquaredSqrtNotFoldedByDefault) {
  const absl::string_view kModuleStr = R"(
  HloModule module

  ENTRY entry {
    arg = f32[7]{0} parameter(0)
    multiply = f32[7]{0} multiply(arg, arg)
    ROOT sqrt = f32[7]{0} sqrt(multiply)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(m.get()).ok());
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(
      root, GmockMatch(m::Sqrt(m::Multiply(m::Parameter(0), m::Parameter(0)))));
}

// Don't replace root instruction with the copy-to-operand optimization if
// sharding is applied.
TEST_F(AlgebraicSimplifierTest, RootCopySharding) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = bf16[8] parameter(0)
      ROOT r0 = bf16[8] copy(p0), sharding={devices=[8]0,1,2,3,4,5,6,7}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_FALSE(result);
  auto* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Copy(m::Parameter(0))));
}

// non-contiguous degenerate dimensions adding
// reverse(DegenerateDimensionAddingReshape(x)) ==>
// DegenerateDimensionAddingReshape(reverse(x))
TEST_F(AlgebraicSimplifierTest,
       SwapNonContiguousDegenerateDimensionAddingReshapeAndReverse) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {3, 4, 5}), "param0"));

  HloInstruction* reshape1 =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1, 3, 1, 4, 1, 5}), param0));
  std::vector<int64_t> dims{0, 1, 3, 4};
  absl::Span<const int64_t> rev_dims = absl::MakeSpan(dims);
  builder.AddInstruction(HloInstruction::CreateReverse(
      ShapeUtil::MakeShape(F32, {1, 3, 1, 4, 1, 5}), reshape1, rev_dims));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reverse(m::Reshape(m::Parameter(0)))));
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  ASSERT_TRUE(result);
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  std::vector<int64_t> after_rewrite_dims{0, 1};
  absl::Span<const int64_t> after_rewrite_rev_dims =
      absl::MakeSpan(after_rewrite_dims);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Reverse())));
  EXPECT_THAT(computation->root_instruction()->operand(0)->dimensions(),
              after_rewrite_rev_dims);
}

// contiguous degenerate dimensions adding
// reverse(DegenerateDimensionAddingReshape(x)) ==>
// DegenerateDimensionAddingReshape(reverse(x))
TEST_F(AlgebraicSimplifierTest,
       SwapContiguousDegenerateDimensionAddingReshapeAndReverse) {
  auto m = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  HloInstruction* param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {3, 4, 5}), "param0"));

  HloInstruction* reshape1 =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {3, 1, 1, 1, 4, 1, 5}), param0));
  std::vector<int64_t> dims{0, 1, 3, 4};
  absl::Span<const int64_t> rev_dims = absl::MakeSpan(dims);
  builder.AddInstruction(HloInstruction::CreateReverse(
      ShapeUtil::MakeShape(F32, {3, 1, 1, 1, 4, 1, 5}), reshape1, rev_dims));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  auto computation = m->AddEntryComputationWithLayouts(builder.Build());
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reverse(m::Reshape(m::Parameter(0)))));
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  ASSERT_TRUE(result);
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  std::vector<int64_t> after_rewrite_dims{0, 1};
  absl::Span<const int64_t> after_rewrite_rev_dims =
      absl::MakeSpan(after_rewrite_dims);
  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Reshape(m::Reverse())));
  EXPECT_THAT(computation->root_instruction()->operand(0)->dimensions(),
              after_rewrite_rev_dims);
}

// Make sure the optimization for reshape(dynamic-update-slice) does not more
// forward if the dus has multiple users.
TEST_F(AlgebraicSimplifierTest, ReshapeOfDupDoNotCloneMultiUserDup) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[128,1184,1,128]{3,2,1,0} parameter(0)
      p1 = f32[128,1,1,128]{3,2,1,0} parameter(1)
      p2 = s32[] parameter(2)
      constant.6030 = s32[] constant(0)
      dynamic-update-slice.1854 = f32[128,1184,1,128]{3,2,1,0} dynamic-update-slice(p0, p1, constant.6030, p2, constant.6030, constant.6030)
      reshape.33672 = f32[128,1,1184,128]{3,1,2,0} reshape(dynamic-update-slice.1854)
      ROOT tuple.0 = (f32[128,1,1184,128]{3,1,2,0}, f32[128,1184,1,128]{3,2,1,0}) tuple(reshape.33672, dynamic-update-slice.1854)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_FALSE(result);
}

TEST_F(AlgebraicSimplifierTest, MultiplyOfConvertedPred) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     p = pred[2,2]{0,1} parameter(0)
     convert = f32[2,2]{0,1} convert(p)
     p2 = f32[2,2]{0,1} parameter(1)
     ROOT multiply = f32[2,2]{0,1} multiply(p2, convert)
   }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  SCOPED_TRACE("Before rewrite\n" + m->ToString());
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  TF_ASSERT_OK_AND_ASSIGN(auto result, simplifier.Run(m.get()));
  SCOPED_TRACE("After rewrite\n" + m->ToString());
  ASSERT_TRUE(result);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Select(m::Parameter(0), m::Parameter(1),
                                   m::Broadcast(m::ConstantScalar(0)))));
  // Also run the HloVerifier on the resulting module to check that the
  // generated instructions don't have an invalid layout change now.
  ASSERT_THAT(verifier().Run(m.get()), absl_testing::IsOk());
}

TEST_F(AlgebraicSimplifierTest, TransposeOfBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     bcast = f32[10,2,3,4] broadcast(f32[2,4] parameter(0)), dimensions={1,3}
     ROOT trans = f32[2,3,10,4] transpose(bcast), dimensions={1,2,0,3}
   }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value());
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))
                             .WithPredicate([](const HloInstruction* instr) {
                               return instr->dimensions() ==
                                      std::vector<int64_t>({0, 3});
                             })));
}

TEST_F(AlgebraicSimplifierTest, TransposeBitcastOfBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     bcast = f32[10,2,3,4]{3,2,1,0} broadcast(f32[2,4]{1,0} parameter(0)), dimensions={1,3}
     ROOT trans = f32[2,3,10,4]{3,1,0,2} bitcast(bcast)
   }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  EXPECT_TRUE(RunHloPass(AlgebraicSimplifier(options), m.get()).value());
  SCOPED_TRACE(m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Parameter(0))
                             .WithPredicate([](const HloInstruction* instr) {
                               return instr->dimensions() ==
                                      std::vector<int64_t>({0, 3});
                             })));
}

TEST_F(AlgebraicSimplifierTest, TransposeOfBroadcastWithLayoutCheckSkipped) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     bcast = f32[10,2,3,4]{3,2,1,0} broadcast(f32[2,4]{1,0} parameter(0)), dimensions={1,3}
     ROOT trans = f32[2,3,10,4]{0,1,2,3} transpose(bcast), dimensions={1,2,0,3}
   }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  EXPECT_FALSE(RunHloPass(AlgebraicSimplifier(options), m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, TransposeOfBroadcastSkipped) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     bcast = f32[10,2,3,4] broadcast(f32[2,4] parameter(0)), dimensions={1,3}
     ROOT trans = f32[4,2,3,10] transpose(bcast), dimensions={3,1,2,0}
   }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  bool changed =
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value();
  SCOPED_TRACE(m->ToString());
  EXPECT_FALSE(changed);
}

TEST_F(AlgebraicSimplifierTest, DontSinkInstructionsInDUSAsyncComputation) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     %param_0 = f32[1]{0} parameter(0)
     %param_1 = f32[10]{0} parameter(1)
     %constant_1 = s32[] constant(0)
     %dynamic-update-slice-start = ((f32[10]{0}, f32[1]{0}, s32[]),
      f32[10]{0}, u32[]) dynamic-update-slice-start(f32[10]{0} %param_1,
     f32[1]{0} %param_0, s32[] %constant_1)
     ROOT %dynamic-update-slice-done =
     f32[10]{0} dynamic-update-slice-done(((f32[10]{0}, f32[1]{0}, s32[]),
     f32[10]{0}, u32[]) %dynamic-update-slice-start)
   }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  bool changed =
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value();
  SCOPED_TRACE(m->ToString());
  EXPECT_FALSE(changed);
}

TEST_F(AlgebraicSimplifierTest, DontSinkInstructionsInDSAsyncComputation) {
  constexpr absl::string_view kModuleStr = R"(
   HloModule m
   test {
     %param_0 = f32[10]{0} parameter(0)
     %constant_1 = s32[] constant(0)
     %dynamic-slice-start = ((f32[10]{0}, s32[]), f32[1]{0}, u32[])
      dynamic-slice-start(f32[10]{0} %param_0, s32[] %constant_1),
      dynamic_slice_sizes={1}
     ROOT %dynamic-slice-done = f32[1]{0}
      dynamic-slice-done(((f32[10]{0}, s32[]), f32[1]{0}, u32[])
        %dynamic-slice-start)
   }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  bool changed =
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value();
  SCOPED_TRACE(m->ToString());
  EXPECT_FALSE(changed);
}

TEST_F(AlgebraicSimplifierTest, NoOpSliceToDynamicOfPadToStatic) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[<=512] parameter(0)
      c = (f32[512], s32[]) custom-call(p0), custom_call_target="PadToStatic"
      gte0 = f32[512] get-tuple-element(c), index=0
      gte1 = s32[] get-tuple-element(c), index=1
      ROOT c2 = f32[<=512] custom-call(gte0, gte1), custom_call_target="SliceToDynamic"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, NoOpSliceToDynamicOfPadToStaticWithClamp) {
  // The dynamic padder clamps the materialized size to [0, bound]; the
  // round-trip elimination must look through the clamp.
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[<=512] parameter(0)
      c = (f32[512], s32[]) custom-call(p0), custom_call_target="PadToStatic"
      gte0 = f32[512] get-tuple-element(c), index=0
      gte1 = s32[] get-tuple-element(c), index=1
      zero = s32[] constant(0)
      bound = s32[] constant(512)
      clamped = s32[] clamp(zero, gte1, bound)
      ROOT c2 = f32[<=512] custom-call(gte0, clamped), custom_call_target="SliceToDynamic"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, DiffShapeSliceToDynamicOfPadToStatic) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[<=512] parameter(0)
      c = (f32[512], s32[]) custom-call(p0), custom_call_target="PadToStatic"
      gte0 = f32[512] get-tuple-element(c), index=0
      gte1 = s32[] get-tuple-element(c), index=1
      ROOT c2 = f32[<=1024] custom-call(gte0, gte1), custom_call_target="SliceToDynamic"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, DiffShapeSliceToDynamicDifferentPadToStatic) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[<=512] parameter(0)
      c = (f32[512], s32[]) custom-call(p0), custom_call_target="PadToStatic"
      p1 = f32[<=512] parameter(1)
      c1 = (f32[512], s32[]) custom-call(p1), custom_call_target="PadToStatic"
      gte0 = f32[512] get-tuple-element(c), index=0
      gte1 = s32[] get-tuple-element(c1), index=1
      ROOT c2 = f32[<=512] custom-call(gte0, gte1), custom_call_target="SliceToDynamic"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, NotPadToStaticSizeDynamicDifferentPadToStatic) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      p0 = f32[<=512] parameter(0)
      c = (f32[512], s32[]) custom-call(p0), custom_call_target="PadToStatic"
      gte0 = f32[512] get-tuple-element(c), index=0
      gte1 = s32[] parameter(1)
      ROOT c2 = f32[<=512] custom-call(gte0, gte1), custom_call_target="SliceToDynamic"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}
class AlgebraicSimplifierUpcastDowncastTest
    : public AlgebraicSimplifierTest,
      public ::testing::WithParamInterface<
          std::tuple<HloOpcode, PrimitiveType, PrimitiveType, bool>> {
 public:
  AlgebraicSimplifierUpcastDowncastTest()
      : AlgebraicSimplifierTest(),
        binary_opcode_(std::get<0>(GetParam())),
        outer_type_(std::get<1>(GetParam())),
        binary_op_type_(std::get<2>(GetParam())),
        should_rewrite_(std::get<3>(GetParam())) {}

 protected:
  const HloOpcode binary_opcode_;
  const PrimitiveType outer_type_;
  const PrimitiveType binary_op_type_;
  const bool should_rewrite_;
};

TEST_P(AlgebraicSimplifierUpcastDowncastTest,
       CheckUpcastingAndDowncastingConvertsAreRemoved) {
  const std::string& src_type_str =
      primitive_util::LowercasePrimitiveTypeName(outer_type_);
  const std::string& dest_type_str =
      primitive_util::LowercasePrimitiveTypeName(binary_op_type_);
  absl::string_view op_str = HloOpcodeString(binary_opcode_);
  const std::string kModuleStr =
      absl::StrFormat(R"(
    HloModule m
    test {
      p1 = %s[] parameter(0)
      p2 = %s[] parameter(1)
      c1 = %s[] convert(p1)
      c2 = %s[] convert(p2)
      res = %s[] %s(c1, c2)
      ROOT cres = %s[] convert(res)
    }
  )",
                      src_type_str, src_type_str, dest_type_str, dest_type_str,
                      dest_type_str, op_str, src_type_str);
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed, RunHloPass(AlgebraicSimplifier(default_options_), m.get()));
  SCOPED_TRACE(m->ToString());
  EXPECT_EQ(changed, should_rewrite_);
  if (should_rewrite_) {
    EXPECT_THAT(
        m->entry_computation()->root_instruction(),
        GmockMatch(
            m::Op()
                .WithOpcode(binary_opcode_)
                .WithOperand(0, m::Parameter(0).WithElementType(outer_type_))
                .WithOperand(1, m::Parameter(1).WithElementType(outer_type_))));
  }
}

std::vector<std::tuple<HloOpcode, PrimitiveType, PrimitiveType, bool>>
GetUpcastDowncastTestCases() {
  std::vector<std::tuple<HloOpcode, PrimitiveType, PrimitiveType, bool>> result;
  const std::vector<PrimitiveType> types = {
      S8, S16, S32, S64, U8, U16, U32, U64, F16, F32, BF16, F64, C64, C128};
  for (const auto op :
       {HloOpcode::kAdd, HloOpcode::kSubtract, HloOpcode::kMultiply,
        HloOpcode::kDivide, HloOpcode::kRemainder}) {
    for (const auto original_type : types) {
      for (const auto upcast_type : types) {
        const bool should_rewrite = [&] {
          if (original_type == upcast_type) {
            // Even though the function we're targeting does not support certain
            // types, something else in AlgebraicSimplifier will handle this
            // case.
            return true;
          }
          if ((primitive_util::IsSignedIntegralType(original_type) !=
               primitive_util::IsSignedIntegralType(upcast_type)) ||
              (primitive_util::IsUnsignedIntegralType(original_type) !=
               primitive_util::IsUnsignedIntegralType(upcast_type)) ||
              (primitive_util::IsFloatingPointType(original_type) !=
               primitive_util::IsFloatingPointType(upcast_type)) ||
              (primitive_util::IsComplexType(original_type) !=
               primitive_util::IsComplexType(upcast_type))) {
            // Not yet handling conversions from one class of types to another
            // class of types (ex. integer to floating point).
            return false;
          }
          if (primitive_util::IsComplexType(original_type) ||
              primitive_util::IsComplexType(upcast_type)) {
            // Not yet handling complex types.
            return false;
          }
          if (primitive_util::IsFloatingPointType(original_type) ||
              primitive_util::IsFloatingPointType(upcast_type)) {
            // Not yet handling floating point types.
            return false;
          }
          if (!primitive_util::CastPreservesValues(original_type,
                                                   upcast_type)) {
            // We are looking for upcast->bin_op->downcast; this is the opposite
            // direction.
            return false;
          }
          if (op == HloOpcode::kDivide || op == HloOpcode::kRemainder) {
            if (primitive_util::IsSignedIntegralType(original_type)) {
              // This transformation is not safe for divide or remainder with
              // signed integers.
              return false;
            }
          }
          return true;
        }();
        result.emplace_back(op, original_type, upcast_type, should_rewrite);
      }
    }
  }
  return result;
}

INSTANTIATE_TEST_SUITE_P(AllTypes, AlgebraicSimplifierUpcastDowncastTest,
                         ::testing::ValuesIn(GetUpcastDowncastTestCases()));

template <typename Arg0, typename Arg1, typename Arg2>
auto SparseDotMatcher(Arg0&& arg0, Arg1&& arg1, Arg2&& arg2) {
  return match::Op()
      .WithOpcode(HloOpcode::kDot)
      .WithOperand(0, std::forward<Arg0>(arg0))
      .WithOperand(1, std::forward<Arg1>(arg1))
      .WithOperand(2, std::forward<Arg2>(arg2));
}

TEST_F(AlgebraicSimplifierTest, BroadcastToTranspose) {
  const std::string hlo_string = R"(
  HloModule broadcast_module
    ENTRY %main {
      input = f32[6,4,3] parameter(0)
      ROOT output = f32[4,3,6] broadcast(input), dimensions={2,0,1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Transpose(m::Parameter(0))));
  EXPECT_EQ(root->dimensions(), std::vector<int64_t>({1, 2, 0}));
}

TEST_F(AlgebraicSimplifierTest, BroadcastToTranspose2) {
  const std::string hlo_string = R"(
  HloModule broadcast_module
    ENTRY %main {
      input = f32[6,4,3] parameter(0)
      ROOT output = f32[4,6,3] broadcast(input), dimensions={1,0,2}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Transpose(m::Parameter(0))));
  EXPECT_EQ(root->dimensions(), std::vector<int64_t>({1, 0, 2}));
}

TEST_F(AlgebraicSimplifierTest, LayoutConstraintToNoop) {
  const std::string hlo_string = R"(
  HloModule layout_constraint
    ENTRY %main {
      input = f32[6,4,3]{0,1,2} parameter(0)
      ROOT output = f32[6,4,3]{0,1,2} custom-call(input), custom_call_target="LayoutConstraint"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, LayoutConstraintToCopy) {
  const std::string hlo_string = R"(
  HloModule layout_constraint
    ENTRY %main {
      input = f32[6,4,3]{0,1,2} parameter(0)
      ROOT output = f32[6,4,3]{2,0,1} custom-call(input), custom_call_target="LayoutConstraint"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Copy(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, KeepLayoutConstraint) {
  const std::string hlo_string = R"(
  HloModule layout_constraint
    ENTRY %main {
      input = f32[6,4,3]{0,1,2} parameter(0)
      ROOT output = f32[6,4,3]{2,0,1} custom-call(input), custom_call_target="LayoutConstraint"
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, PreserveSharding) {
  const std::string hlo_string = R"(
  HloModule jit_matmul, entry_computation_layout={(f64[8,3]{1,0}, f64[])->f64[8,3]{1,0}}, allow_spmd_sharding_propagation_to_parameters={false,true}, allow_spmd_sharding_propagation_to_output={true}, num_partitions=2
    ENTRY %main.4 (Arg_0.1: f64[8,3], Arg_1.2: f64[]) -> f64[8,3] {
      %Arg_1.2 = f64[] parameter(1)
      %Arg_0.1 = f64[8,3]{1,0} parameter(0), sharding={devices=[2,1]0,1}
      ROOT %dot.3 = f64[8,3]{1,0} dot(f64[] %Arg_1.2, f64[8,3]{1,0} %Arg_0.1), lhs_contracting_dims={}, rhs_contracting_dims={}, metadata={op_name="jit(matmul)/jit(main)/dot_general[dimension_numbers=(((), ()), ((), ())) precision=None preferred_element_type=float64]" source_file="third_party/py/jax/tests/pjit_test.py" source_line=4021}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_TRUE(m->entry_computation()->parameter_instruction(0)->has_sharding());
}

TEST_F(AlgebraicSimplifierTest, PreserveSdySharding) {
  const std::string hlo_string = R"(
  HloModule jit_matmul, entry_computation_layout={(f64[8,3]{1,0}, f64[])->f64[8,3]{1,0}}, allow_spmd_sharding_propagation_to_parameters={false,true}, allow_spmd_sharding_propagation_to_output={true}, num_partitions=2
    ENTRY %main.4 (Arg_0.1: f64[8,3], Arg_1.2: f64[]) -> f64[8,3] {
      %Arg_1.2 = f64[] parameter(1)
      %Arg_0.1 = f64[8,3]{1,0} parameter(0), frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"x\"}, {}]>"}
      ROOT %dot.3 = f64[8,3]{1,0} dot(f64[] %Arg_1.2, f64[8,3]{1,0} %Arg_0.1), lhs_contracting_dims={}, rhs_contracting_dims={}, metadata={op_name="jit(matmul)/jit(main)/dot_general[dimension_numbers=(((), ()), ((), ())) precision=None preferred_element_type=float64]" source_file="third_party/py/jax/tests/pjit_test.py" source_line=4021}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_EQ(
      m->entry_computation()->parameter_instruction(0)->get_frontend_attribute(
          HloSharding::kShardingFrontendAttrName),
      "#sdy.sharding<@mesh, [{\"x\"}, {}]>");
}

TEST_F(AlgebraicSimplifierTest,
       NoOpTransposeDoesNotPropagateFrontendAttributesToOperand) {
  const char* kHlo = R"(
    HloModule m
    ENTRY main {
      p = bf16[8,1024] parameter(0)
      c = f32[8,1024] convert(p)
      t = f32[8,1024] transpose(c), dimensions={0,1}, frontend_attributes={MUST_FUSE="12"}
      ROOT n = f32[8,1024] negate(t), frontend_attributes={MUST_FUSE="12"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  ASSERT_THAT(root, GmockMatch(m::Negate(m::Convert(m::Parameter(0)))));
  EXPECT_FALSE(root->operand(0)->has_frontend_attributes());
}

// Move parameter from the LHS of a dot to the RHS.
TEST_F(AlgebraicSimplifierTest, SwapDotOperands) {
  set_verifier_layout_sensitive(false);
  set_instruction_can_change_layout_func({});
  const std::string hlo_string = R"(
HloModule main

ENTRY main.1 {
  param_0 = s8[1024,1024] parameter(0)
  param_1 = bf16[1024,1024] parameter(1)
  activations = bf16[1024,1024] add(param_1, param_1)
  weights = bf16[1024,1024] convert(param_0)
  ROOT dot = bf16[1024,1024] dot(weights, activations), lhs_batch_dims={}, lhs_contracting_dims={1}, rhs_batch_dims={}, rhs_contracting_dims={0}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  default_options_.set_enable_move_dot_param_to_rhs(true);
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kTranspose);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kDot);
  EXPECT_NE(root->operand(0)->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(root->operand(0)->operand(1)->operand(0)->opcode(),
            HloOpcode::kParameter);
}

TEST_F(AlgebraicSimplifierTest, ReduceOfConstantBroadcastS32) {
  const std::string hlo_string = R"(
  HloModule test
    add_s32 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT r = s32[] add(p0, p1)
    }
    ENTRY test.1 {
      one = s32[] constant(2)
      init = s32[] constant(10)
      bcast = s32[1,7,7,1] broadcast(one), dimensions={}
      ROOT out = s32[1,7,1] reduce(bcast, init), dimensions={1}, to_apply=add_s32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect no Reduce operation after simplification.
  EXPECT_EQ(0, reduce_count);
}

TEST_F(AlgebraicSimplifierTest, TrivialReduce) {
  const std::string hlo_string = R"(
  HloModule test
    add_s32 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT r = s32[] add(p0, p1)
    }
    ENTRY test.1 {
      bcast = s32[1,7,7,1] parameter(0)
      init = s32[] constant(0)
      ROOT out = s32[1,7,7] reduce(bcast, init), dimensions={3}, to_apply=add_s32
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(false);
  HloPassFix<AlgebraicSimplifier> simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect no Reduce operation after simplification.
  EXPECT_EQ(0, reduce_count);
}

// A reshape cannot change the element type, so a mixed precision reduce that
// keeps the number of elements must not be replaced with a reshape.
TEST_F(AlgebraicSimplifierTest, TrivialMixedPrecisionReduce) {
  const std::string hlo_string = R"(
  HloModule test
    add_f32 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    ENTRY test.1 {
      input = f16[7,1] parameter(0)
      init = f16[] constant(0)
      ROOT out = f32[7] reduce(input, init), dimensions={1}, to_apply=add_f32
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kReduce);
}

TEST_F(AlgebraicSimplifierTest, TrivialMixedPrecisionVariadicReduce) {
  const std::string hlo_string = R"(
  HloModule test
    reducer {
      acc0 = f32[] parameter(0)
      acc1 = f32[] parameter(1)
      val0 = f32[] parameter(2)
      val1 = f32[] parameter(3)
      add0 = f32[] add(acc0, val0)
      add1 = f32[] add(acc1, val1)
      ROOT r = (f32[], f32[]) tuple(add0, add1)
    }
    ENTRY test.1 {
      input0 = f32[7,1] parameter(0)
      input1 = bf16[7,1] parameter(1)
      init = f32[] constant(0)
      ROOT out = (f32[7], f32[7]) reduce(input0, input1, init, init), dimensions={1}, to_apply=reducer
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kReduce);
}

TEST_F(AlgebraicSimplifierTest, ReduceOfConstantBroadcastBF16) {
  const std::string hlo_string = R"(
  HloModule test
    add_bf16 {
      p0 = bf16[] parameter(0)
      p1 = bf16[] parameter(1)
      ROOT r = bf16[] add(p0, p1)
    }
    ENTRY test.1 {
      one = bf16[] constant(2.12)
      init = bf16[] constant(10.34)
      bcast = bf16[1,7,7,1] broadcast(one), dimensions={}
      ROOT out = bf16[1,7,1] reduce(bcast, init), dimensions={1}, to_apply=add_bf16
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect no Reduce operation after simplification.
  EXPECT_EQ(0, reduce_count);
}

TEST_F(AlgebraicSimplifierTest, ReduceOfNonScalarBroadcast) {
  const std::string hlo_string = R"(
    HloModule module
    add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT sum = f32[] add(a, b)
    }

    ENTRY test {
        a = f32[64,1001] parameter(0)
        broadcast = f32[64,7,7,1001] broadcast(a), dimensions={0,3}
        zero = f32[] constant(0)
        ROOT reduce = f32[64,7,1001] reduce(broadcast, zero), dimensions={2},
                  to_apply=add
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  int64_t reduce_count =
      absl::c_count_if(m->entry_computation()->instructions(),
                       HloPredicateIsOp<HloOpcode::kReduce>);
  // Expect no Reduce operation after simplification.
  EXPECT_EQ(0, reduce_count);
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Multiply())));
}

TEST_F(AlgebraicSimplifierTest, RemoveConvertConstant) {
  const std::string hlo_string = R"(
    HloModule module

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }

    ENTRY test {
        a = f32[32,64] parameter(0)
        b = s32[] constant(0)
        c = f32[] convert(b)
        ROOT reduce = f32[32] reduce(a, c),
                      dimensions={1}, to_apply=add
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  default_options_.set_use_convert_constant_folding(true);
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Reduce(m::Parameter(0),
                                         m::Constant().WithShape(F32, {}))));
}

TEST_F(AlgebraicSimplifierTest, KeepInt4ConvertConstant) {
  const std::string hlo_string = R"(
    HloModule module

    ENTRY test {
        a = s8[] constant(0)
        ROOT b = s4[] convert(a)
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  default_options_.set_use_convert_constant_folding(true);
  ASSERT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, ReduceBroadcastScalarToBroadcastMultiply) {
  const std::string hlo_string = R"(
    HloModule module
    add_bf16 {
      x = bf16[] parameter(0)
      y = bf16[] parameter(1)
      ROOT sum = bf16[] add(x, y)
    }

    ENTRY test {
        a = bf16[] parameter(0)
        negate = bf16[] negate(a)
        broadcast = bf16[2,5,11,17,19] broadcast(negate), dimensions={}
        zero = bf16[] constant(0)
        ROOT reduce = bf16[2] reduce(broadcast, zero),
                      dimensions={1,2,3,4}, to_apply=add_bf16
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloPassFix<AlgebraicSimplifier> simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest, SinkCbrtThroughMax) {
  absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
        a = bf16[17,96,120] parameter(0)
        b = bf16[17,96,120] parameter(1)
        cbrt_a = bf16[17,96,120] cbrt(a)
        cbrt_b = bf16[17,96,120] cbrt(b)
        ROOT max = bf16[17,96,120] maximum(cbrt_a, cbrt_b)
      }
    )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(
      root, GmockMatch(m::Cbrt(m::Maximum(m::Parameter(0), m::Parameter(1)))));
}

TEST_F(AlgebraicSimplifierTest,
       DynamicSlicePreservedWithTrivialConstantIndices) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY f {
      %operand = s32[2,2] parameter(0)
      %constant = u32[] constant(0)
      ROOT %dynamic-slice = s32[2,1] dynamic-slice(%operand, %constant, %constant),
        dynamic_slice_sizes={2,1}
    }
    )";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Disable dynamic-slice to slice conversion
  default_options_.set_disable_dynamic_slice_to_slice_conversion(true);

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_FALSE(simplifier.Run(module.get()).value());

  // Expect the dynamic-slice to be preserved
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicSlice(m::Parameter(0), m::Constant(),
                                         m::Constant())));
}

TEST_F(AlgebraicSimplifierTest,
       DynamicSliceConvertedToConstantSliceWithConstantIndices) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY f {
      %operand = s32[2,2] parameter(0)
      %constant = u32[] constant(0)
      ROOT %dynamic-slice = s32[2,1] dynamic-slice(%operand, %constant, %constant),
        dynamic_slice_sizes={2,1}
    }
    )";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Enable dynamic-slice to slice conversion (default behavior)
  ASSERT_FALSE(default_options_.disable_dynamic_slice_to_slice_conversion());

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_TRUE(simplifier.Run(module.get()).value());

  // Expect the dynamic-slice to be converted to a constant slice
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::Parameter(0))));
}

// Bitcast of broadcast is not simplified if the layouts are different.
// TransposeBitcastOfBroadcast is a simplified example.
TEST_F(AlgebraicSimplifierTest, BitcastBroadcastDifferentLayout) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY f {
      %operand = f32[200001]{0:T(1024)} parameter(0)
      %broadcast.91 = f32[200001,128]{1,0:T(8,128)} broadcast(f32[200001]{0:T(1024)} %operand), dimensions={0}
      %bitcast.8 = f32[200001,128]{1,0:T(8)L(1024)} bitcast(f32[200001,128]{1,0:T(8,128)} %broadcast.91)
      ROOT %add = f32[200001,128]{1,0:T(8)L(1024)} add(f32[200001,128]{1,0:T(8)L(1024)} %bitcast.8, f32[200001,128]{1,0:T(8)L(1024)} %bitcast.8)
    }
    )";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest, AllGatherOfBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      z = f32[] constant(0)
      b = f32[4,4] broadcast(z), dimensions={}
      ROOT ag = f32[16,4] all-gather(b), dimensions={0}, replica_groups={{0, 1, 2, 3}}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, AllReduceSumOfBroadcastF32) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }
    test {
      z = f32[] constant(1.1)
      b = f32[4,4] broadcast(z), dimensions={}
      ROOT ar = f32[4,4] all-reduce(b), to_apply=add, replica_groups={{0, 1, 2, 3}}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  XLA_VLOG_LINES(1, m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, AllReduceSumOfBroadcastS32) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT a = s32[] add(p0, p1)
    }
    test {
      z = s32[] constant(2)
      b = s32[4,4] broadcast(z), dimensions={}
      ROOT ar = s32[4,4] all-reduce(b), to_apply=add, replica_groups={{0, 1, 2, 3}}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  XLA_VLOG_LINES(1, m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ReduceScatterSumOfBroadcastF32) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }
    test {
      z = f32[] constant(1.1)
      b = f32[8,4] broadcast(z), dimensions={}
      ROOT rs = f32[2,4] reduce-scatter(b), dimensions={0}, to_apply=add, replica_groups={{0, 1, 2, 3}}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  XLA_VLOG_LINES(1, m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, ReduceScatterSumOfBroadcastS32) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    add {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT a = s32[] add(p0, p1)
    }
    test {
      z = s32[] constant(2)
      b = s32[8,4] broadcast(z), dimensions={}
      ROOT rs = s32[2,4] reduce-scatter(b), dimensions={0}, to_apply=add, replica_groups={{0, 1, 2, 3}}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  XLA_VLOG_LINES(1, m->ToString());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, AllReduceMinChainOfSingleElementConstant) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    min {
      lhs = pred[] parameter(0)
      rhs = pred[] parameter(1)
      ROOT minimum = pred[] minimum(lhs, rhs)
    }
    ENTRY test {
      c = pred[1] constant({1})
      ar0 = pred[1] all-reduce(c), channel_id=1, replica_groups={{0,1}},
        use_global_device_ids=true, to_apply=min
      r = pred[] reshape(ar0)
      ROOT ar1 = pred[] all-reduce(r), channel_id=2, replica_groups={{0,1}},
        use_global_device_ids=true, to_apply=min
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_TRUE(ShapeUtil::IsScalar(root->shape()));
  EXPECT_THAT(root, GmockMatch(m::ConstantScalar(true)));
}

TEST_F(AlgebraicSimplifierTest, AllGatherAndAllToAllOfUniformConstant) {
  constexpr absl::string_view kAllGatherHlo = R"hlo(
    HloModule m
    ENTRY test {
      c = f32[1] constant({3.5})
      ROOT ag = f32[4] all-gather(c), dimensions={0}, replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> ag_module,
                       ParseAndReturnVerifiedModule(kAllGatherHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(ag_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(ag_module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(3.5f))));

  constexpr absl::string_view kAllToAllHlo = R"hlo(
    HloModule m
    ENTRY test {
      c = f32[1] constant({3.5})
      ROOT a2a = f32[1] all-to-all(c), dimensions={0}, replica_groups={{0}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> a2a_module,
                       ParseAndReturnVerifiedModule(kAllToAllHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(a2a_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(a2a_module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(3.5f))));
}

TEST_F(AlgebraicSimplifierTest, AllReduceAndReduceScatterSumOfConstant) {
  constexpr absl::string_view kAllReduceSumHlo = R"hlo(
    HloModule m
    add {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT a = s32[] add(p0, p1)
    }
    ENTRY test {
      c = s32[] constant(2)
      ROOT ar = s32[] all-reduce(c), to_apply=add, replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> ar_module,
                       ParseAndReturnVerifiedModule(kAllReduceSumHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(ar_module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* ar_root =
      ar_module->entry_computation()->root_instruction();
  EXPECT_TRUE(ShapeUtil::IsScalar(ar_root->shape()));
  EXPECT_THAT(ar_root, GmockMatch(m::ConstantScalar(8)));

  constexpr absl::string_view kReduceScatterSumHlo = R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT a = f32[] add(p0, p1)
    }
    ENTRY test {
      c = f32[8] constant({1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5})
      ROOT rs = f32[2] reduce-scatter(c), dimensions={0}, to_apply=add,
        replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> rs_module,
                       ParseAndReturnVerifiedModule(kReduceScatterSumHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(rs_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(rs_module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar(6.0f))));

  constexpr absl::string_view kVmemScalarAllReduceHlo = R"hlo(
    HloModule m
    min {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT minimum = f32[] minimum(lhs, rhs)
    }
    ENTRY test {
      c = f32[] constant(2.5)
      ROOT ar = f32[]{:S(1)} all-reduce(c), to_apply=min, replica_groups={{0,1}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> vmem_module,
                       ParseAndReturnVerifiedModule(kVmemScalarAllReduceHlo));
  AlgebraicSimplifierOptions layout_sensitive_options = default_options_;
  layout_sensitive_options.set_is_layout_sensitive(true);
  EXPECT_THAT(
      AlgebraicSimplifier(layout_sensitive_options).Run(vmem_module.get()),
      absl_testing::IsOkAndHolds(true));
  const HloInstruction* vmem_root =
      vmem_module->entry_computation()->root_instruction();
  EXPECT_THAT(vmem_root, GmockMatch(m::Broadcast(m::ConstantScalar(2.5f))));
  EXPECT_EQ(vmem_root->shape().layout().memory_space(), 1);
  EXPECT_EQ(vmem_root->operand(0)->shape().layout().memory_space(),
            Layout::kDefaultMemorySpace);
}

TEST_F(AlgebraicSimplifierTest,
       AllReduceAndReduceScatterSumNarrowFloatAndIntegerOverflow) {
  struct TestCase {
    absl::string_view name, dtype, val, groups;
    int bcast_n;
    double expected;
    bool expect_neg_zero;
  };
  static constexpr TestCase kCases[] = {
      {"ar_f4_8", "f4e2m1fn", "0.5", "{{0,1,2,3,4,5,6,7}}", -2, 4.0, false},
      {"rs_f4_8", "f4e2m1fn", "0.5", "{{0,1,2,3,4,5,6,7}}", 8, 4.0, false},
      {"ar_f4_7", "f4e2m1fn", "0.5", "{{0,1,2,3,4,5,6}}", -2, 4.0, false},
      {"ar_f8b11_32", "f8e4m3b11fnuz", "0.5", "[1,32]<=[32]", 0, 16.0, false},
      {"rs_f8b11_32_zero", "f8e4m3b11fnuz", "0", "[1,32]<=[32]", 32, 0.0,
       false},
      {"ar_f8e4m3fn_512", "f8e4m3fn", "0.5", "[1,512]<=[512]", 0, 256.0, false},
      {"ar_f8e4m3fn_neg0", "f8e4m3fn", "-0.0", "[1,512]<=[512]", 0, 0.0, true},
      {"ar_f16_65536", "f16", "0.5", "[1,65536]<=[65536]", 0, 32768.0, false},
      {"ar_f16_neg0", "f16", "-0.0", "[1,65536]<=[65536]", 0, 0.0, true},
      {"ar_bf16_257", "bf16", "3", "[1,257]<=[257]", 0, 772.0, false},
      {"ar_e8m0_8", "f8e8m0fnu", "0.5", "{{0,1,2,3,4,5,6,7}}", 0, 4.0, false},
      {"ar_s32_wrap", "s32", "1073741824", "{{0,1,2,3}}", 0, 0.0, false},
      {"ar_s16_wrap", "s16", "30000", "{{0,1,2,3}}", 0, -11072.0, false},
      {"ar_u16_wrap", "u16", "60000", "[1,60000]<=[60000]", 0, 41984.0, false},
  };
  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    const std::string body =
        tc.bcast_n > 0
            ? absl::StrCat("  b = ", tc.dtype, "[", tc.bcast_n,
                           "] broadcast(c), dimensions={}\n  ROOT r = ",
                           tc.dtype, "[1] reduce-scatter(b), dimensions={0}")
        : tc.bcast_n < 0
            ? absl::StrCat("  b = ", tc.dtype, "[", -tc.bcast_n,
                           "] broadcast(c), dimensions={}\n  ROOT r = ",
                           tc.dtype, "[", -tc.bcast_n, "] all-reduce(b)")
            : absl::StrCat("  ROOT r = ", tc.dtype, "[] all-reduce(c)");
    const std::string hlo =
        absl::StrCat("HloModule m\nadd {\n  p0 = ", tc.dtype,
                     "[] parameter(0)\n  p1 = ", tc.dtype,
                     "[] parameter(1)\n  ROOT a = ", tc.dtype,
                     "[] add(p0, p1)\n}\nENTRY test {\n  c = ", tc.dtype,
                     "[] constant(", tc.val, ")\n", body,
                     ", to_apply=add, replica_groups=", tc.groups, "\n}\n");
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
                absl_testing::IsOkAndHolds(true));
    const HloInstruction* root = m->entry_computation()->root_instruction();
    const HloInstruction* c_inst = root;
    if (tc.bcast_n != 0) {
      ASSERT_THAT(root, GmockMatch(m::Broadcast(m::Constant(&c_inst))));
    } else {
      ASSERT_EQ(root->opcode(), HloOpcode::kConstant);
    }
    if (ShapeUtil::ElementIsIntegral(c_inst->shape())) {
      EXPECT_EQ(c_inst->literal().GetFirstInteger(),
                static_cast<int64_t>(tc.expected));
    } else {
      std::optional<double> got = c_inst->literal().GetAsDouble({});
      ASSERT_TRUE(got.has_value());
      EXPECT_EQ(*got, tc.expected);
      EXPECT_EQ(std::signbit(*got), tc.expect_neg_zero);
    }
  }
}

TEST_F(AlgebraicSimplifierTest, AllReduceAndReduceScatterSumOfConstantComplex) {
  constexpr absl::string_view kAllReduceSumHlo = R"hlo(
    HloModule m
    add {
      p0 = c64[] parameter(0)
      p1 = c64[] parameter(1)
      ROOT a = c64[] add(p0, p1)
    }
    ENTRY test {
      c = c64[] constant((inf, 2))
      ROOT ar = c64[] all-reduce(c), to_apply=add, replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> ar_module,
                       ParseAndReturnVerifiedModule(kAllReduceSumHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(ar_module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* ar_root =
      ar_module->entry_computation()->root_instruction();
  EXPECT_TRUE(ShapeUtil::IsScalar(ar_root->shape()));
  xla::LiteralTestUtil::ExpectR0Near<xla::complex64>(
      xla::complex64{std::numeric_limits<float>::infinity(), 8},
      ar_root->literal(), xla::ErrorSpec(0, 0));

  constexpr absl::string_view kReduceScatterSumHlo = R"hlo(
    HloModule m
    add {
      p0 = c64[] parameter(0)
      p1 = c64[] parameter(1)
      ROOT a = c64[] add(p0, p1)
    }
    ENTRY test {
      c = c64[8] constant({(1, -inf), (1, -inf), (1, -inf), (1, -inf), (1, -inf), (1, -inf), (1, -inf), (1, -inf),})
      ROOT rs = c64[2] reduce-scatter(c), dimensions={0}, to_apply=add,
        replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> rs_module,
                       ParseAndReturnVerifiedModule(kReduceScatterSumHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(rs_module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(rs_module->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::ConstantScalar())));
  xla::LiteralTestUtil::ExpectR0Near<xla::complex64>(
      xla::complex64{4, -std::numeric_limits<float>::infinity()},
      rs_module->entry_computation()->root_instruction()->operand(0)->literal(),
      xla::ErrorSpec(0, 0));
}

TEST_F(AlgebraicSimplifierTest, ReduceScatterSumOfComplex128Constant) {
  constexpr absl::string_view kBroadcastReduceScatterC128Hlo = R"hlo(
    HloModule m
    add {
      p0 = c128[] parameter(0)
      p1 = c128[] parameter(1)
      ROOT a = c128[] add(p0, p1)
    }
    ENTRY test {
      c = c128[] constant((1.5, -0.5))
      b = c128[8,2] broadcast(c), dimensions={}
      ROOT rs = c128[2,2] reduce-scatter(b), dimensions={0}, to_apply=add,
        replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> bcast_rs_c128,
      ParseAndReturnVerifiedModule(kBroadcastReduceScatterC128Hlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(bcast_rs_c128.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(bcast_rs_c128->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(
                  m::ConstantScalar(std::complex<double>(6.0, -2.0)))));
}

TEST_F(AlgebraicSimplifierTest, AllReduceSumOfComplexNanConstant) {
  constexpr absl::string_view kNanHlo = R"hlo(
    HloModule m
    add {
      p0 = c64[] parameter(0)
      p1 = c64[] parameter(1)
      ROOT a = c64[] add(p0, p1)
    }
    ENTRY test {
      c = c64[] constant((nan, 2))
      ROOT ar = c64[] all-reduce(c), to_apply=add, replica_groups={{0,1,2,3}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> nan_module,
                       ParseAndReturnVerifiedModule(kNanHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(nan_module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* nan_root =
      nan_module->entry_computation()->root_instruction();
  ASSERT_THAT(nan_root, GmockMatch(m::ConstantScalar()));
  std::complex<float> nan_val =
      nan_root->literal().Get<std::complex<float>>({});
  EXPECT_TRUE(std::isnan(nan_val.real()));
  EXPECT_EQ(nan_val.imag(), 8.0f);
}

TEST_F(AlgebraicSimplifierTest, UniformCollectiveNegativeCases) {
  constexpr absl::string_view kNonUniformHlo = R"hlo(
    HloModule m
    ENTRY test {
      c = f32[2] constant({1.0, 2.0})
      ROOT ag = f32[4] all-gather(c), dimensions={0}, replica_groups={{0,1}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> non_uniform_module,
                       ParseAndReturnVerifiedModule(kNonUniformHlo));
  EXPECT_THAT(
      AlgebraicSimplifier(default_options_).Run(non_uniform_module.get()),
      absl_testing::IsOkAndHolds(false));

  constexpr absl::string_view kProductAllReduceHlo = R"hlo(
    HloModule m
    mul {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT product = f32[] multiply(lhs, rhs)
    }
    ENTRY test {
      c = f32[1] constant({2.0})
      ROOT ar = f32[1] all-reduce(c), replica_groups={{0,1}}, to_apply=mul
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> prod_module,
                       ParseAndReturnVerifiedModule(kProductAllReduceHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(prod_module.get()),
              absl_testing::IsOkAndHolds(false));

  constexpr absl::string_view kConditionalBranchCollectiveHlo = R"hlo(
    HloModule m
    branch0 {
      param0 = () parameter(0)
      c0 = f32[1] constant({0.0})
      ROOT ag0 = f32[2] all-gather(c0), dimensions={0}, replica_groups={{0,1}}
    }
    branch1 {
      param1 = () parameter(0)
      c1 = f32[1] constant({1.0})
      ROOT ag1 = f32[2] all-gather(c1), dimensions={0}, replica_groups={{0,1}}
    }
    ENTRY test {
      p = pred[] parameter(0)
      empty = () tuple()
      ROOT cond = f32[2] conditional(p, empty, empty), true_computation=branch0, false_computation=branch1
    })hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> cond_module,
      ParseAndReturnVerifiedModule(kConditionalBranchCollectiveHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(cond_module.get()),
              absl_testing::IsOkAndHolds(false));

  constexpr absl::string_view kPredSumAllReduceHlo = R"hlo(
    HloModule m
    add {
      p0 = pred[] parameter(0)
      p1 = pred[] parameter(1)
      ROOT a = pred[] add(p0, p1)
    }
    ENTRY test {
      c = pred[] constant(true)
      b = pred[4] broadcast(c), dimensions={}
      ROOT ar = pred[4] all-reduce(b), to_apply=add, replica_groups={{0,1}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> pred_module,
                       ParseAndReturnVerifiedModule(kPredSumAllReduceHlo));
  EXPECT_THAT(AlgebraicSimplifier(default_options_).Run(pred_module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, TrivialMin) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4,4] parameter(0)
      ROOT %min = f32[4,4] minimum(%a, %a)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, TrivialMax) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = f32[4,4] parameter(0)
      ROOT %min = f32[4,4] maximum(%a, %a)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, PathologicalComplexity) {
  // Without replacing min(x,x)->x, the algorithmic recursion complexity is
  // O(2^n).
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    test {
      a = s32[4,4] parameter(0)
      b = s32[4,4] parameter(1)
      %cmp0 = pred[4,4] compare(a, b), direction=GE
      %c1 = s32[] constant(1)
      %ones = s32[4,4] broadcast(s32[] %c1)
      %c0 = s32[] constant(0)
      %zeros = s32[4,4] broadcast(s32[] %c0)
      %min = s32[4,4] minimum(%ones, %zeros)
      %min0 = s32[4,4] minimum(%min, %min)
      %min1 = s32[4,4] minimum(%min0, %min0)
      %min2 = s32[4,4] minimum(%min1, %min1)
      %min3 = s32[4,4] minimum(%min2, %min2)
      %min4 = s32[4,4] minimum(%min3, %min3)
      %min5 = s32[4,4] minimum(%min4, %min4)
      %min6 = s32[4,4] minimum(%min5, %min5)
      %min7 = s32[4,4] minimum(%min6, %min6)
      %min8 = s32[4,4] minimum(%min7, %min7)
      %min9 = s32[4,4] minimum(%min8, %min8)
      %min10 = s32[4,4] minimum(%min9, %min9)
      %min11 = s32[4,4] minimum(%min10, %min10)
      %min12 = s32[4,4] minimum(%min11, %min11)
      %min13 = s32[4,4] minimum(%min12, %min12)
      %min14 = s32[4,4] minimum(%min13, %min13)
      %min15 = s32[4,4] minimum(%min14, %min14)
      %min16 = s32[4,4] minimum(%min15, %min15)
      %min17 = s32[4,4] minimum(%min16, %min16)
      %min18 = s32[4,4] minimum(%min17, %min17)
      %min19 = s32[4,4] minimum(%min18, %min18)
      %min20 = s32[4,4] minimum(%min19, %min19)
      %min21 = s32[4,4] minimum(%min20, %min20)
      %min22 = s32[4,4] minimum(%min21, %min21)
      %min23 = s32[4,4] minimum(%min22, %min22)
      %min24 = s32[4,4] minimum(%min23, %min23)
      %min25 = s32[4,4] minimum(%min24, %min24)
      %min26 = s32[4,4] minimum(%min25, %min25)
      %min27 = s32[4,4] minimum(%min26, %min26)
      %min28 = s32[4,4] minimum(%min27, %min27)
      %min29 = s32[4,4] minimum(%min28, %min28)
      ROOT %cmp1 = pred[4,4] compare(%min29, %zeros), direction=LT
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_TRUE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(m::Constant())));
}

TEST_F(AlgebraicSimplifierTest, RespectHostOffloadingcopies) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      param0 = f32[16384,126]{1,0:T(8,128)S(5)} parameter(0), sharding={replicated}
      copy0 = f32[16384,126]{1,0:T(8,128)} copy(param0)
      bitcast0 = f32[126,16384]{0,1:T(8,128)} bitcast(copy0)
      ROOT copy1 = f32[16384,126]{1,0:T(8,128)} copy(bitcast0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnUnverifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(module.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       ReducePrecisionWithSamePrecisionAsOperandIsRemovedIfRemoveNoOpIsSet) {
  constexpr absl::string_view hlo = R"(
  HloModule test
  ENTRY main {
    p0 = bf16[64]{0} parameter(0)
    ROOT reduce-precision = bf16[64] reduce-precision(p0), exponent_bits=8, mantissa_bits=7
  })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo));
  default_options_.set_enable_remove_no_op_reduce_precision(true);
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter()));
}

TEST_F(AlgebraicSimplifierTest,
       ReducePrecisionWithDifferentPrecisionFromOperandIsNotModifiedByDefault) {
  constexpr absl::string_view hlo = R"(
  HloModule test
  ENTRY main {
    p0 = bf16[64]{0} parameter(0)
    ROOT reduce-precision = bf16[64] reduce-precision(p0), exponent_bits=7, mantissa_bits=8
  })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                          ParseAndReturnVerifiedModule(hlo));

  default_options_.set_enable_remove_no_op_reduce_precision(true);
  EXPECT_FALSE(AlgebraicSimplifier(default_options_).Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, TestWithControlDependencies) {
  constexpr absl::string_view hlo = R"(
  HloModule extracted, entry_computation_layout={((s8[2]{0}, s8[]))->s8[]}

  inner_body (p.1: (s8[2], s8[])) -> (s8[2], s8[]) {
    z.1 = s8[2]{0} constant({0, 0})
    p.1 = (s8[2]{0}, s8[]) parameter(0)
    s = s8[] get-tuple-element((s8[2]{0}, s8[]) p.1), index=1
    sz = s8[] constant(0)
    add = s8[] add(s8[] s, s8[] sz), control-predecessors={z.1}
    ROOT r.1 = (s8[2]{0}, s8[]) tuple(s8[2]{0} z.1, s8[] add)
  }

  cond (p: (s8[2], s8[])) -> pred[] {
    p = (s8[2]{0}, s8[]) parameter(0)
    i = s8[] get-tuple-element((s8[2]{0}, s8[]) p), index=1
    z = s8[] constant(0)
    ROOT r = pred[] compare(s8[] i, s8[] z), direction=LT
  }

  ENTRY outer_body (p.2: (s8[2], s8[])) -> s8[] {
    z.2 = s8[2]{0} constant({0, 0})
    p.2 = (s8[2]{0}, s8[]) parameter(0)
    s.1 = s8[] get-tuple-element((s8[2]{0}, s8[]) p.2), index=1
    t = (s8[2]{0}, s8[]) tuple(s8[2]{0} z.2, s8[] s.1)
    w = (s8[2]{0}, s8[]) while((s8[2]{0}, s8[]) t), condition=cond, body=inner_body
    ROOT ss = s8[] get-tuple-element((s8[2]{0}, s8[]) w), index=1
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
}

TEST_F(AlgebraicSimplifierTest, CopyReshapeToReshapeCopyWithHostCopies) {
  constexpr absl::string_view hlo = R"(
  HloModule module

  ENTRY main {
    param.251 = f32[128,8]{0,1:T(8,128)S(5)} parameter(0), sharding={devices=[1,16,16]<=[256] last_tile_dim_replicate}
    copy.11654 = f32[128,8]{0,1:T(8,128)} copy(param.251)
    reshape.37527 = f32[16,8,8]{1,0,2:T(8,128)} reshape(copy.11654)
    ROOT copy.10970 = f32[16,8,8]{1,2,0:T(8,128)} copy(reshape.37527)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_enable_floats_are_real(true);
  options.set_is_layout_sensitive(true);
  options.set_enable_conv_simplification(false);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, SimplifyShardedPad) {
  constexpr absl::string_view hlo = R"(
HloModule test, num_partitions=4

ENTRY main {
  c0 = f32[] constant(0)
  c1 = f32[] constant(1)
  b0 = f32[512,34,5]{2,1,0} broadcast(c0), dimensions={}, sharding={devices=[1,2,2]<=[2,2]T(1,0)}
  ROOT pad = f32[512,46,5]{2,1,0} pad(b0, c1), padding=0_0x6_6x0_0, sharding={devices=[1,2,2]<=[2,2]T(1,0)}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));

  AlgebraicSimplifierOptions options = default_options_;
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Broadcast(
                  m::Pad(m::Broadcast(m::Constant()), m::Constant()))));
  TF_EXPECT_OK(VerifyHloModule(m.get(),
                               /*layout_sensitive=*/true,
                               /*allow_mixed_precision=*/true));
}

TEST_F(AlgebraicSimplifierTest, ConditionalWithConvert) {
  const char* kModuleStr = R"(
    HloModule test
    branch_false {
      p0 = f32[] parameter(0)
      ROOT r0 = f32[] copy(p0)
    }
    branch_true {
      p1 = f32[] parameter(0)
      ROOT r1 = f32[] copy(p1)
    }
    ENTRY main {
      %p = pred[] parameter(0)
      cond_val = s32[] convert(%p)
      val_false = f32[] constant(10.0)
      val_true = f32[] constant(20.0)

      ROOT conditional = f32[] conditional(cond_val, val_false, val_true),
        branch_computations={branch_false, branch_true}
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_conditional_simplification(true);
  AlgebraicSimplifier simplifier(options);
  ASSERT_THAT(simplifier.Run(m.get()), absl_testing::IsOkAndHolds(true));

  // The simplified Boolean Conditional should be:
  // conditional(pred, true_arg, false_arg)
  //
  // We expect:
  // True Arg  -> val_true (20.0)  [Originally Index 1]
  // False Arg -> val_false (10.0) [Originally Index 0]
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Conditional(
                  m::Parameter(0),
                  m::ConstantEffectiveScalar(20.0),  // Expected True Slot
                  m::ConstantEffectiveScalar(10.0)   // Expected False Slot
                  )));
}

TEST_F(AlgebraicSimplifierTest,
       BitcastTransposeChain_InvalidBitcastLayoutChange) {
  // This test ensures that a bitcast which effectively acts as a transpose (due
  // to layout change) prevents the removal of the transpose chain.
  //
  // Buggy behavior: Simplifier sees Transpose(1,0) ... Transpose(1,0), thinks
  // they cancel out, ignores the Bitcast's layout effect, and simplifies to p0.
  const std::string hlo_string = R"(
    HloModule m
    ENTRY test {
      p0 = f32[10,10]{0,1} parameter(0)
      t1 = f32[10,10]{0,1} transpose(p0), dimensions={1,0}
      b1 = f32[10,10]{1,0} bitcast(t1)
      ROOT t2 = f32[10,10]{0,1} transpose(b1), dimensions={1,0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  AlgebraicSimplifier simplifier(options);
  simplifier.Run(m.get()).value();

  // Ensure it didn't incorrectly simplify to the parameter.
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              Not(GmockMatch(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, RealWithNonComplexInput) {
  const char* kModuleStr = R"(
    HloModule real_float
    ENTRY main {
      input = f32[4] parameter(0)
      ROOT real = real(input)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&simplifier, module.get()));
  EXPECT_TRUE(result);

  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest, ImagWithNonComplexInput) {
  const char* kModuleStr = R"(
    HloModule imag_float
    ENTRY main {
      input = f32[4,2,8] parameter(0)
      ROOT imag = imag(input)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&simplifier, module.get()));
  EXPECT_TRUE(result);

  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast()));
}

TEST_F(AlgebraicSimplifierTest, RealImagWithComplexInput) {
  const char* kModuleStr = R"(
    HloModule real_float
    ENTRY main {
      input = c64[4] parameter(0)
      real = real(input)
      imag = imag(input)
      ROOT t = tuple(real, imag)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&simplifier, module.get()));

  // If inputs are complex, the pass should not change anything.
  EXPECT_FALSE(result);
}

TEST_F(AlgebraicSimplifierTest, MultipleImagWithNonComplexInput) {
  const char* kModuleStr = R"(
    HloModule imag_float
    ENTRY main {
      input = f32[4,2,8] parameter(0)
      imag1 = imag(input)
      ROOT imag2 = imag(imag1)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&simplifier, module.get()));
  EXPECT_TRUE(result);

  auto root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Broadcast()));
}

TEST_F(AlgebraicSimplifierTest, ImagWithDynamicNonComplexInput) {
  const char* kModuleStr = R"(
    HloModule imag_dynamic_float
    ENTRY main {
      input = f32[<=8] parameter(0)
      ROOT imag = imag(input)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));

  AlgebraicSimplifierOptions options;
  AlgebraicSimplifier simplifier(options);

  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));

  auto root = module->entry_computation()->root_instruction();
  // Ensure the output is a broadcast and still has the dynamic bound (<=8).
  EXPECT_THAT(root, GmockMatch(m::Broadcast(m::Constant())));
  EXPECT_TRUE(root->shape().is_dynamic_dimension(0));
  EXPECT_EQ(root->shape().dimensions(0), 8);
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshape) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[10, 20, 1200] parameter(0)
      r1 = f32[10, 20, 30, 40] reshape(p)
      t1 = f32[10, 30, 40, 20] transpose(r1), dimensions={0, 2, 3, 1}
      ROOT r2 = f32[10, 1200, 20] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Reshape(m::Parameter(0)))));
  const HloInstruction* transpose = m->entry_computation()->root_instruction();
  const HloInstruction* reshape = transpose->operand(0);
  EXPECT_THAT(reshape->shape().dimensions(), ElementsAre(10, 20, 1200));
  EXPECT_THAT(transpose->dimensions(), ElementsAre(0, 2, 1));
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeNonContiguous) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[10, 20, 1200] parameter(0)
      r1 = f32[10, 20, 30, 40] reshape(p)
      t1 = f32[10, 30, 20, 40] transpose(r1), dimensions={0, 2, 1, 3}
      ROOT r2 = f32[300, 20, 40] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeSplitDimension) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[200] parameter(0)
      r1 = f32[10, 20] reshape(p)
      t1 = f32[20, 10] transpose(r1), dimensions={1, 0}
      ROOT r2 = f32[5, 4, 10] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeInsertOne) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[200] parameter(0)
      r1 = f32[10, 20] reshape(p)
      t1 = f32[20, 10] transpose(r1), dimensions={1, 0}
      ROOT r2 = f32[20, 1, 10] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeLeftoverDims) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[200] parameter(0)
      r1 = f32[20, 10, 1] reshape(p)
      t1 = f32[20, 10, 1] transpose(r1), dimensions={0, 1, 2}
      ROOT r2 = f32[200] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_TRUE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest,
       HoistTransposeOfReshapeLeftoverDimsNonIdentity) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[200] parameter(0)
      r1 = f32[20, 10, 1] reshape(p)
      t1 = f32[10, 20, 1] transpose(r1), dimensions={1, 0, 2}
      ROOT r2 = f32[200] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeReorderChunks) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[240000] parameter(0)
      r1 = f32[10, 20, 30, 40] reshape(p)
      t1 = f32[30, 40, 10, 20] transpose(r1), dimensions={2, 3, 0, 1}
      ROOT r2 = f32[1200, 200] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Reshape(m::Parameter(0)))));
  const HloInstruction* transpose = m->entry_computation()->root_instruction();
  const HloInstruction* reshape = transpose->operand(0);
  // Reshape should produce [200, 1200]
  EXPECT_THAT(reshape->shape().dimensions(), ElementsAre(200, 1200));
  // Transpose should flip them to [1200, 200]
  EXPECT_THAT(transpose->dimensions(), ElementsAre(1, 0));
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeDisabled) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[10, 20, 1200] parameter(0)
      r1 = f32[10, 20, 30, 40] reshape(p)
      t1 = f32[10, 30, 40, 20] transpose(r1), dimensions={0, 2, 3, 1}
      ROOT r2 = f32[10, 1200, 20] reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_hoist_transpose_of_reshape(false);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, HoistTransposeOfReshapeLayoutSensitive) {
  constexpr absl::string_view hlo_string = R"(
    HloModule m
    ENTRY test {
      p = f32[10, 20, 1200] parameter(0)
      r1 = f32[10, 20, 30, 40]{0,1,2,3} reshape(p)
      t1 = f32[10, 30, 40, 20] transpose(r1), dimensions={0, 2, 3, 1}
      ROOT r2 = f32[10, 1200, 20]{0,1,2} reshape(t1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  options.set_enable_hoist_transpose_of_reshape(true);
  AlgebraicSimplifier simplifier(options);
  EXPECT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(AlgebraicSimplifierTest, CommuteReduceAndBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule m

  region_0.1 {
    reduce_sum.4 = f32[] parameter(1)
    reduce_sum.3 = f32[] parameter(0)
    ROOT reduce_sum.5 = f32[] add(reduce_sum.3, reduce_sum.4)
  }

  ENTRY fused_computation {
    param_0.4 = f32[512,1024] parameter(0)
    broadcast_in_dim.0 = f32[16,8,512,1024] broadcast(param_0.4), dimensions={2,3}
    constant.0 = f32[] constant(0)
    ROOT reduce_sum.0 = f32[16,8] reduce(broadcast_in_dim.0, constant.0), dimensions={2,3}, to_apply=region_0.1
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Broadcast(m::Reduce(m::Parameter(), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, CommuteReduceAndBroadcastUnsorted) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule m

  region_0.1 {
    reduce_sum.4 = f32[] parameter(1)
    reduce_sum.3 = f32[] parameter(0)
    ROOT reduce_sum.5 = f32[] add(reduce_sum.3, reduce_sum.4)
  }

  ENTRY fused_computation {
    param_0.4 = f32[512,1024] parameter(0)
    broadcast_in_dim.0 = f32[16,8,1024,512] broadcast(param_0.4), dimensions={3,2}
    constant.0 = f32[] constant(0)
    ROOT reduce_sum.0 = f32[16,8] reduce(broadcast_in_dim.0, constant.0), dimensions={3,2}, to_apply=region_0.1
  }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_TRUE(
      RunHloPass(AlgebraicSimplifier(default_options_), m.get()).value());
  EXPECT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Broadcast(m::Reduce(m::Parameter(), m::Constant()))));
}

TEST_F(AlgebraicSimplifierTest, FoldTransposeIntoScatter) {
  // The scatter writes strided [10,1] columns; folding the transpose makes it
  // write contiguous [1,10] rows, so the fold is profitable.
  const std::string& hlo_string = R"(
    HloModule m

    update_computation {
      a_val = f32[] parameter(0)
      b_val = f32[] parameter(1)
      ROOT add = f32[] add(a_val, b_val)
    }

    ENTRY test {
      operand = f32[10, 20] parameter(0)
      indices = s32[5, 1] parameter(1)
      updates = f32[5, 10, 1] parameter(2)

      scatter = f32[10, 20] scatter(operand, indices, updates),
        update_window_dims={1, 2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={1},
        index_vector_dim=1,
        to_apply=update_computation

      ROOT transpose = f32[20, 10] transpose(scatter), dimensions={1, 0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fold_transpose_into_scatter(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  constexpr absl::string_view kPattern = R"(
CHECK: %[[transposed_operand:.*]] = f32[20,10]{{.*}} transpose(%[[operand:.*]]), dimensions={1,0}
CHECK: %[[transposed_updates:.*]] = f32[5,1,10]{{.*}} transpose(%[[updates:.*]]), dimensions={0,2,1}
CHECK: ROOT %[[new_scatter:.*]] = f32[20,10]{{.*}} scatter(%[[transposed_operand]], %[[indices:.*]], %[[transposed_updates]]),
CHECK-SAME: update_window_dims={1,2},
CHECK-SAME: inserted_window_dims={},
CHECK-SAME: scatter_dims_to_operand_dims={0},
CHECK-SAME: index_vector_dim=1
  )";
  ASSERT_OK_AND_ASSIGN(bool matched,
                       RunFileCheck(module->ToString(), kPattern));
  EXPECT_TRUE(matched);
}

TEST_F(AlgebraicSimplifierTest,
       DoNotFoldTransposeIntoScatterWhenWritesBecomeStrided) {
  // The scatter writes contiguous [1,20] rows; folding the transpose would
  // make it write strided [20,1] columns, which does not coalesce on GPUs.
  const std::string& hlo_string = R"(
    HloModule m

    update_computation {
      a_val = f32[] parameter(0)
      b_val = f32[] parameter(1)
      ROOT add = f32[] add(a_val, b_val)
    }

    ENTRY test {
      operand = f32[10, 20] parameter(0)
      indices = s32[5, 1] parameter(1)
      updates = f32[5, 1, 20] parameter(2)

      scatter = f32[10, 20] scatter(operand, indices, updates),
        update_window_dims={1, 2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=update_computation

      ROOT transpose = f32[20, 10] transpose(scatter), dimensions={1, 0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fold_transpose_into_scatter(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest,
       DoNotFoldTransposeIntoScatterWithInputBatchingDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    update_computation {
      a_val = bf16[] parameter(0)
      b_val = bf16[] parameter(1)
      add = bf16[] add(a_val, b_val)
    }

    test {
      operand = bf16[1,16,8208,128] parameter(0)
      indices = s32[1,3] parameter(1)
      updates = bf16[1,16,8192,128] parameter(2)
      scatter = bf16[1,16,8208,128] scatter(operand, indices, updates),
        update_window_dims={1,2,3}, inserted_window_dims={},
        scatter_dims_to_operand_dims={1,2,3}, index_vector_dim=1,
        input_batching_dims={0}, scatter_indices_batching_dims={0},
        to_apply=update_computation
      transpose = bf16[1,8208,16,128] transpose(scatter), dimensions={0,2,1,3}
    }
  )"));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fold_transpose_into_scatter(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, DoNotFoldTransposeIntoScatterWhenDisabled) {
  const std::string& hlo_string = R"(
    HloModule m

    update_computation {
      a_val = f32[] parameter(0)
      b_val = f32[] parameter(1)
      ROOT add = f32[] add(a_val, b_val)
    }

    ENTRY test {
      operand = f32[10, 20] parameter(0)
      indices = s32[5, 1] parameter(1)
      updates = f32[5, 1, 20] parameter(2)

      scatter = f32[10, 20] scatter(operand, indices, updates),
        update_window_dims={1, 2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=update_computation

      ROOT transpose = f32[20, 10] transpose(scatter), dimensions={1, 0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_enable_fold_transpose_into_scatter(false);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfDynamicSlice) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      operand = f32[10] parameter(0)
      i = s32[] parameter(1)
      j = s32[] parameter(2)
      inner_ds = f32[4] dynamic-slice(operand, i), dynamic_slice_sizes={4}
      ROOT outer_ds = f32[1] dynamic-slice(inner_ds, j), dynamic_slice_sizes={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicSlice(
                  m::Parameter(0),
                  m::Add(m::Clamp(m::ConstantScalar(0), m::Parameter(2),
                                  m::ConstantScalar(3)),
                         m::Clamp(m::ConstantScalar(0), m::Parameter(1),
                                  m::ConstantScalar(6))))));
}

TEST_F(AlgebraicSimplifierTest, DynamicSliceOfDynamicSliceNarrowIndexOverflow) {
  // Each individual clamp bound (70) fits in s8, but their sum (140) overflows
  // s8.
  constexpr absl::string_view hlo_outer_overflow = R"(
    HloModule module

    ENTRY test {
      operand = f32[150] parameter(0)
      i = s8[] parameter(1)
      j = s8[] parameter(2)
      inner_ds = f32[80] dynamic-slice(operand, i), dynamic_slice_sizes={80}
      ROOT outer_ds = f32[10] dynamic-slice(inner_ds, j), dynamic_slice_sizes={10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module1,
                       ParseAndReturnVerifiedModule(hlo_outer_overflow));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module1.get()), absl_testing::IsOkAndHolds(false));

  // The combined bound (190) fits in the outer index type s32, but the inner
  // clamp bound (150) overflows the inner index type s8.
  constexpr absl::string_view hlo_inner_overflow = R"(
    HloModule module

    ENTRY test {
      operand = f32[200] parameter(0)
      i = s8[] parameter(1)
      j = s32[] parameter(2)
      inner_ds = f32[50] dynamic-slice(operand, i), dynamic_slice_sizes={50}
      ROOT outer_ds = f32[10] dynamic-slice(inner_ds, j), dynamic_slice_sizes={10}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module2,
                       ParseAndReturnVerifiedModule(hlo_inner_overflow));
  EXPECT_THAT(simplifier.Run(module2.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, DynamicUpdateSliceOfDynamicUpdateSlice) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      operand = s32[6] parameter(0)
      update = s32[1] parameter(1)
      i = s32[] parameter(2)
      j = s32[] parameter(3)
      ds = s32[3] dynamic-slice(operand, i), dynamic_slice_sizes={3}
      inner_dus = s32[3] dynamic-update-slice(ds, update, j)
      ROOT outer_dus = s32[6] dynamic-update-slice(operand, inner_dus, i)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice(
                  m::Parameter(0), m::Parameter(1),
                  m::Add(m::Clamp(m::ConstantScalar(0), m::Parameter(2),
                                  m::ConstantScalar(3)),
                         m::Clamp(m::ConstantScalar(0), m::Parameter(3),
                                  m::ConstantScalar(2))))));
}

TEST_F(AlgebraicSimplifierTest,
       DynamicUpdateSliceOfDynamicUpdateSliceNarrowIndexOverflow) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module

    ENTRY test {
      operand = f32[150] parameter(0)
      update = f32[10] parameter(1)
      i = s8[] parameter(2)
      j = s8[] parameter(3)
      ds = f32[80] dynamic-slice(operand, i), dynamic_slice_sizes={80}
      inner_dus = f32[80] dynamic-update-slice(ds, update, j)
      ROOT outer_dus = f32[150] dynamic-update-slice(operand, inner_dus, i)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest, FusesShuffleRotates) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule shuffle_module

    ENTRY main {
      p0 = f32[5]{0} parameter(0)
      r1 = f32[5]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={2}
      ROOT r2 = f32[5]{0} shuffle(r1), dimensions={0}, mode=rotate, shifts={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_TRUE(changed);

  auto* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kShuffle);
  auto* shuffle = Cast<HloShuffleInstruction>(root);
  EXPECT_EQ(shuffle->operand(0)->opcode(), HloOpcode::kParameter);
  ASSERT_EQ(shuffle->dimensions().size(), 1);
  EXPECT_EQ(shuffle->dimensions()[0], 0);
  EXPECT_EQ(shuffle->rotate().shifts(0), 3);
}

TEST_F(AlgebraicSimplifierTest, RemovesShuffleRotateOnSplatBroadcast) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule shuffle_module

    ENTRY main {
      c = f32[] constant(1.0)
      b = f32[5,5]{1,0} broadcast(c), dimensions={}
      ROOT r = f32[5,5]{1,0} shuffle(b), dimensions={0}, mode=rotate, shifts={2}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_TRUE(changed);

  auto* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBroadcast);
}

TEST_F(AlgebraicSimplifierTest, RemovesNoopDimAndCanonicalizesShift) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule shuffle_module

    ENTRY main {
      p0 = f32[5,5]{1,0} parameter(0)
      ROOT r = f32[5,5]{1,0} shuffle(p0), dimensions={1,0}, mode=rotate,
        shifts={0,-1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_TRUE(changed);

  auto* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kShuffle);
  auto* shuffle = Cast<HloShuffleInstruction>(root);
  ASSERT_EQ(shuffle->dimensions().size(), 1);
  EXPECT_EQ(shuffle->dimensions()[0], 0);
  EXPECT_EQ(shuffle->rotate().shifts(0), 4);
}

TEST_F(AlgebraicSimplifierTest, CanonicalizesMultiDimShuffleRotate) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule shuffle_module

    ENTRY main {
      p0 = f32[5,6]{1,0} parameter(0)
      ROOT r = f32[5,6]{1,0} shuffle(p0), dimensions={1,0}, mode=rotate,
        shifts={3,-2}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_TRUE(changed);

  auto* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kShuffle);
  auto* shuffle = Cast<HloShuffleInstruction>(root);
  ASSERT_EQ(shuffle->dimensions().size(), 2);
  EXPECT_EQ(shuffle->dimensions()[0], 0);
  EXPECT_EQ(shuffle->rotate().shifts(0), 3);
  EXPECT_EQ(shuffle->dimensions()[1], 1);
  EXPECT_EQ(shuffle->rotate().shifts(1), 3);
}

TEST_F(AlgebraicSimplifierTest,
       RemoveDegenerateDimensionFromDotPreservesReshapeMetadata) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    ENTRY test {
      lhs = f32[1,2,8] parameter(0)
      rhs = f32[8,3,1] parameter(1)
      ROOT dot = f32[1,2,3,1] dot(lhs, rhs),
        lhs_contracting_dims={2}, rhs_contracting_dims={0},
        metadata={op_type="dot_general" op_name="jit(_gemm)/dot_general" source_file="test.py" source_line=42},
        frontend_attributes={MUST_FUSE="123"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  const OpMetadata expected_metadata =
      m->entry_computation()->root_instruction()->metadata();
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  const HloInstruction* lhs_reshape = nullptr;
  const HloInstruction* rhs_reshape = nullptr;
  ASSERT_THAT(root, GmockMatch(m::Reshape(
                        m::Dot(m::Reshape(&lhs_reshape, m::Parameter(0)),
                               m::Reshape(&rhs_reshape, m::Parameter(1))))));
  EXPECT_THAT(lhs_reshape, op::Metadata(expected_metadata));
  EXPECT_FALSE(lhs_reshape->has_frontend_attributes());
  EXPECT_THAT(rhs_reshape, op::Metadata(expected_metadata));
  EXPECT_FALSE(rhs_reshape->has_frontend_attributes());
}

TEST_F(AlgebraicSimplifierTest,
       RewriteBatchPlusContractingAsReducePreservesMetadata) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule m
    ENTRY test {
      lhs = f8e4m3fn[8] parameter(0), metadata={op_name="lhs_param"}
      rhs = f8e4m3fn[8,4] parameter(1), metadata={op_name="rhs_param"},
        frontend_attributes={rhs_attr="1"}
      dot0 = bf16[4] dot(lhs, rhs),
        lhs_contracting_dims={0}, rhs_contracting_dims={0},
        metadata={op_type="dot_general" op_name="jit(_gemm)/dot_general" source_file="test.py" source_line=44},
        frontend_attributes={MUST_FUSE="123"},
        sharding={devices=[2]<=[2]}
      dot1 = bf16[4] dot(rhs, lhs),
        lhs_contracting_dims={0}, rhs_contracting_dims={0},
        metadata={op_type="dot_general" op_name="jit(_gemm)/dot_general" source_file="test.py" source_line=45},
        frontend_attributes={MUST_FUSE="456"},
        sharding={devices=[2]<=[2]}
      ROOT tuple = (bf16[4], bf16[4]) tuple(dot0, dot1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  const HloInstruction* root_tuple = m->entry_computation()->root_instruction();
  const HloInstruction* orig_dot0 = root_tuple->operand(0);
  const HloInstruction* orig_dot1 = root_tuple->operand(1);
  const OpMetadata lhs_param_metadata = orig_dot0->operand(0)->metadata();
  const OpMetadata rhs_param_metadata = orig_dot0->operand(1)->metadata();
  const OpMetadata expected_metadata0 = orig_dot0->metadata();
  const OpMetadata expected_metadata1 = orig_dot1->metadata();
  ASSERT_THAT(AlgebraicSimplifier(default_options_).Run(m.get()),
              absl_testing::IsOkAndHolds(true));

  const HloInstruction* new_dot0 =
      m->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* lhs_broadcast = nullptr;
  const HloInstruction* rhs_transpose = nullptr;
  ASSERT_THAT(
      new_dot0,
      GmockMatch(m::Convert(m::Reduce(
          m::Convert(m::Multiply(
              m::Broadcast(&lhs_broadcast, m::Convert(m::Parameter(0))),
              m::Convert(m::Transpose(&rhs_transpose, m::Parameter(1))))),
          m::Constant()))));
  auto has_dot0_metadata = op::Metadata(expected_metadata0);
  auto lhs_param = AllOf(op::Parameter(0), op::Metadata(lhs_param_metadata));
  auto rhs_param = AllOf(op::Parameter(1), op::Metadata(rhs_param_metadata));
  auto lhs_broadcast_matcher =
      AllOf(op::Broadcast(AllOf(op::Convert(lhs_param), has_dot0_metadata)),
            has_dot0_metadata);
  auto rhs_convert_matcher =
      AllOf(op::Convert(AllOf(op::Transpose(rhs_param), has_dot0_metadata)),
            has_dot0_metadata);
  auto multiply =
      AllOf(op::Multiply(lhs_broadcast_matcher, rhs_convert_matcher),
            has_dot0_metadata);
  auto reduce =
      AllOf(op::Reduce(AllOf(op::Convert(multiply), has_dot0_metadata),
                       AllOf(op::Constant(), op::Metadata(OpMetadata{}))),
            has_dot0_metadata);
  EXPECT_THAT(new_dot0, AllOf(op::Convert(reduce), has_dot0_metadata));
  EXPECT_FALSE(lhs_broadcast->has_frontend_attributes());
  EXPECT_FALSE(lhs_broadcast->has_sharding());
  EXPECT_FALSE(rhs_transpose->has_frontend_attributes());

  const HloInstruction* new_dot1 =
      m->entry_computation()->root_instruction()->operand(1);
  const HloInstruction* lhs_transpose = nullptr;
  const HloInstruction* rhs_broadcast = nullptr;
  const HloInstruction* zero1 = nullptr;
  ASSERT_THAT(
      new_dot1,
      GmockMatch(m::Convert(m::Reduce(
          m::Convert(m::Multiply(
              m::Convert(m::Transpose(&lhs_transpose, m::Parameter(1))),
              m::Broadcast(&rhs_broadcast, m::Convert(m::Parameter(0))))),
          m::Constant(&zero1)))));
  EXPECT_THAT(lhs_transpose, op::Metadata(expected_metadata1));
  EXPECT_FALSE(lhs_transpose->has_frontend_attributes());
  EXPECT_THAT(rhs_broadcast, op::Metadata(expected_metadata1));
  EXPECT_FALSE(rhs_broadcast->has_frontend_attributes());
  EXPECT_FALSE(rhs_broadcast->has_sharding());
  EXPECT_THAT(zero1, op::Metadata(OpMetadata{}));
}

TEST_F(AlgebraicSimplifierTest,
       DoNotSimplifyOrFoldPadIntoBlockQuantizedConvolution) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule block_quant_conv

    %scale_fn (amax: bf16[]) -> bf16[] {
      ROOT %amax = bf16[] parameter(0)
    }

    ENTRY main {
      p0 = bf16[16,256]{1,0} parameter(0)
      p1 = f8e4m3fn[256,16]{1,0} parameter(1)
      ROOT conv = f32[16,16]{1,0} convolution(p0, p1),
        dim_labels=bf_io->bf,
        block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  options.set_enable_conv_simplification(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kConvolution);
}

TEST_F(AlgebraicSimplifierTest,
       DoNotFoldPadOrHoistScalarIntoBlockQuantizedConvolution) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule block_quant_conv_pad_and_scalar

    %scale_fn (amax: bf16[]) -> bf16[] {
      ROOT %amax = bf16[] parameter(0)
    }

    ENTRY main {
      p0 = bf16[2,4,256]{2,1,0} parameter(0)
      c2 = bf16[] constant(2.0)
      b2 = bf16[2,4,256]{2,1,0} broadcast(c2), dimensions={}
      scaled = bf16[2,4,256]{2,1,0} multiply(p0, b2)
      zero = bf16[] constant(0.0)
      padded = bf16[2,6,256]{2,1,0} pad(scaled, zero), padding=0_0x1_1x0_0
      filter = f8e4m3fn[1,256,16]{2,1,0} constant({...})
      conv = f32[2,6,16]{2,1,0} convolution(padded, filter),
        window={size=1}, dim_labels=b0f_0io->b0f,
        block_scaling_config={lhs={block_sizes=1x1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
      bias = f32[2,6,16]{2,1,0} parameter(1)
      added = f32[2,6,16]{2,1,0} add(conv, bias)
      c3 = f32[16]{0} constant({...})
      b3 = f32[2,6,16]{2,1,0} broadcast(c3), dimensions={2}
      ROOT out = f32[2,6,16]{2,1,0} multiply(added, b3)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  options.set_enable_conv_simplification(true);
  options.set_enable_scalar_multiply_reduction(true);
  options.set_enable_conv_add_multiply_reorder(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  const HloInstruction* conv =
      module->entry_computation()->GetInstructionWithName("conv");
  ASSERT_NE(conv, nullptr);
  EXPECT_EQ(conv->operand(0)->opcode(), HloOpcode::kPad);
  EXPECT_EQ(conv->operand(0)->operand(0)->opcode(), HloOpcode::kMultiply);
  EXPECT_EQ(conv->operand(1)->opcode(), HloOpcode::kConstant);
}

TEST_F(AlgebraicSimplifierTest, DoNotHoistScalarIntoBlockQuantizedConvolution) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule block_quant_conv_scalar_hoist

    %scale_fn (amax: bf16[]) -> bf16[] {
      ROOT %amax = bf16[] parameter(0)
    }

    ENTRY main {
      p0 = bf16[2,4,256]{2,1,0} parameter(0)
      c2 = bf16[] constant(2.0)
      b2 = bf16[2,4,256]{2,1,0} broadcast(c2), dimensions={}
      scaled = bf16[2,4,256]{2,1,0} multiply(p0, b2)
      filter = f8e4m3fn[1,256,16]{2,1,0} parameter(1)
      ROOT conv = f32[2,4,16]{2,1,0} convolution(scaled, filter),
        window={size=1}, dim_labels=b0f_0io->b0f,
        block_scaling_config={lhs={block_sizes=1x1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  AlgebraicSimplifierOptions options = default_options_;
  options.set_is_layout_sensitive(true);
  options.set_enable_conv_simplification(true);
  options.set_enable_scalar_multiply_reduction(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kMultiply);
}

TEST_F(AlgebraicSimplifierTest, NonBitcastDegenerateTranspose) {
  // Reshape in logical dimensions, layouts require a physical transpose.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  // Physical: f32[2,1,6,7]{3,2,1,0}
  p = f32[1,6,2,7]{3,1,0,2} parameter(0)
  // Physical: f32[1,6,2,7]{3,2,1,0}, dimensions={1,2,0,3}
  ROOT t = f32[6,2,1,7]{3,1,0,2} transpose(p), dimensions={1,2,0,3}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;

  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Parameter(0))));

  options.set_is_layout_sensitive(false);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, BitcastDegenerateTranspose) {
  // Reshape in logical dimensions, layouts make it a physical bitcast.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  // Physical: f32[1,2,6]{2,1,0}
  p = f32[1,6,2]{1,2,0} parameter(0)
  // Physical: f32[1,2,6]{2,1,0}, dimensions={0,1,2}
  ROOT t = f32[6,2,1]{0,1,2} transpose(p), dimensions={1,2,0}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto module_clone = module->Clone();
  AlgebraicSimplifierOptions options;

  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));

  options.set_is_layout_sensitive(false);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module_clone.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module_clone->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, DegenerateTransposeReshapeBitcastOnly) {
  // Reshape in logical dimensions, physical transpose only moves a degenerate
  // dim so ReshapeIsBitcast is true while TransposeIsBitcast is false.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  // Physical: f32[2,1,6]{2,1,0}
  p = f32[2,1,6]{2,1,0} parameter(0)
  // Physical: f32[1,2,6]{2,1,0}, dimensions={1,0,2}
  ROOT t = f32[1,2,6]{2,1,0} transpose(p), dimensions={1,0,2}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto module_clone = module->Clone();
  AlgebraicSimplifierOptions options;

  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));

  options.set_is_layout_sensitive(false);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module_clone.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module_clone->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, LogicalSwapBitcastTranspose) {
  // Transpose in logical dimensions, layouts make it a physical bitcast.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  // Physical: f32[6,2,1]{2,1,0}
  p = f32[6,2,1]{2,1,0} parameter(0)
  // Physical: f32[6,2,1]{2,1,0}, dimensions={0,1,2}
  ROOT t = f32[2,6,1]{2,0,1} transpose(p), dimensions={1,0,2}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;

  options.set_is_layout_sensitive(false);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(m::Parameter(0))));

  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Parameter(0))));
}

TEST_F(AlgebraicSimplifierTest, FoldNoOpDynamicUpdateSliceOfDynamicSlice) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[32,128] parameter(0)
      i0 = s32[] parameter(1)
      i1 = s32[] parameter(2)
      ds = f32[1,128] dynamic-slice(xs, i0, i1), dynamic_slice_sizes={1,128}
      ROOT dus = f32[32,128] dynamic-update-slice(xs, ds, i0, i1)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest,
       FoldNoOpDynamicUpdateSliceOfDynamicSliceConstantIndices) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[32,128] parameter(0)
      c3 = s32[] constant(3)
      c0 = s32[] constant(0)
      ds = f32[1,128] dynamic-slice(xs, c3, c0), dynamic_slice_sizes={1,128}
      ROOT dus = f32[32,128] dynamic-update-slice(xs, ds, c3, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest,
       FoldNoOpDynamicUpdateSliceOfDynamicSliceClampedConstants) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[8,32,128] parameter(0)
      i0 = s32[] parameter(1)
      c_neg = s32[] constant(-5)
      c0 = s32[] constant(0)
      c_oob1 = s32[] constant(150)
      c_oob2 = s32[] constant(200)
      ds = f32[2,4,16] dynamic-slice(xs, i0, c_neg, c_oob1), dynamic_slice_sizes={2,4,16}
      ROOT dus = f32[8,32,128] dynamic-update-slice(xs, ds, i0, c0, c_oob2)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  ASSERT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(AlgebraicSimplifierTest,
       NoFoldDynamicUpdateSliceOfDynamicSliceMismatchedIndices) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[32,128] parameter(0)
      i0 = s32[] parameter(1)
      j0 = s32[] parameter(2)
      c0 = s32[] constant(0)
      ds = f32[1,128] dynamic-slice(xs, i0, c0), dynamic_slice_sizes={1,128}
      ROOT dus = f32[32,128] dynamic-update-slice(xs, ds, j0, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest,
       NoFoldDynamicUpdateSliceOfDynamicSliceDifferentBase) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[32,128] parameter(0)
      ys = f32[32,128] parameter(1)
      i0 = s32[] parameter(2)
      c0 = s32[] constant(0)
      ds = f32[1,128] dynamic-slice(ys, i0, c0), dynamic_slice_sizes={1,128}
      ROOT dus = f32[32,128] dynamic-update-slice(xs, ds, i0, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest,
       NoFoldDynamicUpdateSliceOfDynamicSliceDynamicShape) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[<=32,128] parameter(0)
      i0 = s32[] parameter(1)
      c0 = s32[] constant(0)
      ds = f32[1,128] dynamic-slice(xs, i0, c0), dynamic_slice_sizes={1,128}
      ROOT dus = f32[<=32,128] dynamic-update-slice(xs, ds, i0, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest, NoFoldDynamicUpdateSliceOfStridedSlice) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[8] parameter(0)
      c0 = s32[] constant(0)
      s = f32[4] slice(xs), slice={[0:8:2]}
      ROOT dus = f32[8] dynamic-update-slice(xs, s, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest,
       NoFoldDynamicUpdateSliceOfSliceMismatchedStart) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[8] parameter(0)
      c0 = s32[] constant(0)
      s = f32[4] slice(xs), slice={[1:5]}
      ROOT dus = f32[8] dynamic-update-slice(xs, s, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest,
       NoFoldDynamicUpdateSliceOfDynamicSliceMixedPrecision) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY test {
      xs = f32[32,128] parameter(0)
      i0 = s32[] parameter(1)
      c0 = s32[] constant(0)
      ds = bf16[1,128] dynamic-slice(xs, i0, c0), dynamic_slice_sizes={1,128}
      ROOT dus = f32[32,128] dynamic-update-slice(xs, ds, i0, c0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifier simplifier(default_options_);
  EXPECT_THAT(simplifier.Run(module.get()), absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::DynamicUpdateSlice()));
}

TEST_F(AlgebraicSimplifierTest, SliceOfBitcastOfConcatenateOfBitcasts) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[10,8192]{1,0} parameter(0)
  p1 = f32[10,8192]{1,0} parameter(1)
  bc0 = f32[8192,10]{0,1} bitcast(p0)
  bc1 = f32[8192,10]{0,1} bitcast(p1)
  concat = f32[8192,20]{0,1} concatenate(bc0, bc1), dimensions={1}
  bc_out = f32[20,8192]{1,0} bitcast(concat)
  slice0 = f32[10,8192]{1,0} slice(bc_out), slice={[0:10], [0:8192]}
  slice1 = f32[10,8192]{1,0} slice(bc_out), slice={[10:20], [0:8192]}
  ROOT out = (f32[10,8192]{1,0}, f32[10,8192]{1,0}) tuple(slice0, slice1)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(HloPassFix<AlgebraicSimplifier>(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Parameter(0), m::Parameter(1))));
}

TEST_F(AlgebraicSimplifierTest, SliceOfBitcastOfConcatenate3DPartialSlice) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[2,3,4]{2,1,0} parameter(0)
  p1 = f32[2,5,4]{2,1,0} parameter(1)
  concat = f32[2,8,4]{2,1,0} concatenate(p0, p1), dimensions={1}
  bc = f32[4,2,8]{0,2,1} bitcast(concat)
  ROOT slice0 = f32[4,2,2]{0,2,1} slice(bc), slice={[0:4], [0:2], [4:6]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(HloPassFix<AlgebraicSimplifier>(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Bitcast(m::Slice(m::Parameter(1)))));
  const HloInstruction* new_slice = root->operand(0);
  EXPECT_THAT(new_slice->slice_starts(), ElementsAre(0, 1, 0));
  EXPECT_THAT(new_slice->slice_limits(), ElementsAre(2, 3, 4));
}

TEST_F(AlgebraicSimplifierTest, SliceOfBitcastOfConcatenateMultipleUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[8192,10]{0,1} parameter(0)
  p1 = f32[8192,10]{0,1} parameter(1)
  concat = f32[8192,20]{0,1} concatenate(p0, p1), dimensions={1}
  bc = f32[20,8192]{1,0} bitcast(concat)
  slice0 = f32[10,8192]{1,0} slice(bc), slice={[0:10], [0:8192]}
  ROOT out = (f32[8192,20]{0,1}, f32[10,8192]{1,0}) tuple(concat, slice0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(HloPassFix<AlgebraicSimplifier>(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Concatenate(m::Parameter(0), m::Parameter(1)),
                          m::Bitcast(m::Parameter(0)))));
}

TEST_F(AlgebraicSimplifierTest,
       SliceOfNonTransposeBitcastOfConcatenateNotRewritten) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[8192,10]{0,1} parameter(0)
  p1 = f32[8192,10]{0,1} parameter(1)
  concat = f32[8192,20]{0,1} concatenate(p0, p1), dimensions={1}
  bc = f32[163840]{0} bitcast(concat)
  ROOT slice0 = f32[81920]{0} slice(bc), slice={[0:81920]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest,
       SliceOfBitcastOfConcatenateWithControlDependencyNotRewritten) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[4,2]{0,1} parameter(0)
  p1 = f32[4,2]{0,1} parameter(1)
  concat = f32[4,4]{0,1} concatenate(p0, p1), dimensions={1}
  bc = f32[4,4]{1,0} bitcast(concat)
  slice0 = f32[2,4]{1,0} slice(bc), slice={[0:2], [0:4]}, control-predecessors={p0}
  ROOT out = f32[2,4]{1,0} negate(slice0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(AlgebraicSimplifierTest,
       SliceOfBitcastOfConcatenateWithShardingDoesNotCopyUnpermutedSharding) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p0 = f32[4,2]{0,1} parameter(0)
  p1 = f32[4,2]{0,1} parameter(1)
  concat = f32[4,4]{0,1} concatenate(p0, p1), dimensions={1}
  bc = f32[4,4]{1,0} bitcast(concat)
  ROOT slice0 = f32[3,4]{1,0} slice(bc), slice={[0:3], [0:4]}, sharding={devices=[2,1]<=[2]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  EXPECT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Bitcast(m::Slice(m::Concatenate()))));
  EXPECT_FALSE(root->operand(0)->has_sharding());
  EXPECT_TRUE(root->has_sharding());
}
}  // namespace
}  // namespace xla
