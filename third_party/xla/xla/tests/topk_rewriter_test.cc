/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/topk_rewriter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/xla_data.pb.h"

namespace m = ::xla::match;

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;

class TopkRewriterTest : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  void ExpectSingleSort(
      const HloModule* module,
      const std::vector<PrimitiveType>& expected_operand_types,
      std::optional<bool> expected_is_stable = std::nullopt) {
    std::vector<HloInstruction*> sorts =
        FindInstructions(module, HloOpcode::kSort);
    ASSERT_EQ(sorts.size(), 1);
    const auto* sort = Cast<HloSortInstruction>(sorts[0]);
    std::vector<PrimitiveType> actual_operand_types;
    actual_operand_types.reserve(sort->operand_count());
    for (const HloInstruction* operand : sort->operands()) {
      actual_operand_types.push_back(operand->shape().element_type());
    }
    EXPECT_EQ(actual_operand_types, expected_operand_types);
    if (expected_is_stable.has_value()) {
      EXPECT_EQ(sort->is_stable(), *expected_is_stable);
    }
  }

  void DecomposeAndExpectSingleSort(
      HloModule* module, TopkDecomposer::Options options,
      const std::vector<PrimitiveType>& expected_operand_types,
      std::optional<bool> expected_is_stable = std::nullopt) {
    ASSERT_OK_AND_ASSIGN(bool changed,
                         TopkDecomposer(std::move(options)).Run(module));
    EXPECT_TRUE(changed);
    ASSERT_OK(HloDCE().Run(module).status());
    ASSERT_OK(TupleSimplifier().Run(module).status());
    ASSERT_OK(verifier().Run(module).status());
    ExpectSingleSort(module, expected_operand_types, expected_is_stable);
  }

  void DecomposeAndExpectSingleSort(
      absl::string_view hlo_string,
      const std::vector<PrimitiveType>& expected_operand_types,
      std::optional<bool> expected_is_stable = std::nullopt,
      TopkDecomposer::Options options = {}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_string));
    DecomposeAndExpectSingleSort(module.get(), std::move(options),
                                 expected_operand_types, expected_is_stable);
  }

  template <typename CheckFn>
  void RewriteVerifyAndCompare(absl::string_view hlo_string,
                               CheckFn&& check_rewritten) {
    auto test_preprocessor = [&](HloModule* module) {
      EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                    return true;
                  }).Run(module),
                  absl_testing::IsOkAndHolds(true));
      EXPECT_OK(HloDCE().Run(module).status());
      EXPECT_OK(verifier().Run(module).status());
      check_rewritten(module);
      EXPECT_THAT(TopkDecomposer().Run(module),
                  absl_testing::IsOkAndHolds(true));
      EXPECT_OK(verifier().Run(module).status());
    };
    EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_string, std::nullopt,
                                         /*reference_preprocessor=*/nullptr,
                                         test_preprocessor));
  }
};

std::string getComparator() {
  return R"(
%compare {
  %p.1.lhs.8 = s32[] parameter(2)
  %p.1.rhs.9 = s32[] parameter(3)
  %p.0.lhs.6 = f32[] parameter(0)
  %bitcast-convert.11 = s32[] bitcast-convert(%p.0.lhs.6)
  %constant.15 = s32[] constant(0)
  %compare.16 = pred[] compare(%bitcast-convert.11, %constant.15), direction=LT
  %constant.10 = u32[] constant(2147483647)
  %bitcast-convert.12 = u32[] bitcast-convert(%p.0.lhs.6)
  %subtract.13 = u32[] subtract(%constant.10, %bitcast-convert.12)
  %bitcast-convert.14 = s32[] bitcast-convert(%subtract.13)
  %select.17 = s32[] select(%compare.16, %bitcast-convert.14,
                            %bitcast-convert.11)
  %p.0.rhs.7 = f32[] parameter(1)
  %bitcast-convert.19 = s32[] bitcast-convert(%p.0.rhs.7)
  %constant.23 = s32[] constant(0)
  %compare.24 = pred[] compare(%bitcast-convert.19, %constant.23), direction=LT
  %constant.18 = u32[] constant(2147483647)
  %bitcast-convert.20 = u32[] bitcast-convert(%p.0.rhs.7)
  %subtract.21 = u32[] subtract(%constant.18, %bitcast-convert.20)
  %bitcast-convert.22 = s32[] bitcast-convert(%subtract.21)
  %select.25 = s32[] select(%compare.24, %bitcast-convert.22,
                            %bitcast-convert.19)
  ROOT %compare.26 = pred[] compare(%select.17, %select.25), direction=GT
})";
}

std::string getConvertMaxComparator() {
  return R"(
%compare {
  %p.1.lhs.6 = s32[] parameter(2)
  %p.1.rhs.7 = s32[] parameter(3)
  %p.0.lhs.4 = f32[] parameter(0)
  %bitcast-convert = s32[] bitcast-convert(f32[] %p.0.lhs.4)
  %constant = s32[] constant(0)
  %compare = pred[] compare(s32[] %bitcast-convert, s32[] %constant), direction=LT
  %constant.1 = s32[] constant(2147483647)
  %convert = u32[] convert(s32[] %constant.1)
  %bitcast-convert.1 = u32[] bitcast-convert(f32[] %p.0.lhs.4)
  %subtract = u32[] subtract(u32[] %convert, u32[] %bitcast-convert.1)
  %bitcast-convert.2 = s32[] bitcast-convert(u32[] %subtract)
  %select = s32[] select(pred[] %compare, s32[] %bitcast-convert.2, s32[] %bitcast-convert)
  %p.0.rhs.5 = f32[] parameter(1)
  %bitcast-convert.3 = s32[] bitcast-convert(f32[] %p.0.rhs.5)
  %compare.1 = pred[] compare(s32[] %bitcast-convert.3, s32[] %constant), direction=LT
  %bitcast-convert.4 = u32[] bitcast-convert(f32[] %p.0.rhs.5)
  %subtract.1 = u32[] subtract(u32[] %convert, u32[] %bitcast-convert.4)
  %bitcast-convert.5 = s32[] bitcast-convert(u32[] %subtract.1)
  %select.1 = s32[] select(pred[] %compare.1, s32[] %bitcast-convert.5, s32[] %bitcast-convert.3)
  ROOT %compare.2 = pred[] compare(s32[] %select, s32[] %select.1), direction=GT
})";
}

std::string getComparatorNoIota() {
  return R"(
%compare {
  %p.0.lhs.6 = f32[] parameter(0)
  %bitcast-convert.11 = s32[] bitcast-convert(%p.0.lhs.6)
  %constant.15 = s32[] constant(0)
  %compare.16 = pred[] compare(%bitcast-convert.11, %constant.15), direction=LT
  %constant.10 = u32[] constant(2147483647)
  %bitcast-convert.12 = u32[] bitcast-convert(%p.0.lhs.6)
  %subtract.13 = u32[] subtract(%constant.10, %bitcast-convert.12)
  %bitcast-convert.14 = s32[] bitcast-convert(%subtract.13)
  %select.17 = s32[] select(%compare.16, %bitcast-convert.14,
                            %bitcast-convert.11)
  %p.0.rhs.7 = f32[] parameter(1)
  %bitcast-convert.19 = s32[] bitcast-convert(%p.0.rhs.7)
  %constant.23 = s32[] constant(0)
  %compare.24 = pred[] compare(%bitcast-convert.19, %constant.23), direction=LT
  %constant.18 = u32[] constant(2147483647)
  %bitcast-convert.20 = u32[] bitcast-convert(%p.0.rhs.7)
  %subtract.21 = u32[] subtract(%constant.18, %bitcast-convert.20)
  %bitcast-convert.22 = s32[] bitcast-convert(%subtract.21)
  %select.25 = s32[] select(%compare.24, %bitcast-convert.22,
                            %bitcast-convert.19)
  ROOT %compare.26 = pred[] compare(%select.17, %select.25), direction=GT
})";
}

std::string getCompareComparator() {
  return R"(
  %compare {
  %Arg_0.100 = f32[] parameter(0)
  %Arg_1.101 = f32[] parameter(1)
  %Arg_2.102 = s32[] parameter(2)
  %Arg_3.103  = s32[] parameter(3)
  ROOT %compare.56364 = pred[] compare(f32[] %Arg_0.100, f32[] %Arg_1.101), direction=GT, order=TOTAL
})";
}

std::string getStableComparator() {
  return R"(
  %compare {
    %p.1.lhs.40628 = s32[] parameter(2)
    %p.1.rhs.40629 = s32[] parameter(3)
    %constant.40630 = pred[] constant(true)
    %broadcast.40631 = pred[] broadcast(pred[] %constant.40630), dimensions={}
    %p.0.lhs.40626 = f32[] parameter(0)
    %p.0.rhs.40627 = f32[] parameter(1)
    %compare.40632 = pred[] compare(f32[] %p.0.lhs.40626, f32[] %p.0.rhs.40627), direction=GT, order=TOTAL
    ROOT %select.40633 = pred[] select(pred[] %broadcast.40631, pred[] %compare.40632, pred[] %broadcast.40631)
  })";
}

bool IsStableSort(const HloInstruction* inst) {
  auto* sort = DynCast<HloSortInstruction>(inst);
  return sort != nullptr && sort->is_stable();
}

bool IsUnstableSort(const HloInstruction* inst) {
  auto* sort = DynCast<HloSortInstruction>(inst);
  return sort != nullptr && !sort->is_stable();
}

TEST_F(TopkRewriterTest, Rewrite) {
  for (std::string comparator :
       {getComparator(), getCompareComparator(), getStableComparator()}) {
    const std::string hlo_string = R"(
HloModule module
)" + comparator + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[8,1234567] iota(), iota_dimension=1
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
  %get-tuple-element.30 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,5] slice(%get-tuple-element.30), slice={[0:8], [0:5]}
  ROOT %tuple.32 = (f32[8,5], s32[8,5]) tuple(%slice.29, %slice.31)
})";
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    EXPECT_TRUE(changed);
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Tuple(
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0),
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0)->operand(0);
    EXPECT_THAT(cc->custom_call_target(), "TopK");
  }
}

TEST_F(TopkRewriterTest, RewriteWithBroadcast) {
  for (std::string comparator :
       {getComparator(), getCompareComparator(), getStableComparator()}) {
    const std::string hlo_string = R"(
HloModule module
)" + comparator + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[1234567]{0} iota(), iota_dimension=0
  %broadcast.5 = s32[8,1234567]{1,0} broadcast(iota.4), dimensions={1}
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %broadcast.5),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
  %get-tuple-element.30 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,5] slice(%get-tuple-element.30), slice={[0:8], [0:5]}
  ROOT %tuple.32 = (f32[8,5], s32[8,5]) tuple(%slice.29, %slice.31)
})";
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    EXPECT_TRUE(changed);
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Tuple(
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0),
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0)->operand(0);
    EXPECT_THAT(cc->custom_call_target(), "TopK");
  }
}

TEST_F(TopkRewriterTest, RewriteWithConvertMaxComparator) {
  const std::string hlo_string = R"(
HloModule module
)" + getConvertMaxComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[8,1234567] iota(), iota_dimension=1
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
  %get-tuple-element.30 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,5] slice(%get-tuple-element.30), slice={[0:8], [0:5]}
  ROOT %tuple.32 = (f32[8,5], s32[8,5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0),
                  m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, RewriteUnbatched) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[1234567] parameter(0)
  %iota.4 = s32[1234567] iota(), iota_dimension=0
  %sort.27 = (f32[1234567], s32[1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={0}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[5] slice(%get-tuple-element.28), slice={[0:5]}
  %get-tuple-element.30 = s32[1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[5] slice(%get-tuple-element.30), slice={[0:5]}
  ROOT %tuple.32 = (f32[5], s32[5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0),
                  m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, RewriteTranspose) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[1234567,8] parameter(0)
  %iota.4 = s32[1234567,8] iota(), iota_dimension=0
  %sort.27 = (f32[1234567,8], s32[1234567,8]) sort(%arg_tuple.1, %iota.4),
    dimensions={0}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[1234567,8] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[5,8] slice(%get-tuple-element.28), slice={[0:5], [0:8]}
  %get-tuple-element.30 = s32[1234567,8] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[5,8] slice(%get-tuple-element.30), slice={[0:5], [0:8]}
  ROOT %tuple.32 = (f32[5,8], s32[5,8]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  LOG(INFO) << module->entry_computation()->ToString();
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Transpose(m::GetTupleElement(
                      m::CustomCall(m::Transpose(m::Parameter(0))), 0)),
                  m::Transpose(m::GetTupleElement(
                      m::CustomCall(m::Transpose(m::Parameter(0))), 1)))));
  const HloInstruction* cc = module->entry_computation()
                                 ->root_instruction()
                                 ->operand(0)
                                 ->operand(0)
                                 ->operand(0);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, RewriteReshape) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[3,8,1234567] parameter(0)
  %iota.4 = s32[3,8,1234567] iota(), iota_dimension=2
  %sort.27 = (f32[3,8,1234567], s32[3,8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={2}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[3, 8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[3,8,5] slice(%get-tuple-element.28), slice={[0:3], [0:8], [0:5]}
  %get-tuple-element.30 = s32[3,8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[3,8,5] slice(%get-tuple-element.30), slice={[0:3], [0:8], [0:5]}
  ROOT %tuple.32 = (f32[3,8,5], s32[3,8,5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(m::Reshape(m::Parameter(0))), 0)),
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(m::Reshape(m::Parameter(0))), 1)))));
  const HloInstruction* cc = module->entry_computation()
                                 ->root_instruction()
                                 ->operand(0)
                                 ->operand(0)
                                 ->operand(0);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, RewriteNoIota) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparatorNoIota() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %sort.27 = f32[8,1234567] sort(%arg_tuple.1), dimensions={1}, is_stable=true, to_apply=%compare
  ROOT %slice.29 = f32[8,5] slice(%sort.27), slice={[0:8], [0:5]}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0)));
  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, RoundTripNoIota) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparatorNoIota() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %sort.27 = f32[8,1234567] sort(%arg_tuple.1), dimensions={1}, is_stable=true, to_apply=%compare, metadata={op_type="x" op_name="y"}
  ROOT %slice.29 = f32[8,5] slice(%sort.27), slice={[0:8], [0:5]}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto run_topk_pass = [&] {
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    ASSERT_TRUE(changed);
    auto root = module->entry_computation()->root_instruction();
    ASSERT_THAT(root, GmockMatch(m::GetTupleElement(
                          m::CustomCall(m::Parameter(0)), 0)));
    CHECK_EQ(root->metadata().op_type(), "x");
    CHECK_EQ(root->metadata().op_name(), "y");
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_THAT(cc->custom_call_target(), "TopK");
  };
  // Start by producing a TopK...
  run_topk_pass();
  // ... ensuring it decomposes into sort+slice...
  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  auto root = module->entry_computation()->root_instruction();
  HloInstruction* sort;
  EXPECT_THAT(
      root, GmockMatch(m::Slice(
                m::Sort(&sort, m::Parameter(0)).WithPredicate(IsStableSort))));
  CHECK_EQ(root->metadata().op_type(), "x");
  CHECK_EQ(root->metadata().op_name(), "y");
  CHECK_EQ(sort->metadata().op_type(), "x");
  CHECK_EQ(sort->metadata().op_name(), "y");
  // ... and that it can become a topk again.
  run_topk_pass();
}

TEST_F(TopkRewriterTest, RoundTripOnlyIota) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[1234567]{0} iota(), iota_dimension=0
  %broadcast.5 = s32[8,1234567]{1,0} broadcast(iota.4), dimensions={1}
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %broadcast.5),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  ROOT %slice.29 = s32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto run_topk_pass = [&] {
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    ASSERT_TRUE(changed);
    EXPECT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1)));
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_THAT(cc->custom_call_target(), "TopK");
  };
  // Start by producing a TopK...
  run_topk_pass();
  // ... ensuring it decomposes into sort+slice...
  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Slice(m::GetTupleElement(
          m::Sort(m::Parameter(0), m::Iota()).WithPredicate(IsStableSort),
          1))));
  // ... and that it can become a topk again.
  run_topk_pass();
}

class TopkRewriterStabilityTest : public TopkRewriterTest,
                                  public ::testing::WithParamInterface<bool> {};

TEST_P(TopkRewriterStabilityTest, RoundTrip) {
  bool is_stable = GetParam();
  std::string is_stable_str = is_stable ? "true" : "false";

  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,8192] parameter(0)
  %iota.4 = s32[8,8192] iota(), iota_dimension=1
  %sort.27 = (f32[8,8192], s32[8,8192]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=)" +
                                 is_stable_str + R"(, to_apply=%compare
  %get-tuple-element.28 = f32[8,8192] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,2000] slice(%get-tuple-element.28), slice={[0:8], [0:2000]}
  %get-tuple-element.30 = s32[8,8192] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,2000] slice(%get-tuple-element.30), slice={[0:8], [0:2000]}
  ROOT %tuple.32 = (f32[8,2000], s32[8,2000]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto run_topk_pass = [&] {
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    ASSERT_TRUE(changed);
    ASSERT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Tuple(
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0),
                    m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0)->operand(0);
    ASSERT_THAT(cc->custom_call_target(), "TopK");
    if (!is_stable) {
      EXPECT_EQ(cc->raw_backend_config_string(),
                "{is_stable = false, order = \"TOTAL\"}");
    }
  };
  // Start by producing a TopK...
  run_topk_pass();
  // ... ensuring it decomposes into sort+slice...
  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());
  auto sort_matcher =
      m::Sort(m::Parameter(0), m::Iota())
          .WithPredicate(is_stable ? IsStableSort : IsUnstableSort);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Slice(m::GetTupleElement(sort_matcher, 0)),
                          m::Slice(m::GetTupleElement(sort_matcher, 1)))));
  // ... and that it can become a topk again.
  run_topk_pass();
}

INSTANTIATE_TEST_SUITE_P(TopkRewriterStability, TopkRewriterStabilityTest,
                         ::testing::Bool());

// Equivalent to RoundTripNoIota, but the comparator requires indices.
TEST_F(TopkRewriterTest, RoundTripValueOnly) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[8,1234567] iota(), iota_dimension=1
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  ROOT %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto run_topk_pass = [&] {
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    ASSERT_TRUE(changed);
    ASSERT_THAT(
        module->entry_computation()->root_instruction(),
        GmockMatch(m::GetTupleElement(m::CustomCall(m::Parameter(0)), 0)));
    const HloInstruction* cc =
        module->entry_computation()->root_instruction()->operand(0);
    ASSERT_THAT(cc->custom_call_target(), "TopK");
  };
  // Start by producing a TopK...
  run_topk_pass();
  // ... ensuring it decomposes into sort+slice...
  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());
  auto sort_matcher =
      m::Sort(m::Parameter(0), m::Iota()).WithPredicate(IsStableSort);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::GetTupleElement(sort_matcher, 0))));
  // ... and that it can become a topk again.
  run_topk_pass();
}

TEST_F(TopkRewriterTest, SanityCheckOutput) {
  const std::string hlo_string = R"(
HloModule module
)" + getCompareComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[1234] parameter(0)
  %iota.4 = s32[1234] iota(), iota_dimension=0
  %sort.27 = (f32[1234], s32[1234]) sort(%arg_tuple.1, %iota.4),
    dimensions={0}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[1234] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[5] slice(%get-tuple-element.28), slice={[0:5]}
  %get-tuple-element.30 = s32[1234] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[5] slice(%get-tuple-element.30), slice={[0:5]}
  ROOT %tuple.32 = (f32[5], s32[5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto source_module,
                       ParseAndReturnVerifiedModule(hlo_string));
  auto topk_module = source_module->Clone();
  EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                return true;
              }).Run(topk_module.get()),
              absl_testing::IsOkAndHolds(true));
  auto decomposed_module = topk_module->Clone();
  EXPECT_THAT(TopkDecomposer().Run(decomposed_module.get()),
              absl_testing::IsOkAndHolds(true));
  const size_t source_size = 1234;
  std::vector<float> source(source_size);
  std::iota(source.begin(), source.end(), 80000);
  auto input = LiteralUtil::CreateR1<float>(source);
  std::vector<float> top_k({81233, 81232, 81231, 81230, 81229});
  // Ensure all 3 modules produce the same output on the same input.
  auto check_result = [&](std::unique_ptr<HloModule> module) {
    ASSERT_OK_AND_ASSIGN(auto result, Execute(std::move(module), {&input}));
    LiteralTestUtil::ExpectR1Equal<float>(top_k, result.DecomposeTuple()[0]);
  };
  check_result(std::move(source_module));
  check_result(std::move(decomposed_module));
}

TEST_F(TopkRewriterTest, Equivalent) {
  const std::string hlo_string = R"(
HloModule module
)" + getCompareComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[1234] parameter(0)
  %iota.4 = s32[1234] iota(), iota_dimension=0
  %sort.27 = (f32[1234], s32[1234]) sort(%arg_tuple.1, %iota.4),
    dimensions={0}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[1234] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[5] slice(%get-tuple-element.28), slice={[0:5]}
  %get-tuple-element.30 = s32[1234] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[5] slice(%get-tuple-element.30), slice={[0:5]}
  ROOT %tuple.32 = (f32[5], s32[5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto source_module,
                       ParseAndReturnVerifiedModule(hlo_string));
  auto round_trip = [](HloModule* module) {
    EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                  return true;
                }).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopkDecomposer().Run(module), absl_testing::IsOkAndHolds(true));
  };
  EXPECT_TRUE(
      RunAndCompare(std::move(source_module), std::nullopt, round_trip));
}

TEST_F(TopkRewriterTest, DecomposerStability) {
  const std::string hlo_string = R"(
HloModule module
)" + getCompareComparator() + R"(
ENTRY cluster {
  %constant.1 = f32[] constant(42)
  %broadcast.2= f32[1234] broadcast(f32[] %constant.1), dimensions={}
  %iota.4 = s32[1234] iota(), iota_dimension=0
  %sort.27 = (f32[1234], s32[1234]) sort(%broadcast.2, %iota.4),
    dimensions={0}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[1234] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[5] slice(%get-tuple-element.28), slice={[0:5]}
  %get-tuple-element.30 = s32[1234] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[5] slice(%get-tuple-element.30), slice={[0:5]}
  ROOT %tuple.32 = (f32[5], s32[5]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto source_module,
                       ParseAndReturnVerifiedModule(hlo_string));
  auto round_trip = [](HloModule* module) {
    EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                  return true;
                }).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopkDecomposer().Run(module), absl_testing::IsOkAndHolds(true));
  };
  EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(source_module), std::nullopt,
                                       round_trip));
}

TEST_F(TopkRewriterTest, TopKDecomposition) {
  const std::string hlo_string = R"(
HloModule topk

ENTRY TopK {
  x = f32[10,10]{0,1} parameter(0)
  ROOT topk = (f32[10,2]{0,1}, s32[10,2]{0,1}) topk(x), k=2, largest=true
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());
  auto sort_matcher = op::Sort(op::Parameter(0), op::Iota());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Slice(op::GetTupleElement(sort_matcher, 0)),
                        op::Slice(op::GetTupleElement(sort_matcher, 1))));

  // Check that we also match the topk rewriter, effectively roundtripping.
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
}

TEST_F(TopkRewriterTest, TopKWithSingleTupleUser) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule topk
ENTRY main {
  x = f32[7] parameter(0)
  top = (f32[3], s32[3]) topk(x), k=3, largest=true
  ROOT result = ((f32[3], s32[3])) tuple(top)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed, TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Tuple(op::Slice(), op::Slice())));
}

TEST_F(TopkRewriterTest, TopKDecompositionPacked) {
  const std::string hlo_string = R"(
HloModule topk

ENTRY TopK {
  x = bf16[10,10]{0,1} parameter(0)
  ROOT topk = (bf16[10,2]{0,1}, s32[10,2]{0,1}) topk(x), k=2, largest=true
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());

  // Check that the decomposition generated a single-operand unstable sort of
  // type S32.
  int sort_count = 0;
  for (HloInstruction* inst : module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kSort) {
      sort_count++;
      EXPECT_EQ(inst->operand_count(), 1);
      EXPECT_EQ(inst->operand(0)->shape().element_type(), S32);
      EXPECT_FALSE(Cast<HloSortInstruction>(inst)->is_stable());
    }
  }
  EXPECT_EQ(sort_count, 1);
}

TEST_F(TopkRewriterTest, TopKIsNotIncorrectlyCSEd) {
  const std::string hlo_string = R"(
HloModule topk

c2 {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT cmp = pred[] compare(p0, p1), direction=GT, order=TOTAL
}

c4 {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT cmp = pred[] compare(p0, p1), direction=GT, order=TOTAL
}

ENTRY TopK {
  p = f32[10,50] parameter(0)
  cc1 = (f32[10,5], s32[10,5]) custom-call(p), custom_call_target="TopK", called_computations={c2}
  gte1 = f32[10,5] get-tuple-element(cc1), index=0
  gte2 = s32[10,5] get-tuple-element(cc1), index=1
  cc2 = (f32[10,5], s32[10,5]) custom-call(p), custom_call_target="TopK", called_computations={c4}
  gte3 = f32[10,5] get-tuple-element(cc2), index=0
  gte4 = s32[10,5] get-tuple-element(cc2), index=1
  gte44 = f32[10,5] convert(gte4)
  ROOT result = f32[10,5] add(gte1, gte44)
}

)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool cse_changed,
                       HloCSE(/*is_layout_sensitive=*/false).Run(module.get()));
  EXPECT_FALSE(cse_changed);
  ASSERT_OK_AND_ASSIGN(bool dce_changed, HloDCE().Run(module.get()));
  EXPECT_TRUE(dce_changed);
  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
}

TEST_F(TopkRewriterTest, TopKDecompositionUnstable) {
  const std::string hlo_string = R"(
HloModule topk

ENTRY TopK {
  x = f32[8,2048]{0,1} parameter(0)
  ROOT topk = (f32[8,24]{0,1}, s32[8,24]{0,1}) topk(x), k=24, largest=true, is_stable=false
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());

  auto sort_matcher =
      m::Sort(m::Parameter(0), m::Iota()).WithPredicate(IsUnstableSort);

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Slice(m::GetTupleElement(sort_matcher, 0)),
                          m::Slice(m::GetTupleElement(sort_matcher, 1)))));
}

TEST_F(TopkRewriterTest, TopKCustomCallDecompositionUnstable) {
  const std::string hlo_string = R"(
HloModule module
)" + getCompareComparator() + R"(
ENTRY cluster {
  %arg = f32[8,2048] parameter(0)
  ROOT %cc = (f32[8,24], s32[8,24]) custom-call(%arg), custom_call_target="TopK", called_computations={%compare}, backend_config="{is_stable = false}"
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  ASSERT_OK_AND_ASSIGN(bool decomposer_changed,
                       TopkDecomposer().Run(module.get()));
  EXPECT_TRUE(decomposer_changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(TupleSimplifier().Run(module.get()).status());

  auto sort_matcher =
      m::Sort(m::Parameter(0), m::Iota()).WithPredicate(IsUnstableSort);

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Slice(m::GetTupleElement(sort_matcher, 0)),
                          m::Slice(m::GetTupleElement(sort_matcher, 1)))));
}

TEST_F(TopkRewriterTest, TopKCustomCallUnstableConfig) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,2048] parameter(0)
  %iota.4 = s32[8,2048] iota(), iota_dimension=1
  %sort.27 = (f32[8,2048], s32[8,2048]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=false, to_apply=%compare
  %get-tuple-element.28 = f32[8,2048] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,24] slice(%get-tuple-element.28), slice={[0:8], [0:24]}
  %get-tuple-element.30 = s32[8,2048] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,24] slice(%get-tuple-element.30), slice={[0:8], [0:24]}
  ROOT %tuple.32 = (f32[8,24], s32[8,24]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);

  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);

  EXPECT_EQ(cc->custom_call_target(), "TopK");
  EXPECT_EQ(cc->raw_backend_config_string(),
            "{is_stable = false, order = \"TOTAL\"}");
}

TEST_F(TopkRewriterTest, TopKCustomCallPartialOrderConfig) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %Arg_0.100 = f32[] parameter(0)
  %Arg_1.101 = f32[] parameter(1)
  %Arg_2.102 = s32[] parameter(2)
  %Arg_3.103 = s32[] parameter(3)
  ROOT %compare.56364 = pred[] compare(f32[] %Arg_0.100, f32[] %Arg_1.101), direction=GT, order=PARTIAL
}
ENTRY cluster {
  %arg_tuple.1 = f32[8,2048] parameter(0)
  %iota.4 = s32[8,2048] iota(), iota_dimension=1
  %sort.27 = (f32[8,2048], s32[8,2048]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,2048] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,24] slice(%get-tuple-element.28), slice={[0:8], [0:24]}
  %get-tuple-element.30 = s32[8,2048] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,24] slice(%get-tuple-element.30), slice={[0:8], [0:24]}
  ROOT %tuple.32 = (f32[8,24], s32[8,24]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);

  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);

  EXPECT_EQ(cc->custom_call_target(), "TopK");
  EXPECT_EQ(cc->raw_backend_config_string(),
            "{is_stable = true, order = \"PARTIAL\"}");
}

TEST_F(TopkRewriterTest, RewriteNonZeroStartSlice) {
  const std::string hlo_string = R"(
HloModule module
)" + getComparator() + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[8,1234567] iota(), iota_dimension=1
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,1] slice(%get-tuple-element.28), slice={[0:8], [4:5]}
  %get-tuple-element.30 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,1] slice(%get-tuple-element.30), slice={[0:8], [4:5]}
  ROOT %tuple.32 = (f32[8,1], s32[8,1]) tuple(%slice.29, %slice.31)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  const HloInstruction* cc = module->entry_computation()
                                 ->root_instruction()
                                 ->operand(0)
                                 ->operand(0)
                                 ->operand(0);
  EXPECT_EQ(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, NoRewriteStridedNonZeroStartSlice) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT
}
ENTRY cluster {
  %arg.1 = f32[8,1234567] parameter(0)
  %sort.2 = f32[8,1234567] sort(%arg.1), dimensions={1}, is_stable=true, to_apply=%compare
  ROOT %slice.3 = f32[8,4] slice(%sort.2), slice={[0:8:1], [2:10:2]}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(TopkRewriterTest, NoRewriteWeakOrder) {
  const std::string weak_compare_comparator = R"(
%compare {
  %Arg_0.100 = f32[] parameter(0)
  %Arg_1.101 = f32[] parameter(1)
  %Arg_2.102 = s32[] parameter(2)
  %Arg_3.103 = s32[] parameter(3)
  ROOT %compare.56364 = pred[] compare(f32[] %Arg_0.100, f32[] %Arg_1.101), direction=GT, order=WEAK
})";
  const std::string weak_stable_comparator = R"(
%compare {
  %p.1.lhs.40628 = s32[] parameter(2)
  %p.1.rhs.40629 = s32[] parameter(3)
  %constant.40630 = pred[] constant(true)
  %broadcast.40631 = pred[] broadcast(pred[] %constant.40630), dimensions={}
  %p.0.lhs.40626 = f32[] parameter(0)
  %p.0.rhs.40627 = f32[] parameter(1)
  %compare.40632 = pred[] compare(f32[] %p.0.lhs.40626, f32[] %p.0.rhs.40627), direction=GT, order=WEAK
  ROOT %select.40633 = pred[] select(pred[] %broadcast.40631, pred[] %compare.40632, pred[] %broadcast.40631)
})";
  for (const std::string& comparator :
       {weak_compare_comparator, weak_stable_comparator}) {
    const std::string hlo_string = R"(
HloModule module
)" + comparator + R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,1234567] parameter(0)
  %iota.4 = s32[8,1234567] iota(), iota_dimension=1
  %sort.27 = (f32[8,1234567], s32[8,1234567]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[8,1234567] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
  %get-tuple-element.30 = s32[8,1234567] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,5] slice(%get-tuple-element.30), slice={[0:8], [0:5]}
  ROOT %tuple.32 = (f32[8,5], s32[8,5]) tuple(%slice.29, %slice.31)
})";
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    EXPECT_FALSE(changed);
  }
}

TEST_F(TopkRewriterTest, RewriteWithBatchedBroadcastIota) {
  const std::string hlo_string = absl::StrCat(R"(
HloModule module
)",
                                              getComparator(), R"(
ENTRY cluster {
  %arg_tuple.1 = f32[4,8,256] parameter(0)
  %iota.1 = s32[8,256] iota(), iota_dimension=1
  %bcast.4 = s32[4,8,256] broadcast(%iota.1), dimensions={1,2}
  %sort.27 = (f32[4,8,256], s32[4,8,256]) sort(%arg_tuple.1, %bcast.4),
    dimensions={2}, is_stable=true, to_apply=%compare
  %get-tuple-element.28 = f32[4,8,256] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[4,8,5] slice(%get-tuple-element.28), slice={[0:4], [0:8], [0:5]}
  %get-tuple-element.30 = s32[4,8,256] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[4,8,5] slice(%get-tuple-element.30), slice={[0:4], [0:8], [0:5]}
  ROOT %tuple.32 = (f32[4,8,5], s32[4,8,5]) tuple(%slice.29, %slice.31)
})");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  const HloInstruction* cc = nullptr;
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(&cc, m::Reshape(m::Parameter(0))), 0)),
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(m::Reshape(m::Parameter(0))), 1)))));
  ASSERT_NE(cc, nullptr);
  EXPECT_THAT(cc->custom_call_target(), "TopK");
}

TEST_F(TopkRewriterTest, NoRewriteWrongIotaDimension) {
  const std::string hlo_string = absl::StrCat(R"(
HloModule module
)",
                                              getComparator(), R"(
ENTRY cluster {
  %arg_tuple.1 = f32[8,256] parameter(0)
  %iota.4 = s32[8,256] iota(), iota_dimension=0
  %sort.27 = (f32[8,256], s32[8,256]) sort(%arg_tuple.1, %iota.4),
    dimensions={1}, is_stable=false, to_apply=%compare
  %get-tuple-element.28 = f32[8,256] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[8,5] slice(%get-tuple-element.28), slice={[0:8], [0:5]}
  %get-tuple-element.30 = s32[8,256] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[8,5] slice(%get-tuple-element.30), slice={[0:8], [0:5]}
  ROOT %tuple.32 = (f32[8,5], s32[8,5]) tuple(%slice.29, %slice.31)
})");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(TopkRewriterTest, NoRewriteWrongBroadcastIotaDimension) {
  const std::string hlo_1d_bcast = absl::StrCat(R"(
HloModule module
)",
                                                getComparator(), R"(
ENTRY cluster {
  %arg_tuple.1 = f32[256,256] parameter(0)
  %iota.1 = s32[256] iota(), iota_dimension=0
  %bcast.4 = s32[256,256] broadcast(%iota.1), dimensions={0}
  %sort.27 = (f32[256,256], s32[256,256]) sort(%arg_tuple.1, %bcast.4),
    dimensions={1}, is_stable=false, to_apply=%compare
  %get-tuple-element.28 = f32[256,256] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[256,5] slice(%get-tuple-element.28), slice={[0:256], [0:5]}
  %get-tuple-element.30 = s32[256,256] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[256,5] slice(%get-tuple-element.30), slice={[0:256], [0:5]}
  ROOT %tuple.32 = (f32[256,5], s32[256,5]) tuple(%slice.29, %slice.31)
})");
  const std::string hlo_2d_bcast = absl::StrCat(R"(
HloModule module
)",
                                                getComparator(), R"(
ENTRY cluster {
  %arg_tuple.1 = f32[4,8,256] parameter(0)
  %iota.1 = s32[8,256] iota(), iota_dimension=0
  %bcast.4 = s32[4,8,256] broadcast(%iota.1), dimensions={1,2}
  %sort.27 = (f32[4,8,256], s32[4,8,256]) sort(%arg_tuple.1, %bcast.4),
    dimensions={2}, is_stable=false, to_apply=%compare
  %get-tuple-element.28 = f32[4,8,256] get-tuple-element(%sort.27), index=0
  %slice.29 = f32[4,8,5] slice(%get-tuple-element.28), slice={[0:4], [0:8], [0:5]}
  %get-tuple-element.30 = s32[4,8,256] get-tuple-element(%sort.27), index=1
  %slice.31 = s32[4,8,5] slice(%get-tuple-element.30), slice={[0:4], [0:8], [0:5]}
  ROOT %tuple.32 = (f32[4,8,5], s32[4,8,5]) tuple(%slice.29, %slice.31)
})");
  for (const std::string& hlo_string : {hlo_1d_bcast, hlo_2d_bcast}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_string));
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    EXPECT_FALSE(changed);
  }
}

TEST_F(TopkRewriterTest, RewriteStableSortExpandedComparator) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %p.0.lhs = f32[] parameter(0)
  %p.0.rhs = f32[] parameter(1)
  %p.1.lhs = s32[] parameter(2)
  %p.1.rhs = s32[] parameter(3)
  %gt.01 = pred[] compare(%p.0.lhs, %p.0.rhs), direction=GT, order=TOTAL
  %gt.10 = pred[] compare(%p.0.rhs, %p.0.lhs), direction=GT, order=TOTAL
  %same = pred[] compare(%gt.01, %gt.10), direction=EQ
  %tie_breaker = pred[] compare(%p.1.lhs, %p.1.rhs), direction=LT
  ROOT %select = pred[] select(%same, %tie_breaker, %gt.01)
}
ENTRY cluster {
  %arg = f32[3,8,1024] parameter(0)
  %iota = s32[3,8,1024] iota(), iota_dimension=2
  %sort = (f32[3,8,1024], s32[3,8,1024]) sort(%arg, %iota),
    dimensions={2}, is_stable=false, to_apply=%compare
  %gte.0 = f32[3,8,1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[3,8,5] slice(%gte.0), slice={[0:3], [0:8], [0:5]}
  %gte.1 = s32[3,8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[3,8,5] slice(%gte.1), slice={[0:3], [0:8], [0:5]}
  ROOT %tuple = (f32[3,8,5], s32[3,8,5]) tuple(%slice.0, %slice.1)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  const HloInstruction* cc = nullptr;
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(&cc, m::Reshape(m::Parameter(0))), 0)),
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(m::Reshape(m::Parameter(0))), 1)))));
  ASSERT_NE(cc, nullptr);
  EXPECT_EQ(cc->custom_call_target(), "TopK");
  EXPECT_EQ(cc->raw_backend_config_string(),
            "{is_stable = true, order = \"TOTAL\"}");
}

TEST_F(TopkRewriterTest, NoRewriteInvalidStableSortExpandedComparator) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %p.0.lhs = f32[] parameter(0)
  %p.0.rhs = f32[] parameter(1)
  %p.1.lhs = s32[] parameter(2)
  %p.1.rhs = s32[] parameter(3)
  %gt.01 = pred[] compare(%p.0.lhs, %p.0.rhs), direction=GT, order=TOTAL
  %false_const = pred[] constant(false)
  %not_gt = pred[] compare(%gt.01, %false_const), direction=EQ
  %tie_breaker = pred[] compare(%p.1.lhs, %p.1.rhs), direction=LT
  ROOT %select = pred[] select(%not_gt, %tie_breaker, %gt.01)
}
ENTRY cluster {
  %arg = f32[3,8,1024] parameter(0)
  %iota = s32[3,8,1024] iota(), iota_dimension=2
  %sort = (f32[3,8,1024], s32[3,8,1024]) sort(%arg, %iota),
    dimensions={2}, is_stable=false, to_apply=%compare
  %gte.0 = f32[3,8,1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[3,8,5] slice(%gte.0), slice={[0:3], [0:8], [0:5]}
  %gte.1 = s32[3,8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[3,8,5] slice(%gte.1), slice={[0:3], [0:8], [0:5]}
  ROOT %tuple = (f32[3,8,5], s32[3,8,5]) tuple(%slice.0, %slice.1)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(TopkRewriterTest, Rewrite3DShardedSortClearsIncompatibleSharding) {
  const std::string hlo_string = absl::StrCat(R"(
HloModule module
)",
                                              getComparator(), R"(
ENTRY cluster {
  %arg = f32[4,8,1024] parameter(0), sharding={devices=[2,1,1]0,1}
  %iota = s32[4,8,1024] iota(), iota_dimension=2, sharding={devices=[2,1,1]0,1}
  %sort = (f32[4,8,1024], s32[4,8,1024]) sort(%arg, %iota),
    dimensions={2}, is_stable=true, to_apply=%compare,
    sharding={{devices=[2,1,1]0,1}, {devices=[2,1,1]0,1}}
  %gte.0 = f32[4,8,1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[4,8,5] slice(%gte.0), slice={[0:4], [0:8], [0:5]}
  %gte.1 = s32[4,8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[4,8,5] slice(%gte.1), slice={[0:4], [0:8], [0:5]}
  ROOT %tuple = (f32[4,8,5], s32[4,8,5]) tuple(%slice.0, %slice.1)
})");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloInstruction* cc = nullptr;
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(&cc, m::Reshape(m::Parameter(0))), 0)),
                  m::Reshape(m::GetTupleElement(
                      m::CustomCall(m::Reshape(m::Parameter(0))), 1)))));
  ASSERT_NE(cc, nullptr);
  EXPECT_FALSE(cc->has_sharding());
}

TEST_F(TopkRewriterTest, Rewrite2DSortDim0TiledShardingClearsSharding) {
  const std::string hlo_string = absl::StrCat(R"(
HloModule module_2d_tiled
)",
                                              getComparator(), R"(
ENTRY cluster {
  %arg = f32[1024,8] parameter(0), sharding={devices=[1,2]0,1}
  %iota = s32[1024,8] iota(), iota_dimension=0, sharding={devices=[1,2]0,1}
  %sort = (f32[1024,8], s32[1024,8]) sort(%arg, %iota),
    dimensions={0}, is_stable=true, to_apply=%compare,
    sharding={{devices=[1,2]0,1}, {devices=[1,2]0,1}}
  %gte.0 = f32[1024,8] get-tuple-element(%sort), index=0
  %slice.0 = f32[5,8] slice(%gte.0), slice={[0:5], [0:8]}
  %gte.1 = s32[1024,8] get-tuple-element(%sort), index=1
  %slice.1 = s32[5,8] slice(%gte.1), slice={[0:5], [0:8]}
  ROOT %tuple = (f32[5,8], s32[5,8]) tuple(%slice.0, %slice.1)
})");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  EXPECT_TRUE(changed);
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloInstruction* cc = nullptr;
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Transpose(m::GetTupleElement(
                      m::CustomCall(&cc, m::Transpose(m::Parameter(0))), 0)),
                  m::Transpose(m::GetTupleElement(
                      m::CustomCall(m::Transpose(m::Parameter(0))), 1)))));
  ASSERT_NE(cc, nullptr);
  EXPECT_FALSE(cc->has_sharding());
}

TEST_F(TopkRewriterTest, Rewrite1DShardedSortPreservesSharding) {
  // 1D sorts (has_batch == false, sort_dim == 0) do not reshape or transpose,
  // so valid 1D tiled shardings are preserved on topk (for 2-operand sort) and
  // value_gte (for 1-operand sort).
  const std::string hlo_1d_sharded = absl::StrCat(R"(
HloModule module_1d
)",
                                                  getComparator(), R"(
ENTRY cluster {
  %arg = f32[1024] parameter(0), sharding={devices=[2]0,1}
  %iota = s32[1024] iota(), iota_dimension=0, sharding={devices=[2]0,1}
  %sort = (f32[1024], s32[1024]) sort(%arg, %iota),
    dimensions={0}, is_stable=true, to_apply=%compare,
    sharding={{devices=[2]0,1}, {devices=[2]0,1}}
  %gte.0 = f32[1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[5] slice(%gte.0), slice={[0:5]}
  %gte.1 = s32[1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[5] slice(%gte.1), slice={[0:5]}
  ROOT %tuple = (f32[5], s32[5]) tuple(%slice.0, %slice.1)
})");
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_1d,
                       ParseAndReturnVerifiedModule(hlo_1d_sharded));
  ASSERT_OK_AND_ASSIGN(bool changed_1d, rewriter.Run(module_1d.get()));
  ASSERT_OK(HloDCE().Run(module_1d.get()).status());
  EXPECT_TRUE(changed_1d);
  ASSERT_OK(verifier().Run(module_1d.get()).status());
  const HloInstruction* cc_1d = nullptr;
  EXPECT_THAT(module_1d->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::GetTupleElement(m::CustomCall(&cc_1d, m::Parameter(0)), 0),
                  m::GetTupleElement(m::CustomCall(m::Parameter(0)), 1))));
  ASSERT_NE(cc_1d, nullptr);
  EXPECT_TRUE(cc_1d->has_sharding());
}

TEST_F(TopkRewriterTest, Rewrite2DSortDim0ManualShardingPreservesSharding) {
  // Manual sharding on a 2D sort_dim == 0 sort is preserved on topk, whereas
  // tiled sharding is cleared because topk transposes the dimensions.
  const std::string hlo_2d_manual = absl::StrCat(R"(
HloModule module_manual
)",
                                                 getComparator(), R"(
ENTRY cluster {
  %arg = f32[1024,8] parameter(0), sharding={manual}
  %iota = s32[1024,8] iota(), iota_dimension=0, sharding={manual}
  %sort = (f32[1024,8], s32[1024,8]) sort(%arg, %iota),
    dimensions={0}, is_stable=true, to_apply=%compare,
    sharding={{manual}, {manual}}
  %gte.0 = f32[1024,8] get-tuple-element(%sort), index=0
  %slice.0 = f32[5,8] slice(%gte.0), slice={[0:5], [0:8]}
  %gte.1 = s32[1024,8] get-tuple-element(%sort), index=1
  %slice.1 = s32[5,8] slice(%gte.1), slice={[0:5], [0:8]}
  ROOT %tuple = (f32[5,8], s32[5,8]) tuple(%slice.0, %slice.1)
})");
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_manual,
                       ParseAndReturnVerifiedModule(hlo_2d_manual));
  ASSERT_OK_AND_ASSIGN(bool changed_manual, rewriter.Run(module_manual.get()));
  ASSERT_OK(HloDCE().Run(module_manual.get()).status());
  EXPECT_TRUE(changed_manual);
  ASSERT_OK(verifier().Run(module_manual.get()).status());
  const HloInstruction* cc_manual = nullptr;
  EXPECT_THAT(
      module_manual->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(
          m::Transpose(m::GetTupleElement(
              m::CustomCall(&cc_manual, m::Transpose(m::Parameter(0))), 0)),
          m::Transpose(m::GetTupleElement(
              m::CustomCall(m::Transpose(m::Parameter(0))), 1)))));
  ASSERT_NE(cc_manual, nullptr);
  ASSERT_TRUE(cc_manual->has_sharding());
  EXPECT_TRUE(cc_manual->sharding().IsManual());
}

TEST_F(TopkRewriterTest,
       Rewrite3DShardedSort1OperandClearsIncompatibleSharding) {
  for (absl::string_view hlo_body : {
           R"(
ENTRY cluster {
  %arg = f32[4,8,1024] parameter(0), sharding={devices=[2,1,1]0,1}
  %sort = f32[4,8,1024] sort(%arg),
    dimensions={2}, is_stable=true, to_apply=%compare,
    sharding={devices=[2,1,1]0,1}
  ROOT %slice = f32[4,8,5] slice(%sort), slice={[0:4], [0:8], [0:5]}
})",
           R"(
ENTRY cluster {
  %arg = f32[1024,4,8] parameter(0), sharding={devices=[1,2,1]0,1}
  %sort = f32[1024,4,8] sort(%arg),
    dimensions={0}, is_stable=true, to_apply=%compare,
    sharding={devices=[1,2,1]0,1}
  ROOT %slice = f32[5,4,8] slice(%sort), slice={[0:5], [0:4], [0:8]}
})",
           R"(
ENTRY cluster {
  %arg = f32[1024,8] parameter(0), sharding={devices=[1,2]0,1}
  %sort = f32[1024,8] sort(%arg),
    dimensions={0}, is_stable=true, to_apply=%compare,
    sharding={devices=[1,2]0,1}
  ROOT %slice = f32[5,8] slice(%sort), slice={[0:5], [0:8]}
})",
       }) {
    const std::string hlo_string =
        absl::StrCat("HloModule module\n", getComparatorNoIota(), hlo_body);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_string));
    TopkRewriter rewriter(
        [](const HloSortInstruction*, int64_t) { return true; });
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_OK(HloDCE().Run(module.get()).status());
    EXPECT_TRUE(changed);
    ASSERT_OK(verifier().Run(module.get()).status());
    for (const HloInstruction* inst :
         module->entry_computation()->instructions()) {
      if (inst->opcode() != HloOpcode::kParameter) {
        EXPECT_FALSE(inst->has_sharding()) << inst->ToString();
      }
    }
  }
}

TEST_F(TopkRewriterTest, RewriteBroadcastScalarXorComparator) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %p.1.lhs = s32[] parameter(2)
  %p.1.rhs = s32[] parameter(3)
  %p.0.lhs = bf16[] parameter(0)
  %lhs_s16 = s16[] bitcast-convert(bf16[] %p.0.lhs)
  %zero = s16[] constant(0)
  %zero_bcast = s16[] broadcast(s16[] %zero), dimensions={}
  %max = s16[] constant(32767)
  %max_bcast = s16[] broadcast(s16[] %max), dimensions={}
  %lhs_neg = pred[] compare(s16[] %lhs_s16, s16[] %zero_bcast), direction=LT
  %lhs_flip = s16[] xor(s16[] %max_bcast, s16[] %lhs_s16)
  %lhs_key = s16[] select(pred[] %lhs_neg, s16[] %lhs_flip, s16[] %lhs_s16)
  %p.0.rhs = bf16[] parameter(1)
  %rhs_s16 = s16[] bitcast-convert(bf16[] %p.0.rhs)
  %rhs_neg = pred[] compare(s16[] %rhs_s16, s16[] %zero_bcast), direction=LT
  %rhs_flip = s16[] xor(s16[] %max_bcast, s16[] %rhs_s16)
  %rhs_key = s16[] select(pred[] %rhs_neg, s16[] %rhs_flip, s16[] %rhs_s16)
  ROOT %cmp = pred[] compare(s16[] %lhs_key, s16[] %rhs_key), direction=GT
}
ENTRY cluster {
  %arg = bf16[3,8,1024] parameter(0)
  %iota = s32[3,8,1024] iota(), iota_dimension=2
  %sort = (bf16[3,8,1024], s32[3,8,1024]) sort(%arg, %iota),
    dimensions={2}, is_stable=true, to_apply=%compare
  %gte.0 = bf16[3,8,1024] get-tuple-element(%sort), index=0
  %slice.0 = bf16[3,8,5] slice(%gte.0), slice={[0:3], [0:8], [0:5]}
  %gte.1 = s32[3,8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[3,8,5] slice(%gte.1), slice={[0:3], [0:8], [0:5]}
  ROOT %tuple = (bf16[3,8,5], s32[3,8,5]) tuple(%slice.0, %slice.1)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_TRUE(changed);
}

TEST_F(TopkRewriterTest, NoRewriteFalseSelectDefaultComparator) {
  const std::string hlo_string = R"(
HloModule module
%compare {
  %p.1.lhs = s32[] parameter(2)
  %p.1.rhs = s32[] parameter(3)
  %c_false = pred[] constant(false)
  %bcast_false = pred[] broadcast(pred[] %c_false), dimensions={}
  %p.0.lhs = f32[] parameter(0)
  %p.0.rhs = f32[] parameter(1)
  %cmp = pred[] compare(f32[] %p.0.lhs, f32[] %p.0.rhs), direction=GT, order=TOTAL
  ROOT %sel = pred[] select(pred[] %bcast_false, pred[] %cmp, pred[] %bcast_false)
}
ENTRY cluster {
  %arg = f32[3,8,1024] parameter(0)
  %iota = s32[3,8,1024] iota(), iota_dimension=2
  %sort = (f32[3,8,1024], s32[3,8,1024]) sort(%arg, %iota),
    dimensions={2}, is_stable=true, to_apply=%compare
  %gte.0 = f32[3,8,1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[3,8,5] slice(%gte.0), slice={[0:3], [0:8], [0:5]}
  %gte.1 = s32[3,8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[3,8,5] slice(%gte.1), slice={[0:3], [0:8], [0:5]}
  ROOT %tuple = (f32[3,8,5], s32[3,8,5]) tuple(%slice.0, %slice.1)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
}

struct Bf16TopKCustomCallSpec {
  std::string input_shape = "bf16[8,1024]";
  std::string values_shape = "bf16[8,16]";
  std::string indices_shape = "s32[8,16]";
  std::string direction = "GT";
  std::string comparator_order = "TOTAL";
  bool comparator_has_index_params = true;
  std::optional<std::string> backend_config =
      R"({is_stable = true, order = "TOTAL"})";
  bool value_only_user = false;
};

std::string BuildBf16TopKCustomCallHlo(
    const Bf16TopKCustomCallSpec& spec = {}) {
  std::string comparator = absl::StrCat(
      "%compare {\n"
      "  %p0 = bf16[] parameter(0)\n"
      "  %p1 = bf16[] parameter(1)\n",
      spec.comparator_has_index_params ? "  %p2 = s32[] parameter(2)\n"
                                         "  %p3 = s32[] parameter(3)\n"
                                       : "",
      "  ROOT %cmp = pred[] compare(%p0, %p1), direction=", spec.direction,
      ", order=", spec.comparator_order, "\n}\n");
  std::string backend_config_attr;
  if (spec.backend_config.has_value()) {
    std::string escaped;
    escaped.reserve(spec.backend_config->size());
    for (char c : *spec.backend_config) {
      if (c == '"' || c == '\\') {
        escaped.push_back('\\');
      }
      escaped.push_back(c);
    }
    backend_config_attr =
        absl::StrCat(",\n    backend_config=\"", escaped, "\"");
  }
  if (spec.value_only_user) {
    return absl::StrCat(
        "HloModule m\n", comparator,
        "ENTRY cluster {\n"
        "  %arg = ",
        spec.input_shape,
        " parameter(0)\n"
        "  %cc = (",
        spec.values_shape, ", ", spec.indices_shape,
        ") custom-call(%arg),\n"
        "    custom_call_target=\"TopK\", called_computations={%compare}",
        backend_config_attr,
        "\n"
        "  ROOT %values = ",
        spec.values_shape,
        " get-tuple-element(%cc), index=0\n"
        "}\n");
  }
  return absl::StrCat(
      "HloModule m\n", comparator,
      "ENTRY cluster {\n"
      "  %arg = ",
      spec.input_shape,
      " parameter(0)\n"
      "  ROOT %cc = (",
      spec.values_shape, ", ", spec.indices_shape,
      ") custom-call(%arg),\n"
      "    custom_call_target=\"TopK\", called_computations={%compare}",
      backend_config_attr,
      "\n"
      "}\n");
}

struct Bf16TopKCustomCallTestCase {
  std::string name;
  Bf16TopKCustomCallSpec spec;
};

std::string Bf16TopKCustomCallTestName(
    const ::testing::TestParamInfo<Bf16TopKCustomCallTestCase>& info) {
  return info.param.name;
}

class TopKCustomCallPackedBf16Test
    : public TopkRewriterTest,
      public ::testing::WithParamInterface<Bf16TopKCustomCallTestCase> {};

TEST_P(TopKCustomCallPackedBf16Test, DecomposesToPackedS32Sort) {
  DecomposeAndExpectSingleSort(BuildBf16TopKCustomCallHlo(GetParam().spec),
                               {S32}, /*expected_is_stable=*/false);
}

INSTANTIATE_TEST_SUITE_P(TopKCustomCallPackedBf16, TopKCustomCallPackedBf16Test,
                         ::testing::Values(
                             Bf16TopKCustomCallTestCase{
                                 .name = "Basic2dTotal",
                                 .spec = {
                                     .input_shape = "bf16[10,16]{0,1}",
                                     .values_shape = "bf16[10,4]{0,1}",
                                     .indices_shape = "s32[10,4]{0,1}",
                                 },
                             },
                             Bf16TopKCustomCallTestCase{
                                 .name = "BoundaryN65535",
                                 .spec = {
                                     .input_shape = "bf16[1,65535]",
                                     .values_shape = "bf16[1,4]",
                                     .indices_shape = "s32[1,4]",
                                 },
                             },
                             Bf16TopKCustomCallTestCase{
                                 .name = "ValueOnlyFourParamComparator",
                                 .spec = {.value_only_user = true},
                             }),
                         Bf16TopKCustomCallTestName);

class TopKCustomCallPackedBf16FallbackTest
    : public TopkRewriterTest,
      public ::testing::WithParamInterface<Bf16TopKCustomCallTestCase> {};

TEST_P(TopKCustomCallPackedBf16FallbackTest, FallsBackToTwoOperandSort) {
  DecomposeAndExpectSingleSort(BuildBf16TopKCustomCallHlo(GetParam().spec),
                               {BF16, S32});
}

INSTANTIATE_TEST_SUITE_P(
    TopKCustomCallPackedBf16Fallback, TopKCustomCallPackedBf16FallbackTest,
    ::testing::Values(
        Bf16TopKCustomCallTestCase{
            .name = "N65536",
            .spec = {
                .input_shape = "bf16[1,65536]",
                .values_shape = "bf16[1,4]",
                .indices_shape = "s32[1,4]",
            },
        },
        Bf16TopKCustomCallTestCase{
            .name = "PartialBackendConfigTotalComparator",
            .spec = {
                .backend_config = R"({is_stable = true, order = "PARTIAL"})",
            },
        },
        Bf16TopKCustomCallTestCase{
            .name = "PartialComparatorOmittedBackendConfig",
            .spec = {
                .comparator_order = "PARTIAL",
                .backend_config = std::nullopt,
            },
        },
        Bf16TopKCustomCallTestCase{
            .name = "AscendingComparator",
            .spec = {.direction = "LT"},
        }),
    Bf16TopKCustomCallTestName);

TEST_F(TopkRewriterTest, TopKCustomCallDecompositionValueOnlyTwoParamFallback) {
  DecomposeAndExpectSingleSort(BuildBf16TopKCustomCallHlo({
                                   .comparator_has_index_params = false,
                                   .value_only_user = true,
                               }),
                               {BF16}, /*expected_is_stable=*/true);
}

TEST_F(TopkRewriterTest, TopKCustomCallDecompositionPackedBf16Equivalent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(BuildBf16TopKCustomCallHlo({
                           .input_shape = "bf16[4,256]",
                           .values_shape = "bf16[4,16]",
                           .indices_shape = "s32[4,16]",
                       })));
  auto reference_fallback = [&](HloModule* m) {
    DecomposeAndExpectSingleSort(
        m, TopkDecomposer::Options{.enable_packed_bf16_sort = false},
        {BF16, S32}, /*expected_is_stable=*/true);
  };
  auto test_packed = [&](HloModule* m) {
    DecomposeAndExpectSingleSort(m, TopkDecomposer::Options{}, {S32},
                                 /*expected_is_stable=*/false);
  };
  EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(module), std::nullopt,
                                       reference_fallback, test_packed));
}

TEST_F(TopkRewriterTest, TopKDecompositionEnablePackedBf16Sort) {
  constexpr absl::string_view kHloString = R"(
HloModule topk
ENTRY TopK {
  x = bf16[10,16]{1,0} parameter(0)
  ROOT topk = (bf16[10,4]{1,0}, s32[10,4]{1,0}) topk(x), k=4, largest=true, is_stable=true
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));

  // Step 1: With enable_packed_bf16_sort=false, hlo.topk lowers to a
  // 2-operand sort(bf16, s32) + slice.
  ASSERT_NO_FATAL_FAILURE(DecomposeAndExpectSingleSort(
      module.get(),
      TopkDecomposer::Options{
          .should_decompose = HloPredicateIsOp<HloOpcode::kTopK>,
          .enable_packed_bf16_sort = false,
      },
      {BF16, S32}, /*expected_is_stable=*/true));

  // Step 2: TopkRewriter matches the 2-operand sort + slice and emits "TopK".
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool rewritten, rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloInstruction* cc =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_EQ(cc->custom_call_target(), "TopK");
  EXPECT_EQ(cc->raw_backend_config_string(),
            R"({is_stable = true, order = "TOTAL"})");

  // Step 3: With enable_packed_bf16_sort=false, the "TopK" custom call falls
  // back to 2-operand sort(bf16, s32), whereas default TopkDecomposer lowers
  // it to packed 1-operand unstable sort(s32).
  std::unique_ptr<HloModule> disabled_custom_call_module = module->Clone();
  DecomposeAndExpectSingleSort(
      disabled_custom_call_module.get(),
      TopkDecomposer::Options{.enable_packed_bf16_sort = false}, {BF16, S32},
      /*expected_is_stable=*/true);
  DecomposeAndExpectSingleSort(module.get(), TopkDecomposer::Options{}, {S32},
                               /*expected_is_stable=*/false);
}

TEST_F(TopkRewriterTest, TopkDecomposerFactoryEnablePackedBf16Sort) {
  constexpr absl::string_view kCombinedHlo = R"(
HloModule topk
%compare {
  %p0 = bf16[] parameter(0)
  %p1 = bf16[] parameter(1)
  %p2 = s32[] parameter(2)
  %p3 = s32[] parameter(3)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY TopK {
  %x = bf16[10,16]{1,0} parameter(0)
  %topk = (bf16[10,4]{1,0}, s32[10,4]{1,0}) topk(%x), k=4, largest=true
  %cc = (bf16[10,4]{1,0}, s32[10,4]{1,0}) custom-call(%x),
    custom_call_target="TopK", called_computations={%compare},
    backend_config="{is_stable = true, order = \"TOTAL\"}"
  ROOT %out = ((bf16[10,4]{1,0}, s32[10,4]{1,0}),
               (bf16[10,4]{1,0}, s32[10,4]{1,0})) tuple(%topk, %cc)
})";

  auto run_factory = [](HloModule* module, const HloPassOptions& options) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloPassInterface> pass,
        HloPassRegistry::Global().Create("topk-decomposer", {}, options));
    ASSERT_OK_AND_ASSIGN(bool changed, pass->Run(module));
    EXPECT_TRUE(changed);
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> default_module,
                       ParseAndReturnVerifiedModule(kCombinedHlo));
  std::unique_ptr<HloModule> disabled_module = default_module->Clone();

  // Default options (only_topk_op=false, enable_packed_bf16_sort=true): lowers
  // both topk and the "TopK" custom call to packed 1-operand sort(s32).
  ASSERT_NO_FATAL_FAILURE(run_factory(default_module.get(), {}));
  EXPECT_THAT(FindInstructions(default_module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
  EXPECT_THAT(FindInstructions(default_module.get(), HloOpcode::kSort),
              ::testing::ElementsAre(
                  GmockMatch(m::Sort(m::Op().WithElementType(S32))),
                  GmockMatch(m::Sort(m::Op().WithElementType(S32)))));

  // With only_topk_op=true and enable_packed_bf16_sort=false: lowers topk to
  // 2-operand sort(bf16, s32) and leaves the "TopK" custom call untouched.
  ASSERT_NO_FATAL_FAILURE(run_factory(
      disabled_module.get(),
      {{"only_topk_op", true}, {"enable_packed_bf16_sort", false}}));
  ExpectSingleSort(disabled_module.get(), {BF16, S32});
  EXPECT_THAT(FindInstructions(disabled_module.get(), HloOpcode::kCustomCall),
              ::testing::SizeIs(1));
}

class TopkRewriterDynamicBatchTest
    : public TopkRewriterTest,
      public ::testing::WithParamInterface<absl::string_view> {};

TEST_P(TopkRewriterDynamicBatchTest, TwoOperandSortNotRewritten) {
  const absl::string_view dtype = GetParam();
  const std::string two_operand_hlo = absl::Substitute(
      R"(
HloModule module
%compare {
  %p0 = $0[] parameter(0)
  %p1 = $0[] parameter(1)
  %p2 = s32[] parameter(2)
  %p3 = s32[] parameter(3)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY cluster {
  %arg = $0[<=8,1024] parameter(0)
  %iota = s32[<=8,1024] iota(), iota_dimension=1
  %sort = ($0[<=8,1024], s32[<=8,1024]) sort(%arg, %iota),
    dimensions={1}, is_stable=true, to_apply=%compare
  %vals = $0[<=8,1024] get-tuple-element(%sort), index=0
  %slice0 = $0[<=8,4] slice(%vals), slice={[0:8], [0:4]}
  %idxs = s32[<=8,1024] get-tuple-element(%sort), index=1
  %slice1 = s32[<=8,4] slice(%idxs), slice={[0:8], [0:4]}
  ROOT %tuple = ($0[<=8,4], s32[<=8,4]) tuple(%slice0, %slice1)
})",
      dtype);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(two_operand_hlo));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(FindInstructions(module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
  EXPECT_TRUE(
      module->entry_computation()->root_instruction()->shape().is_dynamic());
}

INSTANTIATE_TEST_SUITE_P(
    TopkRewriterDynamicBatchTests, TopkRewriterDynamicBatchTest,
    ::testing::Values(absl::string_view("f32"), absl::string_view("bf16")),
    [](const auto& info) { return std::string(info.param); });

TEST_F(TopkRewriterTest, DynamicBatchOneOperandSortNotRewritten) {
  constexpr absl::string_view kOneOperandHlo = R"(
HloModule module
%compare {
  %p0 = bf16[] parameter(0)
  %p1 = bf16[] parameter(1)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY cluster {
  %arg = bf16[<=8,1024] parameter(0)
  %sort = bf16[<=8,1024] sort(%arg), dimensions={1}, is_stable=true, to_apply=%compare
  ROOT %slice = bf16[<=8,4] slice(%sort), slice={[0:8], [0:4]}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kOneOperandHlo));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(FindInstructions(module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
  EXPECT_TRUE(
      module->entry_computation()->root_instruction()->shape().is_dynamic());
}

TEST_F(TopkRewriterTest, DynamicSortDimNotRewritten) {
  constexpr absl::string_view kHlo = R"(
HloModule module
%compare {
  %p0 = bf16[] parameter(0)
  %p1 = bf16[] parameter(1)
  %p2 = s32[] parameter(2)
  %p3 = s32[] parameter(3)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY cluster {
  %arg = bf16[8,<=1024] parameter(0)
  %iota = s32[8,<=1024] iota(), iota_dimension=1
  %sort = (bf16[8,<=1024], s32[8,<=1024]) sort(%arg, %iota),
    dimensions={1}, is_stable=true, to_apply=%compare
  %vals = bf16[8,<=1024] get-tuple-element(%sort), index=0
  %slice0 = bf16[8,4] slice(%vals), slice={[0:8], [0:4]}
  %idxs = s32[8,<=1024] get-tuple-element(%sort), index=1
  %slice1 = s32[8,4] slice(%idxs), slice={[0:8], [0:4]}
  ROOT %tuple = (bf16[8,4], s32[8,4]) tuple(%slice0, %slice1)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(FindInstructions(module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
}

std::string WrapOneOperandGtSortHlo(absl::string_view entry_body) {
  return absl::Substitute(
      R"hlo(
HloModule m
%compare {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %cmp = pred[] compare(%lhs, %rhs), direction=GT, order=TOTAL
}
ENTRY main {
$0
})hlo",
      entry_body);
}

TEST_F(TopkRewriterTest, BatchReshapeTwoOperandRewritesValuesAndIndices) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule module
%compare {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = s32[] parameter(2)
  %p3 = s32[] parameter(3)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY cluster {
  %arg = f32[6,256] parameter(0)
  %iota = s32[6,256] iota(), iota_dimension=1
  %sort = (f32[6,256], s32[6,256]) sort(%arg, %iota),
    dimensions={1}, is_stable=true, to_apply=%compare
  %vals = f32[6,256] get-tuple-element(%sort), index=0
  %vals_reshaped = f32[2,3,256] reshape(%vals)
  %vals_slice = f32[2,3,8] slice(%vals_reshaped), slice={[0:2], [0:3], [0:8]}
  %idxs = s32[6,256] get-tuple-element(%sort), index=1
  %idxs_reshaped = s32[2,3,256] reshape(%idxs)
  %idxs_slice = s32[2,3,8] slice(%idxs_reshaped), slice={[0:2], [0:3], [0:8]}
  ROOT %tuple = (f32[2,3,8], s32[2,3,8]) tuple(%vals_slice, %idxs_slice)
})hlo";
  RewriteVerifyAndCompare(kHlo, [](const HloModule* module) {
    const HloInstruction* cc_values = nullptr;
    const HloInstruction* cc_indices = nullptr;
    EXPECT_THAT(module->entry_computation()->root_instruction(),
                GmockMatch(m::Tuple(
                    m::Reshape(m::GetTupleElement(
                        m::CustomCall(&cc_values, m::Parameter(0)), 0)),
                    m::Reshape(m::GetTupleElement(
                        m::CustomCall(&cc_indices, m::Parameter(0)), 1)))));
    EXPECT_NE(cc_values, nullptr);
    if (cc_values != nullptr) {
      EXPECT_EQ(cc_indices, cc_values);
      EXPECT_EQ(cc_values->custom_call_target(), "TopK");
    }
  });
}

struct BatchReshapeRewriteTestCase {
  std::string name;
  std::string entry_body;
};

class TopkRewriterBatchReshapeVariantTest
    : public TopkRewriterTest,
      public ::testing::WithParamInterface<BatchReshapeRewriteTestCase> {};

TEST_P(TopkRewriterBatchReshapeVariantTest, RewritesAndMatchesInterpreter) {
  RewriteVerifyAndCompare(
      WrapOneOperandGtSortHlo(GetParam().entry_body),
      [](const HloModule* module) {
        EXPECT_THAT(FindInstructions(module, HloOpcode::kCustomCall),
                    ::testing::ElementsAre(::testing::Property(
                        &HloInstruction::custom_call_target, "TopK")));
        EXPECT_THAT(FindInstructions(module, HloOpcode::kSort),
                    ::testing::IsEmpty());
      });
}

INSTANTIATE_TEST_SUITE_P(
    TopkRewriterBatchReshapeVariantTests, TopkRewriterBatchReshapeVariantTest,
    ::testing::Values(
        BatchReshapeRewriteTestCase{
            .name = "ExpandBatchRank2To3",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  ROOT %result = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "SortDim0ExpandBatch",
            .entry_body = R"hlo(
  %input = f32[64,6] parameter(0)
  %sorted = f32[64,6] sort(%input), dimensions={0}, is_stable=true, to_apply=%compare
  %regrouped = f32[64,2,3] reshape(%sorted)
  ROOT %result = f32[8,2,3] slice(%regrouped), slice={[0:8], [0:2], [0:3]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "FlattenBatchRank3To2",
            .entry_body = R"hlo(
  %input = f32[2,3,64] parameter(0)
  %sorted = f32[2,3,64] sort(%input), dimensions={2}, is_stable=true, to_apply=%compare
  %regrouped = f32[6,64] reshape(%sorted)
  ROOT %result = f32[6,8] slice(%regrouped), slice={[0:6], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "UnbatchedToBatched1D",
            .entry_body = R"hlo(
  %input = f32[64] parameter(0)
  %sorted = f32[64] sort(%input), dimensions={0}, is_stable=true, to_apply=%compare
  %regrouped = f32[1,64] reshape(%sorted)
  ROOT %result = f32[1,8] slice(%regrouped), slice={[0:1], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "Unbatched1DToTrailingUnitDim",
            .entry_body = R"hlo(
  %input = f32[64] parameter(0)
  %sorted = f32[64] sort(%input), dimensions={0}, is_stable=true, to_apply=%compare
  %regrouped = f32[64,1] reshape(%sorted)
  ROOT %result = f32[8,1] slice(%regrouped), slice={[0:8], [0:1]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "Unbatched1DToSurroundingUnitDims",
            .entry_body = R"hlo(
  %input = f32[64] parameter(0)
  %sorted = f32[64] sort(%input), dimensions={0}, is_stable=true, to_apply=%compare
  %regrouped = f32[1,64,1] reshape(%sorted)
  ROOT %result = f32[1,8,1] slice(%regrouped), slice={[0:1], [0:8], [0:1]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "NonZeroStartSliceAfterReshape",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  ROOT %result = f32[2,3,6] slice(%regrouped), slice={[0:2], [0:3], [2:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "MultipleSlicesFromSingleReshape",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  %slice.0 = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]}
  %slice.1 = f32[2,3,6] slice(%regrouped), slice={[0:2], [0:3], [2:8]}
  ROOT %out = (f32[2,3,8], f32[2,3,6]) tuple(%slice.0, %slice.1))hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "MixedDirectSliceAndBatchReshape",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %direct_slice = f32[6,8] slice(%sorted), slice={[0:6], [0:8]}
  %regrouped = f32[2,3,64] reshape(%sorted)
  %reshaped_slice = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]}
  ROOT %out = (f32[6,8], f32[2,3,8]) tuple(%direct_slice, %reshaped_slice))hlo",
        }),
    [](const ::testing::TestParamInfo<BatchReshapeRewriteTestCase>& info) {
      return info.param.name;
    });

class TopkRewriterBatchReshapeRejectedTest
    : public TopkRewriterTest,
      public ::testing::WithParamInterface<BatchReshapeRewriteTestCase> {};

TEST_P(TopkRewriterBatchReshapeRejectedTest, NotRewritten) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           WrapOneOperandGtSortHlo(GetParam().entry_body)));
  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(FindInstructions(module.get(), HloOpcode::kCustomCall),
              ::testing::IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    TopkRewriterBatchReshapeRejectedTests, TopkRewriterBatchReshapeRejectedTest,
    ::testing::Values(
        BatchReshapeRewriteTestCase{
            .name = "ReshapeSplitsSortDim",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[12,32] reshape(%sorted)
  ROOT %result = f32[12,8] slice(%regrouped), slice={[0:12], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "SortDim0ReshapeMovesSortDim",
            .entry_body = R"hlo(
  %input = f32[64,6] parameter(0)
  %sorted = f32[64,6] sort(%input), dimensions={0}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  ROOT %result = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "ReshapeFoldsUnitSortDimIntoBatch",
            .entry_body = R"hlo(
  %input = f32[6,1] parameter(0)
  %sorted = f32[6,1] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[6] reshape(%sorted)
  ROOT %result = f32[4] slice(%regrouped), slice={[0:4]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "SliceAlongBatchDim",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  ROOT %result = f32[1,3,8] slice(%regrouped), slice={[0:1], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "ReshapeHasNonSliceUser",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  %slice = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]}
  %neg = f32[2,3,64] negate(%regrouped)
  ROOT %out = (f32[2,3,8], f32[2,3,64]) tuple(%slice, %neg))hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "DynamicBatchReshape",
            .entry_body = R"hlo(
  %input = f32[<=6,64] parameter(0)
  %sorted = f32[<=6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[<=2,3,64] reshape(%sorted)
  ROOT %result = f32[<=2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "ZeroSizedKSlice",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  ROOT %result = f32[2,3,0] slice(%regrouped), slice={[0:2], [0:3], [0:0]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "ZeroSizedSortDim",
            .entry_body = R"hlo(
  %input = f32[6,0] parameter(0)
  %sorted = f32[6,0] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,0] reshape(%sorted)
  ROOT %result = f32[2,3,0] slice(%regrouped), slice={[0:2], [0:3], [0:0]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "RootReshapeWithDeadSliceUser",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  ROOT %regrouped = f32[2,3,64] reshape(%sorted)
  %dead_slice = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "ReshapeWithControlDependency",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted), control-predecessors={%input}
  ROOT %result = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]})hlo",
        },
        BatchReshapeRewriteTestCase{
            .name = "MismatchedKBetweenSlices",
            .entry_body = R"hlo(
  %input = f32[6,64] parameter(0)
  %sorted = f32[6,64] sort(%input), dimensions={1}, is_stable=true, to_apply=%compare
  %regrouped = f32[2,3,64] reshape(%sorted)
  %slice.0 = f32[2,3,8] slice(%regrouped), slice={[0:2], [0:3], [0:8]}
  %slice.1 = f32[2,3,16] slice(%regrouped), slice={[0:2], [0:3], [0:16]}
  ROOT %out = (f32[2,3,8], f32[2,3,16]) tuple(%slice.0, %slice.1))hlo",
        }),
    [](const ::testing::TestParamInfo<BatchReshapeRewriteTestCase>& info) {
      return info.param.name;
    });

TEST_F(TopkRewriterTest,
       BatchReshapeTwoOperandShardedSortPreservesTopKSharding) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m
%compare {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = s32[] parameter(2)
  %p3 = s32[] parameter(3)
  ROOT %cmp = pred[] compare(%p0, %p1), direction=GT, order=TOTAL
}
ENTRY main {
  %arg = f32[6,1024] parameter(0), sharding={devices=[2,1]0,1}
  %iota = s32[6,1024] iota(), iota_dimension=1, sharding={devices=[2,1]0,1}
  %sort = (f32[6,1024], s32[6,1024]) sort(%arg, %iota), dimensions={1},
    is_stable=true, to_apply=%compare,
    sharding={{devices=[2,1]0,1}, {devices=[2,1]0,1}}
  %vals = f32[6,1024] get-tuple-element(%sort), index=0
  %vals_reshaped = f32[2,3,1024] reshape(%vals), sharding={devices=[2,1,1]0,1}
  %vals_slice = f32[2,3,16] slice(%vals_reshaped), slice={[0:2], [0:3], [0:16]}
  %idxs = s32[6,1024] get-tuple-element(%sort), index=1
  %idxs_reshaped = s32[2,3,1024] reshape(%idxs), sharding={devices=[2,1,1]0,1}
  %idxs_slice = s32[2,3,16] slice(%idxs_reshaped), slice={[0:2], [0:3], [0:16]}
  ROOT %out = (f32[2,3,16], s32[2,3,16]) tuple(%vals_slice, %idxs_slice)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::vector<HloInstruction*> sorts =
      FindInstructions(module.get(), HloOpcode::kSort);
  ASSERT_EQ(sorts.size(), 1);
  ASSERT_TRUE(sorts[0]->has_sharding());
  const HloSharding expected_sharding = sorts[0]->sharding();

  TopkRewriter rewriter(
      [](const HloSortInstruction*, int64_t) { return true; });
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* cc_values = nullptr;
  const HloInstruction* cc_indices = nullptr;
  EXPECT_THAT(root, GmockMatch(m::Tuple(
                        m::Reshape(m::GetTupleElement(
                            m::CustomCall(&cc_values, m::Parameter(0)), 0)),
                        m::Reshape(m::GetTupleElement(
                            m::CustomCall(&cc_indices, m::Parameter(0)), 1)))));
  ASSERT_NE(cc_values, nullptr);
  EXPECT_EQ(cc_indices, cc_values);
  EXPECT_EQ(cc_values->custom_call_target(), "TopK");
  ASSERT_TRUE(cc_values->has_sharding());
  EXPECT_EQ(cc_values->sharding(), expected_sharding);
  EXPECT_FALSE(root->operand(0)->has_sharding());
  EXPECT_FALSE(root->operand(1)->has_sharding());
}

std::string MakeSortTopkHlo(bool two_operand, absl::string_view tail,
                            absl::string_view sort_sharding = "") {
  return absl::Substitute(
      R"hlo(HloModule m
$0
ENTRY main {
  %arg = f32[8,1024] parameter(0)
  $1, dimensions={1}, is_stable=true, to_apply=%compare$2
$3
})hlo",
      two_operand ? getCompareComparator() : getComparatorNoIota(),
      two_operand ? "%iota = s32[8,1024] iota(), iota_dimension=1\n"
                    "  %sort = (f32[8,1024], s32[8,1024]) sort(%arg, %iota)"
                  : "%sort = f32[8,1024] sort(%arg)",
      sort_sharding.empty() ? "" : absl::StrCat(", sharding=", sort_sharding),
      tail);
}

TEST_F(TopkRewriterTest, RewritePreservesRootSliceSharding) {
  for (absl::string_view sharding :
       {"{replicated}", "{devices=[2,1]<=[2]}", "{mesh['x'=2], [{}, {}]}",
        "{mesh['x'=2], [{'x'}, {}]}"}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        RunAndCheckHloRewrite(
            MakeSortTopkHlo(
                /*two_operand=*/true,
                absl::Substitute(
                    "  %gte = f32[8,1024] get-tuple-element(%sort), index=0\n"
                    "  ROOT %slice = f32[8,4] slice(%gte), "
                    "slice={[0:8], [0:4]}, sharding=$0",
                    sharding)),
            TopkRewriter()));
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    const HloInstruction* cc = nullptr;
    ASSERT_THAT(root,
                GmockMatch(m::GetTupleElement(
                               m::CustomCall(&cc, {"TopK"}, m::Parameter(0)), 0)
                               .WithSharding(sharding)));
    EXPECT_THAT(cc, op::NoSharding());
    EXPECT_EQ(root->sharding().ToString(), sharding);
  }

  // Distinct tuple indices (values vs. indices) do not share a stream.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      RunAndCheckHloRewrite(MakeSortTopkHlo(/*two_operand=*/true, R"hlo(
  %gte.0 = f32[8,1024] get-tuple-element(%sort), index=0
  %slice.0 = f32[8,4] slice(%gte.0), slice={[0:8], [0:4]}, sharding={devices=[2,1]<=[2]}
  %gte.1 = s32[8,1024] get-tuple-element(%sort), index=1
  %slice.1 = s32[8,4] slice(%gte.1), slice={[0:8], [0:4]}
  ROOT %out = (f32[8,4], s32[8,4]) tuple(%slice.0, %slice.1))hlo"),
                            TopkRewriter()));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(
      root,
      GmockMatch(m::Tuple(
          m::GetTupleElement(m::CustomCall({"TopK"}, m::Parameter(0)), 0)
              .WithSharding("{devices=[2,1]<=[2]}"),
          m::GetTupleElement(m::CustomCall({"TopK"}, m::Parameter(0)), 1))));
  EXPECT_THAT(root->operand(1), op::NoSharding());
}

TEST_F(TopkRewriterTest, RewritePreservesConflictingSiblingSliceShardings) {
  constexpr absl::string_view kTiledMesh = "{mesh['x'=2], [{'x'}, {}]}";
  constexpr absl::string_view kRepMesh = "{mesh['x'=2], [{}, {}]}";
  constexpr absl::string_view kTiled = "{devices=[2,1]<=[2]}";
  constexpr absl::string_view kOther = "{devices=[1,2]<=[2]}";

  // Duplicate index-0 get-tuple-element users share the same value output: the
  // first sharded slice sets the shared GTE sharding, unsharded siblings reuse
  // it, and conflicting sharded siblings are isolated on copies.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> dup_module,
      RunAndCheckHloRewrite(MakeSortTopkHlo(/*two_operand=*/true, R"hlo(
  %gte.a = f32[8,1024] get-tuple-element(%sort), index=0
  %slice.a = f32[8,4] slice(%gte.a), slice={[0:8], [0:4]}, sharding={mesh['x'=2], [{'x'}, {}]}
  %gte.b = f32[8,1024] get-tuple-element(%sort), index=0
  %slice.b = f32[8,4] slice(%gte.b), slice={[0:8], [0:4]}
  %gte.c = f32[8,1024] get-tuple-element(%sort), index=0
  %slice.c = f32[8,4] slice(%gte.c), slice={[0:8], [0:4]}, sharding={mesh['x'=2], [{}, {}]}
  ROOT %out = (f32[8,4], f32[8,4], f32[8,4]) tuple(%slice.a, %slice.b, %slice.c))hlo"),
                            TopkRewriter()));
  const HloInstruction* dup_root =
      dup_module->entry_computation()->root_instruction();
  const HloInstruction* gte = nullptr;
  ASSERT_THAT(
      dup_root,
      GmockMatch(m::Tuple(
          m::GetTupleElement(&gte, m::CustomCall(), 0).WithSharding(kTiledMesh),
          m::GetTupleElement(),
          m::Copy(m::GetTupleElement()).WithSharding(kRepMesh))));
  EXPECT_EQ(dup_root->operand(1), gte);
  EXPECT_EQ(dup_root->operand(2)->operand(0), gte);
  EXPECT_EQ(gte->sharding().ToString(), kTiledMesh);
  EXPECT_EQ(dup_root->operand(2)->sharding().ToString(), kRepMesh);

  // Single-operand sort: conflicting sibling slice shardings.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> one_op_module,
      RunAndCheckHloRewrite(MakeSortTopkHlo(/*two_operand=*/false, R"hlo(
  %slice.a = f32[8,4] slice(%sort), slice={[0:8], [0:4]}, sharding={devices=[2,1]<=[2]}
  %slice.b = f32[8,4] slice(%sort), slice={[0:8], [0:4]}, sharding={devices=[1,2]<=[2]}
  ROOT %out = (f32[8,4], f32[8,4]) tuple(%slice.a, %slice.b))hlo"),
                            TopkRewriter()));
  const HloInstruction* one_op_root =
      one_op_module->entry_computation()->root_instruction();
  ASSERT_THAT(
      one_op_root,
      GmockMatch(m::Tuple(
          m::GetTupleElement(&gte, m::CustomCall(), 0).WithSharding(kTiled),
          m::Copy(m::GetTupleElement()).WithSharding(kOther))));
  EXPECT_EQ(one_op_root->operand(1)->operand(0), gte);
}

TEST_F(TopkRewriterTest, RewritePreservesSliceShardingOnShardedSort) {
  constexpr absl::string_view kTiled = "{devices=[2,1]<=[2]}";
  constexpr absl::string_view kOther = "{devices=[1,2]<=[2]}";
  constexpr absl::string_view kTail =
      "  ROOT %slice = f32[8,4] slice(%sort), slice={[0:8], [0:4]}, "
      "sharding={devices=[2,1]<=[2]}";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> same,
      RunAndCheckHloRewrite(
          MakeSortTopkHlo(/*two_operand=*/false, kTail, kTiled),
          TopkRewriter()));
  EXPECT_THAT(
      same->entry_computation()->root_instruction(),
      GmockMatch(m::GetTupleElement(m::CustomCall(), 0).WithSharding(kTiled)));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> diff,
      RunAndCheckHloRewrite(
          MakeSortTopkHlo(/*two_operand=*/false, kTail, kOther),
          TopkRewriter()));
  EXPECT_THAT(
      diff->entry_computation()->root_instruction(),
      GmockMatch(
          m::Copy(m::GetTupleElement(m::CustomCall(), 0).WithSharding(kOther))
              .WithSharding(kTiled)));
}

TEST_F(TopkRewriterTest, RewritePreservesSliceShardingForNonZeroStart) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      RunAndCheckHloRewrite(MakeSortTopkHlo(/*two_operand=*/true, R"hlo(
  %gte = f32[8,1024] get-tuple-element(%sort), index=0
  ROOT %slice = f32[8,3] slice(%gte), slice={[0:8], [1:4]}, sharding={devices=[2,1]<=[2]})hlo"),
                            TopkRewriter()));
  const HloInstruction* gte = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Slice(m::GetTupleElement(&gte, m::CustomCall(), 0))
                             .WithSharding("{devices=[2,1]<=[2]}")));
  EXPECT_THAT(gte, op::NoSharding());
}

}  // namespace
}  // namespace xla
