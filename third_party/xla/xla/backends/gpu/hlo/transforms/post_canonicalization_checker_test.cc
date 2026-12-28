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

#include "xla/backends/gpu/hlo/transforms/post_canonicalization_checker.h"

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::NotNull;

using PostCanonicalizationCheckerTest = HloHardwareIndependentTestBase;

TEST_F(PostCanonicalizationCheckerTest, CleanModulePasses) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m
    compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT lt = pred[] compare(lhs, rhs), direction=LT
    }
    add_f32 {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      p0 = f32[3,3] parameter(0)
      idx_g = s32[2,1] parameter(1)
      idx_s = s32[2,2] parameter(2)
      upd = f32[2,1,3] parameter(3)
      vec = f32[4] parameter(4)
      sorted = f32[4] sort(vec), dimensions={0}, is_stable=false,
          to_apply=compare
      gathered = f32[2,1,3] gather(p0, idx_g), offset_dims={1,2},
          collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1,
          slice_sizes={1,3}
      scattered = f32[3,3] scatter(p0, idx_s, upd), to_apply=add_f32,
          update_window_dims={1,2}, inserted_window_dims={},
          scatter_dims_to_operand_dims={0,1}, index_vector_dim=1
      ROOT t = (f32[4], f32[2,1,3], f32[3,3]) tuple(sorted, gathered, scattered)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  PostCanonicalizationChecker checker;
  EXPECT_THAT(checker.Run(module.get()), IsOkAndHolds(false));
}

struct ViolationCase {
  std::string name;
  std::string hlo_text;
  std::string expected_substring;
};

std::vector<ViolationCase> InvariantViolationCases() {
  return {
      {"ForbiddenOpcode",
       R"hlo(
         HloModule m
         ENTRY e {
           p0 = f32[4] parameter(0)
           ROOT res = f32[4] logistic(p0)
         }
       )hlo",
       "logistic"},
      {"StableSort",
       R"hlo(
         HloModule m
         compare {
           lhs = f32[] parameter(0)
           rhs = f32[] parameter(1)
           ROOT lt = pred[] compare(lhs, rhs), direction=LT
         }
         ENTRY e {
           p0 = f32[4] parameter(0)
           ROOT s = f32[4] sort(p0), dimensions={0}, is_stable=true,
               to_apply=compare
         }
       )hlo",
       "no-stable-sort"},
      {"NonSimplifiedGather",
       R"hlo(
         HloModule m
         ENTRY e {
           op = f32[33,34] parameter(0)
           idx = s32[42,1] parameter(1)
           ROOT g = f32[42,8] gather(op, idx), offset_dims={1},
               collapsed_slice_dims={0}, start_index_map={0},
               index_vector_dim=1, slice_sizes={1,8}
         }
       )hlo",
       "simplified-gather"},
      {"NonSimplifiedScatter",
       R"hlo(
         HloModule m
         add_f32 {
           p0 = f32[] parameter(0)
           p1 = f32[] parameter(1)
           ROOT sum = f32[] add(p0, p1)
         }
         ENTRY e {
           op = f32[3,3] parameter(0)
           idx = s32[2,1] parameter(1)
           upd = f32[2,3] parameter(2)
           ROOT s = f32[3,3] scatter(op, idx, upd), to_apply=add_f32,
               update_window_dims={1}, inserted_window_dims={0},
               scatter_dims_to_operand_dims={0}, index_vector_dim=1
         }
       )hlo",
       "simplified-scatter"},
  };
}

class PostCanonicalizationViolationTest
    : public PostCanonicalizationCheckerTest,
      public ::testing::WithParamInterface<ViolationCase> {};

TEST_P(PostCanonicalizationViolationTest, RejectsViolation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo_text));
  PostCanonicalizationChecker checker;
  EXPECT_THAT(checker.Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("gpu-post-canonicalization-checker"),
                             HasSubstr(GetParam().expected_substring))));
}

INSTANTIATE_TEST_SUITE_P(
    InvariantViolations, PostCanonicalizationViolationTest,
    ::testing::ValuesIn(InvariantViolationCases()),
    [](const ::testing::TestParamInfo<ViolationCase>& info) {
      return info.param.name;
    });

std::string MakeThreadLogisticHlo(absl::string_view thread_name) {
  return absl::StrCat(R"hlo(
    HloModule m
    thread_comp {
      p0 = f32[4] parameter(0)
      ROOT thread_log = f32[4] logistic(p0)
    }, execution_thread=")hlo",
                      thread_name, R"hlo("
    ENTRY main_comp {
      p0 = f32[4] parameter(0)
      ROOT main_add = f32[4] add(p0, p0)
    })hlo");
}

TEST_F(PostCanonicalizationCheckerTest,
       IgnoresHostThreadAndChecksParallelThread) {
  PostCanonicalizationChecker checker;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> host_module,
                       ParseAndReturnVerifiedModule(
                           MakeThreadLogisticHlo(HloInstruction::kHostThread)));
  EXPECT_THAT(checker.Run(host_module.get()), IsOkAndHolds(false));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> parallel_module,
                       ParseAndReturnVerifiedModule(MakeThreadLogisticHlo(
                           HloInstruction::kParallelExecutionThread)));
  EXPECT_THAT(checker.Run(parallel_module.get()),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("thread_comp")));
}

TEST_F(PostCanonicalizationCheckerTest, RegisteredInGlobalPassRegistry) {
  EXPECT_THAT(
      HloPassRegistry::Global().Create(PostCanonicalizationChecker::kName),
      IsOkAndHolds(NotNull()));
}

}  // namespace
}  // namespace xla::gpu
