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

#include "xla/hlo/utils/hlo_invariants.h"

#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

using HloInvariantsTest = HloHardwareIndependentTestBase;

TEST_F(HloInvariantsTest, ForbiddenOpcodePassesAndFailsWithDiagnostics) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT res = f32[4] logistic(p0)
    })hlo"));

  EXPECT_THAT(VerifyHloInvariants(*module, {}), IsOk());
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kTopK}}),
      IsOk());
  EXPECT_THAT(VerifyHloInvariants(
                  *module, {.forbidden_opcodes = {HloOpcode::kLogistic}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("Forbidden opcode 'logistic'"),
                             HasSubstr("computation 'e'"),
                             HasSubstr("logistic(f32[4]"))));
}

TEST_F(HloInvariantsTest, UniversalAndOpcodeScopedInvariants) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT sum = f32[4] add(p0, p0)
    })hlo"));

  HloInvariants universal_and_opcode_filtered{
      .instruction_invariants = {
          {"non-empty-name", std::nullopt,
           [](const HloInstruction* instr) { return !instr->name().empty(); }},
          {"matched-add", HloOpcode::kAdd,
           [](const HloInstruction*) { return true; }},
          {"unmatched-multiply", HloOpcode::kMultiply,
           [](const HloInstruction*) { return false; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, universal_and_opcode_filtered),
              IsOk());

  HloInvariants universal_fail{
      .instruction_invariants = {
          {"no-sum-name", std::nullopt,
           [](const HloInstruction* instr) { return instr->name() != "sum"; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, universal_fail),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("no-sum-name"),
                             HasSubstr("computation 'e'"), HasSubstr("sum"))));

  HloInvariants same_opcode_both_checked{
      .instruction_invariants = {
          {"first-passes", HloOpcode::kAdd,
           [](const HloInstruction*) { return true; }},
          {"second-fails", HloOpcode::kAdd,
           [](const HloInstruction*) { return false; }},
      },
  };
  EXPECT_THAT(VerifyHloInvariants(*module, same_opcode_both_checked),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("second-fails"), HasSubstr("sum"))));
}

std::string MakeSortHlo(bool is_stable) {
  return absl::StrCat(R"hlo(
    HloModule m
    compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT lt = pred[] compare(lhs, rhs), direction=LT
    }
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT sorted = f32[4] sort(p0), dimensions={0}, is_stable=)hlo",
                      is_stable ? "true" : "false", R"hlo(, to_apply=compare
    })hlo");
}

TEST_F(HloInvariantsTest, BuiltInInstructionInvariants) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> valid_sort,
      ParseAndReturnVerifiedModule(MakeSortHlo(/*is_stable=*/false)));
  EXPECT_THAT(
      VerifyHloInvariants(
          *valid_sort, {.instruction_invariants = {NoStableSortInvariant()}}),
      IsOk());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> stable_sort,
      ParseAndReturnVerifiedModule(MakeSortHlo(/*is_stable=*/true)));
  EXPECT_THAT(
      VerifyHloInvariants(
          *stable_sort, {.instruction_invariants = {NoStableSortInvariant()}}),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("no-stable-sort"), HasSubstr("sorted"),
                     HasSubstr("sort(f32[4]"))));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> valid_gather,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      idx = s32[2,1] parameter(1)
      ROOT g = f32[2,1,4] gather(p0, idx), offset_dims={1,2},
        collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1,
        slice_sizes={1,4}
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *valid_gather,
                  {.instruction_invariants = {SimplifiedGatherInvariant()}}),
              IsOk());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> non_simplified_gather,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[8,4] parameter(0)
      idx = s32[2,1] parameter(1)
      ROOT g = f32[2,4] gather(p0, idx), offset_dims={1},
        collapsed_slice_dims={0}, start_index_map={0}, index_vector_dim=1,
        slice_sizes={1,4}
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *non_simplified_gather,
                  {.instruction_invariants = {SimplifiedGatherInvariant()}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("simplified-gather"), HasSubstr("g"))));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> valid_scatter,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT res = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,4] parameter(0)
      indices = s32[2,1] parameter(1)
      updates = f32[2,1,4] parameter(2)
      ROOT s = f32[8,4] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *valid_scatter,
                  {.instruction_invariants = {SimplifiedScatterInvariant()}}),
              IsOk());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> non_simplified_scatter,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT res = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[8,4] parameter(0)
      indices = s32[2,1] parameter(1)
      updates = f32[2,4] parameter(2)
      ROOT s = f32[8,4] scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *non_simplified_scatter,
                  {.instruction_invariants = {SimplifiedScatterInvariant()}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("simplified-scatter"), HasSubstr("s"))));
}

TEST_F(HloInvariantsTest, DetectsViolationsInEmbeddedComputations) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    fused_comp {
      p0 = f32[8] parameter(0)
      ROOT res = f32[8] logistic(p0)
    }
    callee {
      p0 = f32[8] parameter(0)
      ROOT res = (f32[2], s32[2]) topk(p0), k=2, largest=true
    }
    ENTRY e {
      p0 = f32[8] parameter(0)
      f = f32[8] fusion(p0), kind=kLoop, calls=fused_comp
      c = (f32[2], s32[2]) call(p0), to_apply=callee
      ROOT t = (f32[8], (f32[2], s32[2])) tuple(f, c)
    })hlo"));
  EXPECT_THAT(VerifyHloInvariants(
                  *module, {.forbidden_opcodes = {HloOpcode::kLogistic}}),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("logistic"), HasSubstr("fused_comp"))));
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kTopK}}),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("topk"), HasSubstr("callee"))));
}

TEST_F(HloInvariantsTest, ExecutionThreadFilteringAndIntersection) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    host_comp {
      p0 = f32[4] parameter(0)
      ROOT host_log = f32[4] logistic(p0)
    }, execution_thread="host"
    parallel_comp {
      p0 = f32[4] parameter(0)
      ROOT parallel_log = f32[4] logistic(p0)
    }, execution_thread="parallel"
    ENTRY main_comp {
      p0 = f32[4] parameter(0)
      ROOT main_log = f32[4] logistic(p0)
    })hlo"));

  // Configured thread filter applies even when caller `execution_threads` is
  // empty, and skips non-matching computations.
  EXPECT_THAT(
      VerifyHloInvariants(
          *module,
          {.forbidden_opcodes = {HloOpcode::kLogistic},
           .execution_threads = {HloInstruction::kParallelExecutionThread}}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));
  EXPECT_THAT(
      VerifyHloInvariants(*module, {.forbidden_opcodes = {HloOpcode::kLogistic},
                                    .execution_threads = {"other_thread"}}),
      IsOk());

  HloInvariants main_and_parallel{
      .forbidden_opcodes = {HloOpcode::kLogistic},
      .execution_threads = {HloInstruction::kMainExecutionThread,
                            HloInstruction::kParallelExecutionThread},
  };
  EXPECT_THAT(
      VerifyHloInvariants(*module, main_and_parallel,
                          {HloInstruction::kParallelExecutionThread}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));

  // Disjoint configured and caller thread sets are a no-op.
  EXPECT_THAT(VerifyHloInvariants(*module, main_and_parallel,
                                  {HloInstruction::kHostThread}),
              IsOk());

  EXPECT_THAT(
      VerifyHloInvariants(*module,
                          {.forbidden_opcodes = {HloOpcode::kLogistic}},
                          {HloInstruction::kParallelExecutionThread}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));
}

}  // namespace
}  // namespace xla
