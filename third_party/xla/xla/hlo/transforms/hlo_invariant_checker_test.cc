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

#include "xla/hlo/transforms/hlo_invariant_checker.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_invariants.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

// Appends a logistic to the entry computation.
class InsertLogisticPass : public HloModulePass {
 public:
  absl::string_view name() const override { return "insert-logistic"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>&) override {
    HloComputation* entry = module->entry_computation();
    HloInstruction* root = entry->root_instruction();
    HloInstruction* logistic = entry->AddInstruction(
        HloInstruction::CreateUnary(root->shape(), HloOpcode::kLogistic, root));
    entry->set_root_instruction(logistic);
    return true;
  }
};

using HloInvariantCheckerTest = HloHardwareIndependentTestBase;

TEST_F(HloInvariantCheckerTest, RunReturnsFalseWhenValidAndErrorOnViolation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT res = f32[4] logistic(p0)
    })hlo"));

  HloInvariantChecker valid_checker("valid-checker",
                                    {.forbidden_opcodes = {HloOpcode::kTopK}});
  EXPECT_EQ(valid_checker.name(), "valid-checker");
  EXPECT_THAT(valid_checker.Run(module.get()), IsOkAndHolds(false));

  HloInvariantChecker failing_checker(
      "failing-checker", {.forbidden_opcodes = {HloOpcode::kLogistic}});
  EXPECT_THAT(
      failing_checker.Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("failing-checker"), HasSubstr("logistic"))));
}

TEST_F(HloInvariantCheckerTest, ThreadIntersectionRespectsCallerThreads) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    parallel_comp {
      p0 = f32[4] parameter(0)
      ROOT parallel_log = f32[4] logistic(p0)
    }, execution_thread="parallel"
    ENTRY main_comp {
      p0 = f32[4] parameter(0)
      ROOT main_add = f32[4] add(p0, p0)
    })hlo"));

  HloInvariantChecker checker(
      "test-checker",
      {.forbidden_opcodes = {HloOpcode::kLogistic},
       .execution_threads = {HloInstruction::kMainExecutionThread,
                             HloInstruction::kParallelExecutionThread}});

  EXPECT_THAT(checker.Run(module.get(), {HloInstruction::kMainExecutionThread}),
              IsOkAndHolds(false));
  EXPECT_THAT(
      checker.Run(module.get(), {HloInstruction::kParallelExecutionThread}),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("parallel_comp")));
}

TEST_F(HloInvariantCheckerTest, PipelineInvariantCheckerCatchesPassViolation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      ROOT p0 = f32[4] parameter(0)
    })hlo"));

  HloPassPipeline pipeline("test-pipeline");
  pipeline.AddInvariantChecker<HloInvariantChecker>(
      "logistic-ban",
      HloInvariants{.forbidden_opcodes = {HloOpcode::kLogistic}});
  pipeline.AddPass<InsertLogisticPass>();

  EXPECT_THAT(pipeline.Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("logistic"),
                             HasSubstr("Failed after insert-logistic"))));
}

}  // namespace
}  // namespace xla
