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

#include <cstdint>
#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/tests/triton_test_correctness_lib.h"
#include "xla/error_spec.h"
#include "xla/literal.h"
#include "xla/literal_util.h"

namespace xla::gpu {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::ScopedFakeTestPartResultReporter;
using ::testing::TestPartResult;
using ::testing::TestPartResultArray;

constexpr absl::string_view kPoisonOnlyDiagnosis =
    "Passed with xla_gpu_unsupported_triton_poison_oob_loads=false, "
    "but failed with =true (OOB tile load lanes filled with "
    "NaN / 0x5A / true instead of 0). This usually indicates a "
    "missing mask on a padded-tile consumer. If this test genuinely "
    "relies on zero-filled OOB lanes, pass "
    "--run_with_poison_oob_loads=false with a comment explaining "
    "why.";

TEST(TritonTestCorrectnessTest,
     PoisonOnlyFailureShowsDiagnosisBeforeLiteralDump) {
  const Literal reference = LiteralUtil::CreateR1<float>({0.5f, -1.0f, 2.0f});
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

  TestPartResultArray failures;
  {
    ScopedFakeTestPartResultReporter reporter(
        ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    RunAndCompareWithPoisonOob(
        reference, ErrorSpec{0.0, 0.0}, /*run_with_poison_oob_loads=*/true,
        [&](bool poison_oob_loads) -> absl::StatusOr<Literal> {
          if (poison_oob_loads) {
            return LiteralUtil::CreateR1<float>({kNan, kNan, kNan});
          }
          return reference.Clone();
        });
  }

  ASSERT_EQ(failures.size(), 1);
  const TestPartResult& failure = failures.GetTestPartResult(0);
  EXPECT_TRUE(failure.nonfatally_failed());
  const absl::string_view message = failure.message();
  EXPECT_THAT(message, HasSubstr(kPoisonOnlyDiagnosis));
  EXPECT_THAT(message, HasSubstr("Mismatch count 3"));
  EXPECT_THAT(message, HasSubstr("Expected literal:"));
  EXPECT_THAT(message, HasSubstr("Actual literal:"));
  EXPECT_THAT(message, HasSubstr("Google Test trace:"));
  EXPECT_THAT(message,
              HasSubstr("xla_gpu_unsupported_triton_poison_oob_loads=true"));
  EXPECT_LT(message.find(kPoisonOnlyDiagnosis),
            message.find("Mismatch count 3"));
  EXPECT_LT(message.find("Google Test trace:"),
            message.find("xla_gpu_unsupported_triton_poison_oob_loads=true"));
}

TEST(TritonTestCorrectnessTest,
     PoisonOnlyIntegerFailureShowsDiagnosisBeforeMismatch) {
  const Literal reference = LiteralUtil::CreateR1<int32_t>({1, 2, 3});

  TestPartResultArray failures;
  {
    ScopedFakeTestPartResultReporter reporter(
        ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    RunAndCompareWithPoisonOob(
        reference, ErrorSpec{0.0, 0.0}, /*run_with_poison_oob_loads=*/true,
        [&](bool poison_oob_loads) -> absl::StatusOr<Literal> {
          if (poison_oob_loads) {
            return LiteralUtil::CreateR1<int32_t>({0x5a5a5a5a, 2, 3});
          }
          return reference.Clone();
        });
  }

  ASSERT_EQ(failures.size(), 1);
  const TestPartResult& failure = failures.GetTestPartResult(0);
  EXPECT_TRUE(failure.nonfatally_failed());
  const absl::string_view message = failure.message();
  EXPECT_THAT(message, HasSubstr(kPoisonOnlyDiagnosis));
  EXPECT_THAT(message, HasSubstr("actual value:"));
  EXPECT_THAT(message, HasSubstr("1515870810"));
  EXPECT_THAT(message, HasSubstr("Expected literal:"));
  EXPECT_THAT(message, HasSubstr("Actual literal:"));
  EXPECT_THAT(message, HasSubstr("Google Test trace:"));
  EXPECT_THAT(message,
              HasSubstr("xla_gpu_unsupported_triton_poison_oob_loads=true"));
  EXPECT_LT(message.find(kPoisonOnlyDiagnosis), message.find("actual value:"));
  EXPECT_LT(message.find("actual value:"), message.find("1515870810"));
}

TEST(TritonTestCorrectnessTest, BothModesFailOmitsPoisonOnlyDiagnosis) {
  const Literal reference = LiteralUtil::CreateR1<float>({1.0f, 2.0f});

  TestPartResultArray failures;
  {
    ScopedFakeTestPartResultReporter reporter(
        ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    RunAndCompareWithPoisonOob(
        reference, ErrorSpec{0.0, 0.0}, /*run_with_poison_oob_loads=*/true,
        [](bool) -> absl::StatusOr<Literal> {
          return LiteralUtil::CreateR1<float>({9.0f, 2.0f});
        });
  }

  ASSERT_EQ(failures.size(), 2);
  const TestPartResult& unpoisoned_failure = failures.GetTestPartResult(0);
  const TestPartResult& poisoned_failure = failures.GetTestPartResult(1);
  EXPECT_TRUE(unpoisoned_failure.nonfatally_failed());
  EXPECT_TRUE(poisoned_failure.nonfatally_failed());

  const absl::string_view unpoisoned_message = unpoisoned_failure.message();
  const absl::string_view poisoned_message = poisoned_failure.message();
  EXPECT_THAT(
      unpoisoned_message,
      Not(HasSubstr(
          "Passed with xla_gpu_unsupported_triton_poison_oob_loads=false")));
  EXPECT_THAT(
      poisoned_message,
      Not(HasSubstr(
          "Passed with xla_gpu_unsupported_triton_poison_oob_loads=false")));
  EXPECT_THAT(unpoisoned_message, HasSubstr("Google Test trace:"));
  EXPECT_THAT(unpoisoned_message,
              HasSubstr("xla_gpu_unsupported_triton_poison_oob_loads=false"));
  EXPECT_THAT(poisoned_message, HasSubstr("Google Test trace:"));
  EXPECT_THAT(poisoned_message,
              HasSubstr("xla_gpu_unsupported_triton_poison_oob_loads=true"));
}

TEST(TritonTestCorrectnessTest, DisabledPoisonRunSkipsPoisonedExecution) {
  const Literal reference = LiteralUtil::CreateR1<float>({1.0f, 2.0f});
  std::vector<bool> observed_poison_flags;

  TestPartResultArray failures;
  {
    ScopedFakeTestPartResultReporter reporter(
        ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    RunAndCompareWithPoisonOob(
        reference, ErrorSpec{0.0, 0.0}, /*run_with_poison_oob_loads=*/false,
        [&](bool poison_oob_loads) -> absl::StatusOr<Literal> {
          observed_poison_flags.push_back(poison_oob_loads);
          return reference.Clone();
        });
  }

  EXPECT_THAT(observed_poison_flags, ElementsAre(false));
  EXPECT_EQ(failures.size(), 0);
}

TEST(TritonTestCorrectnessTest, ExecuteErrorIncludesFlagTrace) {
  const Literal reference = LiteralUtil::CreateR1<float>({1.0f, 2.0f});

  TestPartResultArray failures;
  {
    ScopedFakeTestPartResultReporter reporter(
        ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    RunAndCompareWithPoisonOob(
        reference, ErrorSpec{0.0, 0.0}, /*run_with_poison_oob_loads=*/true,
        [&](bool poison_oob_loads) -> absl::StatusOr<Literal> {
          if (poison_oob_loads) {
            return absl::InternalError("boom");
          }
          return reference.Clone();
        });
  }

  ASSERT_EQ(failures.size(), 1);
  const TestPartResult& failure = failures.GetTestPartResult(0);
  EXPECT_TRUE(failure.fatally_failed());
  const absl::string_view message = failure.message();
  EXPECT_THAT(message, HasSubstr("boom"));
  EXPECT_THAT(message, HasSubstr("Google Test trace:"));
  EXPECT_THAT(message,
              HasSubstr("xla_gpu_unsupported_triton_poison_oob_loads=true"));
  EXPECT_LT(message.find("Google Test trace:"),
            message.find("xla_gpu_unsupported_triton_poison_oob_loads=true"));
}

}  // namespace
}  // namespace xla::gpu
