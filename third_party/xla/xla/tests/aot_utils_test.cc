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

#include "xla/tests/aot_utils.h"

#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/pjrt/interpreter/interpreter_client.h"
#include "xla/service/hlo_runner.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::StartsWith;

constexpr char kCompileIfNotFoundEnvVar[] =
    "XLA_TEST_HLO_RUNNER_AOT_COMPILE_IF_NOT_FOUND";

// Creates an executable for a module that has no AOT artifact on disk.
absl::Status CreateExecutableOnAotMiss() {
  std::unique_ptr<HloRunner> runner =
      MakeAotAwareHloRunner(std::make_unique<InterpreterClient>());
  if (runner == nullptr) {
    return absl::InternalError("MakeAotAwareHloRunner returned nullptr.");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                   ParseAndReturnUnverifiedModule(R"hlo(
HloModule simple_module, entry_computation_layout={()->s32[]}

ENTRY %entry () -> s32[] {
  ROOT %c = s32[] constant(1)
}
)hlo"));
  return runner->CreateExecutable(std::move(module), /*run_hlo_passes=*/false)
      .status();
}

class AotUtilsTest : public ::testing::Test {
 protected:
  // The mode and dir are cached on first use, so every test must run in
  // execute mode.
  void SetUp() override {
    tsl::setenv("XLA_TEST_HLO_RUNNER_AOT_MODE", "execute", /*overwrite=*/1);
    tsl::setenv("XLA_TEST_HLO_RUNNER_AOT_DIR", testing::TempDir().c_str(),
                /*overwrite=*/1);
    tsl::unsetenv(kCompileIfNotFoundEnvVar);
  }
};

TEST_F(AotUtilsTest, CompilesOnMissByDefault) {
  EXPECT_OK(CreateExecutableOnAotMiss());
}

TEST_F(AotUtilsTest, FailsOnMissWhenCompileIfNotFoundIsFalse) {
  tsl::setenv(kCompileIfNotFoundEnvVar, "false", /*overwrite=*/1);
  EXPECT_THAT(CreateExecutableOnAotMiss(),
              StatusIs(absl::StatusCode::kNotFound,
                       StartsWith("Failed to read serialized executable.")));
}

}  // namespace
}  // namespace xla
