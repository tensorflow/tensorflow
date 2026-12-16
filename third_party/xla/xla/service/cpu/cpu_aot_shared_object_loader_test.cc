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

// Tests loading XLA:CPU AOT results via `LoadFunctionLibraryWithSharedObject`
// in a binary that does not link ORC.

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

absl::StatusOr<CompilationResultProto> ReadAotArtifact(absl::string_view name) {
  std::string root_dir;
  if (!tsl::io::GetTestWorkspaceDir(&root_dir)) {
    return absl::InternalError("Failed to get the test workspace directory");
  }
  std::string path = tsl::io::JoinPath(
      root_dir,
      tsl::kIsOpenSource
          ? "xla/backends/cpu/lite_aot/tests"
          : "third_party/tensorflow/compiler/xla/backends/cpu/lite_aot/tests",
      name);
  CompilationResultProto proto;
  ABSL_RETURN_IF_ERROR(tsl::ReadBinaryProto(tsl::Env::Default(), path, &proto));
  return proto;
}

class SharedObjectArtifactTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(SharedObjectArtifactTest, LoadsSharedObjectWithoutOrc) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(GetParam()));
  ASSERT_TRUE(proto.has_shared_object());
  EXPECT_OK(LoadFunctionLibraryWithSharedObject(proto));
}

TEST_P(SharedObjectArtifactTest, RejectsArtifactWithoutSharedObject) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(GetParam()));
  proto.clear_shared_object();
  EXPECT_THAT(LoadFunctionLibraryWithSharedObject(proto),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("shared_object")));
}

INSTANTIATE_TEST_SUITE_P(SharedObjectArtifacts, SharedObjectArtifactTest,
                         ::testing::Values("add_so_aot", "dot_so_aot",
                                           "math_so_aot",
                                           "multiple_outputs_so_aot"));

}  // namespace
}  // namespace xla::cpu
