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

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/lite_aot/xla_aot_function.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/service/cpu/orc_function_library_loader.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla::cpu {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

std::string GetRootDir() {
  std::string root_dir;
  CHECK(tsl::io::GetTestWorkspaceDir(&root_dir));

  std::string path_to_data_dir =
      tsl::kIsOpenSource
          ? "xla/backends/cpu/lite_aot/tests"
          : "third_party/tensorflow/compiler/xla/backends/cpu/lite_aot/tests";

  return tsl::io::JoinPath(root_dir, path_to_data_dir);
}

struct alignas(Align()) AlignedArg {
  float data[64];
};

absl::StatusOr<CompilationResultProto> ReadAotArtifact(absl::string_view name) {
  CompilationResultProto proto;
  ABSL_RETURN_IF_ERROR(tsl::ReadBinaryProto(
      tsl::Env::Default(), tsl::io::JoinPath(GetRootDir(), name), &proto));
  return proto;
}

// Executes an f32 AOT artifact on fixed inputs and returns the bytes of each
// result.
absl::StatusOr<std::vector<std::string>> RunAotArtifact(
    const CompilationResultProto& proto, FunctionLibraryLoader loader) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<XlaAotFunction> function,
                   XlaAotFunction::Create(proto, loader));

  std::vector<AlignedArg> args(function->num_args());
  for (size_t i = 0; i < function->num_args(); ++i) {
    size_t n = function->arg_size(i) / sizeof(float);
    CHECK_LE(n, 64);
    for (size_t j = 0; j < n; ++j) {
      args[i].data[j] = 0.25f + 0.37f * i + 0.013f * j;
    }
    function->set_arg_data(i, args[i].data);
  }
  ABSL_RETURN_IF_ERROR(function->Execute());

  std::vector<std::string> results;
  for (size_t i = 0; i < function->num_results(); ++i) {
    results.emplace_back(static_cast<const char*>(function->result_data(i)),
                         function->result_size(i));
  }
  return results;
}

TEST(XlaAotFunctionSharedObjectTest, MathSharedObjectHasImports) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact("math_so_aot"));
  EXPECT_THAT(proto.shared_object().imports(), Not(IsEmpty()));
}

// Parameterized by module name: `<name>_so_aot` is compiled with
// `xla_cpu_aot_emit_shared_object`, `<name>_aot` without it.
class SharedObjectArtifactTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(SharedObjectArtifactTest, LoadViaSharedObjectMatchesOrcBitwise) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_so_aot")));
  ASSERT_TRUE(proto.has_shared_object());

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> shared_object_results,
      RunAotArtifact(proto, LoadFunctionLibraryWithSharedObject));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> orc_results,
                       RunAotArtifact(proto, LoadFunctionLibraryWithOrc));
  EXPECT_EQ(shared_object_results, orc_results);
}

TEST_P(SharedObjectArtifactTest, MatchesArtifactWithoutFlagBitwise) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto shared_object_proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_so_aot")));
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_aot")));
  ASSERT_FALSE(proto.has_shared_object());

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> shared_object_results,
      RunAotArtifact(shared_object_proto, LoadFunctionLibraryWithSharedObject));
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> results,
                       RunAotArtifact(proto, LoadFunctionLibraryWithOrc));
  EXPECT_EQ(shared_object_results, results);
}

INSTANTIATE_TEST_SUITE_P(SharedObjectArtifacts, SharedObjectArtifactTest,
                         ::testing::Values("add", "dot", "math",
                                           "multiple_outputs"));

}  // namespace
}  // namespace xla::cpu
