/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/subprocess_compilation.h"

#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/path.h"

namespace stream_executor {
namespace {
using testing::Not;

// Returns the package directory containing the mock bin/{ptxas,nvlink,...}
// binaries built at their real runfiles paths (so relative $ORIGIN RPATHs
// resolve dynamic runtimes such as libc++), or std::nullopt outside Bazel.
std::optional<std::string> GetDummyCudaDir() {
  if (!tsl::io::GetTestWorkspaceDir(nullptr)) {
    return std::nullopt;
  }
  return tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "stream_executor",
                           "cuda");
}

TEST(SubprocessCompilationTest, GetToolVersion) {
  std::optional<std::string> cuda_dir = GetDummyCudaDir();
  if (!cuda_dir.has_value()) {
    GTEST_SKIP() << "No test workspace directory found which means we can't "
                    "run this test. Was this called in a Bazel environment?";
  }

  ASSERT_OK_AND_ASSIGN(
      SemanticVersion ptxas_version,
      GetToolVersion(tsl::io::JoinPath(*cuda_dir, "bin", "ptxas")));
  EXPECT_EQ(ptxas_version.major_version(), 111);
  EXPECT_EQ(ptxas_version.minor_version(), 2);
  EXPECT_EQ(ptxas_version.patch_version(), 3);

  ASSERT_OK_AND_ASSIGN(
      SemanticVersion nvlink_version,
      GetToolVersion(tsl::io::JoinPath(*cuda_dir, "bin", "nvlink")));
  EXPECT_EQ(nvlink_version.major_version(), 444);
  EXPECT_EQ(nvlink_version.minor_version(), 5);
  EXPECT_EQ(nvlink_version.patch_version(), 6);

  ASSERT_OK_AND_ASSIGN(
      SemanticVersion fatbinary_version,
      GetToolVersion(tsl::io::JoinPath(*cuda_dir, "bin", "fatbinary")));
  EXPECT_EQ(fatbinary_version.major_version(), 777);
  EXPECT_EQ(fatbinary_version.minor_version(), 8);
  EXPECT_EQ(fatbinary_version.patch_version(), 9);

  ASSERT_OK_AND_ASSIGN(
      SemanticVersion nvdisasm_version,
      GetToolVersion(tsl::io::JoinPath(*cuda_dir, "bin", "nvdisasm")));
  EXPECT_EQ(nvdisasm_version.major_version(), 999);
  EXPECT_EQ(nvdisasm_version.minor_version(), 1);
  EXPECT_EQ(nvdisasm_version.patch_version(), 2);
}

TEST(SubprocessCompilationTest, GetNvlinkVersion) {
  std::optional<std::string> cuda_dir = GetDummyCudaDir();
  if (!cuda_dir.has_value()) {
    GTEST_SKIP() << "No test workspace directory found which means we can't "
                    "run this test. Was this called in a Bazel environment?";
  }

  ASSERT_OK_AND_ASSIGN(SemanticVersion nvlink_version,
                       GetNvLinkVersion(*cuda_dir));
  EXPECT_EQ(nvlink_version.major_version(), 444);
  EXPECT_EQ(nvlink_version.minor_version(), 5);
  EXPECT_EQ(nvlink_version.patch_version(), 6);
}

TEST(SubprocessCompilationTest, GetAsmCompilerVersion) {
  std::optional<std::string> cuda_dir = GetDummyCudaDir();
  if (!cuda_dir.has_value()) {
    GTEST_SKIP() << "No test workspace directory found which means we can't "
                    "run this test. Was this called in a Bazel environment?";
  }

  ASSERT_OK_AND_ASSIGN(SemanticVersion nvlink_version,
                       GetAsmCompilerVersion(*cuda_dir));
  EXPECT_EQ(nvlink_version.major_version(), 111);
  EXPECT_EQ(nvlink_version.minor_version(), 2);
  EXPECT_EQ(nvlink_version.patch_version(), 3);
}

TEST(SubprocessCompilationTest, FindCudaExecutable) {
  std::optional<std::string> cuda_dir = GetDummyCudaDir();
  if (!cuda_dir.has_value()) {
    GTEST_SKIP() << "No test workspace directory found which means we can't "
                    "run this test. Was this called in a Bazel environment?";
  }

  std::string ptxas_path = tsl::io::JoinPath(*cuda_dir, "bin", "ptxas");

  EXPECT_THAT(FindCudaExecutable("ptxas", *cuda_dir),
              absl_testing::IsOkAndHolds(ptxas_path));
  EXPECT_THAT(
      FindCudaExecutable("ptxas", *cuda_dir, SemanticVersion{0, 0, 0}, {}),
      absl_testing::IsOkAndHolds(ptxas_path));
  EXPECT_THAT(
      FindCudaExecutable("ptxas", *cuda_dir, SemanticVersion{111, 2, 3}, {}),
      absl_testing::IsOkAndHolds(ptxas_path));
  EXPECT_THAT(
      FindCudaExecutable("ptxas", *cuda_dir, SemanticVersion{111, 2, 4}, {}),
      absl_testing::StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(FindCudaExecutable("ptxas", *cuda_dir, SemanticVersion{0, 0, 0},
                                 {{111, 2, 3}}),
              Not(absl_testing::IsOkAndHolds(ptxas_path)));
  EXPECT_THAT(FindCudaExecutable("ptxas", *cuda_dir, SemanticVersion{99, 0, 0},
                                 {{111, 2, 3}}),
              absl_testing::StatusIs(absl::StatusCode::kNotFound));
}

}  // namespace
}  // namespace stream_executor
