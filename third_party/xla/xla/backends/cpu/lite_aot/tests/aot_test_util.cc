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

#include "xla/backends/cpu/lite_aot/tests/aot_test_util.h"

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla::cpu {

absl::StatusOr<std::string> GetAotTestDataPath(
    absl::string_view relative_path) {
  std::string root_dir;
  if (!tsl::io::GetTestWorkspaceDir(&root_dir)) {
    return absl::InternalError("Failed to get the test workspace directory");
  }
  return tsl::io::JoinPath(
      root_dir,
      tsl::kIsOpenSource
          ? "xla/backends/cpu/lite_aot/tests"
          : "third_party/tensorflow/compiler/xla/backends/cpu/lite_aot/tests",
      relative_path);
}

absl::StatusOr<CompilationResultProto> ReadAotArtifact(absl::string_view name) {
  ABSL_ASSIGN_OR_RETURN(std::string path, GetAotTestDataPath(name));
  CompilationResultProto proto;
  ABSL_RETURN_IF_ERROR(tsl::ReadBinaryProto(tsl::Env::Default(), path, &proto));
  return proto;
}

}  // namespace xla::cpu
