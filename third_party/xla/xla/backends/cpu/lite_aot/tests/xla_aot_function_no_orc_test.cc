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

// Tests `xla_aot_function_no_orc`, which doesn't link ORC, so it only loads AOT
// results that have a `shared_object`.

#include <cstddef>
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/lite_aot/tests/aot_test_util.h"
#include "xla/backends/cpu/lite_aot/xla_aot_function.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Parameterized by module name: `<name>_so_aot` is compiled with
// `xla_cpu_aot_emit_shared_object`, `<name>_aot` without it.
class XlaAotFunctionNoOrcTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(XlaAotFunctionNoOrcTest, ExecutesSharedObject) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_so_aot")));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XlaAotFunction> function,
      XlaAotFunction::Create(proto, LoadFunctionLibraryWithSharedObject));

  alignas(Align()) float arg[64] = {};
  for (size_t i = 0; i < function->num_args(); ++i) {
    ASSERT_LE(function->arg_size(i), sizeof(arg));
    function->set_arg_data(i, arg);
  }
  EXPECT_OK(function->Execute());
}

TEST_P(XlaAotFunctionNoOrcTest, RejectsObjectFilesWithoutSharedObject) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_aot")));
  ASSERT_FALSE(proto.has_shared_object());
  EXPECT_THAT(
      XlaAotFunction::Create(proto, LoadFunctionLibraryWithSharedObject),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("LoadFunctionLibraryWithOrc")));
}

INSTANTIATE_TEST_SUITE_P(Artifacts, XlaAotFunctionNoOrcTest,
                         ::testing::Values("add", "dot", "math",
                                           "multiple_outputs"));

}  // namespace
}  // namespace xla::cpu
