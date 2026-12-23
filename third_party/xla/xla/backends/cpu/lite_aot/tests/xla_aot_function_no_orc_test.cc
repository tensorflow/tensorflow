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
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/lite_aot/tests/aot_test_util.h"
#include "xla/backends/cpu/lite_aot/xla_aot_function.h"
#include "xla/backends/cpu/nanort/nanort_executable.h"
#include "xla/error_spec.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/env.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Parameterized by module name: `<name>_so_aot` is compiled with
// `xla_cpu_aot_emit_shared_object`, `<name>_aot` without it.
class XlaAotFunctionNoOrcTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(XlaAotFunctionNoOrcTest, ExecutesSharedObject) {
  ASSERT_OK_AND_ASSIGN(std::string hlo_path, GetAotTestDataPath(absl::StrCat(
                                                 "hlos/", GetParam(), ".hlo")));
  std::string hlo_text;
  ASSERT_OK(tsl::ReadFileToString(tsl::Env::Default(), hlo_path, &hlo_text));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> args,
                       MakeFakeArguments(module.get()));

  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadAotArtifact(absl::StrCat(GetParam(), "_so_aot")));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XlaAotFunction> function,
      XlaAotFunction::Create(proto, LoadFunctionLibraryWithSharedObject));
  std::optional<ProgramShape> program_shape =
      function->executable()->program_shape();
  ASSERT_TRUE(program_shape.has_value());

  ASSERT_EQ(function->num_args(), args.size());
  for (size_t i = 0; i < args.size(); ++i) {
    const Shape& param_shape = program_shape->parameters(i);
    if (args[i].shape().layout() != param_shape.layout()) {
      args[i] = args[i].Relayout(param_shape.layout());
    }
    ASSERT_EQ(function->arg_size(i), args[i].size_bytes());
    function->set_arg_data(i, args[i].untyped_data());
  }
  ASSERT_OK(function->Execute());

  HloEvaluator evaluator;
  ASSERT_OK_AND_ASSIGN(Literal expected, evaluator.Evaluate(*module, args));

  size_t result_index = 0;
  ShapeUtil::ForEachLeafShape(
      program_shape->result(),
      [&](const Shape& subshape, const ShapeIndex& index) {
        ASSERT_LT(result_index, function->num_results());
        ASSERT_EQ(function->result_size(result_index),
                  ShapeUtil::ByteSizeOf(subshape));
        BorrowingLiteral actual(
            static_cast<const char*>(function->result_data(result_index)),
            subshape);
        EXPECT_TRUE(LiteralTestUtil::Near(LiteralSlice(expected, index), actual,
                                          ErrorSpec{1e-4, 1e-4}))
            << "result " << index.ToString();
        ++result_index;
      });
  EXPECT_EQ(result_index, function->num_results());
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
