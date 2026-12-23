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

#include "xla/backends/cpu/lite_aot/xla_aot_function.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/lite_aot/tests/add_aot_example_lib.h"
#include "xla/backends/cpu/lite_aot/tests/aot_test_util.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

#ifdef ABSL_HAVE_MEMORY_SANITIZER
#include <sanitizer/msan_interface.h>
#endif

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;

class XlaAotFunctionLoaderTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (UseSharedObject() && !SharedObjectFunctionLibrary::IsSupported()) {
      GTEST_SKIP()
          << "Shared objects are only supported on Linux x86-64 and aarch64";
    }
  }

  bool UseSharedObject() const { return GetParam(); }

  absl::StatusOr<CompilationResultProto> ReadArtifact(
      absl::string_view base_name) const {
    return ReadAotArtifact(
        absl::StrCat(base_name, UseSharedObject() ? "_so_aot" : "_aot"));
  }

  absl::StatusOr<std::unique_ptr<XlaAotFunction>> CreateAotFunction(
      CompilationResultProto proto) const {
    if (UseSharedObject()) {
      return XlaAotFunction::Create(std::move(proto),
                                    LoadFunctionLibraryWithSharedObject);
    }
    return XlaAotFunction::Create(std::move(proto));
  }

  absl::StatusOr<std::unique_ptr<XlaAotFunction>> CreateAotFunction(
      CompilationResultProto proto, std::vector<std::string> arg_names,
      std::vector<std::string> result_names) const {
    if (UseSharedObject()) {
      return XlaAotFunction::Create(
          std::move(proto), LoadFunctionLibraryWithSharedObject,
          std::move(arg_names), std::move(result_names));
    }
    return XlaAotFunction::Create(std::move(proto), std::move(arg_names),
                                  std::move(result_names));
  }
};
TEST(XlaAotFunctionTest, TestExampleLoadingModelFromLibrary) {
  ASSERT_OK_AND_ASSIGN(auto aot_function, xla::cpu::GetAddAotFunction());

  alignas(xla::cpu::Align()) float a = 1.0f;
  alignas(xla::cpu::Align()) float b = 2.0f;

  aot_function->set_arg_data(0, &a);
  aot_function->set_arg_data(1, &b);

  EXPECT_EQ(aot_function->arg_size(0), sizeof(float));
  EXPECT_EQ(aot_function->arg_size(1), sizeof(float));
  EXPECT_EQ(aot_function->result_size(0), sizeof(float));

  ASSERT_OK(aot_function->Execute());

  EXPECT_EQ(*static_cast<float*>(aot_function->result_data(0)), 3.0f);
}

TEST_P(XlaAotFunctionLoaderTest, TestManualModelLoading) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto, ReadArtifact("dot"));
  ASSERT_OK_AND_ASSIGN(auto aot_function, CreateAotFunction(std::move(proto)));

  // 3x4 matrix
  alignas(xla::cpu::Align()) float a[] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                          1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  // 4x5 matrix
  alignas(xla::cpu::Align()) float b[] = {
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

  aot_function->set_arg_data(0, &a);
  aot_function->set_arg_data(1, &b);

  EXPECT_EQ(aot_function->arg_size(0), 12 * sizeof(float));
  EXPECT_EQ(aot_function->arg_size(1), 20 * sizeof(float));
  EXPECT_EQ(aot_function->result_size(0), 15 * sizeof(float));

  ASSERT_OK(aot_function->Execute());

  for (int i = 0; i < 15; ++i) {
    EXPECT_EQ(static_cast<float*>(aot_function->result_data(0))[i], 4.0f);
  }
}

TEST_P(XlaAotFunctionLoaderTest, MsanTracksPoisonThroughAotKernel) {
#ifndef ABSL_HAVE_MEMORY_SANITIZER
  GTEST_SKIP() << "This test requires an MSan build";
#else
  if constexpr (tsl::kIsOpenSource) {
    GTEST_SKIP() << "xla_aot_compile_cpu doesn't instrument the AOT kernels "
                    "in open source";
  }
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto, ReadArtifact("add"));
  ASSERT_OK_AND_ASSIGN(auto aot_function, CreateAotFunction(std::move(proto)));

  alignas(xla::cpu::Align()) float a = 1.0f;
  alignas(xla::cpu::Align()) float b = 10.0f;
  aot_function->set_arg_data(0, &a);
  aot_function->set_arg_data(1, &b);
  auto* result = static_cast<float*>(aot_function->result_data(0));

  ASSERT_OK(aot_function->Execute());
  EXPECT_EQ(__msan_test_shadow(result, sizeof(float)), -1);
  EXPECT_EQ(*result, 11.0f);

  // Unlike __msan_poison, __msan_allocated_memory also sets the origin.
  __msan_allocated_memory(&a, sizeof(a));
  ASSERT_OK(aot_function->Execute());
  EXPECT_EQ(__msan_test_shadow(result, sizeof(float)), 0);
  if (__msan_get_track_origins() > 0) {
    EXPECT_NE(__msan_get_origin(result), 0u);
  }
#endif
}

TEST_P(XlaAotFunctionLoaderTest, TestErrorPropagation) {
  if constexpr (!tsl::kIsDebugBuild) {
    GTEST_SKIP() << "Skipping test in optimized mode because XLA:CPU won't "
                    "check for the alignment error.";
  }
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto, ReadArtifact("add"));
  ASSERT_OK_AND_ASSIGN(auto aot_function, CreateAotFunction(std::move(proto)));

  // We don't align data which is incompatible with XLA:CPU and returns an error
  // in debug mode.
  float a = 1.0f;
  float b = 2.0f;

  aot_function->set_arg_data(0, &a);
  aot_function->set_arg_data(1, &b);

  EXPECT_THAT(aot_function->Execute(), StatusIs(absl::StatusCode::kInternal));
}

TEST_P(XlaAotFunctionLoaderTest, TestUserSetInputOutputNames) {
  std::vector<std::string> arg_names = {"arg0", "arg1"};
  std::vector<std::string> result_names = {"add", "multiply"};
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadArtifact("multiple_outputs"));
  ASSERT_OK_AND_ASSIGN(auto aot_function,
                       CreateAotFunction(std::move(proto), std::move(arg_names),
                                         std::move(result_names)));

  alignas(xla::cpu::Align()) float a = 1.0f;
  alignas(xla::cpu::Align()) float b = 2.0f;

  aot_function->set_arg_data("arg0", &a);
  aot_function->set_arg_data("arg1", &b);

  EXPECT_EQ(aot_function->arg_size("arg0"), aot_function->arg_size(0));
  EXPECT_EQ(aot_function->arg_size("arg1"), aot_function->arg_size(1));
  EXPECT_EQ(aot_function->result_size("add"), aot_function->result_size(0));
  EXPECT_EQ(aot_function->result_size("multiply"),
            aot_function->result_size(1));

  EXPECT_OK(aot_function->Execute());

  EXPECT_EQ(aot_function->result_data("add"), aot_function->result_data(0));
  EXPECT_EQ(aot_function->result_data("multiply"),
            aot_function->result_data(1));

  EXPECT_EQ(*static_cast<float*>(aot_function->result_data("add")), 3.0f);
  EXPECT_EQ(*static_cast<float*>(aot_function->result_data("multiply")), 2.0f);
}

TEST_P(XlaAotFunctionLoaderTest, TestSetInputOutputNamesInferredFromHlo) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto proto,
                       ReadArtifact("multiple_outputs"));
  ASSERT_OK_AND_ASSIGN(auto aot_function, CreateAotFunction(std::move(proto)));

  alignas(xla::cpu::Align()) float a = 1.0f;
  alignas(xla::cpu::Align()) float b = 2.0f;

  aot_function->set_arg_data("arg0", &a);
  aot_function->set_arg_data("arg1", &b);

  EXPECT_EQ(aot_function->arg_size("arg0"), aot_function->arg_size(0));
  EXPECT_EQ(aot_function->arg_size("arg1"), aot_function->arg_size(1));
  EXPECT_EQ(aot_function->result_size("tuple_0"), aot_function->result_size(0));
  EXPECT_EQ(aot_function->result_size("tuple_1"), aot_function->result_size(1));

  EXPECT_OK(aot_function->Execute());

  EXPECT_EQ(aot_function->result_data("tuple_0"), aot_function->result_data(0));
  EXPECT_EQ(aot_function->result_data("tuple_1"), aot_function->result_data(1));

  EXPECT_EQ(*static_cast<float*>(aot_function->result_data("tuple_0")), 3.0f);
  EXPECT_EQ(*static_cast<float*>(aot_function->result_data("tuple_1")), 2.0f);
}

INSTANTIATE_TEST_SUITE_P(XlaAotFunctionLoaderTestSuite,
                         XlaAotFunctionLoaderTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "SharedObject" : "Orc";
                         });

TEST(XlaAotFunctionTest, TestDuplicateArgumentNames) {
  std::vector<std::string> arg_names = {"arg0", "arg0"};
  std::vector<std::string> result_names = {"add", "multiply"};
  ASSERT_OK_AND_ASSIGN(xla::cpu::CompilationResultProto proto,
                       ReadAotArtifact("multiple_outputs_aot"));
  EXPECT_THAT(
      xla::cpu::XlaAotFunction::Create(std::move(proto), std::move(arg_names),
                                       std::move(result_names)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Argument names must be unique")));
}

TEST(XlaAotFunctionTest, TestDuplicateResultNames) {
  std::vector<std::string> arg_names = {"arg0", "arg1"};
  std::vector<std::string> result_names = {"add", "add"};
  ASSERT_OK_AND_ASSIGN(xla::cpu::CompilationResultProto proto,
                       ReadAotArtifact("multiple_outputs_aot"));
  EXPECT_THAT(
      xla::cpu::XlaAotFunction::Create(std::move(proto), std::move(arg_names),
                                       std::move(result_names)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Result names must be unique")));
}

}  // namespace
}  // namespace xla::cpu
