/* Copyright 2022 The OpenXLA Authors.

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

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/client/client_library.h"
#include "xla/client/executable_build_options.h"
#include "xla/client/local_client.h"
#include "xla/error_spec.h"
#include "xla/executable_run_options.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/compiled_module.h"
#include "xla/service/cpu/cpu_aot_loader.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/service/platform_util.h"
#include "xla/service/shaped_buffer.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/env.h"
#include "tsl/platform/path.h"

namespace xla {
namespace xla_compile {
namespace {

class XlaCompileStablehloTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (GetParam() && !cpu::SharedObjectFunctionLibrary::IsSupported()) {
      GTEST_SKIP()
          << "Shared objects are only supported on Linux x86-64 and aarch64";
    }
  }
};

TEST_P(XlaCompileStablehloTest, LoadCpuExecutable) {
  const bool use_shared_object = GetParam();
  std::string path = tsl::io::JoinPath(
      tsl::testing::XlaSrcRoot(), "service",
      use_shared_object ? "xla_aot_compile_stablehlo_test_cpu_executable_so"
                        : "xla_aot_compile_stablehlo_test_cpu_executable");
  std::string serialized_aot_result;
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), path, &serialized_aot_result));

  // Get a LocalClient
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       PlatformUtil::GetPlatform("Host"));
  if (platform->VisibleDeviceCount() <= 0) {
    EXPECT_TRUE(false) << "CPU platform has no visible devices.";
  }
  LocalClientOptions local_client_options;
  local_client_options.set_platform(platform);
  ASSERT_OK_AND_ASSIGN(
      LocalClient * client,
      ClientLibrary::GetOrCreateLocalClient(local_client_options));

  // Load from AOT result.
  ExecutableBuildOptions executable_build_options;
  absl::StatusOr<std::unique_ptr<LocalExecutable>> local_executable_or_status;
  if (use_shared_object) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<CompiledModule> aot_result,
        cpu::CpuAotLoader::LoadAotCompilationResult(
            serialized_aot_result, cpu::LoadFunctionLibraryWithSharedObject));
    local_executable_or_status =
        client->Load(std::move(aot_result), executable_build_options);
  } else {
    local_executable_or_status =
        client->Load(serialized_aot_result, executable_build_options);
  }
  if (!local_executable_or_status.ok()) {
    EXPECT_EQ(local_executable_or_status.status().code(),
              absl::StatusCode::kInvalidArgument);

    EXPECT_THAT(local_executable_or_status.status().message(),
                ::testing::HasSubstr("Failed to load XLA:CPU AOT result."));
    return;
  }

  std::unique_ptr<LocalExecutable> local_executable =
      std::move(local_executable_or_status.value());

  // Run loaded excutable.
  auto alpha_literal = xla::LiteralUtil::CreateR0<float>(3.14f);
  auto x_literal = xla::LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f});
  auto y_literal =
      xla::LiteralUtil::CreateR1<float>({10.5f, 20.5f, 30.5f, 40.5f});
  ASSERT_OK_AND_ASSIGN(ScopedShapedBuffer alpha,
                       client->LiteralToShapedBuffer(
                           alpha_literal, client->default_device_ordinal()));
  ASSERT_OK_AND_ASSIGN(ScopedShapedBuffer x,
                       client->LiteralToShapedBuffer(
                           x_literal, client->default_device_ordinal()));
  ASSERT_OK_AND_ASSIGN(ScopedShapedBuffer y,
                       client->LiteralToShapedBuffer(
                           y_literal, client->default_device_ordinal()));
  ExecutableRunOptions executable_run_options;
  executable_run_options.set_allocator(client->backend().memory_allocator());
  ASSERT_OK_AND_ASSIGN(
      ScopedShapedBuffer axpy_result,
      local_executable->Run({&alpha, &x, &y}, executable_run_options));

  ASSERT_OK_AND_ASSIGN(Literal axpy_result_literal,
                       client->ShapedBufferToLiteral(axpy_result));
  xla::LiteralTestUtil::ExpectR1Near<float>({13.64f, 26.78f, 39.92f, 53.06f},
                                            axpy_result_literal,
                                            xla::ErrorSpec(0.01f));
}

INSTANTIATE_TEST_SUITE_P(XlaCompileStablehloTestSuite, XlaCompileStablehloTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "SharedObject" : "Orc";
                         });

}  // namespace
}  // namespace xla_compile
}  // namespace xla
