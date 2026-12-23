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
#include "absl/base/log_severity.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/log_entry.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_sink_registry.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/client/client_library.h"
#include "xla/client/executable_build_options.h"
#include "xla/client/local_client.h"
#include "xla/executable_run_options.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/cpu_aot_loader.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/service/cpu/orc_function_library_loader.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/service/platform_util.h"
#include "xla/service/shaped_buffer.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/path.h"

namespace xla {
namespace xla_compile {
namespace {

using ::testing::StartsWith;

class XlaCompileTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (UseSharedObject() && !cpu::SharedObjectFunctionLibrary::IsSupported()) {
      GTEST_SKIP()
          << "Shared objects are only supported on Linux x86-64 and aarch64";
    }
  }

  bool UseSharedObject() const { return GetParam(); }

  std::string ArtifactPath(absl::string_view base_name) const {
    return tsl::io::JoinPath(
        tsl::testing::XlaSrcRoot(), "service",
        absl::StrCat(base_name, UseSharedObject() ? "_so" : ""));
  }

  cpu::FunctionLibraryLoader GetFunctionLibraryLoader() const {
    return UseSharedObject() ? cpu::LoadFunctionLibraryWithSharedObject
                             : cpu::LoadFunctionLibraryWithOrc;
  }
};

TEST_P(XlaCompileTest, LoadCpuExecutable) {
  std::string serialized_aot_result;
  ASSERT_OK(tsl::ReadFileToString(
      tsl::Env::Default(), ArtifactPath("xla_aot_compile_test_cpu_executable"),
      &serialized_aot_result));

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
  std::unique_ptr<LocalExecutable> local_executable;
  if (UseSharedObject()) {
    ASSERT_OK_AND_ASSIGN(
        auto aot_result,
        cpu::CpuAotLoader::LoadAotCompilationResult(
            serialized_aot_result, GetFunctionLibraryLoader()));
    ASSERT_OK_AND_ASSIGN(
        local_executable,
        client->Load(std::move(aot_result), executable_build_options));
  } else {
    ASSERT_OK_AND_ASSIGN(
        local_executable,
        client->Load(serialized_aot_result, executable_build_options));
  }

  // Run loaded excutable.
  Literal input1 = LiteralUtil::CreateR1<double>({0.0f, 1.0f, 2.0f});
  Literal input2 = LiteralUtil::CreateR1<double>({1.0f, 2.0f, 4.0f});
  ASSERT_OK_AND_ASSIGN(
      ScopedShapedBuffer array1,
      client->LiteralToShapedBuffer(input1, client->default_device_ordinal()));
  ASSERT_OK_AND_ASSIGN(
      ScopedShapedBuffer array2,
      client->LiteralToShapedBuffer(input2, client->default_device_ordinal()));
  ExecutableRunOptions executable_run_options;
  executable_run_options.set_allocator(client->backend().memory_allocator());
  ASSERT_OK_AND_ASSIGN(
      ScopedShapedBuffer result,
      local_executable->Run(
          absl::Span<const ShapedBuffer* const>{&array1, &array2},
          executable_run_options));

  ASSERT_OK_AND_ASSIGN(Literal output, client->ShapedBufferToLiteral(result));
  Literal expected = LiteralUtil::CreateR1<double>({1.0f, 3.0f, 6.0f});
  EXPECT_EQ(expected, output);
}

TEST_P(XlaCompileTest, LoadAotResultWithDefinedTargetFeatures) {
  std::string serialized_aot_result;
  ASSERT_OK(tsl::ReadFileToString(
      tsl::Env::Default(),
      ArtifactPath("xla_aot_compile_test_cpu_executable_with_target_config"),
      &serialized_aot_result));

  ASSERT_OK_AND_ASSIGN(auto result,
                       cpu::CpuAotLoader::LoadAotCompilationResult(
                           serialized_aot_result, GetFunctionLibraryLoader()));
  const auto& proto =
      static_cast<cpu::CpuAotCompilationResult*>(result.get())->proto();
  EXPECT_EQ(proto.has_shared_object(), UseSharedObject());
  const auto& opts = proto.target_machine_options();

  if (cpu::IrCompiler::HostMsanEnabled()) {
    // Under msan, xla_aot_compile_cpu instruments the generated code, which
    // appends the workarounds from IrCompiler::MsanTargetFeatureOverrides.
    EXPECT_THAT(opts.features(), StartsWith("+avx2,+fma"));
  } else {
    EXPECT_EQ(opts.features(), "+avx2,+fma");
  }
}

TEST_P(XlaCompileTest, LoadAotResultWithTuningOptions) {
  std::string serialized_aot_result;
  ASSERT_OK(tsl::ReadFileToString(
      tsl::Env::Default(),
      ArtifactPath("xla_aot_compile_test_cpu_executable_with_target_config"),
      &serialized_aot_result));

  xla::cpu::CompilationResultProto proto;
  ASSERT_TRUE(proto.ParseFromString(serialized_aot_result));
  std::string features = proto.target_machine_options().features();
  proto.mutable_target_machine_options()->set_features(
      features + ",+prefer-no-scatter,+fast-gather");

  class TuningOptionsLogSink : public absl::LogSink {
   public:
    void Send(const absl::LogEntry& entry) override {
      if (entry.log_severity() == absl::LogSeverity::kError) {
        std::string message(entry.text_message());
        if (message.find("Target machine feature +prefer-no-scatter") !=
                std::string::npos ||
            message.find("Target machine feature +fast-gather") !=
                std::string::npos) {
          has_unexpected_error_ = true;
        }
      }
    }
    bool has_unexpected_error() const { return has_unexpected_error_; }

   private:
    bool has_unexpected_error_ = false;
  };

  TuningOptionsLogSink sink;
  absl::AddLogSink(&sink);
  auto cleanup = absl::MakeCleanup([&sink] { absl::RemoveLogSink(&sink); });

  ASSERT_OK_AND_ASSIGN(auto result, cpu::CpuAotLoader::LoadAotCompilationResult(
                                        proto, GetFunctionLibraryLoader()));
  EXPECT_FALSE(sink.has_unexpected_error());
}

INSTANTIATE_TEST_SUITE_P(XlaCompileTestSuite, XlaCompileTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "SharedObject" : "Orc";
                         });

}  // namespace
}  // namespace xla_compile
}  // namespace xla
