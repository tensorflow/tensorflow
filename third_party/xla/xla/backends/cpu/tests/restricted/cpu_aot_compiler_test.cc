/* Copyright 2025 The OpenXLA Authors.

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

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "llvm/ADT/StringMap.h"  // IWYU pragma: keep
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/codegen/cpu_features.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/shared_object_linker.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/cpu_aot_loader.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/service/cpu/orc_function_library_loader.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/service/cpu/test_target_triple_helper.h"
#include "xla/service/executable.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/restricted/hlo_runner_legacy.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/restricted/hlo_test_base_legacy.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla.pb.h"

namespace xla {
namespace cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::IsSupersetOf;
using ::testing::Not;

class CpuAotCompilerTest : public HloTestBaseLegacy {
 protected:
  absl::StatusOr<std::string> CompileScalarAddAot(bool sanitize_memory,
                                                  int track_origins = 0) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(R"(
      ENTRY main {
        p = s32[] parameter(0)
        ROOT add = s32[] add(p, p)
      })"));
    CpuAotCompilationOptions aot_options(
        kTargetTripleForHost, kTargetCpuForHost, /*features=*/"",
        /*entry_point_name=*/"entry",
        CpuAotCompilationOptions::RelocationModel::BigPic);
    aot_options.set_sanitize_memory(sanitize_memory);
    aot_options.set_sanitize_memory_track_origins(track_origins);
    ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<CompiledModule>> aot_results,
                     backend().compiler()->CompileAheadOfTime(std::move(module),
                                                              aot_options));
    if (aot_results.size() != 1) {
      return absl::InternalError(
          absl::StrCat("Expected 1 AOT result, got ", aot_results.size()));
    }
    return aot_results[0]->SerializeAsString();
  }

  absl::StatusOr<Literal> ExecuteScalarAdd(
      std::unique_ptr<Executable> executable, int32_t input_value) {
    std::unique_ptr<OpaqueExecutable> wrapped =
        test_runner_as_hlo_runner().WrapExecutable(std::move(executable));
    Literal input = LiteralUtil::CreateR0<int32_t>(input_value);
    return test_runner_as_hlo_runner().ExecuteWithExecutable(wrapped.get(),
                                                             {&input});
  }
};

// Whether this build can compile for `triple`. OSS builds only link the LLVM
// backend for the host's architecture, unless they cross-compile.
bool IsLlvmTargetAvailable(absl::string_view triple) {
  IrCompiler::InitializeTargets();
  std::string error;
  return llvm::TargetRegistry::lookupTarget(
             llvm::Triple(llvm::StringRef(triple)), error) != nullptr;
}

class CpuAotExecutionTest : public CpuAotCompilerTest,
                            public ::testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    CpuAotCompilerTest::SetUp();
    if (GetParam() && !SharedObjectFunctionLibrary::IsSupported()) {
      GTEST_SKIP()
          << "Shared objects are only supported on Linux x86-64 and aarch64";
    }
  }
};

// Separate from cpu_compiler_test.cc because we have to use HloTestBaseLegacy
// to get the HloRunnerLegacy since HloRunnerAgnosticTestBase doesn't support
// AOT compilation.
// TODO(basioli): Unify this test with the gpu_compiler one.
TEST_P(CpuAotExecutionTest, AheadOfTimeCompilation) {
  const bool use_shared_object = GetParam();
  constexpr absl::string_view kHloAdd1 = R"(
add1 {
  p = s32[] parameter(0)
  c = s32[] constant(1)
  ROOT a = s32[] add(p, c)
}

ENTRY e {
  p = s32[] parameter(0)
  ROOT r = s32[] fusion(p), kind=kLoop, calls=add1
})";

  constexpr absl::string_view kHloAdd2 = R"(
add2 {
  p = s32[] parameter(0)
  c = s32[] constant(2)
  ROOT a = s32[] add(p, c)
}

ENTRY e {
  p = s32[] parameter(0)
  ROOT r = s32[] fusion(p), kind=kLoop, calls=add2
})";

  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  auto aot_options = std::make_unique<CpuAotCompilationOptions>(
      /*triple=*/kTargetTripleForHost, /*cpu_name=*/kTargetCpuForHost,
      /*features=*/"",
      /*entry_point_name=*/"entry",
      /*relocation_model=*/
      use_shared_object ? CpuAotCompilationOptions::RelocationModel::SmallPic
                        : CpuAotCompilationOptions::RelocationModel::BigPic);
  aot_options->set_executor(stream_exec);
  aot_options->set_sanitize_memory(IrCompiler::HostMsanEnabled());
  aot_options->set_sanitize_memory_track_origins(
      IrCompiler::HostMsanTrackOrigins());

  auto test = [this, compiler, use_shared_object,
               aot_options = std::move(aot_options)](
                  absl::string_view test_name, absl::string_view hlo, int input,
                  int expected_result) {
    SCOPED_TRACE(test_name);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler->CompileAheadOfTime(std::move(module), *aot_options));

    ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                         aot_results[0]->SerializeAsString());
    if (IrCompiler::HostMsanEnabled()) {
      EXPECT_TRUE(absl::StrContains(serialized_aot_result, "__msan_"));
    }
    std::unique_ptr<CompiledModule> aot_result;
    if (use_shared_object) {
      CompilationResultProto proto;
      ASSERT_TRUE(proto.ParseFromString(serialized_aot_result));
      ASSERT_OK_AND_ASSIGN(
          SharedObjectProto shared_object,
          LinkSharedObject(
              proto.object_files(),
              absl::AnySpan<const std::string>(proto.compiled_symbols(),
                                               &SymbolProto::name),
              proto.target_machine_options().triple(),
              /*allow_msan_symbols=*/IrCompiler::HostMsanEnabled()));
      *proto.mutable_shared_object() = std::move(shared_object);
      ASSERT_OK_AND_ASSIGN(aot_result,
                           CpuAotLoader::LoadAotCompilationResult(
                               proto, LoadFunctionLibraryWithSharedObject));
    } else {
      ASSERT_OK_AND_ASSIGN(aot_result, compiler->LoadAotCompilationResult(
                                           serialized_aot_result));
    }

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                         std::move(*aot_result).LoadExecutable());
    std::unique_ptr<OpaqueExecutable> wrapped_executable =
        test_runner_as_hlo_runner().WrapExecutable(std::move(executable));

    const xla::Literal literal_input =
        xla::LiteralUtil::CreateR0<int32_t>(input);
    const xla::Literal literal_expected_result =
        xla::LiteralUtil::CreateR0<int32_t>(expected_result);

    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner_as_hlo_runner().ExecuteWithExecutable(
                             wrapped_executable.get(), {&literal_input}));

    EXPECT_TRUE(LiteralTestUtil::Equal(result, literal_expected_result));
  };

  test("Test kHloAdd1", kHloAdd1, 1, 2);
  test("Test kHloAdd2", kHloAdd2, 1, 3);
}

INSTANTIATE_TEST_SUITE_P(CpuAotExecutionTestSuite, CpuAotExecutionTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "SharedObject" : "Orc";
                         });

TEST_F(CpuAotCompilerTest,
       ExportedExecutableTargetMachineOptionsMatchTheCompilationMachine) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  a_plus_b = f32[] add(a, b)
  ROOT result = f32[] add(a_plus_b, b)
})";

  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(module_string));

  xla::Compiler::CompileOptions compile_options;
  ASSERT_OK_AND_ASSIGN(
      hlo_module, compiler->RunHloPasses(std::move(hlo_module), stream_exec,
                                         compile_options));

  ASSERT_OK_AND_ASSIGN(auto executable,
                       compiler->RunBackend(std::move(hlo_module), stream_exec,
                                            compile_options));

  ASSERT_OK_AND_ASSIGN(auto aot_result, compiler->Export(executable.get()));

  CpuAotCompilationResult* cpu_aot_result =
      absl::down_cast<CpuAotCompilationResult*>(aot_result.get());
  ASSERT_NE(cpu_aot_result, nullptr);

  EXPECT_EQ(
      llvm::Triple(cpu_aot_result->proto().target_machine_options().triple())
          .getArchName(),
      llvm::Triple(kTargetTripleForHost).getArchName());

  auto host_machine_features = llvm::sys::getHostCPUFeatures();

  for (const auto& [feature, supported] : host_machine_features) {
    if (supported && absl::StartsWith(feature, "avx512")) {
      host_machine_features["prefer-no-scatter"] = true;
      host_machine_features["prefer-no-gather"] = true;
    }
  }

  for (const auto& feature : absl::StrSplit(
           cpu_aot_result->proto().target_machine_options().features(), ',')) {
    if (feature[0] == '+') {
      EXPECT_TRUE(host_machine_features[feature.substr(1)]);
    } else {
      EXPECT_EQ(feature[0], '-');
      // On some architectures, we disable features - like "sve" on AArch64
      // depending on the max isa. Once a cpp encapsulation of target options
      // lands we can remove this hack.
      auto xla_cpu_max_isa =
          CpuFeatureFromString(GetDebugOptionsFromFlags().xla_cpu_max_isa());
      EXPECT_FALSE(
          host_machine_features[feature.substr(1)] &&
          (xla_cpu_max_isa &&
           ShouldEnableCpuFeature(feature.substr(1), xla_cpu_max_isa.value())));
    }
  }
}

TEST_F(CpuAotCompilerTest,
       ExportedExecutableTargetMachineOptionsMatchTheOptionsSetInTargetConfig) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  a_plus_b = f32[] add(a, b)
  ROOT result = f32[] add(a_plus_b, b)
})";

  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(module_string));

  xla::Compiler::CompileOptions compile_options;
  TargetMachineOptions target_machine_options(
      kTargetTripleForHost, kTargetCpuForHost, "+foo-feature,-bar-feature");
  compile_options.cpu_target_config.emplace(target_machine_options);

  ASSERT_OK_AND_ASSIGN(
      hlo_module, compiler->RunHloPasses(std::move(hlo_module), stream_exec,
                                         compile_options));

  ASSERT_OK_AND_ASSIGN(auto executable,
                       compiler->RunBackend(std::move(hlo_module), stream_exec,
                                            compile_options));

  ASSERT_OK_AND_ASSIGN(auto aot_result, compiler->Export(executable.get()));

  CpuAotCompilationResult* cpu_aot_result =
      absl::down_cast<CpuAotCompilationResult*>(aot_result.get());
  ASSERT_NE(cpu_aot_result, nullptr);

  EXPECT_EQ(
      llvm::Triple(cpu_aot_result->proto().target_machine_options().triple())
          .getArchName(),
      llvm::Triple(kTargetTripleForHost).getArchName());

  std::vector<absl::string_view> aot_result_features = absl::StrSplit(
      cpu_aot_result->proto().target_machine_options().features(), ',');

  EXPECT_EQ(aot_result_features.size(), 2);
  EXPECT_EQ(aot_result_features[0], "+foo-feature");
  EXPECT_EQ(aot_result_features[1], "-bar-feature");
}

// Compiles with msan for targets that need LLVM workarounds, if the build can
// compile for them. Does not run the generated code, so it runs in all builds.
TEST_F(CpuAotCompilerTest, AheadOfTimeCompilationWithMsan) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  ROOT add = f32[64] add(p0, p1)
})";

  struct TestCase {
    absl::string_view triple;
    absl::string_view cpu;
    absl::string_view expected_override;  // Empty if none.
  };
  constexpr TestCase kTestCases[] = {
      {"x86_64-unknown-linux-gnu", "haswell", "-avx2"},
      {"x86_64-unknown-linux-gnu", "sapphirerapids", ""},
      {"aarch64-unknown-linux-gnu", "neoverse-v2", "-sve"},
  };

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  for (const TestCase& test_case : kTestCases) {
    if (!IsLlvmTargetAvailable(test_case.triple)) {
      continue;
    }
    SCOPED_TRACE(absl::StrCat(test_case.triple, " ", test_case.cpu));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo));
    CpuAotCompilationOptions aot_options(
        std::string(test_case.triple), std::string(test_case.cpu),
        /*features=*/"", /*entry_point_name=*/"entry",
        CpuAotCompilationOptions::RelocationModel::BigPic);
    aot_options.set_sanitize_memory(true);

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler->CompileAheadOfTime(std::move(module), aot_options));
    ASSERT_EQ(aot_results.size(), 1);

    ASSERT_OK_AND_ASSIGN(std::string serialized,
                         aot_results[0]->SerializeAsString());
    // Only instrumented functions call __msan_warning*.
    EXPECT_TRUE(absl::StrContains(serialized, "__msan_warning"));
    EXPECT_TRUE(
        absl::StrContains(serialized, "__xla_cpu_runtime_emutls_get_address"));

    auto* cpu_aot_result =
        absl::down_cast<CpuAotCompilationResult*>(aot_results[0].get());
    EXPECT_TRUE(cpu_aot_result->proto().has_sanitizer_options());
    EXPECT_TRUE(cpu_aot_result->proto().sanitizer_options().msan_enabled());
    EXPECT_EQ(cpu_aot_result->proto().sanitizer_options().msan_track_origins(),
              0);
    std::vector<absl::string_view> features = absl::StrSplit(
        cpu_aot_result->proto().target_machine_options().features(), ',');
    if (test_case.expected_override.empty()) {
      EXPECT_THAT(features, Not(Contains("-avx2")));
      EXPECT_THAT(features, Not(Contains("-sve")));
    } else {
      EXPECT_THAT(features, Contains(test_case.expected_override));
    }
  }
}

TEST(CpuAotCompilationOptionsTest, SanitizeMemoryOptionsAreIndependent) {
  CpuAotCompilationOptions options(
      kTargetTripleForHost, kTargetCpuForHost, /*features=*/"",
      /*entry_point_name=*/"entry",
      CpuAotCompilationOptions::RelocationModel::BigPic);
  EXPECT_FALSE(options.sanitize_memory());
  EXPECT_EQ(options.sanitize_memory_track_origins(), 0);

  options.set_sanitize_memory(true);
  EXPECT_TRUE(options.sanitize_memory());
  EXPECT_EQ(options.sanitize_memory_track_origins(), 0);

  // Origin tracking implies msan, regardless of the order of the setters.
  options.set_sanitize_memory(false);
  options.set_sanitize_memory_track_origins(2);
  EXPECT_TRUE(options.sanitize_memory());
  EXPECT_EQ(options.sanitize_memory_track_origins(), 2);

  options.set_sanitize_memory_track_origins(0);
  options.set_sanitize_memory_track_origins(1);
  options.set_sanitize_memory(false);
  EXPECT_TRUE(options.sanitize_memory());
  EXPECT_EQ(options.sanitize_memory_track_origins(), 1);

  options.set_sanitize_memory_track_origins(0);
  EXPECT_FALSE(options.sanitize_memory());
  EXPECT_EQ(options.sanitize_memory_track_origins(), 0);
}

TEST_F(CpuAotCompilerTest, ExportedExecutableDataLayoutIsNotEmpty) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT result = f32[] add(a, b)
})";

  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(module_string));

  xla::Compiler::CompileOptions compile_options;
  ASSERT_OK_AND_ASSIGN(
      hlo_module, compiler->RunHloPasses(std::move(hlo_module), stream_exec,
                                         compile_options));

  ASSERT_OK_AND_ASSIGN(auto executable,
                       compiler->RunBackend(std::move(hlo_module), stream_exec,
                                            compile_options));

  ASSERT_OK_AND_ASSIGN(auto aot_result, compiler->Export(executable.get()));

  CpuAotCompilationResult* cpu_aot_result =
      absl::down_cast<CpuAotCompilationResult*>(aot_result.get());
  ASSERT_NE(cpu_aot_result, nullptr);

  EXPECT_FALSE(cpu_aot_result->proto().data_layout().empty());
}

class CpuAotLoadExecutableTest : public HloTestBaseLegacy {
 protected:
  // Contains a constant so that an embedded HloProto has a literal to strip.
  static constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[4] parameter(0)
  c = f32[4] constant({1, 2, 3, 4})
  ROOT add = f32[4] add(p, c)
})";

  // Compiles kHlo ahead of time, serializes the result and loads it back.
  absl::StatusOr<std::unique_ptr<CompiledModule>> CompileSerializeAndReload() {
    ABSL_ASSIGN_OR_RETURN(se::Platform * platform,
                     se::PlatformManager::PlatformWithName("host"));
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * stream_exec,
                     platform->ExecutorForDevice(0));
    Compiler* compiler = backend().compiler();

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(kHlo));

    CpuAotCompilationOptions aot_options(
        /*triple=*/kTargetTripleForHost, /*cpu_name=*/kTargetCpuForHost,
        /*features=*/"",
        /*entry_point_name=*/"entry",
        /*relocation_model=*/CpuAotCompilationOptions::RelocationModel::BigPic);
    aot_options.set_executor(stream_exec);

    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler->CompileAheadOfTime(std::move(module), aot_options));
    if (aot_results.size() != 1) {
      return absl::InternalError("Expected exactly one AOT result.");
    }

    ABSL_ASSIGN_OR_RETURN(std::string serialized,
                     aot_results[0]->SerializeAsString());
    return compiler->LoadAotCompilationResult(serialized);
  }

  absl::StatusOr<std::unique_ptr<Executable>> LoadWithEmbedIr(
      bool embed_ir_in_executable) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> loaded,
                     CompileSerializeAndReload());
    ABSL_ASSIGN_OR_RETURN(se::Platform * platform,
                     se::PlatformManager::PlatformWithName("host"));
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * stream_exec,
                     platform->ExecutorForDevice(0));

    DebugOptions debug_options = GetDebugOptionsFromFlags();
    debug_options.set_xla_embed_ir_in_executable(embed_ir_in_executable);
    return std::move(*loaded).LoadExecutable(
        platform->id(), stream_exec->GetDeviceDescription(), debug_options);
  }
};

// The overload without DebugOptions is the one PjRt uses when deserializing.
TEST_F(CpuAotLoadExecutableTest, DoesNotEmbedHloProtoByDefault) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CompiledModule> loaded,
                       CompileSerializeAndReload());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(*loaded).LoadExecutable());
  EXPECT_EQ(executable->hlo_proto(), nullptr);
  EXPECT_EQ(executable->buffer_assignment_proto(), nullptr);
}

TEST_F(CpuAotLoadExecutableTest, DoesNotEmbedHloProtoWhenEmbedIrDisabled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       LoadWithEmbedIr(/*embed_ir_in_executable=*/false));
  EXPECT_EQ(executable->hlo_proto(), nullptr);
  EXPECT_EQ(executable->buffer_assignment_proto(), nullptr);
}

TEST_F(CpuAotLoadExecutableTest, EmbedsStrippedHloProtoWhenEmbedIrEnabled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       LoadWithEmbedIr(/*embed_ir_in_executable=*/true));

  const HloProto* hlo_proto = executable->hlo_proto();
  ASSERT_NE(hlo_proto, nullptr);
  EXPECT_TRUE(hlo_proto->has_hlo_module());
  EXPECT_TRUE(hlo_proto->has_buffer_assignment());
  EXPECT_NE(executable->buffer_assignment_proto(), nullptr);

  int num_literals = 0;
  for (const auto& computation : hlo_proto->hlo_module().computations()) {
    for (const auto& instruction : computation.instructions()) {
      if (!instruction.has_literal()) {
        continue;
      }
      ++num_literals;
      EXPECT_TRUE(instruction.literal().has_shape());
      EXPECT_EQ(instruction.literal().f32s_size(), 0);
    }
  }
  // Guard against the constant being optimized away, which would make the
  // checks above vacuous.
  EXPECT_GT(num_literals, 0);
}

TEST_F(CpuAotLoadExecutableTest, EmbedsHloProtoWhenModuleCompiledWithEmbedIr) {
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));
  Compiler* compiler = backend().compiler();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_embed_ir_in_executable(true);

  CpuAotCompilationOptions aot_options(
      /*triple=*/kTargetTripleForHost, /*cpu_name=*/kTargetCpuForHost,
      /*features=*/"",
      /*entry_point_name=*/"entry",
      /*relocation_model=*/CpuAotCompilationOptions::RelocationModel::BigPic);
  aot_options.set_executor(stream_exec);

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler->CompileAheadOfTime(std::move(module), aot_options));
  ASSERT_EQ(aot_results.size(), 1);
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CompiledModule> loaded,
                       compiler->LoadAotCompilationResult(serialized));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(*loaded).LoadExecutable());
  EXPECT_NE(executable->hlo_proto(), nullptr);
}

TEST_F(CpuAotLoadExecutableTest, EmbedsFullHloProtoWhenDumpingSnapshots) {
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * stream_exec,
                       platform->ExecutorForDevice(0));
  Compiler* compiler = backend().compiler();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config().mutable_debug_options().set_xla_dump_hlo_snapshots(
      true);

  CpuAotCompilationOptions aot_options(
      /*triple=*/kTargetTripleForHost, /*cpu_name=*/kTargetCpuForHost,
      /*features=*/"",
      /*entry_point_name=*/"entry",
      /*relocation_model=*/CpuAotCompilationOptions::RelocationModel::BigPic);
  aot_options.set_executor(stream_exec);

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler->CompileAheadOfTime(std::move(module), aot_options));
  ASSERT_EQ(aot_results.size(), 1);
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CompiledModule> loaded,
                       compiler->LoadAotCompilationResult(serialized));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(*loaded).LoadExecutable());

  ASSERT_TRUE(executable->dumping_snapshot());
  const HloProto* hlo_proto = executable->hlo_proto();
  ASSERT_NE(hlo_proto, nullptr);

  // Literal payloads must be kept so the snapshot can be replayed.
  bool found_payload = false;
  for (const auto& computation : hlo_proto->hlo_module().computations()) {
    for (const auto& instruction : computation.instructions()) {
      if (instruction.has_literal() && instruction.literal().f32s_size() > 0) {
        found_payload = true;
      }
    }
  }
  EXPECT_TRUE(found_payload);
}

// CompileAheadOfTime initializes the LLVM targets itself, so callers can
// cross-compile without initializing them first.
TEST_F(CpuAotCompilerTest, CrossCompiles) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p0 = f32[64] parameter(0)
  ROOT add = f32[64] add(p0, p0)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const std::string triple = llvm::Triple(kTargetTripleForHost).isX86()
                                 ? "aarch64-unknown-linux-gnu"
                                 : "x86_64-unknown-linux-gnu";
  CpuAotCompilationOptions aot_options(
      triple, /*cpu_name=*/"", /*features=*/"", /*entry_point_name=*/"entry",
      CpuAotCompilationOptions::RelocationModel::BigPic);
  absl::StatusOr<std::vector<std::unique_ptr<CompiledModule>>> aot_results =
      backend().compiler()->CompileAheadOfTime(std::move(module), aot_options);
  // Check only after compiling, since checking initializes the targets.
  if (!aot_results.ok() && !IsLlvmTargetAvailable(triple)) {
    GTEST_SKIP() << "This build can't compile for " << triple;
  }
  EXPECT_OK(aot_results);
}

TEST_F(CpuAotCompilerTest, SanitizerOptionsSerializedInProto) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT add = f32[4] add(p0, p1)
})";

  Compiler* compiler = backend().compiler();
  ASSERT_NE(compiler, nullptr);

  auto compile_aot = [&](bool sanitize_memory, int track_origins)
      -> absl::StatusOr<std::unique_ptr<CpuAotCompilationResult>> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(kHlo));
    CpuAotCompilationOptions aot_options(
        kTargetTripleForHost, kTargetCpuForHost, /*features=*/"",
        /*entry_point_name=*/"entry",
        CpuAotCompilationOptions::RelocationModel::BigPic);
    aot_options.set_sanitize_memory(sanitize_memory);
    aot_options.set_sanitize_memory_track_origins(track_origins);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler->CompileAheadOfTime(std::move(module), aot_options));
    if (aot_results.size() != 1) {
      return absl::InternalError(
          absl::StrCat("Expected 1 AOT result, got ", aot_results.size()));
    }
    return std::unique_ptr<CpuAotCompilationResult>(
        absl::down_cast<CpuAotCompilationResult*>(aot_results[0].release()));
  };

  // Uninstrumented AOT compilation leaves sanitizer_options unset.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<CpuAotCompilationResult> cpu_aot_result,
        compile_aot(/*sanitize_memory=*/false, /*track_origins=*/0));
    EXPECT_FALSE(cpu_aot_result->proto().has_sanitizer_options());
  }

  // Instrumented AOT compilation records msan_enabled and msan_track_origins.
  if (!llvm::Triple(kTargetTripleForHost).isRISCV()) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<CpuAotCompilationResult> cpu_aot_result,
        compile_aot(/*sanitize_memory=*/true, /*track_origins=*/2));
    EXPECT_TRUE(cpu_aot_result->proto().has_sanitizer_options());
    EXPECT_TRUE(cpu_aot_result->proto().sanitizer_options().msan_enabled());
    EXPECT_EQ(cpu_aot_result->proto().sanitizer_options().msan_track_origins(),
              2);
  }

  // Invalid msan_track_origins values are rejected at compile time.
  for (int invalid_track_origins : {-1, 3}) {
    EXPECT_THAT(compile_aot(/*sanitize_memory=*/true, invalid_track_origins),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("sanitize_memory_track_origins")));
  }

  // Export records the host's msan settings.
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo));
    se::StreamExecutor* stream_exec = backend().default_stream_executor();
    Compiler::CompileOptions compile_options;
    ASSERT_OK_AND_ASSIGN(module,
                         compiler->RunHloPasses(std::move(module), stream_exec,
                                                compile_options));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Executable> executable,
        compiler->RunBackend(std::move(module), stream_exec, compile_options));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<CompiledModule> aot_result,
                         compiler->Export(executable.get()));
    auto* cpu_aot_result =
        absl::down_cast<CpuAotCompilationResult*>(aot_result.get());
    EXPECT_EQ(cpu_aot_result->proto().has_sanitizer_options(),
              IrCompiler::HostMsanEnabled());
    EXPECT_EQ(cpu_aot_result->proto().sanitizer_options().msan_enabled(),
              IrCompiler::HostMsanEnabled());
    EXPECT_EQ(cpu_aot_result->proto().sanitizer_options().msan_track_origins(),
              IrCompiler::HostMsanTrackOrigins());
  }
}

TEST_F(CpuAotCompilerTest, ExecuteUninstrumentedAotUnderMsan) {
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       CompileScalarAddAot(/*sanitize_memory=*/false));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CompiledModule> loaded,
      backend().compiler()->LoadAotCompilationResult(serialized));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(*loaded).LoadExecutable());
  auto* cpu_executable = absl::down_cast<CpuExecutable*>(executable.get());
  ASSERT_NE(cpu_executable->function_library(), nullptr);
  EXPECT_FALSE(cpu_executable->function_library()->is_msan_instrumented());

  ASSERT_OK_AND_ASSIGN(Literal result,
                       ExecuteScalarAdd(std::move(executable), 21));
  EXPECT_EQ(result, LiteralUtil::CreateR0<int32_t>(42));
}

class CpuAotMsanLoadTest : public CpuAotCompilerTest,
                           public ::testing::WithParamInterface<int> {};

TEST_P(CpuAotMsanLoadTest, RejectsIncompatibleMsanAotArtifactsOnLoad) {
  if (llvm::Triple(kTargetTripleForHost).isRISCV()) {
    GTEST_SKIP() << "MSan is not supported on riscv64.";
  }

  class DummyFunctionLibrary : public FunctionLibrary {
   public:
    absl::StatusOr<void*> ResolveFunction(TypeId, absl::string_view) final {
      return absl::UnimplementedError("unused");
    }
  };

  const int track_origins = GetParam();
  ASSERT_OK_AND_ASSIGN(
      std::string serialized,
      CompileScalarAddAot(/*sanitize_memory=*/true, track_origins));

  // Loading with a null FunctionLibrary (used by AOT codegen to inspect
  // constants) must still succeed regardless of host MSan configuration.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CpuAotCompilationResult> metadata_only,
      CpuAotCompilationResult::FromString(serialized, nullptr));
  EXPECT_OK(std::move(*metadata_only).LoadExecutable());

  // Also exercise CpuAotCompilationResult::LoadExecutable directly (bypassing
  // CpuAotLoader, as XlaCompiledCpuFunctionThunks does).
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CpuAotCompilationResult> direct,
      CpuAotCompilationResult::FromString(
          serialized, std::make_unique<DummyFunctionLibrary>()));

  absl::StatusOr<std::unique_ptr<CompiledModule>> loaded =
      backend().compiler()->LoadAotCompilationResult(serialized);
  if (!IrCompiler::HostMsanEnabled()) {
    EXPECT_THAT(loaded, StatusIs(absl::StatusCode::kFailedPrecondition,
                                 HasSubstr("without MemorySanitizer")));
    EXPECT_THAT(std::move(*direct).LoadExecutable(),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("without MemorySanitizer")));
    return;
  }
  if (IrCompiler::HostMsanTrackOrigins() == 0 && track_origins > 0) {
    const std::string expected_substr =
        absl::StrCat("msan_track_origins=", track_origins);
    EXPECT_THAT(loaded, StatusIs(absl::StatusCode::kFailedPrecondition,
                                 HasSubstr(expected_substr)));
    EXPECT_THAT(std::move(*direct).LoadExecutable(),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr(expected_substr)));
    return;
  }

  EXPECT_OK(std::move(*direct).LoadExecutable());

  ASSERT_OK(loaded);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(**loaded).LoadExecutable());
  auto* cpu_executable = absl::down_cast<CpuExecutable*>(executable.get());
  ASSERT_NE(cpu_executable->function_library(), nullptr);
  EXPECT_TRUE(cpu_executable->function_library()->is_msan_instrumented());
  ASSERT_TRUE(cpu_executable->sanitizer_options().has_value());
  EXPECT_TRUE(cpu_executable->sanitizer_options()->msan_enabled());
  EXPECT_EQ(cpu_executable->sanitizer_options()->msan_track_origins(),
            track_origins);

  ASSERT_OK_AND_ASSIGN(Literal result,
                       ExecuteScalarAdd(std::move(executable), 21));
  EXPECT_EQ(result, LiteralUtil::CreateR0<int32_t>(42));
}

INSTANTIATE_TEST_SUITE_P(MsanTrackOrigins, CpuAotMsanLoadTest,
                         ::testing::Values(0, 1, 2),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrCat("TrackOrigins", info.param);
                         });

TEST_F(CpuAotCompilerTest, F16ConversionsOnGenericX86) {
  if (!llvm::Triple(kTargetTripleForHost).isX86()) {
    GTEST_SKIP() << "Only x86-64 without F16C lowers f16 conversions to "
                    "compiler-rt calls.";
  }
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  a = f16[1024] parameter(0)
  ROOT b = f16[1024] tanh(a)
})";

  CpuAotCompilationOptions aot_options(
      /*triple=*/kTargetTripleForHost, /*cpu_name=*/"x86-64",
      /*features=*/"",
      /*entry_point_name=*/"entry",
      /*relocation_model=*/CpuAotCompilationOptions::RelocationModel::SmallPic);
  aot_options.set_sanitize_memory(IrCompiler::HostMsanEnabled());
  aot_options.set_sanitize_memory_track_origins(
      IrCompiler::HostMsanTrackOrigins());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_aot_emit_shared_object(true);

  Compiler* compiler = backend().compiler();
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler->CompileAheadOfTime(std::move(module), aot_options));
  ASSERT_EQ(aot_results.size(), 1);
  CompilationResultProto proto =
      absl::down_cast<CpuAotCompilationResult*>(aot_results[0].get())->proto();

  std::vector<half> values(1024);
  for (int i = 0; i < values.size(); ++i) {
    values[i] = static_cast<half>(-4.0f + 0.008f * i);
  }
  const Literal argument = LiteralUtil::CreateR1<half>(values);

  auto run = [&](FunctionLibraryLoader loader) -> absl::StatusOr<Literal> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> loaded,
                     CpuAotLoader::LoadAotCompilationResult(proto, loader));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> executable,
                     std::move(*loaded).LoadExecutable());
    std::unique_ptr<OpaqueExecutable> wrapped =
        test_runner_as_hlo_runner().WrapExecutable(std::move(executable));
    return test_runner_as_hlo_runner().ExecuteWithExecutable(wrapped.get(),
                                                             {&argument});
  };

  ASSERT_OK_AND_ASSIGN(Literal orc_result, run(&LoadFunctionLibraryWithOrc));

  // Check against a reference to catch a wrong conversion.
  std::vector<half> expected_values(values.size());
  for (int i = 0; i < values.size(); ++i) {
    expected_values[i] =
        static_cast<half>(std::tanh(static_cast<float>(values[i])));
  }
  const Literal expected = LiteralUtil::CreateR1<half>(expected_values);
  EXPECT_TRUE(
      LiteralTestUtil::Near(expected, orc_result, ErrorSpec{1e-3, 1e-3}));

  // Linking and loading shared objects is only supported on Linux.
  const llvm::Triple host_triple(llvm::sys::getProcessTriple());
  if (host_triple.isOSLinux() && !host_triple.isX32() &&
      host_triple.getArch() == llvm::Triple::x86_64) {
    ASSERT_OK_AND_ASSIGN(
        SharedObjectProto shared_object,
        LinkSharedObject(proto.object_files(),
                         absl::AnySpan<const std::string>(
                             proto.compiled_symbols(), &SymbolProto::name),
                         proto.target_machine_options().triple(),
                         /*allow_msan_symbols=*/IrCompiler::HostMsanEnabled()));
    *proto.mutable_shared_object() = std::move(shared_object);
    EXPECT_THAT(proto.shared_object().imports(),
                IsSupersetOf({"__extendhfsf2", "__truncsfhf2"}));

    ASSERT_OK_AND_ASSIGN(Literal shared_object_result,
                         run(&LoadFunctionLibraryWithSharedObject));
    EXPECT_TRUE(LiteralTestUtil::Near(expected, shared_object_result,
                                      ErrorSpec{1e-3, 1e-3}));
    EXPECT_EQ(shared_object_result, orc_result);
  }
}

}  // namespace
}  // namespace cpu
}  // namespace xla
