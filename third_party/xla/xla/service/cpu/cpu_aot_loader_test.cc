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

// Tests `cpu_aot_loader` helpers without linking ORC.

#include "xla/service/cpu/cpu_aot_loader.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(CpuAotLoaderTest, GetCompiledSymbolsFromProto) {
  SymbolProto kernel;
  kernel.set_name("k");
  kernel.set_function_type_id(SymbolProto::KERNEL);
  SymbolProto comparator;
  comparator.set_name("c");
  comparator.set_function_type_id(SymbolProto::COMPARATOR);

  std::vector<SymbolProto> protos = {kernel, comparator};
  ASSERT_OK_AND_ASSIGN(std::vector<FunctionLibrary::Symbol> symbols,
                       GetCompiledSymbolsFromProto(protos));
  ASSERT_EQ(symbols.size(), 2);
  EXPECT_EQ(symbols[0].name, "k");
  EXPECT_EQ(symbols[0].type_id,
            FunctionLibrary::Sym<FunctionLibrary::Kernel>("k").type_id);
  EXPECT_EQ(symbols[1].name, "c");
  EXPECT_EQ(symbols[1].type_id,
            FunctionLibrary::Sym<FunctionLibrary::Comparator>("c").type_id);
}

TEST(CpuAotLoaderTest, GetCompiledSymbolsFromRepeatedProtoField) {
  CompilationResultProto aot_result_proto;
  SymbolProto* kernel = aot_result_proto.add_compiled_symbols();
  kernel->set_name("k");
  kernel->set_function_type_id(SymbolProto::KERNEL);
  SymbolProto* comparator = aot_result_proto.add_compiled_symbols();
  comparator->set_name("c");
  comparator->set_function_type_id(SymbolProto::COMPARATOR);

  ASSERT_OK_AND_ASSIGN(
      std::vector<FunctionLibrary::Symbol> symbols,
      GetCompiledSymbolsFromProto(aot_result_proto.compiled_symbols()));
  ASSERT_EQ(symbols.size(), 2);
  EXPECT_EQ(symbols[0].name, "k");
  EXPECT_EQ(symbols[0].type_id,
            FunctionLibrary::Sym<FunctionLibrary::Kernel>("k").type_id);
  EXPECT_EQ(symbols[1].name, "c");
  EXPECT_EQ(symbols[1].type_id,
            FunctionLibrary::Sym<FunctionLibrary::Comparator>("c").type_id);
}

TEST(CpuAotLoaderTest, GetCompiledSymbolsFromProtoRejectsUnknownType) {
  SymbolProto unknown;
  unknown.set_name("u");
  unknown.set_function_type_id(SymbolProto::UNKNOWN);

  std::vector<SymbolProto> protos = {unknown};
  EXPECT_THAT(GetCompiledSymbolsFromProto(protos),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Unknown function type id")));
}

absl::StatusOr<CompilationResultProto> MakeMinimalAotResultProto() {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(
          "HloModule test\nENTRY main {\n  ROOT c = f32[] constant(0)\n}"));
  CompilationResultProto aot_result_proto;
  *aot_result_proto.mutable_hlo_module()->mutable_hlo_module() =
      module->ToProto();
  *aot_result_proto.mutable_hlo_module()->mutable_config() =
      module->config().ToProto();
  *aot_result_proto.mutable_target_machine_options() =
      TargetMachineOptions().ToProto();
  return aot_result_proto;
}

TEST(CpuAotLoaderTest, LoadAotCompilationResultRejectsNullFunctionLibrary) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto aot_result_proto,
                       MakeMinimalAotResultProto());

  EXPECT_THAT(
      CpuAotLoader::LoadAotCompilationResult(
          aot_result_proto,
          [](const CompilationResultProto&)
              -> absl::StatusOr<std::unique_ptr<FunctionLibrary>> {
            return nullptr;
          }),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("null FunctionLibrary")));
}

struct SanitizerCompatCase {
  std::string name;
  bool artifact_msan;
  int artifact_track_origins;
  bool host_msan;
  int host_track_origins;
  absl::StatusCode expected_code;
  std::string expected_substr;
};

class ValidateSanitizerOptionsForHostTest
    : public ::testing::TestWithParam<SanitizerCompatCase> {};

TEST_P(ValidateSanitizerOptionsForHostTest, ChecksCompatibility) {
  const SanitizerCompatCase& tc = GetParam();
  CompilationResultProto::SanitizerOptions opts;
  opts.set_msan_enabled(tc.artifact_msan);
  opts.set_msan_track_origins(tc.artifact_track_origins);
  absl::Status status = ValidateSanitizerOptionsForHost(
      opts, {.msan_enabled = tc.host_msan,
             .msan_track_origins = tc.host_track_origins});
  if (tc.expected_code == absl::StatusCode::kOk) {
    EXPECT_THAT(status, IsOk());
  } else {
    EXPECT_THAT(status,
                StatusIs(tc.expected_code, HasSubstr(tc.expected_substr)));
  }
}

INSTANTIATE_TEST_SUITE_P(
    SanitizerCompatMatrix, ValidateSanitizerOptionsForHostTest,
    ::testing::ValuesIn<SanitizerCompatCase>({
        // Uninstrumented artifacts are compatible with all hosts.
        {"UninstrumentedOnNonMsanHost", false, 0, false, 0,
         absl::StatusCode::kOk, ""},
        {"UninstrumentedOnMsanHost", false, 0, true, 0, absl::StatusCode::kOk,
         ""},
        {"UninstrumentedOnMsanOriginsHost", false, 0, true, 2,
         absl::StatusCode::kOk, ""},
        // Non-MSan host rejects MSan artifacts (including track_origins > 0).
        {"Msan0OnNonMsanHost", true, 0, false, 0,
         absl::StatusCode::kFailedPrecondition, "without MemorySanitizer"},
        {"Msan2OnNonMsanHost", true, 2, false, 0,
         absl::StatusCode::kFailedPrecondition, "without MemorySanitizer"},
        {"TrackOriginsOnlyOnNonMsanHost", false, 1, false, 0,
         absl::StatusCode::kFailedPrecondition, "without MemorySanitizer"},
        // Plain MSan host (track_origins=0) accepts 0 and rejects > 0.
        {"Msan0OnMsan0Host", true, 0, true, 0, absl::StatusCode::kOk, ""},
        {"Msan1OnMsan0Host", true, 1, true, 0,
         absl::StatusCode::kFailedPrecondition, "msan_track_origins=1"},
        {"Msan2OnMsan0Host", true, 2, true, 0,
         absl::StatusCode::kFailedPrecondition, "msan_track_origins=2"},
        {"Msan3OnMsan0Host", true, 3, true, 0,
         absl::StatusCode::kFailedPrecondition, "msan_track_origins=3"},
        {"TrackOriginsOnlyOnMsan0Host", false, 1, true, 0,
         absl::StatusCode::kFailedPrecondition, "msan_track_origins=1"},
        // MSan host with origin tracking accepts any non-negative level.
        {"Msan0OnMsan2Host", true, 0, true, 2, absl::StatusCode::kOk, ""},
        {"Msan1OnMsan2Host", true, 1, true, 2, absl::StatusCode::kOk, ""},
        {"TrackOriginsOnlyOnMsan2Host", false, 1, true, 2,
         absl::StatusCode::kOk, ""},
        {"Msan2OnMsan1Host", true, 2, true, 1, absl::StatusCode::kOk, ""},
        {"Msan2OnMsan2Host", true, 2, true, 2, absl::StatusCode::kOk, ""},
        // Values > 2 are accepted for forward compatibility.
        {"Msan3OnMsan2Host", true, 3, true, 2, absl::StatusCode::kOk, ""},
        // Negative track_origins is always invalid regardless of msan_enabled.
        {"NegativeOriginsMsanOnMsan2Host", true, -1, true, 2,
         absl::StatusCode::kInvalidArgument, "non-negative"},
        {"NegativeOriginsUninstrumentedOnNonMsanHost", false, -1, false, 0,
         absl::StatusCode::kInvalidArgument, "non-negative"},
        {"NegativeOriginsUninstrumentedOnMsan0Host", false, -1, true, 0,
         absl::StatusCode::kInvalidArgument, "non-negative"},
    }),
    [](const ::testing::TestParamInfo<SanitizerCompatCase>& info) {
      return info.param.name;
    });

TEST(CpuAotLoaderTest, RejectsInvalidSanitizerOptionsBeforeLoadingFunctions) {
  ASSERT_OK_AND_ASSIGN(CompilationResultProto aot_result_proto,
                       MakeMinimalAotResultProto());
  aot_result_proto.mutable_sanitizer_options()->set_msan_track_origins(-1);

  bool loader_called = false;
  EXPECT_THAT(
      CpuAotLoader::LoadAotCompilationResult(
          aot_result_proto,
          [&](const CompilationResultProto&)
              -> absl::StatusOr<std::unique_ptr<FunctionLibrary>> {
            loader_called = true;
            return nullptr;
          }),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-negative")));
  EXPECT_FALSE(loader_called);
}

TEST(CpuAotLoaderTest, LoadExecutableRejectsInvalidSanitizerOptionsDirectly) {
  class DummyFunctionLibrary : public FunctionLibrary {
   public:
    absl::StatusOr<void*> ResolveFunction(TypeId, absl::string_view) final {
      return absl::UnimplementedError("unused");
    }
  };

  ASSERT_OK_AND_ASSIGN(CompilationResultProto aot_result_proto,
                       MakeMinimalAotResultProto());
  aot_result_proto.mutable_sanitizer_options()->set_msan_track_origins(-1);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CpuAotCompilationResult> result,
      CpuAotCompilationResult::FromProto(
          aot_result_proto, std::make_unique<DummyFunctionLibrary>()));
  EXPECT_THAT(
      std::move(*result).LoadExecutable(),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("non-negative")));
}

}  // namespace
}  // namespace xla::cpu
