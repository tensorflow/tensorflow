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

#include "xla/backends/core/autotuner/config_assigner.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/core/autotuner/autotune_fingerprint.h"
#include "xla/backends/core/autotuner/autotuner.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/autotuner/codegen_orchestrator.h"
#include "xla/backends/core/autotuner/mock_codegen_backend.h"
#include "xla/backends/core/autotuner/profiler.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal_util.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/shaped_buffer.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/distributed_runtime/call_options.h"
#include "xla/tsl/distributed_runtime/coordination/coordination_service_agent.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using ::testing::_;
using ::testing::ByMove;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;
using ::testing::Not;
using ::testing::Return;
using ::testing::UnorderedElementsAre;

MATCHER_P(InstructionMatcher, opcode, "") { return arg.opcode() == opcode; }
MATCHER_P(InstrPtrMatcher, opcode, "") { return arg->opcode() == opcode; }

// The backend that MockCodegenBackend::backend() returns by default.
constexpr autotuner::Backend kMockBackend =
    autotuner::Backend::UNSPECIFIED_BACKEND;

ConfigAssigner::Options GetTestConfigAssignerOptions() {
  ConfigAssigner::Options config;
  return config;
}

class MockProfiler : public Profiler {
 public:
  MOCK_METHOD(absl::StatusOr<ProfileResult>, Profile,
              (Executable * executable, const InputBuffers& buffers),
              (override));
  MOCK_METHOD(absl::StatusOr<std::unique_ptr<InputBuffers>>, CreateInputBuffers,
              (const Executable* executable, const HloInstruction* instr),
              (override));
  MOCK_METHOD(absl::Status, CheckInputBuffers, (InputBuffers & buffers),
              (override));
  MOCK_METHOD(absl::Status, CheckOutputBuffer,
              (ScopedShapedBuffer & output, ScopedShapedBuffer& reference,
               float rtol),
              (override));
};

class MockAutotunerCache : public AutotunerCacheInterface {
 public:
  MOCK_METHOD(std::optional<AutotunerCacheInterface::Config>, Lookup,
              (const HloInstruction* instr), (override));
  MOCK_METHOD(absl::Status, Insert,
              (const HloInstruction* instr,
               const AutotunerCacheInterface::Config& best_config),
              (override));
  MOCK_METHOD(absl::StatusOr<std::string>, Serialize,
              (absl::Span<const HloInstruction* const> instructions),
              (override));
  MOCK_METHOD(absl::Status, Deserialize, (absl::string_view serialized_cache),
              (override));
  MOCK_METHOD(CacheStats, GetCacheStats, (), (const, override));
};

se::DeviceDescription CreateDummyDeviceDescription() {
  se::DeviceDescription desc;
  desc.set_name("test_device");
  return desc;
}

absl::StatusOr<std::unique_ptr<ConfigAssigner>> CreateConfigAssigner(
    std::vector<std::unique_ptr<CodegenBackend>> codegen_backends,
    std::unique_ptr<Profiler> profiler,
    ConfigAssigner::Options assigner_options,
    std::unique_ptr<AutotunerCacheInterface> cache,
    std::optional<Autotuner::Options> autotuner_options = std::nullopt,
    tsl::thread::ThreadPool* thread_pool = nullptr,
    CodegenOrchestrator::Options orchestrator_options = {}) {
  ABSL_ASSIGN_OR_RETURN(auto orchestrator,
                   CodegenOrchestrator::Create(std::move(codegen_backends),
                                               orchestrator_options));

  if (cache == nullptr) {
    cache = std::make_unique<NoOpAutotunerCache>();
  }

  std::unique_ptr<Autotuner> autotuner = nullptr;
  if (profiler != nullptr) {
    Autotuner::Options opts;
    if (autotuner_options.has_value()) {
      opts = *autotuner_options;
    } else {
      opts.correctness_check_options.enable_correctness_check = false;
    }

    std::vector<std::unique_ptr<Profiler>> profilers;
    profilers.push_back(std::move(profiler));
    ABSL_ASSIGN_OR_RETURN(
        autotuner, Autotuner::Create(*orchestrator, std::move(profilers), opts,
                                     thread_pool));
  }

  return ConfigAssigner::Create(assigner_options, std::move(cache),
                                std::move(orchestrator), std::move(autotuner),
                                thread_pool);
}

absl::StatusOr<std::unique_ptr<ConfigAssigner>>
SetupConfigAssignerWithExpectations(
    std::vector<HloOpcode> instrs_to_autotune,
    std::vector<std::pair<HloOpcode, int>> instrs_to_apply_config_and_count,
    std::unique_ptr<MockAutotunerCache> cache = nullptr, bool dump_hlos = false,
    bool use_new_cache_format = false) {
  auto backend = std::make_unique<MockCodegenBackend>();
  auto profiler = std::make_unique<MockProfiler>();
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));
  for (const auto& instr_to_autotune : instrs_to_autotune) {
    std::vector<std::unique_ptr<BackendConfig>> configs;
    // Best config is just by notion here since profiler time is same for all.
    configs.push_back(GetTestConfig("best_config"));
    configs.push_back(GetTestConfig("another_config"));
    EXPECT_CALL(*backend,
                GetSupportedConfigs(InstructionMatcher(instr_to_autotune)))
        .WillOnce(Return(std::move(configs)));
  }
  EXPECT_CALL(*profiler, CreateInputBuffers(_, _))
      .Times(instrs_to_autotune.size())
      .WillRepeatedly([] { return std::make_unique<InputBuffers>(); });
  EXPECT_CALL(*backend, Compile(_, _))
      .Times(2 * instrs_to_autotune.size())
      .WillRepeatedly([] { return std::unique_ptr<Executable>(); });
  EXPECT_CALL(*profiler, Profile(_, _))
      .Times(2 * instrs_to_autotune.size())
      .WillRepeatedly([] { return ProfileResult({absl::Seconds(1)}); });

  for (const auto& [instr_to_apply_config, count] :
       instrs_to_apply_config_and_count) {
    EXPECT_CALL(*backend,
                ApplyConfig(InstructionMatcher(instr_to_apply_config), _))
        .Times(count)
        .WillRepeatedly(Return(absl::OkStatus()));
  }
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));
  ConfigAssigner::Options config = GetTestConfigAssignerOptions();
  config.dump_hlos = dump_hlos;
  config.use_new_cache_format = use_new_cache_format;
  return CreateConfigAssigner(std::move(backends), std::move(profiler), config,
                              std::move(cache));
}

constexpr absl::string_view kHlo = R"(
  HloModule test_module

  ENTRY main {
    p0 = f32[] parameter(0)
    add = f32[] add(p0, p0)
    add_2 = f32[] add(p0, add)
    ROOT copy = f32[] copy(add_2)
  }
  )";

class ConfigAssignerTest : public HloHardwareIndependentTestBase {
 public:
  ConfigAssignerTest() { config_ = GetTestConfigAssignerOptions(); }
  ConfigAssigner::Options config_;
};

TEST_F(ConfigAssignerTest, NoCacheManager) {
  auto device_description = CreateDummyDeviceDescription();
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::make_unique<MockCodegenBackend>());
  auto config_assigner =
      CreateConfigAssigner(std::move(backends), nullptr, config_, nullptr);
  EXPECT_THAT(config_assigner, IsOk());
}

TEST_F(ConfigAssignerTest, CacheHit) {
  auto cache_manager = std::make_unique<MockAutotunerCache>();
  AutotunerCacheInterface::Config config;
  config.codegen_backend = autotuner::Backend::UNSPECIFIED_BACKEND;
  config.backend_config = *GetTestConfig("test_config_2");

  EXPECT_CALL(*cache_manager, Lookup(_)).WillOnce(Return(config));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));
  EXPECT_CALL(*backend, GetSupportedConfigs).Times(0);
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .Times(1);
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));

  auto profiler = std::make_unique<MockProfiler>();

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));
  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           std::move(cache_manager)));
  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest, NullCacheAutotunesWithoutCaching) {
  config_.allow_autotuning = true;

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        return configs;
      });
  EXPECT_CALL(*backend, Compile(_, _)).Times(2).WillRepeatedly([] {
    return std::unique_ptr<Executable>();
  });
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::OkStatus()));

  auto profiler = std::make_unique<MockProfiler>();
  EXPECT_CALL(*profiler, CreateInputBuffers(_, _))
      .WillOnce(Return(std::make_unique<InputBuffers>()));
  EXPECT_CALL(*profiler, Profile(_, _))
      .WillOnce(Return(ProfileResult({absl::Seconds(1)})))
      .WillOnce(Return(ProfileResult({absl::Seconds(2)})));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));
  ASSERT_OK_AND_ASSIGN(auto orchestrator,
                       CodegenOrchestrator::Create(std::move(backends), {}));
  Autotuner::Options autotuner_options;
  autotuner_options.correctness_check_options.enable_correctness_check = false;
  std::vector<std::unique_ptr<Profiler>> profilers;
  profilers.push_back(std::move(profiler));
  ASSERT_OK_AND_ASSIGN(
      auto autotuner,
      Autotuner::Create(*orchestrator, std::move(profilers), autotuner_options,
                        /*thread_pool=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      ConfigAssigner::Create(config_, /*optimal_config_cache=*/nullptr,
                             std::move(orchestrator), std::move(autotuner)));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
  EXPECT_EQ(config_assigner->GetCacheStats(),
            AutotunerCacheInterface::CacheStats());
}

TEST_F(ConfigAssignerTest, ForceConfigBypassesCacheAndAutotuning) {
  auto cache_manager = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache_manager, Lookup(_)).Times(0);
  EXPECT_CALL(*cache_manager, Insert(_, _)).Times(0);

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));
  EXPECT_CALL(*backend, backend())
      .WillRepeatedly(Return(autotuner::Backend::UNSPECIFIED_BACKEND));
  EXPECT_CALL(*backend, GetSupportedConfigs).Times(0);
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_forced_config")))
      .Times(1)
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  config_.force_config = absl::StrCat(
      "backend: UNSPECIFIED_BACKEND\nbackend_config { gemm { algorithm: ",
      GetAlgorithmId("test_forced_config"), " } }");

  auto profiler = std::make_unique<MockProfiler>();
  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           std::move(cache_manager)));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest, ForceConfigInvalidProtoFails) {
  auto backend = std::make_unique<MockCodegenBackend>();
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  config_.force_config = "invalid proto content {";
  EXPECT_THAT(
      CreateConfigAssigner(std::move(backends), nullptr, config_, nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ConfigAssignerTest, ForceConfigUnregisteredBackendFails) {
  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, backend())
      .WillRepeatedly(Return(autotuner::Backend::UNSPECIFIED_BACKEND));
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  config_.force_config =
      "backend: TRITON\nbackend_config { gemm { algorithm: 1 } }";
  EXPECT_THAT(
      CreateConfigAssigner(std::move(backends), nullptr, config_, nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(ConfigAssignerTest, ExpectAllInstructionsInCache) {
  auto cache_manager = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache_manager, Lookup(_)).WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache_manager, Insert(_, _)).Times(0);

  config_.expect_all_instructions_in_cache = true;

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs).Times(0);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(auto config_assigner,
                       CreateConfigAssigner(std::move(backends), nullptr,
                                            config_, std::move(cache_manager)));
  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(ConfigAssignerTest, AutotuningDisabledSelectsFirstConfig) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("test_config_1"));
  configs.push_back(GetTestConfig("test_config_2"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, Compile(_, _))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_1")))
      .Times(1)
      .WillRepeatedly(Return(absl::OkStatus()));
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto profiler = std::make_unique<MockProfiler>();

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_instr = module->entry_computation()->root_instruction();
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr), absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest, AutotuningDisabledPicksFirstCompilable) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("test_config_1"));
  configs.push_back(GetTestConfig("test_config_2"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::InternalError("test error")));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(std::unique_ptr<Executable>()));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .Times(1)
      .WillRepeatedly(Return(absl::OkStatus()));
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto profiler = std::make_unique<MockProfiler>();

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_instr = module->entry_computation()->root_instruction();
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr), absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningDisabledSkipsCompileWhenSoleConfigMatchesDefault) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("default"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, GetDefaultConfig(_))
      .WillOnce(Return(ByMove(GetTestConfig("default"))));
  EXPECT_CALL(*backend, Compile(_, _)).Times(0);
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("default")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), /*profiler=*/nullptr, config_,
                           /*cache=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(config_assigner->AssignConfig(
                  module->entry_computation()->root_instruction()),
              absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningDisabledCompilesSoleConfigWhenDefaultIsFromDifferentBackend) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("same_proto"));

  auto backend_a = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend_a, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend_a, GetDefaultConfig(_))
      .WillOnce(Return(absl::UnimplementedError("no default")));
  EXPECT_CALL(*backend_a, Compile(_, ConfigMatcher("same_proto")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend_a, ApplyConfig(_, ConfigMatcher("same_proto")))
      .WillOnce(Return(absl::OkStatus()));

  auto backend_b = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend_b, GetSupportedConfigs(_))
      .WillOnce(Return(absl::UnimplementedError("unsupported")));
  EXPECT_CALL(*backend_b, GetDefaultConfig(_))
      .WillOnce(Return(ByMove(GetTestConfig("same_proto"))));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend_a));
  backends.push_back(std::move(backend_b));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), /*profiler=*/nullptr, config_,
                           /*cache=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(config_assigner->AssignConfig(
                  module->entry_computation()->root_instruction()),
              absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningDisabledCompilesSoleConfigMatchingDefaultWhenCompileAllIsSet) {
  config_.allow_autotuning = false;
  config_.compile_all_supported_configs = true;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("default"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, GetDefaultConfig(_)).Times(0);
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("default")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("default")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), /*profiler=*/nullptr, config_,
                           /*cache=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(config_assigner->AssignConfig(
                  module->entry_computation()->root_instruction()),
              absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningDisabledFallsBackToDefaultIfNoSupportedConfigCompiles) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("test_config_1"));

  auto backend = std::make_unique<MockCodegenBackend>();

  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::InternalError("test error")));

  EXPECT_CALL(*backend, GetDefaultConfig(_))
      .WillOnce(Return(ByMove(GetTestConfig("default"))));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("default")))
      .Times(1)
      .WillRepeatedly(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto profiler = std::make_unique<MockProfiler>();

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_instr = module->entry_computation()->root_instruction();
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr), absl_testing::IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningDisabledFailsWhenNothingCompilesAndNoDefault) {
  config_.allow_autotuning = false;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("test_config_1"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::InternalError("test error")));
  EXPECT_CALL(*backend, GetDefaultConfig(_))
      .WillOnce(Return(absl::NotFoundError("no default")));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), /*profiler=*/nullptr, config_,
                           /*cache=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_instr = module->entry_computation()->root_instruction();
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(ConfigAssignerTest, AutotuningDisabledCompilesAllSupportedConfigs) {
  config_.allow_autotuning = false;
  config_.compile_all_supported_configs = true;

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.push_back(GetTestConfig("test_config_1"));
  configs.push_back(GetTestConfig("test_config_2"));

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce(Return(std::move(configs)));

  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::InternalError("test error")));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(std::unique_ptr<Executable>()));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .Times(1)
      .WillRepeatedly(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto profiler = std::make_unique<MockProfiler>();

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test_pool", 2);

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           nullptr, std::nullopt, &thread_pool));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_instr = module->entry_computation()->root_instruction();
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr), absl_testing::IsOk());
}

class MockKeyValueStore : public KeyValueStoreInterface {
 public:
  MOCK_METHOD(absl::Status, Set,
              (absl::string_view key, absl::string_view value), (override));
  MOCK_METHOD(absl::Status, Delete, (absl::string_view key), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, Get,
              (absl::string_view key, absl::Duration timeout), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, TryGet, (absl::string_view key),
              (override));
  MOCK_METHOD(std::shared_ptr<tsl::CallOptions>, AsyncGet,
              (absl::string_view key,
               tsl::CoordinationServiceAgent::StatusOrValueCallback done),
              (override));
};

AutotunerCacheInterface::Config GetCacheConfig(absl::string_view name) {
  AutotunerCacheInterface::Config config;
  config.codegen_backend = autotuner::Backend::UNSPECIFIED_BACKEND;
  config.backend_config = *GetTestConfig(name);
  return config;
};

TEST_F(ConfigAssignerTest, ShardedAutotuning) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  constexpr int kShardCount = 2;
  auto should_autotune = [](const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kAdd ||
           instruction.opcode() == HloOpcode::kCopy;
  };
  auto kv_store = std::make_shared<MockKeyValueStore>();
  auto cache = std::make_unique<MockAutotunerCache>();

  // Shard 0 autotunes kAdd instructions, updates the cache and serializes the
  // result to a string "kAdd_autotune_result".
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kAdd)))
      .WillOnce(Return(std::nullopt))                    // During autotuning.
      .WillOnce(Return(GetCacheConfig("best_config")));  // Config application.
  EXPECT_CALL(*cache, Insert(InstrPtrMatcher(HloOpcode::kAdd), _))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Serialize(_)).WillOnce(Return("kAdd_autotune_result"));
  // Stores the serialized results to the KV store if it does not exist.
  EXPECT_CALL(*kv_store,
              TryGet(testing::AllOf(testing::StartsWith("autotune_results_"),
                                    testing::HasSubstr("_0"))))
      .WillOnce(Return(absl::NotFoundError("not found")));
  EXPECT_CALL(*kv_store,
              Set(testing::AllOf(testing::StartsWith("autotune_results_"),
                                 testing::HasSubstr("_0")),
                  "kAdd_autotune_result"))
      .WillOnce(Return(absl::OkStatus()));

  // Shard 0 reads the KV store entry for shard 1 and updates the current cache.
  EXPECT_CALL(*kv_store,
              Get(testing::AllOf(testing::StartsWith("autotune_results_"),
                                 testing::HasSubstr("_1")),
                  _))
      .WillOnce(Return("kCopy_autotune_result"));
  EXPECT_CALL(*cache, Deserialize("kCopy_autotune_result"))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kCopy)))
      .WillOnce(Return(GetCacheConfig("best_config")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kAdd},
          /*instrs_to_apply_config_and_count=*/
          {{HloOpcode::kCopy, 1}, {HloOpcode::kAdd, 2}}, std::move(cache)));

  MultiProcessKeyValueStore sharding_kv_store;
  sharding_kv_store.key_value_store = kv_store;
  sharding_kv_store.process_count = kShardCount;
  sharding_kv_store.process_index = 0;
  EXPECT_THAT(config_assigner->AssignConfigs(module.get(), should_autotune,
                                             sharding_kv_store),
              IsOk());
}

TEST_F(ConfigAssignerTest, ShardedAutotuningKeyFormatNewProto) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  constexpr int kShardCount = 2;
  auto should_autotune = [](const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kAdd ||
           instruction.opcode() == HloOpcode::kCopy;
  };
  auto kv_store = std::make_shared<MockKeyValueStore>();
  auto cache = std::make_unique<MockAutotunerCache>();

  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kAdd)))
      .WillOnce(Return(std::nullopt))
      .WillOnce(Return(GetCacheConfig("best_config")));
  EXPECT_CALL(*cache, Insert(InstrPtrMatcher(HloOpcode::kAdd), _))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Serialize(_)).WillOnce(Return("kAdd_autotune_result"));

  // Verifies that with new proto format, KV store keys start with
  // "autotune_cache_".
  EXPECT_CALL(*kv_store,
              TryGet(testing::AllOf(testing::StartsWith("autotune_cache_"),
                                    testing::HasSubstr("_0"))))
      .WillOnce(Return(absl::NotFoundError("not found")));
  EXPECT_CALL(*kv_store,
              Set(testing::AllOf(testing::StartsWith("autotune_cache_"),
                                 testing::HasSubstr("_0")),
                  "kAdd_autotune_result"))
      .WillOnce(Return(absl::OkStatus()));

  EXPECT_CALL(*kv_store,
              Get(testing::AllOf(testing::StartsWith("autotune_cache_"),
                                 testing::HasSubstr("_1")),
                  _))
      .WillOnce(Return("kCopy_autotune_result"));
  EXPECT_CALL(*cache, Deserialize("kCopy_autotune_result"))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kCopy)))
      .WillOnce(Return(GetCacheConfig("best_config")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kAdd},
          /*instrs_to_apply_config_and_count=*/
          {{HloOpcode::kCopy, 1}, {HloOpcode::kAdd, 2}}, std::move(cache),
          /*dump_hlos=*/false, /*use_new_cache_format=*/true));

  MultiProcessKeyValueStore sharding_kv_store;
  sharding_kv_store.key_value_store = kv_store;
  sharding_kv_store.process_count = kShardCount;
  sharding_kv_store.process_index = 0;
  EXPECT_THAT(config_assigner->AssignConfigs(module.get(), should_autotune,
                                             sharding_kv_store),
              IsOk());
}

TEST_F(ConfigAssignerTest, ShardedAutotuningTolerateLostSetRace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  constexpr int kShardCount = 2;
  auto should_autotune = [](const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kAdd ||
           instruction.opcode() == HloOpcode::kCopy;
  };
  auto kv_store = std::make_shared<MockKeyValueStore>();
  auto cache = std::make_unique<MockAutotunerCache>();

  // Same setup as ShardedAutotuning: shard 0 autotunes kAdd and serializes the
  // result.
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kAdd)))
      .WillOnce(Return(std::nullopt))
      .WillOnce(Return(GetCacheConfig("best_config")));
  EXPECT_CALL(*cache, Insert(InstrPtrMatcher(HloOpcode::kAdd), _))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Serialize(_)).WillOnce(Return("kAdd_autotune_result"));

  // The KV store reports the slot as empty, so the shard tries to Set...
  EXPECT_CALL(*kv_store, TryGet(testing::HasSubstr("_0")))
      .WillOnce(Return(absl::NotFoundError("not found")));
  // ...but a peer wins the race and the underlying store rejects our write
  // with AlreadyExists. The config_assigner must treat this as success.
  EXPECT_CALL(*kv_store, Set(testing::HasSubstr("_0"), "kAdd_autotune_result"))
      .WillOnce(Return(absl::AlreadyExistsError("lost the race")));

  // Shard 0 still reads the KV store entry for shard 1 and applies configs
  // exactly as in the non-racy case.
  EXPECT_CALL(*kv_store, Get(testing::HasSubstr("_1"), _))
      .WillOnce(Return("kCopy_autotune_result"));
  EXPECT_CALL(*cache, Deserialize("kCopy_autotune_result"))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kCopy)))
      .WillOnce(Return(GetCacheConfig("best_config")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kAdd},
          /*instrs_to_apply_config_and_count=*/
          {{HloOpcode::kCopy, 1}, {HloOpcode::kAdd, 2}}, std::move(cache)));

  MultiProcessKeyValueStore sharding_kv_store;
  sharding_kv_store.key_value_store = kv_store;
  sharding_kv_store.process_count = kShardCount;
  sharding_kv_store.process_index = 0;
  EXPECT_THAT(config_assigner->AssignConfigs(module.get(), should_autotune,
                                             sharding_kv_store),
              IsOk());
}

TEST_F(ConfigAssignerTest, ShardedAutotuningPropagatesNonRaceSetError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  constexpr int kShardCount = 2;
  auto should_autotune = [](const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kAdd ||
           instruction.opcode() == HloOpcode::kCopy;
  };
  auto kv_store = std::make_shared<MockKeyValueStore>();
  auto cache = std::make_unique<MockAutotunerCache>();

  // Shard 0 autotunes kAdd and serializes the result, exactly as in the happy
  // path.
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kAdd)))
      .WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache, Insert(InstrPtrMatcher(HloOpcode::kAdd), _))
      .WillOnce(Return(absl::OkStatus()));
  EXPECT_CALL(*cache, Serialize(_)).WillOnce(Return("kAdd_autotune_result"));

  // The KV store reports the slot as empty, so the shard tries to Set...
  EXPECT_CALL(*kv_store, TryGet(testing::HasSubstr("_0")))
      .WillOnce(Return(absl::NotFoundError("not found")));
  // ...and the underlying store fails for an unrelated reason. This must NOT
  // be silently swallowed: only AlreadyExists is treated as a lost race.
  EXPECT_CALL(*kv_store, Set(testing::HasSubstr("_0"), "kAdd_autotune_result"))
      .WillOnce(Return(absl::InternalError("disk on fire")));

  // Because Autotune returns early, we must not see any peer reads, cache
  // deserialization or config application. Leaving these expectations unset
  // (no EXPECT_CALL) means the mocks would only warn on unexpected calls; we
  // make the contract explicit by asserting they never happen.
  EXPECT_CALL(*kv_store, Get(_, _)).Times(0);
  EXPECT_CALL(*cache, Deserialize(_)).Times(0);
  EXPECT_CALL(*cache, Lookup(InstrPtrMatcher(HloOpcode::kCopy))).Times(0);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kAdd},
          // No ApplyConfig calls expected: Autotune bails out before step 6.
          /*instrs_to_apply_config_and_count=*/{}, std::move(cache)));

  MultiProcessKeyValueStore sharding_kv_store;
  sharding_kv_store.key_value_store = kv_store;
  sharding_kv_store.process_count = kShardCount;
  sharding_kv_store.process_index = 0;
  EXPECT_THAT(config_assigner->AssignConfigs(module.get(), should_autotune,
                                             sharding_kv_store),
              StatusIs(absl::StatusCode::kInternal,
                       testing::HasSubstr("disk on fire")));
}

TEST_F(ConfigAssignerTest, DumpHlos) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config().mutable_debug_options().set_xla_dump_to(
      dump_dir.path());
  auto should_autotune = [](const HloInstruction& instruction) {
    return instruction.opcode() == HloOpcode::kCopy ||
           instruction.opcode() == HloOpcode::kAdd;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kCopy, HloOpcode::kAdd},
          // One apply config call per instruction is expected for dumping HLOs.
          /*instrs_to_apply_config_and_count=*/
          {{HloOpcode::kCopy, 2}, {HloOpcode::kAdd, 3}},
          /*cache=*/nullptr,
          /*dump_hlos=*/true));

  EXPECT_THAT(config_assigner->AssignConfigs(module.get(), should_autotune),
              IsOk());

  const HloInstruction* add =
      module->entry_computation()->GetInstructionWithName("add");
  const HloInstruction* copy =
      module->entry_computation()->GetInstructionWithName("copy");
  std::string add_fp = AutotuneFingerprintToString(GetHloFingerprint(*add));
  std::string copy_fp = AutotuneFingerprintToString(GetHloFingerprint(*copy));

  std::vector<std::string> files;
  EXPECT_THAT(tsl::Env::Default()->GetChildren(dump_dir.path(), &files),
              IsOk());
  EXPECT_THAT(files.size(), 4);
  EXPECT_THAT(
      files,
      UnorderedElementsAre(
          MatchesRegex(absl::StrCat(".*\\.test_module\\.autotuner_0\\.add\\.",
                                    add_fp, "\\.before\\.txt")),
          MatchesRegex(absl::StrCat(".*\\.test_module\\.autotuner_0\\.add\\.",
                                    add_fp, "\\.after\\.txt")),
          MatchesRegex(absl::StrCat(".*\\.test_module\\.autotuner_1\\.copy\\.",
                                    copy_fp, "\\.after\\.txt")),
          MatchesRegex(absl::StrCat(".*\\.test_module\\.autotuner_1\\.copy\\.",
                                    copy_fp, "\\.before\\.txt"))));
}

TEST_F(ConfigAssignerTest, DumpHlosPreservesLargeConstantsAndFingerprint) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  constexpr absl::string_view kFusionWithLargeConst = R"(
    HloModule test_module
    fused_comp {
      p0 = s32[12] parameter(0)
      c = s32[12] constant({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
      ROOT add = s32[12] add(p0, c)
    }
    ENTRY main {
      p0 = s32[12] parameter(0)
      ROOT fusion = s32[12] fusion(p0), kind=kLoop, calls=fused_comp
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kFusionWithLargeConst));
  module->mutable_config().mutable_debug_options().set_xla_dump_to(
      dump_dir.path());

  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::string fp = AutotuneFingerprintToString(GetHloFingerprint(*fusion));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssigner> config_assigner,
      SetupConfigAssignerWithExpectations(
          /*instrs_to_autotune=*/{HloOpcode::kFusion},
          /*instrs_to_apply_config_and_count=*/{{HloOpcode::kFusion, 2}},
          /*cache=*/nullptr,
          /*dump_hlos=*/true));
  EXPECT_THAT(config_assigner->AssignConfigs(module.get(),
                                             [](const HloInstruction& instr) {
                                               return instr.opcode() ==
                                                      HloOpcode::kFusion;
                                             }),
              IsOk());

  std::vector<std::string> files;
  ASSERT_OK(tsl::Env::Default()->GetChildren(dump_dir.path(), &files));
  std::string before_file;
  const std::string before_pattern =
      absl::StrCat(".*\\.autotuner_0\\.fusion\\.", fp, "\\.before\\.txt");
  for (const std::string& file : files) {
    if (testing::Matches(MatchesRegex(before_pattern))(file)) {
      before_file = tsl::io::JoinPath(dump_dir.path(), file);
    }
  }
  ASSERT_FALSE(before_file.empty());

  std::string content;
  ASSERT_OK(tsl::ReadFileToString(tsl::Env::Default(), before_file, &content));
  EXPECT_THAT(content, Not(HasSubstr("{...}")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> parsed_module,
                       ParseAndReturnVerifiedModule(content));
  EXPECT_EQ(AutotuneFingerprintToString(GetHloFingerprint(
                *parsed_module->entry_computation()->root_instruction())),
            fp);
}

TEST_F(ConfigAssignerTest, SelectFirstConfigWithEstimatesPicksLowestEstimate) {
  config_.allow_autotuning = false;
  config_.backends_to_prefer_estimated_configs = {kMockBackend};

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("only_config"));
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        return configs;
      });
  EXPECT_CALL(*backend, EstimateConfigs)
      .WillOnce(Return(std::vector<std::optional<absl::Duration>>{
          std::nullopt, absl::Milliseconds(100), absl::Milliseconds(10)}));

  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto cache = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache, Lookup(_)).WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache, Insert(_, _)).Times(0);

  ASSERT_OK_AND_ASSIGN(auto config_assigner,
                       CreateConfigAssigner(std::move(backends), nullptr,
                                            config_, std::move(cache)));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest,
       SelectFirstConfigWithEstimatesFallsBackToFirstCompilableConfig) {
  config_.allow_autotuning = false;
  config_.backends_to_prefer_estimated_configs = {kMockBackend};

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .Times(2)
      .WillRepeatedly([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        configs.push_back(GetTestConfig("only_config"));
        return configs;
      });
  EXPECT_CALL(*backend, EstimateConfigs)
      .WillOnce(Return(std::vector<std::optional<absl::Duration>>{
          absl::Milliseconds(10), absl::Milliseconds(100), std::nullopt}));

  // The estimated configs fail to compile both during the estimate check and
  // during the fallback.
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::InternalError("compilation failed")))
      .WillOnce(Return(absl::InternalError("compilation failed")));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(absl::InternalError("compilation failed")))
      .WillOnce(Return(absl::InternalError("compilation failed")));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("only_config")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("only_config")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), nullptr, config_, nullptr));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningWithEstimatesAppliesLowestEstimateWithoutProfilingAndCaches) {
  config_.allow_autotuning = true;
  config_.backends_to_prefer_estimated_configs = {kMockBackend};

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .WillOnce([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("only_config"));
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        return configs;
      });
  EXPECT_CALL(*backend, EstimateConfigs)
      .WillOnce(Return(std::vector<std::optional<absl::Duration>>{
          std::nullopt, absl::Milliseconds(50), absl::Milliseconds(5)}));

  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(std::unique_ptr<Executable>()));

  auto profiler = std::make_unique<MockProfiler>();
  EXPECT_CALL(*profiler, Profile(_, _)).Times(0);

  auto cache = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache, Lookup(_)).WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache, Insert(_, _)).WillOnce(Return(absl::OkStatus()));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           std::move(cache)));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningWithEstimatesFallsBackToTuningWhenNoEstimatesCompile) {
  config_.allow_autotuning = true;
  config_.backends_to_prefer_estimated_configs = {kMockBackend};

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 4);

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .Times(2)
      .WillRepeatedly([&](const HloInstruction&) {
        EXPECT_EQ(thread_pool.CurrentThreadId(), -1);
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        configs.push_back(GetTestConfig("test_config_3"));
        return configs;
      });
  EXPECT_CALL(*backend, EstimateConfigs)
      .WillOnce(
          [&](const HloInstruction&, absl::Span<const BackendConfig* const>) {
            EXPECT_EQ(thread_pool.CurrentThreadId(), -1);
            return std::vector<std::optional<absl::Duration>>{
                absl::Milliseconds(5), std::nullopt, std::nullopt};
          });

  // test_config_1 fails compilation during estimate check and during
  // autotuning.
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .Times(2)
      .WillRepeatedly([&](const HloInstruction&, const BackendConfig&) {
        EXPECT_NE(thread_pool.CurrentThreadId(), -1);
        return absl::InternalError("compilation failed");
      });

  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce([&](const HloInstruction&, const BackendConfig&) {
        EXPECT_NE(thread_pool.CurrentThreadId(), -1);
        return std::unique_ptr<Executable>();
      });
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_3")))
      .WillOnce([&](const HloInstruction&, const BackendConfig&) {
        EXPECT_NE(thread_pool.CurrentThreadId(), -1);
        return std::unique_ptr<Executable>();
      });

  auto profiler = std::make_unique<MockProfiler>();
  EXPECT_CALL(*profiler, CreateInputBuffers(_, _))
      .WillOnce(Return(std::make_unique<InputBuffers>()));
  EXPECT_CALL(*profiler, Profile(_, _))
      .WillOnce(Return(ProfileResult({absl::Seconds(1)})))
      .WillOnce(Return(ProfileResult({absl::Seconds(2)})));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto cache = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache, Lookup(_)).WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache, Insert(_, _)).WillOnce(Return(absl::OkStatus()));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           std::move(cache), /*autotuner_options=*/std::nullopt,
                           &thread_pool));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest,
       AutotuningWithEstimatesFallsBackToTuningWhenEstimationFails) {
  config_.allow_autotuning = true;
  config_.backends_to_prefer_estimated_configs = {kMockBackend};

  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, GetSupportedConfigs(_))
      .Times(2)
      .WillRepeatedly([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("test_config_1"));
        configs.push_back(GetTestConfig("test_config_2"));
        return configs;
      });
  EXPECT_CALL(*backend, EstimateConfigs)
      .WillOnce(Return(absl::InternalError("estimation failed")));

  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*backend, Compile(_, ConfigMatcher("test_config_2")))
      .WillOnce(Return(std::unique_ptr<Executable>()));

  auto profiler = std::make_unique<MockProfiler>();
  EXPECT_CALL(*profiler, CreateInputBuffers(_, _))
      .WillOnce(Return(std::make_unique<InputBuffers>()));
  EXPECT_CALL(*profiler, Profile(_, _))
      .WillOnce(Return(ProfileResult({absl::Seconds(1)})))
      .WillOnce(Return(ProfileResult({absl::Seconds(2)})));

  EXPECT_CALL(*backend, ApplyConfig(_, ConfigMatcher("test_config_1")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));

  auto cache = std::make_unique<MockAutotunerCache>();
  EXPECT_CALL(*cache, Lookup(_)).WillOnce(Return(std::nullopt));
  EXPECT_CALL(*cache, Insert(_, _)).WillOnce(Return(absl::OkStatus()));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), std::move(profiler), config_,
                           std::move(cache)));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST(ConfigAssignerOptionsTest, ToString) {
  ConfigAssigner::Options config;
  config.expect_all_instructions_in_cache = false;
  config.allow_autotuning = false;
  config.backends_to_prefer_estimated_configs = {
      autotuner::Backend::TRITON, autotuner::Backend::CUBLASLT_FISSION};
  config.dump_hlos = false;
  config.use_new_cache_format = false;

  std::string expected =
      "{\n"
      "  \"expect_all_instructions_in_cache\": false,\n"
      "  \"allow_autotuning\": false,\n"
      "  \"backends_to_prefer_estimated_configs\": [\"TRITON\", "
      "\"CUBLASLT_FISSION\"],\n"
      "  \"dump_hlos\": false,\n"
      "  \"use_new_cache_format\": false,\n"
      "  \"compile_all_supported_configs\": false,\n"
      "  \"force_config\": \"\"\n"
      "}";
  EXPECT_EQ(config.ToString(), expected);
}

TEST_F(ConfigAssignerTest, EstimatedConfigsSkipBackendsOutsideAllowlist) {
  config_.allow_autotuning = false;
  config_.backends_to_prefer_estimated_configs = {autotuner::Backend::TRITON};

  auto ble_backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*ble_backend, backend())
      .WillRepeatedly(Return(autotuner::Backend::BLOCK_LEVEL_EMITTER));
  EXPECT_CALL(*ble_backend, EstimateConfigs).Times(0);
  // Only called once by the fallback path, not during estimation.
  EXPECT_CALL(*ble_backend, GetSupportedConfigs(_))
      .WillOnce([](const HloInstruction&) {
        std::vector<std::unique_ptr<BackendConfig>> configs;
        configs.push_back(GetTestConfig("first_config"));
        configs.push_back(GetTestConfig("second_config"));
        return configs;
      });
  EXPECT_CALL(*ble_backend, Compile(_, ConfigMatcher("first_config")))
      .WillOnce(Return(std::unique_ptr<Executable>()));
  EXPECT_CALL(*ble_backend, ApplyConfig(_, ConfigMatcher("first_config")))
      .WillOnce(Return(absl::OkStatus()));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(ble_backend));

  ASSERT_OK_AND_ASSIGN(
      auto config_assigner,
      CreateConfigAssigner(std::move(backends), nullptr, config_, nullptr));

  auto dummy_instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  EXPECT_THAT(config_assigner->AssignConfig(dummy_instr.get()), IsOk());
}

TEST_F(ConfigAssignerTest, GetSupportedConfigsWithEstimates) {
  auto backend1 = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend1, name()).WillRepeatedly(Return("backend1"));
  CodegenBackend* b1_ptr = backend1.get();
  std::vector<std::unique_ptr<BackendConfig>> b1_configs;
  b1_configs.push_back(GetTestConfig("best_config"));
  EXPECT_CALL(*backend1, GetSupportedConfigs)
      .WillOnce(Return(std::move(b1_configs)));
  EXPECT_CALL(*backend1, EstimateConfigs)
      .WillOnce(Return(
          std::vector<std::optional<absl::Duration>>{absl::Milliseconds(10)}));

  auto backend2 = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend2, name()).WillRepeatedly(Return("backend2"));
  CodegenBackend* b2_ptr = backend2.get();
  std::vector<std::unique_ptr<BackendConfig>> b2_configs;
  b2_configs.push_back(GetTestConfig("another_config"));
  EXPECT_CALL(*backend2, GetSupportedConfigs)
      .WillOnce(Return(std::move(b2_configs)));
  EXPECT_CALL(*backend2, EstimateConfigs)
      .WillOnce(Return(absl::UnimplementedError("not implemented")));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend1));
  backends.push_back(std::move(backend2));
  ASSERT_OK_AND_ASSIGN(auto orchestrator,
                       CodegenOrchestrator::Create(std::move(backends), {}));

  auto instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  ASSERT_OK_AND_ASSIGN(
      auto configs,
      orchestrator->GetSupportedConfigsWithEstimates(*instr, {kMockBackend}));
  ASSERT_EQ(configs.size(), 2);
  EXPECT_EQ(configs[0].config.codegen_backend, b1_ptr);
  EXPECT_EQ(configs[0].estimated_runtime, absl::Milliseconds(10));
  EXPECT_EQ(configs[1].config.codegen_backend, b2_ptr);
  EXPECT_EQ(configs[1].estimated_runtime, std::nullopt);
}

TEST_F(ConfigAssignerTest, GetSupportedConfigs) {
  auto backend = std::make_unique<MockCodegenBackend>();
  EXPECT_CALL(*backend, name()).WillRepeatedly(Return("mock_backend"));
  std::vector<std::unique_ptr<BackendConfig>> res;
  res.push_back(GetTestConfig("only_config"));
  EXPECT_CALL(*backend, GetSupportedConfigs).WillOnce(Return(std::move(res)));

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::move(backend));
  ASSERT_OK_AND_ASSIGN(auto orchestrator,
                       CodegenOrchestrator::Create(std::move(backends), {}));

  auto instr = HloInstruction::CreateConstant(LiteralUtil::CreateR0(1));
  ASSERT_OK_AND_ASSIGN(auto configs, orchestrator->GetSupportedConfigs(*instr));
  ASSERT_EQ(configs.size(), 1);
  EXPECT_EQ(configs[0].backend_config->gemm().algorithm(),
            GetAlgorithmId("only_config"));
}

}  // namespace
}  // namespace xla
