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

#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/autotuner/autotuner_cache.h"
#include "xla/backends/gpu/core/autotuner/block_level_emitter.h"
#include "xla/backends/gpu/core/autotuner/cublaslt.h"
#include "xla/backends/gpu/core/autotuner/cudnn.h"
#include "xla/backends/gpu/core/autotuner/native_emitter.h"
#include "xla/backends/gpu/core/autotuner/triton.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/nvptx_compiler.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/config_assigner.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/core/autotuner/profiler.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace gpu {
namespace {

namespace se = stream_executor;

using ::testing::ElementsAre;
using ::testing::Ge;
using ::testing::IsEmpty;
using ::testing::IsSupersetOf;
using ::testing::Not;
using ::testing::UnorderedElementsAre;
using ::tsl::proto_testing::EqualsProto;

se::StreamExecutor* GpuExecutor() {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  auto* platform = se::PlatformManager::PlatformWithName(name).value();
  return platform->ExecutorForDevice(0).value();
}

class ConfigAssignerPassTest : public HloHardwareIndependentTestBase {
 protected:
  ConfigAssignerPassTest()
      : stream_executor_(GpuExecutor()),
        allocator_(
            std::make_unique<stream_executor::StreamExecutorAddressAllocator>(
                stream_executor_)) {}

  void SetUp() override {
    AutotunerCache::ClearAutotuneResults();
    InMemoryStore::Clear();
  }

  void TearDown() override {
    AutotunerCache::ClearAutotuneResults();
    InMemoryStore::Clear();
  }

  absl::StatusOr<std::unique_ptr<ConfigAssignerPass>> CreatePass(
      const DebugOptions& debug_options) {
    std::vector<std::unique_ptr<CodegenBackend>> backends;
    GpuCompiler::GpuTargetConfig target_config(stream_executor_);
    backends.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &debug_options, &compiler_, &target_config));

    auto get_backends_fn =
        [backends =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends))](SymbolicExprContextPool*) mutable {
          return std::move(*backends);
        };
    return ConfigAssignerPass::Create(
        std::move(get_backends_fn), debug_options,
        /*stream_executor=*/nullptr, /*thread_pool=*/nullptr, &target_config,
        /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
        /*shape_size_fn=*/[](const Shape& shape) { return 0; },
        allocator_.get());
  }

  // Runs the pass on `module` with only the native and block-level emitter
  // backends. A null `stream_executor` makes the compilation deviceless.
  absl::Status RunWithEmitterBackends(HloModule* module,
                                      se::StreamExecutor* stream_executor) {
    GpuCompiler::GpuTargetConfig target_config(stream_executor_);
    const DebugOptions& debug_options = module->config().debug_options();
    auto get_backends_fn =
        [&](SymbolicExprContextPool* symbolic_expr_context_pool) {
          std::vector<std::unique_ptr<CodegenBackend>> backends;
          backends.push_back(std::make_unique<NativeEmitterBackend>(
              &debug_options, &compiler_, &target_config));
          backends.push_back(std::make_unique<BlockLevelEmitterBackend>(
              &debug_options, &compiler_, compiler_.ShapeSizeBytesFunction(),
              &target_config, symbolic_expr_context_pool));
          return backends;
        };
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ConfigAssignerPass> pass,
                     ConfigAssignerPass::Create(
                         get_backends_fn, debug_options, stream_executor,
                         /*thread_pool=*/nullptr, &target_config,
                         /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
                         compiler_.ShapeSizeBytesFunction(), allocator_.get()));
    return pass->Run(module, /*execution_threads=*/{}).status();
  }

  se::StreamExecutor* stream_executor_;
  std::unique_ptr<se::DeviceAddressAllocator> allocator_;
  NVPTXCompiler compiler_;
};

// Returns whether the fusion named `name` was assigned to the block-level
// emitter.
absl::StatusOr<bool> IsAssignedToBlockLevelEmitter(const HloModule& module,
                                                   absl::string_view name) {
  const HloInstruction* fusion =
      module.entry_computation()->GetInstructionWithName(name);
  if (fusion == nullptr) {
    return absl::NotFoundError(name);
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                   fusion->backend_config<GpuBackendConfig>());
  return gpu_config.fusion_backend_config().kind() == kTritonFusionKind &&
         gpu_config.fusion_backend_config().has_block_level_fusion_config();
}

using AutotunerPassTest = ConfigAssignerPassTest;

const char kCublasCustomCallHlo[] = R"(
HloModule module, entry_computation_layout={(f32[100,100]{1,0}, f32[100,100]{1,0})->f32[100,100]{1,0}}

ENTRY %main (arg0: f32[100,100], arg1: f32[100,100]) -> f32[100,100] {
  %arg0 = f32[100,100]{1,0} parameter(0)
  %arg1 = f32[100,100]{1,0} parameter(1)
  %custom-call.1 = (f32[100,100]{1,0}, s8[80000]{0}) custom-call(%arg0, %arg1),
  custom_call_target="__cublas$lt$matmul",
  backend_config={
    "gemm_backend_config":{
      "dot_dimension_numbers":
        {
          "lhs_contracting_dimensions":["1"],
          "rhs_contracting_dimensions":["0"],
          "lhs_batch_dimensions":[],
          "rhs_batch_dimensions":[]
      }
    }
  }
  ROOT %get-tuple-element = f32[100,100]{1,0} get-tuple-element(%custom-call.1), index=0
})";

TEST_F(ConfigAssignerPassTest, NameReturnsConfigAssignerByDefault) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));
  EXPECT_EQ(pass->name(), "config-assigner");
}

TEST_F(ConfigAssignerPassTest,
       NameReturnsAutotunerWhenPassDisabledAsAutotuner) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.add_xla_disable_hlo_passes("autotuner");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, testing::_,
               testing::HasSubstr(
                   "The autotuner pass has been renamed to config-assigner")))
      .Times(testing::AtLeast(1));
  log.StartCapturingLogs();
  EXPECT_EQ(pass->name(), "autotuner");
  log.StopCapturingLogs();
}

TEST_F(ConfigAssignerPassTest, NameReturnsAutotunerWhenPassEnabledAsAutotuner) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.add_xla_enable_hlo_passes_only("autotuner");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, testing::_,
               testing::HasSubstr(
                   "The autotuner pass has been renamed to config-assigner")))
      .Times(testing::AtLeast(1));
  log.StartCapturingLogs();
  EXPECT_EQ(pass->name(), "autotuner");
  log.StopCapturingLogs();
}

TEST_F(ConfigAssignerPassTest,
       NameReturnsAutotunerWhenDumpPassReContainsAutotuner) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_dump_hlo_pass_re(".*autotuner.*");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, testing::_,
               testing::HasSubstr(
                   "The autotuner pass has been renamed to config-assigner")))
      .Times(testing::AtLeast(1));
  log.StartCapturingLogs();
  EXPECT_EQ(pass->name(), "autotuner");
  log.StopCapturingLogs();
}

TEST_F(ConfigAssignerPassTest,
       NameReturnsAutotunerWhenPassStartingFromAutotuner) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_run_hlo_passes_starting_from("autotuner");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, testing::_,
               testing::HasSubstr(
                   "The autotuner pass has been renamed to config-assigner")))
      .Times(testing::AtLeast(1));
  log.StartCapturingLogs();
  EXPECT_EQ(pass->name(), "autotuner");
  log.StopCapturingLogs();
}

TEST_F(ConfigAssignerPassTest,
       NameReturnsConfigAssignerWhenPassDisabledAsConfigAssigner) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.add_xla_disable_hlo_passes("config-assigner");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ConfigAssignerPass> pass,
                       CreatePass(debug_options));

  EXPECT_EQ(pass->name(), "config-assigner");
}

TEST_F(ConfigAssignerPassTest, CublasGemmIsAutotuned) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  backends.push_back(std::make_unique<CublasLtBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));
  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));
  // Verify that the backend config has been updated in the HLO.
  auto gemm =
      module->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config_after_first_run,
                       gemm->backend_config<GpuBackendConfig>());
  ASSERT_TRUE(gpu_backend_config_after_first_run.gemm_backend_config()
                  .has_selected_algorithm());
}

TEST_F(ConfigAssignerPassTest, CublasGemmIsAutotunedAndCached) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  // Create a temporary directory for the cache.
  std::string cache_dir = ::testing::TempDir();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  // Run the pass for the first time, this should populate the cache.
  {
    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module->config().debug_options(), &compiler_,
        &target_config));

    auto get_backends_fn =
        [backends =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends))](SymbolicExprContextPool*) mutable {
          return std::move(*backends);
        };
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ConfigAssignerPass> pass,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn), module->config().debug_options(),
            stream_executor_, &thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            allocator_.get()));
    EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
                absl_testing::IsOkAndHolds(true));
  }

  // Verify that the backend config has been updated in the HLO.
  const HloInstruction* custom_call_after_first_run =
      module->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(
      auto gpu_backend_config_after_first_run,
      custom_call_after_first_run->backend_config<GpuBackendConfig>());
  LOG(INFO) << "GPU Backend config after first run: "
            << gpu_backend_config_after_first_run.DebugString();
  ASSERT_TRUE(gpu_backend_config_after_first_run.gemm_backend_config()
                  .has_selected_algorithm());

  // Run the pass on the same original HLO reusing the cache
  // Make sure it hits the cache by setting
  // xla_gpu_require_complete_aot_autotune_results to true.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_2,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  module_2->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);
  module_2->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_require_complete_aot_autotune_results(true);
  {
    std::vector<std::unique_ptr<CodegenBackend>> backends2;
    backends2.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module_2->config().debug_options(), &compiler_,
        &target_config));

    auto get_backends_fn2 =
        [backends2 =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends2))](SymbolicExprContextPool*) mutable {
          return std::move(*backends2);
        };
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ConfigAssignerPass> pass2,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn2), module_2->config().debug_options(),
            stream_executor_, &thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            allocator_.get()));
    EXPECT_THAT(pass2->Run(module_2.get(), /*execution_threads=*/{}),
                absl_testing::IsOkAndHolds(true));
  }

  // Verify that the backend config in the HLO matches the cache.
  const HloInstruction* gemm =
      module_2->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto hlo_gpu_backend_config,
                       gemm->backend_config<GpuBackendConfig>());
  const GemmBackendConfig& hlo_backend_config =
      hlo_gpu_backend_config.gemm_backend_config();
  EXPECT_TRUE(hlo_backend_config.has_selected_algorithm());

  // We can't easily verify that the HLO config matches the cache content
  // because the autotuning might not be deterministic. However, we have
  // logged that the cache was hit, which is the main purpose of this test.
}

TEST_F(ConfigAssignerPassTest, CublasGemmIsAutotunedWithCacheOnly) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  std::string cache_dir = ::testing::TempDir();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  // Run the pass for the first time, this should populate the cache.
  {
    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module->config().debug_options(), &compiler_,
        &target_config));

    auto get_backends_fn =
        [backends =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends))](SymbolicExprContextPool*) mutable {
          return std::move(*backends);
        };
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ConfigAssignerPass> pass,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn), module->config().debug_options(),
            stream_executor_, &thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            allocator_.get()));
    EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
                absl_testing::IsOkAndHolds(true));
  }

  // Run the pass on the same original HLO with cache_only=true.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_2,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  module_2->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);

  {
    std::vector<std::unique_ptr<CodegenBackend>> backends2;
    backends2.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module_2->config().debug_options(), &compiler_,
        &target_config));

    auto get_backends_fn2 =
        [backends2 =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends2))](SymbolicExprContextPool*) mutable {
          return std::move(*backends2);
        };
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<ConfigAssignerPass> pass2,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn2), module_2->config().debug_options(),
            /*stream_executor=*/nullptr, &thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            /*allocator=*/nullptr));
    EXPECT_THAT(pass2->Run(module_2.get(), /*execution_threads=*/{}),
                absl_testing::IsOkAndHolds(true));
  }

  // Verify that the backend config in the HLO matches the cache.
  const HloInstruction* gemm =
      module_2->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto hlo_gpu_backend_config,
                       gemm->backend_config<GpuBackendConfig>());
  const GemmBackendConfig& hlo_backend_config =
      hlo_gpu_backend_config.gemm_backend_config();
  EXPECT_TRUE(hlo_backend_config.has_selected_algorithm());
}

// Tests that the new autotune cache flags and their deprecated xla_gpu_*
// counterparts control where and how the autotune cache is written.
class AutotuneCacheFlagsTest : public ConfigAssignerPassTest {
 protected:
  // Runs the config assigner pass with a cuBLASLt backend on `module`.
  absl::StatusOr<bool> RunCublasLtConfigAssigner(HloModule* module) {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                        /*num_threads=*/4);
    GpuCompiler::GpuTargetConfig target_config(stream_executor_);
    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module->config().debug_options(), &compiler_,
        &target_config));
    auto get_backends_fn =
        [backends =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends))](SymbolicExprContextPool*) mutable {
          return std::move(*backends);
        };
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ConfigAssignerPass> pass,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn), module->config().debug_options(),
            stream_executor_, &thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            allocator_.get()));
    return pass->Run(module, /*execution_threads=*/{});
  }

  // Returns a new empty directory unique to `name`.
  absl::StatusOr<std::string> MakeEmptyCacheDir(absl::string_view name) {
    std::string dir = tsl::io::JoinPath(::testing::TempDir(), name);
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->RecursivelyCreateDir(dir));
    return dir;
  }

  absl::StatusOr<std::vector<std::string>> CacheDirContents(
      const std::string& dir) {
    std::vector<std::string> children;
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->GetChildren(dir, &children));
    return children;
  }
};

TEST_F(AutotuneCacheFlagsTest, AutotuneCacheDirIsWrittenTo) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  ASSERT_OK_AND_ASSIGN(std::string cache_dir,
                       MakeEmptyCacheDir("autotune_cache_dir"));
  module->mutable_config().mutable_debug_options().set_xla_autotune_cache_dir(
      cache_dir);

  EXPECT_THAT(RunCublasLtConfigAssigner(module.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(CacheDirContents(cache_dir),
              absl_testing::IsOkAndHolds(Not(IsEmpty())));
}

TEST_F(AutotuneCacheFlagsTest, DeprecatedReadOnlyCacheModeIsHonored) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  ASSERT_OK_AND_ASSIGN(std::string cache_dir,
                       MakeEmptyCacheDir("deprecated_read_only_cache_mode"));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);
  debug_options.set_xla_gpu_experimental_autotune_cache_mode(
      DebugOptions::AUTOTUNE_CACHE_MODE_READ);

  EXPECT_THAT(RunCublasLtConfigAssigner(module.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(CacheDirContents(cache_dir),
              absl_testing::IsOkAndHolds(IsEmpty()));
}

TEST_F(AutotuneCacheFlagsTest, AutotuneCacheModeTakesPrecedence) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  ASSERT_OK_AND_ASSIGN(std::string cache_dir,
                       MakeEmptyCacheDir("autotune_cache_mode_precedence"));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_autotune_cache_dir(cache_dir);
  debug_options.set_xla_gpu_experimental_autotune_cache_mode(
      DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE);
  debug_options.set_xla_autotune_cache_mode(
      DebugOptions::AUTOTUNE_CACHE_MODE_READ);

  EXPECT_THAT(RunCublasLtConfigAssigner(module.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(CacheDirContents(cache_dir),
              absl_testing::IsOkAndHolds(IsEmpty()));
}

TEST_F(AutotuneCacheFlagsTest, AutotuneCacheDirTakesPrecedence) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  ASSERT_OK_AND_ASSIGN(std::string cache_dir,
                       MakeEmptyCacheDir("autotune_cache_dir_precedence"));
  ASSERT_OK_AND_ASSIGN(
      std::string deprecated_cache_dir,
      MakeEmptyCacheDir("deprecated_autotune_cache_dir_precedence"));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_gpu_per_fusion_autotune_cache_dir(deprecated_cache_dir);
  debug_options.set_xla_autotune_cache_dir(cache_dir);

  EXPECT_THAT(RunCublasLtConfigAssigner(module.get()),
              absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(CacheDirContents(cache_dir),
              absl_testing::IsOkAndHolds(Not(IsEmpty())));
  EXPECT_THAT(CacheDirContents(deprecated_cache_dir),
              absl_testing::IsOkAndHolds(IsEmpty()));
}

TEST_F(ConfigAssignerPassTest, DevicelessUsesDefaultConfigIfNoCache) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  std::string cache_dir = ::testing::TempDir();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_per_fusion_autotune_cache_dir(cache_dir);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::make_unique<CublasLtBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          /*stream_executor=*/nullptr, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          /*allocator=*/nullptr));
  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  // Verify that the backend config has been updated in the HLO with default
  // config.
  auto gemm =
      module->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config,
                       gemm->backend_config<GpuBackendConfig>());
  ASSERT_TRUE(
      gpu_backend_config.gemm_backend_config().has_selected_algorithm());
}

TEST_F(ConfigAssignerPassTest, AutotuneLevel0UsesDefaultConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  module->mutable_config().mutable_debug_options().set_xla_gpu_autotune_level(
      0);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::make_unique<CublasLtBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));
  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  // Verify that the backend config has been updated in the HLO with default
  // config.
  auto gemm =
      module->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config,
                       gemm->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(
      gpu_backend_config.gemm_backend_config().has_selected_algorithm());
  EXPECT_EQ(gpu_backend_config.gemm_backend_config().selected_algorithm(), 0);
  EXPECT_EQ(gpu_backend_config.gemm_backend_config().autotune_workspace_size(),
            80000);
}

// The slow loop transpose matches a pattern of GetDefaultBackend, the f32
// reduction doesn't.
constexpr absl::string_view kPolicyFusionsHlo = R"(
HloModule m

transpose {
  p0 = f32[256,128,64]{2,1,0} parameter(0)
  ROOT transpose = f32[64,128,256]{2,1,0} transpose(p0), dimensions={2,1,0}
}

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

fused_reduce {
  p0 = f32[128,256]{1,0} parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[128]{0} reduce(p0, c0), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[256,128,64]{2,1,0} parameter(0)
  p1 = f32[128,256]{1,0} parameter(1)
  transpose_fusion = f32[64,128,256]{2,1,0} fusion(p0), kind=kLoop,
    calls=transpose
  reduce_fusion = f32[128]{0} fusion(p1), kind=kInput, calls=fused_reduce
  ROOT tuple = (f32[64,128,256]{2,1,0}, f32[128]{0}) tuple(transpose_fusion,
    reduce_fusion)
})";

TEST_F(ConfigAssignerPassTest,
       AutotuneLevel0PicksBlockLevelEmitterForPolicyFusions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kPolicyFusionsHlo));
  module->mutable_config().mutable_debug_options().set_xla_gpu_autotune_level(
      0);
  ASSERT_OK(RunWithEmitterBackends(module.get(), stream_executor_));
  EXPECT_THAT(IsAssignedToBlockLevelEmitter(*module, "transpose_fusion"),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsAssignedToBlockLevelEmitter(*module, "reduce_fusion"),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(ConfigAssignerPassTest,
       DevicelessPicksBlockLevelEmitterForPolicyFusions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kPolicyFusionsHlo));
  ASSERT_OK(RunWithEmitterBackends(module.get(),
                                   /*stream_executor=*/nullptr));
  EXPECT_THAT(IsAssignedToBlockLevelEmitter(*module, "transpose_fusion"),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsAssignedToBlockLevelEmitter(*module, "reduce_fusion"),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(ConfigAssignerPassTest, CublasGemmInNonDefaultStreamIsAutotuned) {
  const char kCublasCustomNonDefaultStreamCallHlo[] = R"""(
HloModule module, entry_computation_layout={(f32[100,100]{1,0}, f32[100,100]{1,0})->f32[100,100]{1,0}}
ENTRY %main (arg0: f32[100,100], arg1: f32[100,100]) -> f32[100,100] {
  %arg0 = f32[100,100]{1,0} parameter(0)
  %arg1 = f32[100,100]{1,0} parameter(1)
  %custom-call.1 = (f32[100,100]{1,0}, s8[80000]{0}) custom-call(%arg0, %arg1),
  custom_call_target="__cublas$lt$matmul",
  backend_config={
    "operation_queue_id":"109",
    "gemm_backend_config":{
      "dot_dimension_numbers":
        {
          "lhs_contracting_dimensions":["1"],
          "rhs_contracting_dimensions":["0"],
          "lhs_batch_dimensions":[],
          "rhs_batch_dimensions":[]
      }
    }
  }
  ROOT %get-tuple-element = f32[100,100]{1,0} get-tuple-element(%custom-call.1), index=0
}
)""";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kCublasCustomNonDefaultStreamCallHlo));

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  backends.push_back(std::make_unique<CublasLtBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));
  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));
}

struct AutotuneLevelParams {
  int autotune_level;
  bool expected_allow_autotuning;
  bool expected_check_buffers;
  bool expected_should_init_buffers;
  int expected_redzone_padding_bytes;
};

class AutotunerFlagsTest
    : public AutotunerPassTest,
      public ::testing::WithParamInterface<AutotuneLevelParams> {};

TEST_P(AutotunerFlagsTest, AutotuneLevel) {
  const AutotuneLevelParams& params = GetParam();
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_autotune_level(params.autotune_level);

  xla::ConfigAssigner::Options config_assigner_options =
      GetConfigAssignerOptions(debug_options);
  EXPECT_EQ(config_assigner_options.allow_autotuning,
            params.expected_allow_autotuning);

  ProfileOptions profile_options = GetProfileOptions(debug_options);
  EXPECT_EQ(profile_options.should_init_buffers,
            params.expected_should_init_buffers);
  EXPECT_EQ(profile_options.redzone_padding_bytes,
            params.expected_redzone_padding_bytes);
}

INSTANTIATE_TEST_SUITE_P(
    AutotuneLevelTests, AutotunerFlagsTest,
    ::testing::ValuesIn<AutotuneLevelParams>({
        {0, false, false, false, 0},
        {1, true, false, false, 0},
        {2, true, false, false, 0},
        {3, true, false, false, 0},
        {4, true, true, true, 8 * 1024 * 1024},
    }),
    [](const ::testing::TestParamInfo<AutotunerFlagsTest::ParamType>& info) {
      return std::to_string(info.param.autotune_level);
    });

TEST_F(AutotunerPassTest, ProfileOptionsFlushCachesAndAverageTimedRuns) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_autotune_level(4);
  ProfileOptions default_options = GetProfileOptions(debug_options);
  EXPECT_TRUE(default_options.flush_caches);
  EXPECT_EQ(default_options.num_timed_runs, 3);

  debug_options.set_xla_gpu_autotune_flush_l2_cache(false);
  debug_options.set_xla_gpu_autotune_num_timed_runs(1);
  ProfileOptions options = GetProfileOptions(debug_options);
  EXPECT_FALSE(options.flush_caches);
  EXPECT_EQ(options.num_timed_runs, 1);
}

TEST_F(AutotunerPassTest, ProfileOptionsDoNotFlushCachesWithoutAutotuning) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_autotune_level(0);
  debug_options.set_xla_gpu_autotune_flush_l2_cache(true);
  EXPECT_FALSE(GetProfileOptions(debug_options).flush_caches);
}

struct RegSpillsParams {
  bool filter_kernels_flag;
  bool fail_on_spill_flag;
  bool expected_allow_reg_spills_out;
};

class AutotunerRegSpillsTest
    : public AutotunerPassTest,
      public ::testing::WithParamInterface<RegSpillsParams> {};

TEST_P(AutotunerRegSpillsTest, RegSpills) {
  const RegSpillsParams& params = GetParam();
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_fail_ptx_compilation_on_register_spilling(
      params.fail_on_spill_flag);
  debug_options.set_xla_gpu_filter_kernels_spilling_registers_on_autotuning(
      params.filter_kernels_flag);
  auto config = GetCodegenOrchestratorOptions(debug_options);
  std::unique_ptr<HloInstruction> dummy = HloInstruction::CreateTuple({});
  EXPECT_EQ(config.allow_reg_spills_fn(*dummy, autotuner::Backend::TRITON),
            params.expected_allow_reg_spills_out);
}

INSTANTIATE_TEST_SUITE_P(
    RegSpillsTests, AutotunerRegSpillsTest,
    ::testing::ValuesIn<RegSpillsParams>({
        {true, true, false},
        {true, false, true},
        {false, true, false},
        {false, false, false},
    }),
    [](const ::testing::TestParamInfo<AutotunerRegSpillsTest::ParamType>&
           info) {
      return absl::StrCat(info.param.filter_kernels_flag, "_",
                          info.param.fail_on_spill_flag);
    });

TEST_F(AutotunerFlagsTest, DevicelessDisallowsAutotuning) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  EXPECT_FALSE(GetConfigAssignerOptions(debug_options, /*is_deviceless=*/true)
                   .allow_autotuning);
}

TEST_F(AutotunerFlagsTest, DeterministicOpsDisallowAutotuning) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_deterministic_ops(true);
  EXPECT_FALSE(GetConfigAssignerOptions(debug_options).allow_autotuning);
  debug_options.set_xla_gpu_deterministic_ops(false);
  debug_options.set_xla_gpu_exclude_nondeterministic_ops(true);
  EXPECT_FALSE(GetConfigAssignerOptions(debug_options).allow_autotuning);
}

TEST_F(AutotunerFlagsTest, TritonFusionIsOnlyAutotunedWithTopKAboveOne) {
  // Triton fusions are autotuned only with top-k > 1 and the block-level
  // emitter enabled.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT m = f32[] maximum(a, b)
}

triton_softmax_computation {
  p0 = f32[128,256]{1,0} parameter(0)
  c = f32[] constant(-inf)
  r = f32[128]{0} reduce(p0, c), dimensions={1}, to_apply=max
  b = f32[128,256]{1,0} broadcast(r), dimensions={0}
  ROOT s = f32[128,256]{1,0} subtract(p0, b)
}

ENTRY main {
  p0 = f32[128,256]{1,0} parameter(0)
  ROOT triton_softmax = f32[128,256]{1,0} fusion(p0), kind=kCustom,
    calls=triton_softmax_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","256"]}],
      "num_warps":"1","num_ctas":1,"num_stages":1}}}
}
)"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  const se::GpuComputeCapability gpu_version =
      stream_executor_->GetDeviceDescription().gpu_compute_capability();
  DebugOptions debug_options = GetDebugOptionsForTest();

  debug_options.set_xla_gpu_fusion_autotune_top_k_configs(1);
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));

  debug_options.set_xla_gpu_fusion_autotune_top_k_configs(4);
  EXPECT_TRUE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));

  // Without the block-level emitter, no backend could keep the fusion as a
  // Triton fusion, so it keeps its config.
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));
}

TEST_F(AutotunerFlagsTest, RaggedDotFusionIsOnlyAutotunedWithTritonEnabled) {
  // Ragged-dot XTile fusions are claimed by the Triton backend only, so when
  // it is disabled they must keep the default block-level config GemmRewriter
  // gave them rather than be sent to an autotuner that no backend supports.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ragged_dot_computation {
  p0 = bf16[128,32]{1,0} parameter(0)
  p1 = bf16[4,32,16]{2,1,0} parameter(1)
  p2 = s32[4]{0} parameter(2)
  ROOT rd = bf16[128,16]{1,0} ragged-dot(p0, p1, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}

ENTRY main {
  p0 = bf16[128,32]{1,0} parameter(0)
  p1 = bf16[4,32,16]{2,1,0} parameter(1)
  p2 = s32[4]{0} parameter(2)
  ROOT fusion = bf16[128,16]{1,0} fusion(p0, p1, p2), kind=kCustom,
    calls=ragged_dot_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["32","16"]}],
      "num_warps":"4","num_ctas":1,"num_stages":1}}}
}
)"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  const se::GpuComputeCapability gpu_version =
      stream_executor_->GetDeviceDescription().gpu_compute_capability();
  DebugOptions debug_options = GetDebugOptionsForTest();

  EXPECT_TRUE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));

  // Deterministic ops drop the Triton backend.
  debug_options.set_xla_gpu_deterministic_ops(true);
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));

  // So does leaving Triton out of the explicit backend list.
  debug_options.set_xla_gpu_deterministic_ops(false);
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::BLOCK_LEVEL_EMITTER);
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));
}

TEST_F(AutotunerFlagsTest, ConstantFusionWithoutOperandsIsNotAutotuned) {
  // priority_fusion creates broadcast-of-constant fusions, e.g. for group-size
  // tensors, that no backend can tune and that need no profiling.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

constant_computation {
  c = s32[] constant(4)
  ROOT b = s32[8]{0} broadcast(c), dimensions={}
}

ENTRY main {
  ROOT fusion = s32[8]{0} fusion(), kind=kLoop, calls=constant_computation
}
)"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  const se::GpuComputeCapability gpu_version =
      stream_executor_->GetDeviceDescription().gpu_compute_capability();
  DebugOptions debug_options = GetDebugOptionsForTest();
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(fusion));
}

TEST_F(AutotunerFlagsTest, FailOnAutotuneCacheMissExpectsAllInCache) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  EXPECT_FALSE(
      GetConfigAssignerOptions(debug_options).expect_all_instructions_in_cache);
  debug_options.set_xla_fail_on_autotune_cache_miss(true);
  EXPECT_TRUE(
      GetConfigAssignerOptions(debug_options).expect_all_instructions_in_cache);
}

TEST_F(AutotunerFlagsTest,
       DeprecatedRequireCompleteAotAutotuneResultsIsHonored) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_require_complete_aot_autotune_results(true);
  EXPECT_TRUE(
      GetConfigAssignerOptions(debug_options).expect_all_instructions_in_cache);
}

TEST_F(AutotunerFlagsTest, FailOnAutotuneCacheMissTakesPrecedence) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_require_complete_aot_autotune_results(true);
  debug_options.set_xla_fail_on_autotune_cache_miss(false);
  EXPECT_FALSE(
      GetConfigAssignerOptions(debug_options).expect_all_instructions_in_cache);
}

// Reduction microbenchmarks clear the block-level config of their Triton
// fusions so that they are re-tuned.
TEST_F(ConfigAssignerPassTest,
       TritonFusionWithoutBlockLevelConfigGetsTop1Config) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m
max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT m = f32[] maximum(a, b)
}

triton_softmax_computation {
  p0 = f32[128,256]{1,0} parameter(0)
  c = f32[] constant(-inf)
  r = f32[128]{0} reduce(p0, c), dimensions={1}, to_apply=max
  b = f32[128,256]{1,0} broadcast(r), dimensions={0}
  ROOT s = f32[128,256]{1,0} subtract(p0, b)
}

ENTRY main {
  p0 = f32[128,256]{1,0} parameter(0)
  ROOT triton_softmax = f32[128,256]{1,0} fusion(p0), kind=kCustom,
    calls=triton_softmax_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_gpu_fusion_autotune_top_k_configs(1);

  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  const se::GpuComputeCapability gpu_version =
      stream_executor_->GetDeviceDescription().gpu_compute_capability();
  EXPECT_TRUE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(*fusion));

  ASSERT_OK(RunWithEmitterBackends(module.get(), stream_executor_));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  ASSERT_TRUE(
      gpu_config.fusion_backend_config().has_block_level_fusion_config());
  EXPECT_THAT(gpu_config.fusion_backend_config()
                  .block_level_fusion_config()
                  .output_tiles(0)
                  .sizes(),
              ElementsAre(Ge(1), 256));
  EXPECT_FALSE(GetShouldAssignConfigToInstructionFn(
      debug_options,
      GetEnabledBackendTypes(debug_options, gpu_version))(*fusion));
}

TEST_F(AutotunerFlagsTest, GetEnabledBackendsRespectsDeterminism) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_exclude_nondeterministic_ops(true);

  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  GpuAliasInfo alias_info(stream_executor_->GetDeviceDescription());
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  MlirContextPool mlir_context_pool(CreateMlirContext);
  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();

  auto get_enabled_backends = [&]() {
    return ConfigAssignerPass::CreateBackends(
        GetEnabledBackendTypes(
            debug_options,
            target_config.device_description.gpu_compute_capability()),
        stream_executor_, allocator_.get(), &target_config, &alias_info,
        debug_options, &mlir_context,
        /*shape_size_fn=*/[](const Shape&) { return 0; }, &compiler_,
        stream_executor_->GetPlatform()->id(),
        /*thread_pool=*/nullptr, &mlir_context_pool,
        &symbolic_expr_context_pool);
  };

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<CodegenBackend>> backends,
                       get_enabled_backends());
  for (const auto& backend : backends) {
    EXPECT_NE(backend->backend(), autotuner::Backend::TRITON);
  }
  // The emitter backends stay enabled to assign configs to the fusions that
  // GetDefaultBackend matches. This doesn't affect determinism: without online
  // autotuning, configs don't depend on measurements.
  EXPECT_THAT(GetEnabledBackendTypes(
                  debug_options,
                  target_config.device_description.gpu_compute_capability()),
              IsSupersetOf({autotuner::Backend::NATIVE_EMITTER,
                            autotuner::Backend::BLOCK_LEVEL_EMITTER}));

  debug_options.set_xla_gpu_experimental_deterministic_ops_triton(
      DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_UNCHECKED);
  ASSERT_OK_AND_ASSIGN(backends, get_enabled_backends());
  bool has_triton = false;
  for (const auto& backend : backends) {
    if (backend->backend() == autotuner::Backend::TRITON) {
      has_triton = true;
    }
  }
  EXPECT_TRUE(has_triton);
}

TEST_F(AutotunerFlagsTest, GetEnabledBackendsRespectsTensorIrFlag) {
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  GpuAliasInfo alias_info(stream_executor_->GetDeviceDescription());
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  MlirContextPool mlir_context_pool(CreateMlirContext);
  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();

  {
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_tensor_ir(false);

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::unique_ptr<CodegenBackend>> backends,
        ConfigAssignerPass::CreateBackends(
            GetEnabledBackendTypes(
                debug_options,
                target_config.device_description.gpu_compute_capability()),
            stream_executor_, allocator_.get(), &target_config, &alias_info,
            debug_options, &mlir_context,
            /*shape_size_fn=*/[](const Shape&) { return 0; }, &compiler_,
            stream_executor_->GetPlatform()->id(),
            /*thread_pool=*/nullptr, &mlir_context_pool,
            &symbolic_expr_context_pool));

    for (const auto& backend : backends) {
      EXPECT_NE(backend->backend(), autotuner::Backend::TENSOR_IR);
    }
  }

  {
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_tensor_ir(true);

    ASSERT_OK_AND_ASSIGN(
        std::vector<std::unique_ptr<CodegenBackend>> backends,
        ConfigAssignerPass::CreateBackends(
            GetEnabledBackendTypes(
                debug_options,
                target_config.device_description.gpu_compute_capability()),
            stream_executor_, allocator_.get(), &target_config, &alias_info,
            debug_options, &mlir_context,
            /*shape_size_fn=*/[](const Shape&) { return 0; }, &compiler_,
            stream_executor_->GetPlatform()->id(),
            /*thread_pool=*/nullptr, &mlir_context_pool,
            &symbolic_expr_context_pool));

    bool has_tensor_ir = false;
    for (const auto& backend : backends) {
      if (backend->backend() == autotuner::Backend::TENSOR_IR) {
        has_tensor_ir = true;
        break;
      }
    }
    EXPECT_TRUE(has_tensor_ir);
  }
}

TEST_F(AutotunerFlagsTest, GetEnabledBackendsTreatsEmptyListLikeDefaultList) {
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  GpuAliasInfo alias_info(stream_executor_->GetDeviceDescription());
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  MlirContextPool mlir_context_pool(CreateMlirContext);
  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();

  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_experimental_enable_tensor_ir(false);
  auto get_enabled_backends =
      [&]() -> absl::StatusOr<std::vector<autotuner::Backend>> {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CodegenBackend>> backends,
        ConfigAssignerPass::CreateBackends(
            GetEnabledBackendTypes(
                debug_options,
                target_config.device_description.gpu_compute_capability()),
            stream_executor_, allocator_.get(), &target_config, &alias_info,
            debug_options, &mlir_context,
            /*shape_size_fn=*/[](const Shape&) { return 0; }, &compiler_,
            stream_executor_->GetPlatform()->id(),
            /*thread_pool=*/nullptr, &mlir_context_pool,
            &symbolic_expr_context_pool));
    std::vector<autotuner::Backend> result;
    for (const auto& backend : backends) {
      result.push_back(backend->backend());
    }
    return result;
  };

  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::Backend> default_backends,
                       get_enabled_backends());
  // DebugOptions that don't start from DefaultDebugOptionsIgnoringFlags() can
  // leave the list of autotune backends empty.
  debug_options.clear_xla_config_assigner_backends();
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::Backend> backends,
                       get_enabled_backends());

  EXPECT_THAT(backends, testing::ElementsAreArray(default_backends));
  EXPECT_THAT(backends,
              testing::Not(testing::Contains(autotuner::Backend::TENSOR_IR)));
}

TEST_F(ConfigAssignerPassTest, CublasLtSelectFirstConfig) {
  absl::SetVLogLevel("config_assigner*", 10);
  AutotunerCache::ClearAutotuneResults();
  InMemoryStore::Clear();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_exclude_nondeterministic_ops(true);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);

  auto cublaslt_backend = std::make_unique<CublasLtBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config);

  auto gemm =
      module->entry_computation()->GetInstructionWithName("custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto supported_configs,
                       cublaslt_backend->GetSupportedConfigs(*gemm));
  ASSERT_GT(supported_configs.size(), 1);
  auto expected_config = std::move(supported_configs[0]);

  backends.push_back(std::move(cublaslt_backend));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));

  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, testing::_,
                       testing::HasSubstr("Using first compilable config")))
      .Times(testing::AtLeast(1));

  log.StartCapturingLogs();

  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  log.StopCapturingLogs();

  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config_after,
                       gemm->backend_config<GpuBackendConfig>());

  ASSERT_TRUE(expected_config->has_gemm());
  EXPECT_EQ(gpu_backend_config_after.gemm_backend_config().selected_algorithm(),
            expected_config->gemm().algorithm());
}

TEST_F(ConfigAssignerPassTest, TritonSelectFirstConfig) {
  absl::SetVLogLevel("config_assigner*", 10);
  const char kTritonGemmFusionHlo[] = R"hlo(
    HloModule module

    computation {
      p0 = bf16[128,128]{1,0} parameter(0)
      p1 = bf16[128,128]{1,0} parameter(1)
      ROOT dot = bf16[128,128]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      p0 = bf16[128,128]{1,0} parameter(0)
      p1 = bf16[128,128]{1,0} parameter(1)
      ROOT fusion = bf16[128,128]{1,0} fusion(p0, p1),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    }
  )hlo";

  AutotunerCache::ClearAutotuneResults();
  InMemoryStore::Clear();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kTritonGemmFusionHlo));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_exclude_nondeterministic_ops(true);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  target_config.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()});

  GpuAliasInfo alias_info(stream_executor_->GetDeviceDescription());
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  MlirContextPool mlir_context_pool(CreateMlirContext);
  SymbolicExprContextPool symbolic_expr_context_pool =
      CreateSymbolicExprContextPool();

  auto triton_backend = std::make_unique<TritonBackend>(
      &module->config().debug_options(), &compiler_, &target_config,
      &alias_info, &mlir_context_pool, &symbolic_expr_context_pool);

  auto fusion = module->entry_computation()->GetInstructionWithName("fusion");
  ASSERT_OK_AND_ASSIGN(auto supported_configs,
                       triton_backend->GetSupportedConfigs(*fusion));
  ASSERT_GT(supported_configs.size(), 1);
  auto expected_config = std::move(supported_configs[0]);

  backends.push_back(std::move(triton_backend));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config, &alias_info,
          &mlir_context,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));

  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, testing::_,
                       testing::HasSubstr("Using first compilable config")))
      .Times(testing::AtLeast(1));

  log.StartCapturingLogs();

  // When determinism is requested we do not provide the config because we do
  // not trust it.
  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  log.StopCapturingLogs();
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config_after,
                       fusion->backend_config<GpuBackendConfig>());

  ASSERT_TRUE(expected_config->has_triton());
  EXPECT_THAT(
      gpu_backend_config_after.fusion_backend_config().triton_gemm_config(),
      EqualsProto(expected_config->triton()));
}

TEST_F(ConfigAssignerPassTest, CudnnSelectFirstConfig) {
  absl::SetVLogLevel("config_assigner*", 10);
  const char kCudnnConvForwardHlo[] = R"hlo(
    HloModule TestModule

    ENTRY TestComputation {
      input = f16[32,3,3,64] parameter(0)
      filter = f16[3,3,64,128]{2,1,0,3} parameter(1)
      ROOT result = (f16[32,3,3,128], u8[0]) custom-call(input, filter),
                    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
                    custom_call_target="__cudnn$convForward"
    }
  )hlo";

  AutotunerCache::ClearAutotuneResults();
  InMemoryStore::Clear();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kCudnnConvForwardHlo));

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  target_config.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()});

  auto cudnn_backend = std::make_unique<CudnnBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config);

  auto conv = module->entry_computation()->GetInstructionWithName("result");
  ASSERT_OK_AND_ASSIGN(auto supported_configs,
                       cudnn_backend->GetSupportedConfigs(*conv));
  ASSERT_GT(supported_configs.size(), 1);
  auto expected_config = std::move(supported_configs[0]);

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_exclude_nondeterministic_ops(true);

  backends.push_back(std::move(cudnn_backend));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));

  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, testing::_,
                       testing::HasSubstr("Using first compilable config")))
      .Times(testing::AtLeast(1));

  log.StartCapturingLogs();

  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  log.StopCapturingLogs();

  HloInstruction* conv_after = nullptr;
  for (auto* instr : module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kCustomCall &&
        instr->custom_call_target() == "__cudnn$convForward") {
      conv_after = instr;
      break;
    }
  }
  ASSERT_NE(conv_after, nullptr);

  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config_after,
                       conv_after->backend_config<GpuBackendConfig>());

  ASSERT_TRUE(expected_config->has_algorithm());
  EXPECT_EQ(gpu_backend_config_after.cudnn_conv_backend_config()
                .algorithm()
                .algo_id(),
            expected_config->algorithm().algo_id());
}

TEST_F(ConfigAssignerPassTest, CudnnNonGemmFusionSelectedForUntaggedFusion) {
  absl::SetVLogLevel("config_assigner*", 10);
  // A "well-behaved" concatenate: single concatenate, all operands the same
  // size along the concat dimension. Untagged (kLoop), so CudnnBackend has to
  // decide eligibility on its own from the raw HLO, matching how it already
  // works for gemm fusions.
  const char kUntaggedConcatFusionHlo[] = R"hlo(
    HloModule TestModule

    fused_computation {
      p0 = f32[4,8] parameter(0)
      p1 = f32[4,8] parameter(1)
      ROOT concat = f32[4,16] concatenate(p0, p1), dimensions={1}
    }

    ENTRY TestComputation {
      a = f32[4,8] parameter(0)
      b = f32[4,8] parameter(1)
      ROOT fusion = f32[4,16] fusion(a, b), kind=kLoop, calls=fused_computation
    }
  )hlo";

  AutotunerCache::ClearAutotuneResults();
  InMemoryStore::Clear();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kUntaggedConcatFusionHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_cudnn_non_gemm_fusion_level(1);
  // Note: deliberately not setting xla_gpu_exclude_nondeterministic_ops --
  // that disables the generic fusion autotuner entirely (see
  // ConfigAssignerPass's enable_fusion_autotuner gate), which would forbid
  // assigning a config to this untagged fusion at all. It's not needed for
  // determinism here anyway: CudnnBackend is the only backend registered
  // below, so there's no other candidate to race against.

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);
  GpuCompiler::GpuTargetConfig target_config(stream_executor_);
  if (target_config.device_description.dnn_version() <
          se::SemanticVersion(9, 26, 0) ||
      !target_config.device_description.cuda_compute_capability()
           .IsAtLeastBlackwell()) {
    GTEST_SKIP() << "cuDNN non-GEMM fusion requires cuDNN 9.26+ and Blackwell+ "
                    "GPU.";
  }

  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::make_unique<CudnnBackend>(
      stream_executor_, &module->config().debug_options(), &compiler_,
      &target_config));

  auto get_backends_fn =
      [backends =
           std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
               std::move(backends))](SymbolicExprContextPool*) mutable {
        return std::move(*backends);
      };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ConfigAssignerPass> pass,
      ConfigAssignerPass::Create(
          std::move(get_backends_fn), module->config().debug_options(),
          stream_executor_, &thread_pool, &target_config,
          /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
          /*shape_size_fn=*/[](const Shape& shape) { return 0; },
          allocator_.get()));

  EXPECT_THAT(pass->Run(module.get(), /*execution_threads=*/{}),
              absl_testing::IsOkAndHolds(true));

  HloInstruction* fusion_after =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion_after->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config_after,
                       fusion_after->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_backend_config_after.fusion_backend_config().kind(),
            "__cudnn$fusion");
  EXPECT_GE(gpu_backend_config_after.fusion_backend_config()
                .cudnn_fusion_config()
                .plan_id(),
            0);
}

TEST_F(ConfigAssignerPassTest, CublasLtFissionAllowsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    ENTRY main {
      ROOT tuple = () tuple()
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_TRUE(options.allow_reg_spills_fn(
      *instr, autotuner::Backend::CUBLASLT_FISSION));
}

TEST_F(ConfigAssignerPassTest, CublasLtGemmCustomCallForbidsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    ENTRY main {
      arg0 = f32[100,100]{1,0} parameter(0)
      arg1 = f32[100,100]{1,0} parameter(1)
      ROOT custom-call = (f32[100,100]{1,0}, s8[80000]{0}) custom-call(arg0, arg1),
        custom_call_target="__cublas$lt$matmul",
        backend_config="{\n  \"gemm_backend_config\": {\n    \"dot_dimension_numbers\": {\n      \"lhs_contracting_dimensions\": [\n        \"1\"\n      ],\n      \"rhs_contracting_dimensions\": [\n        \"0\"\n      ]\n    }\n  }\n}"
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(
      options.allow_reg_spills_fn(*instr, autotuner::Backend::CUBLASLT));
}

TEST_F(ConfigAssignerPassTest, CudnnConvCustomCallForbidsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    ENTRY main {
      p0 = f32[1,1,3,3]{3,2,1,0} parameter(0)
      p1 = f32[1,1,3,3]{3,2,1,0} parameter(1)
      ROOT custom-call = (f32[1,1,3,3]{3,2,1,0}, u8[0]{0}) custom-call(p0, p1),
        custom_call_target="__cudnn$convForward"
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(options.allow_reg_spills_fn(*instr, autotuner::Backend::CUDNN));
}

TEST_F(ConfigAssignerPassTest, TritonGemmFusionForbidsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    computation {
      p0 = bf16[128,128]{1,0} parameter(0)
      p1 = bf16[128,128]{1,0} parameter(1)
      ROOT dot = bf16[128,128]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = bf16[128,128]{1,0} parameter(0)
      p1 = bf16[128,128]{1,0} parameter(1)
      ROOT fusion = bf16[128,128]{1,0} fusion(p0, p1),
        kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(options.allow_reg_spills_fn(*instr, autotuner::Backend::TRITON));
}

TEST_F(ConfigAssignerPassTest, CudnnFusionForbidsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    computation {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT neg = f32[100,100]{1,0} negate(p0)
    }
    ENTRY main {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT fusion = f32[100,100]{1,0} fusion(p0), kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion"}}
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(options.allow_reg_spills_fn(*instr, autotuner::Backend::CUDNN));
}

TEST_F(ConfigAssignerPassTest, ForceConfigPropagatesToConfigAssignerOptions) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  const std::string forced_config =
      "backend: TRITON\n"
      "backend_config {\n"
      "  triton {\n"
      "    block_m: 64\n"
      "    block_n: 64\n"
      "  }\n"
      "}";
  debug_options.set_xla_force_config(forced_config);
  auto options =
      GetConfigAssignerOptions(debug_options, /*is_deviceless=*/false);
  EXPECT_EQ(options.force_config, forced_config);
}

TEST_F(ConfigAssignerPassTest,
       CostModelTilingDefaultSetsBackendsToPreferEstimatedConfigs) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_experimental_cost_model_gemm_tiling_default(false);
  EXPECT_THAT(GetConfigAssignerOptions(debug_options, /*is_deviceless=*/false)
                  .backends_to_prefer_estimated_configs,
              IsEmpty());

  debug_options.set_xla_gpu_experimental_cost_model_gemm_tiling_default(true);
  EXPECT_THAT(GetConfigAssignerOptions(debug_options, /*is_deviceless=*/false)
                  .backends_to_prefer_estimated_configs,
              UnorderedElementsAre(autotuner::Backend::TRITON,
                                   autotuner::Backend::CUBLASLT_FISSION,
                                   autotuner::Backend::HIPBLASLT_FISSION,
                                   autotuner::Backend::CUDNN_FISSION));
}

TEST_F(ConfigAssignerPassTest,
       CandidateConfigsFilePropagatesToCodegenOrchestratorOptions) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_candidate_configs_file("/tmp/candidates.pbtxt");
  auto options = GetCodegenOrchestratorOptions(debug_options);
  EXPECT_EQ(options.candidate_configs_file, "/tmp/candidates.pbtxt");
}

TEST_F(ConfigAssignerPassTest, PreferredBackendPropagatesToAutotunerOptions) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_autotuner_preferred_backend(autotuner::Backend::CUDNN);
  auto options = GetAutotunerOptions(debug_options,
                                     /*is_buffer_check_supported=*/false);
  EXPECT_EQ(options.preferred_backend, autotuner::Backend::CUDNN);
}

TEST_F(ConfigAssignerPassTest, CustomFusionForbidsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    computation {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT neg = f32[100,100]{1,0} negate(p0)
    }
    ENTRY main {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT fusion = f32[100,100]{1,0} fusion(p0), kind=kCustom, calls=computation,
        backend_config={"fusion_backend_config":{"kind":"__custom_fusion"}}
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(options.allow_reg_spills_fn(*instr, autotuner::Backend::TRITON));
}

TEST_F(ConfigAssignerPassTest, LoopFusionAllowsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    computation {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT neg = f32[100,100]{1,0} negate(p0)
    }
    ENTRY main {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT fusion = f32[100,100]{1,0} fusion(p0), kind=kLoop, calls=computation
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      options.allow_reg_spills_fn(*instr, autotuner::Backend::NATIVE_EMITTER));
}

TEST_F(ConfigAssignerPassTest, OtherOpcodeAllowsSpills) {
  auto options = GetCodegenOrchestratorOptions(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule module
    ENTRY main {
      p0 = f32[100,100]{1,0} parameter(0)
      ROOT neg = f32[100,100]{1,0} negate(p0)
    }
  )hlo"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_TRUE(options.allow_reg_spills_fn(
      *instr, autotuner::Backend::BLOCK_LEVEL_EMITTER));
}

// Regression test: the autotune caches are process-wide, so a deterministic
// compilation must not reuse configs that a non-deterministic compilation of a
// different module selected via (timing-based) autotuning. Otherwise the
// deterministic result depends on what else was compiled in the process first.
class DeterministicCacheIsolationTest
    : public ConfigAssignerPassTest,
      public ::testing::WithParamInterface<bool /*use_new_cache_format*/> {
 protected:
  absl::StatusOr<bool> RunPass(HloModule* module,
                               tsl::thread::ThreadPool* thread_pool) {
    GpuCompiler::GpuTargetConfig target_config(stream_executor_);
    std::vector<std::unique_ptr<CodegenBackend>> backends;
    backends.push_back(std::make_unique<CublasLtBackend>(
        stream_executor_, &module->config().debug_options(), &compiler_,
        &target_config));
    auto get_backends_fn =
        [backends =
             std::make_shared<std::vector<std::unique_ptr<CodegenBackend>>>(
                 std::move(backends))](SymbolicExprContextPool*) mutable {
          return std::move(*backends);
        };
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ConfigAssignerPass> pass,
        ConfigAssignerPass::Create(
            std::move(get_backends_fn), module->config().debug_options(),
            stream_executor_, thread_pool, &target_config,
            /*alias_info=*/nullptr, /*mlir_context=*/nullptr,
            /*shape_size_fn=*/[](const Shape& shape) { return 0; },
            allocator_.get()));
    return pass->Run(module, /*execution_threads=*/{});
  }
};

TEST_P(DeterministicCacheIsolationTest,
       DeterministicCompileIgnoresNonDeterministicCacheEntries) {
  const bool use_new_cache_format = GetParam();
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);

  // 1. A non-deterministic compilation autotunes the GEMM and populates the
  //    (in-memory, process-wide) autotune cache.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> autotuned_module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  autotuned_module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_use_new_autotune_cache_format(use_new_cache_format);
  EXPECT_THAT(RunPass(autotuned_module.get(), &thread_pool),
              absl_testing::IsOkAndHolds(true));

  // 2. A deterministic compilation of the same GEMM, requiring every config to
  //    come from the cache, must not see the entry inserted above.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deterministic_module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  DebugOptions& debug_options =
      deterministic_module->mutable_config().mutable_debug_options();
  debug_options.set_xla_gpu_use_new_autotune_cache_format(use_new_cache_format);
  debug_options.set_xla_gpu_exclude_nondeterministic_ops(true);
  debug_options.set_xla_gpu_require_complete_aot_autotune_results(true);
  EXPECT_THAT(RunPass(deterministic_module.get(), &thread_pool),
              absl_testing::StatusIs(absl::StatusCode::kNotFound));

  // 3. Without `require_complete_aot_autotune_results`, the deterministic
  //    compilation falls back to the first valid config, exactly as if the
  //    non-deterministic compilation had never happened.
  ASSERT_OK_AND_ASSIGN(deterministic_module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  DebugOptions& debug_options_2 =
      deterministic_module->mutable_config().mutable_debug_options();
  debug_options_2.set_xla_gpu_use_new_autotune_cache_format(
      use_new_cache_format);
  debug_options_2.set_xla_gpu_exclude_nondeterministic_ops(true);
  EXPECT_THAT(RunPass(deterministic_module.get(), &thread_pool),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* gemm =
      deterministic_module->entry_computation()->GetInstructionWithName(
          "custom-call.1");
  ASSERT_OK_AND_ASSIGN(auto gpu_backend_config,
                       gemm->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_backend_config.gemm_backend_config().selected_algorithm(), 0);
}

TEST_P(DeterministicCacheIsolationTest,
       DeterministicCompileUsesCacheWhenFlagEnabled) {
  const bool use_new_cache_format = GetParam();
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "autotuning",
                                      /*num_threads=*/4);

  // 1. With an empty cache, requiring every config to come from the cache still
  //    fails even when
  //    `xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops` is
  //    enabled.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> empty_cache_module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  DebugOptions& empty_cache_options =
      empty_cache_module->mutable_config().mutable_debug_options();
  empty_cache_options.set_xla_gpu_use_new_autotune_cache_format(
      use_new_cache_format);
  empty_cache_options.set_xla_gpu_exclude_nondeterministic_ops(true);
  empty_cache_options.set_xla_gpu_require_complete_aot_autotune_results(true);
  empty_cache_options
      .set_xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops(
          true);
  EXPECT_THAT(
      RunPass(empty_cache_module.get(), &thread_pool),
      absl_testing::StatusIs(absl::StatusCode::kNotFound,
                             ::testing::HasSubstr("No cached config found")));

  // 2. A non-deterministic compilation autotunes the GEMM and populates the
  //    process-wide autotune cache.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> autotuned_module,
                       ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
  autotuned_module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_use_new_autotune_cache_format(use_new_cache_format);
  EXPECT_THAT(RunPass(autotuned_module.get(), &thread_pool),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* autotuned_gemm =
      autotuned_module->entry_computation()->GetInstructionWithName(
          "custom-call.1");
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig autotuned_backend_config,
                       autotuned_gemm->backend_config<GpuBackendConfig>());
  const int64_t cached_algorithm =
      autotuned_backend_config.gemm_backend_config().selected_algorithm();

  // 3. With
  //    `xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops`
  //    enabled, both `xla_gpu_exclude_nondeterministic_ops` and
  //    `xla_gpu_deterministic_ops` reuse the cached entry.
  for (bool use_deterministic_ops_flag : {false, true}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deterministic_module,
                         ParseAndReturnVerifiedModule(kCublasCustomCallHlo));
    DebugOptions& debug_options =
        deterministic_module->mutable_config().mutable_debug_options();
    debug_options.set_xla_gpu_use_new_autotune_cache_format(
        use_new_cache_format);
    if (use_deterministic_ops_flag) {
      debug_options.set_xla_gpu_deterministic_ops(true);
    } else {
      debug_options.set_xla_gpu_exclude_nondeterministic_ops(true);
    }
    debug_options.set_xla_gpu_require_complete_aot_autotune_results(true);
    debug_options
        .set_xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops(
            true);
    EXPECT_THAT(RunPass(deterministic_module.get(), &thread_pool),
                absl_testing::IsOkAndHolds(true));
    const HloInstruction* gemm =
        deterministic_module->entry_computation()->GetInstructionWithName(
            "custom-call.1");
    ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_backend_config,
                         gemm->backend_config<GpuBackendConfig>());
    EXPECT_EQ(gpu_backend_config.gemm_backend_config().selected_algorithm(),
              cached_algorithm);
  }
}

INSTANTIATE_TEST_SUITE_P(CacheFormats, DeterministicCacheIsolationTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "NewCacheFormat"
                                             : "LegacyCacheFormat";
                         });

}  // namespace
}  // namespace gpu
}  // namespace xla
