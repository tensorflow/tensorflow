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

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compilation_stats.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class FailingHloPass : public HloModulePass {
 public:
  absl::string_view name() const override { return "failing-test-pass"; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    return absl::InternalError("injected config-assigner pipeline error");
  }
};

class TestGpuCompiler : public GpuCompiler {
 public:
  using ConfigAssignerHook = absl::AnyInvocable<absl::Status(
      HloPassPipeline*, HloModule*, MlirContextPool*) const>;
  using PostLayoutHook = absl::AnyInvocable<void(HloModule*) const>;

  TestGpuCompiler()
      : GpuCompiler(se::cuda::kCudaPlatformId, nvptx::TargetTriple(),
                    nvptx::DataLayout()) {}

  void SetConfigAssignerHook(ConfigAssignerHook hook) {
    config_assigner_hook_ = std::move(hook);
  }

  void SetPostLayoutHook(PostLayoutHook hook) {
    post_layout_hook_ = std::move(hook);
  }

  using GpuCompiler::mlir_context_pool;

  std::vector<std::string> GetLLVMCommandLineOptions(
      const DebugOptions& debug_options) const override {
    return {};
  }

 protected:
  absl::Status OptimizeHloPostLayoutAssignment(
      HloModule* hlo_module, se::StreamExecutor* stream_exec,
      const CompileOptions& options, const GpuTopology& gpu_topology,
      const GpuAliasInfo* alias_info, tsl::thread::ThreadPool* thread_pool,
      CompilationStats* compilation_stats,
      mlir::MLIRContext* mlir_context) override {
    if (post_layout_hook_) {
      post_layout_hook_(hlo_module);
    }
    return absl::OkStatus();
  }

  absl::Status AddConfigAssignerPass(
      HloPassPipeline* pipeline, HloModule* hlo_module,
      const se::GpuComputeCapability& gpu_version,
      const CompileOptions& options, tsl::thread::ThreadPool* thread_pool,
      stream_executor::StreamExecutor* stream_executor,
      const GpuTargetConfig* target_config, const AliasInfo* alias_info,
      mlir::MLIRContext* mlir_context,
      HloCostAnalysis::ShapeSizeFunction shape_size_fn,
      const MultiProcessKeyValueStore& key_value_store) override {
    if (config_assigner_hook_) {
      return config_assigner_hook_(pipeline, hlo_module, &mlir_context_pool());
    }
    return absl::OkStatus();
  }

 private:
  absl::Status OptimizeHloConvolutionCanonicalization(
      HloModule* hlo_module, const se::GpuComputeCapability& gpu_version,
      se::dnn::VersionInfo dnn_version,
      const se::SemanticVersion& toolkit_version,
      CompilationStats* compilation_stats) override {
    return absl::OkStatus();
  }

  absl::StatusOr<BackendCompileResult> CompileTargetBinary(
      const HloModuleConfig& module_config, llvm::Module* llvm_module,
      absl::string_view kernel_fingerprint,
      const stream_executor::DeviceDescription& device_description,
      bool relocatable, const HloModule* debug_module,
      std::optional<int> shard_number) override {
    return absl::UnimplementedError("CompileTargetBinary is not used in tests");
  }

  ConfigAssignerHook config_assigner_hook_;
  PostLayoutHook post_layout_hook_;
};

absl::StatusOr<std::unique_ptr<HloModule>> MakeMinimalModule(
    absl::string_view name) {
  return ParseAndReturnUnverifiedModule(
      absl::StrCat("HloModule ", name,
                   "\nENTRY main {\n  ROOT p = f32[] parameter(0)\n}\n"));
}

absl::StatusOr<Compiler::CompileOptions> MakeDevicelessCompileOptions() {
  ABSL_ASSIGN_OR_RETURN(se::GpuTargetConfigProto target_config_proto,
                   GetGpuTargetConfig(GpuModel::H100_SXM));
  ABSL_ASSIGN_OR_RETURN(GpuTargetConfig target_config,
                   GpuTargetConfig::FromProto(target_config_proto));
  Compiler::CompileOptions options;
  options.gpu_topology = GetSingleDeviceGpuTopology("", target_config);
  return options;
}

TEST(GpuCompilerMlirContextPoolTest, SingleUserClearsPoolOnExit) {
  TestGpuCompiler compiler;
  const size_t initial_pool_size = compiler.mlir_context_pool().num_available();
  ASSERT_GT(initial_pool_size, 1);

  size_t available_during_config_assigner = 0;
  compiler.SetConfigAssignerHook(
      [&](HloPassPipeline*, HloModule*, MlirContextPool* pool) {
        available_during_config_assigner = pool->num_available();
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(Compiler::CompileOptions options,
                       MakeDevicelessCompileOptions());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       MakeMinimalModule("single"));
  EXPECT_THAT(compiler.RunHloPasses(std::move(module),
                                    /*stream_exec=*/nullptr, options),
              IsOk());

  // OptimizeHloModule holds one BorrowedMlirContext for the full call; the
  // remaining preallocated contexts are available during config-assigner and
  // cleared when config-assigner exits.
  EXPECT_EQ(available_during_config_assigner, initial_pool_size - 1);
  EXPECT_EQ(compiler.mlir_context_pool().num_created(), 1);
  EXPECT_EQ(compiler.mlir_context_pool().num_available(), 1);
}

TEST(GpuCompilerMlirContextPoolTest, SingleUserClearsPoolOnAddPassError) {
  TestGpuCompiler compiler;
  ASSERT_GT(compiler.mlir_context_pool().num_available(), 1);

  compiler.SetConfigAssignerHook(
      [](HloPassPipeline*, HloModule*, MlirContextPool*) {
        return absl::InternalError("injected AddConfigAssignerPass failure");
      });

  ASSERT_OK_AND_ASSIGN(Compiler::CompileOptions options,
                       MakeDevicelessCompileOptions());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       MakeMinimalModule("add_err"));
  EXPECT_THAT(compiler.RunHloPasses(std::move(module),
                                    /*stream_exec=*/nullptr, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("injected AddConfigAssignerPass failure")));

  EXPECT_EQ(compiler.mlir_context_pool().num_created(), 1);
  EXPECT_EQ(compiler.mlir_context_pool().num_available(), 1);
}

TEST(GpuCompilerMlirContextPoolTest, SingleUserClearsPoolOnPipelineRunError) {
  TestGpuCompiler compiler;
  ASSERT_GT(compiler.mlir_context_pool().num_available(), 1);

  compiler.SetConfigAssignerHook(
      [](HloPassPipeline* pipeline, HloModule*, MlirContextPool*) {
        pipeline->AddPass<FailingHloPass>();
        return absl::OkStatus();
      });

  ASSERT_OK_AND_ASSIGN(Compiler::CompileOptions options,
                       MakeDevicelessCompileOptions());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       MakeMinimalModule("run_err"));
  EXPECT_THAT(compiler.RunHloPasses(std::move(module),
                                    /*stream_exec=*/nullptr, options),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("injected config-assigner pipeline error")));

  EXPECT_EQ(compiler.mlir_context_pool().num_created(), 1);
  EXPECT_EQ(compiler.mlir_context_pool().num_available(), 1);
}

TEST(GpuCompilerMlirContextPoolTest, OverlappingUsersDeferClearUntilLastExit) {
  TestGpuCompiler compiler;
  const size_t initial_pool_size = compiler.mlir_context_pool().num_available();
  ASSERT_GT(initial_pool_size, 2);

  absl::Notification t1_entered;
  absl::Notification t2_entered;
  absl::Notification release_t1;
  absl::Notification t1_finished;
  absl::Notification release_t2;

  size_t t2_created_after_t1_exit = 0;
  size_t t2_available_after_t1_exit = 0;
  size_t t2_created_after_borrow = 0;

  compiler.SetConfigAssignerHook([&](HloPassPipeline*, HloModule* module,
                                     MlirContextPool* pool) -> absl::Status {
    if (module->name() == "m1") {
      t1_entered.Notify();
      release_t1.WaitForNotification();
      return absl::OkStatus();
    }
    t2_entered.Notify();
    t1_finished.WaitForNotification();
    t2_created_after_t1_exit = pool->num_created();
    t2_available_after_t1_exit = pool->num_available();
    ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject borrowed,
                     pool->GetOrCreate());
    t2_created_after_borrow = pool->num_created();
    release_t2.WaitForNotification();
    return absl::OkStatus();
  });

  ASSERT_OK_AND_ASSIGN(Compiler::CompileOptions options,
                       MakeDevicelessCompileOptions());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m1, MakeMinimalModule("m1"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m2, MakeMinimalModule("m2"));

  absl::Status t1_status;
  absl::Status t2_status;
  absl::Notification t2_finished;
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "overlap_test", 2);
    pool.Schedule([&] {
      t1_status =
          compiler.RunHloPasses(std::move(m1), /*stream_exec=*/nullptr, options)
              .status();
      t1_finished.Notify();
    });
    pool.Schedule([&] {
      t2_status =
          compiler.RunHloPasses(std::move(m2), /*stream_exec=*/nullptr, options)
              .status();
      t2_finished.Notify();
    });

    t1_entered.WaitForNotification();
    t2_entered.WaitForNotification();
    release_t1.Notify();
    t1_finished.WaitForNotification();
    release_t2.Notify();
    t2_finished.WaitForNotification();
  }

  EXPECT_THAT(t1_status, IsOk());
  EXPECT_THAT(t2_status, IsOk());

  // After t1 exited config-assigner and returned its BorrowedMlirContext, idle
  // pooled contexts remained intact for t2 and borrowing reused an existing
  // context without creating a new one.
  EXPECT_EQ(t2_created_after_t1_exit, initial_pool_size);
  EXPECT_EQ(t2_available_after_t1_exit, initial_pool_size - 1);
  EXPECT_EQ(t2_created_after_borrow, initial_pool_size);

  // Once t2 (the last active config-assigner) exited, all idle pooled contexts
  // were cleared, leaving only t2's returned BorrowedMlirContext.
  EXPECT_EQ(compiler.mlir_context_pool().num_created(), 1);
  EXPECT_EQ(compiler.mlir_context_pool().num_available(), 1);
}

TEST(GpuCompilerMlirContextPoolTest, ConcurrentExitAndEnterHasNoToctouRace) {
  TestGpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(Compiler::CompileOptions options,
                       MakeDevicelessCompileOptions());

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "toctou_test", 2);

  constexpr int kIterations = 16;
  for (int i = 0; i < kIterations; ++i) {
    // Ensure Clear() has multiple real MLIRContext instances to destroy so the
    // exit-vs-enter window is exercised thoroughly.
    ASSERT_THAT(compiler.mlir_context_pool().Preallocate(4), IsOk());

    absl::Notification b_ready_to_enter;
    absl::Notification a_exiting;
    absl::Notification a_finished;
    absl::Notification b_finished;

    size_t b_created_before_a_done = 0;
    size_t b_created_after_a_done = 0;
    size_t b_available_after_a_done = 0;

    compiler.SetPostLayoutHook([&](HloModule* module) {
      if (module->name() == "enter") {
        b_ready_to_enter.Notify();
        a_exiting.WaitForNotification();
      }
    });

    compiler.SetConfigAssignerHook([&](HloPassPipeline*, HloModule* module,
                                       MlirContextPool* pool) -> absl::Status {
      if (module->name() == "exit") {
        b_ready_to_enter.WaitForNotification();
        a_exiting.Notify();
        return absl::OkStatus();
      }
      // Borrow and return two contexts while inside config-assigner. If the
      // exiting thread's Clear() ever raced into this active window, it would
      // destroy these idle contexts and reduce num_created() before a_finished.
      {
        ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject c1,
                         pool->GetOrCreate());
        ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject c2,
                         pool->GetOrCreate());
      }
      b_created_before_a_done = pool->num_created();
      a_finished.WaitForNotification();
      b_created_after_a_done = pool->num_created();
      b_available_after_a_done = pool->num_available();
      return absl::OkStatus();
    });

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> exit_mod,
                         MakeMinimalModule("exit"));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> enter_mod,
                         MakeMinimalModule("enter"));

    absl::Status exit_status;
    absl::Status enter_status;
    thread_pool.Schedule([&] {
      exit_status = compiler
                        .RunHloPasses(std::move(exit_mod),
                                      /*stream_exec=*/nullptr, options)
                        .status();
      a_finished.Notify();
    });
    thread_pool.Schedule([&] {
      enter_status = compiler
                         .RunHloPasses(std::move(enter_mod),
                                       /*stream_exec=*/nullptr, options)
                         .status();
      b_finished.Notify();
    });

    a_finished.WaitForNotification();
    b_finished.WaitForNotification();

    ASSERT_THAT(exit_status, IsOk());
    ASSERT_THAT(enter_status, IsOk());
    EXPECT_GE(b_created_after_a_done, b_created_before_a_done);
    EXPECT_GE(b_available_after_a_done, 2);
    EXPECT_EQ(compiler.mlir_context_pool().num_created(), 1);
    EXPECT_EQ(compiler.mlir_context_pool().num_available(), 1);
  }
}

}  // namespace
}  // namespace xla::gpu
