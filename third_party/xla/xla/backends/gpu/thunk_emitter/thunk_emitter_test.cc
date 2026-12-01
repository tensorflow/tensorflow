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

#include "xla/backends/gpu/thunk_emitter/thunk_emitter.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/cubin_custom_kernel_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/buffer_value.h"
#include "xla/service/gpu/target_constants.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr absl::string_view kScheduledHloWithConstantAndFusion = R"hlo(
HloModule test, is_scheduled=true

fused_computation {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  ROOT add = f32[4] add(p0, p1)
}

ENTRY main {
  p0 = f32[4] parameter(0)
  c = f32[4] constant({1, 2, 3, 4})
  ROOT fusion = f32[4] fusion(p0, c), kind=kLoop, calls=fused_computation
}
)hlo";

// Two independent chains of fusions. The fusions change the buffer size, so
// they cannot share buffers with their operands in place. A sequential ordering
// lets the second chain reuse the temp buffer of the first one, whereas a
// dependency-only ordering cannot, because the chains are unordered with
// respect to each other.
constexpr absl::string_view kScheduledHloWithIndependentChains = R"hlo(
HloModule test, is_scheduled=true

negate_a {
  p0 = f32[1024] parameter(0)
  ROOT negate = f32[1024] negate(p0)
}

slice_b {
  p0 = f32[1024] parameter(0)
  ROOT slice = f32[512] slice(p0), slice={[0:512]}
}

negate_c {
  p0 = f32[1024] parameter(0)
  ROOT negate = f32[1024] negate(p0)
}

slice_d {
  p0 = f32[1024] parameter(0)
  ROOT slice = f32[512] slice(p0), slice={[0:512]}
}

add_computation {
  p0 = f32[512] parameter(0)
  p1 = f32[512] parameter(1)
  ROOT add = f32[512] add(p0, p1)
}

ENTRY main {
  p0 = f32[1024] parameter(0)
  a = f32[1024] fusion(p0), kind=kLoop, calls=negate_a
  b = f32[512] fusion(a), kind=kLoop, calls=slice_b
  c = f32[1024] fusion(p0), kind=kLoop, calls=negate_c
  d = f32[512] fusion(c), kind=kLoop, calls=slice_d
  ROOT r = f32[512] fusion(b, d), kind=kLoop, calls=add_computation
}
)hlo";

// Compiles `module` to thunks for an H100 topology, using `llvm_compiler` to
// compile the emitted LLVM modules. The module's debug options are read at the
// time of the call.
absl::StatusOr<CompileModuleResults> CompileToThunks(
    HloModule* module, LlvmIrCompiler llvm_compiler) {
  ABSL_ASSIGN_OR_RETURN(
      GpuTopology gpu_topology,
      GetGpuTopologyForPlatform("nvidia_h100", /*num_partitions=*/1,
                                /*num_hosts_per_partition=*/1,
                                /*num_devices_per_host=*/1));
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "compile", 2);
  CubinCustomKernelCompiler kernel_compiler(
      std::move(llvm_compiler),
      gpu_topology.gpu_target_config().device_description,
      module->config().debug_options(), gpu_topology,
      llvm::Triple(nvptx::TargetTriple()), nvptx::DataLayout(), &thread_pool);

  llvm::LLVMContext llvm_context;
  GpuAliasInfo alias_info(gpu_topology.gpu_target_config().device_description);
  BufferValue::SizeFunction buffer_size_bytes_function =
      [](const BufferValue& buffer_value) {
        return ShapeUtil::ByteSizeOf(buffer_value.shape(), /*pointer_size=*/8);
      };
  llvm_ir::LLVMCommandLineOptionsReleasableLock llvm_options_lock({});
  MlirContextPool mlir_context_pool([]() { return CreateMlirContext(); });

  return CompileModuleToThunks(
      module, &llvm_context, nvptx::TargetTriple(), nvptx::DataLayout(),
      se::cuda::kCudaPlatformId, gpu_topology, &alias_info,
      std::move(buffer_size_bytes_function), llvm_options_lock,
      &kernel_compiler, xla::cpu::TargetMachineOptions{}, &mlir_context_pool);
}

using CompileModuleToLlvmIrTest = HloHardwareIndependentTestBase;

TEST_F(CompileModuleToLlvmIrTest,
       AwaitsInFlightThunkCompilationWhenConstantsModuleCompilationFails) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kScheduledHloWithConstantAndFusion));

  absl::Notification constants_compile_started;
  std::atomic<bool> fusion_compile_finished = false;
  auto llvm_compiler =
      [&](llvm::Module& llvm_module,
          absl::optional_ref<const GpuKernelSpec> spec,
          absl::string_view kernel_fingerprint,
          const se::DeviceDescription& descr,
          const DebugOptions& opts) -> absl::StatusOr<std::vector<uint8_t>> {
    if (llvm_module.empty()) {
      constants_compile_started.Notify();
      return absl::InternalError("Failed to compile constants module");
    }
    constants_compile_started.WaitForNotification();
    fusion_compile_finished.store(true, std::memory_order_seq_cst);
    return std::vector<uint8_t>{1};
  };

  EXPECT_THAT(CompileToThunks(module.get(), std::move(llvm_compiler)),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to compile constants module")));
  EXPECT_TRUE(fusion_compile_finished.load(std::memory_order_seq_cst));
}

TEST_F(CompileModuleToLlvmIrTest,
       AwaitsInFlightConstantsCompilationWhenThunkCompilationFails) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kScheduledHloWithConstantAndFusion));

  absl::Notification fusion_compile_started;
  std::atomic<bool> constants_compile_finished = false;
  auto llvm_compiler =
      [&](llvm::Module& llvm_module,
          absl::optional_ref<const GpuKernelSpec> spec,
          absl::string_view kernel_fingerprint,
          const se::DeviceDescription& descr,
          const DebugOptions& opts) -> absl::StatusOr<std::vector<uint8_t>> {
    if (llvm_module.empty()) {
      fusion_compile_started.WaitForNotification();
      constants_compile_finished.store(true, std::memory_order_seq_cst);
      return std::vector<uint8_t>{1};
    }
    fusion_compile_started.Notify();
    return absl::InternalError("Failed to compile fusion module");
  };

  EXPECT_THAT(CompileToThunks(module.get(), std::move(llvm_compiler)),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to compile fusion module")));
  EXPECT_TRUE(constants_compile_finished.load(std::memory_order_seq_cst));
}

// Observable results of compiling `kScheduledHloWithIndependentChains`.
struct CompileStats {
  // Total size of the temp allocations.
  int64_t temp_size;
  // Number of emitted thunks that carry a concurrent region id.
  int64_t num_thunks_with_region_id;
};

class CommandBufferSchedulingModeTest : public HloHardwareIndependentTestBase {
 protected:
  // Compiles `kScheduledHloWithIndependentChains` with the given command
  // buffer scheduling mode and enabled command types.
  absl::StatusOr<CompileStats> Compile(
      DebugOptions::CommandBufferSchedulingMode scheduling_mode,
      absl::Span<const DebugOptions::CommandBufferCmdType> command_types) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<VerifiedHloModule> module,
        ParseAndReturnVerifiedModule(kScheduledHloWithIndependentChains));
    DebugOptions debug_options = module->config().debug_options();
    debug_options.set_xla_gpu_command_buffer_scheduling_mode(scheduling_mode);
    debug_options.clear_xla_gpu_enable_command_buffer();
    for (DebugOptions::CommandBufferCmdType type : command_types) {
      debug_options.add_xla_gpu_enable_command_buffer(type);
    }
    module->mutable_config().set_debug_options(debug_options);

    ABSL_ASSIGN_OR_RETURN(
        CompileModuleResults results,
        CompileToThunks(
            module.get(),
            [](llvm::Module& llvm_module,
               absl::optional_ref<const GpuKernelSpec> spec,
               absl::string_view kernel_fingerprint,
               const se::DeviceDescription& descr, const DebugOptions& opts)
                -> absl::StatusOr<std::vector<uint8_t>> {
              return std::vector<uint8_t>{1};
            }));
    int64_t num_thunks_with_region_id = 0;
    for (const std::unique_ptr<Thunk>& thunk : results.executable->thunks()) {
      if (thunk->concurrent_region_id().has_value()) {
        ++num_thunks_with_region_id;
      }
    }
    return CompileStats{results.buffer_assignment->temp_allocation_total_size(),
                        num_thunks_with_region_id};
  }
};

TEST_F(CommandBufferSchedulingModeTest,
       SchedulingModeIsIgnoredWhenCommandBuffersAreDisabled) {
  ASSERT_OK_AND_ASSIGN(CompileStats sequential,
                       Compile(DebugOptions::LHS, /*command_types=*/{}));
  ASSERT_OK_AND_ASSIGN(CompileStats concurrent,
                       Compile(DebugOptions::CONCURRENT, /*command_types=*/{}));
  ASSERT_OK_AND_ASSIGN(
      CompileStats concurrent_regions,
      Compile(DebugOptions::CONCURRENT_REGIONS, /*command_types=*/{}));
  EXPECT_EQ(concurrent.temp_size, sequential.temp_size);
  EXPECT_EQ(concurrent_regions.temp_size, sequential.temp_size);
}

TEST_F(CommandBufferSchedulingModeTest,
       NoConcurrentRegionIdsWhenCommandBuffersAreDisabled) {
  ASSERT_OK_AND_ASSIGN(
      CompileStats stats,
      Compile(DebugOptions::CONCURRENT_REGIONS, /*command_types=*/{}));
  EXPECT_EQ(stats.num_thunks_with_region_id, 0);
}

TEST_F(CommandBufferSchedulingModeTest,
       ConcurrentRegionIdsAreSetWhenCommandBuffersAreEnabled) {
  ASSERT_OK_AND_ASSIGN(
      CompileStats stats,
      Compile(DebugOptions::CONCURRENT_REGIONS, {DebugOptions::FUSION}));
  EXPECT_GT(stats.num_thunks_with_region_id, 0);
}

TEST_F(CommandBufferSchedulingModeTest,
       ConcurrentSchedulingModeIsHonoredWhenCommandBuffersAreEnabled) {
  ASSERT_OK_AND_ASSIGN(CompileStats sequential,
                       Compile(DebugOptions::LHS, {DebugOptions::FUSION}));
  ASSERT_OK_AND_ASSIGN(
      CompileStats concurrent,
      Compile(DebugOptions::CONCURRENT, {DebugOptions::FUSION}));
  EXPECT_GT(concurrent.temp_size, sequential.temp_size);
}

}  // namespace
}  // namespace xla::gpu
