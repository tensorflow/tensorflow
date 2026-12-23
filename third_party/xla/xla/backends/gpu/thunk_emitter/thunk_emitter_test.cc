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
#include <optional>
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
#include "absl/synchronization/notification.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/cubin_custom_kernel_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/libraries/cub/cub_support_utils.h"
#include "xla/backends/gpu/libraries/native_custom_call_thunks/native_custom_call_emitter_context.h"
#include "xla/backends/gpu/libraries/native_custom_call_thunks/native_custom_call_handler_registry.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/buffer_value.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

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
    HloModule* module, LlvmIrCompiler llvm_compiler,
    std::optional<KernelCacheView> kernel_cache) {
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
      &kernel_compiler, xla::cpu::TargetMachineOptions{}, &mlir_context_pool,
      std::move(kernel_cache));
}

absl::StatusOr<CompileModuleResults> CompileToThunks(
    HloModule* module, LlvmIrCompiler llvm_compiler) {
  return CompileToThunks(module, std::move(llvm_compiler),
                         /*kernel_cache=*/std::nullopt);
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

absl::Status NoOpCubSortFfiExecute() { return absl::OkStatus(); }

XLA_FFI_DEFINE_HANDLER(kNoOpCubSortFfiExecute, NoOpCubSortFfiExecute,
                       ffi::Ffi::Bind());

TEST_F(CompileModuleToLlvmIrTest,
       CubSortNativeHandlerIsSkippedForNonCudaTargets) {
  constexpr absl::string_view kScheduledCubSortHlo = R"hlo(
HloModule test, is_scheduled=true

ENTRY main {
  %keys = f32[1024]{0} parameter(0)
  %values = u32[1024]{0} parameter(1)
  %sort_keys = (f32[1024]{0}, u8[10240]{0}) custom-call(%keys),
      custom_call_target="xla.gpu.ext.cub_sort_keys",
      api_version=API_VERSION_TYPED_FFI,
      backend_config={descending = false, batch_size = 1 : i64}
  %sort_pairs = (f32[1024]{0}, u32[1024]{0}, u8[20480]{0})
      custom-call(%keys, %values),
      custom_call_target="xla.gpu.ext.cub_sort_pairs",
      api_version=API_VERSION_TYPED_FFI,
      backend_config={descending = false, batch_size = 1 : i64}
  ROOT %out = ((f32[1024]{0}, u8[10240]{0}),
               (f32[1024]{0}, u32[1024]{0}, u8[20480]{0}))
      tuple(%sort_keys, %sort_pairs)
}
)hlo";

  static std::atomic<int> native_handler_calls{0};
  static bool registered_test_native_handlers = false;
  native_handler_calls.store(0, std::memory_order_seq_cst);
  NativeCustomCallHandlerRegistry& registry =
      NativeCustomCallHandlerRegistry::GetGlobal();
  for (absl::string_view target :
       {kCubDeviceRadixSortKeysTarget, kCubDeviceRadixSortPairsTarget}) {
    if (!registry.Lookup(target).has_value()) {
      registered_test_native_handlers = true;
      ASSERT_OK(registry.Register(
          target,
          [](const HloCustomCallInstruction&,
             const NativeCustomCallEmitterContext& ctx)
              -> absl::StatusOr<ThunkSequence> {
            native_handler_calls.fetch_add(1, std::memory_order_seq_cst);
            if (!ctx.GetDeviceDescription().gpu_compute_capability().IsCuda()) {
              return absl::FailedPreconditionError(
                  "CUDA CUB sort native handler invoked for non-CUDA target");
            }
            return ThunkSequence::Empty();
          }));
    }
    if (!ffi::FindHandler(target, "ROCM").ok()) {
      ASSERT_OK(ffi::RegisterHandler(
          ffi::GetXlaFfiApi(), target, "ROCM",
          {/*instantiate=*/nullptr, /*prepare=*/nullptr,
           /*initialize=*/nullptr, /*execute=*/kNoOpCubSortFfiExecute},
          static_cast<uint32_t>(ffi::Traits::kCmdBufferCompatible)));
    }
  }

  auto collect_custom_call_targets = [](const CompileModuleResults& results) {
    std::vector<std::string> targets;
    for (const std::unique_ptr<Thunk>& thunk : results.executable->thunks()) {
      if (thunk->kind() == Thunk::kCustomCall) {
        targets.push_back(
            static_cast<const CustomCallThunk*>(thunk.get())->target_name());
      }
    }
    return targets;
  };

  auto dummy_llvm_compiler =
      [](llvm::Module&, absl::optional_ref<const GpuKernelSpec>,
         absl::string_view, const se::DeviceDescription&,
         const DebugOptions&) -> absl::StatusOr<std::vector<uint8_t>> {
    return absl::UnimplementedError("Unexpected LLVM compilation");
  };
  auto buffer_size_bytes_function = [](const BufferValue& buffer_value) {
    return ShapeUtil::ByteSizeOf(buffer_value.shape(), /*pointer_size=*/8);
  };
  llvm_ir::LLVMCommandLineOptionsReleasableLock llvm_options_lock({});
  MlirContextPool mlir_context_pool([]() { return CreateMlirContext(); });

  // Non-CUDA (ROCm) compilation must skip the globally registered CUDA CUB sort
  // native handler and fall through to EmitGenericCustomCall (CustomCallThunk).
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kScheduledCubSortHlo));
    ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto target_proto,
                         GetGpuTargetConfig(GpuModel::MI200));
    ASSERT_OK_AND_ASSIGN(GpuTargetConfig target_config,
                         GpuTargetConfig::FromProto(target_proto));
    GpuTopology rocm_topology =
        GetSingleDeviceGpuTopology("rocm", target_config);

    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "compile", 1);
    CubinCustomKernelCompiler kernel_compiler(
        dummy_llvm_compiler,
        rocm_topology.gpu_target_config().device_description,
        module->config().debug_options(), rocm_topology,
        llvm::Triple(amdgpu::TargetTriple()), amdgpu::DataLayout(),
        &thread_pool);
    llvm::LLVMContext llvm_context;
    GpuAliasInfo alias_info(
        rocm_topology.gpu_target_config().device_description);

    ASSERT_OK_AND_ASSIGN(
        CompileModuleResults results,
        CompileModuleToThunks(
            module.get(), &llvm_context, amdgpu::TargetTriple(),
            amdgpu::DataLayout(), se::rocm::kROCmPlatformId, rocm_topology,
            &alias_info, buffer_size_bytes_function, llvm_options_lock,
            &kernel_compiler, xla::cpu::TargetMachineOptions{},
            &mlir_context_pool, /*kernel_cache=*/std::nullopt));
    EXPECT_EQ(native_handler_calls.load(std::memory_order_seq_cst), 0);
    EXPECT_THAT(collect_custom_call_targets(results),
                ElementsAre(kCubDeviceRadixSortKeysTarget,
                            kCubDeviceRadixSortPairsTarget));
  }

  // CUDA compilation must dispatch both targets through the native handler
  // instead of falling through to CustomCallThunk.
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kScheduledCubSortHlo));
    ASSERT_OK_AND_ASSIGN(
        GpuTopology cuda_topology,
        GetGpuTopologyForPlatform("nvidia_h100", /*num_partitions=*/1,
                                  /*num_hosts_per_partition=*/1,
                                  /*num_devices_per_host=*/1));

    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "compile", 1);
    CubinCustomKernelCompiler kernel_compiler(
        dummy_llvm_compiler,
        cuda_topology.gpu_target_config().device_description,
        module->config().debug_options(), cuda_topology,
        llvm::Triple(nvptx::TargetTriple()), nvptx::DataLayout(), &thread_pool);
    llvm::LLVMContext llvm_context;
    GpuAliasInfo alias_info(
        cuda_topology.gpu_target_config().device_description);

    ASSERT_OK_AND_ASSIGN(
        CompileModuleResults results,
        CompileModuleToThunks(
            module.get(), &llvm_context, nvptx::TargetTriple(),
            nvptx::DataLayout(), se::cuda::kCudaPlatformId, cuda_topology,
            &alias_info, buffer_size_bytes_function, llvm_options_lock,
            &kernel_compiler, xla::cpu::TargetMachineOptions{},
            &mlir_context_pool, /*kernel_cache=*/std::nullopt));
    if (registered_test_native_handlers) {
      EXPECT_EQ(native_handler_calls.load(std::memory_order_seq_cst), 2);
    }
    EXPECT_THAT(collect_custom_call_targets(results), IsEmpty());
  }
}

TEST_F(CompileModuleToLlvmIrTest, RejectsFusedStableSort) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test, is_scheduled=true

compare {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT lt = pred[] compare(lhs, rhs), direction=LT
}

sort_fusion {
  p0 = f32[8]{0} parameter(0)
  ROOT sort = f32[8]{0} sort(p0), dimensions={0}, is_stable=true, to_apply=compare
}

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  ROOT fusion = f32[8]{0} fusion(p0), kind=kCustom, calls=sort_fusion
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto dummy_llvm_compiler =
      [](llvm::Module&, absl::optional_ref<const GpuKernelSpec>,
         absl::string_view, const se::DeviceDescription&,
         const DebugOptions&) -> absl::StatusOr<std::vector<uint8_t>> {
    return absl::UnimplementedError("Unexpected LLVM compilation");
  };
  EXPECT_THAT(CompileToThunks(module.get(), dummy_llvm_compiler),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Stable sort not supported")));
}

TEST_F(CompileModuleToLlvmIrTest,
       TritonFusionSeparatesCacheEntriesByPdlLaunch) {
  constexpr absl::string_view kScheduledTritonHlo = R"hlo(
    HloModule test, is_scheduled=true

    triton_comp0 {
      p0 = f32[128,128] parameter(0)
      ROOT abs = f32[128,128] abs(p0)
    }

    triton_comp1 {
      p0 = f32[128,128] parameter(0)
      ROOT abs = f32[128,128] abs(p0)
    }

    triton_comp2 {
      p0 = f32[128,128] parameter(0)
      ROOT abs = f32[128,128] abs(p0)
    }

    ENTRY main {
      p0 = f32[128,128] parameter(0)
      p1 = f32[128,128] parameter(1)
      p2 = f32[128,128] parameter(2)
      f0 = f32[128,128] fusion(p0), kind=kCustom, calls=triton_comp0,
        backend_config={"fusion_backend_config":{
          "kind":"__triton",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["4","128"]}],
                                       "num_warps":"4",
                                       "num_ctas":1,
                                       "num_stages":1}}}
      f1 = f32[128,128] fusion(p1), kind=kCustom, calls=triton_comp1,
        backend_config={"fusion_backend_config":{
          "kind":"__triton",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["4","128"]}],
                                       "num_warps":"4",
                                       "num_ctas":1,
                                       "num_stages":1}}},
        frontend_attributes={xla.pdl_launch="true"}
      f2 = f32[128,128] fusion(p2), kind=kCustom, calls=triton_comp2,
        backend_config={"fusion_backend_config":{
          "kind":"__triton",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["4","128"]}],
                                       "num_warps":"4",
                                       "num_ctas":1,
                                       "num_stages":1}}},
        frontend_attributes={xla.pdl_launch="true"}
      ROOT out = (f32[128,128], f32[128,128], f32[128,128]) tuple(f0, f1, f2)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kScheduledTritonHlo));
  std::atomic<int> compile_calls = 0;
  auto llvm_compiler =
      [&](llvm::Module&, absl::optional_ref<const GpuKernelSpec>,
          absl::string_view, const se::DeviceDescription&,
          const DebugOptions&) -> absl::StatusOr<std::vector<uint8_t>> {
    compile_calls.fetch_add(1, std::memory_order_seq_cst);
    return std::vector<uint8_t>{1};
  };

  ASSERT_OK(CompileToThunks(module.get(), std::move(llvm_compiler)));
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 2);
}

TEST_F(CompileModuleToLlvmIrTest,
       SharedCacheReusesCompiledKernelsAcrossCompiles) {
  constexpr absl::string_view kScheduledNegateHlo = R"hlo(
    HloModule test, is_scheduled=true

    fused_comp {
      p0 = f32[4] parameter(0)
      ROOT neg = f32[4] negate(p0)
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      ROOT fusion = f32[4] fusion(p0), kind=kLoop, calls=fused_comp
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(
      GpuTopology gpu_topology,
      GetGpuTopologyForPlatform("nvidia_h100", /*num_partitions=*/1,
                                /*num_hosts_per_partition=*/1,
                                /*num_devices_per_host=*/1));
  const se::DeviceDescription& device =
      gpu_topology.gpu_target_config().device_description;
  SharedKernelCache shared_cache(/*max_entries=*/16);
  std::atomic<int> compile_calls = 0;
  auto llvm_compiler =
      [&compile_calls](
          llvm::Module&, absl::optional_ref<const GpuKernelSpec>,
          absl::string_view, const se::DeviceDescription&,
          const DebugOptions&) -> absl::StatusOr<std::vector<uint8_t>> {
    const uint8_t tag = static_cast<uint8_t>(
        compile_calls.fetch_add(1, std::memory_order_seq_cst) + 1);
    return std::vector<uint8_t>{tag};
  };
  auto compile_module = [&](int opt_level, std::string disk_cache_file,
                            std::optional<KernelCacheView> override_view)
      -> absl::StatusOr<CompileModuleResults> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(kScheduledNegateHlo));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_backend_optimization_level(opt_level);
    std::optional<KernelCacheView> view =
        override_view.has_value() ? override_view
                                  : shared_cache.MakeView(*module, device);
    if (!disk_cache_file.empty()) {
      module->mutable_config()
          .mutable_debug_options()
          .set_xla_gpu_kernel_cache_file(disk_cache_file);
    }
    return CompileToThunks(module.get(), llvm_compiler, std::move(view));
  };
  auto collect_cubins = [](const CompileModuleResults& results) {
    std::vector<std::vector<uint8_t>> cubins;
    for (const std::unique_ptr<Thunk>& thunk : results.executable->thunks()) {
      if (thunk->kind() == Thunk::kCustomKernel) {
        std::optional<se::CudaCubinInMemory> cubin =
            static_cast<const CustomKernelThunk*>(thunk.get())
                ->custom_kernel()
                .kernel_loader_spec()
                .cuda_cubin_in_memory();
        if (cubin.has_value()) {
          cubins.emplace_back(cubin->cubin_bytes.begin(),
                              cubin->cubin_bytes.end());
        }
      }
    }
    return cubins;
  };

  ASSERT_OK_AND_ASSIGN(
      CompileModuleResults first_results,
      compile_module(/*opt_level=*/2, /*disk_cache_file=*/"", std::nullopt));
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 1);
  EXPECT_THAT(collect_cubins(first_results), ElementsAre(ElementsAre(1)));

  ASSERT_OK_AND_ASSIGN(
      CompileModuleResults second_results,
      compile_module(/*opt_level=*/2, /*disk_cache_file=*/"", std::nullopt));
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 1);
  EXPECT_THAT(collect_cubins(second_results), ElementsAre(ElementsAre(1)));

  ASSERT_OK_AND_ASSIGN(
      CompileModuleResults third_results,
      compile_module(/*opt_level=*/0, /*disk_cache_file=*/"", std::nullopt));
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 2);
  EXPECT_THAT(collect_cubins(third_results), ElementsAre(ElementsAre(2)));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> base_module,
                       ParseAndReturnVerifiedModule(kScheduledNegateHlo));
  base_module->mutable_config()
      .mutable_debug_options()
      .set_xla_backend_optimization_level(2);
  std::optional<KernelCacheView> explicit_view =
      shared_cache.MakeView(*base_module, device);
  ASSERT_TRUE(explicit_view.has_value());

  std::string disk_cache_file;
  ASSERT_TRUE(tsl::Env::Default()->LocalTempFilename(&disk_cache_file));
  tsl::Env::Default()->DeleteFile(disk_cache_file).IgnoreError();
  ASSERT_OK_AND_ASSIGN(
      CompileModuleResults disk_cache_results,
      compile_module(/*opt_level=*/2, disk_cache_file, explicit_view));
  tsl::Env::Default()->DeleteFile(disk_cache_file).IgnoreError();
  EXPECT_EQ(compile_calls.load(std::memory_order_seq_cst), 3);
  EXPECT_THAT(collect_cubins(disk_cache_results), ElementsAre(ElementsAre(3)));
}
}  // namespace
}  // namespace xla::gpu
