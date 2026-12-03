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
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/types/optional_ref.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/cubin_custom_kernel_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/libraries/native_custom_call_thunks/native_custom_call_emitter_context.h"
#include "xla/backends/gpu/libraries/native_custom_call_thunks/native_custom_call_handler_registry.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/buffer_value.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/target_constants.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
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

using CompileModuleToLlvmIrTest = HloHardwareIndependentTestBase;

TEST_F(CompileModuleToLlvmIrTest,
       AwaitsInFlightThunkCompilationWhenConstantsModuleCompilationFails) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kScheduledHloWithConstantAndFusion));
  ASSERT_OK_AND_ASSIGN(
      GpuTopology gpu_topology,
      GetGpuTopologyForPlatform("nvidia_h100", /*num_partitions=*/1,
                                /*num_hosts_per_partition=*/1,
                                /*num_devices_per_host=*/1));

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

  EXPECT_THAT(CompileModuleToThunks(
                  module.get(), &llvm_context, nvptx::TargetTriple(),
                  nvptx::DataLayout(), se::cuda::kCudaPlatformId, gpu_topology,
                  &alias_info, std::move(buffer_size_bytes_function),
                  llvm_options_lock, &kernel_compiler,
                  xla::cpu::TargetMachineOptions{}, &mlir_context_pool),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to compile constants module")));
  EXPECT_TRUE(fusion_compile_finished.load(std::memory_order_seq_cst));
}

TEST_F(CompileModuleToLlvmIrTest,
       AwaitsInFlightConstantsCompilationWhenThunkCompilationFails) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kScheduledHloWithConstantAndFusion));
  ASSERT_OK_AND_ASSIGN(
      GpuTopology gpu_topology,
      GetGpuTopologyForPlatform("nvidia_h100", /*num_partitions=*/1,
                                /*num_hosts_per_partition=*/1,
                                /*num_devices_per_host=*/1));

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

  EXPECT_THAT(CompileModuleToThunks(
                  module.get(), &llvm_context, nvptx::TargetTriple(),
                  nvptx::DataLayout(), se::cuda::kCudaPlatformId, gpu_topology,
                  &alias_info, std::move(buffer_size_bytes_function),
                  llvm_options_lock, &kernel_compiler,
                  xla::cpu::TargetMachineOptions{}, &mlir_context_pool),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to compile fusion module")));
  EXPECT_TRUE(constants_compile_finished.load(std::memory_order_seq_cst));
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
            &mlir_context_pool));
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
            &mlir_context_pool));
    if (registered_test_native_handlers) {
      EXPECT_EQ(native_handler_calls.load(std::memory_order_seq_cst), 2);
    }
    EXPECT_THAT(collect_custom_call_targets(results), IsEmpty());
  }
}

}  // namespace
}  // namespace xla::gpu
