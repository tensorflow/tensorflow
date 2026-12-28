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

#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/executable.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_compiler.h"
#include "xla/shape_util.h"
#include "xla/tests/codegen_utils.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

std::unique_ptr<VerifiedHloModule>
GpuPjRtCodegenTest::CreateNewVerifiedModuleWithFTZ(bool ftz) {
  HloModuleConfig config;
  DebugOptions debug_options =
      HloHardwareIndependentTestBase::GetDebugOptionsForTest();
  debug_options.set_xla_gpu_ftz(ftz);
  config.set_debug_options(debug_options);

  return std::make_unique<VerifiedHloModule>(
      TestName(), config, /*verifier_layout_sensitive=*/true,
      /*allow_mixed_precision_in_hlo_verifier=*/false,
      ShapeUtil::ByteSizeOfElements);
}

void GpuPjRtCodegenTest::CompileAndOptionallyVerifyPtx(
    std::unique_ptr<VerifiedHloModule> hlo_module, absl::string_view pattern,
    bool run_optimization_passes) {
  GpuCompiler* gpu_compiler = dynamic_cast<GpuCompiler*>(compiler());
  CHECK_NOTNULL(gpu_compiler);

  std::unique_ptr<HloModule> module = std::move(hlo_module);

  if (run_optimization_passes) {
    // Run optimization passes before we set the hook so that we don't capture
    // intermediate compilations from autotuner.
    auto status_or_module = gpu_compiler->RunHloPasses(
        std::move(module), /*stream_exec=*/nullptr, compile_options_);
    ASSERT_OK(status_or_module);
    module = std::move(*status_or_module);
  }

  std::string ptx_str;
  gpu_compiler->SetAsmHook([&](absl::string_view ptx) { ptx_str += ptx; });

  auto status_or_executable = gpu_compiler->RunBackend(
      std::move(module), /*stream_exec=*/nullptr, compile_options_);
  gpu_compiler->RemoveAsmHook();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(status_or_executable));

  // On ROCM and oneAPI platforms the "ptx" string is not populated for the
  // compiled executable, and hence the "ptx_str" will be empty. So disabling
  // the pattern check on ROCm and oneAPI platforms
  if (!IsBuiltWithRocm() && !IsBuiltWithOneAPI()) {
    absl::StatusOr<bool> filecheck_result = RunFileCheck(ptx_str, pattern);
    ASSERT_TRUE(filecheck_result.ok());
    EXPECT_TRUE(filecheck_result.value());
  }
}

std::string GpuPjRtCodegenTest::MakePlatformSpecificLlvm(
    absl::string_view input) {
  return absl::StrReplaceAll(
      input,
      {{"KERNEL_ANNOTATION", GpuKernelType() + " void"},
       {"BARRIER()", GpuBarrier()},
       {"BARRIER_ARRIVE(", GpuBarrierArrivePrefix()},
       {"BARRIER_WAIT(", GpuBarrierWaitPrefix()},
       {"SHUFFLE", IsBuiltWithRocm() ? "i32 @llvm.amdgcn.ds.swizzle"
                                     : "float @llvm.nvvm.shfl.sync.down.f32"},
       {"TIDX", IsBuiltWithRocm() ? "@llvm.amdgcn.workitem.id.x"
                                  : "@llvm.nvvm.read.ptx.sreg.tid.x"},
       {"LCAL", IsBuiltWithRocm() ? "%[[LOGICAL_T1:.*]] = call { i1, i64 } "
                                    "@llvm.amdgcn.if.i64(i1 %[[LOGICAL_T0]])"
                                  : "0"},
       {"EXTV",
        IsBuiltWithRocm()
            ? "%[[LOGICAL_T2:.*]] = extractvalue { i1, i64 } %[[LOGICAL_T1]], 0"
            : "0"},
       {"BR_CAL",
        IsBuiltWithRocm() ? "br i1 %[[LOGICAL_T2]]," : "br i1 %[[LOGICAL_T0]]"},
       {"STORE_v$0FLOAT", IsBuiltWithOneAPI()
                              ? "@llvm.spv.store.v$0f32.p1(<$0 x float>"
                              : "store <$0 x float>"},
       {"LINEAR_GEP_IDX1",
        IsBuiltWithOneAPI()
            ? "@llvm.spv.gep.{{[a-z0-9.]+}}({{.*}}ptr"
              "{{( addrspace\\([0-9]+\\))?}} {{.*}}i64 %[[idx1]]"
            : "getelementptr {{.*}} ptr{{( addrspace\\([0-9]+\\))?}} "
              "{{.*}}i64 %[[idx1]]"}});
}

absl::StatusOr<std::unique_ptr<Executable>>
GpuPjRtCodegenTest::CompileToExecutable(std::unique_ptr<HloModule> hlo_module,
                                        bool run_optimization_passes) {
  return xla::CompileToExecutable(compiler(), compile_options_,
                                  std::move(hlo_module),
                                  run_optimization_passes);
}

absl::Status GpuPjRtCodegenTest::CompileAndVerifyIr(
    std::unique_ptr<HloModule> hlo_module, absl::string_view expected_llvm_ir,
    bool match_optimized_ir, bool run_optimization_passes,
    bool match_ir_from_hlo_passes) {
  auto llvm_compiler = absl::down_cast<LLVMCompiler*>(compiler());
  return xla::CompileAndVerifyIr(
      llvm_compiler, compile_options_, std::move(hlo_module), expected_llvm_ir,
      match_optimized_ir, run_optimization_passes, match_ir_from_hlo_passes);
}

absl::Status GpuPjRtCodegenTest::CompileAndVerifyIr(
    absl::string_view hlo_text, absl::string_view expected_llvm_ir,
    bool match_optimized_ir, bool run_optimization_passes,
    bool match_ir_from_hlo_passes) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> hlo_module,
                   ParseAndReturnVerifiedModule(hlo_text));
  return CompileAndVerifyIr(std::move(hlo_module), expected_llvm_ir,
                            match_optimized_ir, run_optimization_passes,
                            match_ir_from_hlo_passes);
}

}  // namespace xla::gpu
