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

#ifndef XLA_BACKENDS_GPU_TESTS_GPU_PJRT_CODEGEN_TEST_H_
#define XLA_BACKENDS_GPU_TESTS_GPU_PJRT_CODEGEN_TEST_H_

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_runner_interface.h"

namespace xla::gpu {

// Tests that verify IR or PTX emitted by the GPU backend is as expected.
class GpuPjRtCodegenTest : public HloPjRtGpuTestBase {
 public:
  GpuPjRtCodegenTest() {
    for (auto tag : {HloRunnerPropertyTag::kUsingGpuCuda,
                     HloRunnerPropertyTag::kUsingGpuOneAPI,
                     HloRunnerPropertyTag::kUsingGpuRocm}) {
      if (test_runner().HasProperty(tag)) {
        runner_type_ = tag;
        break;
      }
    }
    compile_options_.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    compile_options_.early_exit_with_layouts = false;
  }

 protected:
  // Converts LLVM match to be platform-specific.
  std::string MakePlatformSpecificLlvm(absl::string_view input);

  // Like HloHardwareIndependentTestBase::CreateNewVerifiedModule(), with a flag
  // for configuring the ftz option.
  std::unique_ptr<VerifiedHloModule> CreateNewVerifiedModuleWithFTZ(bool ftz);

  // Compiles the given HLO module to PTX and verifies the PTX matches the given
  // FileCheck pattern.  (See http://llvm.org/docs/CommandGuide/FileCheck.html).
  // The "VerifyPtx" part only happens on the CUDA platform,
  // and hence the "Optionally" in function name.
  // For ROCm platform this routine will only do the "Compile" part.
  void CompileAndOptionallyVerifyPtx(
      std::unique_ptr<VerifiedHloModule> hlo_module, absl::string_view pattern,
      bool run_optimization_passes = true);

  // Compiles `hlo_module` with the GPU compiler. If `run_optimization_passes`
  // is true, also the HLO optimization pass pipeline is run.
  absl::StatusOr<std::unique_ptr<Executable>> CompileToExecutable(
      std::unique_ptr<HloModule> hlo_module, bool run_optimization_passes);

  // A thin wrapper around CompileAndVerifyIr.
  absl::Status CompileAndVerifyIr(std::unique_ptr<HloModule> module,
                                  absl::string_view expected_llvm_ir,
                                  bool match_optimized_ir = false,
                                  bool run_optimization_passes = true,
                                  bool match_ir_from_hlo_passes = false);

  // A thin wrapper around CompileAndVerifyIr that takes a string instead of a
  // HloModule.
  absl::Status CompileAndVerifyIr(absl::string_view hlo_text,
                                  absl::string_view expected_llvm_ir,
                                  bool match_optimized_ir = false,
                                  bool run_optimization_passes = true,
                                  bool match_ir_from_hlo_passes = false);

  bool IsBuiltWithRocm() const {
    return runner_type_ == HloRunnerPropertyTag::kUsingGpuRocm;
  }

  bool IsBuiltWithOneAPI() const {
    return runner_type_ == HloRunnerPropertyTag::kUsingGpuOneAPI;
  }

  std::string GpuKernelType() const {
    if (IsBuiltWithRocm()) {
      return "amdgpu_kernel";
    }
    if (IsBuiltWithOneAPI()) {
      return "spir_kernel";
    }
    return "ptx_kernel";
  }

  std::string GpuBarrier() const {
    if (IsBuiltWithRocm()) {
      return "void @llvm.amdgcn.s.barrier()";
    }
    if (IsBuiltWithOneAPI()) {
      return "spir_func void @_Z7barrierj(i32 3)";
    }
    return "void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)";
  }

  std::string GpuBarrierArrivePrefix() const {
    if (IsBuiltWithRocm()) {
      return "void @llvm.amdgcn.s.barrier.signal(i32 ";
    }

    return "ERROR: INSTRUCTION IS NOT DEFINED FOR PROVIDED TARGET";
  }

  std::string GpuBarrierWaitPrefix() const {
    if (IsBuiltWithRocm()) {
      return "void @llvm.amdgcn.s.barrier.wait(i16 ";
    }

    return "ERROR: INSTRUCTION IS NOT DEFINED FOR PROVIDED TARGET";
  }

 private:
  Compiler::CompileOptions compile_options_;
  HloRunnerPropertyTag::Type runner_type_{0};
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_TESTS_GPU_PJRT_CODEGEN_TEST_H_
