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

#include "xla/backends/gpu/target_lowering/amdgpu_backend.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/gpu/target_lowering/load_ir_module.h"
#include "xla/debug_options_flags.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {

namespace se = ::stream_executor;

using ::testing::IsEmpty;
using ::testing::Not;

// Collects every diagnostic of severity warning or error that LLVM reports on
// an `llvm::LLVMContext`. Remarks and notes are ignored.
class DiagnosticCollector {
 public:
  // Installs the collector on `context`. The collector must outlive any use of
  // `context`.
  void Install(llvm::LLVMContext& context) {
    context.setDiagnosticHandlerCallBack(&DiagnosticCollector::Handle, this);
  }

  const std::vector<std::string>& messages() const { return messages_; }

 private:
  static void Handle(const llvm::DiagnosticInfo* info, void* self) {
    if (info->getSeverity() != llvm::DS_Warning &&
        info->getSeverity() != llvm::DS_Error) {
      return;
    }
    std::string message;
    llvm::raw_string_ostream stream(message);
    llvm::DiagnosticPrinterRawOStream printer(stream);
    info->print(printer);
    static_cast<DiagnosticCollector*>(self)->messages_.push_back(
        std::move(message));
  }

  std::vector<std::string> messages_;
};

std::string TestDataPath(absl::string_view filename) {
  return tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "backends", "gpu",
                           "target_lowering", "tests_data", filename);
}

class AMDGPUBackendDiagnosticsTest
    : public ::testing::TestWithParam<std::string /*gfx_version*/> {};

TEST_P(AMDGPUBackendDiagnosticsTest, XlaEmittedModuleHasNoLlvmDiagnostics) {
  const std::string& gfx_version = GetParam();

  llvm::LLVMContext context;
  DiagnosticCollector collector;
  collector.Install(context);

  std::unique_ptr<llvm::Module> module =
      LoadIRModule(TestDataPath("amdgpu_xla_loop_fusion.ll"), &context);
  ASSERT_NE(module, nullptr);
  module->setModuleIdentifier("amdgpu_backend_test_" + gfx_version);

  absl::StatusOr<amdgpu::HsacoResult> result = amdgpu::CompileToHsaco(
      module.get(),
      se::GpuComputeCapability{se::RocmComputeCapability{gfx_version}},
      GetDebugOptionsFromFlags(), module->getModuleIdentifier());
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_THAT(result->hsaco, Not(IsEmpty()));

  EXPECT_THAT(collector.messages(), IsEmpty());
}

// Not every caller sets a target triple on the module it hands us -- TF's
// kernel generator (`hlo_to_kernel`), for one, emits modules with an empty
// triple. The backend has to supply the full AMDGPU triple in that case; if it
// only fills in the architecture, the module ends up as "amdgpu<subarch>--"
// and fails to link against the "amdgpu-amd-amdhsa" device library.
TEST_P(AMDGPUBackendDiagnosticsTest,
       ModuleWithoutTargetTripleHasNoDiagnostics) {
  const std::string& gfx_version = GetParam();

  llvm::LLVMContext context;
  DiagnosticCollector collector;
  collector.Install(context);

  std::unique_ptr<llvm::Module> module =
      LoadIRModule(TestDataPath("amdgpu_xla_loop_fusion.ll"), &context);
  ASSERT_NE(module, nullptr);
  module->setModuleIdentifier("amdgpu_backend_test_no_triple_" + gfx_version);
  module->setTargetTriple(llvm::Triple());
  ASSERT_TRUE(module->getTargetTriple().str().empty());

  absl::StatusOr<amdgpu::HsacoResult> result = amdgpu::CompileToHsaco(
      module.get(),
      se::GpuComputeCapability{se::RocmComputeCapability{gfx_version}},
      GetDebugOptionsFromFlags(), module->getModuleIdentifier());
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_THAT(result->hsaco, Not(IsEmpty()));

  EXPECT_THAT(collector.messages(), IsEmpty());
}

std::vector<std::string> GfxVersionsToTest() {
  std::vector<std::string> versions = {"gfx90a:sramecc+:xnack-",
                                       "gfx942:sramecc+:xnack+",
                                       "gfx950:sramecc+:xnack-"};
  for (absl::string_view gfx_version :
       se::RocmComputeCapability::kSupportedGfxVersions) {
    versions.emplace_back(gfx_version);
  }
  return versions;
}

INSTANTIATE_TEST_SUITE_P(GfxVersions, AMDGPUBackendDiagnosticsTest,
                         ::testing::ValuesIn(GfxVersionsToTest()),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                           // gtest test names may only contain alphanumerics
                           // and '_'.
                           return absl::StrReplaceAll(info.param,
                                                      {{":", "_colon"},
                                                       {"+", "_plus"},
                                                       {"-", "_minus"}});
                         });

}  // namespace
}  // namespace xla::gpu
