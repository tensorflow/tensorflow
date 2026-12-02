/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/target_lowering/load_ir_module.h"

#include <memory>
#include <string>

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/path.h"
#include "tsl/platform/test.h"

namespace xla::gpu {
namespace {

std::string SaxpyIRFile() {
  return tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "backends", "gpu",
                           "target_lowering", "tests_data", "saxpy.ll");
}

TEST(LoadIrModuleTest, TestLoadIRModule) {
  llvm::LLVMContext llvm_context;
  [[maybe_unused]] std::string test_srcdir = tsl::testing::TensorFlowSrcRoot();
  std::unique_ptr<llvm::Module> module =
      LoadIRModule(SaxpyIRFile(), &llvm_context);
  // Sanity check that the module was loaded properly.
  ASSERT_NE(nullptr, module);
  ASSERT_NE(std::string::npos, module->getModuleIdentifier().find("saxpy.ll"));
  ASSERT_NE(nullptr, module->getFunction("cuda_saxpy"));
}

}  // namespace
}  // namespace xla::gpu
