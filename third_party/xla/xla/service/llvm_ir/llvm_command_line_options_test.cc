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

#include "xla/service/llvm_ir/llvm_command_line_options.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ManagedStatic.h"
#include "xla/tsl/platform/env.h"

namespace xla::llvm_ir {
namespace {

struct CreateTestManagedOption {
  static void* call() {
    return new llvm::cl::opt<bool>("xla-test-llvm-cl-managed-option",
                                   llvm::cl::init(false), llvm::cl::Hidden);
  }
};

using TestManagedOption =
    llvm::ManagedStatic<llvm::cl::opt<bool>, CreateTestManagedOption>;

llvm::cl::opt<int>& GetTestIntOption() {
  static llvm::cl::opt<int>* option = new llvm::cl::opt<int>(
      "xla-test-llvm-cl-int-option", llvm::cl::init(0), llvm::cl::Hidden);
  return *option;
}

TEST(LLVMCommandLineOptionsLockDeathTest,
     FirstLockDoesNotRaceWithConcurrentLazyOptionRegistration) {
  // Run in a subprocess before other tests (via the *DeathTest suite) so
  // neither the XLA sentinel option nor LLVM's lazy ManagedStatic command-line
  // options have been registered yet, even when tests are shuffled.
  EXPECT_EXIT(
      {
        static TestManagedOption managed_option;
        std::atomic<bool> options_registered{false};
        std::unique_ptr<tsl::Thread> registrar(tsl::Env::Default()->StartThread(
            tsl::ThreadOptions(), "llvm_cl_init", [&] {
              // Trigger both LLVM's common lazy ManagedStatic options
              // (including WithColor's -color) and an independent
              // ManagedStatic cl::opt under LLVM's ManagedStatic mutex.
              llvm::cl::getRegisteredOptions();
              static_cast<void>(*managed_option);
              // Use relaxed ordering so no test-side happens-before edge
              // masks missing synchronization in
              // LLVMCommandLineOptionsLock.
              options_registered.store(true, std::memory_order_relaxed);
            }));

        while (!options_registered.load(std::memory_order_relaxed)) {
        }
        {
          LLVMCommandLineOptionsLock lock(/*client_options=*/{});
        }
        registrar.reset();
        const auto& options = llvm::cl::getRegisteredOptions();
        const bool registered =
            options.contains("xla-llvm-options-initialized") &&
            options.contains("xla-test-llvm-cl-managed-option");
        std::exit(registered ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LLVMCommandLineOptionsLockTest, ApplyLibraryOptions) {
  LLVMCommandLineOptionsLock lock(/*client_options=*/{});
  llvm::LLVMContext context;
  LLVMCommandLineOptionsLock::ApplyLibraryOptions(context);
  EXPECT_TRUE(context.getLibraryOptions().args().empty());
}

TEST(LLVMCommandLineOptionsLockTest, ReappliesOptionsAfterExternalReset) {
  llvm::cl::opt<int>& test_option = GetTestIntOption();
  const std::vector<std::string> client_options = {
      "-xla-test-llvm-cl-int-option=42"};

  {
    LLVMCommandLineOptionsLock lock(client_options);
    EXPECT_EQ(test_option.getValue(), 42);
  }

  // Simulate an external in-process LLVM user (such as Triton's
  // ScopedLLVMOptions or LLD) resetting global LLVM command-line options.
  llvm::cl::ResetAllOptionOccurrences();
  ASSERT_EQ(test_option.getValue(), 0);

  {
    LLVMCommandLineOptionsLock lock(client_options);
    EXPECT_EQ(test_option.getValue(), 42);
  }
}

TEST(LLVMCommandLineOptionsLockTest,
     NestedLockAfterInProcessResetDoesNotDeadlock) {
  llvm::cl::opt<int>& test_option = GetTestIntOption();
  const std::vector<std::string> client_options = {
      "-xla-test-llvm-cl-int-option=42"};

  {
    LLVMCommandLineOptionsReleasableLock outer_lock(client_options);
    EXPECT_EQ(test_option.getValue(), 42);

    {
      LLVMCommandLineOptionsLock inner_lock_1(client_options);
      // Simulate in-process lld::lldMain calling ResetAllOptionOccurrences()
      // while the outer lock is held (as happens in AMDGPU CompileToHsaco).
      llvm::cl::ResetAllOptionOccurrences();
    }

    // Acquiring a second nested lock with the same options while outer_lock is
    // still held must not deadlock.
    {
      LLVMCommandLineOptionsLock inner_lock_2(client_options);
    }
  }

  // Once all locks are released, the next outermost lock must detect the
  // earlier reset and re-apply client_options.
  {
    LLVMCommandLineOptionsLock lock(client_options);
    EXPECT_EQ(test_option.getValue(), 42);
  }
}

TEST(LLVMCommandLineOptionsReleasableLockTest, Basic) {
  LLVMCommandLineOptionsReleasableLock lock(
      /*client_options=*/{});
  EXPECT_TRUE(lock.IsLocked());
  {
    auto cleanup = lock.TemporarilyReleaseLock();
    EXPECT_FALSE(lock.IsLocked());
  }
  EXPECT_TRUE(lock.IsLocked());
}

TEST(LLVMCommandLineOptionsReleasableLockTest, NestedReleases) {
  LLVMCommandLineOptionsReleasableLock lock(
      /*client_options=*/{});
  EXPECT_TRUE(lock.IsLocked());
  {
    auto keeper = lock.TemporarilyReleaseLock();
    EXPECT_FALSE(lock.IsLocked());
    {
      auto keeper = lock.TemporarilyReleaseLock();
      EXPECT_FALSE(lock.IsLocked());
    }
    EXPECT_FALSE(lock.IsLocked());
  }
  EXPECT_TRUE(lock.IsLocked());
}

}  // namespace
}  // namespace xla::llvm_ir
