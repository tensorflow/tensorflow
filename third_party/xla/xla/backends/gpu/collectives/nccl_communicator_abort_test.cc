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

#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/globals.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/collectives_test_util.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/core/collectives/registered_memory.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/future.h"
#include "xla/runtime/device_id.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::HasSubstr;

static constexpr GlobalDeviceId kD0(0);
static constexpr GlobalDeviceId kD1(1);

class NcclInterruptedSymmetricMemoryTest : public testing::TestWithParam<bool> {
};

// Exercises cancelling a non-blocking window registration mid-poll (rank 0
// enters ncclCommWindowRegister without rank 1), dropping earlier memories
// while pending_windows is non-empty, and tearing down via explicit Abort() or
// ~NcclCommunicator() fallback. Isolated target because aborting in-flight
// registration leaks small internal libnccl allocations.
TEST_P(NcclInterruptedSymmetricMemoryTest,
       CancelsInFlightRegistrationAndCleansUpWithoutError) {
  const bool explicit_abort = GetParam();
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName("CUDA"));
  constexpr int kNumDevices = 2;
  if (platform->VisibleDeviceCount() < kNumDevices) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  ASSERT_OK_AND_ASSIGN(auto executors, CreateExecutors(platform, kNumDevices));
  if (!executors[0]->CanEnablePeerAccessTo(executors[1])) {
    GTEST_SKIP() << "Test requires peer access between devices";
  }
  auto cancel = std::make_shared<CancellationToken>();
  ASSERT_OK_AND_ASSIGN(
      auto comms, CreateCommunicators(executors, {kD0, kD1}, /*blocking=*/false,
                                      /*num_ids=*/1, nullptr, false, cancel));
  if (!comms[0]->SupportsDeviceComm() || !comms[1]->SupportsDeviceComm()) {
    GTEST_SKIP() << "Test requires NCCL device communicator support";
  }

  ASSERT_OK_AND_ASSIGN(auto allocators, CreateMemoryAllocators(executors));
  ASSERT_OK_AND_ASSIGN(auto earlier_allocs, Allocate(allocators, 4096));
  ASSERT_OK_AND_ASSIGN(auto cached_allocs, Allocate(allocators, 4096));
  ASSERT_OK_AND_ASSIGN(auto reg_allocs, Allocate(allocators, 4096));
  ASSERT_OK_AND_ASSIGN(auto stuck_allocs, Allocate(allocators, 4096));

  tsl::thread::ThreadPool pool(tsl::Env::Default(), "nccl_interrupted_symm",
                               kNumDevices);
  tsl::Executor& exec = *pool.AsExecutor();

  // Register standalone symmetric, cached symmetric, and registered buffers to
  // cover all three destructors while pending_windows is non-empty.
  ASSERT_OK_AND_ASSIGN(auto earlier_mems,
                       AwaitSymmetricMemory(CreateSymmetricMemory(
                           exec, comms, earlier_allocs, false)));
  std::vector<Future<std::shared_ptr<SymmetricMemory>>> cached_futures;
  cached_futures.reserve(kNumDevices);
  for (int i = 0; i < kNumDevices; ++i) {
    cached_futures.push_back(MakeFutureOn(exec, [&, i] {
      return comms[i]->AcquireSymmetricMemory(cached_allocs[i]->address(),
                                              false);
    }));
  }
  ASSERT_OK(JoinFutures(absl::MakeSpan(cached_futures)).Await().status());
  ASSERT_OK_AND_ASSIGN(auto reg_mem_0, comms[0]->CreateRegisteredMemory(
                                           reg_allocs[0]->address()));

  // Synchronize on NcclSymmetricMemory::Create's VLOG(3) before cancelling so
  // cancellation always lands after the pre-call guard.
  const int prev_vlog = absl::SetVLogLevel("nccl_symmetric_memory", 3);
  absl::Cleanup restore_vlog = [prev_vlog] {
    absl::SetVLogLevel("nccl_symmetric_memory", prev_vlog);
  };

  absl::Notification entered_register;
  absl::ScopedMockLog log;
  EXPECT_CALL(log, Log(absl::LogSeverity::kError, _, _)).Times(0);
  ON_CALL(log, Log(absl::LogSeverity::kInfo, _,
                   HasSubstr("Create NCCL symmetric memory")))
      .WillByDefault([&] {
        if (!entered_register.HasBeenNotified()) {
          entered_register.Notify();
        }
      });
  log.StartCapturingLogs();

  absl::StatusOr<std::unique_ptr<SymmetricMemory>> reg_result;
  std::thread reg_thread([&] {
    reg_result =
        comms[0]->CreateSymmetricMemory(stuck_allocs[0]->address(), false);
  });
  absl::Cleanup join_reg_thread = [&] {
    cancel->Cancel();
    if (reg_thread.joinable()) {
      reg_thread.join();
    }
  };
  ASSERT_TRUE(
      entered_register.WaitForNotificationWithTimeout(absl::Seconds(10)));
  // Allow ncclCommWindowRegister to enqueue its async job and enter poll.
  absl::SleepFor(absl::Milliseconds(50));
  std::move(join_reg_thread).Invoke();
  ASSERT_THAT(reg_result.status(), StatusIs(absl::StatusCode::kCancelled));

  // Destroy earlier memories while comm is alive and pending_windows non-empty.
  earlier_mems[0].reset();
  reg_mem_0.reset();

  if (explicit_abort) {
    for (int i = 0; i < kNumDevices; ++i) {
      ASSERT_OK(comms[i]->Abort());
    }
  } else {
    auto destroyed = std::make_shared<absl::Notification>();
    auto shared_comms =
        std::make_shared<std::vector<std::unique_ptr<GpuCommunicator>>>(
            std::move(comms));
    std::thread destroyer([destroyed, s = std::move(shared_comms)]() mutable {
      s->clear();
      destroyed->Notify();
    });
    const bool finished =
        destroyed->WaitForNotificationWithTimeout(absl::Seconds(60));
    finished ? destroyer.join() : destroyer.detach();
    ASSERT_TRUE(finished)
        << "~NcclCommunicator hung after interrupted window registration";
  }
  earlier_mems.clear();
  comms.clear();
}

INSTANTIATE_TEST_SUITE_P(TeardownMode, NcclInterruptedSymmetricMemoryTest,
                         testing::Bool(), [](const auto& info) {
                           return info.param ? "ExplicitAbort"
                                             : "DestructorFallback";
                         });

}  // namespace
}  // namespace xla::gpu
