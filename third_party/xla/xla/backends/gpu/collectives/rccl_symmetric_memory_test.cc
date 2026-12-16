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

#include "xla/backends/gpu/collectives/rccl_symmetric_memory.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "rocm/include/hip/hip_runtime.h"
#include "rocm/include/rccl/rccl.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/rccl_communicator.h"
#include "xla/backends/gpu/collectives/rccl_registered_memory.h"
#include "xla/backends/gpu/collectives/rccl_types.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/registered_memory.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/executor.h"

namespace xla::gpu {
namespace {

namespace se = stream_executor;

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::Not;

class RecordingInlineExecutor final : public tsl::Executor {
 public:
  void Execute(Task task) final {
    ++num_executed_;
    std::move(task)();
  }

  int num_executed() const { return num_executed_; }

 private:
  int num_executed_ = 0;
};

// RcclSymmetricMemory::Create() validates that the registered window is
// genuinely symmetric / load/store accessible (LSA): on ROCm/RCCL >= 10.0 it
// probes the window with ncclGetPeerDevicePointer and returns
// FailedPrecondition (after deregistering the window) when the
// device/communicator does not support symmetric memory for this clique; on
// older ROCm it returns Unimplemented. A single-rank communicator may or may
// not back an LSA window depending on the device/runtime, so the tests below
// skip (via SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE) in both cases rather than
// failing. When Create() does succeed, the window is guaranteed to be non-null
// (a null or non-LSA window would have failed the probe), so there is no
// separate null-window case to handle.
bool SymmetricMemoryUnavailable(const absl::Status& status) {
  return status.code() == absl::StatusCode::kFailedPrecondition ||
         status.code() == absl::StatusCode::kUnimplemented;
}

// A macro is used so that the GTEST_SKIP()'s `return` exits the enclosing
// test body.
#define SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(status)                      \
  do {                                                                    \
    const absl::Status& _s = (status);                                    \
    if (SymmetricMemoryUnavailable(_s)) {                                 \
      GTEST_SKIP() << "Symmetric (LSA) memory is not available for this " \
                      "communicator: "                                    \
                   << _s;                                                 \
    }                                                                     \
  } while (0)

// Test fixture that creates a single-rank RCCL communicator and allocates a
// small GPU buffer. Tests are skipped if no ROCm device or RCCL is available.
class RcclSymmetricMemoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Skip if no ROCm/HIP GPU is present.
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1) {
      GTEST_SKIP() << "No ROCm/HIP GPU device available";
    }
    if (hipSetDevice(0) != hipSuccess) {
      GTEST_SKIP() << "hipSetDevice(0) failed";
    }

    // Initialise a single-rank RCCL communicator on device 0.
    int device_ids[] = {0};
    ncclResult_t nccl_err = ncclCommInitAll(&comm_, 1, device_ids);
    if (nccl_err != ncclSuccess) {
      GTEST_SKIP() << "RCCL communicator initialisation failed: "
                   << ncclGetErrorString(nccl_err);
    }
    comm_state_ = std::make_shared<RcclCommState>(comm_);

    // Allocate a 4 KiB symmetric memory buffer via RCCL. ncclMemAlloc ensures
    // the buffer is mapped at the same virtual address on all ranks, which is
    // required for ncclCommWindowRegister with NCCL_WIN_COLL_SYMMETRIC.
    constexpr size_t kBufSize = 4096;
    buf_size_ = kBufSize;
    if (ncclMemAlloc(&buf_ptr_, buf_size_) != ncclSuccess) {
      ncclCommDestroy(comm_);
      comm_ = nullptr;
      GTEST_SKIP() << "ncclMemAlloc(" << kBufSize << ") failed";
    }
  }

  void TearDown() override {
    if (buf_ptr_ != nullptr) {
      (void)ncclMemFree(buf_ptr_);
      buf_ptr_ = nullptr;
    }
    if (comm_ != nullptr) {
      ncclCommDestroy(comm_);
      comm_ = nullptr;
    }
    if (comm_state_ != nullptr) {
      absl::MutexLock lock(comm_state_->mutex);
      comm_state_->comm = nullptr;
    }
  }

  // Hands the communicator over to the caller; the fixture no longer owns it.
  ncclComm_t ReleaseComm() {
    absl::MutexLock lock(comm_state_->mutex);
    comm_state_->comm = nullptr;
    return std::exchange(comm_, nullptr);
  }

  absl::StatusOr<std::unique_ptr<RcclSymmetricMemory>> CreateSymmetricMemory(
      se::DeviceAddressBase addr,
      std::shared_ptr<tsl::Executor> executor = nullptr,
      bool symmetric_window = false) {
    return RcclSymmetricMemory::Create(comm_state_, addr, std::move(executor),
                                       cancel_, symmetric_window);
  }

  ncclComm_t comm_ = nullptr;
  std::shared_ptr<RcclCommState> comm_state_;
  CancellationToken cancel_;
  void* buf_ptr_ = nullptr;
  size_t buf_size_ = 0;
};

// Verifies that RcclSymmetricMemory::Create succeeds for a valid buffer when
// the device/communicator supports symmetric (LSA) memory. If this single-rank
// communicator does not back an LSA window, Create() returns FailedPrecondition
// and the test is skipped.
TEST_F(RcclSymmetricMemoryTest, CreateSucceeds) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  ASSERT_NE(symm_mem, nullptr);
  // A successful Create() always yields a usable (non-null) window; a null or
  // non-LSA window would have failed the ncclGetPeerDevicePointer probe.
  EXPECT_NE(symm_mem->win(), nullptr);
}

// Verifies that addr() returns exactly the pointer and size that were
// registered. Skipped when symmetric memory is unavailable for this comm.
TEST_F(RcclSymmetricMemoryTest, AddrMatchesRegisteredBuffer) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  EXPECT_EQ(symm_mem->addr().opaque(), buf_ptr_);
  EXPECT_EQ(symm_mem->addr().size(), buf_size_);
}

// Verifies that ToString() contains key diagnostic fields. Skipped when
// symmetric memory is unavailable for this comm.
TEST_F(RcclSymmetricMemoryTest, ToStringContainsExpectedFields) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  const std::string str = symm_mem->ToString();
  EXPECT_THAT(str, HasSubstr("RcclSymmetricMemory"));
  EXPECT_THAT(str, HasSubstr("comm="));
  EXPECT_THAT(str, HasSubstr("win="));
  EXPECT_THAT(str, HasSubstr("ptr="));
}

// Verifies that PackKernelArg() returns a non-null handle, and that the
// win() accessor returns the same underlying ncclWindow_t.
//
// A successful Create() always yields a non-null, load/store-accessible window
// (the ncclGetPeerDevicePointer probe in Create() rejects null / non-symmetric
// windows). When this single-rank communicator does not back an LSA window,
// Create() returns FailedPrecondition and the test is skipped.
TEST_F(RcclSymmetricMemoryTest, PackKernelArgReturnsValidWindowHandle) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  // PackKernelArg() returns a void* (PackedKernelArg) wrapping the window.
  auto packed = symm_mem->PackKernelArg();
  EXPECT_NE(packed, nullptr);
  // win() returns the typed ncclWindow_t handle directly.
  EXPECT_NE(symm_mem->win(), nullptr);
}

// Verifies that multimem_addr() reports multimem as unsupported.
//
// No AMD GPU provides multicast memory, so RCCL always reports
// comm->nvlsSupport == 0. RcclSymmetricMemory does not override
// multimem_addr(); the base class returns Unimplemented.
TEST_F(RcclSymmetricMemoryTest, MultimemAddrIsUnimplemented) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto create_result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(create_result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(create_result));
  EXPECT_THAT(symm_mem->multimem_addr(),
              StatusIs(absl::StatusCode::kUnimplemented));
}

// Verifies that two independent windows created from the same communicator
// on different buffers have distinct ncclWindow_t handles. Skipped when
// symmetric memory is unavailable for this comm.
TEST_F(RcclSymmetricMemoryTest, TwoWindowsHaveDistinctHandles) {
  void* buf2_ptr = nullptr;
  ASSERT_EQ(ncclMemAlloc(&buf2_ptr, buf_size_), ncclSuccess);
  // Declared before the windows below so that they are deregistered before the
  // buffer they cover is freed.
  absl::Cleanup free_buf2 = [&] { (void)ncclMemFree(buf2_ptr); };

  se::DeviceAddressBase addr1(buf_ptr_, buf_size_);
  se::DeviceAddressBase addr2(buf2_ptr, buf_size_);

  auto result1 = CreateSymmetricMemory(addr1);
  auto result2 = CreateSymmetricMemory(addr2);
  if (SymmetricMemoryUnavailable(result1.status()) ||
      SymmetricMemoryUnavailable(result2.status())) {
    GTEST_SKIP() << "Symmetric (LSA) memory is not available for this "
                    "communicator; skipping distinctness check.";
  }
  ASSERT_OK_AND_ASSIGN(auto symm1, std::move(result1));
  ASSERT_OK_AND_ASSIGN(auto symm2, std::move(result2));

  // Successful Create() guarantees non-null windows, so the handles must be
  // distinct for distinct buffers.
  EXPECT_NE(symm1->win(), symm2->win());
  EXPECT_EQ(symm1->addr().opaque(), buf_ptr_);
  EXPECT_EQ(symm2->addr().opaque(), buf2_ptr);
}

// Verifies that peer_addr() resolves this rank's own address: a successful
// Create() guarantees the window is load/store accessible from this rank.
TEST_F(RcclSymmetricMemoryTest, PeerAddrResolvesSelfRank) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));

  ASSERT_OK_AND_ASSIGN(se::DeviceAddressBase peer,
                       symm_mem->peer_addr(RankId(0)));
  EXPECT_NE(peer.opaque(), nullptr);
  EXPECT_EQ(peer.size(), buf_size_);
}

// Verifies that peer_addr() rejects out-of-range peer ranks on a single-rank
// communicator.
TEST_F(RcclSymmetricMemoryTest, PeerAddrFailsForInvalidPeer) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));

  EXPECT_THAT(symm_mem->peer_addr(RankId(1)), Not(IsOk()));
  EXPECT_THAT(symm_mem->peer_addr(RankId(-1)), Not(IsOk()));
}

// Verifies the NCCL_WIN_COLL_SYMMETRIC registration path.
TEST_F(RcclSymmetricMemoryTest, CreateWithSymmetricWindowSucceeds) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr, /*executor=*/nullptr,
                                      /*symmetric_window=*/true);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  EXPECT_NE(symm_mem->win(), nullptr);
}

// Verifies that a non-null executor is used for window deregistration. The
// recording inline executor runs the task on the calling thread, which keeps
// all RCCL calls on the thread that created the communicator while verifying
// that deregistration was dispatched onto the executor.
TEST_F(RcclSymmetricMemoryTest, CreateWithExecutorDeregistersOnExecutor) {
  auto executor = std::make_shared<RecordingInlineExecutor>();
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = CreateSymmetricMemory(addr, executor);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));
  EXPECT_NE(symm_mem->win(), nullptr);
  EXPECT_EQ(executor->num_executed(), 0);
  symm_mem.reset();
  EXPECT_EQ(executor->num_executed(), 1);
}

// Verifies that Create() rejects a null RcclCommState.
TEST_F(RcclSymmetricMemoryTest, CreateWithNullCommStateFails) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  EXPECT_THAT(RcclSymmetricMemory::Create(/*comm_state=*/nullptr, addr,
                                          /*executor=*/nullptr, cancel_),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Verifies that Create() rejects a communicator that has already been aborted
// or destroyed, instead of calling into a freed ncclComm_t.
TEST_F(RcclSymmetricMemoryTest, CreateOnDestroyedCommunicatorFails) {
  auto comm_state = std::make_shared<RcclCommState>(nullptr);
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  EXPECT_THAT(RcclSymmetricMemory::Create(comm_state, addr,
                                          /*executor=*/nullptr, cancel_),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// Destroying a window after its communicator has been aborted must not
// deregister it: RcclCommunicator::Abort() frees the ncclComm_t.
TEST_F(RcclSymmetricMemoryTest, DestroyAfterCommunicatorAbort) {
  // RCCL rejects a second communicator on the same device, so the fixture's
  // communicator is handed over instead. It must stay on the thread that
  // created it, hence a blocking (executor-less) RcclCommunicator.
  ncclComm_t raw_comm = ReleaseComm();
  auto cancel = std::make_shared<CancellationToken>();
  ASSERT_OK_AND_ASSIGN(auto comm,
                       RcclCommunicator::Create([raw_comm] { return raw_comm; },
                                                cancel, /*is_async=*/false));

  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = comm->CreateSymmetricMemory(addr, /*symmetric_window=*/true);
  SKIP_IF_SYMMETRIC_MEMORY_UNAVAILABLE(result.status());
  ASSERT_OK_AND_ASSIGN(auto symm_mem, std::move(result));

  ASSERT_OK(comm->Abort());
  // peer_addr() must reject the aborted communicator rather than let RCCL
  // resolve the window against the freed ncclComm_t.
  EXPECT_THAT(symm_mem->peer_addr(RankId(0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  symm_mem.reset();
}

// Same, for a plain (non-symmetric) registration: ~RcclRegisteredMemory must
// not deregister through the ncclComm_t freed by Abort().
TEST_F(RcclSymmetricMemoryTest, DeregisterAfterCommunicatorAbort) {
  ncclComm_t raw_comm = ReleaseComm();
  auto cancel = std::make_shared<CancellationToken>();
  ASSERT_OK_AND_ASSIGN(auto comm,
                       RcclCommunicator::Create([raw_comm] { return raw_comm; },
                                                cancel, /*is_async=*/false));

  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = comm->CreateRegisteredMemory(addr);
  if (!result.ok()) {
    GTEST_SKIP() << "Buffer registration is unavailable for this communicator: "
                 << result.status();
  }
  std::unique_ptr<RegisteredMemory> reg = *std::move(result);

  ASSERT_OK(comm->Abort());
  // Under ASan a regression back to a raw comm pointer shows up here.
  reg.reset();

  // A new registration must be refused rather than run on the freed comm.
  EXPECT_THAT(comm->CreateRegisteredMemory(addr),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// Verifies that a non-null executor is used for registered memory
// deregistration.
TEST_F(RcclSymmetricMemoryTest,
       CreateRegisteredMemoryWithExecutorDeregistersOnExecutor) {
  auto executor = std::make_shared<RecordingInlineExecutor>();
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  auto result = RcclRegisteredMemory::Create(comm_state_, addr, executor);
  if (!result.ok()) {
    GTEST_SKIP() << "Buffer registration is unavailable for this communicator: "
                 << result.status();
  }
  ASSERT_OK_AND_ASSIGN(auto reg_mem, std::move(result));
  EXPECT_EQ(executor->num_executed(), 0);
  reg_mem.reset();
  EXPECT_EQ(executor->num_executed(), 1);
}

// Verifies that RcclRegisteredMemory::Create() rejects a null RcclCommState.
TEST_F(RcclSymmetricMemoryTest, CreateRegisteredMemoryWithNullCommStateFails) {
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  EXPECT_THAT(RcclRegisteredMemory::Create(/*comm_state=*/nullptr, addr,
                                           /*executor=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Verifies that RcclRegisteredMemory::Create() rejects an aborted/destroyed
// communicator.
TEST_F(RcclSymmetricMemoryTest,
       CreateRegisteredMemoryOnDestroyedCommunicatorFails) {
  auto comm_state = std::make_shared<RcclCommState>(nullptr);
  se::DeviceAddressBase addr(buf_ptr_, buf_size_);
  EXPECT_THAT(
      RcclRegisteredMemory::Create(comm_state, addr, /*executor=*/nullptr),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace xla::gpu
