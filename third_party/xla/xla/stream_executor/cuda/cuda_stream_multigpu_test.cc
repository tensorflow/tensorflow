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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/cuda/cuda_stream.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::ElementsAreArray;
using ::testing::Field;

constexpr size_t kNumElements = 1024;
constexpr size_t kCopyBytes = kNumElements * sizeof(uint32_t);
constexpr size_t kSliceOffsetBytes = 256;

absl::StatusOr<Platform*> GetCudaPlatform() {
  return PlatformManager::PlatformWithId(cuda::kCudaPlatformId);
}

absl::StatusOr<CudaExecutor*> GetCudaExecutor(Platform* platform,
                                              int device_ordinal) {
  ABSL_ASSIGN_OR_RETURN(StreamExecutor * executor,
                   platform->ExecutorForDevice(device_ordinal));
  return static_cast<CudaExecutor*>(executor);
}

absl::StatusOr<int> GetDeviceAttribute(int device_ordinal,
                                       CUdevice_attribute attribute) {
  CUdevice device = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGet(&device, device_ordinal)));
  int value = 0;
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuDeviceGetAttribute(&value, attribute, device)));
  return value;
}

absl::StatusOr<CUcontext> GetPrimaryContext(CudaExecutor* executor) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  CUcontext context = nullptr;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuCtxGetCurrent(&context)));
  return context;
}

absl::StatusOr<unsigned int> GetAccessFlags(CudaExecutor* active_executor,
                                            CUdeviceptr ptr) {
  std::unique_ptr<ActivateContext> activation = active_executor->Activate();
  unsigned int access_flags = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttribute(
      &access_flags, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS, ptr)));
  return access_flags;
}

absl::StatusOr<uint64_t> GetAllowedHandleTypes(CudaExecutor* active_executor,
                                               CUdeviceptr ptr) {
  std::unique_ptr<ActivateContext> activation = active_executor->Activate();
  uint64_t handle_types = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttribute(
      &handle_types, CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, ptr)));
  return handle_types;
}

std::vector<uint32_t> MakePattern(size_t num_elements, uint32_t seed) {
  std::vector<uint32_t> values(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    values[i] = seed + static_cast<uint32_t>(i) * 2654435761u;
  }
  return values;
}

absl::Status WritePattern(CudaExecutor* executor, DeviceAddressBase dst,
                          absl::Span<const uint32_t> values) {
  return executor->SynchronousMemcpy(&dst, values.data(),
                                     values.size() * sizeof(uint32_t));
}

absl::StatusOr<std::vector<uint32_t>> ReadPattern(CudaExecutor* executor,
                                                  DeviceAddressBase src,
                                                  size_t num_elements) {
  std::vector<uint32_t> values(num_elements, 0);
  ABSL_RETURN_IF_ERROR(executor->SynchronousMemcpy(values.data(), src,
                                              num_elements * sizeof(uint32_t)));
  return values;
}

absl::StatusOr<std::vector<uint32_t>> CopyAndReadBack(
    CudaStream* copy_stream, CudaExecutor* src_executor, DeviceAddressBase src,
    CudaExecutor* dst_executor, DeviceAddressBase dst,
    absl::Span<const uint32_t> pattern) {
  const std::vector<uint32_t> zeros(pattern.size(), 0);
  ABSL_RETURN_IF_ERROR(WritePattern(src_executor, src, pattern));
  ABSL_RETURN_IF_ERROR(WritePattern(dst_executor, dst, zeros));
  ABSL_RETURN_IF_ERROR(
      copy_stream->MemcpyD2D(&dst, src, pattern.size() * sizeof(uint32_t)));
  ABSL_RETURN_IF_ERROR(copy_stream->BlockHostUntilDone());
  return ReadPattern(dst_executor, dst, pattern.size());
}

CUmemAccessDesc MakeDeviceAccessDesc(int device_ordinal,
                                     CUmemAccess_flags flags) {
  CUmemAccessDesc desc = {};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device_ordinal;
  desc.flags = flags;
  return desc;
}

// RAII wrapper for a legacy `cuMemAlloc` device allocation.
class ScopedCuMemAlloc {
 public:
  static absl::StatusOr<ScopedCuMemAlloc> Create(CudaExecutor* executor,
                                                 size_t size) {
    std::unique_ptr<ActivateContext> activation = executor->Activate();
    CUdeviceptr ptr = 0;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemAlloc(&ptr, size)));
    return ScopedCuMemAlloc(executor, ptr, size);
  }

  ScopedCuMemAlloc(const ScopedCuMemAlloc&) = delete;
  ScopedCuMemAlloc& operator=(const ScopedCuMemAlloc&) = delete;

  ScopedCuMemAlloc(ScopedCuMemAlloc&& other) noexcept
      : executor_(std::exchange(other.executor_, nullptr)),
        ptr_(std::exchange(other.ptr_, 0)),
        size_(std::exchange(other.size_, 0)) {}

  ScopedCuMemAlloc& operator=(ScopedCuMemAlloc&& other) noexcept {
    if (this != &other) {
      Reset();
      executor_ = std::exchange(other.executor_, nullptr);
      ptr_ = std::exchange(other.ptr_, 0);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  ~ScopedCuMemAlloc() { Reset(); }

  CUdeviceptr ptr() const { return ptr_; }

  DeviceAddressBase address() const {
    return DeviceAddressBase(absl::bit_cast<void*>(ptr_), size_);
  }

 private:
  ScopedCuMemAlloc(CudaExecutor* executor, CUdeviceptr ptr, size_t size)
      : executor_(executor), ptr_(ptr), size_(size) {}

  void Reset() {
    if (ptr_ != 0 && executor_ != nullptr) {
      std::unique_ptr<ActivateContext> activation = executor_->Activate();
      cuMemFree(ptr_);
      ptr_ = 0;
      size_ = 0;
      executor_ = nullptr;
    }
  }

  CudaExecutor* executor_ = nullptr;
  CUdeviceptr ptr_ = 0;
  size_t size_ = 0;
};

// RAII wrapper for a non-fabric CUDA VMM allocation (cuMemCreate without
// CU_MEM_HANDLE_TYPE_FABRIC).
class NonFabricVmmAllocation {
 public:
  static absl::StatusOr<NonFabricVmmAllocation> Create(
      int device_ordinal, size_t min_size,
      absl::Span<const CUmemAccessDesc> access_descs) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_ordinal;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

    size_t granularity = 0;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemGetAllocationGranularity(
        &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)));
    const size_t alloc_size =
        ((min_size + granularity - 1) / granularity) * granularity;

    CUmemGenericAllocationHandle handle = 0;
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuMemCreate(&handle, alloc_size, &prop, /*flags=*/0)));
    absl::Cleanup release_handle = [&]() { cuMemRelease(handle); };

    CUdeviceptr ptr = 0;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemAddressReserve(
        &ptr, alloc_size, /*alignment=*/0, /*addr=*/0, /*flags=*/0)));
    absl::Cleanup free_address = [&]() { cuMemAddressFree(ptr, alloc_size); };

    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuMemMap(ptr, alloc_size, /*offset=*/0, handle, /*flags=*/0)));
    absl::Cleanup unmap_address = [&]() { cuMemUnmap(ptr, alloc_size); };

    CUresult access_result = cuMemSetAccess(
        ptr, alloc_size, access_descs.data(), access_descs.size());
    if (access_result == CUDA_ERROR_NOT_SUPPORTED) {
      return absl::UnimplementedError(cuda::ToStatus(access_result).message());
    }
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(access_result));

    std::move(unmap_address).Cancel();
    std::move(free_address).Cancel();
    std::move(release_handle).Cancel();
    return NonFabricVmmAllocation(ptr, alloc_size, handle);
  }

  NonFabricVmmAllocation(const NonFabricVmmAllocation&) = delete;
  NonFabricVmmAllocation& operator=(const NonFabricVmmAllocation&) = delete;

  NonFabricVmmAllocation(NonFabricVmmAllocation&& other) noexcept
      : ptr_(std::exchange(other.ptr_, 0)),
        size_(std::exchange(other.size_, 0)),
        handle_(std::exchange(other.handle_, 0)) {}

  NonFabricVmmAllocation& operator=(NonFabricVmmAllocation&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = std::exchange(other.ptr_, 0);
      size_ = std::exchange(other.size_, 0);
      handle_ = std::exchange(other.handle_, 0);
    }
    return *this;
  }

  ~NonFabricVmmAllocation() { Reset(); }

  CUdeviceptr ptr() const { return ptr_; }

  DeviceAddressBase Slice(size_t byte_offset, size_t byte_size) const {
    return DeviceAddressBase(absl::bit_cast<void*>(ptr_ + byte_offset),
                             byte_size);
  }

 private:
  NonFabricVmmAllocation(CUdeviceptr ptr, size_t size,
                         CUmemGenericAllocationHandle handle)
      : ptr_(ptr), size_(size), handle_(handle) {}

  void Reset() {
    if (ptr_ != 0) {
      cuMemUnmap(ptr_, size_);
      cuMemAddressFree(ptr_, size_);
      ptr_ = 0;
      size_ = 0;
    }
    if (handle_ != 0) {
      cuMemRelease(handle_);
      handle_ = 0;
    }
  }

  CUdeviceptr ptr_ = 0;
  size_t size_ = 0;
  CUmemGenericAllocationHandle handle_ = 0;
};

struct PeerContextLockResult {
  bool lock_holder_blocked_before_action = false;
  bool completed_while_locked = false;
  bool lock_holder_still_blocked_after_action = false;
  absl::Status action_status;
  absl::Status lock_holder_status;
};

::testing::Matcher<PeerContextLockResult> CompletedWhilePeerContextLocked() {
  return AllOf(
      Field("lock_holder_blocked_before_action",
            &PeerContextLockResult::lock_holder_blocked_before_action, true),
      Field("completed_while_locked",
            &PeerContextLockResult::completed_while_locked, true),
      Field("lock_holder_still_blocked_after_action",
            &PeerContextLockResult::lock_holder_still_blocked_after_action,
            true),
      Field("action_status", &PeerContextLockResult::action_status, IsOk()),
      Field("lock_holder_status", &PeerContextLockResult::lock_holder_status,
            IsOk()));
}

// Holds `peer_executor`'s primary CUDA context lock exclusively by registering
// a page-aligned host buffer in that primary context, blocking a stream on
// `peer_executor` inside a host callback, and running `cuMemHostUnregister` on
// a background thread (which drains the context's streams while holding the
// primary context lock). Executes `action` on another thread while the lock is
// held and always releases the callback before returning.
absl::StatusOr<PeerContextLockResult> RunWhilePeerContextLockHeld(
    CudaExecutor* peer_executor, absl::AnyInvocable<absl::Status() &&> action,
    absl::Duration action_timeout = absl::Seconds(10)) {
  // Declare notifications before `peer_stream` so they strictly outlive any
  // host callback executing on `peer_stream` even on error paths.
  absl::Notification callback_started;
  absl::Notification release_callback;
  absl::Notification lock_attempt_started;
  absl::Notification lock_holder_done;
  absl::Notification action_done;

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CudaStream> peer_stream,
                   CudaStream::Create(peer_executor,
                                      /*priority=*/std::nullopt));

  // Allocate dedicated 64 KiB page-aligned heap memory so cuMemHostRegister
  // works cleanly on both 4 KiB (x86_64) and 64 KiB (ARM64) page hosts and
  // avoids pinning live stack frames.
  constexpr size_t kPinBytes = 65536;
  void* host_pin_buffer =
      ::operator new(kPinBytes, std::align_val_t{kPinBytes});
  absl::Cleanup free_pin_buffer = [&]() {
    ::operator delete(host_pin_buffer, std::align_val_t{kPinBytes});
  };
  std::memset(host_pin_buffer, 0, kPinBytes);

  {
    std::unique_ptr<ActivateContext> activation = peer_executor->Activate();
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuMemHostRegister(host_pin_buffer, kPinBytes, /*flags=*/0)));
  }
  bool unregister_handed_off = false;
  absl::Cleanup unregister_on_early_exit = [&]() {
    if (!unregister_handed_off) {
      std::unique_ptr<ActivateContext> activation = peer_executor->Activate();
      cuMemHostUnregister(host_pin_buffer);
    }
  };

  PeerContextLockResult result;

  ABSL_RETURN_IF_ERROR(peer_stream->DoHostCallback([&]() {
    callback_started.Notify();
    release_callback.WaitForNotification();
  }));
  callback_started.WaitForNotification();

  std::unique_ptr<tsl::Thread> lock_holder_thread;
  std::unique_ptr<tsl::Thread> action_thread;
  absl::Cleanup release_on_exit = [&]() {
    if (!release_callback.HasBeenNotified()) {
      release_callback.Notify();
    }
    action_thread.reset();
    lock_holder_thread.reset();
  };

  unregister_handed_off = true;
  lock_holder_thread.reset(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "peer_ctx_lock_holder", [&]() {
        std::unique_ptr<ActivateContext> activation = peer_executor->Activate();
        lock_attempt_started.Notify();
        CUresult unreg_result = cuMemHostUnregister(host_pin_buffer);
        result.lock_holder_status = cuda::ToStatus(unreg_result);
        lock_holder_done.Notify();
      }));

  lock_attempt_started.WaitForNotification();
  // Confirm cuMemHostUnregister remains blocked waiting for peer_stream to
  // drain (returns immediately if the driver does not block or fails early).
  result.lock_holder_blocked_before_action =
      !lock_holder_done.WaitForNotificationWithTimeout(absl::Milliseconds(250));

  action_thread.reset(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "d2d_action", [&]() {
        result.action_status = std::move(action)();
        action_done.Notify();
      }));

  result.completed_while_locked =
      action_done.WaitForNotificationWithTimeout(action_timeout);
  result.lock_holder_still_blocked_after_action =
      !lock_holder_done.HasBeenNotified();

  std::move(release_on_exit).Invoke();
  ABSL_RETURN_IF_ERROR(peer_stream->BlockHostUntilDone());
  return result;
}

class CudaStreamMultiGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform, GetCudaPlatform());
    if (platform->VisibleDeviceCount() < 2) {
      GTEST_SKIP() << "Test requires at least 2 GPUs.";
    }
    ASSERT_OK_AND_ASSIGN(executor0_, GetCudaExecutor(platform, 0));
    ASSERT_OK_AND_ASSIGN(executor1_, GetCudaExecutor(platform, 1));
    ASSERT_OK_AND_ASSIGN(
        stream0_, CudaStream::Create(executor0_, /*priority=*/std::nullopt));
  }

  absl::StatusOr<bool> BothDevicesSupport(CUdevice_attribute attribute) const {
    ABSL_ASSIGN_OR_RETURN(int val0, GetDeviceAttribute(0, attribute));
    ABSL_ASSIGN_OR_RETURN(int val1, GetDeviceAttribute(1, attribute));
    return val0 != 0 && val1 != 0;
  }

  CudaExecutor* executor0_ = nullptr;
  CudaExecutor* executor1_ = nullptr;
  std::unique_ptr<CudaStream> stream0_;
};

// Negative control proving RunWhilePeerContextLockHeld genuinely holds GPU 1's
// primary context lock: a direct cuMemcpyPeerAsync blocks until the lock is
// released.
TEST_F(CudaStreamMultiGpuTest, DirectMemcpyPeerAsyncBlocksOnPeerContextLock) {
  ASSERT_OK_AND_ASSIGN(
      bool vmm_supported,
      BothDevicesSupport(
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED));
  if (!vmm_supported) {
    GTEST_SKIP() << "Test requires VMM support on both GPUs.";
  }
  if (!executor0_->CanEnablePeerAccessTo(executor1_)) {
    GTEST_SKIP() << "Test requires P2P access capability between GPU 0 and 1.";
  }

  const std::array<CUmemAccessDesc, 2> rw_both = {
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
      MakeDeviceAccessDesc(1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
  };
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm0,
                       NonFabricVmmAllocation::Create(0, kCopyBytes, rw_both));
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm1,
                       NonFabricVmmAllocation::Create(1, kCopyBytes, rw_both));
  ASSERT_OK_AND_ASSIGN(CUcontext ctx0, GetPrimaryContext(executor0_));
  ASSERT_OK_AND_ASSIGN(CUcontext ctx1, GetPrimaryContext(executor1_));

  ASSERT_OK_AND_ASSIGN(PeerContextLockResult result,
                       RunWhilePeerContextLockHeld(
                           executor1_,
                           [&]() -> absl::Status {
                             std::unique_ptr<ActivateContext> activation =
                                 executor0_->Activate();
                             ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemcpyPeerAsync(
                                 vmm1.ptr(), ctx1, vmm0.ptr(), ctx0, kCopyBytes,
                                 stream0_->stream_handle())));
                             return stream0_->BlockHostUntilDone();
                           },
                           /*action_timeout=*/absl::Milliseconds(500)));

  EXPECT_TRUE(result.lock_holder_blocked_before_action);
  EXPECT_FALSE(result.completed_while_locked);
  EXPECT_TRUE(result.lock_holder_still_blocked_after_action);
  EXPECT_THAT(result.action_status, IsOk());
  EXPECT_THAT(result.lock_holder_status, IsOk());
}

TEST_F(CudaStreamMultiGpuTest, MemcpyD2DNonFabricVmmWithPeerAccessIsLockFree) {
  ASSERT_OK_AND_ASSIGN(
      bool vmm_supported,
      BothDevicesSupport(
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED));
  if (!vmm_supported) {
    GTEST_SKIP() << "Test requires VMM support on both GPUs.";
  }
  if (!executor0_->CanEnablePeerAccessTo(executor1_)) {
    GTEST_SKIP() << "Test requires P2P access capability between GPU 0 and 1.";
  }

  const std::array<CUmemAccessDesc, 2> rw_both = {
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
      MakeDeviceAccessDesc(1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
  };
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm0_alloc,
                       NonFabricVmmAllocation::Create(
                           0, kSliceOffsetBytes + kCopyBytes, rw_both));
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm1_alloc,
                       NonFabricVmmAllocation::Create(
                           1, kSliceOffsetBytes + kCopyBytes, rw_both));

  // Verify neither allocation has fabric handles, so IsFabricMemory is false
  // and cuMemcpyDtoDAsync dispatch must come from
  // CU_POINTER_ATTRIBUTE_ACCESS_FLAGS.
  ASSERT_OK_AND_ASSIGN(uint64_t handle_types0,
                       GetAllowedHandleTypes(executor0_, vmm0_alloc.ptr()));
  ASSERT_OK_AND_ASSIGN(uint64_t handle_types1,
                       GetAllowedHandleTypes(executor0_, vmm1_alloc.ptr()));
  ASSERT_EQ(handle_types0 & CU_MEM_HANDLE_TYPE_FABRIC, 0);
  ASSERT_EQ(handle_types1 & CU_MEM_HANDLE_TYPE_FABRIC, 0);

  EXPECT_THAT(GetAccessFlags(executor0_, vmm0_alloc.ptr()),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE));
  EXPECT_THAT(GetAccessFlags(executor0_, vmm1_alloc.ptr()),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE));

  // GPU 0 -> GPU 1 copy at a non-zero offset while GPU 1's primary context lock
  // is held exclusively.
  const std::vector<uint32_t> forward_pattern = MakePattern(kNumElements, 0x10);
  const std::vector<uint32_t> zeros(kNumElements, 0);
  DeviceAddressBase src0 = vmm0_alloc.Slice(kSliceOffsetBytes, kCopyBytes);
  DeviceAddressBase dst1 = vmm1_alloc.Slice(kSliceOffsetBytes, kCopyBytes);
  ASSERT_THAT(WritePattern(executor0_, src0, forward_pattern), IsOk());
  ASSERT_THAT(WritePattern(executor1_, dst1, zeros), IsOk());

  EXPECT_THAT(
      RunWhilePeerContextLockHeld(executor1_,
                                  [&]() -> absl::Status {
                                    ABSL_RETURN_IF_ERROR(stream0_->MemcpyD2D(
                                        &dst1, src0, kCopyBytes));
                                    return stream0_->BlockHostUntilDone();
                                  }),
      IsOkAndHolds(CompletedWhilePeerContextLocked()));
  EXPECT_THAT(ReadPattern(executor1_, dst1, kNumElements),
              IsOkAndHolds(ElementsAreArray(forward_pattern)));

  // GPU 1 -> GPU 0 copy on GPU 0's stream while GPU 1's primary context lock is
  // held exclusively.
  const std::vector<uint32_t> reverse_pattern = MakePattern(kNumElements, 0x99);
  ASSERT_THAT(WritePattern(executor1_, dst1, reverse_pattern), IsOk());
  ASSERT_THAT(WritePattern(executor0_, src0, zeros), IsOk());

  EXPECT_THAT(
      RunWhilePeerContextLockHeld(executor1_,
                                  [&]() -> absl::Status {
                                    ABSL_RETURN_IF_ERROR(stream0_->MemcpyD2D(
                                        &src0, dst1, kCopyBytes));
                                    return stream0_->BlockHostUntilDone();
                                  }),
      IsOkAndHolds(CompletedWhilePeerContextLocked()));
  EXPECT_THAT(ReadPattern(executor0_, src0, kNumElements),
              IsOkAndHolds(ElementsAreArray(reverse_pattern)));
}

TEST_F(CudaStreamMultiGpuTest,
       MemcpyD2DNonFabricVmmWithoutPeerAccessFallsBack) {
  ASSERT_OK_AND_ASSIGN(
      bool vmm_supported,
      BothDevicesSupport(
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED));
  if (!vmm_supported) {
    GTEST_SKIP() << "Test requires VMM support on both GPUs.";
  }

  const std::array<CUmemAccessDesc, 1> rw_dev0 = {
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
  };
  const std::array<CUmemAccessDesc, 1> rw_dev1 = {
      MakeDeviceAccessDesc(1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
  };
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm0_alloc,
                       NonFabricVmmAllocation::Create(0, kCopyBytes, rw_dev0));
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation vmm1_alloc,
                       NonFabricVmmAllocation::Create(1, kCopyBytes, rw_dev1));

  EXPECT_THAT(GetAccessFlags(executor0_, vmm1_alloc.ptr()),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_NONE));

  DeviceAddressBase addr0 = vmm0_alloc.Slice(0, kCopyBytes);
  DeviceAddressBase addr1 = vmm1_alloc.Slice(0, kCopyBytes);

  const std::vector<uint32_t> pattern_0_to_1 = MakePattern(kNumElements, 0x20);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor0_, addr0, executor1_,
                              addr1, pattern_0_to_1),
              IsOkAndHolds(ElementsAreArray(pattern_0_to_1)));

  const std::vector<uint32_t> pattern_1_to_0 = MakePattern(kNumElements, 0x30);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor1_, addr1, executor0_,
                              addr0, pattern_1_to_0),
              IsOkAndHolds(ElementsAreArray(pattern_1_to_0)));
}

// Regression check for legacy context-owned cuMemAlloc buffers without P2P
// enabled on context 0 -> context 1 (restores pre-existing peer-access state).
TEST_F(CudaStreamMultiGpuTest, MemcpyD2DCuMemAllocWithoutPeerAccess) {
  ASSERT_OK_AND_ASSIGN(ScopedCuMemAlloc alloc0,
                       ScopedCuMemAlloc::Create(executor0_, kCopyBytes));
  ASSERT_OK_AND_ASSIGN(ScopedCuMemAlloc alloc1,
                       ScopedCuMemAlloc::Create(executor1_, kCopyBytes));
  ASSERT_OK_AND_ASSIGN(CUcontext ctx1, GetPrimaryContext(executor1_));

  bool peer_access_was_enabled = false;
  {
    std::unique_ptr<ActivateContext> activation = executor0_->Activate();
    CUresult disable_res = cuCtxDisablePeerAccess(ctx1);
    ASSERT_TRUE(disable_res == CUDA_SUCCESS ||
                disable_res == CUDA_ERROR_PEER_ACCESS_NOT_ENABLED)
        << cuda::ToStatus(disable_res);
    peer_access_was_enabled = (disable_res == CUDA_SUCCESS);
  }
  absl::Cleanup restore_peer_access = [&]() {
    if (peer_access_was_enabled) {
      std::unique_ptr<ActivateContext> activation = executor0_->Activate();
      cuCtxEnablePeerAccess(ctx1, /*flags=*/0);
    }
  };

  const std::vector<uint32_t> pattern_0_to_1 = MakePattern(kNumElements, 0x40);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor0_, alloc0.address(),
                              executor1_, alloc1.address(), pattern_0_to_1),
              IsOkAndHolds(ElementsAreArray(pattern_0_to_1)));

  const std::vector<uint32_t> pattern_1_to_0 = MakePattern(kNumElements, 0x45);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor1_, alloc1.address(),
                              executor0_, alloc0.address(), pattern_1_to_0),
              IsOkAndHolds(ElementsAreArray(pattern_1_to_0)));
}

// Regression check for legacy context-owned cuMemAlloc buffers with P2P
// enabled. Unlike VMM and mempool allocations, context-owned cuMemAlloc memory
// still synchronizes on the peer context lock in libcuda even under
// cuMemcpyDtoDAsync, so this test checks copy correctness and restores state.
TEST_F(CudaStreamMultiGpuTest, MemcpyD2DCuMemAllocWithPeerAccess) {
  if (!executor0_->CanEnablePeerAccessTo(executor1_)) {
    GTEST_SKIP() << "Test requires P2P access capability between GPU 0 and 1.";
  }
  ASSERT_OK_AND_ASSIGN(ScopedCuMemAlloc alloc0,
                       ScopedCuMemAlloc::Create(executor0_, kCopyBytes));
  ASSERT_OK_AND_ASSIGN(ScopedCuMemAlloc alloc1,
                       ScopedCuMemAlloc::Create(executor1_, kCopyBytes));
  ASSERT_OK_AND_ASSIGN(CUcontext ctx1, GetPrimaryContext(executor1_));

  bool enabled_by_test = false;
  {
    std::unique_ptr<ActivateContext> activation = executor0_->Activate();
    CUresult enable_res = cuCtxEnablePeerAccess(ctx1, /*flags=*/0);
    ASSERT_TRUE(enable_res == CUDA_SUCCESS ||
                enable_res == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
        << cuda::ToStatus(enable_res);
    enabled_by_test = (enable_res == CUDA_SUCCESS);
  }
  absl::Cleanup restore_peer_access = [&]() {
    if (enabled_by_test) {
      std::unique_ptr<ActivateContext> activation = executor0_->Activate();
      cuCtxDisablePeerAccess(ctx1);
    }
  };

  EXPECT_THAT(GetAccessFlags(executor0_, alloc1.ptr()),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE));

  const std::vector<uint32_t> pattern_0_to_1 = MakePattern(kNumElements, 0x50);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor0_, alloc0.address(),
                              executor1_, alloc1.address(), pattern_0_to_1),
              IsOkAndHolds(ElementsAreArray(pattern_0_to_1)));

  const std::vector<uint32_t> pattern_1_to_0 = MakePattern(kNumElements, 0x55);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor1_, alloc1.address(),
                              executor0_, alloc0.address(), pattern_1_to_0),
              IsOkAndHolds(ElementsAreArray(pattern_1_to_0)));
}

TEST_F(CudaStreamMultiGpuTest, MemcpyD2DReadOnlyPeerVmmAccessFlags) {
  ASSERT_OK_AND_ASSIGN(
      bool vmm_supported,
      BothDevicesSupport(
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED));
  if (!vmm_supported) {
    GTEST_SKIP() << "Test requires VMM support on both GPUs.";
  }
  if (!executor0_->CanEnablePeerAccessTo(executor1_)) {
    GTEST_SKIP() << "Test requires P2P access capability between GPU 0 and 1.";
  }

  const std::array<CUmemAccessDesc, 1> local_rw = {
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
  };
  const std::array<CUmemAccessDesc, 2> peer_ro_for_dev0 = {
      MakeDeviceAccessDesc(1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READ),
  };
  ASSERT_OK_AND_ASSIGN(NonFabricVmmAllocation local_vmm,
                       NonFabricVmmAllocation::Create(0, kCopyBytes, local_rw));
  absl::StatusOr<NonFabricVmmAllocation> peer_ro_vmm =
      NonFabricVmmAllocation::Create(1, kCopyBytes, peer_ro_for_dev0);
  if (absl::IsUnimplemented(peer_ro_vmm.status())) {
    GTEST_SKIP() << "Read-only peer VMM access is not supported: "
                 << peer_ro_vmm.status();
  }
  ASSERT_THAT(peer_ro_vmm, IsOk());

  // Verify GPU 0 only has READ access (not READWRITE) to peer_ro_vmm.
  EXPECT_THAT(GetAccessFlags(executor0_, peer_ro_vmm->ptr()),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READ));

  DeviceAddressBase local_addr = local_vmm.Slice(0, kCopyBytes);
  DeviceAddressBase peer_addr = peer_ro_vmm->Slice(0, kCopyBytes);
  const std::vector<uint32_t> zeros(kNumElements, 0);

  // Writing to peer_addr (dst) from GPU 0 must detect READ-only access
  // (IsDirectlyAccessible(dst, /*write=*/true) == false) and fall back cleanly
  // to cuMemcpyPeerAsync, which writes using GPU 1's READWRITE context.
  const std::vector<uint32_t> write_pattern = MakePattern(kNumElements, 0x60);
  EXPECT_THAT(CopyAndReadBack(stream0_.get(), executor0_, local_addr,
                              executor1_, peer_addr, write_pattern),
              IsOkAndHolds(ElementsAreArray(write_pattern)));

  // Reading from peer_addr (src) on GPU 0 satisfies
  // IsDirectlyAccessible(src, /*write=*/false) == true, so it dispatches
  // cuMemcpyDtoDAsync without acquiring GPU 1's primary context lock.
  const std::vector<uint32_t> read_pattern = MakePattern(kNumElements, 0x70);
  ASSERT_THAT(WritePattern(executor1_, peer_addr, read_pattern), IsOk());
  ASSERT_THAT(WritePattern(executor0_, local_addr, zeros), IsOk());

  EXPECT_THAT(
      RunWhilePeerContextLockHeld(executor1_,
                                  [&]() -> absl::Status {
                                    ABSL_RETURN_IF_ERROR(stream0_->MemcpyD2D(
                                        &local_addr, peer_addr, kCopyBytes));
                                    return stream0_->BlockHostUntilDone();
                                  }),
      IsOkAndHolds(CompletedWhilePeerContextLocked()));
  EXPECT_THAT(ReadPattern(executor0_, local_addr, kNumElements),
              IsOkAndHolds(ElementsAreArray(read_pattern)));
}

TEST_F(CudaStreamMultiGpuTest, MemcpyD2DMemPoolWithPeerAccessIsLockFree) {
  ASSERT_OK_AND_ASSIGN(
      bool pools_supported,
      BothDevicesSupport(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED));
  if (!pools_supported) {
    GTEST_SKIP() << "Test requires CUDA memory pools on both GPUs.";
  }
  if (!executor0_->CanEnablePeerAccessTo(executor1_)) {
    GTEST_SKIP() << "Test requires P2P access capability between GPU 0 and 1.";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream1,
                       CudaStream::Create(executor1_,
                                          /*priority=*/std::nullopt));

  CUmemPoolProps pool_props = {};
  pool_props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  pool_props.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  pool_props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  pool_props.location.id = 1;

  CUmemoryPool pool1 = nullptr;
  {
    std::unique_ptr<ActivateContext> activation = executor1_->Activate();
    ASSERT_THAT(cuda::ToStatus(cuMemPoolCreate(&pool1, &pool_props)), IsOk());
  }
  absl::Cleanup destroy_pool = [&]() {
    std::unique_ptr<ActivateContext> activation = executor1_->Activate();
    cuMemPoolDestroy(pool1);
  };

  CUmemAccessDesc access_for_dev0 =
      MakeDeviceAccessDesc(0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  ASSERT_THAT(cuda::ToStatus(cuMemPoolSetAccess(pool1, &access_for_dev0, 1)),
              IsOk());

  CUdeviceptr peer_pool_ptr = 0;
  {
    std::unique_ptr<ActivateContext> activation = executor1_->Activate();
    ASSERT_THAT(
        cuda::ToStatus(cuMemAllocFromPoolAsync(
            &peer_pool_ptr, kCopyBytes, pool1, stream1->stream_handle())),
        IsOk());
  }
  absl::Cleanup free_peer_pool_ptr = [&]() {
    std::unique_ptr<ActivateContext> activation = executor1_->Activate();
    cuMemFreeAsync(peer_pool_ptr, stream1->stream_handle());
    stream1->BlockHostUntilDone().IgnoreError();
  };
  ASSERT_THAT(stream1->BlockHostUntilDone(), IsOk());

  ASSERT_OK_AND_ASSIGN(ScopedCuMemAlloc local_alloc,
                       ScopedCuMemAlloc::Create(executor0_, kCopyBytes));

  EXPECT_THAT(GetAccessFlags(executor0_, peer_pool_ptr),
              IsOkAndHolds(CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE));

  DeviceAddressBase local_addr = local_alloc.address();
  DeviceAddressBase peer_addr(absl::bit_cast<void*>(peer_pool_ptr), kCopyBytes);
  const std::vector<uint32_t> pattern = MakePattern(kNumElements, 0x80);
  const std::vector<uint32_t> zeros(kNumElements, 0);
  ASSERT_THAT(WritePattern(executor0_, local_addr, pattern), IsOk());
  ASSERT_THAT(WritePattern(executor1_, peer_addr, zeros), IsOk());

  EXPECT_THAT(
      RunWhilePeerContextLockHeld(executor1_,
                                  [&]() -> absl::Status {
                                    ABSL_RETURN_IF_ERROR(stream0_->MemcpyD2D(
                                        &peer_addr, local_addr, kCopyBytes));
                                    return stream0_->BlockHostUntilDone();
                                  }),
      IsOkAndHolds(CompletedWhilePeerContextLocked()));
  EXPECT_THAT(ReadPattern(executor1_, peer_addr, kNumElements),
              IsOkAndHolds(ElementsAreArray(pattern)));
}

}  // namespace
}  // namespace stream_executor::gpu
