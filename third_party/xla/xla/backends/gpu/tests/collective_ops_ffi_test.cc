/* Copyright 2025 The OpenXLA Authors.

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
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/tests/collective_ops_e2e_test_base.h"
#include "xla/backends/gpu/tests/collective_ops_ffi_kernels.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/collectives_api.h"
#include "xla/ffi/api/collectives_c_api.h"
#include "xla/ffi/collectives_ffi.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_interop.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/runtime/device_id.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/rendezvous.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
using ::testing::Bool;
using ::testing::Combine;
using ::testing::Values;

// Defined in `collective_ops_ffi_communicator_{cuda,default}.cc` and selected
// at link time. The default translation unit returns Unimplemented.
absl::Status CommunicatorAllReduceU32(se::Stream* stream,
                                      XLA_FFI_Communicator* communicator,
                                      const void* send_buffer,
                                      void* recv_buffer, int64_t count);

// Defined in `collective_ops_ffi_communicator_{cuda,default}.cc` and selected
// at link time. The default translation unit returns Unimplemented.
absl::StatusOr<void*> GetWindowPeerDevicePointer(XLA_FFI_Window* window,
                                                 size_t window_offset,
                                                 int peer);

struct SynchronizationSignals {
  absl::Mutex mutex;
  absl::BlockingCounter finished_kernels_counter;

  explicit SynchronizationSignals(int num_expected_kernels)
      : finished_kernels_counter(num_expected_kernels) {}

  void IncrementFinishedKernels() {
    absl::MutexLock lock(mutex);
    finished_kernels_counter.DecrementCount();
  }
};

absl::NoDestructor<std::unique_ptr<SynchronizationSignals>> global_signals;

// Base fixture for the FFI collective tests. Every module the test parses gets
// `xla_gpu_experimental_cache_nccl_window_in_communicator` set to
// `cache_windows_in_communicator`.
// TODO(b/576523277): Drop the parameter once caching on communicators is the
// only mode.
class CollectiveOpsTestFFIBase : public CollectiveOpsE2ETestBase {
 public:
  explicit CollectiveOpsTestFFIBase(bool cache_windows_in_communicator)
      : CollectiveOpsE2ETestBase(/*memory_size=*/32 * kMB,
                                 /*collectives_memory_size=*/32 * kMB),
        cache_windows_in_communicator_(cache_windows_in_communicator) {}

  void SetUp() override {
    CollectiveOpsE2ETestBase::SetUp();
    *global_signals =
        std::make_unique<SynchronizationSignals>(/*num_expected_kernels=*/2);
  }

  void TearDown() override {
    CollectiveOpsE2ETestBase::TearDown();
    global_signals->reset();
    // Cliques and the symmetric windows cached on their communicators outlive
    // a test. Destroy them so that tests that run in the other mode do not see
    // windows registered in this one.
    internal::DestroyAcquiredCliques();
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        CollectiveOpsE2ETestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_cache_nccl_window_in_communicator(
        cache_windows_in_communicator_);
    return debug_options;
  }

  bool cache_windows_in_communicator() const {
    return cache_windows_in_communicator_;
  }

 private:
  const bool cache_windows_in_communicator_;
};

// Parameterized over whether symmetric windows are cached on communicators.
class CollectiveOpsTestFFI : public CollectiveOpsTestFFIBase,
                             public ::testing::WithParamInterface<bool> {
 public:
  CollectiveOpsTestFFI() : CollectiveOpsTestFFIBase(GetParam()) {}
};

static std::string WindowCacheModeName(bool cache_windows_in_communicator) {
  return cache_windows_in_communicator ? "CommunicatorWindowCache"
                                       : "ExecutableWindowCache";
}

INSTANTIATE_TEST_SUITE_P(WindowCacheModes, CollectiveOpsTestFFI, Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return WindowCacheModeName(info.param);
                         });

static constexpr int64_t kNumReplicas = 2;

// In this test we execute all collective operations across all devices.
static ReplicaGroup AllDevices() {
  ReplicaGroup group;
  for (int64_t i = 0; i < kNumReplicas; ++i) {
    group.add_replica_ids(i);
  }
  return group;
}

// This is a prepare handler that tells XLA:GPU runtime what collective cliques
// should be acquired before the execution starts. All collective operations
// must let XLA:GPU runtime know what cliques they need ahead of time.
static absl::Status PrepareAllReduce(
    const CollectiveParams* collective_params,
    CollectiveCliqueRequests* clique_requests) {
  TF_RET_CHECK(collective_params && clique_requests);

  // Request a clique that covers all devices (this test runs on 2 gpus).
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID, false));

  std::vector<GlobalDeviceId> all_device_groups;
  for (int i = 0; i < kNumReplicas; ++i) {
    all_device_groups.push_back(GlobalDeviceId(i));
  }

  // Ask XLA:GPU runtime to acquire a clique for this key. Later we will be
  // able to get access to it from the execute handler.
  ABSL_RETURN_IF_ERROR(clique_requests->RequestClique(
      clique_key, /*device_groups=*/{all_device_groups}));

  return absl::OkStatus();
}

// This is a prepare handler for device-initiated collective operation which
// in addition to the clique asks for device comms and symmetric memory.
static absl::Status PrepareDeviceAllReduce(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    CollectiveCliqueRequests* clique_requests,
    CollectiveMemoryRequests* memory_requests) {
  TF_RET_CHECK(collective_params && clique_requests);

  // Request a clique that covers all devices (this test runs on 2 gpus).
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  // Ask for a device communicator with 8 lsa barriers.
  CollectiveCliqueRequests::CliqueRequirements requirements;
  requirements.dev_comm.emplace();
  requirements.dev_comm->lsa_barrier_count = 8;
  std::vector<GlobalDeviceId> all_device_groups;
  for (int i = 0; i < kNumReplicas; ++i) {
    all_device_groups.push_back(GlobalDeviceId(i));
  }
  // Request XLA:GPU runtime to acquire a clique for this key. Later we will be
  // able to get access to it from the execute handler.
  ABSL_RETURN_IF_ERROR(clique_requests->RequestClique(
      clique_key, /*device_groups=*/{all_device_groups}, requirements));

  // Request src and dst buffers to be symmetric on the given clique.
  ABSL_RETURN_IF_ERROR(memory_requests->RequestSymmetricAddress(
      clique_key, src.device_memory()));
  ABSL_RETURN_IF_ERROR(memory_requests->RequestSymmetricAddress(
      clique_key, dst->device_memory()));

  return absl::OkStatus();
}

// This is a prepare handler for device-initiated collective operation which
// uses collective multimem to access peer devices, but does it via symmetric
// memory handle.
static absl::Status PrepareSymMulticastAllReduce(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    CollectiveCliqueRequests* clique_requests,
    CollectiveMemoryRequests* memory_requests) {
  TF_RET_CHECK(collective_params && memory_requests);

  // Request a clique that covers all devices (this test runs on 2 gpus).
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  std::vector<GlobalDeviceId> all_device_groups;
  for (int i = 0; i < kNumReplicas; ++i) {
    all_device_groups.push_back(GlobalDeviceId(i));
  }
  ABSL_RETURN_IF_ERROR(clique_requests->RequestClique(
      clique_key, /*device_groups=*/{all_device_groups}));

  // Request src buffer to be symmetric on the given clique.
  ABSL_RETURN_IF_ERROR(memory_requests->RequestSymmetricAddress(
      clique_key, src.device_memory()));

  return absl::OkStatus();
}

// This is a prepare handler for device-initiated collective operation which
// uses collective peer memory to access peer devices, but does it via symmetric
// memory handle.
static absl::Status PrepareSymPeerAllReduce(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    CollectiveCliqueRequests* clique_requests,
    CollectiveMemoryRequests* memory_requests) {
  TF_RET_CHECK(collective_params && memory_requests);

  // Request a clique that covers all devices (this test runs on 2 gpus).
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  std::vector<GlobalDeviceId> all_device_groups;
  for (int i = 0; i < kNumReplicas; ++i) {
    all_device_groups.push_back(GlobalDeviceId(i));
  }
  ABSL_RETURN_IF_ERROR(clique_requests->RequestClique(
      clique_key, /*device_groups=*/{all_device_groups}));

  // Request src buffer to be symmetric on the given clique.
  ABSL_RETURN_IF_ERROR(memory_requests->RequestSymmetricAddress(
      clique_key, src.device_memory()));

  return absl::OkStatus();
}

static absl::Status PrepareMultiGpuBarrier(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    CollectiveCliqueRequests* clique_requests) {
  TF_RET_CHECK(collective_params && clique_requests);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  CollectiveCliqueRequests::CliqueRequirements requirements;
  requirements.barrier_reqs = CollectiveCliqueRequests::BarrierRequirements{
      /*use_cross_device_barrier=*/true};

  std::vector<GlobalDeviceId> all_device_groups;
  for (int i = 0; i < kNumReplicas; ++i) {
    all_device_groups.push_back(GlobalDeviceId(i));
  }

  ABSL_RETURN_IF_ERROR(clique_requests->RequestClique(
      clique_key, /*device_groups=*/{all_device_groups}, requirements));

  return absl::OkStatus();
}

// This is a prepare handler for device-initiated collective operation which
// uses collective peer memory to access peer devices.
static absl::Status PreparePeerAllReduce(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    CollectiveMemoryRequests* memory_requests) {
  TF_RET_CHECK(collective_params && memory_requests);

  // Request a clique that covers all devices (this test runs on 2 gpus).
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  // Request src buffer from all peers in the given clique.
  ABSL_RETURN_IF_ERROR(
      memory_requests->RequestPeerAddress(clique_key, src.device_memory()));

  return absl::OkStatus();
}

namespace {
struct RawCollectives : ffi::Collectives {
  using Type = const XLA_FFI_Collectives_Extension*;

  static Type Create(const XLA_FFI_Api*, const CExtension* extension) {
    return extension;
  }
};

std::vector<std::vector<int64_t>> PublicApiReplicaGroups() {
  std::vector<int64_t> ids;
  ids.reserve(kNumReplicas);
  for (int64_t i = 0; i < kNumReplicas; ++i) {
    ids.push_back(i);
  }
  return {std::move(ids)};
}

// Prepare handler: requests the XLA-owned collective clique via the public
// collectives FFI extension, using the C++ Communicator wrapper.
absl::Status PreparePublicApiAllReduce(ffi::Communicator comm) {
  return comm.RequestCommunicator(ffi::GroupMode::kFlattenedId,
                                  PublicApiReplicaGroups(),
                                  /*communication_id=*/0);
}

// Execute handler: gets the XLA-owned communicator via the public collectives
// FFI extension and runs an all-reduce on it via the platform collective
// library (see CommunicatorAllReduceU32).
absl::Status PublicApiAllReduce(se::Stream* stream, ffi::BufferR0<U32> src,
                                ffi::Result<ffi::BufferR0<U32>> dst,
                                ffi::Communicator comm) {
  ABSL_ASSIGN_OR_RETURN(XLA_FFI_Communicator * communicator,
                   comm.GetCommunicator(ffi::GroupMode::kFlattenedId,
                                        PublicApiReplicaGroups(),
                                        /*communication_id=*/0));
  TF_RET_CHECK(communicator != nullptr);
  return CommunicatorAllReduceU32(
      stream, communicator, src.device_memory().opaque(),
      dst->device_memory().opaque(), src.element_count());
}

absl::Status PreparePublicApiCommunicatorRank(ffi::Communicator comm) {
  return comm.RequestCommunicator(ffi::GroupMode::kFlattenedId, {{1, 0}},
                                  /*communication_id=*/0);
}

absl::Status CheckPublicApiCommunicatorRank(
    se::Stream* stream, ffi::Result<ffi::BufferR0<S32>> rank,
    ffi::Communicator comm, const XLA_FFI_Collectives_Extension* extension) {
  ABSL_ASSIGN_OR_RETURN(
      ffi::CommunicatorWithRankInfo info,
      comm.GetCommunicatorWithRankInfo(ffi::GroupMode::kFlattenedId, {{1, 0}},
                                       /*communication_id=*/0));
  TF_RET_CHECK(info.communicator != nullptr);
  EXPECT_EQ(info.size, kNumReplicas);

  const int64_t ids[] = {1, 0};
  XLA_FFI_ReplicaGroup group{ids, 2};
  XLA_FFI_Communicator_Get_Args args = {};
  args.group_mode = XLA_FFI_GROUP_FLATTENED_ID;
  args.groups = &group;
  args.num_groups = 1;
  args.rank = -1;
  args.size = -1;
  args.struct_size =
      XLA_FFI_STRUCT_SIZE(XLA_FFI_Communicator_Get_Args, communicator);
  ABSL_RETURN_IF_ERROR(
      ffi::TakeError(extension->get_communicator(extension, &args)));
  EXPECT_EQ(args.communicator, info.communicator);
  EXPECT_EQ(args.rank, -1);
  EXPECT_EQ(args.size, -1);

  for (size_t struct_size : {
           XLA_FFI_STRUCT_SIZE(XLA_FFI_Communicator_Get_Args, communicator) - 1,
           XLA_FFI_STRUCT_SIZE(XLA_FFI_Communicator_Get_Args, size) - 1,
       }) {
    SCOPED_TRACE(struct_size);
    args.struct_size = struct_size;
    args.communicator = nullptr;
    args.rank = -1;
    args.size = -1;
    EXPECT_THAT(ffi::TakeError(extension->get_communicator(extension, &args)),
                absl_testing::StatusIs(
                    absl::StatusCode::kInvalidArgument,
                    ::testing::HasSubstr(
                        "Unexpected XLA_FFI_Communicator_Get_Args size")));
    EXPECT_EQ(args.communicator, nullptr);
    EXPECT_EQ(args.rank, -1);
    EXPECT_EQ(args.size, -1);
  }
  se::DeviceAddressBase output = rank->device_memory();
  return stream->Memset32(&output, static_cast<uint32_t>(info.rank),
                          output.size());
}

absl::Status PreparePublicApiWindow(ffi::BufferR0<U32> src,
                                    ffi::Result<ffi::BufferR0<U32>> dst,
                                    ffi::Communicator comm) {
  ABSL_RETURN_IF_ERROR(comm.RequestCommunicator(ffi::GroupMode::kFlattenedId,
                                           PublicApiReplicaGroups(),
                                           /*communication_id=*/0));
  std::vector<ffi::CollectiveMemoryRegion> regions = {
      {src.device_memory().opaque(), src.device_memory().size()}};
  return comm.RequestWindow(ffi::GroupMode::kFlattenedId,
                            PublicApiReplicaGroups(),
                            /*communication_id=*/0, regions);
}

absl::Status PrepareBadPublicApiWindow(ffi::BufferR0<U32> src,
                                       ffi::Result<ffi::BufferR0<U32>> dst,
                                       ffi::Communicator comm) {
  std::vector<ffi::CollectiveMemoryRegion> regions = {
      {src.device_memory().opaque(), src.device_memory().size()}};
  return comm.RequestWindow(ffi::GroupMode::kFlattenedId,
                            PublicApiReplicaGroups(),
                            /*communication_id=*/0, regions);
}

absl::Status WindowPeerAllReduceU32(se::Stream* stream, XLA_FFI_Window* window,
                                    size_t window_offset, void* recv_buffer,
                                    int64_t count) {
  ABSL_ASSIGN_OR_RETURN(void* src0, GetWindowPeerDevicePointer(window, window_offset,
                                                          /*peer=*/0));
  ABSL_ASSIGN_OR_RETURN(void* src1, GetWindowPeerDevicePointer(window, window_offset,
                                                          /*peer=*/1));
  TF_RET_CHECK(src0 != nullptr && src1 != nullptr);

  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  static constexpr int32_t kKey = 0;
  const int32_t* key = &kKey;
  ABSL_RETURN_IF_ERROR(Rendezvous<const int32_t*>(
      "WindowPeerAllReduceU32", key, 2, absl::Seconds(1), absl::Seconds(5)));

  ABSL_ASSIGN_OR_RETURN(auto kernel,
                   stream_executor::gpu::GpuKernelRegistry::GetGlobalRegistry()
                       .LoadKernel<Peer2AllReduce>(stream->parent()));

  const uint64_t byte_size = static_cast<uint64_t>(count) * sizeof(uint32_t);
  stream_executor::BlockDim block_dims(1);
  stream_executor::ThreadDim thread_dims(8);
  ABSL_RETURN_IF_ERROR(
      kernel.Launch(thread_dims, block_dims, stream,
                    stream_executor::DeviceAddress<uint32_t>::MakeFromByteSize(
                        src0, byte_size),
                    stream_executor::DeviceAddress<uint32_t>::MakeFromByteSize(
                        src1, byte_size),
                    stream_executor::DeviceAddress<uint32_t>::MakeFromByteSize(
                        recv_buffer, byte_size),
                    static_cast<size_t>(count)));
  return stream->BlockHostUntilDone();
}

absl::Status PublicApiWindow(se::Stream* stream, ffi::BufferR0<U32> src,
                             ffi::Result<ffi::BufferR0<U32>> dst,
                             ffi::Communicator comm) {
  ABSL_ASSIGN_OR_RETURN(
      ffi::WindowLookup lookup,
      comm.GetWindow(ffi::GroupMode::kFlattenedId, PublicApiReplicaGroups(),
                     /*communication_id=*/0, src.device_memory().opaque()));
  TF_RET_CHECK(lookup.window != nullptr);
  TF_RET_CHECK(lookup.offset == 0)
      << "Expected offset 0 for a registered base pointer, got "
      << lookup.offset;
  return WindowPeerAllReduceU32(stream, lookup.window, lookup.offset,
                                dst->device_memory().opaque(),
                                src.element_count());
}

absl::Status PublicApiRequestWindowInExecute(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    ffi::Communicator comm) {
  std::vector<ffi::CollectiveMemoryRegion> regions = {
      {src.device_memory().opaque(), src.device_memory().size()}};
  return comm.RequestWindow(ffi::GroupMode::kFlattenedId,
                            PublicApiReplicaGroups(),
                            /*communication_id=*/0, regions);
}

absl::Status PreparePublicApiGetWindowInPrepare(
    ffi::BufferR0<U32> src, ffi::Result<ffi::BufferR0<U32>> dst,
    ffi::Communicator comm) {
  ABSL_RETURN_IF_ERROR(comm.RequestCommunicator(ffi::GroupMode::kFlattenedId,
                                           PublicApiReplicaGroups(),
                                           /*communication_id=*/0));
  std::vector<ffi::CollectiveMemoryRegion> regions = {
      {src.device_memory().opaque(), src.device_memory().size()}};
  ABSL_RETURN_IF_ERROR(comm.RequestWindow(ffi::GroupMode::kFlattenedId,
                                     PublicApiReplicaGroups(),
                                     /*communication_id=*/0, regions));
  return comm
      .GetWindow(ffi::GroupMode::kFlattenedId, PublicApiReplicaGroups(),
                 /*communication_id=*/0, src.device_memory().opaque())
      .status();
}

absl::Status PublicApiGetWindowUnregistered(ffi::BufferR0<U32> src,
                                            ffi::Result<ffi::BufferR0<U32>> dst,
                                            ffi::Communicator comm) {
  return comm
      .GetWindow(ffi::GroupMode::kFlattenedId, PublicApiReplicaGroups(),
                 /*communication_id=*/0, dst->device_memory().opaque())
      .status();
}

absl::Status PreparePublicApiWindowNonZeroOffset(
    ffi::BufferR1<U32> src, ffi::Result<ffi::BufferR1<U32>> dst,
    ffi::Communicator comm) {
  ABSL_RETURN_IF_ERROR(comm.RequestCommunicator(ffi::GroupMode::kFlattenedId,
                                           PublicApiReplicaGroups(),
                                           /*communication_id=*/0));
  std::vector<ffi::CollectiveMemoryRegion> regions = {
      {src.device_memory().opaque(), src.device_memory().size()}};
  return comm.RequestWindow(ffi::GroupMode::kFlattenedId,
                            PublicApiReplicaGroups(),
                            /*communication_id=*/0, regions);
}

absl::Status PublicApiGetWindowNonZeroOffset(
    ffi::BufferR1<U32> src, ffi::Result<ffi::BufferR1<U32>> dst,
    ffi::Communicator comm) {
  ABSL_ASSIGN_OR_RETURN(
      ffi::WindowLookup base_lookup,
      comm.GetWindow(ffi::GroupMode::kFlattenedId, PublicApiReplicaGroups(),
                     /*communication_id=*/0, src.device_memory().opaque()));
  TF_RET_CHECK(base_lookup.window != nullptr);

  constexpr size_t kOffsetDelta = sizeof(uint32_t);
  const void* mid =
      static_cast<const char*>(src.device_memory().opaque()) + kOffsetDelta;
  ABSL_ASSIGN_OR_RETURN(
      ffi::WindowLookup mid_lookup,
      comm.GetWindow(ffi::GroupMode::kFlattenedId, PublicApiReplicaGroups(),
                     /*communication_id=*/0, mid));
  TF_RET_CHECK(mid_lookup.window == base_lookup.window);
  TF_RET_CHECK(mid_lookup.offset == base_lookup.offset + kOffsetDelta)
      << "Expected offset " << (base_lookup.offset + kOffsetDelta) << ", got "
      << mid_lookup.offset;
  return absl::OkStatus();
}
}  // namespace

// FFI handler that uses XLA:GPU collectives API to perform an all reduce. This
// is just a test that demonstrates how to use XLA:GPU collectives API in an FFI
// handler, builtin all-reduce is a much better option. This version
// demonstrates requesting a communication stream and synchronizing it with the
// main stream.
static absl::Status AllReduce(se::Stream* stream,
                              std::array<se::Stream*, 2> comm_streams,
                              ffi::BufferR0<U32> src,
                              ffi::Result<ffi::BufferR0<U32>> dst,
                              const CollectiveParams* collective_params,
                              const CollectiveCliques* collective_cliques) {
  TF_RET_CHECK(collective_params && collective_cliques);

  auto [comm_stream, unused_comm_stream] = comm_streams;
  (void)unused_comm_stream;  // we only test that we can bind two streams

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  // Get the communicator for the requested clique.
  ABSL_ASSIGN_OR_RETURN(Communicator * comm,
                   collective_cliques->GetComm(
                       clique_key, collective_params->global_device_id));

  // Synchronize communication stream with the main stream: make the
  // communication stream wait for all prior work on the main stream.
  ABSL_RETURN_IF_ERROR(comm_stream->WaitFor(stream));

  // Launch all-reduce on the communication stream.
  Future<> future =
      comm->AllReduce(src.device_memory(), dst->device_memory(),
                      src.element_type(), src.element_count(),
                      ReductionKind::SUM, GpuCollectives::On(*comm_stream));
  ABSL_RETURN_IF_ERROR(future.Await());

  // Synchronize main stream with the communication stream: make the main
  // stream wait for the all-reduce to complete.
  ABSL_RETURN_IF_ERROR(stream->WaitFor(comm_stream));

  return absl::OkStatus();
}

// FFI handler that launches device kernel that does all-reduce using NCCL
// device-side APIs.
static absl::Status DeviceAllReduce(se::Stream* stream, ffi::BufferR0<U32> src,
                                    ffi::Result<ffi::BufferR0<U32>> dst,
                                    const CollectiveParams* collective_params,
                                    const CollectiveCliques* collective_cliques,
                                    const CollectiveMemory* collective_memory) {
  TF_RET_CHECK(collective_params && collective_cliques && collective_memory);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  // Find collective memory for src and dst buffers.
  auto [sym_src, src_offset] =
      collective_memory->FindSymmetricMemory(clique_key, src.device_memory());
  auto [sym_dst, dst_offset] =
      collective_memory->FindSymmetricMemory(clique_key, dst->device_memory());
  TF_RET_CHECK(sym_src && sym_dst);

  // Get requested device communicator for a given clique.
  auto rank = clique_key.rank(collective_params->global_device_id);
  ABSL_ASSIGN_OR_RETURN(
      GpuDeviceCommunicator * dev_comm,
      collective_cliques->GetDeviceComm(
          clique_key, *rank,
          GpuDeviceCommunicator::Requirements{.lsa_barrier_count = 8}));

  // Load custom kernel that does device-initiated collectives.
  ABSL_ASSIGN_OR_RETURN(auto kernel, se::gpu::GpuKernelRegistry::GetGlobalRegistry()
                                    .LoadKernel<SymmetricAllReduce>(
                                        collective_params->executor));

  se::BlockDim block_dims(1);
  se::ThreadDim thread_dims(8);

  ABSL_RETURN_IF_ERROR(kernel.Launch(thread_dims, block_dims, stream, dev_comm,
                                sym_src, sym_dst, src_offset, dst_offset,
                                src.element_count()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  SynchronizationSignals* signals = global_signals->get();
  signals->IncrementFinishedKernels();
  return absl::OkStatus();
}

static absl::Status BlockedDeviceAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveCliques* collective_cliques,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(DeviceAllReduce(stream, src, dst, collective_params,
                                  collective_cliques, collective_memory));
  return stream->BlockHostUntilDone();
}

// FFI handler that launches device kernel that does all-reduce using NCCL
// device-side APIs.
static absl::Status DelayedDeviceAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveCliques* collective_cliques,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      stream->DoHostCallback([]() { absl::SleepFor(absl::Seconds(1)); }));
  ABSL_RETURN_IF_ERROR(DeviceAllReduce(stream, src, dst, collective_params,
                                  collective_cliques, collective_memory));
  return absl::OkStatus();
}

static absl::Status ExecuteMultiGpuBarrier(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveCliques* collective_cliques) {
  TF_RET_CHECK(collective_params && collective_cliques);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  auto rank = clique_key.rank(collective_params->global_device_id);
  ABSL_ASSIGN_OR_RETURN(GpuCommunicator * comm,
                   collective_cliques->GetComm(clique_key, *rank));

  GpuCollectives::Executor executor(stream);
  ABSL_RETURN_IF_ERROR(comm->LaunchMultiGpuBarrier(executor));

  // Copy src to dst so the HLO copy/return is valid.
  auto dst_addr = dst->device_memory();
  ABSL_RETURN_IF_ERROR(stream->Memcpy(&dst_addr, src.device_memory(),
                                 src.element_count() * sizeof(uint32_t)));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  SynchronizationSignals* signals = global_signals->get();
  signals->IncrementFinishedKernels();
  return absl::OkStatus();
}

static absl::Status SymMulticastAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  TF_RET_CHECK(collective_params && collective_memory);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  // Find collective memory for src buffer.
  auto [sym_src, src_offset] =
      collective_memory->FindSymmetricMemory(clique_key, src.device_memory());

  // Load custom kernel that does device-initiated collectives.
  ABSL_ASSIGN_OR_RETURN(auto kernel, se::gpu::GpuKernelRegistry::GetGlobalRegistry()
                                    .LoadKernel<MultimemAllReduce>(
                                        collective_params->executor));

  // Get multimem address for the src buffer.
  ABSL_ASSIGN_OR_RETURN(auto src_multimem, sym_src->multimem_addr());
  if (!src_multimem) {
    return absl::InternalError("Multimem address can't be resolved");
  }

  // Block the host CPU thread until the asynchronous GPU copies / memory maps
  // are complete.
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  // Because we launch a trivial kernel we use a device-side rendezvous to make
  // sure that both devices will execute the kernel together after inputs become
  // ready on both devices. Any real kernel must use device-side barriers.
  static constexpr int32_t kKey = 0;
  const int32_t* key = &kKey;
  ABSL_RETURN_IF_ERROR(Rendezvous<const int32_t*>(
      "MulticastAllReduce", key, 2, absl::Seconds(1), absl::Seconds(5)));

  se::BlockDim block_dims(1);
  se::ThreadDim thread_dims(8);

  ABSL_RETURN_IF_ERROR(kernel.Launch(thread_dims, block_dims, stream,
                                se::DeviceAddress<uint32_t>(src_multimem),
                                dst->device_memory(), src_offset,
                                src.element_count()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  SynchronizationSignals* signals = global_signals->get();
  signals->IncrementFinishedKernels();
  return absl::OkStatus();
}

// FFI handler that launches device kernel that does all-reduce using multicast
// memory access through the symmetric memory handle.
static absl::Status DelayedSymMulticastAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      stream->DoHostCallback([]() { absl::SleepFor(absl::Seconds(1)); }));
  ABSL_RETURN_IF_ERROR(SymMulticastAllReduce(stream, src, dst, collective_params,
                                        collective_memory));
  return absl::OkStatus();
}

// FFI handler that launches device kernel that does all-reduce using multicast
// memory access through the symmetric memory handle.
static absl::Status BlockedSymMulticastAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(SymMulticastAllReduce(stream, src, dst, collective_params,
                                        collective_memory));
  return stream->BlockHostUntilDone();
}

struct ResolvedSymPeerAddresses {
  SymmetricMemory* sym_memory;
  size_t offset;
  se::DeviceAddressBase peer0;
  se::DeviceAddressBase peer1;
};

static absl::StatusOr<ResolvedSymPeerAddresses> ResolveSymPeerAddresses(
    se::DeviceAddressBase src_addr, const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  TF_RET_CHECK(collective_params && collective_memory);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  auto [sym_src, src_offset] =
      collective_memory->FindSymmetricMemory(clique_key, src_addr);
  TF_RET_CHECK(sym_src != nullptr) << "src is not in a symmetric window";

  ABSL_ASSIGN_OR_RETURN(se::DeviceAddressBase peer0, sym_src->peer_addr(RankId(0)));
  ABSL_ASSIGN_OR_RETURN(se::DeviceAddressBase peer1, sym_src->peer_addr(RankId(1)));
  if (peer0.is_null() || peer1.is_null()) {
    return absl::InternalError("Peer address can't be resolved");
  }
  return ResolvedSymPeerAddresses{sym_src, src_offset, peer0, peer1};
}

static absl::Status SymPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_ASSIGN_OR_RETURN(
      ResolvedSymPeerAddresses peers,
      ResolveSymPeerAddresses(src.device_memory(), collective_params,
                              collective_memory));

  // Load custom kernel that does device-initiated collectives.
  ABSL_ASSIGN_OR_RETURN(auto kernel, se::gpu::GpuKernelRegistry::GetGlobalRegistry()
                                    .LoadKernel<Peer2AllReduce>(
                                        collective_params->executor));

  // Block the host CPU thread until the asynchronous GPU copies / memory maps
  // are complete.
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  // Because we launch a trivial kernel we use a device-side rendezvous to make
  // sure that both devices will execute the kernel together after inputs become
  // ready on both devices. Any real kernel must use device-side barriers.
  static constexpr int32_t kKey = 0;
  const int32_t* key = &kKey;
  ABSL_RETURN_IF_ERROR(Rendezvous<const int32_t*>(
      "SymPeerAllReduce", key, 2, absl::Seconds(1), absl::Seconds(5)));

  se::BlockDim block_dims(1);
  se::ThreadDim thread_dims(8);

  ABSL_RETURN_IF_ERROR(kernel.Launch(
      thread_dims, block_dims, stream,
      se::DeviceAddress<uint32_t>(
          peers.peer0.GetByteSlice(peers.offset, sizeof(uint32_t))),
      se::DeviceAddress<uint32_t>(
          peers.peer1.GetByteSlice(peers.offset, sizeof(uint32_t))),
      dst->device_memory(), src.element_count()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  SynchronizationSignals* signals = global_signals->get();
  signals->IncrementFinishedKernels();
  return absl::OkStatus();
}

// FFI handler that launches device kernel that does all-reduce using peer
// memory access through the symmetric memory handle.
static absl::Status DelayedSymPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      stream->DoHostCallback([]() { absl::SleepFor(absl::Seconds(1)); }));
  ABSL_RETURN_IF_ERROR(
      SymPeerAllReduce(stream, src, dst, collective_params, collective_memory));
  return absl::OkStatus();
}

// FFI handler that launches device kernel that does all-reduce using peer
// memory access through the symmetric memory handle.
static absl::Status BlockedSymPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      SymPeerAllReduce(stream, src, dst, collective_params, collective_memory));
  return stream->BlockHostUntilDone();
}

// FFI handler that launches device kernel that does all-reduce using peer
// memory access.
static absl::Status PeerAllReduce(se::Stream* stream, ffi::BufferR0<U32> src,
                                  ffi::Result<ffi::BufferR0<U32>> dst,
                                  const CollectiveParams* collective_params,
                                  const CollectiveMemory* collective_memory) {
  TF_RET_CHECK(collective_params && collective_memory);

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(
          *collective_params, {AllDevices()},
          CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID));

  auto src0 = collective_memory->FindPeerAddress(clique_key, RankId(0),
                                                 src.device_memory());
  auto src1 = collective_memory->FindPeerAddress(clique_key, RankId(1),
                                                 src.device_memory());

  TF_RET_CHECK(src0 && src1);

  // Load custom kernel that does device-initiated collectives.
  ABSL_ASSIGN_OR_RETURN(auto kernel, se::gpu::GpuKernelRegistry::GetGlobalRegistry()
                                    .LoadKernel<Peer2AllReduce>(
                                        collective_params->executor));

  // Block the host CPU thread until the asynchronous GPU copies / memory maps
  // are complete.
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  // Because we launch a trivial kernel we use a device-side rendezvous to make
  // sure that both devices will execute the kernel together after inputs become
  // ready on both devices. Any real kernel must use device-side barriers.
  static constexpr int32_t kKey = 0;
  const int32_t* key = &kKey;
  ABSL_RETURN_IF_ERROR(Rendezvous<const int32_t*>(
      "PeerAllReduce", key, 2, absl::Seconds(1), absl::Seconds(5)));

  se::BlockDim block_dims(1);
  se::ThreadDim thread_dims(8);

  ABSL_RETURN_IF_ERROR(kernel.Launch(thread_dims, block_dims, stream, *src0, *src1,
                                dst->device_memory(), src.element_count()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  SynchronizationSignals* signals = global_signals->get();
  signals->IncrementFinishedKernels();
  return absl::OkStatus();
}

static absl::Status BlockedPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      PeerAllReduce(stream, src, dst, collective_params, collective_memory));
  return stream->BlockHostUntilDone();
}

static absl::Status DelayedPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(
      PeerAllReduce(stream, src, dst, collective_params, collective_memory));
  ABSL_RETURN_IF_ERROR(
      stream->DoHostCallback([]() { absl::SleepFor(absl::Seconds(2)); }));
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kPrepareAllReduce, PrepareAllReduce,
                       ffi::Ffi::BindPrepare()
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliqueRequests>());

XLA_FFI_DEFINE_HANDLER(
    kPreparePublicApiAllReduce, PreparePublicApiAllReduce,
    ffi::Ffi::BindPrepare().Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPublicApiAllReduce, PublicApiAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(
    kPreparePublicApiCommunicatorRank, PreparePublicApiCommunicatorRank,
    ffi::Ffi::BindPrepare().Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kCheckPublicApiCommunicatorRank,
                       CheckPublicApiCommunicatorRank,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Ret<ffi::BufferR0<S32>>()
                           .Ctx<ffi::Extension<ffi::Collectives>>()
                           .Ctx<ffi::Extension<RawCollectives>>());

XLA_FFI_DEFINE_HANDLER(kPreparePublicApiWindow, PreparePublicApiWindow,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPublicApiWindow, PublicApiWindow,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPrepareBadPublicApiWindow, PrepareBadPublicApiWindow,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPublicApiRequestWindowInExecute,
                       PublicApiRequestWindowInExecute,
                       ffi::Ffi::Bind()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPreparePublicApiGetWindowInPrepare,
                       PreparePublicApiGetWindowInPrepare,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPublicApiGetWindowUnregistered,
                       PublicApiGetWindowUnregistered,
                       ffi::Ffi::Bind()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPreparePublicApiWindowNonZeroOffset,
                       PreparePublicApiWindowNonZeroOffset,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR1<U32>>()  // src
                           .Ret<ffi::BufferR1<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

XLA_FFI_DEFINE_HANDLER(kPublicApiGetWindowNonZeroOffset,
                       PublicApiGetWindowNonZeroOffset,
                       ffi::Ffi::Bind()
                           .Arg<ffi::BufferR1<U32>>()  // src
                           .Ret<ffi::BufferR1<U32>>()  // dst
                           .Ctx<ffi::Extension<ffi::Collectives>>());

// Preprocessor fails to parse comma inside macro call, introduce an alias to
// request multiple comm streams for test.
using CommunicationStreams = ffi::CommunicationStream<0, 1>;

XLA_FFI_DEFINE_HANDLER(kAllReduce, AllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Ctx<CommunicationStreams>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliques>());

XLA_FFI_DEFINE_HANDLER(kPrepareMultiGpuBarrier, PrepareMultiGpuBarrier,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliqueRequests>());

XLA_FFI_DEFINE_HANDLER(kExecuteMultiGpuBarrier, ExecuteMultiGpuBarrier,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliques>());

XLA_FFI_DEFINE_HANDLER(kPrepareDeviceAllReduce, PrepareDeviceAllReduce,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliqueRequests>()
                           .Ctx<ffi::CollectiveMemoryRequests>());

XLA_FFI_DEFINE_HANDLER(kDeviceAllReduce, BlockedDeviceAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliques>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kDelayedDeviceAllReduce, DelayedDeviceAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliques>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kPrepareSymMulticastAllReduce,
                       PrepareSymMulticastAllReduce,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliqueRequests>()
                           .Ctx<ffi::CollectiveMemoryRequests>());

XLA_FFI_DEFINE_HANDLER(kSymMulticastAllReduce, BlockedSymMulticastAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kDelayedSymMulticastAllReduce,
                       DelayedSymMulticastAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kPrepareSymPeerAllReduce, PrepareSymPeerAllReduce,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveCliqueRequests>()
                           .Ctx<ffi::CollectiveMemoryRequests>());

XLA_FFI_DEFINE_HANDLER(kSymPeerAllReduce, BlockedSymPeerAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kDelayedSymPeerAllReduce, DelayedSymPeerAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kPreparePeerAllReduce, PreparePeerAllReduce,
                       ffi::Ffi::BindPrepare()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemoryRequests>());

XLA_FFI_DEFINE_HANDLER(kPeerAllReduce, BlockedPeerAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

XLA_FFI_DEFINE_HANDLER(kDelayedPeerAllReduce, DelayedPeerAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>());

// Register handler bundle for the custom all-reduce operation.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kAllReduce,
                         });

// Register handler bundle for the public collectives FFI all-reduce test.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiAllReduce,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_communicator_rank", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiCommunicatorRank,
                             /*initialize=*/nullptr,
                             /*execute=*/kCheckPublicApiCommunicatorRank,
                         });

// Register handler bundle for the public collectives FFI window test.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$public_api_window",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiWindow,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiWindow,
                         });

// Register handler bundle for the negative FFI window test.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_window_bad", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareBadPublicApiWindow,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiWindow,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_request_window_in_execute",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/nullptr,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiRequestWindowInExecute,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_get_window_in_prepare", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiGetWindowInPrepare,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiWindow,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_get_window_unregistered",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiWindow,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiGetWindowUnregistered,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$public_api_get_window_nonzero_offset",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePublicApiWindowNonZeroOffset,
                             /*initialize=*/nullptr,
                             /*execute=*/kPublicApiGetWindowNonZeroOffset,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use multimem addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_blocked_sym_multimem_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareSymMulticastAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kSymMulticastAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use multimem addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_delayed_sym_multimem_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareSymMulticastAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kDelayedSymMulticastAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use peer addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_blocked_sym_peer_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareSymPeerAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kSymPeerAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use peer addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_delayed_sym_peer_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareSymPeerAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kDelayedSymPeerAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use peer addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_blocked_peer_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePeerAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kPeerAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use peer addresses.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_delayed_peer_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPreparePeerAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kDelayedPeerAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use blocked execution.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_blocked_device_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareDeviceAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kDeviceAllReduce,
                         });

// Register handler bundle for the custom all-reduce operation with
// device-initiated collective kernels that use delayed execution.
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_delayed_device_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareDeviceAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kDelayedDeviceAllReduce,
                         });

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test_multi_gpu_barrier",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareMultiGpuBarrier,
                             /*initialize=*/nullptr,
                             /*execute=*/kExecuteMultiGpuBarrier,
                         });

// Per-device state recorded by the command-buffer compatible handler below, so
// tests can tell whether a run re-recorded the custom call or replayed the
// recorded command buffer.
struct CmdBufferSymPeerState {
  absl::Mutex mu;
  std::array<int, kNumReplicas> record_calls ABSL_GUARDED_BY(mu) = {};
};

CmdBufferSymPeerState& GetCmdBufferSymPeerState() {
  static absl::NoDestructor<CmdBufferSymPeerState> state;
  return *state;
}

// Command-buffer compatible variant of SymPeerAllReduce: no host
// synchronization, so it can be captured into a CUDA graph. The peer addresses
// of the symmetric window are resolved on the host when the handler runs, i.e.
// once at record time, and are baked into the recorded kernel launch.
static absl::Status CmdBufferSymPeerAllReduce(
    se::Stream* stream, ffi::BufferR0<U32> src,
    ffi::Result<ffi::BufferR0<U32>> dst,
    const CollectiveParams* collective_params,
    const CollectiveMemory* collective_memory) {
  ABSL_ASSIGN_OR_RETURN(
      ResolvedSymPeerAddresses peers,
      ResolveSymPeerAddresses(src.device_memory(), collective_params,
                              collective_memory));

  {
    CmdBufferSymPeerState& state = GetCmdBufferSymPeerState();
    const int d = stream->parent()->device_ordinal();
    TF_RET_CHECK(d >= 0 && d < kNumReplicas);
    absl::MutexLock lock(state.mu);
    ++state.record_calls[d];
  }

  ABSL_ASSIGN_OR_RETURN(auto kernel, se::gpu::GpuKernelRegistry::GetGlobalRegistry()
                                    .LoadKernel<Peer2AllReduce>(
                                        collective_params->executor));
  se::BlockDim block_dims(1);
  se::ThreadDim thread_dims(8);
  return kernel.Launch(thread_dims, block_dims, stream,
                       se::DeviceAddress<uint32_t>(peers.peer0.GetByteSlice(
                           peers.offset, sizeof(uint32_t))),
                       se::DeviceAddress<uint32_t>(peers.peer1.GetByteSlice(
                           peers.offset, sizeof(uint32_t))),
                       dst->device_memory(), src.element_count());
}

XLA_FFI_DEFINE_HANDLER(kCmdBufferSymPeerAllReduce, CmdBufferSymPeerAllReduce,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR0<U32>>()  // src
                           .Ret<ffi::BufferR0<U32>>()  // dst
                           .Ctx<ffi::CollectiveParams>()
                           .Ctx<ffi::CollectiveMemory>(),
                       {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test_cmd_buffer_sym_peer_all_reduce", "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/kPrepareSymPeerAllReduce,
                             /*initialize=*/nullptr,
                             /*execute=*/kCmdBufferSymPeerAllReduce,
                         });

TEST_P(CollectiveOpsTestFFI, AllReduce) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        ROOT all-reduce = u32[] custom-call(id),
          custom_call_target="__xla_test$$all_reduce",
          api_version=API_VERSION_TYPED_FFI
      }
    )";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_executable_num_communication_streams(2);

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(CollectiveOpsTestFFI, PublicApiAllReduce) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Communicator all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        ROOT all-reduce = u32[] custom-call(id),
          custom_call_target="__xla_test$$public_api_all_reduce",
          api_version=API_VERSION_TYPED_FFI
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // Each replica contributes its replica id, so the all-reduce sum is
  // sum [0, kNumReplicas).
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(CollectiveOpsTestFFI, PublicApiCommunicatorRankWithReversedGroup) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        ROOT rank = s32[] custom-call(),
          custom_call_target="__xla_test$$public_api_communicator_rank",
          api_version=API_VERSION_TYPED_FFI
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));
  ASSERT_EQ(execution_result.results.size(), kNumReplicas);
  for (int32_t replica = 0; replica < kNumReplicas; ++replica) {
    LiteralTestUtil::ExpectR0Equal<int32_t>(kNumReplicas - 1 - replica,
                                            execution_result.results[replica]);
  }
}

TEST_P(CollectiveOpsTestFFI, PublicApiWindow) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }
  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(1)} copy(id)
        ar = u32[]{:S(1)} custom-call(in),
          custom_call_target="__xla_test$$public_api_window",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(ar)
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(CollectiveOpsTestFFI, PublicApiWindowRequiresCommunicatorRequest) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(1)} copy(id)
        ar = u32[]{:S(1)} custom-call(in),
          custom_call_target="__xla_test$$public_api_window_bad",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(ar)
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  absl::StatusOr<ExecutionResult> result_or =
      ExecuteReplicated(std::move(module),
                        /*arguments=*/std::vector<Literal*>(),
                        /*run_hlo_passes=*/false);
  ASSERT_FALSE(result_or.ok());
  EXPECT_EQ(result_or.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(result_or.status().message(),
              ::testing::HasSubstr("request_communicator"));
}

TEST_P(CollectiveOpsTestFFI, PublicApiRequestWindowRequiresPrepareStage) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(1)} copy(id)
        ar = u32[]{:S(1)} custom-call(in),
          custom_call_target="__xla_test$$public_api_request_window_in_execute",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(ar)
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  absl::StatusOr<ExecutionResult> result_or =
      ExecuteReplicated(std::move(module),
                        /*arguments=*/std::vector<Literal*>(),
                        /*run_hlo_passes=*/false);
  ASSERT_FALSE(result_or.ok());
  EXPECT_EQ(result_or.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(result_or.status().message(),
              ::testing::HasSubstr("prepare stage"));
}

TEST_P(CollectiveOpsTestFFI, PublicApiGetWindowFailsInPrepareStage) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(1)} copy(id)
        ar = u32[]{:S(1)} custom-call(in),
          custom_call_target="__xla_test$$public_api_get_window_in_prepare",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(ar)
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  absl::StatusOr<ExecutionResult> result_or =
      ExecuteReplicated(std::move(module),
                        /*arguments=*/std::vector<Literal*>(),
                        /*run_hlo_passes=*/false);
  ASSERT_FALSE(result_or.ok());
  EXPECT_EQ(result_or.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_THAT(result_or.status().message(),
              ::testing::HasSubstr("collective memory is acquired"));
}

TEST_P(CollectiveOpsTestFFI, PublicApiGetWindowUnregisteredBufferIsNotFound) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }
  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(1)} copy(id)
        ROOT ar = u32[] custom-call(in),
          custom_call_target="__xla_test$$public_api_get_window_unregistered",
          api_version=API_VERSION_TYPED_FFI
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  absl::StatusOr<ExecutionResult> result_or =
      ExecuteReplicated(std::move(module),
                        /*arguments=*/std::vector<Literal*>(),
                        /*run_hlo_passes=*/false);
  ASSERT_FALSE(result_or.ok());
  EXPECT_EQ(result_or.status().code(), absl::StatusCode::kNotFound);
  EXPECT_THAT(result_or.status().message(),
              ::testing::HasSubstr("No symmetric memory registered"));
}

TEST_P(CollectiveOpsTestFFI, PublicApiGetWindowReturnsNonZeroOffset) {
  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Window peer all-reduce is not implemented for this "
                    "platform";
  }
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }
  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"hlo(
      HloModule m, replica_count=2
      ENTRY test_computation {
        id = u32[] replica-id()
        bcast = u32[4]{0} broadcast(id), dimensions={}
        in = u32[4]{0:S(1)} copy(bcast)
        ar = u32[4]{0:S(1)} custom-call(in),
          custom_call_target="__xla_test$$public_api_get_window_nonzero_offset",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[4]{0} copy(ar)
      }
    )hlo";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
}

// Parameterized over the kernel variant ("blocked" or "delayed") and over
// whether symmetric windows are cached on communicators.
class AllReduceTest : public CollectiveOpsTestFFIBase,
                      public ::testing::WithParamInterface<
                          std::tuple<absl::string_view, bool>> {
 public:
  AllReduceTest() : CollectiveOpsTestFFIBase(std::get<1>(GetParam())) {}

 protected:
  static absl::string_view Variant() { return std::get<0>(GetParam()); }
};

TEST_P(AllReduceTest, DeviceAllReduce) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  std::string hlo_string = absl::Substitute(R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(7)} copy(id)
        all-reduce = u32[]{:S(7)} custom-call(in),
          custom_call_target="__xla_test_$0_device_all_reduce",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(all-reduce)
      }
    )",
                                            Variant());

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(AllReduceTest, PeerAllReduce) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "Test requires Hopper+ since on a previous platforms there "
                    "are no guarantees that GPUs have direct peer access";
  }

  std::string hlo_string = absl::Substitute(R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        ROOT all-reduce = u32[] custom-call(id),
          custom_call_target="__xla_test_$0_peer_all_reduce",
          api_version=API_VERSION_TYPED_FFI
      }
    )",
                                            Variant());

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(AllReduceTest, SymMulticastAllReduce) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "Test requires Hopper+";
  }

  std::string hlo_string = absl::Substitute(R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        c0 = u32[] constant(1)
        in = u32[]{:S(7)} copy(c0)
        all-reduce = u32[] custom-call(in),
          custom_call_target="__xla_test_$0_sym_multimem_all_reduce",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(all-reduce)
      }
    )",
                                            Variant());

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  const uint32_t expected = 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(AllReduceTest, SymPeerAllReduce) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "Test requires Hopper+ since on a previous platforms there "
                    "are no guarantees that GPUs have direct peer access";
  }

  std::string hlo_string = absl::Substitute(R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(7)} copy(id)
        all-reduce = u32[] custom-call(in),
          custom_call_target="__xla_test_$0_sym_peer_all_reduce",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(all-reduce)
      }
    )",
                                            Variant());

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/false));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllReduceTests, AllReduceTest,
    Combine(Values("blocked", "delayed"), Bool()),
    [](const ::testing::TestParamInfo<AllReduceTest::ParamType>& info) {
      return absl::StrCat(std::get<0>(info.param), "_",
                          WindowCacheModeName(std::get<1>(info.param)));
    });

// Same as DeviceAllReduce, but uses frontend_attributes to specify memory
// spaces instead of hardcoded S(7).
TEST_P(CollectiveOpsTestFFI, DeviceAllReduceWithFrontendAttributes) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        all-reduce = u32[] custom-call(id),
          custom_call_target="__xla_test_blocked_device_all_reduce",
          api_version=API_VERSION_TYPED_FFI,
          frontend_attributes={
            operands_memory_spaces="{0:7}",
            results_memory_spaces="{0:7}"
          }
        ROOT out = u32[] copy(all-reduce)
      }
    )";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/true));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_P(CollectiveOpsTestFFI, MultiGpuBarrier) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "NCCL symmetric memory requires Hopper+";
  }

  constexpr absl::string_view hlo_string = R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        barrier = u32[] custom-call(id),
          custom_call_target="__xla_test_multi_gpu_barrier",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(barrier)
      }
    )";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module),
                                         /*arguments=*/std::vector<Literal*>(),
                                         /*run_hlo_passes=*/true));
  SynchronizationSignals* signals = global_signals->get();
  signals->finished_kernels_counter.Wait();

  absl::Span<const Literal> results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(i, results[i]);
  }
}

// Checks that a recorded command buffer is re-recorded after the GPU clique is
// destroyed and the symmetric window it captured is re-created over the same
// buffers.
using StaleSymmetricWindowTest = CollectiveOpsTestFFI;

TEST_P(StaleSymmetricWindowTest, CommandBufferRerecordsAfterCliqueDestroyed) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }
  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "Test requires Hopper+ since on a previous platforms there "
                    "are no guarantees that GPUs have direct peer access";
  }

  constexpr absl::string_view kHloString = R"(
      HloModule m, replica_count=2

      ENTRY test_computation {
        id = u32[] replica-id()
        in = u32[]{:S(7)} copy(id)
        all-reduce = u32[] custom-call(in),
          custom_call_target="__xla_test_cmd_buffer_sym_peer_all_reduce",
          api_version=API_VERSION_TYPED_FFI
        ROOT out = u32[] copy(all-reduce)
      }
    )";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloString, kNumReplicas));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUSTOM_CALL);
  debug_options.set_xla_gpu_graph_min_graph_size(1);

  CmdBufferSymPeerState& state = GetCmdBufferSymPeerState();
  auto record_calls = [&] {
    absl::MutexLock lock(state.mu);
    return state.record_calls;
  };
  const std::vector<std::vector<Literal*>> no_args(kNumReplicas);
  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;

  // The first runs may execute the custom call op-by-op (command buffer warm
  // up) and then record it. Their results are not checked: there is no
  // cross-device synchronization inside the graph, so a rank may read the
  // peer's `in` before the peer has written it for the first time. Keep
  // running until a run replays the recorded command buffer, i.e. does not
  // invoke the handler again.
  ASSERT_OK_AND_ASSIGN(ExecutionResult first,
                       ExecuteReplicated(std::move(module), no_args,
                                         /*run_hlo_passes=*/false));
  std::array<int, kNumReplicas> calls_after_record = record_calls();
  for (int d = 0; d < kNumReplicas; ++d) {
    ASSERT_GE(calls_after_record[d], 1)
        << "custom call never ran on device " << d;
  }
  constexpr int kMaxWarmupRuns = 4;
  bool replayed = false;
  std::vector<Literal> replay;
  for (int run = 0; run < kMaxWarmupRuns && !replayed; ++run) {
    ASSERT_OK_AND_ASSIGN(replay,
                         ExecuteReplicated(first.executable.get(), no_args,
                                           /*run_hlo_passes=*/false));
    std::array<int, kNumReplicas> calls = record_calls();
    replayed = calls == calls_after_record;
    calls_after_record = calls;
  }
  ASSERT_TRUE(replayed)
      << "custom call was never replayed from a recorded command buffer";
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, replay[i]);
  }

  // Destroy all acquired cliques, which destroys the symmetric windows tied to
  // them. The next run acquires a new clique and creates new windows over the
  // same buffers.
  internal::DestroyAcquiredCliques();

  // Same executable, same buffer addresses, new window: the command buffer
  // must warm up, re-record with the new window, and then replay from the
  // recorded command buffer.
  const std::array<int, kNumReplicas> calls_before_destroy = calls_after_record;
  replayed = false;
  for (int run = 0; run < kMaxWarmupRuns && !replayed; ++run) {
    ASSERT_OK_AND_ASSIGN(replay,
                         ExecuteReplicated(first.executable.get(), no_args,
                                           /*run_hlo_passes=*/false));
    std::array<int, kNumReplicas> calls = record_calls();
    replayed = calls == calls_after_record;
    calls_after_record = calls;
  }
  ASSERT_TRUE(replayed)
      << "custom call was never replayed from a recorded command buffer after "
         "clique destruction";
  for (int d = 0; d < kNumReplicas; ++d) {
    EXPECT_GT(calls_after_record[d], calls_before_destroy[d])
        << "device " << d
        << ": command buffer was not re-recorded after clique destruction";
  }
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, replay[i]);
  }

  // Subsequent runs must replay the newly recorded command buffer without
  // invoking the handler again.
  ASSERT_OK_AND_ASSIGN(replay,
                       ExecuteReplicated(first.executable.get(), no_args,
                                         /*run_hlo_passes=*/false));
  for (int d = 0; d < kNumReplicas; ++d) {
    EXPECT_EQ(record_calls()[d], calls_after_record[d])
        << "device " << d
        << ": command buffer was unexpectedly re-recorded on subsequent replay";
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, replay[d]);
  }
}

INSTANTIATE_TEST_SUITE_P(WindowCacheModes, StaleSymmetricWindowTest, Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return WindowCacheModeName(info.param);
                         });

}  // namespace xla::gpu
