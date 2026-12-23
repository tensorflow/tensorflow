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

#include "xla/stream_executor/cuda/command_buffer_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_kernel.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/typed_kernel_factory.h"

namespace stream_executor::cuda {
namespace {

using ::testing::Each;
using ::testing::Pair;

class CommandBufferKernelsTest : public ::testing::Test {
 protected:
  static constexpr size_t kLen = 4;
  // Buffer indices for a 2-node add pipeline: c = a + b; e = c + d.
  enum { kA = 0, kB = 1, kC = 2, kD = 3, kE = 4 };
  using BufferSet = std::array<DeviceAddress<int32_t>, 5>;
  using OutputVec = std::array<int32_t, kLen>;
  using AddKernel = TypedKernel<DeviceAddress<int32_t>, DeviceAddress<int32_t>,
                                DeviceAddress<int32_t>>;
  using PatcherKernelFactory =
      TypedKernelFactory<DeviceAddress<ParamMetadata>, uint32_t,
                         DeviceAddress<uint64_t>>;
  using PatcherKernel = TypedKernel<DeviceAddress<ParamMetadata>, uint32_t,
                                    DeviceAddress<uint64_t>>;

  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithId(kCudaPlatformId));
    ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                         platform->ExecutorForDevice(0));
    executor_ = static_cast<gpu::CudaExecutor*>(executor);
    if (executor_->GetDeviceDescription().driver_version() <
        SemanticVersion{12, 4, 0}) {
      GTEST_SKIP() << "Device-updatable graph nodes require CUDA 12.4+";
    }
    ASSERT_OK_AND_ASSIGN(stream_, executor->CreateStream());
    cu_stream_ =
        absl::bit_cast<CUstream>(stream_->platform_specific_handle().stream);

    ASSERT_OK_AND_ASSIGN(add_kernel_, gpu::LoadAddI32TestKernel(executor_));
    add_func_ =
        static_cast<const gpu::CudaKernel*>(&*add_kernel_)->gpu_function();
    ASSERT_OK_AND_ASSIGN(KernelLoaderSpec patcher_spec,
                         GetUpdateNodeParamsKernelLoaderSpec());
    ASSERT_OK_AND_ASSIGN(patcher_kernel_,
                         PatcherKernelFactory::Create(executor_, patcher_spec));
  }

  void TearDown() override {
    if (executor_ == nullptr) {
      return;
    }
    if (stream_ != nullptr) {
      (void)stream_->BlockHostUntilDone();
    }
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    if (graph_exec_ != nullptr) {
      cuGraphExecDestroy(graph_exec_);
    }
    if (graph_ != nullptr) {
      cuGraphDestroy(graph_);
    }
    for (DeviceAddressBase& buf : owned_buffers_) {
      executor_->Deallocate(&buf);
    }
  }

  absl::StatusOr<BufferSet> AllocateBuffers(std::array<int32_t, 5> init) {
    BufferSet bufs;
    for (size_t i = 0; i < bufs.size(); ++i) {
      OutputVec host;
      host.fill(init[i]);
      ABSL_ASSIGN_OR_RETURN(bufs[i], Upload(host));
    }
    return bufs;
  }

  absl::Status CreateAddPipelineGraph(const BufferSet& init) {
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    ABSL_RETURN_IF_ERROR(ToStatus(cuGraphCreate(&graph_, /*flags=*/0)));
    CUgraphNode node0 = nullptr;
    ABSL_ASSIGN_OR_RETURN(
        dev_nodes_[0],
        AddUpdatableNode(init[kA], init[kB], init[kC], nullptr, &node0));
    ABSL_ASSIGN_OR_RETURN(dev_nodes_[1],
                     AddUpdatableNode(init[kC], init[kD], init[kE], node0));
    ABSL_RETURN_IF_ERROR(
        ToStatus(cuGraphInstantiate(&graph_exec_, graph_, /*flags=*/0)));
    return ToStatus(cuGraphUpload(graph_exec_, cu_stream_));
  }

  absl::StatusOr<std::pair<OutputVec, OutputVec>> LaunchAndReadOutputs(
      const BufferSet& bufs) {
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    ABSL_RETURN_IF_ERROR(ToStatus(cuGraphLaunch(graph_exec_, cu_stream_)));
    ABSL_ASSIGN_OR_RETURN(OutputVec c, ReadBuffer(bufs[kC]));
    ABSL_ASSIGN_OR_RETURN(OutputVec e, ReadBuffer(bufs[kE]));
    return std::make_pair(c, e);
  }

  absl::Status PatchPipeline(const BufferSet& target) {
    std::array<ParamMetadata, 6> metas;
    for (uint32_t p = 0; p < 3; ++p) {
      ABSL_ASSIGN_OR_RETURN(size_t off,
                       executor_->GetKernelParamOffset(add_func_, p));
      metas[p] = {absl::bit_cast<uint64_t>(dev_nodes_[0]), 0,
                  static_cast<uint32_t>(off), p};
      metas[p + 3] = {absl::bit_cast<uint64_t>(dev_nodes_[1]), 0,
                      static_cast<uint32_t>(off), p + 2};
    }
    std::array<uint64_t, 5> bases;
    for (size_t i = 0; i < bases.size(); ++i) {
      bases[i] = absl::bit_cast<uint64_t>(target[i].opaque());
    }
    ABSL_ASSIGN_OR_RETURN(auto dev_metas, Upload(metas));
    ABSL_ASSIGN_OR_RETURN(auto dev_bases, Upload(bases));
    return patcher_kernel_.Launch(
        ThreadDim(32), BlockDim(1), stream_.get(), dev_metas,
        static_cast<uint32_t>(metas.size()), dev_bases);
  }

 private:
  template <typename T, size_t N>
  absl::StatusOr<DeviceAddress<T>> Upload(const std::array<T, N>& host) {
    DeviceAddressBase buf = executor_->Allocate(sizeof(host), 0);
    owned_buffers_.push_back(buf);
    ABSL_RETURN_IF_ERROR(
        executor_->SynchronousMemcpyH2D(host.data(), sizeof(host), &buf));
    return DeviceAddress<T>(buf);
  }

  absl::StatusOr<OutputVec> ReadBuffer(DeviceAddressBase buf) {
    OutputVec host{};
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(host.data(), buf, sizeof(host)));
    ABSL_RETURN_IF_ERROR(stream_->BlockHostUntilDone());
    return host;
  }

  absl::StatusOr<CUgraphDeviceNode> AddUpdatableNode(
      DeviceAddressBase lhs, DeviceAddressBase rhs, DeviceAddressBase out,
      CUgraphNode dep = nullptr, CUgraphNode* out_node = nullptr) {
    void* ptrs[] = {lhs.opaque(), rhs.opaque(), out.opaque()};
    void* params[] = {&ptrs[0], &ptrs[1], &ptrs[2]};
    CUDA_KERNEL_NODE_PARAMS node_params{};
    node_params.func = add_func_;
    node_params.gridDimX = node_params.gridDimY = node_params.gridDimZ = 1;
    node_params.blockDimX = kLen;
    node_params.blockDimY = node_params.blockDimZ = 1;
    node_params.kernelParams = params;
    CUgraphNode node = nullptr;
    ABSL_RETURN_IF_ERROR(ToStatus(cuGraphAddKernelNode(
        &node, graph_, dep ? &dep : nullptr, dep ? 1 : 0, &node_params)));
    if (out_node != nullptr) {
      *out_node = node;
    }

    CUkernelNodeAttrValue attr{};
    attr.deviceUpdatableKernelNode.deviceUpdatable = 1;
    ABSL_RETURN_IF_ERROR(ToStatus(cuGraphKernelNodeSetAttribute(
        node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr)));
    ABSL_RETURN_IF_ERROR(ToStatus(cuGraphKernelNodeGetAttribute(
        node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr)));
    return attr.deviceUpdatableKernelNode.devNode;
  }

  gpu::CudaExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  CUstream cu_stream_ = nullptr;
  AddKernel add_kernel_;
  CUfunction add_func_ = nullptr;
  PatcherKernel patcher_kernel_;
  CUgraph graph_ = nullptr;
  CUgraphExec graph_exec_ = nullptr;
  std::array<CUgraphDeviceNode, 2> dev_nodes_{};
  std::vector<DeviceAddressBase> owned_buffers_;
};

TEST_F(CommandBufferKernelsTest, UpdateNodeParamsPatchesMultiNodeGraph) {
  // Setup: two buffer sets for `c = a + b; e = c + d`, graph bound to `set1`.
  ASSERT_OK_AND_ASSIGN(BufferSet set1, AllocateBuffers({10, 20, 0, 5, 0}));
  ASSERT_OK_AND_ASSIGN(BufferSet set2, AllocateBuffers({100, 200, 0, 50, 0}));
  ASSERT_OK(CreateAddPipelineGraph(set1));

  // Run: launch on `set1`, relaunch unpatched, patch to `set2`, relaunch.
  ASSERT_OK_AND_ASSIGN(auto set1_initial, LaunchAndReadOutputs(set1));
  ASSERT_OK_AND_ASSIGN(auto set2_before_patch, LaunchAndReadOutputs(set2));
  ASSERT_OK(PatchPipeline(set2));
  ASSERT_OK_AND_ASSIGN(auto set2_after_patch, LaunchAndReadOutputs(set2));

  // Assert results.
  EXPECT_THAT(set1_initial, Pair(Each(30), Each(35)));
  EXPECT_THAT(set2_before_patch, Pair(Each(0), Each(0)));
  EXPECT_THAT(set2_after_patch, Pair(Each(300), Each(350)));
}

}  // namespace
}  // namespace stream_executor::cuda
