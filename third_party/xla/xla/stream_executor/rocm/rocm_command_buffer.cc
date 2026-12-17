/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/stream_executor/rocm/rocm_command_buffer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "rocm/include/hip/driver_types.h"
#include "rocm/include/hip/hip_runtime.h"
#include "rocm/rocm_config.h"
#include "xla/stream_executor/bit_pattern.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/gpu_command_buffer.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_kernel.h"
#include "xla/stream_executor/rocm/rocm_status.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/casts.h"

namespace stream_executor::gpu {
namespace {
absl::StatusOr<hipGraph_t> CreateGraph() {
  VLOG(2) << "Create new HIP graph";
  hipGraph_t graph;
  ABSL_RETURN_IF_ERROR(ToStatus(hipGraphCreate(&graph, /*flags=*/0),
                           "Failed to create HIP graph"));
  VLOG(2) << "Created HIP graph " << graph;
  return graph;
}

hipDeviceptr_t AsDevicePtr(const DeviceAddressBase& mem) {
  return absl::bit_cast<hipDeviceptr_t>(mem.opaque());
}

using GraphNodeHandle = GpuCommandBuffer::GraphNodeHandle;

// Converts a platform independent GraphNodeHandle into a HIP specific
// hipGraphNode_t.
hipGraphNode_t ToHipGraphHandle(GpuCommandBuffer::GraphNodeHandle handle) {
  return absl::bit_cast<hipGraphNode_t>(handle);
}

// Converts a list of platform independent GraphNodeHandles into a list of
// HIP specific hipGraphNode_t.
std::vector<hipGraphNode_t> ToHipGraphHandles(
    absl::Span<const GraphNodeHandle> opaque_handles) {
  std::vector<hipGraphNode_t> handles;
  handles.reserve(opaque_handles.size());
  for (const GraphNodeHandle opaque_handle : opaque_handles) {
    handles.push_back(ToHipGraphHandle(opaque_handle));
  }
  return handles;
}

// Converts a HIP specific hipGraphNode_t into a platform independent
// GraphNodeHandle. This function will be removed once all Node factory
// functions have been migrated into the subclasses.
GraphNodeHandle FromHipGraphHandle(hipGraphNode_t handle) {
  return absl::bit_cast<GpuCommandBuffer::GraphNodeHandle>(handle);
}

// Sets the cluster dimensions launch attribute on a kernel node.
absl::Status SetKernelNodeClusterDims(
    hipGraphNode_t node, const std::optional<ClusterDim>& cluster_dims) {
  if (!cluster_dims.has_value()) {
    return absl::OkStatus();
  }
  // The ROCm 7.2 headers don't define hipLaunchAttributeClusterDimension, and
  // ROCm 7.13 defines it but rejects it on graph kernel nodes.
#if TF_ROCM_VERSION >= 71400
  hipKernelNodeAttrValue value{};
  value.clusterDim.x = static_cast<unsigned int>(cluster_dims->x);
  value.clusterDim.y = static_cast<unsigned int>(cluster_dims->y);
  value.clusterDim.z = static_cast<unsigned int>(cluster_dims->z);
  return ToStatus(hipGraphKernelNodeSetAttribute(
                      node, hipLaunchAttributeClusterDimension, &value),
                  "Failed to set kernel node cluster dimensions");
#else
  return absl::UnimplementedError(
      "HIP graph kernel nodes with cluster dimensions require ROCm 7.14 or "
      "newer");
#endif
}
}  // namespace

absl::StatusOr<std::unique_ptr<RocmCommandBuffer>> RocmCommandBuffer::Create(
    Mode mode, StreamExecutor* executor) {
  ABSL_ASSIGN_OR_RETURN(hipGraph_t graph, CreateGraph());
  return std::unique_ptr<RocmCommandBuffer>(
      new RocmCommandBuffer(mode, executor, graph, /*is_owned_graph=*/true));
}

absl::StatusOr<GpuCommandBuffer::GraphConditionalNodeHandle>
RocmCommandBuffer::CreateConditionalNode(
    absl::Span<const GraphNodeHandle> dependencies,
    GraphConditionalHandle conditional, ConditionType type) {
  return absl::UnimplementedError("Conditionals are not supported on ROCM.");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateSetCaseConditionNode(
    absl::Span<const GraphConditionalHandle> conditionals,
    DeviceAddress<uint8_t> index, bool index_is_bool, int32_t batch_offset,
    bool enable_conditional_default,
    absl::Span<const GraphNodeHandle> dependencies) {
  return absl::UnimplementedError("Conditionals are not supported on ROCM.");
}

absl::Status RocmCommandBuffer::UpdateSetCaseConditionNode(
    GraphNodeHandle handle,
    absl::Span<const GraphConditionalHandle> conditionals,
    DeviceAddress<uint8_t> index, bool index_is_bool, int32_t batch_offset,
    bool enable_conditional_default) {
  return absl::UnimplementedError("Conditionals are not supported on ROCM.");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateSetWhileConditionNode(
    GraphConditionalHandle conditional, DeviceAddress<bool> predicate,
    absl::Span<const GraphNodeHandle> dependencies) {
  return absl::UnimplementedError("Conditionals are not supported on ROCM.");
}

absl::Status RocmCommandBuffer::UpdateSetWhileConditionNode(
    GraphNodeHandle handle, GraphConditionalHandle conditional,
    DeviceAddress<bool> predicate) {
  return absl::UnimplementedError("Conditionals are not supported on ROCM.");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateMemsetNode(
    absl::Span<const GraphNodeHandle> dependencies,
    DeviceAddressBase destination, BitPattern bit_pattern,
    size_t num_elements) {
  VLOG(2) << "Add memset node to a graph " << graph_
          << "; dst: " << destination.opaque()
          << "; bit_pattern: " << bit_pattern.ToString()
          << "; num_elements: " << num_elements
          << "; deps: " << dependencies.size();

  hipMemsetParams params{};
  params.dst = AsDevicePtr(destination);
  params.elementSize = bit_pattern.GetElementSize();
  params.height = 1;
  params.pitch = 0;  // unused if height is 1
  params.value = bit_pattern.GetPatternBroadcastedToUint32();
  params.width = num_elements;

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphAddMemsetNode(&node_handle, graph_, deps.data(),
                                     deps.size(), &params),
               "Failed to add memset node to a HIP graph"));
  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::UpdateMemsetNode(GraphNodeHandle node_handle,
                                                 DeviceAddressBase destination,
                                                 BitPattern bit_pattern,
                                                 size_t num_elements) {
  VLOG(2) << "Set memset node params " << node_handle << " in graph executable "
          << exec_ << "; dst: " << destination.opaque()
          << "; bit_pattern: " << bit_pattern.ToString()
          << "; num_elements: " << num_elements;

  hipMemsetParams params{};
  params.dst = AsDevicePtr(destination);
  params.elementSize = bit_pattern.GetElementSize();
  params.height = 1;
  params.pitch = 0;  // unused if height is 1
  params.value = bit_pattern.GetPatternBroadcastedToUint32();
  params.width = num_elements;

  return ToStatus(hipGraphExecMemsetNodeSetParams(
                      exec_, ToHipGraphHandle(node_handle), &params),
                  "Failed to set memset node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateMemcpyD2DNode(
    absl::Span<const GraphNodeHandle> dependencies,
    DeviceAddressBase destination, DeviceAddressBase source, uint64_t size) {
  VLOG(2) << "Add memcpy d2d node to a graph " << graph_
          << "; dst: " << destination.opaque() << "; src: " << source.opaque()
          << "; size: " << size << "; deps: " << dependencies.size();

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(
      hipGraphAddMemcpyNode1D(&node_handle, graph_, deps.data(), deps.size(),
                              AsDevicePtr(destination), AsDevicePtr(source),
                              size, hipMemcpyDeviceToDevice),
      "Failed to add memcpy d2d node to a HIP graph"));
  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::UpdateMemcpyD2DNode(
    GraphNodeHandle node_handle, DeviceAddressBase destination,
    DeviceAddressBase source, uint64_t size) {
  VLOG(2) << "Set memcpy d2d node params " << node_handle
          << " in graph executable " << exec_
          << "; dst: " << destination.opaque() << "; src: " << source.opaque()
          << "; size: " << size;

  return ToStatus(
      hipGraphExecMemcpyNodeSetParams1D(
          exec_, ToHipGraphHandle(node_handle), AsDevicePtr(destination),
          AsDevicePtr(source), size, hipMemcpyDeviceToDevice),
      "Failed to set memcpy d2d node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateMemcpyD2HNode(
    absl::Span<const GraphNodeHandle> dependencies, void* destination,
    DeviceAddressBase source, uint64_t size) {
  VLOG(2) << "Add memcpy d2h node to a graph " << graph_
          << "; dst: " << destination << "; src: " << source.opaque()
          << "; size: " << size << "; deps: " << dependencies.size();

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(
      hipGraphAddMemcpyNode1D(&node_handle, graph_, deps.data(), deps.size(),
                              destination, AsDevicePtr(source), size,
                              hipMemcpyDeviceToHost),
      "Failed to add memcpy d2h node to a HIP graph"));
  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::UpdateMemcpyD2HNode(GraphNodeHandle node_handle,
                                                    void* destination,
                                                    DeviceAddressBase source,
                                                    uint64_t size) {
  VLOG(2) << "Set memcpy d2h node params " << node_handle
          << " in graph executable " << exec_ << "; dst: " << destination
          << "; src: " << source.opaque() << "; size: " << size;

  return ToStatus(hipGraphExecMemcpyNodeSetParams1D(
                      exec_, ToHipGraphHandle(node_handle), destination,
                      AsDevicePtr(source), size, hipMemcpyDeviceToHost),
                  "Failed to set memcpy d2h node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateMemcpyH2DNode(
    absl::Span<const GraphNodeHandle> dependencies,
    DeviceAddressBase destination, const void* source, uint64_t size) {
  VLOG(2) << "Add memcpy h2d node to a graph " << graph_
          << "; dst: " << destination.opaque() << "; src: " << source
          << "; size: " << size << "; deps: " << dependencies.size();

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphAddMemcpyNode1D(&node_handle, graph_, deps.data(),
                                       deps.size(), AsDevicePtr(destination),
                                       source, size, hipMemcpyHostToDevice),
               "Failed to add memcpy h2d node to a HIP graph"));
  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::UpdateMemcpyH2DNode(
    GraphNodeHandle node_handle, DeviceAddressBase destination,
    const void* source, uint64_t size) {
  VLOG(2) << "Set memcpy h2d node params " << node_handle
          << " in graph executable " << exec_
          << "; dst: " << destination.opaque() << "; src: " << source
          << "; size: " << size;

  return ToStatus(
      hipGraphExecMemcpyNodeSetParams1D(exec_, ToHipGraphHandle(node_handle),
                                        AsDevicePtr(destination), source, size,
                                        hipMemcpyHostToDevice),
      "Failed to set memcpy h2d node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateClonedChildNode(
    absl::Span<const GraphNodeHandle> dependencies,
    const CommandBuffer& nested) {
  auto& child_command_buffer =
      absl::down_cast<RocmCommandBuffer&>(const_cast<CommandBuffer&>(nested));
  CHECK(child_command_buffer.parent_ == nullptr)
      << "Nested command buffer's parent is not null";
  child_command_buffer.parent_ = this;
  hipGraph_t child_graph = child_command_buffer.graph_;
  VLOG(2) << "Create a new node by cloning the child graph " << child_graph
          << " and add it to " << graph_ << "; deps: " << dependencies.size();

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(
      hipGraphAddChildGraphNode(&node_handle, graph_, deps.data(), deps.size(),
                                child_graph),
      "Failed to create a child graph node and add it to a HIP graph"));
  return FromHipGraphHandle(node_handle);
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateMovedChildNode(
    absl::Span<const GraphNodeHandle> dependencies, CommandBuffer* nested) {
  return absl::UnimplementedError("Moved child nodes are not supported");
}

absl::Status RocmCommandBuffer::UpdateClonedChildNode(
    GraphNodeHandle node_handle, const CommandBuffer& nested) {
  hipGraph_t child_graph =
      absl::down_cast<const RocmCommandBuffer&>(nested).graph_;

  VLOG(2) << "Set child node params " << node_handle << " in graph executable "
          << exec_ << "to params contained in " << child_graph;

  return ToStatus(hipGraphExecChildGraphNodeSetParams(
                      exec_, ToHipGraphHandle(node_handle), child_graph),
                  "Failed to set HIP graph child node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateKernelNode(
    absl::Span<const GraphNodeHandle> dependencies, StreamPriority priority,
    const ThreadDim& threads, const BlockDim& blocks,
    const std::optional<ClusterDim>& cluster_dims, const Kernel& kernel,
    const KernelArgsPackedArrayBase& args) {
  std::unique_ptr<KernelArgsPackedArrayBase> repacked;
  const KernelArgsPackedArrayBase* packed_args = &args;
  if (kernel.args_packing()) {
    ABSL_ASSIGN_OR_RETURN(repacked, kernel.args_packing()(kernel, args));
    packed_args = repacked.get();
  }

  return CreateKernelNode(
      dependencies, priority, threads, blocks, cluster_dims,
      NativeKernel{static_cast<const RocmKernel&>(kernel).gpu_function(),
                   std::string(kernel.name()), kernel.use_pdl()},
      *packed_args);
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateKernelNode(
    absl::Span<const GraphNodeHandle> dependencies, StreamPriority priority,
    const ThreadDim& threads, const BlockDim& blocks,
    const std::optional<ClusterDim>& cluster_dims, const NativeKernel& kernel,
    const KernelArgsPackedArrayBase& args) {
  const uint64_t shared_mem_bytes = args.number_of_shared_bytes();

  VLOG(2) << "Add kernel node to a graph " << graph_
          << "; kernel: " << kernel.name() << "; gdx: " << blocks.x
          << " gdy: " << blocks.y << " gdz: " << blocks.z
          << " bdx: " << threads.x << " bdy: " << threads.y
          << " bdz: " << threads.z << "; shmem: " << shared_mem_bytes
          << "; deps: " << dependencies.size();

  hipKernelNodeParams params{};
  hipFunction_t function = static_cast<hipFunction_t>(kernel.device_fn);
  params.func = function;
  params.gridDim.x = blocks.x;
  params.gridDim.y = blocks.y;
  params.gridDim.z = blocks.z;
  params.blockDim.x = threads.x;
  params.blockDim.y = threads.y;
  params.blockDim.z = threads.z;
  params.sharedMemBytes = shared_mem_bytes;
  // HIP driver API requires void** for kernelParams even though it does not
  // mutate the argument pointers.
  // NOLINTNEXTLINE
  params.kernelParams = const_cast<void**>(args.argument_addresses().data());
  params.extra = nullptr;

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphAddKernelNode(&node_handle, graph_, deps.data(),
                                     deps.size(), &params),
               "Failed to add kernel node to a HIP graph"));
  ABSL_RETURN_IF_ERROR(SetKernelNodeClusterDims(node_handle, cluster_dims));

  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::UpdateKernelNode(
    GraphNodeHandle node_handle, const ThreadDim& threads,
    const BlockDim& blocks, const std::optional<ClusterDim>& cluster_dims,
    const Kernel& kernel, const KernelArgsPackedArrayBase& args) {
  std::unique_ptr<KernelArgsPackedArrayBase> repacked;
  const KernelArgsPackedArrayBase* packed_args = &args;
  if (kernel.args_packing()) {
    ABSL_ASSIGN_OR_RETURN(repacked, kernel.args_packing()(kernel, args));
    packed_args = repacked.get();
  }

  return UpdateKernelNode(
      node_handle, threads, blocks, cluster_dims,
      NativeKernel{static_cast<const RocmKernel&>(kernel).gpu_function(),
                   std::string(kernel.name()), kernel.use_pdl()},
      *packed_args);
}

absl::Status RocmCommandBuffer::UpdateKernelNode(
    GraphNodeHandle node_handle, const ThreadDim& threads,
    const BlockDim& blocks, const std::optional<ClusterDim>& cluster_dims,
    const NativeKernel& kernel, const KernelArgsPackedArrayBase& args) {
  const uint64_t shared_mem_bytes = args.number_of_shared_bytes();

  VLOG(2) << "Set kernel node params " << node_handle << " in graph executable "
          << exec_ << "; kernel: " << kernel.name() << "; gdx: " << blocks.x
          << " gdy: " << blocks.y << " gdz: " << blocks.z
          << " bdx: " << threads.x << " bdy: " << threads.y
          << " bdz: " << threads.z << "; shmem: " << shared_mem_bytes;

  hipKernelNodeParams params{};
  hipFunction_t function = static_cast<hipFunction_t>(kernel.device_fn);
  params.func = function;
  params.gridDim.x = blocks.x;
  params.gridDim.y = blocks.y;
  params.gridDim.z = blocks.z;
  params.blockDim.x = threads.x;
  params.blockDim.y = threads.y;
  params.blockDim.z = threads.z;
  params.sharedMemBytes = shared_mem_bytes;
  // HIP driver API requires void** for kernelParams even though it does not
  // mutate the argument pointers.
  // NOLINTNEXTLINE
  params.kernelParams = const_cast<void**>(args.argument_addresses().data());
  params.extra = nullptr;

  ABSL_RETURN_IF_ERROR(
      SetKernelNodeClusterDims(ToHipGraphHandle(node_handle), cluster_dims));
  return ToStatus(hipGraphExecKernelNodeSetParams(
                      exec_, ToHipGraphHandle(node_handle), &params),
                  "Failed to set HIP graph kernel node params");
}

absl::StatusOr<GraphNodeHandle> RocmCommandBuffer::CreateEmptyNode(
    absl::Span<const GraphNodeHandle> dependencies) {
  VLOG(2) << "Add empty node to a graph " << graph_
          << "; deps: " << dependencies.size();

  std::vector<hipGraphNode_t> deps = ToHipGraphHandles(dependencies);

  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(
      hipGraphAddEmptyNode(&node_handle, graph_, deps.data(), deps.size()),
      "Failed to add empty node to a HIP graph"));

  return FromHipGraphHandle(node_handle);
}

absl::Status RocmCommandBuffer::Trace(
    Stream* stream, absl::AnyInvocable<absl::Status(Stream* stream)> function) {
  ABSL_RETURN_IF_ERROR(CheckNotFinalized());
  ABSL_ASSIGN_OR_RETURN(size_t count, GetNodeCount());
  if (count != 0 || !is_owned_graph_)
    return absl::InternalError(
        "Stream can't be traced on non empty command buffer");

  VLOG(5) << "Trace into GPU command buffer graph " << graph_
          << " on a stream: " << stream;

  hipStream_t stream_handle =
      static_cast<hipStream_t>(stream->platform_specific_handle().stream);

  // Switch stream into the capture mode.
  uint64_t start_nanos = tsl::Env::Default()->NowNanos();
  ABSL_RETURN_IF_ERROR(ToStatus(
      hipStreamBeginCapture(stream_handle, hipStreamCaptureModeThreadLocal),
      "Failed to begin stream capture"));
  auto traced = function(stream);

  // Always stop capturing the stream before checking `traced` result.
  VLOG(5) << "End stream " << stream << " capture";
  hipGraph_t captured_graph;
  ABSL_RETURN_IF_ERROR(ToStatus(hipStreamEndCapture(stream_handle, &captured_graph),
                           "Failed to end stream capture"));
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphDestroy(std::exchange(graph_, captured_graph)),
               "Failed to destroy HIP graph"));
  uint64_t end_nanos = tsl::Env::Default()->NowNanos();

  if (!traced.ok())
    return absl::InternalError(
        absl::StrCat("Failed to capture gpu graph: ", traced.message()));

  VLOG(5) << "Traced into the GPU command buffer graph " << graph_ << " (took "
          << (end_nanos - start_nanos) / 1000 << " μs)";

  size_t num_root_nodes = 0;
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphGetRootNodes(graph_, nullptr, &num_root_nodes),
               "Failed to get HIP graph root node count"));

  if (num_root_nodes == 0) {
    VLOG(5) << "Traced HIP graph is empty; adding an empty node";
    ABSL_ASSIGN_OR_RETURN(auto* empty, CreateEmptyCmd({}, StreamPriority::Default));
    (void)empty;
  }

  return absl::OkStatus();
}

absl::Status RocmCommandBuffer::LaunchGraph(Stream* stream) {
  VLOG(3) << "Launch command buffer executable graph " << exec_
          << " on a stream: " << stream;
  return ToStatus(
      hipGraphLaunch(exec_, static_cast<hipStream_t>(
                                stream->platform_specific_handle().stream)),
      "Failed to launch HIP graph");
}
absl::StatusOr<size_t> RocmCommandBuffer::GetNodeCount() const {
  size_t numNodes;
  ABSL_RETURN_IF_ERROR(
      ToStatus(hipGraphGetNodes(graph_, /*nodes=*/nullptr, &numNodes),
               "Failed to get HIP graph node count"));

  return numNodes;
}

absl::Status RocmCommandBuffer::PrepareFinalization() {
  // Only Create* methods add nodes, and they all require State::kCreate, so
  // the create-time finalization already made this graph non-empty.
  if (state() == State::kUpdate) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(auto node_count, GetNodeCount());
  if (node_count > 0) {
    return absl::OkStatus();
  }

  // HIP graph conditional nodes (once supported) may not handle empty body
  // graphs. Insert an empty node so the graph is non-empty, analogous to
  // CUDA's NoOp kernel insertion for the same case.
  hipGraphNode_t node_handle = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(hipGraphAddEmptyNode(&node_handle, graph_,
                                                /*pDependencies=*/nullptr,
                                                /*numDependencies=*/0),
                           "Failed to add empty node in PrepareFinalization"));
  return absl::OkStatus();
}

absl::StatusOr<GpuCommandBuffer::GraphConditionalHandle>
RocmCommandBuffer::CreateConditionalHandle() {
  return absl::UnimplementedError(
      "Graph conditionals are not yet supported on HIP graphs.");
}

absl::Status RocmCommandBuffer::WriteGraphToDotFile(absl::string_view path) {
  VLOG(2) << "Print HIP graph " << graph_ << " debug dot file to " << path;

  int flags = hipGraphDebugDotFlagsVerbose;
  return ToStatus(
      hipGraphDebugDotPrint(graph_, std::string{path}.c_str(), flags),
      "Failed to print gpu graph debug file");
}

absl::Status RocmCommandBuffer::InstantiateGraph() {
  VLOG(2) << "Instantiate HIP executable graph from graph " << graph_;
  return ToStatus(hipGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0),
                  "Failed to instantiate HIP graph");
}

RocmCommandBuffer::~RocmCommandBuffer() {
  if (exec_ != nullptr) {
    auto exec_num = NotifyExecDestroyed();
    VLOG(5) << "Destroy GPU command buffer executable graph " << exec_ << " "
            << "(remaining alive executable graphs: " << exec_num << ")";
    if (auto status = ToStatus(hipGraphExecDestroy(exec_),
                               "Failed to destroy HIP executable graph");
        !status.ok()) {
      LOG(ERROR) << status.message();
    }
  }
  if (graph_ != nullptr && is_owned_graph_) {
    if (auto status =
            ToStatus(hipGraphDestroy(graph_), "Failed to destroy HIP graph");
        !status.ok()) {
      LOG(ERROR) << status.message();
    }
  }
}
absl::Status RocmCommandBuffer::CheckCanBeUpdated() {
  if (exec_ == nullptr) {
    return absl::InternalError(
        "Command buffer has to have a graph executable to be updated.");
  }
  return absl::OkStatus();
}

std::string RocmCommandBuffer::ToString() const {
  return "ROCM graph debug dot print is not supported.";
}

}  // namespace stream_executor::gpu
