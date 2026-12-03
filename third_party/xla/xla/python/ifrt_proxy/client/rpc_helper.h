/*
 * Copyright 2023 The OpenXLA Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef XLA_PYTHON_IFRT_PROXY_CLIENT_RPC_HELPER_H_
#define XLA_PYTHON_IFRT_PROXY_CLIENT_RPC_HELPER_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/serdes_any_version_accessor.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt_proxy/client/client_session.h"
#include "xla/python/ifrt_proxy/client/host_buffer.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/types.h"
#include "xla/tsl/concurrency/future.h"

namespace xla {
namespace ifrt {
namespace proxy {

// RpcHelper helps establish a connection with the IFRT server and perform
// logical RPCs on the connection.
//
// RpcHelper makes each logical RPC order-dependent on the previous RPC it was
// asked to make. This implies that with a sequence of logical RPCs such as
// `CopyArrays(req1); CopyArrays(req2);`, if req1 does not reach the server
// because of an error, req2 (and any subsequent requests) also do not reach the
// server.
class RpcHelper {
 public:
  RpcHelper(IfrtProxyVersion version, std::shared_ptr<ClientSession> session);

  void Disconnect();

  RpcHelper(const RpcHelper&) = delete;
  RpcHelper& operator=(const RpcHelper&) = delete;
  ~RpcHelper();

  // IFRT Proxy version negotiated between the client and the server.
  int32_t protocol_version() const { return version_.protocol_version(); }

  // Returns UnimplementedError if `dtype` is DType::kBytes and the negotiated
  // protocol version predates protocol_version::kBytesDType.
  absl::Status CheckBytesDTypeVersion(DType dtype) const;

  // IFRT SerDes version number negotiated between the client and the server.
  SerDesVersion ifrt_serdes_version() const {
    return SerDesAnyVersionAccessor::Get(
        SerDesVersionNumber(version_.ifrt_serdes_version_number()));
  }

  // Initializes the host buffer store for this RpcHelper instance. This must be
  // called exactly once during initialization before `host_buffer_store()` is
  // called.
  void set_host_buffer_store(
      std::shared_ptr<ClientHostBufferStore> host_buffer_store) {
    CHECK(host_buffer_store_ == nullptr);
    host_buffer_store_ = std::move(host_buffer_store);
  }

  const std::shared_ptr<ClientHostBufferStore>& host_buffer_store() const {
    return host_buffer_store_;
  }

  // Returned ResponseFuture is safe to ignore.
  template <typename T>
  class ResponseFuture : public tsl::Future<std::shared_ptr<T>> {
   public:
    ResponseFuture(tsl::Future<std::shared_ptr<T>> future)
        : tsl::Future<std::shared_ptr<T>>::Future(std::move(future)) {}
  };

  class Batcher;
  enum BatchOperation { kDeleteArray, kDestructArray, kSentinelDoNotUse };

  // Adds the given operation to an impending batch of operations and returns
  // immediately. The batch of operation is sent later (as a single logical
  // RPC).  The RPC is guaranteed to be sent before any unbatched RPCs resulting
  // from the wrapper functions below.
  void Batch(BatchOperation op, ArrayHandle handle);

  // Wrapper function for various logical RPCs defined in ifrt_service.proto.
  // Whenever the RPC finishes, `on_done` will be called with the result or the
  // return status. `on_done` can be called with various locks held and should
  // return quickly without blocking on any event. `on_done` is guaranteed to be
  // called exactly once.
  //
  // The functions can be invoked after the connection is broken, but will
  // result in `on_done` getting called with an error (see
  // "WrapAsConnectionError" in `rpc_helper.cc`).

  ResponseFuture<InitResponse> Init(std::unique_ptr<InitRequest> req);
  ResponseFuture<GetDefaultDeviceAssignmentResponse> GetDefaultDeviceAssignment(
      std::unique_ptr<GetDefaultDeviceAssignmentRequest> req);

  ResponseFuture<CheckFutureResponse> CheckFuture(
      std::unique_ptr<CheckFutureRequest> req);
  ResponseFuture<CheckValueReadyResponse> CheckValueReady(
      std::unique_ptr<CheckValueReadyRequest> req);

  ResponseFuture<MakeArrayFromHostBufferResponse> MakeArrayFromHostBuffer(
      std::unique_ptr<MakeArrayFromHostBufferRequest> req);
  ResponseFuture<MakeArraysFromHostBufferShardsResponse>
  MakeArraysFromHostBufferShards(
      std::unique_ptr<MakeArraysFromHostBufferShardsRequest> req);
  ResponseFuture<MakeErrorArraysResponse> MakeErrorArrays(
      std::unique_ptr<MakeErrorArraysRequest> req);
  ResponseFuture<AssembleArrayFromSingleDeviceArraysResponse>
  AssembleArrayFromSingleDeviceArrays(
      std::unique_ptr<AssembleArrayFromSingleDeviceArraysRequest> req);
  ResponseFuture<RemapArraysResponse> RemapArrays(
      std::unique_ptr<RemapArraysRequest> req);
  ResponseFuture<BitcastArraysResponse> BitcastArrays(
      std::unique_ptr<BitcastArraysRequest> req);
  void ReshardArrays(std::unique_ptr<ReshardArraysRequest> req);
  void DisassembleIntoSingleDeviceArrays(
      std::unique_ptr<DisassembleIntoSingleDeviceArraysRequest> req);
  ResponseFuture<CopyToHostBufferResponse> CopyToHostBuffer(
      std::unique_ptr<CopyToHostBufferRequest> req);
  void CopyArrays(std::unique_ptr<CopyArraysRequest> req);
  void FullyReplicatedShard(std::unique_ptr<FullyReplicatedShardRequest> req);
  ResponseFuture<IsArrayDeletedResponse> IsArrayDeleted(
      std::unique_ptr<IsArrayDeletedRequest> req);
  ResponseFuture<DeleteArrayResponse> DeleteArray(
      std::unique_ptr<DeleteArrayRequest> req);
  ResponseFuture<DestructArrayResponse> DestructArray(
      std::unique_ptr<DestructArrayRequest> req);

  ResponseFuture<CompileResponse> Compile(std::unique_ptr<CompileRequest> req);
  ResponseFuture<DeserializeLoadedExecutableResponse>
  DeserializeLoadedExecutable(
      std::unique_ptr<DeserializeLoadedExecutableRequest> req);

  ResponseFuture<LoadedExecutableMetadataResponse> LoadedExecutableMetadata(
      std::unique_ptr<LoadedExecutableMetadataRequest> req);
  ResponseFuture<LoadedExecutableMpmdMetadataResponse>
  LoadedExecutableMpmdMetadata(
      std::unique_ptr<LoadedExecutableMpmdMetadataRequest> req);
  ResponseFuture<LoadedExecutableCostAnalysisResponse>
  LoadedExecutableCostAnalysis(
      std::unique_ptr<LoadedExecutableCostAnalysisRequest> req);
  ResponseFuture<LoadedExecutableMpmdCostAnalysisResponse>
  LoadedExecutableMpmdCostAnalysis(
      std::unique_ptr<LoadedExecutableMpmdCostAnalysisRequest> req);
  ResponseFuture<LoadedExecutableHumanReadableProgramTextResponse>
  LoadedExecutableHumanReadableProgramText(
      std::unique_ptr<LoadedExecutableHumanReadableProgramTextRequest> req);
  ResponseFuture<LoadedExecutableExecuteResponse> LoadedExecutableExecute(
      std::unique_ptr<LoadedExecutableExecuteRequest> req);
  ResponseFuture<LoadedExecutableFetchExecuteResultResponse>
  LoadedExecutableFetchExecuteResult(
      std::unique_ptr<LoadedExecutableFetchExecuteResultRequest> req);
  ResponseFuture<LoadedExecutableDeleteResponse> LoadedExecutableDelete(
      std::unique_ptr<LoadedExecutableDeleteRequest> req);
  ResponseFuture<LoadedExecutableIsDeletedResponse> LoadedExecutableIsDeleted(
      std::unique_ptr<LoadedExecutableIsDeletedRequest> req);
  ResponseFuture<LoadedExecutableDestructResponse> LoadedExecutableDestruct(
      std::unique_ptr<LoadedExecutableDestructRequest> req);

  ResponseFuture<LoadedHostCallbackPollResponse> LoadedHostCallbackPoll(
      std::unique_ptr<LoadedHostCallbackPollRequest> req);
  ResponseFuture<LoadedHostCallbackReturnResponse> LoadedHostCallbackReturn(
      std::unique_ptr<LoadedHostCallbackReturnRequest> req);

  ResponseFuture<GetDefaultLayoutResponse> GetDefaultLayout(
      std::unique_ptr<GetDefaultLayoutRequest> req);
  ResponseFuture<CancelExecutionResponse> CancelExecution(
      std::unique_ptr<CancelExecutionRequest> req);
  ResponseFuture<HashValuesResponse> HashValues(
      std::unique_ptr<HashValuesRequest> req);

  // Utility functions.

  // Generates a handle for new arrays, array data stored in HostBufferStore,
  // etc. Guarantees that the generated handle will not conflict with those
  // generated at the server side by IfrtBackend.
  uint64_t NextHandle();

  tsl::Future<> CheckFuture(uint64_t handle);

 private:
  const std::unique_ptr<Batcher> batcher_;

  const IfrtProxyVersion version_;
  std::shared_ptr<ClientHostBufferStore> host_buffer_store_;

  std::atomic<uint64_t> next_handle_ = 1;

  absl::Mutex mu_;
  uint64_t next_op_id_ ABSL_GUARDED_BY(mu_) = 1;
};

}  // namespace proxy
}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_PROXY_CLIENT_RPC_HELPER_H_
