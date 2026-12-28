/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XLA_PJRT_DISTRIBUTED_COORDINATION_GRPC_COORDINATION_SERVICE_IMPL_H_
#define XLA_PJRT_DISTRIBUTED_COORDINATION_GRPC_COORDINATION_SERVICE_IMPL_H_

#include <functional>
#include <memory>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "grpcpp/alarm.h"
#include "grpcpp/completion_queue.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/server_context.h"
#include "xla/pjrt/distributed/coordination/coordination_service.grpc.pb.h"
#include "xla/pjrt/distributed/coordination/coordination_service.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/distributed/coordination/coordination_service_agent.h"
#include "xla/pjrt/distributed/coordination/coordination_service_rpc_handler.h"
#include "xla/tsl/distributed_runtime/rpc/async_service_interface.h"
#include "xla/tsl/distributed_runtime/rpc/grpc_call.h"
#include "xla/tsl/distributed_runtime/rpc/grpc_util.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

class GrpcCoordinationServiceImpl : public tsl::AsyncServiceInterface {
 public:
  template <class RequestMessage, class ResponseMessage>
  using CoordCall =
      tsl::Call<GrpcCoordinationServiceImpl,
                xla::coordination::grpc::CoordinationService::AsyncService,
                RequestMessage, ResponseMessage>;

  GrpcCoordinationServiceImpl(
      tsl::thread::ThreadPool* compute_pool,
      ::grpc::ServerBuilder* server_builder,
      std::function<absl::Status(::grpc::ServerContext*)> authorize_request =
          nullptr);
  ~GrpcCoordinationServiceImpl() override {}

  void HandleRPCsLoop() override;
  void Shutdown() override;
  void SetCoordinationServiceAgentInstance(CoordinationServiceAgent* agent) {
    rpc_handler_.SetAgentInstance(agent);
  }
  void SetCoordinationServiceInstance(CoordinationService* service) {
    rpc_handler_.SetServiceInstance(service);
  }
  CoordinationServiceRpcHandler* GetRpcHandler() { return &rpc_handler_; }

 private:
#define HANDLER(method)                                                        \
  void method##Handler(CoordCall<xla::coordination::method##Request,           \
                                 xla::coordination::method##Response>* call) { \
    absl::ReaderMutexLock l(shutdown_mu_);                                     \
    if (shutdown_) {                                                           \
      call->SendResponse(tsl::ToGrpcStatus(                                    \
          absl::InternalError("Coordination service has been shut down.")));   \
      return;                                                                  \
    }                                                                          \
    tsl::Call<GrpcCoordinationServiceImpl,                                     \
              xla::coordination::grpc::CoordinationService::AsyncService,      \
              xla::coordination::method##Request,                              \
              xla::coordination::method##Response>::                           \
        EnqueueRequest(&service_, cq_.get(),                                   \
                       &xla::coordination::grpc::CoordinationService::         \
                           AsyncService::Request##method,                      \
                       &GrpcCoordinationServiceImpl::method##Handler,          \
                       /*supports_cancel=*/false);                             \
    if (authorize_request_ != nullptr) {                                       \
      if (absl::Status status = authorize_request_(call->server_context());    \
          !status.ok()) {                                                      \
        call->SendResponse(tsl::ToGrpcStatus(status));                         \
        return;                                                                \
      }                                                                        \
    }                                                                          \
    compute_pool_.Schedule([this, call]() {                                    \
      rpc_handler_.method##Async(&call->request, &call->response,              \
                                 [call](const absl::Status& s) {               \
                                   call->ClearCancelCallback();                \
                                   call->SendResponse(tsl::ToGrpcStatus(s));   \
                                 });                                           \
    });                                                                        \
  }
  HANDLER(RegisterTask);
  HANDLER(ShutdownTask);
  HANDLER(Heartbeat);
  HANDLER(WatchTasks);
  HANDLER(InsertKeyValue);
  HANDLER(GetKeyValue);
  HANDLER(TryGetKeyValue);
  HANDLER(IncrementKeyValue);
  HANDLER(GetKeyValueDir);
  HANDLER(DeleteKeyValue);
  HANDLER(Barrier);
  HANDLER(CancelBarrier);
  HANDLER(GetAliveTasks);
  HANDLER(PollForError);
  HANDLER(ReportErrorToService);
#undef HANDLER

  tsl::thread::ThreadPool& compute_pool_;
  CoordinationServiceRpcHandler rpc_handler_;
  std::function<absl::Status(::grpc::ServerContext*)> authorize_request_;

  absl::Mutex shutdown_mu_;
  bool shutdown_ ABSL_GUARDED_BY(shutdown_mu_);
  std::unique_ptr<::grpc::Alarm> shutdown_alarm_;

  std::unique_ptr<::grpc::ServerCompletionQueue> cq_;
  xla::coordination::grpc::CoordinationService::AsyncService service_;

  GrpcCoordinationServiceImpl(const GrpcCoordinationServiceImpl&) = delete;
  void operator=(const GrpcCoordinationServiceImpl&) = delete;
};

}  // namespace xla

#endif  // XLA_PJRT_DISTRIBUTED_COORDINATION_GRPC_COORDINATION_SERVICE_IMPL_H_
