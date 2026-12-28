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

#include "xla/pjrt/distributed/coordination/grpc_coordination_service_impl.h"

#include <functional>
#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/server_context.h"
#include "xla/pjrt/distributed/coordination/coordination_service.grpc.pb.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

GrpcCoordinationServiceImpl::GrpcCoordinationServiceImpl(
    tsl::thread::ThreadPool* compute_pool,
    ::grpc::ServerBuilder* server_builder,
    std::function<absl::Status(::grpc::ServerContext*)> authorize_request)
    : compute_pool_(*compute_pool),
      authorize_request_(std::move(authorize_request)),
      shutdown_(false) {
  server_builder->RegisterService(&service_);
  cq_ = server_builder->AddCompletionQueue();
}

void GrpcCoordinationServiceImpl::HandleRPCsLoop() {
#define ENQUEUE_REQUEST(method)                                               \
  do {                                                                        \
    absl::ReaderMutexLock l(shutdown_mu_);                                    \
    if (shutdown_) {                                                          \
      continue;                                                               \
    }                                                                         \
    tsl::Call<GrpcCoordinationServiceImpl,                                    \
              xla::coordination::grpc::CoordinationService::AsyncService,     \
              xla::coordination::method##Request,                             \
              xla::coordination::method##Response>::                          \
        EnqueueRequest(&service_, cq_.get(),                                  \
                       &xla::coordination::grpc::CoordinationService::        \
                           AsyncService::Request##method,                     \
                       &GrpcCoordinationServiceImpl::method##Handler, false); \
  } while (0)
  ENQUEUE_REQUEST(RegisterTask);
  ENQUEUE_REQUEST(ShutdownTask);
  ENQUEUE_REQUEST(Heartbeat);
  ENQUEUE_REQUEST(WatchTasks);
  ENQUEUE_REQUEST(InsertKeyValue);
  ENQUEUE_REQUEST(GetKeyValue);
  ENQUEUE_REQUEST(TryGetKeyValue);
  ENQUEUE_REQUEST(IncrementKeyValue);
  ENQUEUE_REQUEST(GetKeyValueDir);
  ENQUEUE_REQUEST(DeleteKeyValue);
  ENQUEUE_REQUEST(Barrier);
  ENQUEUE_REQUEST(CancelBarrier);
  ENQUEUE_REQUEST(GetAliveTasks);
  ENQUEUE_REQUEST(PollForError);
  ENQUEUE_REQUEST(ReportErrorToService);
#undef ENQUEUE_REQUEST

  void* tag;  // Matches the operation started against this cq_.
  bool ok;

  while (true) {
    if (!cq_->Next(&tag, &ok)) {
      // The queue is shutting down.
      break;
    }
    tsl::GrpcCallTag<GrpcCoordinationServiceImpl>* callback_tag =
        static_cast<tsl::GrpcCallTag<GrpcCoordinationServiceImpl>*>(tag);

    if (callback_tag) {
      callback_tag->OnCompleted(this, ok);
    } else {
      cq_->Shutdown();
      break;
    }
  }
}

void GrpcCoordinationServiceImpl::Shutdown() {
  absl::MutexLock l(shutdown_mu_);
  shutdown_ = true;
  // This enqueues a special event (with a null tag) that causes the completion
  // queue to be shut down on the polling thread.
  shutdown_alarm_ = std::make_unique<::grpc::Alarm>(
      cq_.get(), gpr_now(GPR_CLOCK_MONOTONIC), nullptr);
}

}  // namespace xla
