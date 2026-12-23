/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/distributed_runtime/rpc/eager/grpc_eager_client.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "grpcpp/completion_queue.h"
#include "grpcpp/generic/generic_stub.h"
#include "grpcpp/security/server_credentials.h"
#include "grpcpp/server.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/byte_buffer.h"
#include "grpcpp/support/status.h"
#include "grpcpp/support/sync_stream.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "xla/tsl/distributed_runtime/rpc/grpc_util.h"
#include "xla/tsl/protobuf/error_codes.pb.h"
#include "tensorflow/core/distributed_runtime/eager/eager_client.h"
#include "tensorflow/core/distributed_runtime/rpc/eager/grpc_eager_service.h"
#include "tensorflow/core/distributed_runtime/rpc/grpc_channel.h"
#include "tensorflow/core/distributed_runtime/rpc/grpc_client_cq_tag.h"
#include "tensorflow/core/distributed_runtime/rpc/grpc_state.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/function.pb.h"
#include "tensorflow/core/framework/node_def.pb.h"
#include "tensorflow/core/framework/op_def.pb.h"
#include "tensorflow/core/lib/core/refcount.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/blocking_counter.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/protobuf/eager_service.pb.h"

namespace tensorflow {
namespace eager {
namespace {

class RecordingEagerService final : public grpc::EagerService::Service {
 public:
  void set_transient_unavailable_count(int count) {
    absl::MutexLock lock(mu_);
    remaining_unavailable_ = count;
  }

  ::grpc::Status Enqueue(::grpc::ServerContext* context,
                         const EnqueueRequest* request,
                         EnqueueResponse* response) override {
    absl::MutexLock lock(mu_);
    if (remaining_unavailable_ > 0) {
      --remaining_unavailable_;
      return ::grpc::Status(::grpc::StatusCode::UNAVAILABLE,
                            "simulated transient failure");
    }
    unary_requests_.push_back(*request);
    return ::grpc::Status::OK;
  }

  ::grpc::Status StreamingEnqueue(
      ::grpc::ServerContext* context,
      ::grpc::ServerReaderWriter<EnqueueResponse, EnqueueRequest>* stream)
      override {
    EnqueueRequest request;
    while (stream->Read(&request)) {
      {
        absl::MutexLock lock(mu_);
        streaming_requests_.push_back(request);
      }
      EnqueueResponse response;
      if (!stream->Write(response)) {
        break;
      }
    }
    return ::grpc::Status::OK;
  }

  ::grpc::Status CloseContext(::grpc::ServerContext* context,
                              const CloseContextRequest* request,
                              CloseContextResponse* response) override {
    return ::grpc::Status::OK;
  }

  std::vector<EnqueueRequest> unary_requests() const {
    absl::MutexLock lock(mu_);
    return unary_requests_;
  }

  std::vector<EnqueueRequest> streaming_requests() const {
    absl::MutexLock lock(mu_);
    return streaming_requests_;
  }

 private:
  mutable absl::Mutex mu_;
  int remaining_unavailable_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<EnqueueRequest> unary_requests_ ABSL_GUARDED_BY(mu_);
  std::vector<EnqueueRequest> streaming_requests_ ABSL_GUARDED_BY(mu_);
};

class BogusSerializedEnqueueRequest final : public SerializedEnqueueRequest {
 public:
  uint64_t context_id() const override { return 1; }
  size_t serialized_byte_size() const override { return 0; }
  const void* TypeTag() const override {
    static const char kBogusTag = 0;
    return &kBogusTag;
  }
};

EnqueueRequest MakeRegisterFunctionRequest(uint64_t context_id,
                                           const std::string& fn_name,
                                           size_t payload_bytes) {
  EnqueueRequest request;
  request.set_context_id(context_id);
  FunctionDef* fdef =
      request.add_queue()->mutable_register_function()->mutable_function_def();
  fdef->mutable_signature()->set_name(fn_name);
  // Spread bytes across repeated nodes so the wire message spans multiple
  // heap-backed gRPC slices.
  constexpr size_t kChunkBytes = 64 * 1024;
  size_t remaining = payload_bytes;
  int idx = 0;
  while (remaining > 0) {
    size_t chunk = remaining < kChunkBytes ? remaining : kChunkBytes;
    NodeDef* node = fdef->add_node_def();
    node->set_name(absl::StrCat("n_", idx++));
    node->set_op("Const");
    (*node->mutable_attr())["payload"].set_s(
        std::string(chunk, static_cast<char>('a' + (idx % 26))));
    remaining -= chunk;
  }
  return request;
}

std::unique_ptr<::grpc::Server> StartRecordingServer(
    RecordingEagerService* service, int* selected_port) {
  ::grpc::ServerBuilder builder;
  builder.SetMaxReceiveMessageSize(-1);
  builder.SetMaxSendMessageSize(-1);
  builder.AddListeningPort("127.0.0.1:0", ::grpc::InsecureServerCredentials(),
                           selected_port);
  builder.RegisterService(service);
  return builder.BuildAndStart();
}

}  // namespace

TEST(GrpcEagerClientCache, TestGetClientThreadSafety) {
  GrpcChannelSpec spec;
  TF_ASSERT_OK(spec.AddHostPortsJob("worker", {{0, "a:1"},
                                               {1, "b:2"},
                                               {2, "c:3"},
                                               {3, "d:4"},
                                               {4, "e:5"},
                                               {5, "f:6"}}));
  ChannelCreationFunction channel_func =
      ConvertToChannelCreationFunction(NewHostPortGrpcChannel);
  auto channel_cache = std::shared_ptr<GrpcChannelCache>(
      NewGrpcChannelCache(spec, channel_func));
  std::unique_ptr<EagerClientCache> client_cache(
      NewGrpcEagerClientCache(channel_cache));
  const int num_calls = 10;
  BlockingCounter counter(num_calls);

  for (int i = 0; i < num_calls; i++) {
    Env::Default()->SchedClosure([&client_cache, i, &counter]() {
      std::string target = absl::StrCat("/job:worker/replica:0/task:", i);
      core::RefCountPtr<EagerClient> eager_client;
      absl::Status s = client_cache->GetClient(target, &eager_client);
      // With 6 tasks added to the job, querying client for 0--5 should be OK,
      // and querying client for 6+ should give invalid argument error.
      error::Code expected_code = i <= 5 ? error::OK : error::INVALID_ARGUMENT;
      EXPECT_EQ(expected_code, s.code());
      counter.DecrementCount();
    });
  }
  counter.Wait();
}

TEST(GrpcEagerClientTest, EnqueueSerializedAsyncSharesPayloadConcurrently) {
  RecordingEagerService service;
  int port = 0;
  std::unique_ptr<::grpc::Server> server =
      StartRecordingServer(&service, &port);
  ASSERT_NE(server, nullptr);
  ASSERT_GT(port, 0);

  constexpr int kNumTargets = 8;
  std::map<int, std::string> host_ports;
  for (int i = 0; i < kNumTargets; ++i) {
    host_ports[i] = absl::StrCat("127.0.0.1:", port);
  }
  GrpcChannelSpec spec;
  TF_ASSERT_OK(spec.AddHostPortsJob("worker", host_ports));
  auto channel_cache = std::shared_ptr<GrpcChannelCache>(NewGrpcChannelCache(
      spec, ConvertToChannelCreationFunction(NewHostPortGrpcChannel)));
  std::unique_ptr<EagerClientCache> client_cache(
      NewGrpcEagerClientCache(channel_cache));

  std::vector<core::RefCountPtr<EagerClient>> clients(kNumTargets);
  for (int i = 0; i < kNumTargets; ++i) {
    TF_ASSERT_OK(client_cache->GetClient(
        absl::StrCat("/job:worker/replica:0/task:", i), &clients[i]));
  }

  // Exercise both a small message and a multi-MiB payload spanning multiple
  // ref-counted gRPC slices.
  for (const size_t payload_bytes : {size_t{128}, size_t{4 << 20}}) {
    const std::string fn_name = absl::StrCat("save_fn_", payload_bytes);
    EnqueueRequest original =
        MakeRegisterFunctionRequest(/*context_id=*/77, fn_name, payload_bytes);
    absl::StatusOr<std::shared_ptr<const SerializedEnqueueRequest>> serialized =
        clients[0]->SerializeEnqueueRequest(original);
    TF_ASSERT_OK(serialized.status());
    ASSERT_NE(*serialized, nullptr);
    EXPECT_EQ((*serialized)->context_id(), 77);
    EXPECT_EQ((*serialized)->serialized_byte_size(), original.ByteSizeLong());

    std::vector<EnqueueResponse> responses(kNumTargets);
    std::vector<absl::Status> statuses(kNumTargets);
    BlockingCounter done(kNumTargets);
    for (int i = 0; i < kNumTargets; ++i) {
      clients[i]->EnqueueSerializedAsync(
          /*call_opts=*/nullptr, **serialized, &responses[i],
          [&statuses, &done, i](const absl::Status& s) {
            statuses[i] = s;
            done.DecrementCount();
          });
    }
    // Verify the caller may drop its reference immediately after issuing calls.
    serialized->reset();
    done.Wait();

    for (int i = 0; i < kNumTargets; ++i) {
      TF_EXPECT_OK(statuses[i]) << "worker " << i;
    }
  }

  const std::vector<EnqueueRequest> received = service.unary_requests();
  ASSERT_EQ(received.size(), kNumTargets * 2);
  int small_count = 0;
  int large_count = 0;
  for (const EnqueueRequest& req : received) {
    EXPECT_EQ(req.context_id(), 77);
    ASSERT_EQ(req.queue_size(), 1);
    const std::string& name =
        req.queue(0).register_function().function_def().signature().name();
    if (name == "save_fn_128") {
      ++small_count;
    } else if (name == absl::StrCat("save_fn_", size_t{4 << 20})) {
      ++large_count;
      EXPECT_EQ(req.queue(0).register_function().function_def().node_def_size(),
                64);
    } else {
      ADD_FAILURE() << "Unexpected function name: " << name;
    }
  }
  EXPECT_EQ(small_count, kNumTargets);
  EXPECT_EQ(large_count, kNumTargets);

  server->Shutdown();
}

TEST(GrpcEagerClientTest, SerializedEnqueueRequestTypeMismatchRejected) {
  GrpcChannelSpec spec;
  TF_ASSERT_OK(spec.AddHostPortsJob("worker", {{0, "127.0.0.1:1"}}));
  auto channel_cache = std::shared_ptr<GrpcChannelCache>(NewGrpcChannelCache(
      spec, ConvertToChannelCreationFunction(NewHostPortGrpcChannel)));
  std::unique_ptr<EagerClientCache> client_cache(
      NewGrpcEagerClientCache(channel_cache));
  core::RefCountPtr<EagerClient> client;
  TF_ASSERT_OK(
      client_cache->GetClient("/job:worker/replica:0/task:0", &client));

  BogusSerializedEnqueueRequest bogus;
  EnqueueResponse response;

  absl::Notification n;
  absl::Status status;
  client->EnqueueSerializedAsync(nullptr, bogus, &response,
                                 [&](const absl::Status& s) {
                                   status = s;
                                   n.Notify();
                                 });
  n.WaitForNotification();
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(GrpcEagerClientTest, EnqueueSerializedAsyncFailingTargetIsolated) {
  RecordingEagerService live_service;
  int live_port = 0;
  std::unique_ptr<::grpc::Server> live_server =
      StartRecordingServer(&live_service, &live_port);
  ASSERT_NE(live_server, nullptr);

  // Keep the second server bound and return UNAVAILABLE rather than shutting
  // it down to avoid ephemeral port-reuse races on shared test runners.
  RecordingEagerService failing_service;
  failing_service.set_transient_unavailable_count(100);
  int failing_port = 0;
  std::unique_ptr<::grpc::Server> failing_server =
      StartRecordingServer(&failing_service, &failing_port);
  ASSERT_NE(failing_server, nullptr);

  GrpcChannelSpec spec;
  TF_ASSERT_OK(spec.AddHostPortsJob(
      "worker", {{0, absl::StrCat("127.0.0.1:", live_port)},
                 {1, absl::StrCat("127.0.0.1:", failing_port)}}));
  auto channel_cache = std::shared_ptr<GrpcChannelCache>(NewGrpcChannelCache(
      spec, ConvertToChannelCreationFunction(NewHostPortGrpcChannel)));
  std::unique_ptr<EagerClientCache> client_cache(
      NewGrpcEagerClientCache(channel_cache));

  core::RefCountPtr<EagerClient> live_client;
  core::RefCountPtr<EagerClient> failing_client;
  TF_ASSERT_OK(
      client_cache->GetClient("/job:worker/replica:0/task:0", &live_client));
  TF_ASSERT_OK(
      client_cache->GetClient("/job:worker/replica:0/task:1", &failing_client));

  EnqueueRequest original = MakeRegisterFunctionRequest(
      /*context_id=*/5, "err_test_fn", 256 * 1024);
  auto serialized = live_client->SerializeEnqueueRequest(original);
  TF_ASSERT_OK(serialized.status());

  EnqueueResponse live_resp;
  EnqueueResponse failing_resp;
  absl::Status live_status;
  absl::Status failing_status;
  BlockingCounter done(2);
  live_client->EnqueueSerializedAsync(nullptr, **serialized, &live_resp,
                                      [&](const absl::Status& s) {
                                        live_status = s;
                                        done.DecrementCount();
                                      });
  failing_client->EnqueueSerializedAsync(nullptr, **serialized, &failing_resp,
                                         [&](const absl::Status& s) {
                                           failing_status = s;
                                           done.DecrementCount();
                                         });
  serialized->reset();
  done.Wait();

  TF_EXPECT_OK(live_status);
  EXPECT_EQ(failing_status.code(), absl::StatusCode::kUnavailable);
  EXPECT_EQ(live_service.unary_requests().size(), 1);
  EXPECT_TRUE(failing_service.unary_requests().empty());

  live_server->Shutdown();
  failing_server->Shutdown();
}

TEST(GrpcEagerClientTest, RPCStateRetriesSharedByteBufferOnUnavailable) {
  RecordingEagerService service;
  service.set_transient_unavailable_count(1);
  int port = 0;
  std::unique_ptr<::grpc::Server> server =
      StartRecordingServer(&service, &port);
  ASSERT_NE(server, nullptr);

  GrpcChannelSpec spec;
  TF_ASSERT_OK(
      spec.AddHostPortsJob("worker", {{0, absl::StrCat("127.0.0.1:", port)}}));
  auto channel_cache = std::shared_ptr<GrpcChannelCache>(NewGrpcChannelCache(
      spec, ConvertToChannelCreationFunction(NewHostPortGrpcChannel)));
  SharedGrpcChannelPtr channel =
      channel_cache->FindWorkerChannel("/job:worker/replica:0/task:0");
  ASSERT_NE(channel, nullptr);

  EnqueueRequest original = MakeRegisterFunctionRequest(
      /*context_id=*/123, "retry_fn", 256 * 1024);
  ::grpc::ByteBuffer request_buf;
  ASSERT_TRUE(tsl::GrpcMaybeUnparseProto(original, &request_buf).ok());

  ::grpc::CompletionQueue cq;
  std::unique_ptr<Thread> cq_thread(
      Env::Default()->StartThread(ThreadOptions{}, "cq_thread", [&cq]() {
        void* tag = nullptr;
        bool ok = false;
        while (cq.Next(&tag, &ok)) {
          static_cast<GrpcClientCQTag*>(tag)->OnCompleted(ok);
        }
      }));

  ::grpc::GenericStub stub(channel);
  EnqueueResponse response;
  absl::Status final_status;
  absl::Notification done;
  // Pass fail_fast=true, max_retries=2 so the UNAVAILABLE attempt retries and
  // resends the exact same ref-counted request_buf_.
  new RPCState<protobuf::Message>(
      &stub, &cq, "/tensorflow.eager.EagerService/Enqueue", request_buf,
      &response,
      [&](const absl::Status& s) {
        final_status = s;
        done.Notify();
      },
      /*call_opts=*/nullptr, /*threadpool=*/nullptr, /*max_retries=*/2,
      /*fail_fast=*/true);
  // Clear caller's ByteBuffer immediately; RPCState owns its shallow slice ref.
  request_buf.Clear();

  done.WaitForNotification();
  cq.Shutdown();
  cq_thread.reset();

  TF_EXPECT_OK(final_status);
  const std::vector<EnqueueRequest> received = service.unary_requests();
  ASSERT_EQ(received.size(), 1);
  EXPECT_EQ(received[0].context_id(), 123);
  EXPECT_EQ(received[0]
                .queue(0)
                .register_function()
                .function_def()
                .signature()
                .name(),
            "retry_fn");

  server->Shutdown();
}

}  // namespace eager
}  // namespace tensorflow
