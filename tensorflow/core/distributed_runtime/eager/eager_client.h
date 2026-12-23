/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_CORE_DISTRIBUTED_RUNTIME_EAGER_EAGER_CLIENT_H_
#define TENSORFLOW_CORE_DISTRIBUTED_RUNTIME_EAGER_EAGER_CLIENT_H_

#include <cstddef>
#include <cstdint>
#include <memory>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "tensorflow/core/distributed_runtime/call_options.h"
#include "tensorflow/core/platform/refcount.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/protobuf/eager_service.pb.h"

namespace tensorflow {
namespace eager {

// An immutable, transport-encoded EnqueueRequest that can be shared across
// concurrent requests to multiple remote workers without re-serializing or
// deep-copying the wire payload bytes. Once created, instances are thread-safe
// for concurrent reads.
class SerializedEnqueueRequest {
 public:
  virtual ~SerializedEnqueueRequest() = default;

  virtual uint64_t context_id() const = 0;
  virtual size_t serialized_byte_size() const = 0;
  // Returns a pointer unique per binary identifying the concrete implementation
  // so clients can validate ownership without RTTI.
  virtual const void* TypeTag() const = 0;
};

// This is a base class that can be implemented by a variety of
// transports (e.g. gRPC which for each of the client methods makes an RPC).
class EagerClient : public core::RefCounted {
 public:
  ~EagerClient() override {}
#define CLIENT_METHOD(method)                                \
  virtual void method##Async(const method##Request* request, \
                             method##Response* response,     \
                             StatusCallback done) = 0;

  CLIENT_METHOD(CreateContext);
  CLIENT_METHOD(UpdateContext);
  CLIENT_METHOD(WaitQueueDone);
  CLIENT_METHOD(KeepAlive);
  CLIENT_METHOD(CloseContext);

#undef CLIENT_METHOD

#define CLIENT_METHOD_WITH_TIMEOUT_AND_RETRIES(method)                        \
  virtual void method##Async(const method##Request* request,                  \
                             method##Response* response, StatusCallback done, \
                             int64_t init_timeout_in_ms, int retries) = 0;

  CLIENT_METHOD_WITH_TIMEOUT_AND_RETRIES(CreateContext);

#undef CLIENT_METHOD_WITH_TIMEOUT_AND_RETRIES

#define CLIENT_CANCELABLE_METHOD(method)                      \
  virtual void method##Async(                                 \
      CallOptions* call_opts, const method##Request* request, \
      method##Response* response, StatusCallback done) = 0;

  CLIENT_CANCELABLE_METHOD(Enqueue);
  CLIENT_CANCELABLE_METHOD(RunComponentFunction);

#undef CLIENT_CANCELABLE_METHOD

  // Feeds `request` into the request stream of EagerService::StreamingEnqueue.
  // `response` will be filled with the response for this `request`. The
  // 1-to-1 correspondence between requests and responses is a property
  // of the current service implementation. When the response is received,
  // `done` is invoked with the current status of the StreamingEnqueue call.
  // The status can contain an error because of an earlier request in the
  // current streaming call.
  // The client initiates a streaming call the first time StreamingEnqueueAsync
  // is invoked and keeps it open until some error condition.
  // Similarly to the methods above, the request can be deleted as soon as
  // StreamingEnqueueAsync returns.
  virtual void StreamingEnqueueAsync(bool enable_streaming_enqueue,
                                     CallOptions* call_opts,
                                     const EnqueueRequest* request,
                                     EnqueueResponse* response,
                                     StatusCallback done) = 0;

  // Optionally serializes `request` once into a transport-specific payload
  // that can be reused across concurrent calls to `EnqueueSerializedAsync` on
  // compatible clients. Returns nullptr when pre-serialization is not supported
  // by this transport.
  virtual absl::StatusOr<std::shared_ptr<const SerializedEnqueueRequest>>
  SerializeEnqueueRequest(const EnqueueRequest& request) const {
    return nullptr;
  }

  // Unary enqueue using a pre-serialized request produced by
  // `SerializeEnqueueRequest`. Implementations retain any underlying byte
  // buffer references needed until completion, so callers may drop their
  // reference to `request` once this method returns.
  virtual void EnqueueSerializedAsync(CallOptions* call_opts,
                                      const SerializedEnqueueRequest& request,
                                      EnqueueResponse* response,
                                      StatusCallback done) {
    done(absl::UnimplementedError(
        "EnqueueSerializedAsync is not supported by this EagerClient."));
  }

  virtual bool allow_multiple_pending_requests() const = 0;
};

// Simple wrapper class that can be used to retrieve EagerClients.
class EagerClientCache {
 public:
  virtual ~EagerClientCache() = default;

  // If the `target` exists, assign the EagerClient pointer to `client` and
  // increment the refcount of the client. The reference ownership is
  // transferred to the caller, and the unref should automatically happen when
  // destructing the RefCountPtr object from the caller's side.
  virtual absl::Status GetClient(const std::string& target,
                                 core::RefCountPtr<EagerClient>* client) = 0;
};

}  // namespace eager
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_DISTRIBUTED_RUNTIME_EAGER_EAGER_CLIENT_H_
