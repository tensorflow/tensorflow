/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_PJRT_DISTRIBUTED_KEY_VALUE_STORE_INTERFACE_H_
#define XLA_PJRT_DISTRIBUTED_KEY_VALUE_STORE_INTERFACE_H_

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/tsl/distributed_runtime/call_options.h"
#include "xla/tsl/distributed_runtime/coordination/coordination_service_agent.h"

namespace xla {

// In the multi-node case, the caller of PjRtClient can provide a key-value
// store accessible across nodes. The caller can provide the two callbacks
// below to access the key-value store. There are a few requirements:
// (1) Get and Set must be thread-safe.
// (2) The caller that provides the two callbacks is responsible for avoiding
// key collisions between different users of key-value store (i.e. between
// different plugins, but not between different GPU plugin nodes).
class KeyValueStoreInterface {
 public:
  virtual ~KeyValueStoreInterface() = default;

  // Blocking Get().
  // Useful for listening for a key-value pair that may be set later on.
  // There are no concurrency guarantees. To avoid a race / impose an ordering
  // on potentially concurrent ops (e.g. set, delete), use WaitAtBarrier().
  virtual absl::StatusOr<std::string> Get(absl::string_view key,
                                          absl::Duration timeout) = 0;

  // Returns `NotFoundError` immediately if the key is not found.
  // Useful for checking key existence.
  // There are no concurrency guarantees. To avoid a race / impose an ordering
  // on potentially concurrent ops (e.g. set, delete), use WaitAtBarrier().
  virtual absl::StatusOr<std::string> TryGet(absl::string_view key) = 0;

  virtual absl::Status Set(absl::string_view key, absl::string_view value) = 0;

  // Atomically increments the integer value stored at `key` by `increment` and
  // returns the new value. If `key` does not exist, initializes it to 0 before
  // incrementing.
  virtual absl::StatusOr<int64_t> Increment(absl::string_view key,
                                            int64_t increment) {
    return absl::UnimplementedError("Increment is not implemented.");
  }

  // Deletes the key-value pair associated with the provided key. If the key is
  // a directory, recursively cleans up all key-values under the directory.
  // There are no concurrency guarantees. To avoid a race / impose an ordering
  // on potentially concurrent ops (e.g. set, delete), use WaitAtBarrier().
  virtual absl::Status Delete(absl::string_view key) = 0;

  // Async version of `Get`. The `done` callback is invoked when the key-value
  // becomes available.
  // The caller can cancel the underlying RPC call with the `StartCancel()` and
  // `ClearCancelCallback()` methods on the returned `CallOptions`.
  virtual std::shared_ptr<tsl::CallOptions> AsyncGet(
      absl::string_view key,
      tsl::CoordinationServiceAgent::StatusOrValueCallback done) = 0;
};

struct MultiProcessKeyValueStore {
  std::shared_ptr<KeyValueStoreInterface> key_value_store;
  int process_index = 0;
  int process_count = 1;
};

}  // namespace xla

#endif  // XLA_PJRT_DISTRIBUTED_KEY_VALUE_STORE_INTERFACE_H_
