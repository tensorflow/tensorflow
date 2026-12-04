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

#ifndef XLA_PJRT_DISTRIBUTED_IN_MEMORY_KEY_VALUE_STORE_H_
#define XLA_PJRT_DISTRIBUTED_IN_MEMORY_KEY_VALUE_STORE_H_

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/pjrt/distributed/coordination/key_value_store.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/tsl/distributed_runtime/call_options.h"
#include "xla/tsl/distributed_runtime/coordination/coordination_service_agent.h"

namespace xla {

class InMemoryKeyValueStore : public KeyValueStoreInterface {
 public:
  // This is the default behavior in in-memory key-value store to
  // allow overwriting.
  InMemoryKeyValueStore() : allow_overwrite_(true) {}
  explicit InMemoryKeyValueStore(bool allow_overwrite)
      : allow_overwrite_(allow_overwrite) {}
  absl::StatusOr<std::string> Get(absl::string_view key,
                                  absl::Duration timeout) override;

  absl::StatusOr<std::string> TryGet(absl::string_view key) override;

  // Async version of `Get`. The `done` callback is invoked when the key-value
  // becomes available.
  // The caller can cancel the underlying RPC call with the `StartCancel()` and
  // `ClearCancelCallback()` methods on the returned `CallOptions`.
  std::shared_ptr<tsl::CallOptions> AsyncGet(
      absl::string_view key,
      tsl::CoordinationServiceAgent::StatusOrValueCallback done) override;

  absl::Status Set(absl::string_view key, absl::string_view value) override;

  absl::StatusOr<int64_t> Increment(absl::string_view key,
                                    int64_t increment) override;

  absl::Status Delete(absl::string_view key) override;

 private:
  KeyValueStore kv_store_;
  bool allow_overwrite_;
};

}  // namespace xla

#endif  // XLA_PJRT_DISTRIBUTED_IN_MEMORY_KEY_VALUE_STORE_H_
