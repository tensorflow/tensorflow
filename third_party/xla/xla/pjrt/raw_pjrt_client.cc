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

#include "xla/pjrt/raw_pjrt_client.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client_cross_host_transfers_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "tsl/profiler/lib/scoped_memory_debug_annotation.h"

namespace xla {

namespace {

PjRtRawBufferRef RawBufferFromC(PJRT_RawBuffer* c_buffer) {
  if (c_buffer == nullptr) {
    return PjRtRawBufferRef();
  }
  return tsl::TakeRef(static_cast<PjRtRawBufferInterface*>(c_buffer));
}

PjRtExecutableLoadStateRef LoadStateFromC(
    PJRT_ExecutableLoadState* c_load_state) {
  if (c_load_state == nullptr) {
    return PjRtExecutableLoadStateRef();
  }
  return tsl::TakeRef(
      static_cast<PjRtExecutableLoadStateInterface*>(c_load_state));
}

struct WrappedRuntimeAbiVersion : PJRT_RawRuntimeAbiVersion {
  explicit WrappedRuntimeAbiVersion(
      std::unique_ptr<PjRtRuntimeAbiVersion> version)
      : abi_version(std::move(version)) {}
  std::unique_ptr<PjRtRuntimeAbiVersion> abi_version;
};

const PJRT_RawRuntimeAbiVersion_FunctionTable kWrappedRuntimeAbiVersionVtable =
    {
        /*struct_size=*/PJRT_RawRuntimeAbiVersion_FunctionTable_STRUCT_SIZE,
        /*instance_size=*/sizeof(WrappedRuntimeAbiVersion),
        /*extension_start=*/nullptr,
        /*destroy=*/
        +[](PJRT_RawRuntimeAbiVersion* abi_version) {
          delete static_cast<WrappedRuntimeAbiVersion*>(abi_version);
        },
        /*platform_id=*/
        +[](const PJRT_RawRuntimeAbiVersion* abi_version) -> uint64_t {
          return static_cast<const WrappedRuntimeAbiVersion*>(abi_version)
              ->abi_version->platform_id();
        },
        /*to_proto=*/
        +[](const PJRT_RawRuntimeAbiVersion* abi_version,
            const char** out_serialized_proto,
            size_t* out_serialized_proto_size, void** out_holder,
            void (** out_deleter)(void* holder)) -> PJRT_Error* {
          absl::StatusOr<PjRtRuntimeAbiVersionProto> proto =
              static_cast<const WrappedRuntimeAbiVersion*>(abi_version)
                  ->abi_version->ToProto();
          if (!proto.ok()) {
            return pjrt::StatusToPjRtError(proto.status());
          }
          auto* serialized = new std::string(proto->SerializeAsString());
          *out_serialized_proto = serialized->data();
          *out_serialized_proto_size = serialized->size();
          *out_holder = serialized;
          *out_deleter =
              +[](void* holder) { delete static_cast<std::string*>(holder); };
          return nullptr;
        },
        /*is_compatible_with_runtime=*/
        +[](const PJRT_RawRuntimeAbiVersion* abi_version,
            const PJRT_RawRuntimeAbiVersion* other_abi_version) -> PJRT_Error* {
          if (other_abi_version == nullptr ||
              other_abi_version->vtable != &kWrappedRuntimeAbiVersionVtable) {
            return pjrt::StatusToPjRtError(absl::InvalidArgumentError(
                "Incompatible PJRT_RawRuntimeAbiVersion implementation."));
          }
          return pjrt::StatusToPjRtError(
              static_cast<const WrappedRuntimeAbiVersion*>(abi_version)
                  ->abi_version->IsCompatibleWith(
                      *static_cast<const WrappedRuntimeAbiVersion*>(
                           other_abi_version)
                           ->abi_version));
        },
};

class CApiRuntimeAbiVersion : public PjRtRuntimeAbiVersion {
 public:
  explicit CApiRuntimeAbiVersion(PJRT_RawRuntimeAbiVersion* c_version)
      : c_version_(c_version) {}
  ~CApiRuntimeAbiVersion() override {
    if (c_version_ != nullptr) {
      c_version_->vtable->destroy(c_version_);
    }
  }

  absl::Status IsCompatibleWith(
      const PjRtRuntimeAbiVersion& runtime_abi_version) const override {
    const auto* other =
        dynamic_cast<const CApiRuntimeAbiVersion*>(&runtime_abi_version);
    if (other == nullptr) {
      return absl::InvalidArgumentError(
          "Incompatible PjRtRuntimeAbiVersion implementation.");
    }
    return pjrt::PjrtErrorToStatus(
        c_version_->vtable->is_compatible_with_runtime(c_version_,
                                                       other->c_version_));
  }

  absl::Status IsCompatibleWith(
      const PjRtExecutableAbiVersion& executable_abi_version) const override {
    return absl::UnimplementedError(
        "IsCompatibleWith(PjRtExecutableAbiVersion) is not supported.");
  }

  absl::StatusOr<PjRtRuntimeAbiVersionProto> ToProto() const override {
    const char* data = nullptr;
    size_t size = 0;
    void* holder = nullptr;
    void (*deleter)(void*) = nullptr;
    PJRT_Error* error = c_version_->vtable->to_proto(c_version_, &data, &size,
                                                     &holder, &deleter);
    if (error != nullptr) {
      return pjrt::PjrtErrorToStatus(error);
    }
    PjRtRuntimeAbiVersionProto proto;
    bool parsed =
        size == 0 || (data != nullptr &&
                      proto.ParseFromString(absl::string_view(data, size)));
    if (deleter != nullptr) {
      deleter(holder);
    }
    if (!parsed) {
      return absl::InternalError("Failed to parse PjRtRuntimeAbiVersionProto.");
    }
    return proto;
  }

  PjRtPlatformId platform_id() const override {
    return c_version_->vtable->platform_id(c_version_);
  }

 private:
  PJRT_RawRuntimeAbiVersion* c_version_;
};

PJRT_CrossHostSendCancelNotifier* MakeCrossHostSendCancelNotifier(
    PjRtCrossHostSendCancelNotifier cb) {
  if (!cb) {
    return nullptr;
  }
  struct Holder : PJRT_CrossHostSendCancelNotifier {
    explicit Holder(PjRtCrossHostSendCancelNotifier fn) : fn(std::move(fn)) {}
    PjRtCrossHostSendCancelNotifier fn;
  };
  static constexpr PJRT_CrossHostSendCancelNotifier_FunctionTable kVtable = {
      /*struct_size=*/
      PJRT_CrossHostSendCancelNotifier_FunctionTable_STRUCT_SIZE,
      /*instance_size=*/sizeof(Holder),
      /*extension_start=*/nullptr,
      /*cancel=*/
      +[](PJRT_CrossHostSendCancelNotifier* notifier,
          const char* serialized_descriptor, size_t serialized_descriptor_size,
          PJRT_Error* reason, PJRT_CrossHostOnCanceledCallback on_canceled,
          void* on_canceled_user_arg) {
        auto* holder = static_cast<Holder*>(notifier);
        std::function<void(absl::Status)> cpp_on_canceled = [](absl::Status) {};
        if (on_canceled != nullptr) {
          cpp_on_canceled = [on_canceled,
                             on_canceled_user_arg](absl::Status status) {
            on_canceled(pjrt::StatusToPjRtError(std::move(status)),
                        on_canceled_user_arg);
          };
        }
        holder->fn(absl::string_view(serialized_descriptor,
                                     serialized_descriptor_size),
                   pjrt::PjrtErrorToStatus(reason), std::move(cpp_on_canceled));
      },
      /*destroy=*/
      +[](PJRT_CrossHostSendCancelNotifier* notifier) {
        delete static_cast<Holder*>(notifier);
      },
  };
  auto* holder = new Holder(std::move(cb));
  holder->vtable = &kVtable;
  return holder;
}

PjRtCrossHostSendCancelNotifier CrossHostSendCancelNotifierFromC(
    PJRT_CrossHostSendCancelNotifier* c_notifier) {
  if (c_notifier == nullptr) {
    return nullptr;
  }
  std::shared_ptr<PJRT_CrossHostSendCancelNotifier> shared_notifier(
      c_notifier,
      [](PJRT_CrossHostSendCancelNotifier* n) { n->vtable->destroy(n); });
  return [shared_notifier = std::move(shared_notifier)](
             absl::string_view serialized_descriptor, absl::Status reason,
             std::function<void(absl::Status)> on_canceled) {
    PJRT_CrossHostOnCanceledCallback c_on_canceled = nullptr;
    void* c_on_canceled_arg = nullptr;
    if (on_canceled) {
      c_on_canceled = +[](PJRT_Error* error, void* user_arg) {
        std::unique_ptr<std::function<void(absl::Status)>> cb(
            static_cast<std::function<void(absl::Status)>*>(user_arg));
        (*cb)(pjrt::PjrtErrorToStatus(error));
      };
      c_on_canceled_arg =
          new std::function<void(absl::Status)>(std::move(on_canceled));
    }
    shared_notifier->vtable->cancel(shared_notifier.get(),
                                    serialized_descriptor.data(),
                                    serialized_descriptor.size(),
                                    pjrt::StatusToPjRtError(std::move(reason)),
                                    c_on_canceled, c_on_canceled_arg);
  };
}

PJRT_CrossHostRecvNotifier* MakeCrossHostRecvNotifier(
    PjRtCrossHostRecvNotifier cb) {
  if (!cb) {
    return nullptr;
  }
  struct Holder : PJRT_CrossHostRecvNotifier {
    explicit Holder(PjRtCrossHostRecvNotifier fn) : fn(std::move(fn)) {}
    PjRtCrossHostRecvNotifier fn;
  };
  static constexpr PJRT_CrossHostRecvNotifier_FunctionTable kVtable = {
      /*struct_size=*/PJRT_CrossHostRecvNotifier_FunctionTable_STRUCT_SIZE,
      /*instance_size=*/sizeof(Holder),
      /*extension_start=*/nullptr,
      /*notify=*/
      +[](PJRT_CrossHostRecvNotifier* notifier,
          const PJRT_CrossHostRecvDescriptors* descriptors,
          size_t num_descriptors,
          PJRT_CrossHostSendCancelNotifier* cancel_notifier) {
        std::unique_ptr<Holder> holder(static_cast<Holder*>(notifier));
        PjRtCrossHostRecvState state;
        state.descriptors.reserve(num_descriptors);
        for (size_t i = 0; i < num_descriptors; ++i) {
          PjRtCrossHostRecvDescriptors d;
          d.serialized_descriptors.reserve(descriptors[i].num_descriptors);
          for (size_t j = 0; j < descriptors[i].num_descriptors; ++j) {
            size_t size = descriptors[i].serialized_descriptor_sizes[j];
            if (size > 0) {
              d.serialized_descriptors.emplace_back(
                  descriptors[i].serialized_descriptors[j], size);
            } else {
              d.serialized_descriptors.emplace_back();
            }
          }
          state.descriptors.push_back(std::move(d));
        }
        state.cancel_notifier =
            CrossHostSendCancelNotifierFromC(cancel_notifier);
        holder->fn(std::move(state));
      },
      /*notify_error=*/
      +[](PJRT_CrossHostRecvNotifier* notifier, PJRT_Error* error) {
        std::unique_ptr<Holder> holder(static_cast<Holder*>(notifier));
        absl::Status status =
            error != nullptr ? pjrt::PjrtErrorToStatus(error)
                             : absl::InternalError(
                                   "CrossHostRecvNotifier received null error");
        holder->fn(std::move(status));
      },
      /*destroy=*/
      +[](PJRT_CrossHostRecvNotifier* notifier) {
        delete static_cast<Holder*>(notifier);
      },
  };
  auto* holder = new Holder(std::move(cb));
  holder->vtable = &kVtable;
  return holder;
}

PjRtCrossHostRecvNotifier CrossHostRecvNotifierFromC(
    PJRT_CrossHostRecvNotifier* c_notifier) {
  if (c_notifier == nullptr) {
    return nullptr;
  }
  struct Holder {
    explicit Holder(PJRT_CrossHostRecvNotifier* n) : raw(n) {}
    ~Holder() {
      if (raw != nullptr) {
        raw->vtable->destroy(raw);
      }
    }
    PJRT_CrossHostRecvNotifier* raw;
  };
  auto holder = std::make_shared<Holder>(c_notifier);
  return [holder =
              std::move(holder)](absl::StatusOr<PjRtCrossHostRecvState> state) {
    PJRT_CrossHostRecvNotifier* raw = std::exchange(holder->raw, nullptr);
    if (raw == nullptr) {
      return;
    }
    if (!state.ok()) {
      raw->vtable->notify_error(raw, pjrt::StatusToPjRtError(state.status()));
      return;
    }
    std::vector<std::vector<const char*>> ptr_storage;
    std::vector<std::vector<size_t>> size_storage;
    std::vector<PJRT_CrossHostRecvDescriptors> c_descriptors;
    ptr_storage.reserve(state->descriptors.size());
    size_storage.reserve(state->descriptors.size());
    c_descriptors.reserve(state->descriptors.size());
    for (const PjRtCrossHostRecvDescriptors& d : state->descriptors) {
      std::vector<const char*> ptrs;
      std::vector<size_t> sizes;
      ptrs.reserve(d.serialized_descriptors.size());
      sizes.reserve(d.serialized_descriptors.size());
      for (const std::string& s : d.serialized_descriptors) {
        ptrs.push_back(s.data());
        sizes.push_back(s.size());
      }
      PJRT_CrossHostRecvDescriptors c_d{};
      c_d.struct_size = PJRT_CrossHostRecvDescriptors_STRUCT_SIZE;
      c_d.serialized_descriptors = ptrs.data();
      c_d.serialized_descriptor_sizes = sizes.data();
      c_d.num_descriptors = ptrs.size();
      ptr_storage.push_back(std::move(ptrs));
      size_storage.push_back(std::move(sizes));
      c_descriptors.push_back(c_d);
    }
    PJRT_CrossHostSendCancelNotifier* c_cancel =
        MakeCrossHostSendCancelNotifier(std::move(state->cancel_notifier));
    raw->vtable->notify(raw, c_descriptors.data(), c_descriptors.size(),
                        c_cancel);
  };
}

}  // namespace

const PJRT_ExecutableLoadState_FunctionTable
    PjRtExecutableLoadState::kLoadStateVtable = {
        /*struct_size=*/PJRT_ExecutableLoadState_FunctionTable_STRUCT_SIZE,
        /*instance_size=*/PJRT_ExecutableLoadState_STRUCT_SIZE,
        /*extension_start=*/nullptr,
        /*inc_ref=*/
        +[](PJRT_ExecutableLoadState* load_state) {
          static_cast<PjRtExecutableLoadState*>(load_state)->AddRef();
        },
        /*dec_ref=*/
        +[](PJRT_ExecutableLoadState* load_state) {
          static_cast<PjRtExecutableLoadState*>(load_state)->DropRef();
        },
        /*delete_load_state=*/
        +[](PJRT_ExecutableLoadState* load_state) {
          static_cast<PjRtExecutableLoadState*>(load_state)->Delete();
        },
        /*is_deleted=*/
        +[](const PJRT_ExecutableLoadState* load_state) -> bool {
          return static_cast<const PjRtExecutableLoadState*>(load_state)
              ->IsDeleted();
        },
        /*clear_execution_state=*/
        +[](PJRT_ExecutableLoadState* load_state) -> PJRT_Error* {
          return pjrt::StatusToPjRtError(
              static_cast<PjRtExecutableLoadState*>(load_state)
                  ->ClearExecutionState());
        },
        /*preload=*/
        +[](PJRT_ExecutableLoadState* load_state,
            PJRT_Executable* executable) -> PJRT_Error* {
          return pjrt::StatusToPjRtError(
              static_cast<PjRtExecutableLoadState*>(load_state)
                  ->Preload(PjRtExecutableInterface::FromC(executable)));
        },
        /*setup_multi_slice_config=*/
        +[](const PJRT_ExecutableLoadState* load_state,
            PJRT_Executable* executable,
            const PJRT_MultiSlice_Config* multi_slice_config) -> PJRT_Error* {
          return pjrt::StatusToPjRtError(
              static_cast<const PjRtExecutableLoadState*>(load_state)
                  ->SetupMultiSliceConfig(
                      PjRtExecutableInterface::FromC(executable),
                      MultiSliceConfigInterface::FromC(multi_slice_config)));
        },
};

PjRtExecutableLoadState::PjRtExecutableLoadState() {
  vtable = &kLoadStateVtable;
}

void PjRtExecutableLoadStateInterface::AddRef() { vtable->inc_ref(this); }

void PjRtExecutableLoadStateInterface::DropRef() { vtable->dec_ref(this); }

void PjRtExecutableLoadStateInterface::Delete() {
  vtable->delete_load_state(this);
}

bool PjRtExecutableLoadStateInterface::IsDeleted() const {
  return vtable->is_deleted(this);
}

absl::Status PjRtExecutableLoadStateInterface::ClearExecutionState() {
  return pjrt::PjrtErrorToStatus(vtable->clear_execution_state(this));
}

absl::Status PjRtExecutableLoadStateInterface::Preload(
    PjRtExecutableInterface* executable) {
  return pjrt::PjrtErrorToStatus(vtable->preload(this, executable));
}

absl::Status PjRtExecutableLoadStateInterface::SetupMultiSliceConfig(
    PjRtExecutableInterface* executable,
    const MultiSliceConfigInterface* multi_slice_config) const {
  return pjrt::PjrtErrorToStatus(
      vtable->setup_multi_slice_config(this, executable, multi_slice_config));
}

absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>>
PjRtExecutableLoadStateInterface::LoadRawExecutable(
    tsl::AsyncValueRef<PjRtExecutable> executable,
    const ExecuteOptions& options, size_t host_callback_idx, xla::RunId run_id,
    DeviceAndAssignment device_and_assign, int attempt) {
  if (auto* cpp = down_cast<PjRtExecutableLoadState>()) {
    return cpp->LoadRawExecutable(std::move(executable), options,
                                  host_callback_idx, run_id,
                                  std::move(device_and_assign), attempt);
  }
  return absl::UnimplementedError("LoadRawExecutable is not supported.");
}

void PjRtOnceCallbackDeleter::operator()(PjRtOnceCallbackInterface* cb) const {
  if (cb != nullptr) {
    cb->vtable->destroy(cb);
  }
}

PjRtOnceCallbackRef MakeOnceCallback(absl::AnyInvocable<void() &&> cb) {
  if (!cb) {
    return nullptr;
  }
  struct Holder : PjRtOnceCallbackInterface {
    explicit Holder(absl::AnyInvocable<void() &&> fn) : fn(std::move(fn)) {}
    absl::AnyInvocable<void() &&> fn;
  };
  static constexpr PJRT_OnceCallback_FunctionTable kVtable = {
      /*struct_size=*/PJRT_OnceCallback_FunctionTable_STRUCT_SIZE,
      /*instance_size=*/sizeof(Holder),
      /*extension_start=*/nullptr,
      /*invoke=*/
      +[](PJRT_OnceCallback* callback) {
        std::unique_ptr<Holder> holder(static_cast<Holder*>(callback));
        std::move(holder->fn)();
      },
      /*destroy=*/
      +[](PJRT_OnceCallback* callback) {
        delete static_cast<Holder*>(callback);
      },
  };
  auto holder = std::make_unique<Holder>(std::move(cb));
  holder->vtable = &kVtable;
  return holder;
}

void PjRtOnceCallbackInterface::Invoke(PjRtOnceCallbackRef cb) {
  if (PJRT_OnceCallback* raw = cb.release()) {
    raw->vtable->invoke(raw);
  }
}

absl::AnyInvocable<void() &&> ToAnyInvocable(PjRtOnceCallbackRef cb) {
  if (!cb) {
    return nullptr;
  }
  return [cb = std::move(cb)]() mutable {
    PjRtOnceCallbackInterface::Invoke(std::move(cb));
  };
}

void PjRtFulfillAliasRawBufferCallbackDeleter::operator()(
    PjRtFulfillAliasRawBufferCallbackInterface* cb) const {
  if (cb != nullptr) {
    cb->vtable->destroy(cb);
  }
}

PjRtFulfillAliasRawBufferCallbackRef MakeFulfillAliasRawBufferCallback(
    absl::AnyInvocable<absl::Status(absl::StatusOr<PjRtRawBufferRef>) &&> cb) {
  if (!cb) {
    return nullptr;
  }
  struct Holder : PjRtFulfillAliasRawBufferCallbackInterface {
    explicit Holder(
        absl::AnyInvocable<absl::Status(absl::StatusOr<PjRtRawBufferRef>) &&>
            fn)
        : fn(std::move(fn)) {}
    absl::AnyInvocable<absl::Status(absl::StatusOr<PjRtRawBufferRef>) &&> fn;
  };
  static constexpr PJRT_FulfillAliasRawBufferCallback_FunctionTable kVtable = {
      /*struct_size=*/
      PJRT_FulfillAliasRawBufferCallback_FunctionTable_STRUCT_SIZE,
      /*instance_size=*/sizeof(Holder),
      /*extension_start=*/nullptr,
      /*fulfill_buffer=*/
      +[](PJRT_FulfillAliasRawBufferCallback* callback,
          PJRT_RawBuffer* buffer) -> PJRT_Error* {
        std::unique_ptr<Holder> holder(static_cast<Holder*>(callback));
        if (buffer == nullptr) {
          absl::Status status = absl::InvalidArgumentError(
              "Raw buffer passed to fulfill_buffer is null");
          std::move(holder->fn)(status).IgnoreError();
          return pjrt::StatusToPjRtError(status);
        }
        return pjrt::StatusToPjRtError(
            std::move(holder->fn)(RawBufferFromC(buffer)));
      },
      /*fulfill_error=*/
      +[](PJRT_FulfillAliasRawBufferCallback* callback, PJRT_Error* error) {
        std::unique_ptr<Holder> holder(static_cast<Holder*>(callback));
        absl::Status status = pjrt::PjrtErrorToStatus(error);
        if (status.ok()) {
          status =
              absl::InternalError("fulfill_error called with null PJRT_Error");
        }
        std::move(holder->fn)(std::move(status)).IgnoreError();
      },
      /*destroy=*/
      +[](PJRT_FulfillAliasRawBufferCallback* callback) {
        delete static_cast<Holder*>(callback);
      },
  };
  auto holder = std::make_unique<Holder>(std::move(cb));
  holder->vtable = &kVtable;
  return holder;
}

absl::Status PjRtFulfillAliasRawBufferCallbackInterface::FulfillBuffer(
    PjRtFulfillAliasRawBufferCallbackRef cb, PjRtRawBufferRef buffer) {
  PJRT_FulfillAliasRawBufferCallback* raw = cb.release();
  if (raw == nullptr) {
    return absl::InternalError("FulfillAliasRawBufferCallback is null");
  }
  if (buffer == nullptr) {
    auto status = absl::InvalidArgumentError(
        "Raw buffer passed to FulfillBuffer is null");
    raw->vtable->fulfill_error(raw, pjrt::StatusToPjRtError(status));
    return status;
  }
  return pjrt::PjrtErrorToStatus(
      raw->vtable->fulfill_buffer(raw, std::move(buffer).release()));
}

void PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
    PjRtFulfillAliasRawBufferCallbackRef cb, absl::Status error) {
  if (PJRT_FulfillAliasRawBufferCallback* raw = cb.release()) {
    if (error.ok()) {
      error = absl::InternalError("FulfillError called with OK status");
    }
    raw->vtable->fulfill_error(raw, pjrt::StatusToPjRtError(error));
  }
}

namespace {

struct WrappedAsyncWorkRunner : PjRtAsyncWorkRunnerInterface {
  explicit WrappedAsyncWorkRunner(AsyncWorkRunner* runner) : runner(runner) {}
  AsyncWorkRunner* runner;
};

struct WrappedHostMemoryAllocator : PjRtHostMemoryAllocatorInterface {
  explicit WrappedHostMemoryAllocator(HostMemoryAllocator* allocator)
      : allocator(allocator) {}
  HostMemoryAllocator* allocator;
};

const PJRT_AsyncWorkRunner_FunctionTable kWrappedAsyncWorkRunnerVtable = {
    /*struct_size=*/PJRT_AsyncWorkRunner_FunctionTable_STRUCT_SIZE,
    /*instance_size=*/sizeof(WrappedAsyncWorkRunner),
    /*extension_start=*/nullptr,
    /*destroy=*/
    +[](PJRT_AsyncWorkRunner* runner) {
      delete static_cast<WrappedAsyncWorkRunner*>(runner);
    },
    /*execute=*/
    +[](PJRT_AsyncWorkRunner* runner, PJRT_OnceCallback* task) {
      if (task == nullptr) {
        return;
      }
      static_cast<WrappedAsyncWorkRunner*>(runner)->runner->Execute(
          ToAnyInvocable(PjRtOnceCallbackRef(
              static_cast<PjRtOnceCallbackInterface*>(task))));
    },
};

const PJRT_HostMemoryAllocator_FunctionTable kWrappedHostMemoryAllocatorVtable =
    {
        /*struct_size=*/PJRT_HostMemoryAllocator_FunctionTable_STRUCT_SIZE,
        /*instance_size=*/sizeof(WrappedHostMemoryAllocator),
        /*extension_start=*/nullptr,
        /*destroy=*/
        +[](PJRT_HostMemoryAllocator* allocator) {
          delete static_cast<WrappedHostMemoryAllocator*>(allocator);
        },
        /*allocate=*/
        +[](PJRT_HostMemoryAllocator* allocator, size_t size,
            const PJRT_HostMemoryAllocateOptions* c_options,
            void (** out_deleter)(void* ptr, void* arg),
            void** out_deleter_arg) -> void* {
          if (out_deleter == nullptr || out_deleter_arg == nullptr) {
            return nullptr;
          }
          HostMemoryAllocator* cpp_alloc =
              static_cast<WrappedHostMemoryAllocator*>(allocator)->allocator;
          if (cpp_alloc == nullptr) {
            return nullptr;
          }
          HostMemoryAllocator::AllocateOptions options;
          if (c_options != nullptr) {
            if (c_options->struct_size >=
                PJRT_STRUCT_SIZE(PJRT_HostMemoryAllocateOptions, numa_node)) {
              options.numa_node = c_options->numa_node;
            }
            if (c_options->struct_size >=
                    PJRT_STRUCT_SIZE(PJRT_HostMemoryAllocateOptions,
                                     local_device_id) &&
                c_options->has_local_device_id) {
              options.local_device_id =
                  LocalDeviceId(c_options->local_device_id);
            }
          }
          HostMemoryAllocator::OwnedPtr ptr =
              cpp_alloc->Allocate(size, options);
          if (ptr == nullptr) {
            return nullptr;
          }
          HostMemoryAllocator::Deleter deleter = ptr.get_deleter();
          *out_deleter = deleter.deleter;
          *out_deleter_arg = deleter.arg;
          return ptr.release();
        },
};

}  // namespace

void PjRtAsyncWorkRunnerDeleter::operator()(
    PjRtAsyncWorkRunnerInterface* runner) const {
  if (runner != nullptr) {
    runner->vtable->destroy(runner);
  }
}

void PjRtHostMemoryAllocatorDeleter::operator()(
    PjRtHostMemoryAllocatorInterface* allocator) const {
  if (allocator != nullptr) {
    allocator->vtable->destroy(allocator);
  }
}

void PjRtAsyncWorkRunnerInterface::Execute(PjRtOnceCallbackRef task) {
  vtable->execute(this, task.release());
}

AsyncWorkRunner* PjRtAsyncWorkRunnerInterface::AsAsyncWorkRunner() const {
  if (vtable != &kWrappedAsyncWorkRunnerVtable) {
    return nullptr;
  }
  return static_cast<const WrappedAsyncWorkRunner*>(this)->runner;
}

PjRtAsyncWorkRunnerRef WrapAsyncWorkRunner(AsyncWorkRunner* runner) {
  if (runner == nullptr) {
    return nullptr;
  }
  auto wrapped = std::make_unique<WrappedAsyncWorkRunner>(runner);
  wrapped->vtable = &kWrappedAsyncWorkRunnerVtable;
  return wrapped;
}

HostMemoryAllocator::OwnedPtr PjRtHostMemoryAllocatorInterface::Allocate(
    size_t size, const HostMemoryAllocator::AllocateOptions& options) {
  PJRT_HostMemoryAllocateOptions c_options{};
  c_options.struct_size = PJRT_HostMemoryAllocateOptions_STRUCT_SIZE;
  c_options.numa_node = options.numa_node;
  if (options.local_device_id.has_value()) {
    c_options.has_local_device_id = true;
    c_options.local_device_id = options.local_device_id->value();
  }
  void (*deleter)(void*, void*) = nullptr;
  void* deleter_arg = nullptr;
  void* ptr = vtable->allocate(this, size, &c_options, &deleter, &deleter_arg);
  if (ptr == nullptr) {
    return nullptr;
  }
  if (deleter == nullptr) {
    LOG(FATAL) << "PJRT_HostMemoryAllocator::allocate returned non-null "
                  "pointer with null deleter.";
  }
  return HostMemoryAllocator::OwnedPtr(
      static_cast<uint8_t*>(ptr),
      HostMemoryAllocator::Deleter{deleter, deleter_arg});
}

HostMemoryAllocator* PjRtHostMemoryAllocatorInterface::AsHostMemoryAllocator()
    const {
  if (vtable != &kWrappedHostMemoryAllocatorVtable) {
    return nullptr;
  }
  return static_cast<const WrappedHostMemoryAllocator*>(this)->allocator;
}

PjRtHostMemoryAllocatorRef WrapHostMemoryAllocator(
    HostMemoryAllocator* allocator) {
  if (allocator == nullptr) {
    return nullptr;
  }
  auto wrapped = std::make_unique<WrappedHostMemoryAllocator>(allocator);
  wrapped->vtable = &kWrappedHostMemoryAllocatorVtable;
  return wrapped;
}

void PjRtRawClientDeleter::operator()(PjRtRawClientInterface* client) const {
  if (client != nullptr) {
    client->vtable->destroy(client);
  }
}

namespace {

PJRT_RawClient_CrossHostTransfers_Extension
    kRawClientCrossHostTransfersExtension = {
        /*base=*/{
            /*struct_size=*/
            PJRT_RawClient_CrossHostTransfers_Extension_STRUCT_SIZE,
            /*type=*/PJRT_Extension_Type_CrossHostTransfers,
            /*next=*/nullptr,
        },
        /*cross_host_receive_buffers_into=*/
        +[](PJRT_RawClient* client, PJRT_RawBuffer* const* buffers,
            size_t num_buffers, PJRT_CrossHostRecvNotifier* notifier,
            const PJRT_DeviceEvent* transfer_dependencies,
            size_t num_transfer_dependencies,
            PJRT_DeviceEventVector* out_events) -> PJRT_Error* {
          absl::InlinedVector<PjRtRawBufferRef, 4> cpp_buffers;
          cpp_buffers.reserve(num_buffers);
          for (size_t i = 0; i < num_buffers; ++i) {
            cpp_buffers.push_back(
                buffers[i] != nullptr
                    ? tsl::FormRef(
                          static_cast<PjRtRawBufferInterface*>(buffers[i]))
                    : PjRtRawBufferRef());
          }
          auto result =
              static_cast<PjRtRawClient*>(client)->CrossHostReceiveBuffersInto(
                  cpp_buffers, CrossHostRecvNotifierFromC(notifier),
                  PjRtDeviceEventSpan(transfer_dependencies,
                                      num_transfer_dependencies));
          if (!result.ok()) {
            return pjrt::StatusToPjRtError(result.status());
          }
          *out_events = std::move(*result).ReleaseToC();
          return nullptr;
        },
        /*cross_host_transfer_buffers=*/
        +[](PJRT_RawClient* client,
            PJRT_DeviceEventVector* transfer_dependencies,
            const PJRT_CrossHostTransferSpec* transfer_specs,
            size_t num_transfer_specs,
            PJRT_DeviceEventVector* out_events) -> PJRT_Error* {
          PjRtDeviceEventRefVector cpp_deps;
          if (transfer_dependencies != nullptr) {
            cpp_deps =
                PjRtDeviceEventRefVector::MoveFromC(transfer_dependencies);
          }
          std::vector<PjRtRawClientInterface::CrossHostTransferSpec> cpp_specs;
          cpp_specs.reserve(num_transfer_specs);
          for (size_t i = 0; i < num_transfer_specs; ++i) {
            PjRtRawClientInterface::CrossHostTransferSpec spec;
            spec.src_global_device_id =
                GlobalDeviceId(transfer_specs[i].src_global_device_id);
            spec.dst_global_device_id =
                GlobalDeviceId(transfer_specs[i].dst_global_device_id);
            spec.raw_buffer = RawBufferFromC(transfer_specs[i].raw_buffer);
            if (transfer_specs[i].has_incarnations) {
              spec.incarnations = std::array<IncarnationId, 2>{
                  IncarnationId(transfer_specs[i].src_incarnation),
                  IncarnationId(transfer_specs[i].dst_incarnation)};
            }
            cpp_specs.push_back(std::move(spec));
          }
          auto result =
              static_cast<PjRtRawClient*>(client)->CrossHostTransferBuffers(
                  std::move(cpp_deps), std::move(cpp_specs));
          if (!result.ok()) {
            return pjrt::StatusToPjRtError(result.status());
          }
          *out_events = std::move(*result).ReleaseToC();
          return nullptr;
        },
};

}  // namespace

const PJRT_RawClient_FunctionTable PjRtRawClient::kRawClientVtable = {
    /*struct_size=*/PJRT_RawClient_FunctionTable_STRUCT_SIZE,
    /*instance_size=*/PJRT_RawClient_STRUCT_SIZE,
    /*extension_start=*/&kRawClientCrossHostTransfersExtension.base,
    /*destroy=*/
    +[](PJRT_RawClient* client) { delete static_cast<PjRtRawClient*>(client); },
    /*quiesce=*/
    +[](PJRT_RawClient* client) {
      static_cast<PjRtRawClient*>(client)->Quiesce();
    },
    /*should_create_async_allocation_event=*/
    +[](const PJRT_RawClient* client, int memory_kind_id) -> bool {
      return static_cast<const PjRtRawClient*>(client)
          ->ShouldCreateAsyncAllocationEvent(memory_kind_id);
    },
    /*dma_map=*/
    +[](PJRT_RawClient* client, void* data, size_t size) -> PJRT_Error* {
      return pjrt::StatusToPjRtError(
          static_cast<PjRtRawClient*>(client)->DmaMap(data, size));
    },
    /*dma_unmap=*/
    +[](PJRT_RawClient* client, void* data) -> PJRT_Error* {
      return pjrt::StatusToPjRtError(
          static_cast<PjRtRawClient*>(client)->DmaUnmap(data));
    },
    /*is_dma_mapped=*/
    +[](const PJRT_RawClient* client, const void* data,
        int64_t transfer_size) -> bool {
      return static_cast<const PjRtRawClient*>(client)->IsDmaMapped(
          data, transfer_size);
    },
    /*get_numa_node=*/
    +[](const PJRT_RawClient* client, int32_t local_device_id) -> int {
      return static_cast<const PjRtRawClient*>(client)->GetNumaNode(
          LocalDeviceId(local_device_id));
    },
    /*get_device_address_alignment=*/
    +[](const PJRT_RawClient* client, size_t* out_alignment) -> PJRT_Error* {
      auto result = static_cast<const PjRtRawClient*>(client)
                        ->GetDeviceAddressAlignment();
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_alignment = *result;
      return nullptr;
    },
    /*get_dma_host_alignment=*/
    +[](const PJRT_RawClient* client) -> size_t {
      return static_cast<const PjRtRawClient*>(client)->GetDmaHostAlignment();
    },
    /*get_dma_size_alignment=*/
    +[](const PJRT_RawClient* client, size_t* out_alignment) -> bool {
      std::optional<size_t> alignment =
          static_cast<const PjRtRawClient*>(client)->GetDmaSizeAlignment();
      if (!alignment.has_value()) {
        return false;
      }
      *out_alignment = *alignment;
      return true;
    },
    /*call_oom_handlers=*/
    +[](const PJRT_RawClient* client) {
      static_cast<const PjRtRawClient*>(client)->CallOomHandlers();
    },
    /*record_memory_stats=*/
    +[](PJRT_RawClient* client) {
      static_cast<PjRtRawClient*>(client)->RecordMemoryStats();
    },
    /*record_linearize_bytes=*/
    +[](PJRT_RawClient* client, bool is_h2d, size_t bytes) {
      static_cast<PjRtRawClient*>(client)->RecordLinearizeBytes(is_h2d, bytes);
    },
    /*get_stream_for_external_ready_events=*/
    +[](const PJRT_RawClient* client, int32_t local_device_id,
        intptr_t* out_stream) -> PJRT_Error* {
      auto result =
          static_cast<const PjRtRawClient*>(client)
              ->GetStreamForExternalReadyEvents(LocalDeviceId(local_device_id));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_stream = *result;
      return nullptr;
    },
    /*clear_memory_stats=*/
    +[](PJRT_RawClient* client, int32_t local_device_id) -> PJRT_Error* {
      return pjrt::StatusToPjRtError(
          static_cast<PjRtRawClient*>(client)->ClearMemoryStats(
              LocalDeviceId(local_device_id)));
    },
    /*allocate_raw_buffer_for_execute=*/
    +[](PJRT_RawClient* client, PJRT_Memory* memory_space,
        size_t on_device_bytes_count, bool retry_on_oom,
        PJRT_RawBuffer** out_buffer) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawClient*>(client)->AllocateRawBufferForExecute(
              memory_space, on_device_bytes_count, retry_on_oom);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_buffer = std::move(*result).release();
      return nullptr;
    },
    /*allocate_raw_buffers_for_execute=*/
    +[](PJRT_RawClient* client, PJRT_Memory* memory_space,
        const size_t* on_device_bytes_counts, size_t num_buffers,
        bool retry_on_oom, PJRT_RawBuffer** out_buffers) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawClient*>(client)->AllocateRawBuffersForExecute(
              memory_space,
              absl::MakeConstSpan(on_device_bytes_counts, num_buffers),
              retry_on_oom);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      for (size_t i = 0; i < result->size(); ++i) {
        out_buffers[i] = std::move((*result)[i]).release();
      }
      return nullptr;
    },
    /*create_linked_event_promise=*/
    +[](PJRT_RawClient* client, int32_t local_device_id, int memory_kind_id,
        const char* debug_info, size_t debug_info_size,
        PJRT_DeviceEventPromise** out_promise,
        PJRT_DeviceEvent* out_event) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawClient*>(client)->CreateLinkedEventPromise(
              LocalDeviceId(local_device_id), memory_kind_id,
              absl::string_view(debug_info, debug_info_size));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_promise = std::move(result->first).release();
      *out_event = std::move(result->second).release().ToC();
      return nullptr;
    },
    /*create_device_event_for_stream=*/
    +[](PJRT_RawClient* client, int32_t local_device_id, intptr_t stream,
        PJRT_DeviceEvent* out_event) -> PJRT_Error* {
      auto result =
          static_cast<PjRtRawClient*>(client)->CreateDeviceEventForStream(
              LocalDeviceId(local_device_id), stream);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_event = std::move(*result).release().ToC();
      return nullptr;
    },
    /*update_global_process_info=*/
    +[](PJRT_RawClient* client, const PJRT_ProcessInfo* process_infos,
        size_t num_process_infos) {
      std::vector<xla::coordination::TaskInfo> infos;
      infos.reserve(num_process_infos);
      for (size_t i = 0; i < num_process_infos; ++i) {
        const PJRT_ProcessInfo& p = process_infos[i];
        xla::coordination::TaskInfo info;
        info.set_task_id(p.task_id);
        info.set_incarnation(p.incarnation_id);
        info.set_state(pjrt::PjRtProcessStateToTaskState(p.state));
        info.set_error_code(p.error_code);
        if (p.error_message != nullptr && p.error_message_size > 0) {
          info.set_error_message(
              absl::string_view(p.error_message, p.error_message_size));
        }
        infos.push_back(std::move(info));
      }
      static_cast<PjRtRawClient*>(client)->UpdateGlobalProcessInfo(
          absl::MakeSpan(infos));
    },
    /*poison_execution=*/
    +[](PJRT_RawClient* client, int32_t local_device_id, int32_t launch_id,
        PJRT_Error* error, bool* out_poisoned) -> PJRT_Error* {
      auto result = static_cast<PjRtRawClient*>(client)->PoisonExecution(
          LocalDeviceId(local_device_id), launch_id,
          pjrt::PjrtErrorToStatus(error));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_poisoned = *result;
      return nullptr;
    },
    /*can_recover_donation=*/
    +[](const PJRT_RawClient* client, PJRT_Error* error) -> bool {
      return static_cast<const PjRtRawClient*>(client)->CanRecoverDonation(
          pjrt::PjrtErrorToStatus(error));
    },
    /*wait_on_stream=*/
    +[](PJRT_RawClient* client, int32_t local_device_id, PJRT_DeviceEvent event,
        intptr_t stream) -> PJRT_Error* {
      return pjrt::StatusToPjRtError(
          static_cast<PjRtRawClient*>(client)->WaitOnStream(
              LocalDeviceId(local_device_id),
              PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(event)), stream));
    },
    /*get_allocator_stats=*/
    +[](const PJRT_RawClient* client, int32_t local_device_id,
        PJRT_Device_MemoryStats_Args* out_stats) -> PJRT_Error* {
      auto result =
          static_cast<const PjRtRawClient*>(client)->GetAllocatorStats(
              LocalDeviceId(local_device_id));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      pjrt::PopulatePjRtDeviceMemoryStats(*result, out_stats);
      return nullptr;
    },
    /*import_foreign_memory=*/
    +[](PJRT_RawClient* client, PJRT_Memory* memory_space, void* device_ptr,
        size_t size, PJRT_OnceCallback* on_delete_callback, bool is_mutable,
        PJRT_RawBuffer** out_buffer) -> PJRT_Error* {
      auto result = static_cast<PjRtRawClient*>(client)->ImportForeignMemory(
          memory_space, device_ptr, size,
          PjRtOnceCallbackRef(
              static_cast<PjRtOnceCallbackInterface*>(on_delete_callback)),
          is_mutable);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_buffer = std::move(*result).release();
      return nullptr;
    },
    /*allocate_raw_buffer=*/
    +[](PJRT_RawClient* client, PJRT_Memory* memory_space,
        size_t on_device_bytes_count, bool retry_on_oom,
        PJRT_DeviceEvent allocate_after,
        PJRT_RawBuffer** out_buffer) -> PJRT_Error* {
      auto result = static_cast<PjRtRawClient*>(client)->AllocateRawBuffer(
          memory_space, on_device_bytes_count, retry_on_oom,
          PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(allocate_after)));
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_buffer = std::move(*result).release();
      return nullptr;
    },
    /*launch_on_device=*/
    +[](const PJRT_RawClient* client, int32_t local_device_id,
        PJRT_OnceCallback* execute_fn) {
      static_cast<const PjRtRawClient*>(client)->LaunchOnDevice(
          LocalDeviceId(local_device_id),
          PjRtOnceCallbackRef(
              static_cast<PjRtOnceCallbackInterface*>(execute_fn)));
    },
    /*create_raw_buffer_channel=*/
    +[](PJRT_RawClient* client, PJRT_Memory* memory_space,
        size_t on_device_bytes_count, PJRT_RawBuffer** out_buffer,
        PJRT_FulfillAliasRawBufferCallback** out_fulfill_callback)
        -> PJRT_Error* {
      auto result = static_cast<PjRtRawClient*>(client)->CreateRawBufferChannel(
          memory_space, on_device_bytes_count);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_buffer = std::move(result->first).release();
      *out_fulfill_callback = result->second.release();
      return nullptr;
    },
    /*make_load_state=*/
    +[](PJRT_RawClient* client, const PJRT_LoadOptions* c_options,
        PJRT_ExecutableLoadState** out_load_state) -> PJRT_Error* {
      LoadOptions load_options;
      if (c_options != nullptr) {
        if (c_options->computation_origin != nullptr) {
          load_options.computation_origin = PjRtDeviceDimensions(
              absl::MakeConstSpan(c_options->computation_origin,
                                  c_options->computation_origin_size));
        }
        if (c_options->multi_slice_config != nullptr) {
          load_options.multi_slice_config =
              MultiSliceConfigInterface::FromC(c_options->multi_slice_config)
                  ->down_cast<MultiSliceConfig>();
          if (load_options.multi_slice_config == nullptr) {
            return pjrt::StatusToPjRtError(absl::UnimplementedError(
                "Foreign PJRT_MultiSlice_Config is not yet supported."));
          }
        }
      }
      auto result =
          static_cast<PjRtRawClient*>(client)->MakeLoadState(load_options);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_load_state = std::move(*result).release();
      return nullptr;
    },
    /*should_retry_on_oom=*/
    +[](PJRT_RawClient* client, int attempts, int32_t local_device_id,
        PJRT_ExecutableLoadState* load_state,
        PJRT_Error* prepare_status) -> bool {
      return static_cast<PjRtRawClient*>(client)->ShouldRetryOnOom(
          attempts, LocalDeviceId(local_device_id),
          static_cast<PjRtExecutableLoadStateInterface*>(load_state),
          pjrt::PjrtErrorToStatus(prepare_status));
    },
    /*get_async_work_runner=*/
    +[](const PJRT_RawClient* client) -> PJRT_AsyncWorkRunner* {
      return static_cast<const PjRtRawClient*>(client)->c_async_work_runner();
    },
    /*get_host_memory_allocator=*/
    +[](const PJRT_RawClient* client) -> PJRT_HostMemoryAllocator* {
      return static_cast<const PjRtRawClient*>(client)
          ->c_host_memory_allocator();
    },
    /*runtime_abi_version=*/
    +[](const PJRT_RawClient* client,
        PJRT_RawRuntimeAbiVersion** out_version) -> PJRT_Error* {
      absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>> result =
          static_cast<const PjRtRawClient*>(client)->RuntimeAbiVersion();
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      if (*result == nullptr) {
        *out_version = nullptr;
        return nullptr;
      }
      auto* wrapped = new WrappedRuntimeAbiVersion(std::move(*result));
      wrapped->vtable = &kWrappedRuntimeAbiVersionVtable;
      *out_version = wrapped;
      return nullptr;
    },
    /*translate_subslice_device_id=*/
    +[](const PJRT_RawClient* client, int64_t subslice_device_id,
        const PJRT_Executable* executable, const int32_t* computation_origin,
        size_t computation_origin_size,
        int32_t* out_global_device_id) -> PJRT_Error* {
      PjRtDeviceDimensions origin(
          computation_origin_size > 0
              ? absl::MakeConstSpan(computation_origin, computation_origin_size)
              : absl::Span<const int32_t>());
      absl::StatusOr<GlobalDeviceId> result =
          static_cast<const PjRtRawClient*>(client)->TranslateSubsliceDeviceId(
              subslice_device_id, PjRtExecutableInterface::FromC(executable),
              origin);
      if (!result.ok()) {
        return pjrt::StatusToPjRtError(result.status());
      }
      *out_global_device_id = result->value();
      return nullptr;
    },
};

PjRtRawClient::PjRtRawClient() { vtable = &kRawClientVtable; }

absl::StatusOr<absl::InlinedVector<PjRtRawBufferRef, 4>>
PjRtRawClient::AllocateRawBuffersForExecute(
    PJRT_Memory* memory_space, absl::Span<const size_t> on_device_bytes_counts,
    bool retry_on_oom) {
  const tsl::profiler::MemoryDebugAnnotation outer_anno =
      tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
  absl::InlinedVector<PjRtRawBufferRef, 4> buffers;
  buffers.reserve(on_device_bytes_counts.size());
  for (size_t i = 0; i < on_device_bytes_counts.size(); ++i) {
    std::optional<tsl::profiler::ScopedMemoryDebugAnnotation> anno;
    if (outer_anno.pending_shape_func != nullptr) {
      anno.emplace("dummy", outer_anno.pending_region_type,
                   outer_anno.pending_data_type, [&outer_anno, i](size_t) {
                     return outer_anno.pending_shape_func(i);
                   });
    }
    ABSL_ASSIGN_OR_RETURN(
        PjRtRawBufferRef buffer,
        AllocateRawBufferForExecute(memory_space, on_device_bytes_counts[i],
                                    retry_on_oom));
    buffers.push_back(std::move(buffer));
  }
  return buffers;
}

void PjRtRawClient::ScheduleRemoteSend(
    LocalDeviceId local_device_id, int memory_kind_id,
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventRefVector definition_events,
    PjRtDeviceEventPromiseRef usage_event_promise,
    Future<std::string> serialized_descriptor,
    PjRtRawBufferInterface::RemoteSendCallback on_done) {
  auto error = absl::UnimplementedError(
      absl::StrCat("ScheduleRemoteSend is not implemented for device ",
                   local_device_id.value(), " kind ", memory_kind_id));
  on_done(error, /*sends_were_enqueued=*/false);
  usage_event_promise.SetError(error);
}

void PjRtRawClientInterface::Quiesce() { vtable->quiesce(this); }

PjRtAsyncWorkRunnerInterface* PjRtRawClientInterface::async_work_runner()
    const {
  return static_cast<PjRtAsyncWorkRunnerInterface*>(
      vtable->get_async_work_runner(this));
}
PjRtEventTracker* PjRtRawClientInterface::event_tracker() const {
  if (const auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->event_tracker();
  }
  return nullptr;
}

bool PjRtRawClientInterface::ShouldCreateAsyncAllocationEvent(
    int memory_kind_id) const {
  return vtable->should_create_async_allocation_event(this, memory_kind_id);
}

absl::StatusOr<PjRtRawBufferRef> PjRtRawClientInterface::AllocateRawBuffer(
    PJRT_Memory* memory_space, size_t on_device_bytes_count, bool retry_on_oom,
    PjRtDeviceEventRef allocate_after) {
  PJRT_RawBuffer* out_buffer = nullptr;
  PJRT_Error* error = vtable->allocate_raw_buffer(
      this, memory_space, on_device_bytes_count, retry_on_oom,
      std::move(allocate_after).release().ToC(), &out_buffer);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return RawBufferFromC(out_buffer);
}

absl::StatusOr<PjRtRawBufferRef>
PjRtRawClientInterface::AllocateRawBufferForExecute(
    PJRT_Memory* memory_space, size_t on_device_bytes_count,
    bool retry_on_oom) {
  PJRT_RawBuffer* out_buffer = nullptr;
  PJRT_Error* error = vtable->allocate_raw_buffer_for_execute(
      this, memory_space, on_device_bytes_count, retry_on_oom, &out_buffer);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return RawBufferFromC(out_buffer);
}

absl::StatusOr<absl::InlinedVector<PjRtRawBufferRef, 4>>
PjRtRawClientInterface::AllocateRawBuffersForExecute(
    PJRT_Memory* memory_space, absl::Span<const size_t> on_device_bytes_counts,
    bool retry_on_oom) {
  absl::InlinedVector<PJRT_RawBuffer*, 4> c_buffers(
      on_device_bytes_counts.size(), nullptr);
  PJRT_Error* error = vtable->allocate_raw_buffers_for_execute(
      this, memory_space, on_device_bytes_counts.data(),
      on_device_bytes_counts.size(), retry_on_oom, c_buffers.data());
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  absl::InlinedVector<PjRtRawBufferRef, 4> buffers;
  buffers.reserve(c_buffers.size());
  for (PJRT_RawBuffer* c_buf : c_buffers) {
    buffers.push_back(RawBufferFromC(c_buf));
  }
  return buffers;
}

absl::StatusOr<
    std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
PjRtRawClientInterface::CreateRawBufferChannel(PJRT_Memory* memory_space,
                                               size_t on_device_bytes_count) {
  PJRT_RawBuffer* out_buffer = nullptr;
  PJRT_FulfillAliasRawBufferCallback* out_fulfill_callback = nullptr;
  PJRT_Error* error = vtable->create_raw_buffer_channel(
      this, memory_space, on_device_bytes_count, &out_buffer,
      &out_fulfill_callback);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return std::make_pair(
      RawBufferFromC(out_buffer),
      PjRtFulfillAliasRawBufferCallbackRef(
          static_cast<PjRtFulfillAliasRawBufferCallbackInterface*>(
              out_fulfill_callback)));
}

absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
PjRtRawClientInterface::CreateLinkedEventPromise(LocalDeviceId local_device_id,
                                                 int memory_kind_id,
                                                 absl::string_view debug_info) {
  PJRT_DeviceEventPromise* out_promise = nullptr;
  PJRT_DeviceEvent out_event = {nullptr, nullptr};
  PJRT_Error* error = vtable->create_linked_event_promise(
      this, local_device_id.value(), memory_kind_id, debug_info.data(),
      debug_info.size(), &out_promise, &out_event);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return std::make_pair(
      PjRtDeviceEventPromiseRef::TakeRef(out_promise),
      PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(out_event)));
}

absl::StatusOr<PjRtDeviceEventRef> PjRtRawClientInterface::CreateDeviceEvent(
    LocalDeviceId local_device_id, int memory_kind_id, Future<> dependency) {
  if (auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->CreateDeviceEvent(local_device_id, memory_kind_id,
                                  std::move(dependency));
  }
  ABSL_ASSIGN_OR_RETURN((auto [promise, event]),
                   CreateLinkedEventPromise(local_device_id, memory_kind_id,
                                            "CreateDeviceEvent"));
  dependency.OnReady(
      [promise = std::move(promise)](absl::Status status) mutable {
        if (status.ok()) {
          promise.SetReady();
        } else {
          promise.SetError(std::move(status));
        }
      });
  return std::move(event);
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtRawClientInterface::CreateDeviceEventForStream(
    LocalDeviceId local_device_id, std::intptr_t stream) {
  PJRT_DeviceEvent out_event = {nullptr, nullptr};
  PJRT_Error* error = vtable->create_device_event_for_stream(
      this, local_device_id.value(), stream, &out_event);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRef::TakeRef(PjRtDeviceEventPtr(out_event));
}

absl::Status PjRtRawClientInterface::DmaMap(void* data, size_t size) {
  return pjrt::PjrtErrorToStatus(vtable->dma_map(this, data, size));
}

absl::Status PjRtRawClientInterface::DmaUnmap(void* data) {
  return pjrt::PjrtErrorToStatus(vtable->dma_unmap(this, data));
}

bool PjRtRawClientInterface::IsDmaMapped(const void* data,
                                         int64_t transfer_size) const {
  return vtable->is_dma_mapped(this, data, transfer_size);
}

PjRtHostMemoryAllocatorInterface*
PjRtRawClientInterface::GetHostMemoryAllocator() const {
  return static_cast<PjRtHostMemoryAllocatorInterface*>(
      vtable->get_host_memory_allocator(this));
}
int PjRtRawClientInterface::GetNumaNode(LocalDeviceId local_device_id) const {
  return vtable->get_numa_node(this, local_device_id.value());
}

absl::StatusOr<size_t> PjRtRawClientInterface::GetDeviceAddressAlignment()
    const {
  size_t alignment = 0;
  PJRT_Error* error = vtable->get_device_address_alignment(this, &alignment);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return alignment;
}

size_t PjRtRawClientInterface::GetDmaHostAlignment() const {
  return vtable->get_dma_host_alignment(this);
}

std::optional<size_t> PjRtRawClientInterface::GetDmaSizeAlignment() const {
  size_t alignment = 0;
  if (!vtable->get_dma_size_alignment(this, &alignment)) {
    return std::nullopt;
  }
  return alignment;
}

void PjRtRawClientInterface::LaunchOnDevice(
    LocalDeviceId device_id, PjRtOnceCallbackRef execute_fn) const {
  vtable->launch_on_device(this, device_id.value(), execute_fn.release());
}

void PjRtRawClientInterface::CallOomHandlers() const {
  vtable->call_oom_handlers(this);
}

bool PjRtRawClientInterface::ShouldRetryOnOom(
    int attempts, LocalDeviceId local_device_id,
    PjRtExecutableLoadStateInterface* load_state, absl::Status prepare_status) {
  return vtable->should_retry_on_oom(
      this, attempts, local_device_id.value(), load_state,
      pjrt::StatusToPjRtError(std::move(prepare_status)));
}

void PjRtRawClientInterface::UpdateGlobalProcessInfo(
    absl::Span<xla::coordination::TaskInfo> infos) {
  std::vector<PJRT_ProcessInfo> c_infos;
  c_infos.reserve(infos.size());
  for (const xla::coordination::TaskInfo& info : infos) {
    PJRT_ProcessInfo p{};
    p.struct_size = PJRT_ProcessInfo_STRUCT_SIZE;
    p.task_id = info.task_id();
    p.incarnation_id = info.incarnation();
    p.state = pjrt::TaskStateToPjRtProcessState(info.state());
    p.error_code = info.error_code();
    p.error_message = info.error_message().data();
    p.error_message_size = info.error_message().size();
    c_infos.push_back(p);
  }
  vtable->update_global_process_info(this, c_infos.data(), c_infos.size());
}

void PjRtRawClientInterface::RecordMemoryStats() {
  vtable->record_memory_stats(this);
}

void PjRtRawClientInterface::RecordLinearizeBytes(bool is_h2d, size_t bytes) {
  vtable->record_linearize_bytes(this, is_h2d, bytes);
}

absl::StatusOr<PjRtRawBufferRef> PjRtRawClientInterface::ImportForeignMemory(
    PJRT_Memory* memory_space, void* device_ptr, size_t size,
    PjRtOnceCallbackRef on_delete_callback, bool is_mutable) {
  PJRT_RawBuffer* out_buffer = nullptr;
  PJRT_Error* error = vtable->import_foreign_memory(
      this, memory_space, device_ptr, size, on_delete_callback.release(),
      is_mutable, &out_buffer);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return RawBufferFromC(out_buffer);
}

absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>>
PjRtRawClientInterface::RuntimeAbiVersion() const {
  PJRT_RawRuntimeAbiVersion* out_version = nullptr;
  PJRT_Error* error = vtable->runtime_abi_version(this, &out_version);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  if (out_version == nullptr) {
    return nullptr;
  }
  if (out_version->vtable == &kWrappedRuntimeAbiVersionVtable) {
    std::unique_ptr<WrappedRuntimeAbiVersion> wrapped(
        static_cast<WrappedRuntimeAbiVersion*>(out_version));
    return std::move(wrapped->abi_version);
  }
  return std::make_unique<CApiRuntimeAbiVersion>(out_version);
}

tsl::AsyncValueRef<PjRtExecutable> PjRtRawClientInterface::ToAsyncExecutable(
    PjRtExecutableRef executable) const {
  if (const auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->ToAsyncExecutable(std::move(executable));
  }
  return tsl::MakeErrorAsyncValueRef(
      absl::UnimplementedError("ToAsyncExecutable is not supported."));
}

std::pair<tsl::AsyncValueRef<PjRtExecutable>,
          PjRtRawClientInterface::PjRtFulfillAsyncExecutableCallback>
PjRtRawClientInterface::CreateLinkedExecutablePromise() const {
  if (const auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->CreateLinkedExecutablePromise();
  }
  return {tsl::MakeErrorAsyncValueRef(absl::UnimplementedError(
              "CreateLinkedExecutablePromise is not supported.")),
          [](absl::StatusOr<tsl::AsyncValueRef<PjRtExecutable>>) {}};
}

absl::StatusOr<PjRtExecutableLoadStateRef>
PjRtRawClientInterface::MakeLoadState(const LoadOptions& load_options) {
  PJRT_LoadOptions c_options{};
  c_options.struct_size = PJRT_LoadOptions_STRUCT_SIZE;
  if (load_options.computation_origin.has_value()) {
    c_options.computation_origin = load_options.computation_origin->data();
    c_options.computation_origin_size = load_options.computation_origin->size();
  }
  if (load_options.multi_slice_config != nullptr) {
    c_options.multi_slice_config = load_options.multi_slice_config->ToCApiPtr();
  }
  PJRT_ExecutableLoadState* out_load_state = nullptr;
  PJRT_Error* error =
      vtable->make_load_state(this, &c_options, &out_load_state);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return LoadStateFromC(out_load_state);
}

absl::StatusOr<GlobalDeviceId>
PjRtRawClientInterface::TranslateSubsliceDeviceId(
    int64_t subslice_device_id, const PjRtExecutableInterface* executable,
    const PjRtDeviceDimensions& computation_origin) const {
  int32_t out_global_device_id = 0;
  PJRT_Error* error = vtable->translate_subslice_device_id(
      this, subslice_device_id, executable, computation_origin.data(),
      computation_origin.size(), &out_global_device_id);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return GlobalDeviceId(out_global_device_id);
}

std::unique_ptr<ScopedAsyncTrackingEvent>
PjRtRawClientInterface::CreateAsyncTrackingEvent(
    LocalDeviceId local_device_id, absl::string_view description) const {
  if (const auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->CreateAsyncTrackingEvent(local_device_id, description);
  }
  return nullptr;
}

absl::StatusOr<bool> PjRtRawClientInterface::PoisonExecution(
    LocalDeviceId local_device_id, int32_t launch_id, absl::Status error) {
  bool poisoned = false;
  PJRT_Error* c_err = vtable->poison_execution(
      this, local_device_id.value(), launch_id,
      pjrt::StatusToPjRtError(std::move(error)), &poisoned);
  if (c_err != nullptr) {
    return pjrt::PjrtErrorToStatus(c_err);
  }
  return poisoned;
}

bool PjRtRawClientInterface::CanRecoverDonation(
    const absl::Status& status) const {
  return vtable->can_recover_donation(this, pjrt::StatusToPjRtError(status));
}

absl::Status PjRtRawClientInterface::TransferToInfeed(
    LocalDeviceId local_device_id, const LiteralSlice& literal) {
  if (auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->TransferToInfeed(local_device_id, literal);
  }
  return absl::UnimplementedError("TransferToInfeed is not supported");
}

absl::Status PjRtRawClientInterface::TransferFromOutfeed(
    LocalDeviceId local_device_id, MutableBorrowingLiteral literal) {
  if (auto* cpp = down_cast<PjRtRawClient>()) {
    return cpp->TransferFromOutfeed(local_device_id, std::move(literal));
  }
  return absl::UnimplementedError("TransferToOutfeed is not supported");
}

absl::Status PjRtRawClientInterface::WaitOnStream(LocalDeviceId local_device_id,
                                                  PjRtDeviceEventRef event,
                                                  std::intptr_t stream) {
  return pjrt::PjrtErrorToStatus(vtable->wait_on_stream(
      this, local_device_id.value(), std::move(event).release().ToC(), stream));
}

absl::StatusOr<std::intptr_t>
PjRtRawClientInterface::GetStreamForExternalReadyEvents(
    LocalDeviceId local_device_id) const {
  intptr_t stream = 0;
  PJRT_Error* error = vtable->get_stream_for_external_ready_events(
      this, local_device_id.value(), &stream);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return stream;
}

absl::StatusOr<tsl::AllocatorStats> PjRtRawClientInterface::GetAllocatorStats(
    LocalDeviceId local_device_id) const {
  PJRT_Device_MemoryStats_Args args{};
  args.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE;
  PJRT_Error* error =
      vtable->get_allocator_stats(this, local_device_id.value(), &args);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return pjrt::ConvertFromPjRtDeviceMemoryStats(args);
}

absl::Status PjRtRawClientInterface::ClearMemoryStats(
    LocalDeviceId local_device_id) {
  return pjrt::PjrtErrorToStatus(
      vtable->clear_memory_stats(this, local_device_id.value()));
}

void PjRtRawClientInterface::ScheduleRemoteSend(
    LocalDeviceId local_device_id, int memory_kind_id,
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventRefVector definition_events,
    PjRtDeviceEventPromiseRef usage_event_promise,
    Future<std::string> serialized_descriptor,
    PjRtRawBufferInterface::RemoteSendCallback on_done) {
  if (auto* cpp = down_cast<PjRtRawClient>()) {
    cpp->ScheduleRemoteSend(
        local_device_id, memory_kind_id, std::move(raw_buffer),
        std::move(definition_events), std::move(usage_event_promise),
        std::move(serialized_descriptor), std::move(on_done));
    return;
  }
  auto error = absl::UnimplementedError(
      absl::StrCat("ScheduleRemoteSend is not implemented for device ",
                   local_device_id.value(), " kind ", memory_kind_id));
  on_done(error, /*sends_were_enqueued=*/false);
  usage_event_promise.SetError(error);
}

absl::StatusOr<PjRtDeviceEventRefVector>
PjRtRawClientInterface::CrossHostReceiveBuffersInto(
    absl::Span<const PjRtRawBufferRef> buffers,
    PjRtCrossHostRecvNotifier notifier,
    PjRtDeviceEventSpan transfer_dependency_avs) {
  const auto* ext =
      pjrt::FindExtension<PJRT_RawClient_CrossHostTransfers_Extension>(
          vtable, PJRT_Extension_Type_CrossHostTransfers);
  if (ext == nullptr || ext->cross_host_receive_buffers_into == nullptr) {
    return absl::UnimplementedError(
        "CrossHostReceiveBuffersInto is not implemented.");
  }
  absl::InlinedVector<PJRT_RawBuffer*, 4> c_buffers;
  c_buffers.reserve(buffers.size());
  for (const PjRtRawBufferRef& buf : buffers) {
    c_buffers.push_back(buf.get());
  }
  PJRT_DeviceEventVector out_events = {nullptr, 0, 0, nullptr};
  PJRT_Error* error = ext->cross_host_receive_buffers_into(
      this, c_buffers.data(), c_buffers.size(),
      MakeCrossHostRecvNotifier(std::move(notifier)),
      transfer_dependency_avs.data(), transfer_dependency_avs.size(),
      &out_events);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRefVector::MoveFromC(&out_events);
}

absl::StatusOr<PjRtDeviceEventRefVector>
PjRtRawClientInterface::CrossHostTransferBuffers(
    PjRtDeviceEventRefVector transfer_dependencies,
    std::vector<CrossHostTransferSpec> transfer_specs) {
  const auto* ext =
      pjrt::FindExtension<PJRT_RawClient_CrossHostTransfers_Extension>(
          vtable, PJRT_Extension_Type_CrossHostTransfers);
  if (ext == nullptr || ext->cross_host_transfer_buffers == nullptr) {
    return absl::UnimplementedError(
        "CrossHostTransferBuffers is not implemented.");
  }
  std::vector<PJRT_CrossHostTransferSpec> c_specs;
  c_specs.reserve(transfer_specs.size());
  for (CrossHostTransferSpec& spec : transfer_specs) {
    PJRT_CrossHostTransferSpec c_spec{};
    c_spec.struct_size = PJRT_CrossHostTransferSpec_STRUCT_SIZE;
    c_spec.src_global_device_id = spec.src_global_device_id.value();
    c_spec.dst_global_device_id = spec.dst_global_device_id.value();
    c_spec.raw_buffer = std::move(spec.raw_buffer).release();
    if (spec.incarnations.has_value()) {
      c_spec.has_incarnations = true;
      c_spec.src_incarnation = (*spec.incarnations)[0].value();
      c_spec.dst_incarnation = (*spec.incarnations)[1].value();
    }
    c_specs.push_back(c_spec);
  }
  PJRT_DeviceEventVector out_events = {nullptr, 0, 0, nullptr};
  PJRT_Error* error = ext->cross_host_transfer_buffers(
      this, &transfer_dependencies.ToC(), c_specs.data(), c_specs.size(),
      &out_events);
  if (error != nullptr) {
    return pjrt::PjrtErrorToStatus(error);
  }
  return PjRtDeviceEventRefVector::MoveFromC(&out_events);
}

}  // namespace xla
