/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/pjrt/extensions/cross_host_transfers/pjrt_c_api_cross_host_transfers_extension.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/runtime/device_id.h"
#include "xla/shape.h"

namespace pjrt {
namespace {

// Nested callback functions for the C API version of
// xla::PjRtClient::MakeCrossHostReceiveBuffers.
using CrossHostRecvNotifierFunction = std::function<void(
    PJRT_Error* error, const char** serialized_descriptors,
    size_t* descriptors_sizes, size_t num_descriptors,
    PJRT_Transfers_CrossHostSendCancelNotifier cancel_notifier,
    void* cancel_notifier_user_arg)>;
using CrossHostSendCancelNotifierFunction = std::function<void(
    const char* serialized_descriptor, size_t serialized_descriptor_size,
    PJRT_Error_Code error_code, const char* error_message,
    size_t error_message_size,
    PJRT_Transfers_CrossHostOnCanceledCallback on_canceled,
    void* on_canceled_user_arg)>;
using CrossHostOnCanceledCallbackFunction =
    std::function<void(PJRT_Error* error)>;

// Shared state managing the lifetime of CrossHostSendCancelNotifierFunction
// so that cancel_notifier_user_arg is safely owned within the backend DSO and
// freed when all receive buffers are completed or cancelled.
struct CrossHostRecvSharedState {
  CrossHostSendCancelNotifierFunction cancel_notifier_fn;
};

// Callback function for the C API version of
// xla::PjRtBuffer::CopyToRemoteDevice.
using RemoteSendCallbackFunction =
    std::function<void(PJRT_Error* error, bool sends_were_enqueued)>;

xla::PjRtCrossHostRecvNotifier CCrossHostRecvNotifierToCpp(
    const PJRT_Transfers_CrossHostRecvNotifierInfo& c_notifier,
    std::shared_ptr<CrossHostRecvSharedState> shared_state,
    bool allow_cancel_notifier) {
  struct RecvNotifier {
    void* user_arg;
    decltype(c_notifier.notifier) notifier;
    std::shared_ptr<CrossHostRecvSharedState> shared_state;
    bool allow_cancel_notifier;

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI void operator()(
        absl::StatusOr<xla::PjRtCrossHostRecvState> recv_state) const {
      if (!recv_state.ok()) {
        auto error = StatusToPjRtError(recv_state.status());
        notifier(error, nullptr, nullptr, 0, user_arg, nullptr, nullptr);
        DestroyPjRtError(error);
        return;
      }

      shared_state->cancel_notifier_fn =
          [cpp_cancel_notifier = std::move(recv_state->cancel_notifier)](
              const char* serialized_descriptor,
              size_t serialized_descriptor_size, PJRT_Error_Code error_code,
              const char* error_message, size_t error_message_size,
              PJRT_Transfers_CrossHostOnCanceledCallback on_canceled,
              void* on_canceled_user_arg) {
            std::string serialized_descriptor_str(serialized_descriptor,
                                                  serialized_descriptor_size);
            std::string error_message_str(error_message, error_message_size);
            absl::Status state(pjrt::PjrtErrorCodeToStatusCode(error_code),
                               error_message_str);
            struct OnCanceled {
              void* user_arg;
              PJRT_Transfers_CrossHostOnCanceledCallback on_canceled;
              ABSL_ATTRIBUTE_NO_SANITIZE_CFI void operator()(
                  absl::Status status) const {
                auto error = StatusToPjRtError(status);
                on_canceled(error, user_arg);
                DestroyPjRtError(error);
              }
            };
            return cpp_cancel_notifier(
                std::move(serialized_descriptor_str), std::move(state),
                OnCanceled{on_canceled_user_arg, on_canceled});
          };
      struct CancelNotifier {
        ABSL_ATTRIBUTE_NO_SANITIZE_CFI static void Call(
            const char* serialized_descriptor,
            size_t serialized_descriptor_size, PJRT_Error_Code error,
            const char* error_message, size_t error_message_size,
            PJRT_Transfers_CrossHostOnCanceledCallback on_canceled,
            void* on_canceled_user_arg, void* user_arg) {
          if (user_arg == nullptr) {
            if (on_canceled != nullptr) {
              on_canceled(nullptr, on_canceled_user_arg);
            }
            return;
          }
          auto* state = static_cast<CrossHostRecvSharedState*>(user_arg);
          state->cancel_notifier_fn(serialized_descriptor,
                                    serialized_descriptor_size, error,
                                    error_message, error_message_size,
                                    on_canceled, on_canceled_user_arg);
        }
      };
      PJRT_Transfers_CrossHostSendCancelNotifier cancel_notifier =
          &CancelNotifier::Call;
      void* cancel_notifier_user_arg =
          allow_cancel_notifier ? shared_state.get() : nullptr;

      // Convert serialized descriptors to char*.
      std::vector<xla::PjRtCrossHostRecvDescriptors>& descriptors =
          recv_state->descriptors;
      std::vector<size_t> descriptors_sizes;
      descriptors_sizes.reserve(descriptors.size());
      std::vector<const char*> serialized_descriptors;
      serialized_descriptors.reserve(descriptors.size());
      for (int i = 0; i < descriptors.size(); ++i) {
        serialized_descriptors.push_back(
            descriptors[i].serialized_descriptors.front().c_str());
        descriptors_sizes.push_back(
            descriptors[i].serialized_descriptors.front().size());
      }
      notifier(nullptr, serialized_descriptors.data(), descriptors_sizes.data(),
               descriptors.size(), user_arg, cancel_notifier,
               cancel_notifier_user_arg);
    }
  };
  return RecvNotifier{c_notifier.user_arg, c_notifier.notifier,
                      std::move(shared_state), allow_cancel_notifier};
}

absl::StatusOr<absl::flat_hash_map<xla::TaskId, xla::IncarnationId>>
IncarnationsFromC(size_t num_tasks, const int* task_ids,
                  const int64_t* incarnation_ids) {
  absl::flat_hash_map<xla::TaskId, xla::IncarnationId> incarnations;
  if (num_tasks == 0) {
    return incarnations;
  }
  if (task_ids == nullptr || incarnation_ids == nullptr) {
    return absl::InvalidArgumentError(
        "task_ids and incarnation_ids must be non-null when num_tasks > 0");
  }
  incarnations.reserve(num_tasks);
  for (size_t i = 0; i < num_tasks; ++i) {
    // Duplicate task ids keep the first incarnation, matching execute.
    incarnations.insert(
        {xla::TaskId(task_ids[i]), xla::IncarnationId(incarnation_ids[i])});
  }
  return incarnations;
}

}  // namespace

PJRT_Error* PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers(
    PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers_Args",
      PJRT_STRUCT_SIZE(PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers_Args,
                       buffers),
      args->struct_size));
  absl::flat_hash_map<xla::TaskId, xla::IncarnationId> incarnations;
  if (args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers_Args,
                       incarnation_ids)) {
    PJRT_ASSIGN_OR_RETURN(incarnations,
                          IncarnationsFromC(args->num_tasks, args->task_ids,
                                            args->incarnation_ids));
  }

  std::vector<xla::Shape> shapes;
  shapes.reserve(args->num_shapes);
  for (int i = 0; i < args->num_shapes; ++i) {
    PJRT_ASSIGN_OR_RETURN(
        xla::Shape shape,
        pjrt::BuildXlaShapeFromC(args->element_types[i], args->num_dims[i],
                                 args->shape_num_dims[i], args->layouts[i]));
    shapes.push_back(std::move(shape));
  }

  std::vector<xla::GlobalDeviceId> src_global_device_ids;
  src_global_device_ids.reserve(args->num_shapes);

  std::vector<xla::CrossHostTransferKey> transfer_keys;
  transfer_keys.reserve(args->num_shapes);

  for (int i = 0; i < args->num_shapes; ++i) {
    src_global_device_ids.push_back(args->src_global_device_ids[i]);
    transfer_keys.push_back(args->transfer_keys[i]);
  }

  PJRT_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                        args->client->client->CrossHostReceiveBuffers(
                            args->device->device, shapes, src_global_device_ids,
                            std::move(transfer_keys), std::move(incarnations)));

  for (int i = 0; i < buffers.size(); ++i) {
    args->buffers[i] = new PJRT_Buffer{std::move(buffers[i]), args->client};
  }
  return nullptr;
}

PJRT_Error* PJRT_Transfers_PJRT_Client_CrossHostSendBuffers(
    PJRT_Transfers_PJRT_Client_CrossHostSendBuffers_Args* args) {
  std::vector<xla::PjRtBuffer*> buffers;
  buffers.reserve(args->num_buffers);
  for (int i = 0; i < args->num_buffers; ++i) {
    buffers.push_back(args->buffers[i]->buffer.get());
  }

  std::vector<xla::GlobalDeviceId> dst_global_device_ids;
  dst_global_device_ids.reserve(args->num_buffers);

  std::vector<xla::CrossHostTransferKey> transfer_keys;
  transfer_keys.reserve(args->num_buffers);

  for (int i = 0; i < args->num_buffers; ++i) {
    dst_global_device_ids.push_back(args->dst_global_device_ids[i]);
    transfer_keys.push_back(args->transfer_keys[i]);
  }

  absl::flat_hash_map<xla::TaskId, xla::IncarnationId> incarnations;
  if (args->struct_size >=
      PJRT_STRUCT_SIZE(PJRT_Transfers_PJRT_Client_CrossHostSendBuffers_Args,
                       incarnation_ids)) {
    PJRT_ASSIGN_OR_RETURN(incarnations,
                          IncarnationsFromC(args->num_tasks, args->task_ids,
                                            args->incarnation_ids));
  }

  PJRT_ASSIGN_OR_RETURN(std::vector<tsl::Future<>> send_futures,
                        args->client->client->CrossHostSendBuffers(
                            buffers, dst_global_device_ids,
                            std::move(transfer_keys), std::move(incarnations)));

  for (int i = 0; i < buffers.size(); ++i) {
    args->send_events[i] = new PJRT_Event{std::move(send_futures[i])};
  }
  return nullptr;
}

PJRT_Transfers_CrossHostRecvNotifierInfo CppCrossHostRecvNotifierToC(
    const PJRT_Api* c_api, xla::PjRtCrossHostRecvNotifier cpp_notifier) {
  auto notifier_function = new CrossHostRecvNotifierFunction(
      [cpp_notifier = std::move(cpp_notifier), c_api](
          PJRT_Error* error, const char** serialized_descriptors,
          size_t* descriptors_sizes, size_t num_descriptors,
          PJRT_Transfers_CrossHostSendCancelNotifier cancel_notifier,
          void* cancel_notifier_user_arg) {
        xla::PjRtCrossHostSendCancelNotifier cpp_cancel_notifier =
            [user_arg = cancel_notifier_user_arg, notifier = cancel_notifier,
             c_api](absl::string_view serialized_descriptor,
                    absl::Status reason,
                    std::function<void(absl::Status)> on_canceled) {
              PJRT_Error_Code error_code =
                  pjrt::StatusCodeToPjrtErrorCode(reason.code());
              // Define the function to pass as `on_canceled_user_arg` to
              // the cancel notifier.
              auto on_canceled_function =
                  new CrossHostOnCanceledCallbackFunction(
                      [cpp_on_canceled = std::move(on_canceled),
                       c_api](PJRT_Error* error) {
                        absl::Status status =
                            ::pjrt::PjrtErrorToStatus(error, c_api);
                        cpp_on_canceled(status);
                      });
              PJRT_Transfers_CrossHostOnCanceledCallback on_canceled_callback =
                  [](PJRT_Error* error, void* user_arg) {
                    CrossHostOnCanceledCallbackFunction* on_canceled_fn =
                        reinterpret_cast<CrossHostOnCanceledCallbackFunction*>(
                            user_arg);
                    (*on_canceled_fn)(error);
                    delete on_canceled_fn;
                  };
              notifier(serialized_descriptor.data(),
                       serialized_descriptor.size(), error_code,
                       reason.message().data(), reason.message().size(),
                       on_canceled_callback, on_canceled_function, user_arg);
            };
        if (error != nullptr) {
          absl::Status state = ::pjrt::PjrtErrorToStatus(error, c_api);
          return cpp_notifier(std::move(state));
        }
        xla::PjRtCrossHostRecvState state;
        state.descriptors.reserve(num_descriptors);
        for (int i = 0; i < num_descriptors; ++i) {
          xla::PjRtCrossHostRecvDescriptors descriptors;
          descriptors.serialized_descriptors.push_back(
              std::string(serialized_descriptors[i], descriptors_sizes[i]));
          state.descriptors.push_back(std::move(descriptors));
        }

        state.cancel_notifier = std::move(cpp_cancel_notifier);
        return cpp_notifier(std::move(state));
      });
  return PJRT_Transfers_CrossHostRecvNotifierInfo{
      /*user_arg=*/notifier_function,
      /*notifier=*/
      [](PJRT_Error* error, const char** serialized_descriptors,
         size_t* descriptors_sizes, size_t num_descriptors, void* user_arg,
         PJRT_Transfers_CrossHostSendCancelNotifier cancel_notifier,
         void* cancel_notifier_user_arg) {
        CrossHostRecvNotifierFunction* notifier_fn =
            reinterpret_cast<CrossHostRecvNotifierFunction*>(user_arg);
        (*notifier_fn)(error, serialized_descriptors, descriptors_sizes,
                       num_descriptors, cancel_notifier,
                       cancel_notifier_user_arg);
        delete notifier_fn;
      }};
}

PJRT_Transfers_CrossHostRemoteSendCallbackInfo
CppCrossHostRemoteSendCallbackToC(
    const PJRT_Api* c_api, xla::PjRtBuffer::RemoteSendCallback cpp_callback) {
  auto on_done_function = new RemoteSendCallbackFunction(
      [cpp_callback = std::move(cpp_callback), c_api](
          PJRT_Error* error, bool sends_were_enqueued) {
        absl::Status status = ::pjrt::PjrtErrorToStatus(error, c_api);
        cpp_callback(status, sends_were_enqueued);
      });
  return PJRT_Transfers_CrossHostRemoteSendCallbackInfo{
      /*user_arg=*/on_done_function,
      /*on_done=*/
      [](PJRT_Error* error, bool sends_were_enqueued, void* user_arg) {
        RemoteSendCallbackFunction* on_done_fn =
            reinterpret_cast<RemoteSendCallbackFunction*>(user_arg);
        (*on_done_fn)(error, sends_were_enqueued);
        delete on_done_fn;
      }};
}

PJRT_Error* PJRT_Transfers_PJRT_Client_MakeCrossHostReceiveBuffers(
    PJRT_Transfers_PJRT_Client_MakeCrossHostReceiveBuffers_Args* args) {
  PJRT_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "PJRT_Client_MakeCrossHostReceiveBuffers_Args",
      PJRT_STRUCT_SIZE(
          PJRT_Transfers_PJRT_Client_MakeCrossHostReceiveBuffers_Args,
          num_buffers),
      args->struct_size));
  bool allow_cancel_notifier = false;
  if (args->struct_size >=
      PJRT_STRUCT_SIZE(
          PJRT_Transfers_PJRT_Client_MakeCrossHostReceiveBuffers_Args,
          allow_cancel_notifier)) {
    allow_cancel_notifier = args->allow_cancel_notifier;
  }
  std::vector<xla::Shape> shapes;
  shapes.reserve(args->num_shapes);
  for (int i = 0; i < args->num_shapes; ++i) {
    PJRT_ASSIGN_OR_RETURN(
        xla::Shape shape,
        pjrt::BuildXlaShapeFromC(args->element_types[i], args->num_dims[i],
                                 args->shape_num_dims[i], args->layouts[i]));
    shapes.push_back(std::move(shape));
  }
  auto shared_state = std::make_shared<CrossHostRecvSharedState>();
  xla::PjRtCrossHostRecvNotifier notifier = CCrossHostRecvNotifierToCpp(
      args->notifier, shared_state, allow_cancel_notifier);
  PJRT_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
      args->client->client->MakeCrossHostReceiveBuffers(
          absl::MakeSpan(shapes), args->device->device, std::move(notifier)));
  for (const auto& buffer : buffers) {
    buffer->GetReadyFuture().OnReady([shared_state](absl::Status) {});
  }
  args->num_buffers = buffers.size();
  for (int i = 0; i < buffers.size(); ++i) {
    args->buffers[i] = new PJRT_Buffer{std::move(buffers[i]), args->client};
  }
  return nullptr;
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
void PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice(
    PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice_Args* args) {
#if PJRT_API_CROSS_HOST_TRANSFERS_EXTENSION_VERSION < 5
  std::string serialized_descriptor = std::string(
      args->serialized_descriptor, args->serialized_descriptor_size);
  xla::Future<std::string> future(std::move(serialized_descriptor));
#else
  auto [promise, future] = xla::MakePromise<std::string>();

  PJRT_Transfers_DescriptorDestructor destructor = nullptr;
  // PJRT_API_CROSS_HOST_TRANSFERS_EXTENSION_VERSION 6 introduced the
  // `descriptor_destructor` field. We check the runtime struct size to
  // handle clients compiled with older versions of the header.
  if (args->struct_size >=
      PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice_Args_STRUCT_SIZE) {
    destructor = args->descriptor_destructor;
  }
  if (destructor == nullptr) {
    destructor = [](char** d, size_t* s) {
      delete d;
      delete s;
    };
  }

  if (args->event == nullptr) {
    // If `event` is not provided, populate the descriptor data synchronously.
    std::string serialized_descriptor = std::string(
        *args->serialized_descriptor, *args->serialized_descriptor_size);
    promise.Set(std::move(serialized_descriptor));
    destructor(args->serialized_descriptor, args->serialized_descriptor_size);
  } else {
    args->event->future.OnReady([promise = std::move(promise),
                                 descriptor = args->serialized_descriptor,
                                 size = args->serialized_descriptor_size,
                                 destructor](absl::Status status) mutable {
      if (status.ok()) {
        promise.Set(std::string(*descriptor, *size));
      } else {
        promise.Set(status);
      }
      struct DestroyDescriptor {
        ABSL_ATTRIBUTE_NO_SANITIZE_CFI static void Call(
            PJRT_Transfers_DescriptorDestructor destructor, char** descriptor,
            size_t* size) {
          destructor(descriptor, size);
        }
      };
      DestroyDescriptor::Call(destructor, descriptor, size);
    });

    // The descriptor may be an error, which cancels the transfer (see
    // `PjRtBuffer::CopyToRemoteDevice`), so the event is destroyed either way.
    future.GetReadyFuture().OnReady([event = args->event](absl::Status) {
      PJRT_Event_Destroy_Args destroy_args;
      destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
      destroy_args.extension_start = nullptr;
      destroy_args.event = event;
      PJRT_Error* error = PJRT_Event_Destroy(&destroy_args);
      CHECK_EQ(error, nullptr);
    });
  }
#endif

  struct OnDone {
    void* user_arg;
    decltype(args->on_done.on_done) on_done;
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI void operator()(
        absl::Status status, bool sends_were_enqueued) const {
      auto error = StatusToPjRtError(status);
      on_done(error, sends_were_enqueued, user_arg);
      DestroyPjRtError(error);
    }
  };
  xla::PjRtBuffer::RemoteSendCallback on_done =
      OnDone{args->on_done.user_arg, args->on_done.on_done};

  args->buffer->buffer->CopyToRemoteDevice(future, on_done);
}

PJRT_CrossHostTransfers_Extension CreateCrossHostTransfersExtension(
    PJRT_Extension_Base* next) {
  return PJRT_CrossHostTransfers_Extension{
      PJRT_Extension_Base{
          /*struct_size=*/PJRT_CrossHostTransfers_Extension_STRUCT_SIZE,
          /*type=*/PJRT_Extension_Type_CrossHostTransfers,
          /*next=*/next,
      },
      /*PJRT_CrossHostTransfers_PJRT_Client_MakeCrossHostReceiveBuffers=*/
      PJRT_Transfers_PJRT_Client_MakeCrossHostReceiveBuffers,
      /*PJRT_CrossHostTransfers_PJRT_Buffer_CopyToRemoteDevice=*/
      PJRT_Transfers_PJRT_Buffer_CopyToRemoteDevice,
      /*PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers=*/
      PJRT_Transfers_PJRT_Client_CrossHostReceiveBuffers,
      /*PJRT_Transfers_PJRT_Client_CrossHostSendBuffers=*/
      PJRT_Transfers_PJRT_Client_CrossHostSendBuffers,
  };
}

}  // namespace pjrt
