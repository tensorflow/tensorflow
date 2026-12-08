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

#ifndef XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_CROSS_HOST_TRANSFERS_EXTENSION_H_
#define XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_CROSS_HOST_TRANSFERS_EXTENSION_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PJRT_CrossHostTransferSpec {
  size_t struct_size;
  int32_t src_global_device_id;
  int32_t dst_global_device_id;
  // Ownership transferred to the callee.
  PJRT_RawBuffer* raw_buffer;
  bool has_incarnations;
  uint64_t src_incarnation;
  uint64_t dst_incarnation;
} PJRT_CrossHostTransferSpec;

PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostTransferSpec, dst_incarnation);

typedef struct PJRT_CrossHostRecvDescriptors {
  size_t struct_size;
  const char* const* serialized_descriptors;
  const size_t* serialized_descriptor_sizes;
  size_t num_descriptors;
} PJRT_CrossHostRecvDescriptors;

PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostRecvDescriptors, num_descriptors);

typedef struct PJRT_CrossHostSendCancelNotifier
    PJRT_CrossHostSendCancelNotifier;

typedef void (*PJRT_CrossHostOnCanceledCallback)(PJRT_Error* error,
                                                 void* user_arg);

typedef struct PJRT_CrossHostSendCancelNotifier_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Cancels the send for `serialized_descriptor`. Takes ownership of `reason`
  // (may be nullptr for OK). Invokes `on_canceled` (if non-null) once
  // cancellation completes, transferring ownership of the error argument.
  void (*cancel)(PJRT_CrossHostSendCancelNotifier* notifier,
                 const char* serialized_descriptor,
                 size_t serialized_descriptor_size, PJRT_Error* reason,
                 PJRT_CrossHostOnCanceledCallback on_canceled,
                 void* on_canceled_user_arg);
  // Frees `notifier`.
  void (*destroy)(PJRT_CrossHostSendCancelNotifier* notifier);
} PJRT_CrossHostSendCancelNotifier_FunctionTable;

struct PJRT_CrossHostSendCancelNotifier {
  const PJRT_CrossHostSendCancelNotifier_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostSendCancelNotifier_FunctionTable,
                          destroy);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostSendCancelNotifier, vtable);

typedef struct PJRT_CrossHostRecvNotifier PJRT_CrossHostRecvNotifier;

typedef struct PJRT_CrossHostRecvNotifier_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Delivers received `descriptors` (borrowed for the duration of this call)
  // and an optional `cancel_notifier` (ownership transferred; may be nullptr),
  // and frees `notifier`.
  void (*notify)(PJRT_CrossHostRecvNotifier* notifier,
                 const PJRT_CrossHostRecvDescriptors* descriptors,
                 size_t num_descriptors,
                 PJRT_CrossHostSendCancelNotifier* cancel_notifier);
  // Delivers non-null `error` (ownership transferred) and frees `notifier`.
  void (*notify_error)(PJRT_CrossHostRecvNotifier* notifier, PJRT_Error* error);
  // Frees `notifier` without invoking it.
  void (*destroy)(PJRT_CrossHostRecvNotifier* notifier);
} PJRT_CrossHostRecvNotifier_FunctionTable;

struct PJRT_CrossHostRecvNotifier {
  const PJRT_CrossHostRecvNotifier_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostRecvNotifier_FunctionTable, destroy);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CrossHostRecvNotifier, vtable);

// Extension hung off `PJRT_RawClient_FunctionTable::extension_start` with
// `base.type == PJRT_Extension_Type_CrossHostTransfers`.
typedef struct PJRT_RawClient_CrossHostTransfers_Extension {
  PJRT_Extension_Base base;
  // Initiates cross-host receives into `buffers` (borrowed) after
  // `transfer_dependencies` (borrowed). Takes ownership of `notifier`.
  // On success, populates `out_events` (caller takes ownership).
  PJRT_NO_DISCARD PJRT_Error* (*cross_host_receive_buffers_into)(
      PJRT_RawClient* client, PJRT_RawBuffer* const* buffers,
      size_t num_buffers, PJRT_CrossHostRecvNotifier* notifier,
      const PJRT_DeviceEvent* transfer_dependencies,
      size_t num_transfer_dependencies, PJRT_DeviceEventVector* out_events);
  // Launches cross-host buffer transfers. Always takes ownership of
  // `transfer_dependencies` and each `transfer_specs[i].raw_buffer`.
  // On success, populates `out_events` (caller takes ownership).
  PJRT_NO_DISCARD PJRT_Error* (*cross_host_transfer_buffers)(
      PJRT_RawClient* client, PJRT_DeviceEventVector* transfer_dependencies,
      const PJRT_CrossHostTransferSpec* transfer_specs,
      size_t num_transfer_specs, PJRT_DeviceEventVector* out_events);
} PJRT_RawClient_CrossHostTransfers_Extension;

PJRT_DEFINE_STRUCT_TRAITS(PJRT_RawClient_CrossHostTransfers_Extension,
                          cross_host_transfer_buffers);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_CROSS_HOST_TRANSFERS_EXTENSION_H_
