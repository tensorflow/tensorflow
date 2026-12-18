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

#ifndef XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_H_
#define XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PJRT_OnceCallback PJRT_OnceCallback;

typedef struct PJRT_OnceCallback_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Invokes and frees `callback`.
  void (*invoke)(PJRT_OnceCallback* callback);
  // Frees `callback` without invoking it.
  void (*destroy)(PJRT_OnceCallback* callback);
} PJRT_OnceCallback_FunctionTable;

struct PJRT_OnceCallback {
  const PJRT_OnceCallback_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_OnceCallback_FunctionTable, destroy);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_OnceCallback, vtable);

typedef struct PJRT_FulfillAliasRawBufferCallback
    PJRT_FulfillAliasRawBufferCallback;

typedef struct PJRT_FulfillAliasRawBufferCallback_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Binds the alias to `buffer` (ownership transferred) and frees `callback`.
  PJRT_NO_DISCARD PJRT_Error* (*fulfill_buffer)(
      PJRT_FulfillAliasRawBufferCallback* callback, PJRT_RawBuffer* buffer);
  // Sets non-null `error` (ownership transferred) on the alias and frees
  // `callback`.
  void (*fulfill_error)(PJRT_FulfillAliasRawBufferCallback* callback,
                        PJRT_Error* error);
  // Frees `callback` without fulfilling it.
  void (*destroy)(PJRT_FulfillAliasRawBufferCallback* callback);
} PJRT_FulfillAliasRawBufferCallback_FunctionTable;

struct PJRT_FulfillAliasRawBufferCallback {
  const PJRT_FulfillAliasRawBufferCallback_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_FulfillAliasRawBufferCallback_FunctionTable,
                          destroy);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_FulfillAliasRawBufferCallback, vtable);

typedef struct PJRT_ExecutableLoadState PJRT_ExecutableLoadState;

typedef struct PJRT_ExecutableLoadState_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Increments the reference count of `load_state`.
  void (*inc_ref)(PJRT_ExecutableLoadState* load_state);
  // Decrements the reference count of `load_state`, destroying it when it
  // reaches zero.
  void (*dec_ref)(PJRT_ExecutableLoadState* load_state);
  // Marks `load_state` as deleted and releases associated runtime state.
  void (*delete_load_state)(PJRT_ExecutableLoadState* load_state);
  // Returns true if `load_state` has been deleted.
  bool (*is_deleted)(const PJRT_ExecutableLoadState* load_state);
  // Clears any execution state cached in `load_state`.
  PJRT_NO_DISCARD PJRT_Error* (*clear_execution_state)(
      PJRT_ExecutableLoadState* load_state);
  // Preloads `executable` (borrowed) into `load_state`.
  PJRT_NO_DISCARD PJRT_Error* (*preload)(PJRT_ExecutableLoadState* load_state,
                                         PJRT_Executable* executable);
  // Configures multi-slice state for `executable` (borrowed) using
  // `multi_slice_config` (borrowed, may be nullptr).
  PJRT_NO_DISCARD PJRT_Error* (*setup_multi_slice_config)(
      const PJRT_ExecutableLoadState* load_state, PJRT_Executable* executable,
      const PJRT_MultiSlice_Config* multi_slice_config);
} PJRT_ExecutableLoadState_FunctionTable;

struct PJRT_ExecutableLoadState {
  const PJRT_ExecutableLoadState_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutableLoadState_FunctionTable,
                          setup_multi_slice_config);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutableLoadState, vtable);

typedef struct PJRT_AsyncWorkRunner PJRT_AsyncWorkRunner;

typedef struct PJRT_AsyncWorkRunner_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Frees `runner`.
  void (*destroy)(PJRT_AsyncWorkRunner* runner);
  // Schedules `task` (ownership transferred) for asynchronous execution.
  void (*execute)(PJRT_AsyncWorkRunner* runner, PJRT_OnceCallback* task);
} PJRT_AsyncWorkRunner_FunctionTable;

struct PJRT_AsyncWorkRunner {
  const PJRT_AsyncWorkRunner_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_AsyncWorkRunner_FunctionTable, execute);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_AsyncWorkRunner, vtable);

typedef struct PJRT_HostMemoryAllocateOptions {
  size_t struct_size;
  int numa_node;
  bool has_local_device_id;
  int32_t local_device_id;
} PJRT_HostMemoryAllocateOptions;

PJRT_DEFINE_STRUCT_TRAITS(PJRT_HostMemoryAllocateOptions, local_device_id);

typedef struct PJRT_HostMemoryAllocator PJRT_HostMemoryAllocator;

typedef struct PJRT_HostMemoryAllocator_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Frees `allocator`.
  void (*destroy)(PJRT_HostMemoryAllocator* allocator);
  // Allocates `size` bytes of host memory using `options` (may be nullptr for
  // defaults). Returns nullptr on failure or when `size == 0`. When non-null,
  // populates `out_deleter` and `out_deleter_arg`.
  void* (*allocate)(PJRT_HostMemoryAllocator* allocator, size_t size,
                    const PJRT_HostMemoryAllocateOptions* options,
                    void (**out_deleter)(void* ptr, void* arg),
                    void** out_deleter_arg);
} PJRT_HostMemoryAllocator_FunctionTable;

struct PJRT_HostMemoryAllocator {
  const PJRT_HostMemoryAllocator_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_HostMemoryAllocator_FunctionTable, allocate);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_HostMemoryAllocator, vtable);

typedef struct PJRT_RawRuntimeAbiVersion PJRT_RawRuntimeAbiVersion;

typedef struct PJRT_RawRuntimeAbiVersion_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Frees `abi_version`.
  void (*destroy)(PJRT_RawRuntimeAbiVersion* abi_version);
  // Returns the platform ID associated with `abi_version`.
  uint64_t (*platform_id)(const PJRT_RawRuntimeAbiVersion* abi_version);
  // Serializes `abi_version` to a PjRtRuntimeAbiVersionProto. On success, the
  // caller must free `out_holder` via `out_deleter(out_holder)`.
  PJRT_NO_DISCARD PJRT_Error* (*to_proto)(
      const PJRT_RawRuntimeAbiVersion* abi_version,
      const char** out_serialized_proto, size_t* out_serialized_proto_size,
      void** out_holder, void (**out_deleter)(void* holder));
  // Returns nullptr if `abi_version` is compatible with `other_abi_version`.
  PJRT_NO_DISCARD PJRT_Error* (*is_compatible_with_runtime)(
      const PJRT_RawRuntimeAbiVersion* abi_version,
      const PJRT_RawRuntimeAbiVersion* other_abi_version);
} PJRT_RawRuntimeAbiVersion_FunctionTable;

struct PJRT_RawRuntimeAbiVersion {
  const PJRT_RawRuntimeAbiVersion_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_RawRuntimeAbiVersion_FunctionTable,
                          is_compatible_with_runtime);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_RawRuntimeAbiVersion, vtable);

typedef struct PJRT_RawClient PJRT_RawClient;

typedef struct PJRT_RawClient_FunctionTable {
  size_t struct_size;
  size_t instance_size;
  PJRT_Extension_Base* extension_start;
  // Frees the PJRT_RawClient.
  void (*destroy)(PJRT_RawClient* client);
  // Quiesces any background work that may reference the owning client before
  // its members are destroyed.
  void (*quiesce)(PJRT_RawClient* client);
  // Returns true if memory allocations for async transfers in the memory space
  // with `memory_kind_id` should be deferred behind an allocation event.
  bool (*should_create_async_allocation_event)(const PJRT_RawClient* client,
                                               int memory_kind_id);
  // Experimental: Maps memory for fast transfers. May have backend-specific
  // alignment requirements (most backends will require at least a page).
  PJRT_NO_DISCARD PJRT_Error* (*dma_map)(PJRT_RawClient* client, void* data,
                                         size_t size);
  // Experimental: Unmaps memory for fast transfers. Caller is responsible to
  // ensure that all data transfers are complete before calling dma_unmap.
  PJRT_NO_DISCARD PJRT_Error* (*dma_unmap)(PJRT_RawClient* client, void* data);
  // Returns true if the host memory range [data, data + transfer_size) is
  // already DMA-mapped (e.g. pinned on GPU or in a premapped buffer on TPU).
  bool (*is_dma_mapped)(const PJRT_RawClient* client, const void* data,
                        int64_t transfer_size);
  // Returns the NUMA node associated with `local_device_id`.
  int (*get_numa_node)(const PJRT_RawClient* client, int32_t local_device_id);
  // Returns the required alignment for device memory addresses when slicing.
  PJRT_NO_DISCARD PJRT_Error* (*get_device_address_alignment)(
      const PJRT_RawClient* client, size_t* out_alignment);
  // Returns the required byte alignment for host memory when performing DMA.
  size_t (*get_dma_host_alignment)(const PJRT_RawClient* client);
  // Returns the required byte alignment for transfer sizes when performing DMA,
  // or false if unpadded DMA transfers are not supported.
  bool (*get_dma_size_alignment)(const PJRT_RawClient* client,
                                 size_t* out_alignment);
  // Backend-specific handlers for when an OOM is detected during execute.
  void (*call_oom_handlers)(const PJRT_RawClient* client);
  // Records memory statistics for profiling/monitoring.
  void (*record_memory_stats)(PJRT_RawClient* client);
  // Records the number of linearized bytes for H2D or D2H transfers.
  void (*record_linearize_bytes)(PJRT_RawClient* client, bool is_h2d,
                                 size_t bytes);
  // Returns the opaque platform-specific stream used for external ready events
  // on `local_device_id`.
  PJRT_NO_DISCARD PJRT_Error* (*get_stream_for_external_ready_events)(
      const PJRT_RawClient* client, int32_t local_device_id,
      intptr_t* out_stream);
  // Clears allocator memory statistics for `local_device_id`.
  PJRT_NO_DISCARD PJRT_Error* (*clear_memory_stats)(PJRT_RawClient* client,
                                                    int32_t local_device_id);
  // Allocates a caller-owned raw buffer in `memory_space` for execute.
  PJRT_NO_DISCARD PJRT_Error* (*allocate_raw_buffer_for_execute)(
      PJRT_RawClient* client, PJRT_Memory* memory_space,
      size_t on_device_bytes_count, bool retry_on_oom,
      PJRT_RawBuffer** out_buffer);
  // Allocates `num_buffers` caller-owned raw buffers in `memory_space` for
  // execute into caller-allocated `out_buffers[0..num_buffers)`.
  PJRT_NO_DISCARD PJRT_Error* (*allocate_raw_buffers_for_execute)(
      PJRT_RawClient* client, PJRT_Memory* memory_space,
      const size_t* on_device_bytes_counts, size_t num_buffers,
      bool retry_on_oom, PJRT_RawBuffer** out_buffers);
  // Creates a caller-owned linked device event promise and device event.
  PJRT_NO_DISCARD PJRT_Error* (*create_linked_event_promise)(
      PJRT_RawClient* client, int32_t local_device_id, int memory_kind_id,
      const char* debug_info, size_t debug_info_size,
      PJRT_DeviceEventPromise** out_promise, PJRT_DeviceEvent* out_event);
  // Creates a caller-owned device event signaling completion on `stream`.
  PJRT_NO_DISCARD PJRT_Error* (*create_device_event_for_stream)(
      PJRT_RawClient* client, int32_t local_device_id, intptr_t stream,
      PJRT_DeviceEvent* out_event);
  // Updates coordination process info across tasks.
  void (*update_global_process_info)(PJRT_RawClient* client,
                                     const PJRT_ProcessInfo* process_infos,
                                     size_t num_process_infos);
  // Poisons execution `launch_id` on `local_device_id`. Takes ownership of
  // `error`.
  PJRT_NO_DISCARD PJRT_Error* (*poison_execution)(PJRT_RawClient* client,
                                                  int32_t local_device_id,
                                                  int32_t launch_id,
                                                  PJRT_Error* error,
                                                  bool* out_poisoned);
  // Returns true if buffer donation can be recovered after `error`. Takes
  // ownership of `error`.
  bool (*can_recover_donation)(const PJRT_RawClient* client, PJRT_Error* error);
  // Enqueues a wait for `event` (ownership transferred) on `stream`.
  PJRT_NO_DISCARD PJRT_Error* (*wait_on_stream)(PJRT_RawClient* client,
                                                int32_t local_device_id,
                                                PJRT_DeviceEvent event,
                                                intptr_t stream);
  // Populates `out_stats` (`device` field unused) with allocator statistics for
  // `local_device_id`.
  PJRT_NO_DISCARD PJRT_Error* (*get_allocator_stats)(
      const PJRT_RawClient* client, int32_t local_device_id,
      PJRT_Device_MemoryStats_Args* out_stats);
  // Imports foreign memory as a caller-owned raw buffer. Takes ownership of
  // `on_delete_callback` (may be nullptr): on success, invokes it when done
  // with `device_ptr`; on error, destroys it without invoking.
  PJRT_NO_DISCARD PJRT_Error* (*import_foreign_memory)(
      PJRT_RawClient* client, PJRT_Memory* memory_space, void* device_ptr,
      size_t size, PJRT_OnceCallback* on_delete_callback, bool is_mutable,
      PJRT_RawBuffer** out_buffer);
  // Allocates a caller-owned raw buffer in `memory_space` after optional
  // `allocate_after` (ownership transferred; `{nullptr, nullptr}` if none).
  PJRT_NO_DISCARD PJRT_Error* (*allocate_raw_buffer)(
      PJRT_RawClient* client, PJRT_Memory* memory_space,
      size_t on_device_bytes_count, bool retry_on_oom,
      PJRT_DeviceEvent allocate_after, PJRT_RawBuffer** out_buffer);
  // Enqueues `execute_fn` (ownership transferred) to run on `local_device_id`.
  void (*launch_on_device)(const PJRT_RawClient* client,
                           int32_t local_device_id,
                           PJRT_OnceCallback* execute_fn);
  // Creates a caller-owned raw buffer alias and one-shot fulfillment callback.
  PJRT_NO_DISCARD PJRT_Error* (*create_raw_buffer_channel)(
      PJRT_RawClient* client, PJRT_Memory* memory_space,
      size_t on_device_bytes_count, PJRT_RawBuffer** out_buffer,
      PJRT_FulfillAliasRawBufferCallback** out_fulfill_callback);
  // Creates a caller-owned executable load state for `load_options` (may be
  // nullptr for default options).
  PJRT_NO_DISCARD PJRT_Error* (*make_load_state)(
      PJRT_RawClient* client, const PJRT_LoadOptions* load_options,
      PJRT_ExecutableLoadState** out_load_state);
  // Returns true if execution should be retried after OOM. Takes ownership of
  // `prepare_status`.
  bool (*should_retry_on_oom)(PJRT_RawClient* client, int attempts,
                              int32_t local_device_id,
                              PJRT_ExecutableLoadState* load_state,
                              PJRT_Error* prepare_status);
  // Returns the borrowed async work runner for `client`, or nullptr if none.
  PJRT_AsyncWorkRunner* (*get_async_work_runner)(const PJRT_RawClient* client);
  // Returns the borrowed host memory allocator for `client`, or nullptr if not
  // supported.
  PJRT_HostMemoryAllocator* (*get_host_memory_allocator)(
      const PJRT_RawClient* client);
  // Returns a caller-owned runtime ABI version for `client`.
  PJRT_NO_DISCARD PJRT_Error* (*runtime_abi_version)(
      const PJRT_RawClient* client, PJRT_RawRuntimeAbiVersion** out_version);
  // Translates a subslice-relative device ID from `executable` (borrowed)
  // compiled for a subslice into a full-topology global device ID given
  // `computation_origin`.
  PJRT_NO_DISCARD PJRT_Error* (*translate_subslice_device_id)(
      const PJRT_RawClient* client, int64_t subslice_device_id,
      const PJRT_Executable* executable, const int32_t* computation_origin,
      size_t computation_origin_size, int32_t* out_global_device_id);
} PJRT_RawClient_FunctionTable;

struct PJRT_RawClient {
  const PJRT_RawClient_FunctionTable* vtable;
};

PJRT_DEFINE_STRUCT_TRAITS(PJRT_RawClient_FunctionTable,
                          translate_subslice_device_id);
PJRT_DEFINE_STRUCT_TRAITS(PJRT_RawClient, vtable);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // XLA_PJRT_C_PJRT_C_API_RAW_CLIENT_H_
