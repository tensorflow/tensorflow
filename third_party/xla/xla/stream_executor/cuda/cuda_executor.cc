/* Copyright 2015 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/cuda_executor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

#if defined(__linux__)
#include <unistd.h>
#endif

#include "cub/version.cuh"
#include "absl/algorithm/container.h"
#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/cuda_runtime_api.h"
#include "third_party/gpus/cuda/include/driver_types.h"
#include "third_party/gpus/cuda/nvml/include/nvml.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/core/collectives/collectives.h"
#include "xla/core/collectives/collectives_registry.h"
#include "xla/debug_options_flags.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_command_buffer.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_context.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/cuda/cuda_event.h"
#include "xla/stream_executor/cuda/cuda_host_allocator.h"
#include "xla/stream_executor/cuda/cuda_kernel.h"
#include "xla/stream_executor/cuda/cuda_memory_reservation.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_raw_memory_allocation.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/cuda/cuda_stream.h"
#include "xla/stream_executor/cuda/cuda_timer.h"
#include "xla/stream_executor/cuda/cuda_unified_allocator.h"
#include "xla/stream_executor/cuda/cuda_version_parser.h"
#include "xla/stream_executor/cuda/cudnn_api_wrappers.h"
#include "xla/stream_executor/cuda/green_context.h"
#include "xla/stream_executor/cuda/locality_domain.h"
#include "xla/stream_executor/cuda/tma_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/event_based_timer.h"
#include "xla/stream_executor/fft.h"
#include "xla/stream_executor/generic_memory_allocation.h"
#include "xla/stream_executor/generic_memory_allocator.h"
#include "xla/stream_executor/gpu/context.h"
#include "xla/stream_executor/gpu/core_info.h"
#include "xla/stream_executor/gpu/dma_buf.h"
#include "xla/stream_executor/gpu/gpu_executor.h"
#include "xla/stream_executor/gpu/multicast_memory.h"
#include "xla/stream_executor/gpu/read_numa_node.h"
#include "xla/stream_executor/gpu/scoped_activate_context.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_args_packing_spec.h"
#include "xla/stream_executor/kernel_metadata.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_allocator.h"
#include "xla/stream_executor/memory_reservation.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/module_spec.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/plugin_registry.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/tensor_map.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/macros.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/env_var.h"
#include "xla/util.h"
#include "tsl/platform/numa.h"
#include "tsl/platform/numbers.h"

namespace stream_executor {
namespace gpu {

namespace {
std::string FabricInforStateToString(nvmlGpuFabricState_t state) {
  switch (state) {
    case NVML_GPU_FABRIC_STATE_NOT_SUPPORTED:
      return "NOT_SUPPORTED";
    case NVML_GPU_FABRIC_STATE_NOT_STARTED:
      return "NOT_STARTED";
    case NVML_GPU_FABRIC_STATE_IN_PROGRESS:
      return "IN_PROGRESS";
    case NVML_GPU_FABRIC_STATE_COMPLETED:
      return "COMPLETED";
    default:
      return absl::StrCat("UNKNOWN (", state, ")");
  }
}

std::string P2PStatusToString(nvmlGpuP2PStatus_t status) {
  switch (status) {
    case NVML_P2P_STATUS_OK:
      return "OK";
    case NVML_P2P_STATUS_CHIPSET_NOT_SUPPORTED:
      return "CHIPSET_NOT_SUPPORTED";
    case NVML_P2P_STATUS_GPU_NOT_SUPPORTED:
      return "GPU_NOT_SUPPORTED";
    case NVML_P2P_STATUS_IOH_TOPOLOGY_NOT_SUPPORTED:
      return "IOH_TOPOLOGY_NOT_SUPPORTED";
    case NVML_P2P_STATUS_DISABLED_BY_REGKEY:
      return "DISABLED_BY_REGKEY";
    case NVML_P2P_STATUS_NOT_SUPPORTED:
      return "NOT_SUPPORTED";
    default:
      return absl::StrCat("UNKNOWN (", status, ")");
  }
}

bool ShouldLaunchDelayKernel() {
  // Only launch the delay kernel if CUDA_LAUNCH_BLOCKING is not set to 1.
  static bool value = [] {
    const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    return !blocking || absl::string_view{blocking} != "1";
  }();
  return value;
}

// CUDA driver routines may require a large amount of stack (particularly
// cuModuleLoadDataEx, in our experience). To avoid stack overflow when using
// stack-limited threads (such as those spawned by a default-argument
// thread::ThreadPool on some platforms), we run certain routines in this pool
// and wait for completion.
tsl::thread::ThreadPool* GetDriverExecutor() {
  static tsl::thread::ThreadPool* const thread_pool =
      new tsl::thread::ThreadPool(tsl::Env::Default(), tsl::ThreadOptions(),
                                  "cuda_driver", 1);
  return thread_pool;
}

// Loads ptx_contents with the CUDA driver's PTX JIT and return the resulting
// handle. Any error logs that are produced are logged internally.
absl::StatusOr<CUmodule> LoadPtx(Context* context, const char* ptx_contents) {
  absl::Notification notification;
  absl::Status returned_status = absl::OkStatus();
  CUmodule module;
  GetDriverExecutor()->Schedule(
      [context, ptx_contents, &module, &returned_status, &notification]() {
        ScopedActivateContext activation(context);
        void* ptx_data = const_cast<char*>(ptx_contents);
        static const unsigned int kLogBufferBytesLimit = 1024;
        unsigned int error_log_buffer_bytes = kLogBufferBytesLimit;
        unsigned int info_log_buffer_bytes = kLogBufferBytesLimit;
        absl::InlinedVector<char, 4> error_log_buffer(error_log_buffer_bytes);
        absl::InlinedVector<char, 4> info_log_buffer(info_log_buffer_bytes);
        bool log_verbose = true;
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                                  CU_JIT_ERROR_LOG_BUFFER,
                                  CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                                  CU_JIT_INFO_LOG_BUFFER, CU_JIT_LOG_VERBOSE};
        // Note that the driver API wants the contents of this values to be
        // stored in an array of void*s, so we coerce them accordingly.
        void* option_values[] = {
            absl::bit_cast<void*>(uintptr_t(error_log_buffer_bytes)),
            absl::bit_cast<void*>(error_log_buffer.data()),
            absl::bit_cast<void*>(uintptr_t(info_log_buffer_bytes)),
            absl::bit_cast<void*>(info_log_buffer.data()),
            absl::bit_cast<void*>(uintptr_t(log_verbose))};
        CHECK(TF_ARRAYSIZE(options) == TF_ARRAYSIZE(option_values));

        absl::Status status;
        status = cuda::ToStatus(cuModuleLoadDataEx(
            &module, ptx_data, TF_ARRAYSIZE(options), options, option_values));

        // The PTX JIT mutates the values in the option values array to reflect
        // the size of the logs it output; now that we've made the call, read
        // the values back out.
        error_log_buffer_bytes = reinterpret_cast<uintptr_t>(option_values[0]);
        info_log_buffer_bytes = reinterpret_cast<uintptr_t>(option_values[2]);
        CHECK_LE(error_log_buffer_bytes, kLogBufferBytesLimit);
        CHECK_LE(info_log_buffer_bytes, kLogBufferBytesLimit);

        if (!status.ok()) {
          XLA_LOG_DEVICE(ERROR, context->device_ordinal())
              << "Failed to load PTX text as a module: " << status;
          // As a precaution for null termination of the API-provided value,
          // ensure that at least the last byte is null.
          error_log_buffer[error_log_buffer_bytes ? error_log_buffer_bytes - 1
                                                  : 0] = '\0';
          XLA_LOG_DEVICE(ERROR, context->device_ordinal())
              << "Error log buffer (" << error_log_buffer_bytes
              << " bytes): " << error_log_buffer.data();
          if (absl::StrContains(error_log_buffer.data(),
                                "Register allocation failed")) {
            returned_status = absl::ResourceExhaustedError(absl::StrFormat(
                "[%d] Failed to load PTX text as a module (register "
                "allocation failed): %s",
                context->device_ordinal(), status.ToString()));
          } else {
            returned_status = status;
          }
          notification.Notify();
          return;
        }

        XLA_VLOG_DEVICE(3, context->device_ordinal())
            << "PTX compilation info log (" << info_log_buffer_bytes
            << " bytes): " << info_log_buffer.data();
        XLA_VLOG_DEVICE(3, context->device_ordinal())
            << "PTX compilation error log (" << error_log_buffer_bytes
            << " bytes): " << error_log_buffer.data();
        CHECK(module != nullptr);
        notification.Notify();
      });
  notification.WaitForNotification();

  ABSL_RETURN_IF_ERROR(returned_status);
  return module;
}

// Loads cubin_bytes with the CUDA driver's blob loading interface and stores
// the resulting handle in "module".
absl::StatusOr<CUmodule> LoadCubin(Context* context, const char* cubin_bytes) {
  ScopedActivateContext activation(context);
  CUmodule module;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuModuleLoadData(&module, cubin_bytes),
      absl::StrCat(xla::XlaFormatDevice(context->device_ordinal()),
                   "Failed to load in-memory CUBIN "
                   "(compiled for a different GPU?).")));
  return module;
}

// Retrieves a named kernel from a loaded module, and return the CUfunction
// handle on success. Neither kernel_name nor function may be null. No ownership
// is taken of kernel_name.
absl::StatusOr<CUfunction> GetModuleFunction(Context* context, CUmodule module,
                                             const char* kernel_name) {
  ScopedActivateContext activated{context};
  CHECK(module != nullptr && kernel_name != nullptr);
  cudaError_t cuda_error = cudaPeekAtLastError();
  if (cuda_error != cudaSuccess) {
    return absl::InternalError(
        absl::StrCat(xla::XlaFormatDevice(context->device_ordinal()),
                     "There was an error before calling cuModuleGetFunction (",
                     cuda_error, "): ", cudaGetErrorName(cuda_error), " : ",
                     cudaGetErrorString(cuda_error)));
  }
  CUfunction function;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuModuleGetFunction(&function, module, kernel_name),
      absl::StrCat(xla::XlaFormatDevice(context->device_ordinal()),
                   "Failed to get module function ", kernel_name)));
  return function;
}

// Retrieves a named global/constant symbol from a loaded module, and returns
// a device pointer and size of the symbol on success. symbol_name may not be
// null. At least one of dptr or bytes should not be null. No ownership is
// taken of symbol_name.
absl::Status GetModuleSymbol(Context* context, CUmodule module,
                             const char* symbol_name, CUdeviceptr* dptr,
                             size_t* bytes) {
  ScopedActivateContext activated{context};
  CHECK(module != nullptr && symbol_name != nullptr &&
        (dptr != nullptr || bytes != nullptr));
  return cuda::ToStatus(
      cuModuleGetGlobal(dptr, bytes, module, symbol_name),
      absl::StrCat("Failed to get symbol '", symbol_name, "'"));
}

// Unloads module from the current context via cuModuleUnload.
void UnloadCudaModule(Context* context, CUmodule module) {
  ScopedActivateContext activated{context};
  auto status = cuda::ToStatus(cuModuleUnload(module));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, context->device_ordinal())
        << "Failed to unload module " << module << "; leaking: " << status;
  }
}

// Returns the integer output of cuDeviceGetAttribute.
absl::StatusOr<int> GetDeviceAttribute(CUdevice_attribute attribute,
                                       CUdevice device) {
  int val;
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuDeviceGetAttribute(&val, attribute, device)));
  return val;
}

// Returns the name of the device.
absl::StatusOr<std::string> GetDeviceName(CUdevice device) {
  std::array<char, 64> chars;
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuDeviceGetName(chars.data(), chars.size() - 1, device),
                     "Failed to get device name"));
  chars[chars.size() - 1] = '\0';
  return std::string(chars.data());
}

// Returns the compute capability for the device; i.e (3, 5).
absl::StatusOr<CudaComputeCapability> GetComputeCapability(CUdevice device) {
  int cc_major = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGetAttribute(
      &cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)));

  int cc_minor = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGetAttribute(
      &cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)));

  bool has_accelerated_features = cc_major >= 9;
  return CudaComputeCapability(
      cc_major, cc_minor,
      has_accelerated_features
          ? CudaComputeCapability::FeatureExtension::kAcceleratedFeatures
          : CudaComputeCapability::FeatureExtension::kNone);
}

// Helper function that turns the integer output of cuDeviceGetAttribute to type
// T and wraps it in a absl::StatusOr.
template <typename T>
static absl::StatusOr<T> GetSimpleAttribute(CUdevice device,
                                            CUdevice_attribute attribute) {
  int value = -1;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetAttribute(&value, attribute, device),
      absl::StrCat("Could not retrieve CUDA device attribute (", attribute)));
  T converted = value;
  return converted;
}

// Returns the number of multiprocessors on the device (note that the device
// may be multi-GPU-per-board).
absl::StatusOr<int> GetMultiprocessorCount(CUdevice device) {
  return GetSimpleAttribute<int>(device,
                                 CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
}

absl::StatusOr<int64_t> GetMaxSharedMemoryPerCore(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
}

absl::StatusOr<int64_t> GetMaxSharedMemoryPerBlock(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
}

absl::StatusOr<int64_t> GetMaxSharedMemoryPerBlockOptin(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
}

int64_t GetMaxOversizedSharedMemoryPerBlock(CUdevice device) {
#if CUDA_VERSION >= 13040
  int driver_version = 0;
  if (cuDriverGetVersion(&driver_version) != CUDA_SUCCESS ||
      driver_version < 13040) {
    return 0;
  }
  return GetSimpleAttribute<int64_t>(
             device, CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK)
      .value_or(0);
#else
  (void)device;
  return 0;
#endif
}

absl::StatusOr<int64_t> GetReservedSharedMemoryPerBlock(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK);
}

absl::StatusOr<int64_t> GetMaxBlocksPerMultiprocessor(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);
}

absl::StatusOr<int64_t> GetMaxThreadsPerMultiprocessor(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
}

absl::StatusOr<int64_t> GetMaxRegistersPerBlock(CUdevice device) {
  return GetSimpleAttribute<int64_t>(
      device, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
}

absl::StatusOr<int64_t> GetThreadsPerWarp(CUdevice device) {
  return GetSimpleAttribute<int64_t>(device, CU_DEVICE_ATTRIBUTE_WARP_SIZE);
}

absl::Status GetGridLimits(int* x, int* y, int* z, CUdevice device) {
  int value;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device),
      "Could not get device attribute"));
  *x = value;

  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, device),
      "Could not get device attribute"));
  *y = value;

  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, device),
      "Could not get device attribute"));
  *z = value;
  return absl::OkStatus();
}

// Returns the device associated with the given device_ordinal.
absl::StatusOr<CUdevice> GetDevice(int device_ordinal) {
  CUdevice device;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGet(&device, device_ordinal),
                                 "Failed call to cuDeviceGet"));
  return device;
}

// Returns the device associated with the given context.
absl::StatusOr<CUdevice> DeviceFromContext(Context* context) {
  ScopedActivateContext activated{context};
  CUdevice device = -1;
  auto status = cuda::ToStatus(cuCtxGetDevice(&device));
  if (status.ok()) {
    return device;
  }

  return status;
}

bool CanEnablePeerAccess(CUdevice from, CUdevice to) {
  int can_access_peer = -1;
  auto status =
      cuda::ToStatus(cuDeviceCanAccessPeer(&can_access_peer, from, to));
  if (!status.ok()) {
    LOG(ERROR) << "failed to detect peer access capability: " << status;
    return false;
  }

  return can_access_peer;
}

absl::Status EnablePeerAccess(Context* from, Context* to) {
  if (from == to) {
    return absl::OkStatus();  // A context can always access its own
                              // memory.
  }

  ScopedActivateContext activated{from};
  CUresult result = cuCtxEnablePeerAccess(
      absl::down_cast<CudaContext*>(to)->context(), 0 /* = flags */);
  if (result != CUDA_SUCCESS &&
      result != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
    return absl::InternalError(
        absl::StrFormat("failed to enable peer access from %p to %p: %s", from,
                        to, cuda::ToStatus(result).ToString()));
  }

  return absl::OkStatus();
}

// Returns the total amount of memory available on the device.
bool GetDeviceTotalMemory(CUdevice device, uint64_t* result) {
  size_t value{};
  auto status = cuda::ToStatus(cuDeviceTotalMem(&value, device));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, device)
        << "Failed to query total available memory: " << status;
    return false;
  }

  *result = value;
  return true;
}

bool IsEccEnabled(CUdevice device, bool* result) {
  int value = -1;
  auto status = cuda::ToStatus(
      cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_ECC_ENABLED, device));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, device) << "Failed to query ECC status: " << status;
    return false;
  }

  *result = value;
  return true;
}

std::string GetPCIBusID(CUdevice device) {
  // PCI bus id is of the format [domain]:[bus]:[device].[function], and is 13
  // characters long in practice.
  constexpr int kBufferSize = 64;
  std::array<char, kBufferSize> raw_pci_bus_id{};
  absl::Status status = cuda::ToStatus(
      cuDeviceGetPCIBusId(raw_pci_bus_id.data(), kBufferSize, device));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, device)
        << "Failed to query PCI bus id for device: " << status;
    return "";
  }
  if (!absl::c_linear_search(raw_pci_bus_id, '\0')) {
    XLA_LOG_DEVICE(ERROR, device) << "PCI bus id is not null terminated.";
    return "";
  }
  // Lower the hex characters to match sysfs.
  return absl::AsciiStrToLower(absl::string_view(raw_pci_bus_id.data()));
}

bool HostRegister(void* location, uint64_t size) {
  // "Portable" memory is visible to all CUDA contexts. Safe for our use model.
  auto status = cuda::ToStatus(
      cuMemHostRegister(location, size, CU_MEMHOSTREGISTER_PORTABLE));
  if (!status.ok()) {
    LOG(ERROR) << "Error registering host memory at " << location << ": "
               << status;
    return false;
  }
  return true;
}

bool HostUnregister(void* location) {
  auto status = cuda::ToStatus(cuMemHostUnregister(location));
  if (!status.ok()) {
    LOG(ERROR) << "error unregistering host memory at " << location << ": "
               << status;
    return false;
  }
  return true;
}

// Pushes a context that is not a StreamExecutor `Context` onto the calling
// thread's CUDA context stack and pops it again on destruction.
//
// Only raw driver calls may run while it is pushed. `ScopedActivateContext`
// caches the current context in a thread-local and, in an outermost scope,
// calls cuCtxSetCurrent, which would replace this context at the top of the
// stack, so the pop would remove the caller's context instead.
class ScopedPushContext final {
 public:
  explicit ScopedPushContext(CUcontext context)
      : context_(context), status_(cuda::ToStatus(cuCtxPushCurrent(context))) {}

  ScopedPushContext(const ScopedPushContext&) = delete;
  ScopedPushContext& operator=(const ScopedPushContext&) = delete;

  ~ScopedPushContext() {
    if (!status_.ok()) {
      return;
    }
    CUcontext popped = nullptr;
    absl::Status status = cuda::ToStatus(cuCtxPopCurrent(&popped));
    if (!status.ok()) {
      LOG(ERROR) << "Failed to pop CUDA context " << context_ << ": " << status;
    } else if (popped != context_) {
      LOG(ERROR) << "Popped CUDA context " << popped << " instead of "
                 << context_;
    }
  }

  const absl::Status& status() const { return status_; }

 private:
  CUcontext context_;
  absl::Status status_;
};

// If true (the default), host memory is registered in a context shared by all
// executors (see GetHostMemoryRegisterContext) instead of the primary contexts.
// This avoids deadlocks when host memory is unregistered while collectives are
// in flight. The shared context costs device memory (about 400 MiB on the
// device it's created on), so set this to false to register host memory in
// the primary contexts instead.
constexpr absl::string_view kRegisterHostMemoryInSharedContextEnvVar =
    "XLA_CUDA_REGISTER_HOST_MEMORY_IN_SHARED_CONTEXT";

// Creates a context on `device` that is only used to register host memory.
//
// cuMemHostUnregister synchronizes the context the memory was registered in
// while holding that context's lock: it waits for all of its streams, and no
// other thread can launch work or enqueue copies in it meanwhile. In the
// primary context this can deadlock with an in-flight collective whose other
// side can't be launched until a copy in the primary context is enqueued. This
// context has no streams, so unregistering memory registered in it waits for
// nothing and doesn't block any primary context. The memory is registered
// as portable, so it's still treated as pinned in all contexts.
absl::StatusOr<CUcontext> CreateHostMemoryRegisterContext(CUdevice device) {
  // cuCtxCreate takes different arguments in CUDA 12 and 13 headers.
  // cuCtxCreate_v4 has the same signature in both, but needs a 12.5+ driver.
  int driver_version = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDriverGetVersion(&driver_version)));
  if (driver_version < 12050) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "Creating a CUDA context requires CUDA driver 12.5 or newer, found %d",
        driver_version));
  }
  CUcontext context = nullptr;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuCtxCreate_v4(
      &context, /*ctxCreateParams=*/nullptr, /*flags=*/0, device)));

  // No kernels run in this context, so it doesn't need the per-thread local
  // memory that the default stack size reserves for every resident thread
  // (about 300 MiB of device memory on GB300). cuCtxSetLimit applies to the
  // current context, which cuCtxCreate set to the new one.
  absl::Status limit_status =
      cuda::ToStatus(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 0));
  if (!limit_status.ok()) {
    LOG(WARNING) << "Failed to set the stack size limit of the host memory "
                    "registration context: "
                 << limit_status;
  }

  // Pop the new context again so the caller's current context is unchanged.
  CUcontext popped = nullptr;
  absl::Status pop_status = cuda::ToStatus(cuCtxPopCurrent(&popped));
  if (!pop_status.ok()) {
    cuCtxDestroy(context);
    return pop_status;
  }
  return context;
}

// Returns the context that host memory is registered in, or nullptr to register
// it in the calling executor's primary context.
//
// Unless kRegisterHostMemoryInSharedContextEnvVar is false, the first call
// creates the shared context, which all executors then use for the life of the
// process. One context is enough: the memory is registered as portable, so
// every context treats it as pinned, and unregistering it only waits for the
// shared context, whichever context the caller has current. If the shared
// context can't be created, all executors use their primary contexts.
//
// The shared context is created on `device`, the device of the executor making
// the first call. In PjRt that is always the client's first device, since
// DmaMap and the pinned host memory allocator register through it. Other
// callers may get it on whichever device registers first. The device only
// determines which GPU holds the context's memory, not correctness, and it's
// never a GPU that this process doesn't use.
CUcontext GetHostMemoryRegisterContext(CUdevice device) {
  static const CUcontext context = [device]() -> CUcontext {
    bool enabled = true;
    if (absl::Status status =
            tsl::ReadBoolFromEnvVar(kRegisterHostMemoryInSharedContextEnvVar,
                                    /*default_val=*/true, &enabled);
        !status.ok()) {
      LOG(WARNING) << "Ignoring " << kRegisterHostMemoryInSharedContextEnvVar
                   << ": " << status;
    }
    if (!enabled) {
      return nullptr;
    }
    absl::Time start = absl::Now();
    absl::StatusOr<CUcontext> context = CreateHostMemoryRegisterContext(device);
    if (!context.ok()) {
      LOG(ERROR) << "Failed to create a CUDA context for registering host "
                    "memory, registering it in the primary contexts instead ("
                 << kRegisterHostMemoryInSharedContextEnvVar
                 << " is ignored): " << context.status();
      return nullptr;
    }
    LOG(INFO) << "Created a CUDA context on device " << device
              << " for registering host memory in " << absl::Now() - start;
    return *context;
  }();
  return context;
}

// Runs `driver_call` with the host memory registration context (see
// GetHostMemoryRegisterContext) pushed, if there is one. The caller must have
// its primary context active, so the calling thread is left in the same state
// whether or not a shared context is used. Returns false without running
// `driver_call` if the shared context can't be pushed.
bool RunInHostMemoryRegisterContext(CUdevice device,
                                    absl::FunctionRef<bool()> driver_call) {
  std::optional<ScopedPushContext> shared_context;
  if (CUcontext context = GetHostMemoryRegisterContext(device);
      context != nullptr) {
    shared_context.emplace(context);
    if (!shared_context->status().ok()) {
      LOG(ERROR) << "Failed to push the host memory registration context: "
                 << shared_context->status();
      return false;
    }
  }
  return driver_call();
}

absl::StatusOr<bool> IsVmmSupported(CUdevice device) {
  int deviceSupportsVmm = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGetAttribute(
      &deviceSupportsVmm,
      CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device)));
  return deviceSupportsVmm;
}

CUmemAccessDesc GetVmmAccessDesc(int device) {
  CUmemAccessDesc descriptor = {};
  descriptor.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  descriptor.location.id = device;
  descriptor.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return descriptor;
}

absl::StatusOr<bool> IsMulticastSupported(CUdevice device) {
  int driver_version = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDriverGetVersion(&driver_version)));
  if (driver_version < 12010) {
    return false;
  }
  int is_multicast_supported = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetAttribute(&is_multicast_supported,
                           CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device)));
  return is_multicast_supported;
}

absl::StatusOr<bool> IsDmaBufSupported(CUdevice device) {
#if defined(__linux__)
  constexpr bool kIsLinux = true;
#else
  constexpr bool kIsLinux = false;
#endif
  if constexpr (!kIsLinux) {
    return false;
  }
  int is_supported = 0;
  CUresult result = cuDeviceGetAttribute(
      &is_supported, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, device);
  if (result == CUDA_ERROR_NOT_SUPPORTED ||
      result == CUDA_ERROR_INVALID_VALUE) {
    return false;
  }
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(result));
  return is_supported != 0;
}

absl::StatusOr<uint64_t> GetHostPageSize() {
#if defined(__linux__)
  const int64_t page_size_raw = sysconf(_SC_PAGESIZE);
  if (page_size_raw <= 0) {
    return absl::InternalError("Failed to query host page size.");
  }
  return static_cast<uint64_t>(page_size_raw);
#else
  return absl::UnimplementedError("dma-buf export is only supported on Linux.");
#endif
}

absl::StatusOr<CUmulticastObjectProp> CreateMulticastObjectProperties(
    int num_devices, size_t size) {
  CUmulticastObjectProp multicast_properties;
  memset(&multicast_properties, 0, sizeof(CUmulticastObjectProp));
  multicast_properties.numDevices = num_devices;

  multicast_properties.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  multicast_properties.flags = 0;

  size_t multicast_granularity = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMulticastGetGranularity(&multicast_granularity, &multicast_properties,
                                CU_MULTICAST_GRANULARITY_RECOMMENDED)));

  // Align up the size to the multicast granularity.
  multicast_properties.size =
      xla::RoundUpTo<size_t>(size, multicast_granularity);
  return multicast_properties;
}

absl::Status ToStatus(nvmlReturn_t result) {
  if (result == NVML_SUCCESS) {
    return absl::OkStatus();
  }
  // NVML library is not a part of the CUDA toolkit, so there might be a
  // situation when user is using newer CUDA, but the host NVML
  // version doen't have the required functions.
  if (result == NVML_ERROR_FUNCTION_NOT_FOUND) {
    return absl::InternalError("NVML library doesn't have required functions.");
  }
  return absl::InternalError(absl::StrFormat("Nvml call failed with %d(%s).",
                                             result, nvmlErrorString(result)));
}

// CUDA and Nvml can have different device ordering.
absl::StatusOr<nvmlDevice_t> GetNvmlDevice(const std::string& pci_bus_id) {
  nvmlDevice_t device;
  ABSL_RETURN_IF_ERROR(
      ToStatus(nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.c_str(), &device)));
  return device;
}

absl::StatusOr<int64_t> GetDevicePcieBandwidth(nvmlDevice_t nvml_device) {
  // nvmlDeviceGetPcieSpeed returns wrong information. Verified with
  // nvbandwidth.
  unsigned int link_gen, link_width;
  nvmlReturn_t result =
      nvmlDeviceGetCurrPcieLinkGeneration(nvml_device, &link_gen);
  ABSL_RETURN_IF_ERROR(ToStatus(result));

  result = nvmlDeviceGetCurrPcieLinkWidth(nvml_device, &link_width);
  ABSL_RETURN_IF_ERROR(ToStatus(result));

  // PCIe v1 single lane speed. 0.25 GB/s
  int64_t lane_speed = 0.25 * 1024 * 1024 * 1024;
  for (int i = 1; i < link_gen; i++) {
    lane_speed *= 2;
  }

  return lane_speed * link_width;
}

absl::StatusOr<unsigned int> GetNvLinkCount(nvmlDevice_t nvml_device) {
  nvmlFieldValue_t field_value = {};
  field_value.fieldId = NVML_FI_DEV_NVLINK_LINK_COUNT;
  ABSL_RETURN_IF_ERROR(
      ToStatus(nvmlDeviceGetFieldValues(nvml_device, 1, &field_value)));
  if (field_value.nvmlReturn == NVML_ERROR_NOT_SUPPORTED) {
    return 0;
  }
  ABSL_RETURN_IF_ERROR(ToStatus(field_value.nvmlReturn));
  if (field_value.valueType != NVML_VALUE_TYPE_UNSIGNED_INT) {
    return absl::InternalError(
        absl::StrFormat("Unexpected NVLink count value type: %d",
                        static_cast<int>(field_value.valueType)));
  }
  return field_value.value.uiVal;
}

absl::StatusOr<int> GetNumberOfActiveP2PNvlinks(nvmlDevice_t nvml_device) {
  int p2p_links = 0;

  ABSL_ASSIGN_OR_RETURN(unsigned int nvlink_count, GetNvLinkCount(nvml_device));
  for (unsigned int i = 0; i < nvlink_count; i++) {
    nvmlEnableState_t is_active = NVML_FEATURE_DISABLED;
    nvmlReturn_t result = nvmlDeviceGetNvLinkState(nvml_device, i, &is_active);
    if (result == NVML_ERROR_NOT_SUPPORTED) {
      break;
    }
    ABSL_RETURN_IF_ERROR(ToStatus(result));
    if (is_active == NVML_FEATURE_DISABLED) {
      break;
    }

    uint32_t supported_p2p = 0;
    result = nvmlDeviceGetNvLinkCapability(
        nvml_device, i, NVML_NVLINK_CAP_P2P_SUPPORTED, &supported_p2p);
    if (result != NVML_ERROR_NOT_SUPPORTED) {
      ABSL_RETURN_IF_ERROR(ToStatus(result));
    }
    if (supported_p2p) {
      ++p2p_links;
    }
  }
  return p2p_links;
}

absl::StatusOr<bool> IsMigDevice(nvmlDevice_t device) {
  unsigned int current_mig_mode = 0;
  unsigned int pending_mig_mode = 0;
  nvmlReturn_t result =
      nvmlDeviceGetMigMode(device, &current_mig_mode, &pending_mig_mode);
  if (result == NVML_SUCCESS && current_mig_mode == NVML_DEVICE_MIG_ENABLE) {
    return true;
  }
  if (result != NVML_SUCCESS && result != NVML_ERROR_NOT_SUPPORTED) {
    ABSL_RETURN_IF_ERROR(ToStatus(result));
  }
  return false;
}

struct FabricInfo {
  std::string cluster_uuid;
  std::string clique_id;
};

absl::StatusOr<FabricInfo> GetDeviceFabricInfo(nvmlDevice_t device) {
#if CUDA_VERSION >= 12040
  ABSL_ASSIGN_OR_RETURN(bool is_mig_device, IsMigDevice(device));
  if (is_mig_device) {
    // Multi-node NVLink is not supported on MIG. See
    // https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html
    return absl::InternalError("Fabric support is disabled on MIG GPU");
  }

  nvmlGpuFabricInfoV_t fabricInfo{nvmlGpuFabricInfo_v2};
  fabricInfo.state = NVML_GPU_FABRIC_STATE_NOT_SUPPORTED;

  nvmlReturn_t result = nvmlDeviceGetGpuFabricInfoV(device, &fabricInfo);
  ABSL_RETURN_IF_ERROR(ToStatus(result));

  if (fabricInfo.state == NVML_GPU_FABRIC_STATE_NOT_SUPPORTED) {
    std::string error_message =
        "[Ignore this message unless multi-node NVLink is used] "
        "CUDA driver version is too low for extracting fabric info (550+ "
        "required), or multi-node NVLink is not available.";
    VLOG(2) << error_message;
    return absl::InternalError(error_message);
  }

  static_assert(sizeof(fabricInfo.clusterUuid) == 16);
  std::string uuid_str = absl::StrFormat(
      "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      fabricInfo.clusterUuid[0], fabricInfo.clusterUuid[1],
      fabricInfo.clusterUuid[2], fabricInfo.clusterUuid[3],
      fabricInfo.clusterUuid[4], fabricInfo.clusterUuid[5],
      fabricInfo.clusterUuid[6], fabricInfo.clusterUuid[7],
      fabricInfo.clusterUuid[8], fabricInfo.clusterUuid[9],
      fabricInfo.clusterUuid[10], fabricInfo.clusterUuid[11],
      fabricInfo.clusterUuid[12], fabricInfo.clusterUuid[13],
      fabricInfo.clusterUuid[14], fabricInfo.clusterUuid[15]);

  return FabricInfo{uuid_str, absl::StrCat(fabricInfo.cliqueId)};
#else   // CUDA_VERSION >= 12040
  std::string error_message = "NVML usage is not supported";
  VLOG(2) << error_message;
  return absl::InternalError(error_message);
#endif  // CUDA_VERSION >= 12040
}

absl::StatusOr<SemanticVersion> GetDeviceDriverVersion() {
  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
  nvmlReturn_t result = nvmlSystemGetDriverVersion(
      version, NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE);
  ABSL_RETURN_IF_ERROR(ToStatus(result));
  std::string version_str{version};
  // SemanticVersion expects a three-component X.Y.Z version, but NVIDIA driver
  // versions sometimes only have two; append .0 to fix jax-ml/jax#36564.
  if (absl::c_count(version_str, '.') == 1) {
    version_str += ".0";
  }
  return SemanticVersion::ParseFromString(version_str);
}

}  // namespace

// Given const GPU memory, returns a libcuda device pointer datatype, suitable
// for passing directly to libcuda APIs.
//
// N.B. we must lose constness in order to pass a suitable type to the existing
// libcuda APIs, so the caller should take care to only pass the result of const
// GPU memory conversions to libcuda functions which will honor constness.
static CUdeviceptr AsCudaDevicePtr(const DeviceAddressBase& gpu_mem) {
  return reinterpret_cast<CUdeviceptr>(gpu_mem.opaque());
}

// See description on const version above.
static CUdeviceptr AsCudaDevicePtr(DeviceAddressBase* gpu_mem) {
  return AsCudaDevicePtr(*gpu_mem);
}

absl::StatusOr<DeviceAddressBase> CudaExecutor::GetMemoryRange(
    const DeviceAddressBase& location) const {
  CUdeviceptr device_pointer;
  size_t size;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemGetAddressRange(&device_pointer, &size, AsCudaDevicePtr(location))));
  return DeviceAddressBase(reinterpret_cast<void*>(device_pointer), size);
}

std::unique_ptr<ActivateContext> CudaExecutor::Activate() {
  return std::make_unique<ScopedActivateContext>(cuda_context_);
}

CudaExecutor::~CudaExecutor() {
  CHECK(kernel_to_gpu_binary_.empty()) << "CudaExecutor has live kernels.";
  CHECK(gpu_binary_to_module_.empty()) << "CudaExecutor has loaded modules.";
}

CudaExecutor::VmmMemoryHandle::~VmmMemoryHandle() { CHECK_OK(Release()); }

absl::Status CudaExecutor::VmmMemoryHandle::Release() {
  if (handle_ != 0) {
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle_))));
    handle_ = 0;
  }

  return absl::OkStatus();
}

CudaExecutor::VmmMemoryHandle::VmmMemoryHandle(VmmMemoryHandle&& other) {
  handle_ = other.handle_;
  other.handle_ = 0;
}

CudaExecutor::VmmMemoryHandle& CudaExecutor::VmmMemoryHandle::operator=(
    VmmMemoryHandle&& other) {
  if (this != &other) {
    CHECK_OK(Release());
    handle_ = other.handle_;
    other.handle_ = 0;
  }
  return *this;
}

absl::StatusOr<CudaExecutor::VmmMemoryHandle>
CudaExecutor::RetainVmmMemoryHandle(void* ptr) const {
  ScopedActivateContext activation(cuda_context_);
  CUmemGenericAllocationHandle handle;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemRetainAllocationHandle(&handle, ptr)));

  return CudaExecutor::VmmMemoryHandle(static_cast<uint64_t>(handle));
}

absl::StatusOr<size_t> CudaExecutor::GetVmmGranularity() const {
  CUmemAllocationProp properties =
      BuildVmmAllocationProp(device_, device_allocator_options_);
  size_t granularity = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemGetAllocationGranularity(
      &granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)));
  return granularity;
}

absl::StatusOr<DeviceAddressBase> CudaExecutor::GetAllocationRange(
    void* ptr) const {
  uint64_t alloc_start, alloc_size;
  // RANGE_* describes the whole VA reservation, which can include unmapped
  // addresses and multiple physical allocations. Fabric transfers need the
  // bounds of the mapping backed by the handle containing ptr.
  CUpointer_attribute attrs[2] = {
      CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR,
      CU_POINTER_ATTRIBUTE_MAPPING_SIZE,
  };
  void* results[2] = {&alloc_start, &alloc_size};
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttributes(
      2, attrs, results, reinterpret_cast<CUdeviceptr>(ptr))));
  return DeviceAddressBase(reinterpret_cast<void*>(alloc_start), alloc_size);
}

namespace {

struct __attribute__((__packed__)) FabricHandle {
  CUmemFabricHandle handle;
  uint64_t size;
};

}  // namespace

absl::StatusOr<std::string> CudaExecutor::ExportFabricHandle(void* ptr) const {
  if (GetDeviceDescription().driver_version() < SemanticVersion{12, 3, 0}) {
    return absl::UnimplementedError(
        "ExportFabricHandle requires CUDA driver 12.3 or newer");
  }

  ScopedActivateContext activation(cuda_context_);
  ABSL_ASSIGN_OR_RETURN(VmmMemoryHandle handle, RetainVmmMemoryHandle(ptr));

  FabricHandle fabric_handle;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemExportToShareableHandle(
      &fabric_handle.handle,
      static_cast<CUmemGenericAllocationHandle>(handle.handle()),
      CU_MEM_HANDLE_TYPE_FABRIC, 0)));

  // Import only the mapped allocation exported by this handle, not the larger
  // VA reservation that a growing arena may have reserved around it.
  CUpointer_attribute attrs[1] = {CU_POINTER_ATTRIBUTE_MAPPING_SIZE};
  void* results[1] = {&fabric_handle.size};
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttributes(
      1, attrs, results, reinterpret_cast<CUdeviceptr>(ptr))));

  std::string serialized(sizeof(FabricHandle), '\0');
  memcpy(&serialized[0], &fabric_handle, sizeof(FabricHandle));
  return serialized;
}

absl::StatusOr<DeviceAddressBase> CudaExecutor::ImportFabricHandle(
    absl::string_view serialized) {
  if (GetDeviceDescription().driver_version() < SemanticVersion{12, 3, 0}) {
    return absl::UnimplementedError(
        "ImportFabricHandle requires CUDA driver 12.3 or newer");
  }

  if (serialized.size() != sizeof(FabricHandle)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid fabric handle size: %d", serialized.size()));
  }

  FabricHandle fabric_handle;
  memcpy(&fabric_handle, serialized.data(), sizeof(FabricHandle));

  std::unique_ptr<ActivateContext> activation = Activate();
  CUmemGenericAllocationHandle handle;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemImportFromShareableHandle(
      &handle, &fabric_handle.handle, CU_MEM_HANDLE_TYPE_FABRIC)));
  absl::Cleanup free_handle = [&] {
    absl::Status status = cuda::ToStatus(cuMemRelease(handle));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, device_ordinal())
          << "Failed to free VMM handle during cleanup: " << status;
    }
  };

  ABSL_ASSIGN_OR_RETURN(const size_t granularity, GetVmmGranularity());
  const size_t padded_size =
      xla::RoundUpTo<size_t>(fabric_handle.size, granularity);

  CUdeviceptr ptr;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemAddressReserve(&ptr, padded_size, granularity, 0, 0)));
  absl::Cleanup free_address = [&] {
    absl::Status status = cuda::ToStatus(cuMemAddressFree(ptr, padded_size));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, device_ordinal())
          << "Failed to free VMM address during cleanup: " << status;
    }
  };

  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemMap(ptr, padded_size, 0, handle, 0)));
  absl::Cleanup unmap = [&] {
    absl::Status status = cuda::ToStatus(cuMemUnmap(ptr, padded_size));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, device_ordinal())
          << "Failed to unmap VMM memory during cleanup: " << status;
    }
  };

  CUmemAccessDesc access_desc = GetVmmAccessDesc(device_);
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuMemSetAccess(ptr, padded_size, &access_desc, 1)));

  XLA_VLOG_DEVICE(3, device_ordinal())
      << "Imported ptr=" << absl::bit_cast<void*>(ptr)
      << " requested size: " << fabric_handle.size
      << " padded size: " << padded_size << " granularity: " << granularity;

  std::move(unmap).Cancel();
  std::move(free_address).Cancel();
  std::move(free_handle).Cancel();

  return allocation_tracker_.Track(std::make_unique<CudaDeviceMemoryAllocation>(
      this, reinterpret_cast<void*>(ptr), fabric_handle.size, padded_size,
      handle));
}

absl::StatusOr<DmaBuf> CudaExecutor::ExportDmaBuf(
    const DeviceAddressBase& address) const {
  if (!is_dma_buf_supported_) {
    return absl::UnimplementedError(
        "dma-buf export is not supported on this CUDA device.");
  }
  if (address.opaque() == nullptr || address.size() == 0) {
    return absl::InvalidArgumentError(
        "Cannot export dma-buf for empty device address range.");
  }

  ABSL_ASSIGN_OR_RETURN(const uint64_t page_size, GetHostPageSize());
  const uint64_t addr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(address.opaque()));
  const uint64_t aligned_addr = xla::RoundDownTo<uint64_t>(addr, page_size);
  const uint64_t offset = addr - aligned_addr;
  if (address.size() >
      std::numeric_limits<uint64_t>::max() - offset - (page_size - 1)) {
    return absl::InvalidArgumentError("Device address range size overflow.");
  }
  const uint64_t aligned_size =
      xla::RoundUpTo<uint64_t>(offset + address.size(), page_size);

  ScopedActivateContext activation(cuda_context_);
  int fd = -1;
  CUresult result = cuMemGetHandleForAddressRange(
      &fd, static_cast<CUdeviceptr>(aligned_addr), aligned_size,
      CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, /*flags=*/0);
  if (result == CUDA_ERROR_NOT_SUPPORTED) {
    return absl::UnimplementedError(
        absl::StrCat("cuMemGetHandleForAddressRange not supported: ",
                     cuda::ToStatus(result).message()));
  }
  if (result == CUDA_ERROR_INVALID_VALUE) {
    return absl::InvalidArgumentError(
        absl::StrCat("cuMemGetHandleForAddressRange invalid value: ",
                     cuda::ToStatus(result).message()));
  }
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(result));
  return DmaBuf(fd, offset, aligned_size);
}

absl::StatusOr<std::unique_ptr<MemoryAllocator>>
CudaExecutor::CreateMemoryAllocator(MemorySpace type) {
  if (type == MemorySpace::kUnified) {
    return std::make_unique<CudaUnifiedAllocator>(this);
  }

  if (type == MemorySpace::kCollective) {
    return CudaDeviceAllocator::Create(this, device_allocator_options_);
  }

  if (type == MemorySpace::kHost) {
    return std::make_unique<CudaHostAllocator>(this, numa_node_);
  }

  return absl::UnimplementedError(
      absl::StrFormat("Unsupported memory type %d", type));
}

absl::StatusOr<std::unique_ptr<MemoryReservation>>
CudaExecutor::CreateMemoryReservation(uint64_t size) {
  if (!device_allocator_options_.use_vmm) {
    return absl::UnimplementedError("CUDA VMM is disabled");
  }
  // Use the options probed in Init() (e.g. fabric handles disabled outside a
  // cluster) so the reservation granularity matches physical allocations.
  return CudaMemoryReservation::Create(this, size, device_allocator_options_);
}

absl::StatusOr<std::unique_ptr<MemoryAllocation>>
CudaExecutor::CreatePhysicalMemoryAllocation(uint64_t size) {
  if (!device_allocator_options_.use_vmm) {
    return absl::UnimplementedError("CUDA VMM is disabled");
  }
  return CudaRawMemoryAllocation::Create(this, size, device_allocator_options_);
}

absl::StatusOr<std::unique_ptr<MemoryAllocator>>
CudaExecutor::CreateLocalityDomainMemoryAllocator(int locality_domain_id) {
  ABSL_ASSIGN_OR_RETURN(int domain_count, GetLocalityDomainCount(device_));
  if (domain_count <= 1) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "Locality-domain memory placement requires a device with more than "
        "one locality domain; device %d has %d",
        device_ordinal(), domain_count));
  }
  if (locality_domain_id < 0 || locality_domain_id >= domain_count) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid locality domain id %d; device %d has %d locality domains",
        locality_domain_id, device_ordinal(), domain_count));
  }
  CudaDeviceAllocator::Options options = device_allocator_options_;
  options.locality_domain_id = locality_domain_id;
  return CudaDeviceAllocator::Create(this, options);
}

absl::Status CudaExecutor::Init() {
  ABSL_ASSIGN_OR_RETURN(device_, GetDevice(device_ordinal()));
  const bool vmm_disabled =
      xla::GetDebugOptionsFromFlags().xla_gpu_experimental_vmm_disabled();

  if (!vmm_disabled) {
    ABSL_ASSIGN_OR_RETURN(bool is_vmm_supported, IsVmmSupported(device_));
    if (!is_vmm_supported) {
      return absl::InternalError(absl::StrFormat(
          "Device %d does not support CUDA Virtual Memory Management (VMM). "
          "VMM is required for device memory allocation in XLA. "
          "If it is expected that the VMM API is not available, use the "
          "\"--xla_gpu_experimental_vmm_disabled\" flag. Note that this might "
          "slow down some operations, especially cross-GPU collectives.",
          device_ordinal()));
    }
  }

  ABSL_ASSIGN_OR_RETURN(is_multicast_supported_, IsMulticastSupported(device_));
  ABSL_ASSIGN_OR_RETURN(is_dma_buf_supported_, IsDmaBufSupported(device_));
  ABSL_ASSIGN_OR_RETURN(CudaContext * context,
                   CudaContext::Create(device_ordinal(), device_));
  cuda_context_ = context;
  ABSL_ASSIGN_OR_RETURN(delay_kernels_supported_, DelayKernelIsSupported());
  numa_node_ = ReadNumaNode(GetPCIBusID(device_), device_ordinal())
                   .value_or(tsl::port::kNUMANoAffinity);
  if (numa_node_ == tsl::port::kNUMANoAffinity) {
    XLA_VLOG_DEVICE(2, device_ordinal()) << "Could not determine NUMA node";
  }

  int cuda_device_count = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cudaGetDeviceCount(&cuda_device_count)));
  for (int i = 0; i < cuda_device_count; ++i) {
    if (i == device_ordinal()) {
      peer_access_cache_[i] = true;
      continue;
    }
    peer_access_cache_[i] = CanEnablePeerAccess(device_, i);
  }

  if (vmm_disabled) {
    device_allocator_options_.use_vmm = false;
  } else {
    ABSL_ASSIGN_OR_RETURN(device_allocator_options_,
                     QueryDeviceAllocatorOptions(device_));
    device_allocator_options_.enable_peer_access = absl::c_any_of(
        peer_access_cache_, [](const auto& p) { return p.second; });

    // Disable fabric handle if there are no active P2P NVLinks — using
    // FABRIC+POSIX_FD without a cluster causes allocation failures.
    if (device_allocator_options_.enable_fabric_handle &&
        !GetDeviceDescription().device_interconnect_info().is_in_cluster()) {
      XLA_VLOG_DEVICE(2, device_ordinal())
          << "Disable fabric handle on non-cluster machine.";
      device_allocator_options_.enable_fabric_handle = false;
    }
  }

  ABSL_ASSIGN_OR_RETURN(device_allocator_, CudaDeviceAllocator::Create(
                                          this, device_allocator_options_));
  host_allocator_ = std::make_unique<CudaHostAllocator>(this, numa_node_);

  return absl::OkStatus();
}

absl::StatusOr<bool> CudaExecutor::DelayKernelIsSupported() {
  // Check the assumption that this device supports unified addressing,
  // otherwise skip the delay kernel
  ABSL_ASSIGN_OR_RETURN(
      int status,
      GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, device_));

  return static_cast<bool>(status);
}

absl::StatusOr<ModuleHandle> CudaExecutor::LoadModuleFromCuBin(
    const char* cubin) {
  ModuleHandle module_handle{cubin};
  LoadedModule& loaded_module = gpu_binary_to_module_[module_handle];

  if (loaded_module.module == nullptr) {
    ABSL_ASSIGN_OR_RETURN(loaded_module.module, LoadCubin(cuda_context_, cubin));
    loaded_module.refcount = 1;
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "Loaded CUBIN " << static_cast<const void*>(cubin) << " as module "
        << loaded_module.module;
  } else {
    ++loaded_module.refcount;
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "CUBIN " << static_cast<const void*>(cubin)
        << " is already loaded as module " << loaded_module.module;
  }
  return module_handle;
}

absl::StatusOr<ModuleHandle> CudaExecutor::LoadModuleFromPtx(const char* ptx) {
  ModuleHandle module_handle{ptx};
  LoadedModule& loaded_module = gpu_binary_to_module_[module_handle];

  if (loaded_module.module == nullptr) {
    ABSL_ASSIGN_OR_RETURN(loaded_module.module, LoadPtx(cuda_context_, ptx));
    loaded_module.refcount = 1;
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "Loaded PTX " << static_cast<const void*>(ptx) << " as module "
        << loaded_module.module;
  } else {
    ++loaded_module.refcount;
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "PTX " << static_cast<const void*>(ptx)
        << " is already loaded as module " << loaded_module.module;
  }
  return module_handle;
}

absl::StatusOr<std::unique_ptr<Kernel>> CudaExecutor::LoadKernel(
    const KernelLoaderSpec& spec) {
  auto cuda_kernel = std::make_unique<CudaKernel>(this);
  const std::string& kernel_name = spec.kernel_name();

  if (spec.has_cuda_cubin_in_memory()) {
    absl::MutexLock lock{in_memory_modules_mu_};
    const char* cubin = reinterpret_cast<const char*>(
        spec.cuda_cubin_in_memory()->cubin_bytes.data());
    ABSL_ASSIGN_OR_RETURN(ModuleHandle module_handle, LoadModuleFromCuBin(cubin));
    kernel_to_gpu_binary_[cuda_kernel.get()] = module_handle;

    CUmodule module = gpu_binary_to_module_.at(module_handle).module;
    XLA_VLOG_DEVICE(2, device_ordinal())
        << "getting function " << kernel_name << " from module " << module;
    ABSL_ASSIGN_OR_RETURN(
        CUfunction function,
        GetModuleFunction(cuda_context_, module, kernel_name.c_str()));
    cuda_kernel->set_gpu_function(function);

  } else if (spec.has_cuda_ptx_in_memory()) {
    const char* ptx = spec.cuda_ptx_in_memory()->ptx.data();
    if (ptx == nullptr) {
      XLA_LOG_DEVICE(FATAL, device_ordinal())
          << "Loader spec has no ptx for kernel " << kernel_name;
    }

    absl::MutexLock lock{in_memory_modules_mu_};
    ABSL_ASSIGN_OR_RETURN(ModuleHandle module_handle, LoadModuleFromPtx(ptx));
    kernel_to_gpu_binary_[cuda_kernel.get()] = module_handle;

    CUmodule module = gpu_binary_to_module_.at(module_handle).module;
    XLA_VLOG_DEVICE(2, device_ordinal())
        << "Getting function " << kernel_name << " from module " << module;
    ABSL_ASSIGN_OR_RETURN(
        CUfunction function,
        GetModuleFunction(cuda_context_, module, kernel_name.c_str()));
    cuda_kernel->set_gpu_function(function);

  } else if (spec.has_in_process_symbol()) {
    void* symbol = spec.in_process_symbol()->symbol;

    XLA_VLOG_DEVICE(2, device_ordinal())
        << "Resolve CUDA kernel " << kernel_name
        << " from symbol pointer: " << symbol;
    cudaFunction_t func;
    std::unique_ptr<ActivateContext> scoped_activation = Activate();
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cudaGetFuncBySymbol(&func, symbol),
        absl::StrFormat("[%d] Failed call to cudaGetFuncBySymbol",
                        device_ordinal())));
    cuda_kernel->set_gpu_function(func);

  } else {
    return absl::InternalError("No method of loading CUDA kernel provided");
  }
  XLA_VLOG_DEVICE(3, device_ordinal())
      << "LoadKernel on kernel : " << kernel_name;

  {
    // Keep track of loaded kernels.
    absl::MutexLock lock{in_memory_modules_mu_};
    loaded_kernels_.insert(cuda_kernel.get());
  }

  // Update CUDA kernel properties after it was loaded in the CUDA context.
  cuda_kernel->set_name(kernel_name);

  // We have to trust the kernel loader spec arity because there doesn't appear
  // to be a way to reflect on the number of expected arguments w/the CUDA API.
  cuda_kernel->set_arity(spec.arity());

  ABSL_ASSIGN_OR_RETURN(KernelMetadata kernel_metadata,
                   cuda_kernel->GetKernelMetadata());
  cuda_kernel->set_metadata(kernel_metadata);
  if (std::holds_alternative<KernelLoaderSpec::KernelArgsPackingFunc>(
          spec.kernel_args_packing())) {
    cuda_kernel->set_args_packing(
        std::get<KernelLoaderSpec::KernelArgsPackingFunc>(
            spec.kernel_args_packing()));
  } else {
    const auto& packing_spec =
        std::get<KernelArgsPackingSpec>(spec.kernel_args_packing());
    cuda_kernel->set_args_packing(
        [packing_spec](const Kernel& kernel, const KernelArgs& args) {
          const PackableKernelArgs& mem_args =
              dynamic_cast<const PackableKernelArgs&>(args);
          return packing_spec.BuildArguments(mem_args.packed_args(),
                                             args.number_of_shared_bytes());
        });
  }
  return std::move(cuda_kernel);
}

absl::StatusOr<std::unique_ptr<EventBasedTimer>>
CudaExecutor::CreateEventBasedTimer(Stream* stream, bool use_delay_kernel) {
  const CudaTimer::TimerType timer_type =
      (use_delay_kernel && ShouldLaunchDelayKernel() &&
       delay_kernels_supported_)
          ? CudaTimer::TimerType::kDelayKernel
          : CudaTimer::TimerType::kEventBased;

  ABSL_ASSIGN_OR_RETURN(CudaTimer timer,
                   CudaTimer::Create(this, stream, timer_type));
  return std::make_unique<CudaTimer>(std::move(timer));
}

bool CudaExecutor::UnloadGpuBinary(ModuleHandle gpu_binary) {
  auto module_it = gpu_binary_to_module_.find(gpu_binary);
  if (gpu_binary_to_module_.end() == module_it) {
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "No loaded CUDA module for " << gpu_binary;
    return false;
  }
  auto& loaded_module = module_it->second;
  XLA_VLOG_DEVICE(3, device_ordinal())
      << "Found CUDA module " << loaded_module.module << " with refcount "
      << loaded_module.refcount;
  if (--loaded_module.refcount == 0) {
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "Unloading CUDA module " << loaded_module.module;
    UnloadCudaModule(cuda_context_, loaded_module.module);
    gpu_binary_to_module_.erase(module_it);
  }
  return true;
}

void CudaExecutor::UnloadKernel(const Kernel* kernel) {
  XLA_VLOG_DEVICE(3, device_ordinal())
      << "Unloading kernel " << kernel << " : " << kernel->name();

  absl::MutexLock lock{in_memory_modules_mu_};
  loaded_kernels_.erase(kernel);

  auto gpu_binary_it = kernel_to_gpu_binary_.find(kernel);
  if (kernel_to_gpu_binary_.end() == gpu_binary_it) {
    // We might never see kernel being explicitly loaded if it was resolved from
    // in process symbol pointer (CUDA C++ device function pointer).
    XLA_VLOG_DEVICE(3, device_ordinal())
        << "Kernel " << kernel << " : " << kernel->name()
        << " has never been loaded.";
    return;
  }
  XLA_VLOG_DEVICE(3, device_ordinal())
      << "Kernel " << kernel << " : " << kernel->name()
      << " has loaded GPU code " << gpu_binary_it->second;
  UnloadGpuBinary(gpu_binary_it->second);
  kernel_to_gpu_binary_.erase(gpu_binary_it);
}

absl::Status CudaExecutor::UpdateMaxDynamicSharedMemoryBytes(
    const Kernel* kernel, int32_t shared_memory_bytes) {
  // This function updates the maximum dynamic shared memory bytes for a given
  // kernel. Setting this attribute can be quite expensive which is why we
  // only do it if the requested value is greater than the current value and we
  // maintain a cache of previously set values.
  // This cache lives here in CudaExecutor because we might have more than one
  // instance of CudaKernel wrapping the same CUfunction, so they need to share
  // the same limit.

  absl::MutexLock lock(in_memory_modules_mu_);
  auto it = loaded_kernels_.find(kernel);
  if (it == loaded_kernels_.end()) {
    return absl::NotFoundError("Kernel not loaded in this executor.");
  }
  const auto* cuda_kernel = static_cast<const CudaKernel*>(*it);
  CUfunction gpu_function = cuda_kernel->gpu_function();

  int32_t* current_max_bytes = nullptr;
  auto gpu_binary_it = kernel_to_gpu_binary_.find(kernel);
  if (gpu_binary_it != kernel_to_gpu_binary_.end()) {
    auto module_it = gpu_binary_to_module_.find(gpu_binary_it->second);
    if (module_it != gpu_binary_to_module_.end()) {
      current_max_bytes =
          &module_it->second.max_dynamic_shared_memory_bytes[gpu_function];
    }
  }
  if (current_max_bytes == nullptr) {
    current_max_bytes =
        &in_process_max_dynamic_shared_memory_bytes_[gpu_function];
  }

  if (shared_memory_bytes > *current_max_bytes) {
    XLA_VLOG_DEVICE(2, device_ordinal())
        << "Raising max dynamic shared memory for kernel " << kernel->name()
        << " (CUfunction " << gpu_function << ") from " << *current_max_bytes
        << " to " << shared_memory_bytes << " bytes";
    std::unique_ptr<ActivateContext> scoped_activation = Activate();
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuFuncSetAttribute(gpu_function,
                           CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           shared_memory_bytes),
        "Failed to set CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES"));
    *current_max_bytes = shared_memory_bytes;
  }
  return absl::OkStatus();
}

absl::StatusOr<ModuleHandle> CudaExecutor::LoadModule(
    const MultiModuleLoaderSpec& spec) {
  // We store the pointer to the GPU binary (PTX or CUBIN) as
  // ModuleHandle::id().
  if (spec.has_cuda_cubin_in_memory()) {
    absl::MutexLock lock{in_memory_modules_mu_};
    return LoadModuleFromCuBin(
        reinterpret_cast<const char*>(spec.cuda_cubin_in_memory().data()));
  }
  if (spec.has_cuda_ptx_in_memory()) {
    if (!spec.cuda_ptx_in_memory()) {
      return absl::InternalError("PTX not found in spec");
    }

    absl::MutexLock lock{in_memory_modules_mu_};
    return LoadModuleFromPtx(spec.cuda_ptx_in_memory());
  }
  return absl::InternalError("No method of loading CUDA module provided");
}

bool CudaExecutor::UnloadModule(ModuleHandle module_handle) {
  absl::MutexLock lock{in_memory_modules_mu_};
  return UnloadGpuBinary(module_handle);
}

DeviceAddressBase CudaExecutor::AllocateAndTrack(MemoryAllocator& allocator,
                                                 uint64_t size,
                                                 absl::string_view kind) {
  const std::string size_str = absl::StrCat(
      tsl::strings::HumanReadableNumBytes(size), " (", size, " bytes)");
  XLA_VLOG_DEVICE(1, device_ordinal())
      << "Allocating " << kind << " memory: " << size_str;

  auto allocation = allocator.Allocate(size);
  if (!allocation.ok()) {
    XLA_LOG_DEVICE(ERROR, device_ordinal())
        << "Failed to allocate " << kind << " memory of " << size_str << ": "
        << allocation.status();
    return DeviceAddressBase(nullptr, 0);
  }

  auto addr = allocation_tracker_.Track(std::move(*allocation));
  if (!addr.ok()) {
    XLA_LOG_DEVICE(ERROR, device_ordinal())
        << "Failed to track " << kind << " allocation of " << size_str << ": "
        << addr.status();
    return DeviceAddressBase(nullptr, 0);
  }

  XLA_VLOG_DEVICE(1, device_ordinal()) << "Allocated " << kind << " memory at "
                                       << addr->opaque() << " of " << size_str;

  return *addr;
}

DeviceAddressBase CudaExecutor::Allocate(uint64_t size, int64_t memory_space) {
  XLA_VLOG_DEVICE(1, device_ordinal())
      << "CudaExecutor::Allocate size: " << size
      << " memory_space: " << memory_space;

  if (memory_space == static_cast<int64_t>(MemorySpace::kCollective)) {
    return AllocateAndTrack(*device_allocator_, size, "collective");
  }

  if (memory_space == static_cast<int64_t>(MemorySpace::kHost)) {
    return AllocateAndTrack(*host_allocator_, size, "host");
  }

  CHECK(memory_space == static_cast<int64_t>(MemorySpace::kDevice));

  return AllocateAndTrack(*device_allocator_, size, "device");
}

absl::StatusOr<std::unique_ptr<MemoryAllocation>>
CudaExecutor::HostMemoryAllocate(uint64_t size) {
  return host_allocator_->Allocate(size);
}

void CudaExecutor::Deallocate(DeviceAddressBase* mem) {
  XLA_VLOG_DEVICE(1, device_ordinal())
      << "CudaExecutor::Deallocate mem: " << mem->opaque();

  // Try to free from the allocation tracker first. This handles host and device
  // allocations made through the allocators.
  if (allocation_tracker_.IsTracked(*mem)) {
    absl::Status free_status = allocation_tracker_.Free(*mem);
    if (!free_status.ok()) {
      XLA_LOG_DEVICE(ERROR, device_ordinal())
          << "Failed to free tracked allocation: " << free_status;
    }
    return;
  }

  XLA_LOG_DEVICE(ERROR, device_ordinal())
      << "CudaExecutor::Deallocate called on untracked memory: "
      << mem->opaque();
}

bool CudaExecutor::SynchronizeAllActivity() {
  return cuda_context_->Synchronize().ok();
}

bool CudaExecutor::HostMemoryRegister(void* location, uint64_t size) {
  XLA_VLOG_DEVICE(1, device_ordinal())
      << "Called StreamExecutor::HostMemoryRegister(data=" << location << ")";
  ScopedActivateContext activation(cuda_context_);
  return RunInHostMemoryRegisterContext(
      device_, [&] { return HostRegister(location, size); });
}

bool CudaExecutor::HostMemoryUnregister(void* location) {
  XLA_VLOG_DEVICE(1, device_ordinal())
      << "Called StreamExecutor::HostUnregister(data=" << location << ")";
  ScopedActivateContext activation(cuda_context_);
  return RunInHostMemoryRegisterContext(
      device_, [&] { return HostUnregister(location); });
}

absl::Status CudaExecutor::SynchronousMemcpy(DeviceAddressBase* gpu_dst,
                                             const void* host_src,
                                             uint64_t size) {
  std::unique_ptr<ActivateContext> activation = Activate();
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemcpyHtoD(AsCudaDevicePtr(gpu_dst), host_src, size),
      absl::StrFormat("%sfailed to synchronous memcpy from "
                      "host to device: GPU dst: %llx;"
                      " host src: %p; size: %u=0x%x",
                      xla::XlaFormatDevice(device_ordinal()),
                      AsCudaDevicePtr(gpu_dst), host_src, size, size)));
  XLA_VLOG_DEVICE(2, device_ordinal())
      << "Successfully enqueued sync memcpy H2D of " << size << " bytes";
  return absl::OkStatus();
}

absl::Status CudaExecutor::SynchronousMemcpy(void* host_dst,
                                             const DeviceAddressBase& gpu_src,
                                             uint64_t size) {
  std::unique_ptr<ActivateContext> activation = Activate();
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemcpyDtoH(host_dst, AsCudaDevicePtr(gpu_src), size),
      absl::StrFormat("%sfailed to synchronous memcpy from device to host "
                      "host dst: %p; GPU src: %llx; size: %u=0x%x",
                      xla::XlaFormatDevice(device_ordinal()), host_dst,
                      AsCudaDevicePtr(gpu_src), size, size)));
  XLA_VLOG_DEVICE(2, device_ordinal()) << "Successfully sync memcpy'd D2H of "
                                       << size << " bytes to " << host_dst;
  return absl::OkStatus();
}

void CudaExecutor::DeallocateStream(Stream* stream) {
  {
    absl::MutexLock lock(mu_);
    if (dnn_ != nullptr) {
      dnn_->NotifyStreamDestroyed(stream);
    }
  }
  absl::MutexLock l(alive_gpu_streams_mu_);
  alive_gpu_streams_.erase(stream->platform_specific_handle().stream);
}

blas::BlasSupport* CudaExecutor::AsBlas() {
  absl::MutexLock lock(mu_);
  if (blas_ != nullptr) {
    return blas_.get();
  }

  PluginRegistry* registry = PluginRegistry::Instance();
  absl::StatusOr<PluginRegistry::BlasFactory> status =
      registry->GetFactory<PluginRegistry::BlasFactory>(cuda::kCudaPlatformId);
  if (!status.ok()) {
    LOG(ERROR) << "Unable to retrieve BLAS factory: "
               << status.status().message();
    return nullptr;
  }

  auto blas = status.value()(this);
  blas_.reset(blas);
  return blas_.get();
}

dnn::DnnSupport* CudaExecutor::AsDnn() {
  absl::MutexLock lock(mu_);
  if (dnn_ != nullptr) {
    return dnn_.get();
  }
  PluginRegistry* registry = PluginRegistry::Instance();
  absl::StatusOr<PluginRegistry::DnnFactory> status =
      registry->GetFactory<PluginRegistry::DnnFactory>(cuda::kCudaPlatformId);
  if (!status.ok()) {
    LOG(ERROR) << "Unable to retrieve DNN factory: "
               << status.status().message();
    return nullptr;
  }

  auto dnn = status.value()(this);

  dnn_.reset(dnn);

  return dnn_.get();
}

fft::FftSupport* CudaExecutor::AsFft() {
  absl::MutexLock lock(mu_);
  if (fft_ != nullptr) {
    return fft_.get();
  }
  PluginRegistry* registry = PluginRegistry::Instance();
  absl::StatusOr<PluginRegistry::FftFactory> status =
      registry->GetFactory<PluginRegistry::FftFactory>(cuda::kCudaPlatformId);
  if (!status.ok()) {
    LOG(ERROR) << "Unable to retrieve FFT factory: "
               << status.status().message();
    return nullptr;
  }

  auto fft = status.value()(this);

  fft_.reset(fft);
  return fft_.get();
}

bool CudaExecutor::CanEnablePeerAccessTo(StreamExecutor* other) {
  CudaExecutor* cuda_other = static_cast<CudaExecutor*>(other);
  absl::StatusOr<int> to_device = DeviceFromContext(cuda_other->cuda_context_);
  if (!to_device.ok()) {
    LOG(ERROR) << "failed to resolve 'to' peer access context to a device: "
               << to_device.status();
    return false;
  }
  return CanEnablePeerAccessTo(*to_device);
}

bool CudaExecutor::CanEnablePeerAccessTo(int other_device_ordinal) {
  auto it = peer_access_cache_.find(other_device_ordinal);
  if (it != peer_access_cache_.end()) {
    return it->second;
  }

  LOG(WARNING) << "Attempting to enable peer access from: " << device_ordinal()
               << " to: " << other_device_ordinal
               << " which was not available during initialization.";
  return false;
}

absl::Status CudaExecutor::EnablePeerAccessTo(StreamExecutor* other) {
  CudaExecutor* cuda_other = static_cast<CudaExecutor*>(other);
  return EnablePeerAccess(cuda_context_, cuda_other->cuda_context_);
}

bool CudaExecutor::DeviceMemoryUsage(int64_t* free_out,
                                     int64_t* total_out) const {
  ScopedActivateContext activation(cuda_context_);
  size_t free = 0;
  size_t total = 0;
  auto status = cuda::ToStatus(cuMemGetInfo(&free, &total));
  if (!status.ok()) {
    LOG(ERROR) << "failed to query device memory info: " << status;
    return false;
  }

  *free_out = free;
  *total_out = total;
  return true;
}

absl::StatusOr<DeviceAddressBase> CudaExecutor::GetSymbol(
    const std::string& symbol_name, ModuleHandle module_handle) {
  void* mem = nullptr;
  size_t bytes = 0;
  CHECK(static_cast<bool>(module_handle));

  {  // give limited scope to MutexLock
    absl::MutexLock lock{in_memory_modules_mu_};
    auto it = gpu_binary_to_module_.find(module_handle);
    CHECK(it != gpu_binary_to_module_.end());

    CUmodule gpu_module_handle = it->second.module;
    CHECK(gpu_module_handle != nullptr);
    ABSL_RETURN_IF_ERROR(
        GetModuleSymbol(cuda_context_, gpu_module_handle, symbol_name.c_str(),
                        reinterpret_cast<CUdeviceptr*>(&mem), &bytes));
    return DeviceAddressBase(mem, bytes);
  }

  return absl::NotFoundError(
      absl::StrCat("Check if module containing symbol ", symbol_name,
                   " is loaded (module_handle = ",
                   reinterpret_cast<uintptr_t>(module_handle.id()), ")"));
}

namespace {
absl::Status FillBlockDimLimit(CUdevice device, BlockDim* block_dim_limit) {
  // The BlockDim name is a mismatch against these GRID_DIM_* queries because
  // we use BlockDims to express the dimensions of blocks within a grid
  // (as opposed to ThreadDim which expresses the dimensions of threads
  // within a block).
  int x, y, z;
  ABSL_RETURN_IF_ERROR(GetGridLimits(&x, &y, &z, device));
  block_dim_limit->x = x;
  block_dim_limit->y = y;
  block_dim_limit->z = z;
  return absl::OkStatus();
}
}  // namespace

absl::StatusOr<std::unique_ptr<Event>> CudaExecutor::CreateEvent() {
  ABSL_ASSIGN_OR_RETURN(auto event, CudaEvent::Create(this, false));
  return std::make_unique<CudaEvent>(std::move(event));
}

absl::StatusOr<std::unique_ptr<Stream>> CudaExecutor::CreateStream(
    std::optional<std::variant<StreamPriority, int>> priority) {
  return CreateStream(priority, CudaStreamType::kDefault);
}

absl::StatusOr<std::unique_ptr<CudaStream>> CudaExecutor::CreateStream(
    std::optional<std::variant<StreamPriority, int>> priority,
    CudaStreamType type, const GreenContext* green_context) {
  ABSL_ASSIGN_OR_RETURN(auto stream,
                   CudaStream::Create(this, priority, type, green_context));
  absl::MutexLock l(alive_gpu_streams_mu_);
  alive_gpu_streams_[stream->stream_handle()] = stream.get();
  return std::move(stream);
}

absl::StatusOr<std::unique_ptr<GreenContext>> CudaExecutor::CreateGreenContext(
    int sm_count) {
  std::unique_ptr<ActivateContext> activation = Activate();
  return GreenContext::CreateWithSmCount(device_, sm_count);
}

absl::StatusOr<std::unique_ptr<Stream>>
CudaExecutor::CreateStreamInGreenContext(
    const GreenContext& green_context,
    std::optional<std::variant<StreamPriority, int>> priority) {
  ABSL_ASSIGN_OR_RETURN(auto stream,
                   CudaStream::Create(this, priority, CudaStreamType::kDefault,
                                      &green_context));
  absl::MutexLock l(alive_gpu_streams_mu_);
  alive_gpu_streams_[stream->stream_handle()] = stream.get();
  return std::move(stream);
}

absl::StatusOr<absl::Span<const std::unique_ptr<LocalityDomain>>>
CudaExecutor::GetLocalityDomains() {
  absl::MutexLock lock{locality_domains_mu_};
  if (!locality_domains_initialized_) {
    std::unique_ptr<ActivateContext> activation = Activate();
    ABSL_ASSIGN_OR_RETURN(locality_domains_, CreateLocalityDomains(device_));
    locality_domains_initialized_ = true;
  }
  return absl::MakeConstSpan(locality_domains_);
}

absl::StatusOr<std::unique_ptr<Stream>>
CudaExecutor::CreateStreamInLocalityDomain(
    int locality_domain_id,
    std::optional<std::variant<StreamPriority, int>> priority) {
  ABSL_ASSIGN_OR_RETURN(absl::Span<const std::unique_ptr<LocalityDomain>> domains,
                   GetLocalityDomains());
  if (locality_domain_id < 0 ||
      locality_domain_id >= static_cast<int>(domains.size())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid locality domain id ", locality_domain_id,
                     "; device has ", domains.size(), " locality domains"));
  }
  return CreateStreamInGreenContext(
      domains[locality_domain_id]->green_context(), priority);
}

absl::StatusOr<std::unique_ptr<CommandBuffer>>
CudaExecutor::CreateCommandBuffer(CommandBuffer::Mode mode) {
  XLA_VLOG_DEVICE(2, device_ordinal())
      << "Create CUDA command buffer (CUDA graph)";
  return CudaCommandBuffer::Create(mode, this, cuda_context_);
}

absl::StatusOr<std::unique_ptr<DeviceDescription>>
CudaExecutor::CreateDeviceDescription(int device_ordinal) {
  ABSL_ASSIGN_OR_RETURN(CUdevice device, GetDevice(device_ordinal));
  ABSL_ASSIGN_OR_RETURN(CudaComputeCapability cc, GetComputeCapability(device));

  DeviceDescription desc;
  int32_t driver_version{};
  {
    // TODO(b/381052076): Return an error instead of silent failure once TF can
    // accommodate that.
    absl::Status result = cuda::ToStatus(cuDriverGetVersion(&driver_version),
                                         "Could not get driver version");
    if (!result.ok()) {
      LOG(ERROR) << result;
    }
  }
  desc.set_driver_version(
      ParseCudaVersion(driver_version).value_or(SemanticVersion{0, 0, 0}));

  if (auto version = GetDeviceDriverVersion(); version.ok()) {
    desc.set_kernel_mode_driver_version(*version);
  } else {
    LOG(ERROR) << "Could not get kernel mode driver version: " << version;
  }

  int32_t runtime_version{};
  {
    // TODO(b/381052076): Return an error instead of silent failure once TF can
    // accommodate that.
    absl::Status result =
        cuda::ToStatus(cudaRuntimeGetVersion(&runtime_version),
                       "Failed call to cudaGetRuntimeVersion");
    if (!result.ok()) {
      LOG(ERROR) << result;
    }
  }
  desc.set_runtime_version(
      ParseCudaVersion(runtime_version).value_or(SemanticVersion{0, 0, 0}));
  desc.set_compile_time_toolkit_version(
      ParseCudaVersion(CUDA_VERSION).value_or(SemanticVersion{0, 0, 0}));
  desc.set_cub_version(SemanticVersion{CUB_MAJOR_VERSION, CUB_MINOR_VERSION,
                                       CUB_SUBMINOR_VERSION});

  // cudnnGetProperty (the function that backs GetLoadedCudnnVersion()) needs
  // 64KiB of stack, so we call it from a separate thread to avoid stack
  // overflows.
  absl::Notification cudnn_version_ready;
  GetDriverExecutor()->Schedule([&]() {
    absl::StatusOr<SemanticVersion> cudnn_version =
        cuda::GetLoadedCudnnVersion();
    if (cudnn_version.ok()) {
      desc.set_dnn_version(*cudnn_version);
    } else {
      LOG(WARNING)
          << "Failed to determine cuDNN version (Note that this is expected if "
             "the application doesn't link the cuDNN plugin): "
          << cudnn_version.status();
    }
    cudnn_version_ready.Notify();
  });
  cudnn_version_ready.WaitForNotification();

  std::string pci_bus_id = GetPCIBusID(device);
  desc.set_pci_bus_id(pci_bus_id);

  {
    // Read the NUMA node corresponding to the PCI bus ID out of sysfs.
    std::optional<int> numa_node = ReadNumaNode(pci_bus_id, device_ordinal);
    // If the kernel reports -1, adjust to 0; leave as -1 if no value could be
    // obtained.
    desc.set_numa_node(numa_node.has_value() ? std::max(0, *numa_node)
                                             : tsl::port::kNUMANoAffinity);
  }

  {
    desc.set_threads_per_block_limit(
        GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device)
            .value());

    ThreadDim thread_dim_limit;
    thread_dim_limit.x =
        GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, device).value();
    thread_dim_limit.y =
        GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, device).value();
    thread_dim_limit.z =
        GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, device).value();
    desc.set_thread_dim_limit(thread_dim_limit);
  }

  int sm_clock_khz =
      GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_CLOCK_RATE, device).value();
  float device_clock_rate_ghz = static_cast<float>(sm_clock_khz) / 1e6;
  desc.set_clock_rate_ghz(device_clock_rate_ghz);

  {
    bool ecc_enabled = false;
    IsEccEnabled(device, &ecc_enabled);
    desc.set_ecc_enabled(ecc_enabled);
  }

  uint64_t device_memory_size = static_cast<uint64_t>(-1);
  GetDeviceTotalMemory(device, &device_memory_size);
  desc.set_device_memory_size(device_memory_size);

  int64_t l2_cache_bytes =
      GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device).value();
  desc.set_l2_cache_size(l2_cache_bytes);

  absl::StatusOr<int> mem_clock_khz =
      GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, device_ordinal);
  absl::StatusOr<int> mem_bus_width_bits = GetDeviceAttribute(
      CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, device_ordinal);
  // Keep the reported width, including zero, independently of clock discovery
  // and the bandwidth workaround below.
  if (mem_bus_width_bits.ok()) {
    desc.set_memory_bus_width(*mem_bus_width_bits);
  }
  if (mem_clock_khz.ok() && mem_bus_width_bits.ok()) {
    // Temporary fix when driver reports 0.
    // Affected CUDA 13.1, driver r590, should be fixed in later releases.
    if (mem_clock_khz.value() == 0 || mem_bus_width_bits.value() == 0) {
      LOG(WARNING) << "Memory clock rate or bus width is 0";
      if (cc.major == 11 && cc.minor == 0) {  // Thor
        LOG(WARNING) << "Using hardcoded values for Thor";
        mem_clock_khz = 4266000;
        mem_bus_width_bits = 256;
      }
    }
    // Times 2 because HBM is DDR memory; it gets two data bits per each data
    // lane.
    desc.set_memory_bandwidth(2 * int64_t{mem_clock_khz.value()} * 1000 *
                              int64_t{mem_bus_width_bits.value()} / 8);
    desc.set_mem_clock_ghz(static_cast<float>(mem_clock_khz.value()) / 1e6);
  }

  if (absl::StatusOr<nvmlDevice_t> device = GetNvmlDevice(pci_bus_id);
      device.ok()) {
    absl::StatusOr<int64_t> bandwidth = GetDevicePcieBandwidth(*device);
    if (bandwidth.ok()) {
      desc.set_pcie_bandwidth(*bandwidth);
    } else {
      VLOG(1) << "Unable to determine PCIe bandwidth: "
              << bandwidth.status().message();
    }

    absl::StatusOr<int64_t> p2p_link_count =
        GetNumberOfActiveP2PNvlinks(*device);
    DeviceInterconnectInfo info;
    if (p2p_link_count.ok()) {
      XLA_VLOG_DEVICE(3, device_ordinal)
          << "p2p_link_count: " << *p2p_link_count;
      info.active_links = *p2p_link_count;
    } else {
      VLOG(1) << p2p_link_count;
    }
    // nvmlDeviceGetGpuFabricInfoV is only available in driver r545+
    if (desc.kernel_mode_driver_version().major_version() >= 545) {  // NOLINT
      absl::StatusOr<FabricInfo> fabric_info = GetDeviceFabricInfo(*device);
      if (fabric_info.ok()) {
        info.cluster_uuid = fabric_info->cluster_uuid;
        info.clique_id = fabric_info->clique_id;
      }
    } else {
      VLOG(1) << "Skipping GPU Fabric info retrieval; NVIDIA driver r545+ "
                 "is required. Current driver version: "
              << desc.kernel_mode_driver_version();
    }
    desc.set_device_interconnect_info(info);
  }

  {
    nvmlConfComputeSystemState_t cc_state{};
    nvmlReturn_t result = nvmlSystemGetConfComputeState(&cc_state);
    if (result == NVML_SUCCESS) {
      desc.set_confidential_computing_enabled(cc_state.ccFeature ==
                                              NVML_CC_SYSTEM_FEATURE_ENABLED);
      XLA_VLOG_DEVICE(3, device_ordinal)
          << "NVML confidential computing feature enabled: "
          << desc.confidential_computing_enabled();
    } else {
      XLA_VLOG_DEVICE(3, device_ordinal)
          << "Failed to get confidential compute state from NVML: "
          << nvmlErrorString(result);
    }
  }

  {
    BlockDim block_dim_limit;
    ABSL_RETURN_IF_ERROR(FillBlockDimLimit(device, &block_dim_limit));
    desc.set_block_dim_limit(block_dim_limit);
  }

  {
    ABSL_ASSIGN_OR_RETURN(std::string device_name, GetDeviceName(device));
    desc.set_name(device_name);
  }

  desc.set_platform_version(absl::StrCat("Compute Capability ", cc.ToString()));

  // TODO(leary) should be a way to query this from the driver, but this is
  // unlikely to change for us any time soon.
  desc.set_device_address_bits(64);

  desc.set_device_vendor("NVIDIA Corporation");
  desc.set_cuda_compute_capability(cc);
  desc.set_shared_memory_per_core(GetMaxSharedMemoryPerCore(device).value());
  desc.set_shared_memory_per_block(GetMaxSharedMemoryPerBlock(device).value());
  desc.set_shared_memory_per_block_optin(
      GetMaxSharedMemoryPerBlockOptin(device).value());
  desc.set_oversized_shared_memory_per_block(
      GetMaxOversizedSharedMemoryPerBlock(device));
  desc.set_reserved_shared_memory_per_block(
      GetReservedSharedMemoryPerBlock(device).value());
  desc.set_max_blocks_per_multiprocessor(
      GetMaxBlocksPerMultiprocessor(device).value());
  int core_count = GetMultiprocessorCount(device).value();
  desc.set_core_count(core_count);
  const GpuComputeCapability gpu_cc(cc);
  desc.set_fpus_per_core(GetFpusPerCore(gpu_cc));
  desc.set_threads_per_core_limit(
      GetMaxThreadsPerMultiprocessor(device).value());
  desc.set_registers_per_block_limit(GetMaxRegistersPerBlock(device).value());
  desc.set_threads_per_warp(GetThreadsPerWarp(device).value());
  desc.set_registers_per_core_limit(
      GetDeviceAttribute(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
                         device)
          .value());

  FillExecutionUnitDesc(gpu_cc, device_clock_rate_ghz, desc);

  auto value_or = [](const auto& status_or, auto default_val) {
    if (status_or.ok()) {
      return *status_or;
    }
    return default_val;
  };

  // It would be better to use the PCI device ID or some other truly unique
  // identifier for the GPU model.  But getting this requires using NVML or
  // other hacks, which we don't have access to in OSS TensorFlow.
  //
  // Alternatively you might be tempted to use GetDeviceName as a
  // unique identifier, but this is not stable across GPU VBIOS versions.
  //
  // For now, this identifier is good enough.
  desc.set_model_str(absl::StrFormat(
      "sm_%s with %dB RAM, %d cores, %dKHz clock, %dKHz mem clock, %dB L2$",
      cc.ToString(), device_memory_size, core_count, sm_clock_khz,
      value_or(mem_clock_khz, 0), l2_cache_bytes));

  {
    constexpr uint64_t kDefaultCollectiveMemoryGranularity =
        2 * 1024 * 1024;  // 2 MiB
    absl::StatusOr<bool> is_multicast_supported = IsMulticastSupported(device);
    if (is_multicast_supported.ok() && *is_multicast_supported) {
      CUmulticastObjectProp prop = {};
      prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
      if (desc.driver_version() >= SemanticVersion{12, 3, 0}) {
        prop.handleTypes |= CU_MEM_HANDLE_TYPE_FABRIC;
      }
      size_t multicast_granularity = 0;
      if (absl::Status status = cuda::ToStatus(cuMulticastGetGranularity(
              &multicast_granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM));
          status.ok()) {
        desc.set_collective_memory_granularity(multicast_granularity);
        VLOG(1) << "Collective memory granularity: " << multicast_granularity;
      } else {
        LOG(INFO) << "Falling back to default granularity value of "
                  << (kDefaultCollectiveMemoryGranularity / (1024 * 1024))
                  << " MiB. This isn't a production error. Failed to get "
                     "multicast minimum granularity with status: "
                  << status;
        desc.set_collective_memory_granularity(
            kDefaultCollectiveMemoryGranularity);
      }
    } else {
      desc.set_collective_memory_granularity(
          kDefaultCollectiveMemoryGranularity);
    }
  }

  if (absl::StatusOr<int> locality_domain_count =
          GetLocalityDomainCount(device);
      locality_domain_count.ok() && *locality_domain_count > 1) {
    desc.set_locality_domain_count(*locality_domain_count);
  }

  return std::make_unique<DeviceDescription>(std::move(desc));
}

absl::StatusOr<uint64_t> CudaExecutor::GetCollectiveMemoryGranularity() const {
  return GetDeviceDescription().collective_memory_granularity();
}

absl::StatusOr<std::string> CudaExecutor::GetInterconnectStatus() const {
  ABSL_ASSIGN_OR_RETURN(CUdevice device, GetDevice(device_ordinal()));
  std::string pci_bus_id = GetPCIBusID(device);
  ABSL_ASSIGN_OR_RETURN(nvmlDevice_t nvml_device, GetNvmlDevice(pci_bus_id));

  std::string status_msg;

  // 1. Fabric Manager Status
  nvmlGpuFabricInfoV_t fabric_info{nvmlGpuFabricInfo_v2};
  fabric_info.state = NVML_GPU_FABRIC_STATE_NOT_SUPPORTED;

  nvmlReturn_t fabric_result =
      nvmlDeviceGetGpuFabricInfoV(nvml_device, &fabric_info);
  if (fabric_result == NVML_SUCCESS) {
    absl::StrAppendFormat(
        &status_msg, "Fabric: state=%s, status=%s, healthMask=0x%x; ",
        FabricInforStateToString(fabric_info.state),
        nvmlErrorString(fabric_info.status), fabric_info.healthMask);
  } else {
    absl::StrAppendFormat(&status_msg, "Fabric: failed to get info: %s; ",
                          nvmlErrorString(fabric_result));
  }

  // 2. NVLink Status (as a proxy for IMEX/NVLink health)
  absl::StrAppend(&status_msg, "NVLinks: ");
  bool first = true;
  ABSL_ASSIGN_OR_RETURN(unsigned int nvlink_count, GetNvLinkCount(nvml_device));
  for (unsigned int i = 0; i < nvlink_count; ++i) {
    nvmlEnableState_t isActive;
    nvmlReturn_t r = nvmlDeviceGetNvLinkState(nvml_device, i, &isActive);
    if (r == NVML_ERROR_INVALID_ARGUMENT) {
      VLOG(3) << "NVLink " << i << " is not supported";
      break;
    }
    if (r != NVML_SUCCESS) {
      VLOG(3) << "Failed to get NVLink " << i
              << " state: " << nvmlErrorString(r);
      continue;
    }
    if (!first) {
      absl::StrAppend(&status_msg, ", ");
    }
    first = false;
    absl::StrAppend(&status_msg, i, ":",
                    (isActive == NVML_FEATURE_ENABLED ? "Y" : "N"));
  }
  absl::StrAppend(&status_msg, "; ");

  // 3. P2P Status
  absl::StrAppend(&status_msg, "P2P NVLink: ");
  unsigned int device_count = 0;
  nvmlReturn_t count_result = nvmlDeviceGetCount(&device_count);
  if (count_result == NVML_SUCCESS) {
    bool first_p2p = true;
    for (unsigned int i = 0; i < device_count; ++i) {
      if (i == static_cast<unsigned int>(device_ordinal())) {
        continue;
      }
      nvmlDevice_t other_device;
      nvmlReturn_t dev_result = nvmlDeviceGetHandleByIndex(i, &other_device);
      if (dev_result != NVML_SUCCESS) {
        continue;
      }
      nvmlGpuP2PStatus_t p2p_status;
      nvmlReturn_t p2p_result = nvmlDeviceGetP2PStatus(
          nvml_device, other_device, NVML_P2P_CAPS_INDEX_NVLINK, &p2p_status);
      if (p2p_result == NVML_SUCCESS) {
        if (!first_p2p) {
          absl::StrAppend(&status_msg, ", ");
        }
        first_p2p = false;
        absl::StrAppendFormat(&status_msg, "to GPU %d:%s", i,
                              P2PStatusToString(p2p_status));
      }
    }
    if (first_p2p) {
      absl::StrAppend(&status_msg, "none");
    }
  } else {
    absl::StrAppendFormat(&status_msg, "failed to get device count: %s",
                          nvmlErrorString(count_result));
  }

  return status_msg;
}

bool CudaExecutor::IsVmmMemory(const DeviceAddressBase& address) {
  auto handler_or = RetainVmmMemoryHandle(address.opaque());
  if (handler_or.ok()) {
    return true;
  }
  return false;
}

absl::StatusOr<MemorySpace> CudaExecutor::GetPointerMemorySpace(
    const void* ptr) {
  CUdeviceptr pointer = reinterpret_cast<CUdeviceptr>(const_cast<void*>(ptr));
  unsigned int is_managed = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttribute(
      &is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, pointer)));

  if (is_managed) {
    return MemorySpace::kUnified;
  }

  unsigned int value = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuPointerGetAttribute(
      &value, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, pointer)));
  switch (value) {
    case CU_MEMORYTYPE_DEVICE:
      return MemorySpace::kDevice;
    case CU_MEMORYTYPE_HOST:
      return MemorySpace::kHost;
    default:
      return absl::InternalError(
          absl::StrCat("unknown memory space provided by CUDA API: ", value));
  }
}

bool CudaExecutor::IsHostMemoryPinned(const void* ptr, uint64_t size) {
  if (size == 0) return false;
  CUdeviceptr pointer = reinterpret_cast<CUdeviceptr>(const_cast<void*>(ptr));

  // For pageable host memory, cuPointerGetAttributes succeeds but doesn't write
  // RANGE_START_ADDR and RANGE_SIZE. So don't leave the results uninitialized.
  uint64_t start_addr = 0;
  uint64_t range_size = 0;
  unsigned int memory_type = 0;
  CUpointer_attribute attrs[3] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                  CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                  CU_POINTER_ATTRIBUTE_RANGE_SIZE};
  void* results[3] = {&memory_type, &start_addr, &range_size};
  auto status =
      cuda::ToStatus(cuPointerGetAttributes(3, attrs, results, pointer));

  if (!status.ok()) {
    return false;
  }

  if (memory_type != CU_MEMORYTYPE_HOST) {
    return false;
  }

  return reinterpret_cast<const char*>(ptr) + size <=
         reinterpret_cast<const char*>(start_addr) + range_size;
}

int CudaExecutor::GetGpuStreamPriority(StreamPriority priority) {
  if (priority == StreamPriority::Default) {
    return 0;
  }

  absl::call_once(stream_priority_once_, [this]() {
    std::unique_ptr<ActivateContext> activation = Activate();
    int lowest = 0;
    int highest = 0;
    absl::Status status =
        cuda::ToStatus(cuCtxGetStreamPriorityRange(&lowest, &highest));
    if (!status.ok()) {
      LOG(ERROR) << "Could not query stream priority range. Returning default "
                    "priority.";
      stream_priority_query_ok_ = false;
      return;
    }
    stream_priority_lowest_ = lowest;
    stream_priority_highest_ = highest;
    stream_priority_query_ok_ = true;
  });

  if (!stream_priority_query_ok_) {
    return 0;
  }
  return priority == StreamPriority::Highest ? stream_priority_highest_
                                             : stream_priority_lowest_;
}

absl::StatusOr<const CudaKernel*> CudaExecutor::GetCudaKernel(
    const Kernel* kernel) {
  absl::MutexLock lock{in_memory_modules_mu_};
  auto it = loaded_kernels_.find(kernel);
  if (it == loaded_kernels_.end()) {
    return absl::NotFoundError("Kernel not loaded in this executor.");
  }
  return static_cast<const CudaKernel*>(*it);
}

absl::StatusOr<size_t> CudaExecutor::GetKernelParamOffset(
    CUfunction func, uint32_t param_index) {
  const SemanticVersion driver_version =
      GetDeviceDescription().driver_version();
  if (driver_version < SemanticVersion{12, 4, 0}) {
    return absl::UnimplementedError(absl::StrFormat(
        "cuFuncGetParamInfo requires CUDA driver >= 12.4 (found %v).",
        driver_version));
  }
  std::unique_ptr<ActivateContext> activation = Activate();
  size_t param_offset = 0;
  size_t param_size = 0;
  const CUresult result =
      cuFuncGetParamInfo(func, param_index, &param_offset, &param_size);
  if (result == CUDA_ERROR_INVALID_VALUE) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid kernel parameter index %u for cuFuncGetParamInfo.",
        param_index));
  }
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(result, "Failed to query kernel param info"));
  return param_offset;
}

absl::StatusOr<TensorMap> CudaExecutor::CreateTensorMap(
    const TmaDescriptor& tma_desc, void* global_address) {
  ABSL_ASSIGN_OR_RETURN(
      CUtensorMapDataType data_type,
      GetTensorMapDataType(tma_desc.element_size(), tma_desc.float_oob_fill()));
  CUtensorMapSwizzle swizzle = GetTensorMapSwizzle(tma_desc.swizzle());
  CUtensorMapL2promotion l2_promotion =
      GetTensorMapL2Promotion(tma_desc.l2_promotion());
  CUtensorMapFloatOOBfill float_oob_fill =
      GetTensorMapFloatOOBFill(tma_desc.float_oob_fill());
  CUtensorMapInterleave interleave =
      GetTensorMapInterleave(tma_desc.interleave());

  CUtensorMap tensor_map;
  auto result = cuTensorMapEncodeTiled(
      &tensor_map, data_type, tma_desc.num_dimensions(), global_address,
      tma_desc.global_dims().data(), tma_desc.global_strides().data(),
      tma_desc.box_dims().data(), tma_desc.element_strides().data(), interleave,
      swizzle, l2_promotion, float_oob_fill);
  if (result != CUDA_SUCCESS) {
    const char* error_message;
    cuGetErrorString(result, &error_message);
    return absl::InternalError(absl::StrFormat(
        "Failed to create tensormap with cuTensorMapEncodeTiled: %s",
        error_message));
  }
  return absl::bit_cast<TensorMap>(tensor_map);
}

absl::StatusOr<std::unique_ptr<MulticastMemory>>
CudaExecutor::CreateMulticastMemory(uint64_t size, int num_devices) const {
  if (!is_multicast_supported_) {
    return absl::FailedPreconditionError(
        "Multicast memory is not supported on this platform.");
  }
  if (size == 0 || num_devices <= 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Multicast memory size must be > 0 and number of devices "
                     "must be greater than 1, but got size: ",
                     size, " and num_devices: ", num_devices, "."));
  }

  auto multicast_memory = std::make_unique<CudaMulticastMemory>();
  ABSL_RETURN_IF_ERROR(multicast_memory->Initialize(size, num_devices, this));
  return multicast_memory;
}

CudaExecutor::CudaMulticastMemory::~CudaMulticastMemory() {
  if (handle_ != 0) {
    ScopedActivateContext activation(context_);
    for (auto const& [device_ordinal, mapped_memory_ptr] : mapped_devices_) {
      XLA_VLOG_DEVICE(3, device_ordinal) << "Unbind multicast: " << handle_;
      CHECK_OK(cuda::ToStatus(cuMulticastUnbind(handle_, device_ordinal,
                                                /*mcOffset=*/0, padded_size_)));

      XLA_VLOG_DEVICE(3, device_ordinal) << "Unmap ptr: " << mapped_memory_ptr;
      CHECK_OK(cuda::ToStatus(cuMemUnmap(mapped_memory_ptr, padded_size_)));
      XLA_VLOG_DEVICE(3, device_ordinal)
          << "Release address space: " << mapped_memory_ptr;
      CHECK_OK(
          cuda::ToStatus(cuMemAddressFree(mapped_memory_ptr, padded_size_)));
    }
    CHECK_OK(cuda::ToStatus(
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle_))));
  }
}

absl::Status CudaExecutor::CudaMulticastMemory::Initialize(
    uint64_t size, int num_devices, const GpuExecutor* gpu_executor) {
  const CudaExecutor* cuda_executor =
      dynamic_cast<const CudaExecutor*>(gpu_executor);
  if (cuda_executor == nullptr) {
    return absl::InvalidArgumentError("GpuExecutor is not a CudaExecutor.");
  }

  if (handle_ != 0) {
    return absl::FailedPreconditionError(
        "Multicast memory is already initialized.");
  }

  if (num_devices <= 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Number of devices must be greater than 1, but got ",
                     num_devices, "."));
  }

  context_ = cuda_executor->cuda_context_;
  ScopedActivateContext activation(context_);
  CUmemAllocationProp properties = BuildVmmAllocationProp(
      cuda_executor->device_, cuda_executor->device_allocator_options_);
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemGetAllocationGranularity(
      &granularity_, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)));

  padded_size_ = xla::RoundUpTo<size_t>(size, granularity_);
  num_devices_ = num_devices;
  ABSL_ASSIGN_OR_RETURN(CUmulticastObjectProp multicast_properties,
                   CreateMulticastObjectProperties(num_devices_, size));

  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuMulticastCreate(&handle_, &multicast_properties)));
  XLA_VLOG_DEVICE(3, cuda_executor->device_ordinal())
      << "Created multicast memory: " << static_cast<uint64_t>(handle_)
      << " size: " << padded_size_ << " with granularity: " << granularity_
      << " for " << num_devices_ << " devices.";
  return absl::OkStatus();
}

absl::Status CudaExecutor::CudaMulticastMemory::SubscribeDevice(
    int device_number) {
  if (handle_ == 0) {
    return absl::FailedPreconditionError(
        "Multicast memory is not initialized.");
  }

  if (subscribed_devices_ >= num_devices_) {
    return absl::InvalidArgumentError("All devices are already subscribed.");
  }

  XLA_VLOG_DEVICE(3, device_number) << "Subscribe to multicast: " << handle_;
  ScopedActivateContext activation(context_);
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMulticastAddDevice(handle_, device_number)));
  subscribed_devices_++;
  return absl::OkStatus();
}

absl::StatusOr<void*> CudaExecutor::CudaMulticastMemory::MapMemory(
    const DeviceAddressBase& location, const GpuExecutor* gpu_executor) {
  const CudaExecutor* cuda_executor =
      dynamic_cast<const CudaExecutor*>(gpu_executor);
  if (cuda_executor == nullptr) {
    return absl::InvalidArgumentError("GpuExecutor is not a CudaExecutor.");
  }

  if (location.is_null()) {
    return absl::InvalidArgumentError("Device pointer is null.");
  }

  if (handle_ == 0) {
    return absl::FailedPreconditionError(
        "Multicast memory is not initialized.");
  }

  if (subscribed_devices_ != num_devices_) {
    return absl::FailedPreconditionError("All devices should be subscribed.");
  }

  ScopedActivateContext activation(cuda_executor->cuda_context_);
  ABSL_ASSIGN_OR_RETURN(CudaExecutor::VmmMemoryHandle memory_handle,
                   cuda_executor->RetainVmmMemoryHandle(location.opaque()));

  CUmemGenericAllocationHandle retained_memory_handle =
      static_cast<CUmemGenericAllocationHandle>(memory_handle.handle());

  ABSL_ASSIGN_OR_RETURN(auto base_address, cuda_executor->GetMemoryRange(location));
  uint64_t offset = reinterpret_cast<uint64_t>(location.opaque()) -
                    reinterpret_cast<uint64_t>(base_address.opaque());

  // Bind the memory to the multicast object.
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMulticastBindMem(handle_, /*mcOffset=*/0, retained_memory_handle,
                         /*memOffset=*/offset, padded_size_, /*flags=*/0)));

  XLA_VLOG_DEVICE(3, cuda_executor->device_ordinal())
      << "Mapped multicast memory: " << static_cast<uint64_t>(handle_)
      << " size: " << padded_size_ << " with granularity: " << granularity_
      << " to address: " << location.opaque()
      << " offset from base range: " << offset;

  // Map a virtual address range for the multicast memory. Multicast
  // memory is used to reduce the data stored in the multicast object.
  CUdeviceptr multicast_device_ptr;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemAddressReserve(
      &multicast_device_ptr, padded_size_, granularity_, 0, 0)));

  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemMap(multicast_device_ptr, padded_size_, 0, handle_, 0)));

  CUmemAccessDesc accessDesc = GetVmmAccessDesc(cuda_executor->device_);
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemSetAccess(multicast_device_ptr, padded_size_, &accessDesc, 1)));

  absl::MutexLock subscription_lock(mapped_devices_mu_);
  mapped_devices_.emplace(cuda_executor->device_, multicast_device_ptr);
  void* multicast_address = reinterpret_cast<void*>(multicast_device_ptr);
  XLA_VLOG_DEVICE(3, cuda_executor->device_ordinal())
      << "Mapped address: " << location.opaque()
      << " to multimem address: " << multicast_address;
  return multicast_address;
}

}  // namespace gpu
}  // namespace stream_executor
