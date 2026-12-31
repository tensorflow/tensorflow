/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/cuda_stream.h"

#include <stdalign.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_context.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/cuda/cuda_event.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/cuda/green_context.h"
#include "xla/stream_executor/cuda/host_callback_registry.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_common.h"
#include "xla/tsl/util/env_var.h"  // IWYU pragma: keep
#include "tsl/profiler/lib/nvtx_utils.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

using tsl::profiler::TraceMe;
using tsl::profiler::TraceMeEncode;
using tsl::profiler::TraceMeLevel;

namespace stream_executor {
namespace gpu {

namespace {

absl::Status WaitStreamOnEvent(StreamExecutor* executor, CUstream stream,
                               CUevent event) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  return cuda::ToStatus(cuStreamWaitEvent(stream, event, 0 /* = flags */));
}

absl::Status RecordGpuEvent(StreamExecutor* executor, CUevent event,
                            CUstream stream) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  return cuda::ToStatus(cuEventRecord(event, stream),
                        "Error recording CUDA event");
}

absl::StatusOr<CUstream> CreateStream(StreamExecutor* executor, int priority) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  CUstream stream;
  // If the priority is 0, then use the previous api to create the stream with
  // the default priority for backward compatibility. Probably there is no
  // difference in using the new api call but leaving it as is for now.
  if (priority == 0) {
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING)));
  } else {
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, priority)));
  }

  VLOG(2) << "Successfully created stream " << stream << " for executor "
          << executor << " on thread";
  return stream;
}

absl::StatusOr<bool> StreamIsCapturing(CUstream stream) {
  VLOG(2) << "Checking if stream " << stream << " is capturing";

  CUstreamCaptureStatus status;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuStreamIsCapturing(stream, &status),
                                 "Failed to check stream capturing status"));

  return status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
}

absl::Status AsynchronousMemcpyD2H(StreamExecutor* executor, void* host_dst,
                                   CUdeviceptr gpu_src, uint64_t size,
                                   CUstream stream) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();

  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuMemcpyDtoHAsync(host_dst, gpu_src, size, stream)));

  VLOG(2) << "Successfully enqueued async memcpy D2H of " << size
          << " bytes from " << absl::bit_cast<void*>(gpu_src) << " to "
          << host_dst << " on stream " << stream;
  return absl::OkStatus();
}

absl::Status AsynchronousMemcpyH2D(StreamExecutor* executor,
                                   CUdeviceptr gpu_dst, const void* host_src,
                                   uint64_t size, CUstream stream) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuMemcpyHtoDAsync(gpu_dst, host_src, size, stream)));

  VLOG(2) << "Successfully enqueued async memcpy H2D of " << size << " bytes"
          << " from " << host_src << " to " << absl::bit_cast<void*>(gpu_dst)
          << " on stream " << stream;
  return absl::OkStatus();
}

// Returns whether the device associated with the currently active CUDA context
// can directly access `ptr` (requiring read-write access when `write` is true,
// or read access when false). Callers must activate the stream's context first.
bool IsDirectlyAccessible(CUdeviceptr ptr, bool write) {
  if (ptr == 0) {
    return false;
  }
  unsigned int access_flags = 0;
  CUresult result = cuPointerGetAttribute(
      &access_flags, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS, ptr);
  if (result != CUDA_SUCCESS) {
    return false;
  }
  const unsigned int required_flags =
      write ? CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE
            : CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READ;
  return (access_flags & required_flags) == required_flags;
}

bool IsFabricMemory(CUdeviceptr ptr) {
  if (ptr == 0) {
    return false;
  }
  // The driver writes CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES as a 64-bit
  // value, so a narrower variable leads to a stack buffer overflow.
  uint64_t handle_types = 0;
  CUresult result = cuPointerGetAttribute(
      &handle_types, CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, ptr);
  return result == CUDA_SUCCESS &&
         (handle_types & CU_MEM_HANDLE_TYPE_FABRIC) != 0;
}

absl::Status AsynchronousMemcpyD2D(StreamExecutor* executor,
                                   CUdeviceptr gpu_dst, CUdeviceptr gpu_src,
                                   uint64_t size, CUstream stream) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();

  // In graph capture mode we never have operations that access peer memory, so
  // we can always make a call to cuMemcpyDtoDAsync.
  ABSL_ASSIGN_OR_RETURN(bool is_capturing, StreamIsCapturing(stream));

  // Prefer cuMemcpyDtoDAsync whenever the active context can directly write
  // `gpu_dst` and read `gpu_src` (e.g., peer-mapped VMM, memory pools, or P2P
  // allocations): unlike cuMemcpyPeerAsync, it avoids acquiring the peer GPU's
  // context lock on VMM and pool memory.
  if ((gpu_dst == 0 || gpu_src == 0) || is_capturing ||
      (IsDirectlyAccessible(gpu_dst, /*write=*/true) &&
       IsDirectlyAccessible(gpu_src, /*write=*/false)) ||
      IsFabricMemory(gpu_dst) || IsFabricMemory(gpu_src)) {
    // GetContextMap()->GetAnyContext() doesn't work when ptr == 0.
    // This happens when the size is 0.
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuMemcpyDtoDAsync(gpu_dst, gpu_src, size, stream)));
  } else {
    // Any context work here.
    CUcontext dst_context = CudaContext::GetContextMap()->GetAnyContext(
        absl::bit_cast<void*>(gpu_dst));
    CUcontext src_context = CudaContext::GetContextMap()->GetAnyContext(
        absl::bit_cast<void*>(gpu_src));

    if (dst_context == src_context) {
      // Since the CUDA context is the same, the src and dst are within the same
      // GPU. So we can use cuMemcpyDtoD.
      ABSL_RETURN_IF_ERROR(
          cuda::ToStatus(cuMemcpyDtoDAsync(gpu_dst, gpu_src, size, stream)));
    } else {
      ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemcpyPeerAsync(
          gpu_dst, dst_context, gpu_src, src_context, size, stream)));
    }
  }

  VLOG(2) << "Successfully enqueued async memcpy D2H of " << size << " bytes"
          << " from " << absl::bit_cast<void*>(gpu_src) << " to "
          << absl::bit_cast<void*>(gpu_dst) << " on stream " << stream;
  return absl::OkStatus();
}

absl::Status SynchronizeStream(StreamExecutor* executor, CUstream stream) {
  TraceMe trace(
      [] { return TraceMeEncode("CudaStream::SynchronizeStream", {}); },
      /*level=*/TraceMeLevel::kVerbose);
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  CHECK(stream != nullptr);
  return cuda::ToStatus(cuStreamSynchronize(stream),
                        "Could not synchronize CUDA stream");
}

}  // namespace

/*static*/ absl::StatusOr<CudaStream::CaptureHandle>
CudaStream::CaptureHandle::BeginCapture(CudaStream* stream, CUgraph graph,
                                        const CUgraphNode* dependencies,
                                        const CUgraphEdgeData* dependency_data,
                                        size_t num_dependencies,
                                        CUstreamCaptureMode mode) {
  if (stream->parent()->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    return absl::UnimplementedError(
        "Stream capture to graph requires CUDA driver 12.3 or newer");
  }

  if (stream->type_ == CudaStreamType::kCudaGraphCapture) {
    return absl::FailedPreconditionError(
        "Cannot begin capture on a capture stream.");
  }

  absl::call_once(stream->capture_stream_once_, [stream]() {
    auto* executor = static_cast<CudaExecutor*>(stream->parent());
    stream->capture_stream_ = executor->CreateStream(
        stream->priority(), CudaStreamType::kCudaGraphCapture,
        stream->green_context_);
  });
  if (!stream->capture_stream_.ok()) {
    return stream->capture_stream_.status();
  }
  CudaStream* capture_stream = stream->capture_stream_->get();
  ABSL_ASSIGN_OR_RETURN(bool is_capturing,
                   StreamIsCapturing(capture_stream->stream_handle_));
  if (is_capturing) {
    return absl::FailedPreconditionError("Capture stream is already capturing");
  }
  auto* executor = static_cast<CudaExecutor*>(stream->parent());
  executor->EnterStreamCapture();
  absl::Cleanup exit_capture_on_error = [&] { executor->ExitStreamCapture(); };
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuStreamBeginCaptureToGraph(capture_stream->stream_handle_, graph,
                                  /*dependencies=*/dependencies,
                                  /*dependencyData=*/dependency_data,
                                  /*numDependencies=*/num_dependencies, mode),
      "Failed to begin stream capture to graph"));
  std::move(exit_capture_on_error).Cancel();
  return CudaStream::CaptureHandle(capture_stream, graph);
}

CudaStream::CaptureHandle::CaptureHandle(CaptureHandle&& other)
    : stream_(other.stream_), graph_(other.graph_) {
  other.stream_ = nullptr;
  other.graph_ = nullptr;
}

absl::Status CudaStream::CaptureHandle::EndCapture() {
  if (stream_ != nullptr && graph_ != nullptr) {
    absl::Cleanup cleanup = [this] {
      static_cast<CudaExecutor*>(stream_->parent())->ExitStreamCapture();
      stream_ = nullptr;
      graph_ = nullptr;
    };
    CUgraph captured_graph;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(
        cuStreamEndCapture(stream_->stream_handle_, &captured_graph),
        "Failed to end stream capture"));
    if (captured_graph != graph_) {
      return absl::InternalError(
          "Stream capture should update the graph passed to BeginCapture");
    }
  }
  return absl::OkStatus();
}

CudaStream::CaptureHandle::~CaptureHandle() { EndCapture().IgnoreError(); }

CudaStream::CudaStream(
    CudaExecutor* executor, CudaEvent completed_event,
    std::optional<std::variant<StreamPriority, int>> priority,
    CUstream stream_handle, CudaStreamType type,
    const GreenContext* green_context)
    : StreamCommon(executor, priority),
      executor_(executor),
      completed_event_(std::move(completed_event)),
      stream_handle_(stream_handle),
      type_(type),
      green_context_(green_context),
      callback_registry_handle_(
          type == CudaStreamType::kCudaGraphCapture
              ? nullptr
              : executor->GetHostCallbackRegistry()->CreateHandle(
                    /*synchronization_callback=*/
                    [this]() {
                      return SynchronizeStream(executor_, stream_handle_);
                    },
                    /*status_callback=*/[this] { return RefreshStatus(); })) {}

absl::StatusOr<std::unique_ptr<CudaStream>> CudaStream::Create(
    CudaExecutor* executor,
    std::optional<std::variant<StreamPriority, int>> priority,
    CudaStreamType type, const GreenContext* green_context) {
  int stream_priority = [&]() {
    if (priority.has_value() && std::holds_alternative<int>(priority.value())) {
      return std::get<int>(priority.value());
    }
    std::unique_ptr<ActivateContext> activation = executor->Activate();
    return executor->GetGpuStreamPriority(
        std::get<StreamPriority>(priority.value_or(StreamPriority::Default)));
  }();

  CUstream stream_handle;
  if (green_context != nullptr) {
    // Green-context streams are created with the device's primary context
    // current; the green context scopes launches to its SM partition.
    std::unique_ptr<ActivateContext> activation = executor->Activate();
    ABSL_ASSIGN_OR_RETURN(stream_handle,
                     green_context->CreateStream(stream_priority));
  } else {
    ABSL_ASSIGN_OR_RETURN(stream_handle, CreateStream(executor, stream_priority));
  }

  ABSL_ASSIGN_OR_RETURN(auto completed_event,
                   CudaEvent::Create(executor,
                                     /*allow_timing=*/false));

  return std::unique_ptr<CudaStream>(
      new CudaStream(executor, std::move(completed_event), priority,
                     stream_handle, type, green_context));
}

absl::Status CudaStream::WaitFor(Stream* other) {
  CudaStream* other_stream = static_cast<CudaStream*>(other);

  // Guard `completed_event_` so concurrent `WaitFor(other)` calls do not race
  // `cuEventRecord` against `cuStreamWaitEvent` on the same CUevent.
  absl::MutexLock lock(other_stream->completed_event_mu_);
  ABSL_RETURN_IF_ERROR(other_stream->RecordCompletedEvent());
  return WaitStreamOnEvent(executor_, stream_handle_,
                           other_stream->completed_event_.GetHandle());
}

absl::Status CudaStream::RecordEvent(Event* event) {
  return RecordGpuEvent(executor_, static_cast<CudaEvent*>(event)->GetHandle(),
                        stream_handle_);
}

absl::Status CudaStream::WaitFor(Event* event) {
  return WaitStreamOnEvent(executor_, stream_handle_,
                           static_cast<CudaEvent*>(event)->GetHandle());
}

absl::Status CudaStream::RecordCompletedEvent() {
  return RecordEvent(&completed_event_);
}

namespace {
void DestroyStream(StreamExecutor* executor, CUstream stream) {
  if (stream == nullptr) {
    return;
  }

  std::unique_ptr<ActivateContext> activation = executor->Activate();
  CUresult res = cuStreamQuery(stream);
  if (res != CUDA_SUCCESS) {
    LOG(ERROR) << "Stream not idle on destroy: " << cuda::ToStatus(res);
  }

  auto status = cuda::ToStatus(cuStreamDestroy(stream));
  if (!status.ok()) {
    LOG(ERROR) << "Failed to destroy CUDA stream for executor " << executor
               << ": " << status;
  } else {
    VLOG(2) << "Successfully destroyed stream " << stream << " for executor "
            << executor;
  }
}

}  // namespace

CudaStream::~CudaStream() {
  // Ensure that all pending host callbacks are handled before the stream is
  // destroyed.
  callback_registry_handle_.reset();
  executor_->DeallocateStream(this);
  DestroyStream(executor_, stream_handle_);
}

absl::Status CudaStream::BlockHostUntilDone() {
  if (type_ == CudaStreamType::kCudaGraphCapture) {
    return absl::FailedPreconditionError(
        "BlockHostUntilDone is not allowed on capture streams.");
  }
  CHECK_NE(callback_registry_handle_, nullptr);
  TraceMe trace(
      [] { return TraceMeEncode("CudaStream::BlockHostUntilDone", {}); },
      /*level=*/TraceMeLevel::kVerbose);
  // SynchronizeStream will wait for any pending host callbacks, but if the
  // stream is itself poisoned, it will fail without waiting. So we force fail
  // them to be called before returning.
  absl::Status status = SynchronizeStream(executor_, stream_handle_);
  if (!status.ok()) {
    callback_registry_handle_->FailAll(status);
    return status;
  }
  // TSAN complains of cuda host callbacks racing for data accessed
  // after BlockHostUntilDone even though they are synchronized. This
  // annotation establishes the happens-after relationship.
  (void)tsan_proxy_.load(std::memory_order_acquire);
  return absl::OkStatus();
}

absl::Status CudaStream::RefreshStatus() {
  if (type_ == CudaStreamType::kCudaGraphCapture) {
    return absl::FailedPreconditionError(
        "RefreshStatus is not allowed on capture streams.");
  }
  TraceMe trace([] { return TraceMeEncode("CudaStream::RefreshStatus", {}); },
                /*level=*/TraceMeLevel::kVerbose);
  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  // Backup check in case capturing was started using raw CUDA APIs.
  // In that case, refresh will return ok and monitoring must wait until capture
  // has ended.
  ABSL_ASSIGN_OR_RETURN(bool is_capturing, StreamIsCapturing(stream_handle_));
  if (is_capturing) {
    return absl::OkStatus();
  }
  CUresult res = cuStreamQuery(stream_handle_);
  if (res == CUDA_SUCCESS || res == CUDA_ERROR_NOT_READY) {
    return absl::OkStatus();
  }
  return cuda::ToStatus(res, "Error querying CUDA stream status");
}

absl::Status CudaStream::Memset32(DeviceAddressBase* location, uint32_t pattern,
                                  uint64_t size) {
  if (absl::bit_cast<uintptr_t>(location->opaque()) % alignof(uint32_t) != 0) {
    return absl::InvalidArgumentError("location must be 4 byte aligned.");
  }
  if (size % sizeof(uint32_t) != 0) {
    return absl::InvalidArgumentError("size must be a multiple of 4 bytes.");
  }
  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  return cuda::ToStatus(
      cuMemsetD32Async(absl::bit_cast<CUdeviceptr>(location->opaque()), pattern,
                       size / 4, stream_handle_),
      "Failed to enqueue async memset operation");
}

absl::Status CudaStream::MemZero(DeviceAddressBase* location, uint64_t size) {
  if (reinterpret_cast<uintptr_t>(location->opaque()) % alignof(uint32_t) ==
          0 &&
      size % sizeof(uint32_t) == 0) {
    return Memset32(location, 0x0, size);
  } else {
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    return cuda::ToStatus(
        cuMemsetD8Async(absl::bit_cast<CUdeviceptr>(location->opaque()), 0x0,
                        size, stream_handle_),
        "Failed to enqueue async memset operation");
  }
}

absl::Status CudaStream::Memcpy(DeviceAddressBase* gpu_dst,
                                const DeviceAddressBase& gpu_src,
                                uint64_t size) {
  return AsynchronousMemcpyD2D(
      executor_, absl::bit_cast<CUdeviceptr>(gpu_dst->opaque()),
      absl::bit_cast<CUdeviceptr>(gpu_src.opaque()), size, stream_handle_);
}

absl::Status CudaStream::Memcpy(DeviceAddressBase* gpu_dst,
                                const void* host_src, uint64_t size) {
  return AsynchronousMemcpyH2D(executor_,
                               absl::bit_cast<CUdeviceptr>(gpu_dst->opaque()),
                               host_src, size, stream_handle_);
}

absl::Status CudaStream::Memcpy(void* host_dst,
                                const DeviceAddressBase& gpu_src,
                                uint64_t size) {
  return AsynchronousMemcpyD2H(executor_, host_dst,
                               absl::bit_cast<CUdeviceptr>(gpu_src.opaque()),
                               size, stream_handle_);
}

namespace {
#if CUDA_VERSION >= 13020
bool UseSpinwaitHostCallback() {
  static bool use_spinwait = []() {
    bool use_spinwait = false;
    tsl::ReadBoolFromEnvVar("XLA_CUDA_HOST_CALLBACK_SPINWAIT", false,
                            &use_spinwait)
        .IgnoreError();
    if (!use_spinwait) return false;
    int driver_version = 0;
    cuDriverGetVersion(&driver_version);
    use_spinwait = driver_version >= 13020;
    if (use_spinwait) {
      LOG(INFO) << "Using spinwait host callback (cuLaunchHostFunc_v2).";
    }
    return use_spinwait;
  }();
  return use_spinwait;
}
#endif
}  // namespace

absl::Status CudaStream::DoHostCallbackWithStatus(
    absl::AnyInvocable<absl::Status() &&> callback) {
  return DoHostCallbackWithStatus(std::move(callback), nullptr);
}

absl::Status CudaStream::DoHostCallbackWithStatus(
    absl::AnyInvocable<absl::Status() &&> callback,
    absl::AnyInvocable<void(absl::Status) &&> error_cb) {
  if (type_ == CudaStreamType::kCudaGraphCapture) {
    return absl::FailedPreconditionError(
        "Host callbacks are not allowed on capture streams.");
  }
  CHECK_NE(callback_registry_handle_, nullptr);
  auto enqueue_cb =
      [stream_handle = stream_handle_](
          HostCallbackRegistry::RegistryHandle::DeviceCb device_cb,
          void* data) -> absl::Status {
// cuHostLaunchFunc is regressed in cuda 12.9 and later. It can result in long
// blocking stalls in the cuda driver. Mitigation is to use cuLaunchHostFunc_v2
// with CU_HOST_TASK_SPINWAIT mode if possible.
#if CUDA_VERSION >= 13020
    if (UseSpinwaitHostCallback()) {
      CUhostTaskSyncMode mode = CU_HOST_TASK_SPINWAIT;
      TraceMe trace("cuLaunchHostFunc_v2(spin)");
      return cuda::ToStatus(
          cuLaunchHostFunc_v2(stream_handle, device_cb, data, mode));
    }
#endif
    TraceMe trace("cuLaunchHostFunc");
    return cuda::ToStatus(cuLaunchHostFunc(stream_handle, device_cb, data));
  };
  const auto annotate_cb = [this](auto&& cb) {
    return [this, cb = std::forward<decltype(cb)>(cb)](auto&&... args) mutable {
      // TSAN complains of cuda host callbacks racing for data accessed
      // after BlockHostUntilDone even though they are  synchronized. This
      // annotation establishes the happens-before relationship.
      auto cleanup = absl::MakeCleanup(
          [this] { tsan_proxy_.fetch_add(1, std::memory_order_release); });
      return std::forward<decltype(cb)>(cb)(
          std::forward<decltype(args)>(args)...);
    };
  };
  return callback_registry_handle_->AddCallback(
      annotate_cb(std::move(callback)),
      error_cb ? annotate_cb(std::move(error_cb)) : std::move(error_cb),
      enqueue_cb);
}

namespace {
absl::Status LaunchCudaKernel(
    StreamExecutor* executor, absl::string_view kernel_name,
    CUfunction function, unsigned int grid_dim_x, unsigned int grid_dim_y,
    unsigned int grid_dim_z, unsigned int block_dim_x, unsigned int block_dim_y,
    unsigned int block_dim_z, unsigned int shared_mem_bytes, CUstream stream,
    void** kernel_params, void** extra, std::optional<ClusterDim> cluster_dims,
    bool use_pdl, Event* launch_completion_event) {
  TraceMe trace0([] { return TraceMeEncode("LaunchCudaKernel", {}); },
                 /*level=*/TraceMeLevel::kVerbose);

  std::unique_ptr<ActivateContext> activation = executor->Activate();

  if (VLOG_IS_ON(2)) {
    std::string msg = absl::StrCat("Launching kernel: ", kernel_name);
    if (cluster_dims.has_value()) {
      absl::StrAppend(&msg, "; cdx: ", cluster_dims->x,
                      " cdy: ", cluster_dims->y, " cdz: ", cluster_dims->z);
    }
    absl::StrAppend(&msg, "; gdx: ", grid_dim_x, " gdy: ", grid_dim_y,
                    " gdz: ", grid_dim_z, " bdx: ", block_dim_x,
                    " bdy: ", block_dim_y, " bdz: ", block_dim_z,
                    "; shared_mem_bytes: ", shared_mem_bytes);
    VLOG(2) << msg;
  }

  auto to_status = [&](CUresult result) {
    if (result == CUDA_SUCCESS) {
      return absl::OkStatus();
    }
    std::string msg =
        absl::StrCat("Failed to launch CUDA kernel: ", kernel_name);
    if (cluster_dims.has_value()) {
      absl::StrAppend(&msg, "; cluster dims: ", cluster_dims->x, "x",
                      cluster_dims->y, "x", cluster_dims->z);
    }
    absl::StrAppend(&msg, "; block dims: ", block_dim_x, "x", block_dim_y, "x",
                    block_dim_z, "; grid dims: ", grid_dim_x, "x", grid_dim_y,
                    "x", grid_dim_z,
                    "; shared memory size: ", shared_mem_bytes);
    return cuda::ToStatus(result, msg);
  };

  if (cluster_dims.has_value() || use_pdl ||
      launch_completion_event != nullptr) {
    CUlaunchConfig launch_config;
    memset(&launch_config, 0, sizeof(launch_config));
    launch_config.blockDimX = block_dim_x;
    launch_config.blockDimY = block_dim_y;
    launch_config.blockDimZ = block_dim_z;
    launch_config.gridDimX = grid_dim_x;
    launch_config.gridDimY = grid_dim_y;
    launch_config.gridDimZ = grid_dim_z;
    launch_config.hStream = stream;
    launch_config.sharedMemBytes = shared_mem_bytes;

    absl::InlinedVector<CUlaunchAttribute, 3> attrs;

    if (cluster_dims.has_value()) {
      CUlaunchAttribute attr{};
      attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      attr.value.clusterDim.x = static_cast<unsigned int>(cluster_dims->x);
      attr.value.clusterDim.y = static_cast<unsigned int>(cluster_dims->y);
      attr.value.clusterDim.z = static_cast<unsigned int>(cluster_dims->z);
      attrs.push_back(attr);
    }

    if (use_pdl) {
      CUlaunchAttribute attr{};
      attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      attr.value.programmaticStreamSerializationAllowed = 1;
      attrs.push_back(attr);
    }

    // Records once the last block has been dispatched, not on completion.
    if (launch_completion_event != nullptr) {
      if (executor->GetDeviceDescription().driver_version() <
          SemanticVersion{12, 3, 0}) {
        return absl::UnimplementedError(
            "Launch completion events require CUDA driver 12.3 or newer");
      }
      CUlaunchAttribute attr{};
      attr.id = CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
      attr.value.launchCompletionEvent.event =
          absl::down_cast<CudaEvent*>(launch_completion_event)->GetHandle();
      attr.value.launchCompletionEvent.flags = 0;
      attrs.push_back(attr);
    }

    launch_config.attrs = attrs.data();
    launch_config.numAttrs = attrs.size();

    TraceMe trace(
        [] { return TraceMeEncode("LaunchCudaKernel/cuLaunchKernelEx", {}); },
        /*level=*/TraceMeLevel::kVerbose);
    return to_status(
        cuLaunchKernelEx(&launch_config, function, kernel_params, extra));
  }

  TraceMe trace(
      [&] { return TraceMeEncode("LaunchCudaKernel/cuLaunchKernel", {}); },
      /*level=*/TraceMeLevel::kVerbose);
  return to_status(cuLaunchKernel(
      function, grid_dim_x, grid_dim_y, grid_dim_z, block_dim_x, block_dim_y,
      block_dim_z, shared_mem_bytes, stream, kernel_params, extra));
}

}  // namespace

absl::Status CudaStream::LaunchKernel(
    const ThreadDim& thread_dims, const BlockDim& block_dims,
    const std::optional<ClusterDim>& cluster_dims, void* function,
    absl::string_view name, void** args, int64_t shmem_bytes, bool use_pdl) {
  return LaunchKernelWithCompletionEvent(thread_dims, block_dims, cluster_dims,
                                         function, name, args, shmem_bytes,
                                         use_pdl, nullptr);
}

absl::Status CudaStream::LaunchKernelWithCompletionEvent(
    const ThreadDim& thread_dims, const BlockDim& block_dims,
    const std::optional<ClusterDim>& cluster_dims, void* function,
    absl::string_view name, void** args, int64_t shmem_bytes, bool use_pdl,
    Event* launch_completion_event) {
  TraceMe trace([] { return TraceMeEncode("CudaStream::LaunchKernel", {}); },
                /*level=*/TraceMeLevel::kVerbose);

  return LaunchCudaKernel(
      executor_, name, static_cast<CUfunction>(function), block_dims.x,
      block_dims.y, block_dims.z, thread_dims.x, thread_dims.y, thread_dims.z,
      shmem_bytes, stream_handle_, args,
      /*extra=*/nullptr, cluster_dims, use_pdl, launch_completion_event);
}

void CudaStream::SetName(std::string name) {
  tsl::profiler::NameStream(
      absl::bit_cast<tsl::profiler::StreamHandle>(stream_handle_), name);
  StreamCommon::SetName(std::move(name));
}

absl::StatusOr<CudaStream::CaptureHandle> CudaStream::BeginCapture(
    CUgraph graph, const CUgraphNode* dependencies,
    const CUgraphEdgeData* dependency_data, size_t num_dependencies,
    CUstreamCaptureMode mode) {
  return CudaStream::CaptureHandle::BeginCapture(
      this, graph, dependencies, dependency_data, num_dependencies, mode);
}

}  // namespace gpu
}  // namespace stream_executor
