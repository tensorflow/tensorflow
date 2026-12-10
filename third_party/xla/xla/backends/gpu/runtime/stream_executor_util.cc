/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/stream_executor_util.h"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/primitive_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/gpu/repeat_buffer_kernel.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_metadata.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

using tsl::profiler::TraceMe;
using tsl::profiler::TraceMeEncode;
using tsl::profiler::TraceMeLevel;

namespace xla {
namespace gpu {

// Returns a mutex that can be used to lock the given stream executor.
absl::Mutex& GetGpuMutex(const se::StreamExecutor* stream_exec) {
  // Pre-allocate 16 slots to cover standard multi-GPU host topologies
  // (typically 8 or 16 GPUs per host) with O(1) flat vector indexing. Ordinals
  // >= 16 fall back to PerDeviceState's dynamic copy-on-write storage.
  static absl::NoDestructor<PerDeviceState<absl::Mutex>> mutexes(
      /*num_devices=*/16);
  int device_ordinal = stream_exec->device_ordinal();
  if (ABSL_PREDICT_FALSE(device_ordinal < 0)) {
    static absl::NoDestructor<absl::Mutex> fallback_mu;
    return *fallback_mu;
  }
  absl::StatusOr<absl::Mutex*> mu = mutexes->GetOrCreate(device_ordinal);
  CHECK_OK(mu.status());
  return **mu;
}

absl::StatusOr<std::unique_ptr<se::Kernel>> CreateKernel(
    std::string kernel_name, uint64_t num_args, absl::string_view ptx,
    se::StreamExecutor* stream_exec, uint32_t shared_mem_bytes, bool use_pdl) {
  se::KernelLoaderSpec loader_spec =
      se::KernelLoaderSpec::CreateCudaPtxInMemorySpec(
          ptx, std::move(kernel_name), num_args);

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Kernel> kernel,
                   stream_exec->LoadKernel(loader_spec));

  se::KernelMetadata m;
  m.set_shared_memory_bytes(shared_mem_bytes);
  kernel->set_metadata(m);
  kernel->set_use_pdl(use_pdl);
  return kernel;
}

absl::StatusOr<std::unique_ptr<se::Kernel>> CreateKernel(
    std::string kernel_name, uint64_t num_args,
    absl::Span<const uint8_t> cubin_data, se::StreamExecutor* stream_exec,
    uint32_t shared_mem_bytes, bool use_pdl) {
  se::KernelLoaderSpec loader_spec =
      se::KernelLoaderSpec::CreateCudaCubinInMemorySpec(
          cubin_data, std::move(kernel_name), num_args);

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Kernel> kernel,
                   stream_exec->LoadKernel(loader_spec));

  se::KernelMetadata m;
  m.set_shared_memory_bytes(shared_mem_bytes);
  kernel->set_metadata(m);
  kernel->set_use_pdl(use_pdl);
  return kernel;
}

absl::Status ExecuteKernelOnStream(se::Kernel& kernel,
                                   absl::Span<const se::KernelArg> args,
                                   const LaunchDimensions& dims,
                                   se::Stream* stream,
                                   se::Event* launch_completion_event) {
  TraceMe trace([] { return TraceMeEncode("ExecuteKernelOnStream", {}); },
                /*level=*/TraceMeLevel::kVerbose);

  std::unique_ptr<se::KernelArgsPackedArrayBase> kernel_args;
  {
    TraceMe trace(
        [] {
          return TraceMeEncode("ExecuteKernelOnStream/PackKernelArgs", {});
        },
        /*level=*/TraceMeLevel::kVerbose);
    ABSL_ASSIGN_OR_RETURN(kernel_args, se::PackKernelArgs(args, kernel.metadata()));
  }

  if (launch_completion_event == nullptr) {
    return kernel.Launch(dims.thread_counts_per_block(), dims.block_counts(),
                         dims.cluster_dims(), stream, *kernel_args);
  }
  return kernel.LaunchWithCompletionEvent(
      dims.thread_counts_per_block(), dims.block_counts(), dims.cluster_dims(),
      stream, *kernel_args, launch_completion_event);
}

// Unimplemented for integers yet.
template <typename T, typename Generator>
  requires std::integral<T>
static T UniformDistribution(T lhs, T rhs, Generator* gen) = delete;

template <typename T, typename Generator>
  requires std::floating_point<T>
static T UniformDistribution(T lhs, T rhs, Generator* gen) {
  return std::uniform_real_distribution<T>(lhs, rhs)(*gen);
}

template <typename T>
static void InitializeTypedBuffer(se::Stream* stream,
                                  se::DeviceAddressBase buffer,
                                  int64_t* rng_state) {
  // Accesses to static variables are not locked, since the caller is already
  // in a critical section.

  // Use a large prime number to fragment the accesses.
  constexpr int host_buffer_size = 10069;
  static std::vector<T>* host_buffer = [&] {
    auto* ret = new std::vector<T>(host_buffer_size);
    // Default-seeded random numbers.
    std::mt19937 gen;
    for (auto& element : *ret) {
      constexpr bool kIsIntegral = std::numeric_limits<T>::is_integer;
      constexpr bool kIsLowRange =
          !kIsIntegral && std::numeric_limits<T>::max_exponent <=
                              std::numeric_limits<Eigen::half>::max_exponent;
      // Only double gets random values in double.  Other data types get random
      // values in float then cast them to the target data types.
      using RandomType = typename std::conditional<std::is_same_v<T, double>,
                                                   double, float>::type;
      // Scale down the values for fp16 to have less overflows.
      auto upper_bound = RandomType(kIsLowRange ? 0.1 : 1.0);
      auto rand_val = UniformDistribution(RandomType(0), upper_bound, &gen);
      // For bf16, float or double, it is between [0,1].
      // For fp16, it ranges between [0, 0.1].
      // For integer types, element is either 0 or 1 for less overflows
      // especially for int8_t.
      element = T(kIsIntegral ? rand_val + 0.5 : rand_val);
    }
    return ret;
  }();
  // The buffer of random numbers is treated as being circular, and the seed in
  // *rng_state is the offset in host_buffer that is copied to the zeroth index
  // on the device. For large buffers then repeatedly copying the data from the
  // host is expensive, so we just copy it once and use a kernel to repeat the
  // data as needed.
  CHECK_EQ(0, buffer.size() % sizeof(T));
  int64_t elements_to_fill = buffer.size() / sizeof(T);
  int64_t host_index = *rng_state;
  CHECK_LT(host_index, host_buffer_size);
  *rng_state = (*rng_state + elements_to_fill) % host_buffer_size;
  // Copy the last part of `host_buffer` to the start of `buf` on the device
  int64_t first_size =
      std::min<int64_t>(host_buffer_size - host_index, elements_to_fill);
  CHECK_OK(stream->Memcpy(&buffer, host_buffer->data() + host_index,
                          first_size * sizeof(T)));
  elements_to_fill -= first_size;
  if (elements_to_fill == 0) {
    // Nothing more to do
    return;
  }
  // Issue a second host->device copy to transfer the rest of host_buffer
  int64_t second_size = std::min<int64_t>(host_index, elements_to_fill);
  CHECK_LE(first_size + second_size, host_buffer_size);
  se::DeviceAddressBase mem =
      buffer.GetByteSlice(first_size * sizeof(T), second_size * sizeof(T));
  CHECK_OK(stream->Memcpy(&mem, host_buffer->data(), mem.size()));
  elements_to_fill -= second_size;
  if (elements_to_fill == 0) {
    // Nothing more to do
    return;
  }
  // Repeat the host_buffer_size elements at the start of `buf` to the end
  CHECK_EQ(elements_to_fill, buffer.size() / sizeof(T) - host_buffer_size);
  se::StreamExecutor* executor = stream->parent();
  auto kernel =
      stream_executor::gpu::GpuKernelRegistry::GetGlobalRegistry()
          .LoadKernel<stream_executor::gpu::RepeatBufferKernel>(executor);
  if (!kernel.ok()) {
    LOG(FATAL) << "Could not load RepeatBufferKernel: " << kernel.status();
  }
  // Launch the kernel with at least host_buffer_bytes threads. Each thread
  // will read one byte of `host_buffer` from the start of `buffer`, where the
  // Memcpy call(s) above put it, and scatter it through the rest of `buffer`.
  constexpr int64_t host_buffer_bytes = host_buffer_size * sizeof(T);
  constexpr int threads_per_block = 256;
  constexpr int blocks_per_grid =
      (host_buffer_bytes + threads_per_block - 1) / threads_per_block;
  CHECK_OK(kernel->Launch(se::ThreadDim(threads_per_block, 1, 1),
                          se::BlockDim(blocks_per_grid, 1, 1), stream, buffer,
                          host_buffer_bytes,
                          static_cast<int64_t>(buffer.size())));
}

void InitializeBuffer(se::Stream* stream, PrimitiveType buffer_type,
                      int64_t* rng_state, se::DeviceAddressBase buffer) {
  return primitive_util::PrimitiveTypeSwitch<void>(
      [&](auto primitive_type_constant) -> void {
        if constexpr (primitive_util::IsFloatingPointType(
                          primitive_type_constant) ||
                      primitive_util::IsIntegralType(primitive_type_constant)) {
          using NativeT = typename primitive_util::PrimitiveTypeToNative<
              primitive_type_constant>::type;
          return InitializeTypedBuffer<NativeT>(stream, buffer, rng_state);
        }
        if constexpr (primitive_util::IsComplexType(primitive_type_constant)) {
          using NativeT = typename primitive_util::PrimitiveTypeToNative<
              primitive_type_constant>::type;
          return InitializeTypedBuffer<typename NativeT::value_type>(
              stream, buffer, rng_state);
        }
        // Using S8 for PRED initialization, as vector<bool> has different
        // semantics and cannot be used as a buffer.
        if constexpr (primitive_type_constant == PRED) {
          return InitializeTypedBuffer<int8_t>(stream, buffer, rng_state);
        }
        LOG(FATAL) << "Unexpected type: "
                   << primitive_util::LowercasePrimitiveTypeName(buffer_type);
      },
      buffer_type);
}

}  // namespace gpu
}  // namespace xla
