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

#include "xla/stream_executor/cuda/cudart_kernel_registry.h"

#include <elf.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/tsl/util/maybe_owning_span.h"

namespace stream_executor::cuda {
namespace {

// Captured fatbin blob together with the mangled kernel name.
struct FatbinAndName {
  absl::Span<const uint8_t> fatbin;
  absl::string_view name;
};

class KernelRegistry {
 public:
  void RegisterFatBinary(void** handle, const void* fat_cubin);
  void RegisterCudaRuntimeKernel(void** handle, const void* host_fun,
                                 absl::string_view name);
  absl::StatusOr<FatbinAndName> FindFatbinAndName(const void* host_fun) const;

 private:
  struct RegisteredKernel {
    void** fatbin_handle;
    std::string name;
  };

  mutable absl::Mutex mutex_;
  absl::flat_hash_map<void**, absl::Span<const uint8_t>> fatbin_map_
      ABSL_GUARDED_BY(mutex_);
  absl::flat_hash_map<const void*, RegisteredKernel> kernel_map_
      ABSL_GUARDED_BY(mutex_);
};

void KernelRegistry::RegisterFatBinary(void** handle, const void* fat_cubin) {
  if (handle == nullptr || fat_cubin == nullptr) {
    return;
  }
  auto span_opt = ParseFatBinaryOrElf(fat_cubin);
  if (!span_opt.has_value()) {
    return;
  }
  absl::MutexLock lock(mutex_);
  fatbin_map_[handle] = *span_opt;
}

void KernelRegistry::RegisterCudaRuntimeKernel(void** handle,
                                               const void* host_fun,
                                               absl::string_view name) {
  if (host_fun == nullptr) {
    return;
  }
  absl::MutexLock lock(mutex_);
  kernel_map_[host_fun] = {handle, std::string(name)};
}

absl::StatusOr<FatbinAndName> KernelRegistry::FindFatbinAndName(
    const void* host_fun) const {
  if (host_fun == nullptr) {
    return absl::InvalidArgumentError("Host function pointer cannot be null");
  }
  absl::MutexLock lock(mutex_);

  auto k_it = kernel_map_.find(host_fun);
  if (k_it == kernel_map_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Kernel with host function pointer %p not found in CUDA runtime kernel "
        "registry. Did you use the embeddable_cuda_library Bazel macro?",
        host_fun));
  }

  void** fat_handle = k_it->second.fatbin_handle;
  auto f_it = fatbin_map_.find(fat_handle);
  if (f_it == fatbin_map_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Fatbinary for kernel '%s' (handle %p) not found in CUDA runtime "
        "kernel registry",
        k_it->second.name, static_cast<const void*>(fat_handle)));
  }

  return FatbinAndName{f_it->second, k_it->second.name};
}

KernelRegistry& GetKernelRegistry() {
  static absl::NoDestructor<KernelRegistry> registry;
  return *registry;
}

}  // namespace

absl::StatusOr<CudaRuntimeKernel> FindCudaRuntimeKernel(const void* host_fun) {
  ABSL_ASSIGN_OR_RETURN(FatbinAndName fatbin_and_name,
                   GetKernelRegistry().FindFatbinAndName(host_fun));
  return CudaRuntimeKernel{fatbin_and_name.fatbin, fatbin_and_name.name};
}

absl::StatusOr<CudaRuntimeKernel> FindCudaRuntimeKernel(
    const void* host_fun, const CudaComputeCapability& compute_capability) {
  ABSL_ASSIGN_OR_RETURN(FatbinAndName fatbin_and_name,
                   GetKernelRegistry().FindFatbinAndName(host_fun));
  ABSL_ASSIGN_OR_RETURN(tsl::MaybeOwningSpan<uint8_t> cubin,
                   FindCubinForArch(fatbin_and_name.fatbin, compute_capability),
                   _ << " for kernel '" << fatbin_and_name.name << "'");
  if (std::optional<absl::Span<const uint8_t>> borrowed = cubin.borrowed();
      borrowed.has_value()) {
    return CudaRuntimeKernel{*borrowed, fatbin_and_name.name};
  }
  // Decompressed CUBINs are owned by `cubin` and cannot outlive this call as a
  // non-owning Span. This restriction will be lifted in the next change, which
  // caches decompressed CUBINs in the kernel registry.
  return absl::NotFoundError(absl::StrFormat(
      "Compressed CUBIN for kernel '%s' requires registry caching",
      fatbin_and_name.name));
}

absl::StatusOr<CudaKernelFuncAttributes> FindCudaRuntimeKernelFuncAttributes(
    const void* host_fun, const CudaComputeCapability& compute_capability) {
  ABSL_ASSIGN_OR_RETURN(FatbinAndName fatbin_and_name,
                   GetKernelRegistry().FindFatbinAndName(host_fun));
  ABSL_ASSIGN_OR_RETURN(tsl::MaybeOwningSpan<uint8_t> cubin,
                   FindCubinForArch(fatbin_and_name.fatbin, compute_capability),
                   _ << " for kernel '" << fatbin_and_name.name << "'");
  return ParseFuncAttributesFromCubin(cubin.span(), fatbin_and_name.name,
                                      compute_capability);
}

}  // namespace stream_executor::cuda

extern "C" {

// Weak declarations of CUDA runtime registration functions. They are resolved
// when `libcudart` is linked into the binary.
__attribute__((weak)) void** __cudaRegisterFatBinary(void* fat_cubin);
__attribute__((weak)) void __cudaRegisterFunction(
    void** fat_cubin_handle, const char* host_fun, char* device_fun,
    const char* device_name, int thread_limit, void* tid, void* bid,
    void* b_dim, void* g_dim, int* w_size);

// Entry points targeted by `objcopy --redefine-sym` when
// `embeddable_cuda_library` is configured with `register_with_cudart = True`.
void** __xla_cudart_cudaRegisterFatBinary(void* fat_cubin) {
  void** handle = __cudaRegisterFatBinary(fat_cubin);
  ::stream_executor::cuda::GetKernelRegistry().RegisterFatBinary(handle,
                                                                 fat_cubin);
  return handle;
}

void __xla_cudart_cudaRegisterFunction(void** fat_cubin_handle,
                                       const char* host_fun, char* device_fun,
                                       const char* device_name,
                                       int thread_limit, void* tid, void* bid,
                                       void* b_dim, void* g_dim, int* w_size) {
  ::stream_executor::cuda::GetKernelRegistry().RegisterCudaRuntimeKernel(
      fat_cubin_handle, reinterpret_cast<const void*>(host_fun),
      device_name != nullptr ? device_name : "");

  __cudaRegisterFunction(fat_cubin_handle, host_fun, device_fun, device_name,
                         thread_limit, tid, bid, b_dim, g_dim, w_size);
}

// Entry points targeted by `objcopy --redefine-sym` when
// `embeddable_cuda_library` is configured with `register_with_cudart = False`.
void** __xla_isolated_cudaRegisterFatBinary(void* fat_cubin) {
  void** handle = reinterpret_cast<void**>(fat_cubin);
  ::stream_executor::cuda::GetKernelRegistry().RegisterFatBinary(handle,
                                                                 fat_cubin);
  return handle;
}

void __xla_isolated_cudaRegisterFunction(
    void** fat_cubin_handle, const char* host_fun, char* /*device_fun*/,
    const char* device_name, int /*thread_limit*/, void* /*tid*/, void* /*bid*/,
    void* /*b_dim*/, void* /*g_dim*/, int* /*w_size*/) {
  ::stream_executor::cuda::GetKernelRegistry().RegisterCudaRuntimeKernel(
      fat_cubin_handle, reinterpret_cast<const void*>(host_fun),
      device_name != nullptr ? device_name : "");
}

void __xla_isolated_cudaRegisterFatBinaryEnd(void** /*fat_cubin_handle*/) {}

void __xla_isolated_cudaUnregisterFatBinary(void** /*fat_cubin_handle*/) {}

void __xla_isolated_cudaRegisterVar(void** /*fat_cubin_handle*/,
                                    char* /*host_var*/,
                                    char* /*device_address*/,
                                    const char* /*device_name*/, int /*ext*/,
                                    size_t /*size*/, int /*constant*/,
                                    int /*global*/) {}

void __xla_isolated_cudaRegisterManagedVar(void** /*fat_cubin_handle*/,
                                           void** /*host_var_ptr_address*/,
                                           char* /*device_address*/,
                                           const char* /*device_name*/,
                                           int /*ext*/, size_t /*size*/,
                                           int /*constant*/, int /*global*/) {}

char __xla_isolated_cudaInitModule(void** /*fat_cubin_handle*/) { return 0; }

}  // extern "C"
