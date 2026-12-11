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

#include <cstddef>

#include "absl/base/no_destructor.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/stream_executor/cuda/cudart_kernel_registry_internal.h"

namespace stream_executor::cuda {
namespace {

internal::KernelRegistry& GetKernelRegistry() {
  static absl::NoDestructor<internal::KernelRegistry> registry;
  return *registry;
}

}  // namespace

absl::StatusOr<CudaRuntimeKernel> FindCudaRuntimeKernel(const void* host_fun) {
  ABSL_ASSIGN_OR_RETURN(internal::FatbinAndName fatbin_and_name,
                   GetKernelRegistry().FindFatbinAndName(host_fun));
  return CudaRuntimeKernel{fatbin_and_name.fatbin, fatbin_and_name.name};
}

absl::StatusOr<CudaRuntimeKernel> FindCudaRuntimeKernel(
    const void* host_fun, const CudaComputeCapability& compute_capability) {
  ABSL_ASSIGN_OR_RETURN(
      internal::ResolvedKernel kernel,
      GetKernelRegistry().FindCudaRuntimeKernel(host_fun, compute_capability));
  return CudaRuntimeKernel{kernel.cubin, kernel.name};
}

absl::StatusOr<CudaKernelFuncAttributes> FindCudaRuntimeKernelFuncAttributes(
    const void* host_fun, const CudaComputeCapability& compute_capability) {
  ABSL_ASSIGN_OR_RETURN(CudaRuntimeKernel kernel,
                   FindCudaRuntimeKernel(host_fun, compute_capability));
  return ParseFuncAttributesFromCubin(kernel.cubin, kernel.name,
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
