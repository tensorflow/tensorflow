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

#include <cstddef>
#include <cstdint>

#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/gpu/gpu_test_kernel_traits.h"
#include "xla/stream_executor/gpu/gpu_test_kernels_lib.cu.h"
#include "xla/stream_executor/kernel_args_packing_spec.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"

namespace stream_executor::gpu {
// Test kernels are compiled for every target in TF_ROCM_AMDGPU_TARGETS, but
// clang has the workgroup cluster builtins only for targets with clusters.
extern "C" {

__global__ void ClusterIdKernel(uint32_t* out) {
#if __has_builtin(__builtin_amdgcn_cluster_id_x)
  if (threadIdx.x == 0) {
    out[3 * blockIdx.x] = __builtin_amdgcn_cluster_id_x();
    out[3 * blockIdx.x + 1] = __builtin_amdgcn_cluster_workgroup_id_x();
    out[3 * blockIdx.x + 2] = blockIdx.x;
  }
#else
  __builtin_trap();
#endif
}

__global__ void ClusterBarrierKernel(uint32_t* data, uint32_t* out) {
#if __has_builtin(__builtin_amdgcn_cluster_id_x)
  uint32_t index = __builtin_amdgcn_cluster_id_x() * blockDim.x + threadIdx.x;
  if (__builtin_amdgcn_cluster_workgroup_id_x() == 0) {
    // Delay the writes so that a missing barrier shows up as zeros in `out`.
    for (int i = 0; i < 64; ++i) {
      __builtin_amdgcn_s_sleep(127);
    }
    data[index] = index + 1;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "cluster");
  __builtin_amdgcn_s_cluster_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "cluster");
  out[blockIdx.x * blockDim.x + threadIdx.x] = data[index];
#else
  __builtin_trap();
#endif
}
}
}  // namespace stream_executor::gpu

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    AddI32KernelRocm, stream_executor::gpu::internal::AddI32Kernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::AddI32),

          "AddI32", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    IncrementBy5I32KernelWithCustomArgsPackingRocm,
    stream_executor::gpu::internal::IncrementBy5I32KernelWithCustomArgsPacking,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      // This kernels is implemented in terms of the generic `IncI32` kernel
      // which accepts a constant scalar argument and an addressable pointer
      // argument. We use a custom args packing spec to pass a constant scalar
      // value of 5 to the kernel.
      stream_executor::KernelArgsPackingSpec spec;
      spec.AddConstantArgument<int32_t>(5);
      spec.AddAddressArgument(/*argument_index=*/0);
      spec.AddAddressArgument(/*argument_index=*/1);

      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::IncI32), "IncI32",
          /*arity=*/3, spec);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    MulI32KernelRocm, stream_executor::gpu::internal::MulI32Kernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::MulI32),

          "MulI32", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    IncAndCmpKernelRocm, stream_executor::gpu::internal::IncAndCmpKernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::IncAndCmp),

          "IncAndCmp", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    AddI32Ptrs3KernelRocm, stream_executor::gpu::internal::AddI32Ptrs3Kernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::AddI32Ptrs3),
          "AddI32Ptrs3", arity,
          [&](const stream_executor::Kernel& kernel,
              const stream_executor::KernelArgs& args) {
            auto bufs =
                stream_executor::Cast<
                    stream_executor::KernelArgsDeviceAddressArray>(&args)
                    ->device_addr_args();
            auto cast = [](auto m) {
              return reinterpret_cast<int32_t*>(m.opaque());
            };
            return stream_executor::PackKernelArgs(
                /*shmem_bytes=*/0, stream_executor::gpu::Ptrs3<int32_t>{
                                       cast(bufs[0]),
                                       cast(bufs[1]),
                                       cast(bufs[2]),
                                   });
          });
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    CopyKernelRocm, stream_executor::gpu::internal::CopyKernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::CopyKernel),

          "CopyKernel", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    DynShmemKernelRocm, stream_executor::gpu::internal::DynShmemKernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::DynShmemKernel),
          "DynShmemKernel", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    ClusterIdKernelRocm, stream_executor::gpu::internal::ClusterIdKernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::ClusterIdKernel),
          "ClusterIdKernel", arity);
    }));

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    ClusterBarrierKernelRocm,
    stream_executor::gpu::internal::ClusterBarrierKernel,
    stream_executor::rocm::kROCmPlatformId, ([](size_t arity) {
      return stream_executor::KernelLoaderSpec::CreateInProcessSymbolSpec(
          absl::bit_cast<void*>(&stream_executor::gpu::ClusterBarrierKernel),
          "ClusterBarrierKernel", arity);
    }));
