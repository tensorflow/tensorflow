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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_KERNEL_TEST_KERNELS_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_KERNEL_TEST_KERNELS_H_

#include "xla/stream_executor/kernel_spec.h"

namespace stream_executor::gpu {

// Returns a loader spec for a kernel that repeatedly reads a 128 KB buffer
// while using dynamic shared memory. When `prefer_shared_variant` is true,
// returns a separate kernel copy so callers can set
// CU_FUNC_CACHE_PREFER_SHARED on it without affecting the default variant.
KernelLoaderSpec GetL1ReuseSmallSmemKernelSpec(bool prefer_shared_variant);

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_KERNEL_TEST_KERNELS_H_
