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

#ifndef XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_THUNK_EMITTER_H_
#define XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_THUNK_EMITTER_H_

#include "absl/status/statusor.h"
#include "xla/backends/gpu/libraries/native_custom_call_thunks/native_custom_call_emitter_context.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/hlo/ir/hlo_instructions.h"

namespace xla::gpu {

// Native custom-call handler lowering `xla.gpu.ext.cub_sort_keys` and
// `xla.gpu.ext.cub_sort_pairs` directly into embedded-CUBIN
// CustomKernelThunks.
absl::StatusOr<ThunkSequence> EmitCudaCubSortNativeCustomCall(
    const HloCustomCallInstruction& instr,
    const NativeCustomCallEmitterContext& ctx);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_THUNK_EMITTER_H_
