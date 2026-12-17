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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_VERSION_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_VERSION_H_

#include "absl/strings/string_view.h"

namespace xla::gpu {

// Returns the Triton compiler version string, or an empty string when XLA is
// built without Triton support.
absl::string_view GetTritonVersion();

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_VERSION_H_
