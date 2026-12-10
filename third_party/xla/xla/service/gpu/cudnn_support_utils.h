/* Copyright 2021 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_GPU_CUDNN_SUPPORT_UTILS_H_
#define XLA_SERVICE_GPU_CUDNN_SUPPORT_UTILS_H_

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// Resolves the DnnSupport pointer to use for cuDNN graph compilation.
//
// When compiling with a device, returns `stream_exec->AsDnn()`.
//
// When compiling devicelessly, returns `nullptr` (which is a valid input to
// cuDNN functions when deviceless compilation is enabled)
//
// Returns an error if there's no device, and deviceless cuDNN compilation is
// not supported.
absl::StatusOr<stream_executor::dnn::DnnSupport* absl_nullable>
ResolveCudnnSupport(const DebugOptions& debug_options,
                    stream_executor::StreamExecutor* absl_nullable stream_exec,
                    stream_executor::SemanticVersion dnn_version);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_SERVICE_GPU_CUDNN_SUPPORT_UTILS_H_
