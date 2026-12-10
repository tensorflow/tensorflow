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

#include "xla/service/gpu/cudnn_support_utils.h"

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

absl::StatusOr<stream_executor::dnn::DnnSupport* absl_nullable>
ResolveCudnnSupport(const DebugOptions& debug_options,
                    stream_executor::StreamExecutor* absl_nullable stream_exec,
                    stream_executor::SemanticVersion dnn_version) {
  const DebugOptions::CudnnDevicelessCompilationMode mode =
      debug_options.xla_gpu_cudnn_deviceless_compilation_mode();
  const bool use_deviceless =
      mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_ALWAYS ||
      (mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_AUTO &&
       stream_exec == nullptr);
  if (use_deviceless) {
    // TODO(b/568668570): Guard with cuDNN version 9.23.
    if (dnn_version < stream_executor::SemanticVersion(9, 8, 0)) {
      return absl::FailedPreconditionError(
          "Deviceless cuDNN compilation requires cuDNN >= 9.8");
    }
    return nullptr;
  }
  if (stream_exec == nullptr) {
    return absl::InvalidArgumentError(
        "StreamExecutor is null and deviceless cuDNN compilation is not "
        "enabled");
  }
  stream_executor::dnn::DnnSupport* dnn_support = stream_exec->AsDnn();
  if (dnn_support == nullptr) {
    return absl::FailedPreconditionError("DnnSupport is null");
  }
  return dnn_support;
}

}  // namespace gpu
}  // namespace xla
