/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/backends/gpu/codegen/cudnn.h"

#include <optional>

#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/runtime/cudnn_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/target_config/cudnn_device_props_json.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {

AsyncThunkSequence CuDnnFusion::Emit(ThunkEmitterContext& thunk_emitter_context,
                                     const HloFusionInstruction& fusion) const {
  VLOG(3) << fusion.ToString();

  ABSL_ASSIGN_OR_RETURN(auto kernel_arguments,
                   emitters::KernelArguments::Create(
                       thunk_emitter_context.buffer_assignment(),
                       GetDefaultBufferAlignment(), &fusion));
  return ThunkSequence::Of<CuDnnThunk>(
      emitters::GetComputationFingerprint(
          fusion.fused_instructions_computation(), {}),
      Thunk::ThunkInfo::WithProfileAnnotation(
          &fusion, thunk_emitter_context.GetNextThunkId()),
      kernel_arguments.GetArgumentShapedSlices(),
      kernel_arguments.GetArgumentOutputFlags(),
      /*should_memzero=*/false, /*sdpa_dropout_seed=*/std::nullopt,
      GetCudnnGraphTargetDevice(thunk_emitter_context.gpu_device_info()));
}

}  // namespace gpu
}  // namespace xla
