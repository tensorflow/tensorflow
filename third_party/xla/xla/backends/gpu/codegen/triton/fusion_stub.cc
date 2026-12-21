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

#include <optional>
#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/triton/fusion.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"

namespace xla::gpu {

AsyncThunkSequence TritonFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::StatusOr<std::optional<TritonFusion::LaunchConfig>>
TritonFusion::GetLaunchConfig(
    const HloFusionAnalysis* analysis,
    std::optional<se::ThreadDim> thread_dims_override) {
  return std::nullopt;
}

xla::Future<TritonWrapperResult> TritonFusion::GenerateTritonKernelAndWrapper(
    const HloFusionInstruction& fusion, absl::string_view impl_fn_name,
    const se::DeviceDescription& device_info, const llvm::Triple& target_triple,
    const std::string& data_layout, BorrowedMlirContext borrowed_context,
    KernelCompiler* compiler) const {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

xla::Future<KernelReuseCache::Kernel> TritonFusion::EmitKernel(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion,
    const CollectiveLaunchInfo* absl_nullable collective_info) const {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

}  // namespace xla::gpu
