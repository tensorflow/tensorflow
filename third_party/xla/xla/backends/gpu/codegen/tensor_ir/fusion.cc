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

#include "xla/backends/gpu/codegen/tensor_ir/fusion.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/codegen/tensor_ir/fusion_compiler.h"
#include "xla/backends/gpu/codegen/tensor_ir/support.h"
#include "xla/backends/gpu/codegen/tensor_ir/tensor_ir_kernel.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"

namespace xla::gpu {

AsyncThunkSequence TensorIrFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  // Verify the fusion is supported.
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                   fusion.backend_config<GpuBackendConfig>());
  const FusionBackendConfig& backend_config =
      gpu_backend_config.fusion_backend_config();
  if (backend_config.kind() != kTensorIrFusionKind) {
    return absl::InternalError(absl::StrCat(
        "TensorIrFusion: unsupported fusion kind: ", backend_config.kind()));
  }
  if (!backend_config.has_tensor_ir_fusion_config()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "TensorIrFusion: missing tensor_ir_fusion_config for fusion: ",
        fusion.ToString()));
  }
  const TensorIrFusionConfig& tensor_ir_config =
      backend_config.tensor_ir_fusion_config();

  if (auto decision = tensor_ir::IsSupportedComputeCapability(
          thunk_emitter_context.gpu_device_info().gpu_compute_capability());
      !decision.IsAllowed()) {
    return absl::InvalidArgumentError(
        absl::StrCat("TensorIrFusion: ", decision.Explain()));
  }

  const HloComputation* computation = fusion.fused_instructions_computation();
  if (auto decision = tensor_ir::IsSupportedFusionComputation(*computation);
      !decision.IsAllowed()) {
    return absl::InvalidArgumentError(
        absl::StrCat("TensorIrFusion: ", decision.Explain()));
  }

  ABSL_ASSIGN_OR_RETURN(emitters::KernelArguments kernel_arguments,
                   emitters::KernelArguments::Create(
                       thunk_emitter_context.buffer_assignment(),
                       GetDefaultBufferAlignment(), &fusion));

  // Kernels are shared between identical fusions; the tiling is part of the
  // key because the same computation can be compiled with different tilings.
  std::string discriminator = absl::StrCat(
      "TensorIrFusion:", absl::StrJoin(tensor_ir_config.tile_size(), ","), ":",
      tensor_ir_config.reduction_tile_size());
  auto [future_entry, cached] =
      thunk_emitter_context.kernel_cache().GetWithStatus(
          computation, kernel_arguments, discriminator,
          [&]() -> xla::Future<KernelReuseCache::Entry> {
            BorrowedMlirContext borrowed_context =
                thunk_emitter_context.BorrowMlirContext();
            ABSL_ASSIGN_OR_RETURN(TensorIrKernel kernel,
                             CompileTensorIrFusion(
                                 **borrowed_context,
                                 thunk_emitter_context.gpu_compute_capability(),
                                 fusion, tensor_ir_config, kernel_arguments));
            return KernelReuseCache::Entry{
                std::move(kernel.name), kernel.launch_dimensions,
                /*shmem_bytes=*/0,
                std::make_shared<const std::vector<uint8_t>>(
                    std::move(kernel.binary))};
          });
  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  return future_entry.Map(
      [fusion_name = std::string(fusion.name()),
       thunk_info = std::move(thunk_info), cached = cached,
       devices_in_process =
           thunk_emitter_context.gpu_topology().num_devices_per_process()](
          KernelReuseCache::Kernel entry) mutable
          -> absl::StatusOr<ThunkSequence> {
        if (cached) {
          VLOG(3) << "Reuse: " << fusion_name << " -> " << entry.spec.name();
        }
        ABSL_ASSIGN_OR_RETURN(
            CustomKernel custom_kernel,
            kernel::CreateSharedCubinCustomKernel(entry.spec, entry.binary));
        return ThunkSequence::Of<CustomKernelThunk>(
            thunk_info, std::move(custom_kernel), entry.spec.kernel_arguments(),
            devices_in_process);
      });
}

}  // namespace xla::gpu
