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
#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSION_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSION_H_

#include <memory>
#include <optional>

#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"

namespace xla::gpu {

class CollectiveLaunchInfo;

class TritonFusion : public FusionInterface {
 public:
  struct LaunchConfig {
    LaunchDimensions launch_dimensions;
    xla::xtile::BlockLevelParameters block_level_parameters;
  };

  explicit TritonFusion(const HloFusionAnalysis& analysis)
      : analysis_(analysis) {}

  AsyncThunkSequence Emit(ThunkEmitterContext& thunk_emitter_context,
                          const HloFusionInstruction& fusion) const final;

  using EmitThunk = absl::AnyInvocable<absl::StatusOr<ThunkSequence>(
      KernelReuseCache::Kernel)>;

  // Returns the launch config for Triton fusions that have a block level fusion
  // config, or `std::nullopt` when `block_level_fusion_config` is missing
  // (e.g., MatMul fusions, which are not supported yet). Returns an error
  // status if tiling or scheduling fails.
  //
  // If `thread_dims_override` is provided, it is used instead of the thread
  // dimensions calculated in the function.
  // Ideally, we should pass the values extracted from the Triton module after
  // compilation, but there are use-cases where we want to call the function
  // without compiling, e.g. during cost modelling. In that case, the function
  // calculates the values.
  static absl::StatusOr<std::optional<LaunchConfig>> GetLaunchConfig(
      const HloFusionAnalysis* analysis,
      std::optional<se::ThreadDim> thread_dims_override = std::nullopt);

  // Generates a Triton kernel for the given fusion into the provided LLVM
  // module, and returns the `TritonWrapperResult` corresponding to the
  // generated kernel.
  xla::Future<TritonWrapperResult> GenerateTritonKernelAndWrapper(
      const HloFusionInstruction& fusion, absl::string_view impl_fn_name,
      const se::DeviceDescription& device_info,
      const llvm::Triple& target_triple, const std::string& data_layout,
      BorrowedMlirContext borrowed_context, KernelCompiler* compiler) const;

 private:
  // Compiles (or fetches from cache) the Triton kernel for `fusion`. If
  // `collective_info` is non-null, builds collective kernel arguments from it;
  // otherwise builds standard kernel arguments.
  xla::Future<KernelReuseCache::Kernel> EmitKernel(
      ThunkEmitterContext& thunk_emitter_context,
      const HloFusionInstruction& fusion,
      const CollectiveLaunchInfo* absl_nullable collective_info) const;

  const HloFusionAnalysis& analysis_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSION_H_
