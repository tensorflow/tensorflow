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

#ifndef TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_ROCM_FACTORY_H_
#define TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_ROCM_FACTORY_H_

#include <array>
#include <memory>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/core/autotuner/block_level_emitter.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/fission_backend.h"
#include "xla/backends/gpu/core/autotuner/hipblaslt.h"
#include "xla/backends/gpu/core/autotuner/miopen.h"
#include "xla/backends/gpu/core/autotuner/native_emitter.h"
#include "xla/backends/gpu/core/autotuner/triton.h"
#include "xla/backends/gpu/hlo/transforms/dot_algorithm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/scaled_dot_rewriter.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/service/compiler.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::mlir::MLIRContext;
using DType = GemmRewriterOptions::DType;

constexpr std::array kAllDTypes = {DType::kFp8Only, DType::kNonFp8Only};

std::unique_ptr<HloPassPipeline> GetGemmRewriterPipeline(
    const stream_executor::DeviceDescription& device_description,
    absl::Span<const DType> dtypes) {
  auto pipeline =
      std::make_unique<HloPassPipeline>("hipblaslt_rewriter_pipeline");
  pipeline->AddPass(std::make_unique<ScaledDotRewriter>());
  pipeline->AddPass(std::make_unique<GemmRewriter>(
      device_description.gpu_compute_capability(),
      device_description.runtime_version(),
      GemmRewriterOptions{DType::kFp8Only}));
  pipeline->AddPass(std::make_unique<DotAlgorithmRewriter>(
      device_description.gpu_compute_capability()));
  pipeline->AddPass(std::make_unique<GemmRewriter>(
      device_description.gpu_compute_capability(),
      device_description.runtime_version(),
      GemmRewriterOptions{DType::kNonFp8Only}));
  return pipeline;
}

}  // namespace

std::vector<std::unique_ptr<CodegenBackend>> GetCodegenBackendsForROCm(
    stream_executor::StreamExecutor* stream_executor,
    stream_executor::DeviceAddressAllocator* device_allocator,
    const DebugOptions* debug_options, Compiler* compiler,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    MLIRContext* mlir_context, HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    absl::Span<const autotuner::Backend> backend_allowlist,
    tsl::thread::ThreadPool* thread_pool, MlirContextPool* mlir_context_pool,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  if (IsTritonEnabledInBuild()) {
    backends.push_back(std::make_unique<TritonBackend>(
        debug_options, compiler, target_config, alias_info, mlir_context_pool,
        symbolic_expr_context_pool));
  }
  backends.push_back(
      std::make_unique<MIOpenBackend>(stream_executor, debug_options, compiler,
                                      target_config, device_allocator));
  backends.push_back(std::make_unique<HipblasLtBackend>(
      stream_executor, debug_options, compiler, target_config));
  backends.push_back(std::make_unique<FissionBackend>(
      debug_options, compiler, target_config,
      std::make_unique<HipblasLtBackend>(stream_executor, debug_options,
                                         compiler, target_config),
      GetGemmRewriterPipeline(target_config->device_description,
                              absl::Span<const DType>(kAllDTypes)),
      alias_info, symbolic_expr_context_pool));
  backends.push_back(std::make_unique<NativeEmitterBackend>(
      debug_options, compiler, target_config));
  if (IsTritonEnabledInBuild()) {
    backends.push_back(std::make_unique<BlockLevelEmitterBackend>(
        debug_options, compiler, shape_size_fn, target_config,
        symbolic_expr_context_pool, thread_pool));
  }

  if (!backend_allowlist.empty()) {
    std::erase_if(backends,
                  [&](const std::unique_ptr<CodegenBackend>& backend) {
                    return !absl::c_any_of(
                        backend_allowlist, [&](autotuner::Backend backend_id) {
                          return backend->backend() == backend_id;
                        });
                  });
  }
  return backends;
}

STREAM_EXECUTOR_REGISTER_OBJECT_STATICALLY(GetCodegenBackendsROCmRegistration,
                                           GetCodegenBackends,
                                           se::rocm::kROCmPlatformId,
                                           GetCodegenBackendsForROCm);

}  // namespace gpu
}  // namespace xla

#endif  // TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_ROCM_FACTORY_H_
