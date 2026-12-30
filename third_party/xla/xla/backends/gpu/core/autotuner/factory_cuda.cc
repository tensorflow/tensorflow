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

#ifndef TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_CUDA_FACTORY_H_
#define TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_CUDA_FACTORY_H_

#include <memory>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/core/autotuner/block_level_emitter.h"
#include "xla/backends/gpu/core/autotuner/cublaslt.h"
#include "xla/backends/gpu/core/autotuner/cudnn.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/fission_backend.h"
#include "xla/backends/gpu/core/autotuner/native_emitter.h"
#include "xla/backends/gpu/core/autotuner/tensor_ir.h"
#include "xla/backends/gpu/core/autotuner/triton.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/cublas_pad_for_gemms.h"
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
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::mlir::MLIRContext;

std::unique_ptr<HloPassPipeline> GetCublasLtRewriterPipeline(
    const stream_executor::DeviceDescription& device_description) {
  auto pipeline =
      std::make_unique<HloPassPipeline>("cublaslt_rewriter_pipeline");
  pipeline->AddPass(std::make_unique<ScaledDotRewriter>());
  pipeline->AddPass(std::make_unique<GemmRewriter>(
      device_description.gpu_compute_capability(),
      device_description.runtime_version(),
      GemmRewriterOptions{GemmRewriterOptions::DType::kFp8Only}));
  pipeline->AddPass(std::make_unique<DotAlgorithmRewriter>(
      device_description.gpu_compute_capability()));
  pipeline->AddPass(std::make_unique<CublasPadForGemms>(
      device_description.gpu_compute_capability()));
  pipeline->AddPass(std::make_unique<GemmRewriter>(
      device_description.gpu_compute_capability(),
      device_description.runtime_version(),
      GemmRewriterOptions{GemmRewriterOptions::DType::kNonFp8Only}));
  return pipeline;
}

std::unique_ptr<HloPassPipeline> GetCudnnScaledDotRewriterPipeline() {
  auto pipeline =
      std::make_unique<HloPassPipeline>("cudnn_scaled_dot_rewriter_pipeline");
  pipeline->AddPass(std::make_unique<CudnnScaledDotRewriter>());
  return pipeline;
}

}  // namespace

std::vector<std::unique_ptr<CodegenBackend>> GetCodegenBackendsForCuda(
    stream_executor::StreamExecutor* stream_executor,
    stream_executor::DeviceAddressAllocator* device_allocator,
    const DebugOptions* debug_options, Compiler* compiler,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    MLIRContext* mlir_context, HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    absl::Span<const autotuner::Backend> backend_allowlist,
    tsl::thread::ThreadPool* thread_pool, MlirContextPool* mlir_context_pool,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  // Selecting the "first' config in the autotuner is backend order dependent.
  // To make all tests pass we need to keep the CuDnn backend first and the
  // Triton backend second.
  std::vector<std::unique_ptr<CodegenBackend>> backends;
  backends.push_back(std::make_unique<CudnnBackend>(
      stream_executor, debug_options, compiler, target_config));
  if (IsTritonEnabledInBuild()) {
    backends.push_back(std::make_unique<TritonBackend>(
        debug_options, compiler, target_config, alias_info, mlir_context_pool,
        symbolic_expr_context_pool));
  }
  // cuDNN fusions only compile with a stream executor, unless deviceless
  // compilation is enabled.
  backends.push_back(std::make_unique<FissionBackend>(
      debug_options, compiler, target_config,
      std::make_unique<CudnnBackend>(stream_executor, debug_options, compiler,
                                     target_config),
      GetCudnnScaledDotRewriterPipeline(), alias_info,
      symbolic_expr_context_pool, stream_executor));
  backends.push_back(std::make_unique<CublasLtBackend>(
      stream_executor, debug_options, compiler, target_config, mlir_context));
  backends.push_back(std::make_unique<FissionBackend>(
      debug_options, compiler, target_config,
      std::make_unique<CublasLtBackend>(stream_executor, debug_options,
                                        compiler, target_config, mlir_context),
      GetCublasLtRewriterPipeline(target_config->device_description),
      alias_info, symbolic_expr_context_pool));
  backends.push_back(std::make_unique<NativeEmitterBackend>(
      debug_options, compiler, target_config));
  if (IsTritonEnabledInBuild()) {
    backends.push_back(std::make_unique<BlockLevelEmitterBackend>(
        debug_options, compiler, shape_size_fn, target_config,
        symbolic_expr_context_pool, thread_pool));
  }
  backends.push_back(std::make_unique<TensorIrBackend>(debug_options, compiler,
                                                       target_config));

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

STREAM_EXECUTOR_REGISTER_OBJECT_STATICALLY(GetCodegenBackendsCudaRegistration,
                                           GetCodegenBackends,
                                           se::cuda::kCudaPlatformId,
                                           GetCodegenBackendsForCuda);

}  // namespace gpu
}  // namespace xla

#endif  // TENSORFLOW_COMPILER_XLA_BACKENDS_GPU_AUTOTUNER_CUDA_FACTORY_H_
