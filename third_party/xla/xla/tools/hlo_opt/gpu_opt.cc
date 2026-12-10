/* Copyright 2023 The OpenXLA Authors.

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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Linker/Linker.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/nvptx_alias_info.h"
#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_optimizer.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_custom_call_converter.h"
#include "xla/backends/gpu/hlo/transforms/dot_algorithm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"
#include "xla/backends/gpu/hlo/transforms/dot_dimension_sorter.h"
#include "xla/backends/gpu/hlo/transforms/dot_normalizer.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion.h"
#include "xla/backends/gpu/hlo/transforms/gemm_broadcast_folding_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/reduce_scatter_creator.h"
#include "xla/backends/gpu/hlo/transforms/reduction_degenerate_dim_remover.h"
#include "xla/backends/gpu/hlo/transforms/reduction_dimension_grouper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_layout_normalizer.h"
#include "xla/backends/gpu/hlo/transforms/sanitize_constant_names.h"
#include "xla/backends/gpu/hlo/transforms/topk_specializer.h"
#include "xla/backends/gpu/hlo/transforms/topk_splitter.h"
#include "xla/backends/gpu/hlo/transforms/windowed_einsum_handler.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/tools/hlo_opt/opt_lib.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/host_offloader.h"
#include "xla/hlo/transforms/simplifiers/gemv_rewriter.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/layout.h"
#include "xla/service/buffer_value.h"
#include "xla/service/compiler.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/llvm_compiler.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/spmd/schedule_aware_collective_ops_cse.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform/initialize.h"
#include "xla/tools/hlo_opt/compiled_opt_lib.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {
std::string GetAlphaSmallestFunctionName(const llvm::Module& module) {
  std::string name;
  for (const llvm::Function& func : module.functions()) {
    if (!func.isDeclaration() &&
        func.getLinkage() == llvm::GlobalValue::LinkageTypes::ExternalLinkage) {
      if (name.empty() || name > func.getName().str()) {
        name = func.getName().str();
      }
    }
  }
  return name;
}

void LinkLlvmModulesInPlace(
    std::vector<std::unique_ptr<llvm::Module>>& llvm_modules) {
  CHECK(!llvm_modules.empty());

  llvm::Linker linker(*llvm_modules[0]);
  for (size_t i = 1; i < llvm_modules.size(); ++i) {
    CHECK(!linker.linkInModule(std::move(llvm_modules[i]),
                               llvm::Linker::Flags::OverrideFromSrc));
  }
  llvm_modules.resize(1);
}

class GpuOptProvider : public CompiledOptProvider {
 public:
  GpuOptProvider() : CompiledOptProvider() {}

  absl::StatusOr<std::optional<std::string>> GenerateStage(
      std::unique_ptr<HloModule> module, absl::string_view s) override {
    if (s == "llvm-before-optimizations") {
      ABSL_ASSIGN_OR_RETURN(std::string llvm_ir,
                       LlvmIrFor(std::move(module), false));
      return llvm_ir;
    }
    if (s == "llvm" || s == "llvm-after-optimizations") {
      ABSL_ASSIGN_OR_RETURN(std::string llvm_ir, LlvmIrFor(std::move(module), true));
      return llvm_ir;
    }
    if (s == "ptx") {
      ABSL_ASSIGN_OR_RETURN(std::string ptx, PtxFor(std::move(module)));
      return ptx;
    }
    if (s == "buffer-assignment") {
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> executable,
                       GetExecutable(std::move(module)));
      auto gpu_executable = static_cast<gpu::GpuExecutable*>(executable.get());
      return gpu_executable->buffer_allocations_debug_summary();
    }
    {
      // Delegate to base class.
      ABSL_ASSIGN_OR_RETURN(
          std::optional<std::string> out,
          CompiledOptProvider::GenerateStage(std::move(module), s));
      return out;
    }
  }

  std::string GetPlatformName() override { return "gpu"; }

  std::set<std::string> SupportedStages() override {
    std::set<std::string> supported = CompiledOptProvider::SupportedStages();
    supported.insert({"ptx", "llvm", "buffer-assignment",
                      "llvm-before-optimizations", "llvm-after-optimizations"});
    return supported;
  }

  std::string GetRegisteredPassNames() override {
    return GetRegisteredPassNamesHelper(pass_registry_);
  }

  //////////////////////////////////////////////////////////////////////////////
  // Registration of GPU-specific HLO Passes                                  //
  //////////////////////////////////////////////////////////////////////////////
  void RegisterProviderPasses(HloModule& module) override {
    absl::StatusOr<GpuTopology> gpu_topology = GetGpuTopology(&module);
    auto device_description = GetDeviceDescription(&module, gpu_topology);
    auto debug_config = module.config().debug_options();
    se::GpuComputeCapability gpu_compute_capability;
    se::DeviceDescription device_description_or_default;
    if (device_description.ok()) {
      device_description_or_default = *device_description;
      gpu_compute_capability = device_description->gpu_compute_capability();
      if (gpu_compute_capability.IsCuda()) {
        alias_info_ =
            std::make_unique<gpu::NVPTXAliasInfo>(*device_description);
      } else {
        alias_info_ = std::make_unique<gpu::GpuAliasInfo>(*device_description);
      }
    } else {
      LOG(WARNING)
          << "No compute capability specified, defaulting to Hopper. Use "
             "--xla_gpu_target_config_filename= or "
             "--xla_gpu_topology_filename= to specify a target config.";
      device_description_or_default =
          gpu::TestGpuDeviceInfo::H100SXMDeviceInfo();
      gpu_compute_capability = stream_executor::CudaComputeCapability::Hopper();
    }
    static BufferValue::SizeFunction* const kSizeFunction =
        new BufferValue::SizeFunction([](const BufferValue& buffer) {
          const Shape& shape = buffer.shape();
          if (shape.has_layout() &&
              shape.layout().memory_space() == Layout::kHostMemorySpace) {
            return static_cast<int64_t>(0);
          }
          return ShapeUtil::ByteSizeOf(shape, sizeof(void*));
        });
    // go/keep-sorted start
    RegisterPass<CopyInsertion>(alias_info_.get());
    RegisterPass<GemvRewriter>();
    RegisterPass<HloMemoryScheduler>(alias_info_.get(), kSizeFunction);
    RegisterPass<HostOffloader>(alias_info_.get());
    RegisterPass<gpu::AllGatherOptimizer>();
    RegisterPass<gpu::CuDnnCustomCallConverter>();
    RegisterPass<gpu::DotAlgorithmRewriter>(gpu_compute_capability);
    RegisterPass<gpu::DotBf16Demotion>(gpu_compute_capability);
    RegisterPass<gpu::DotDimensionSorter>();
    RegisterPass<gpu::DotNormalizer>();
    RegisterPass<gpu::DotOperandConverter>(gpu_compute_capability);
    RegisterPass<gpu::GemmBroadcastFoldingRewriter>();
    RegisterPass<gpu::GemmFusion>(device_description_or_default);
    RegisterPass<gpu::ReduceScatterCreator>();
    RegisterPass<gpu::ReductionDegenerateDimRemover>();
    RegisterPass<gpu::ReductionDimensionGrouper>();
    RegisterPass<gpu::ReductionLayoutNormalizer>();
    RegisterPass<gpu::SanitizeConstantNames>();
    RegisterPass<gpu::TopKSplitter>();
    RegisterPass<gpu::TopkSpecializer>(device_description_or_default);
    RegisterPass<gpu::WindowedEinsumHandler>();
    // go/keep-sorted end
    if (debug_config.xla_gpu_experimental_collective_cse_distance_threshold() >
        0) {
      RegisterPass<ScheduleAwareCollectiveOpsCSE>(
          debug_config.xla_gpu_experimental_collective_cse_distance_threshold(),
          false);
    }
  }

 private:
  absl::StatusOr<GpuTopology> GetGpuTopology(const HloModule* module) {
    const std::string& topology_file =
        module->config().debug_options().xla_gpu_topology_filename();
    if (topology_file.empty()) {
      return absl::NotFoundError("No GPU topology file specified.");
    }
    return ParseGpuTopology(topology_file);
  }

  absl::StatusOr<se::DeviceDescription> GetDeviceDescription(
      const HloModule* module,
      const absl::StatusOr<GpuTopology>& gpu_topology) {
    const std::string& target_config_file =
        module->config().debug_options().xla_gpu_target_config_filename();
    if (!target_config_file.empty()) {
      ABSL_ASSIGN_OR_RETURN(gpu::GpuTargetConfig target_config,
                       gpu::GetTargetConfigFromFile(target_config_file));
      return target_config.device_description;
    }
    if (gpu_topology.ok() && gpu_topology->has_gpu_target_config()) {
      return gpu_topology->gpu_target_config().device_description;
    }
    return absl::NotFoundError(
        "Neither --xla_gpu_target_config_filename nor "
        "--xla_gpu_topology_filename specified a device description.");
  }

  absl::StatusOr<std::string> LlvmIrFor(std::unique_ptr<HloModule> input_module,
                                        bool optimized) {
    Compiler::CompileOptions opts;
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized_module,
                     GetOptimizedHlo(std::move(input_module)));
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * executor, GetExecutor());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Compiler> compiler, GetCompiler());

    LLVMCompiler* llvm_compiler =
        absl::down_cast<LLVMCompiler*>(compiler.get());

    llvm::LLVMContext context;
    std::vector<std::unique_ptr<llvm::Module>> modules;
    absl::Status clone_status;
    auto clone_into_context = [&](const llvm::Module& module) {
      absl::StatusOr<std::unique_ptr<llvm::Module>> clone =
          llvm_ir::CloneModuleToContext(module, context,
                                        module.getModuleIdentifier());
      if (!clone.ok()) {
        clone_status.Update(clone.status());
        return;
      }
      modules.push_back(*std::move(clone));
    };
    if (optimized) {
      llvm_compiler->SetPostOptimizationHook(clone_into_context);
    } else {
      llvm_compiler->SetPreOptimizationHook(clone_into_context);
    }

    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler->RunBackend(std::move(optimized_module), executor, opts));
    ABSL_RETURN_IF_ERROR(clone_status);

    std::sort(modules.begin(), modules.end(),
              [](const std::unique_ptr<llvm::Module>& m1,
                 const std::unique_ptr<llvm::Module>& m2) {
                return GetAlphaSmallestFunctionName(*m1) >
                       GetAlphaSmallestFunctionName(*m2);
              });

    LinkLlvmModulesInPlace(modules);

    return llvm_ir::DumpToString(modules[0].get());
  }

  absl::StatusOr<std::string> PtxFor(std::unique_ptr<HloModule> input_module) {
    Compiler::CompileOptions opts;
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized_module,
                     GetOptimizedHlo(std::move(input_module)));
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * executor, GetExecutor());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Compiler> compiler, GetCompiler());

    gpu::GpuCompiler* gpu_compiler =
        absl::down_cast<gpu::GpuCompiler*>(compiler.get());

    std::string ptx_str = "// GPU Executable\n";
    gpu_compiler->SetAsmHook([&](absl::string_view ptx) { ptx_str += ptx; });

    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler->RunBackend(std::move(optimized_module), executor, opts));

    return ptx_str;
  }
};

}  // namespace
}  // namespace xla

STREAM_EXECUTOR_REGISTER_MODULE_INITIALIZER(gpu_opt_provider, {
  xla::OptProvider::RegisterForPlatform(
      "gpu", std::make_unique<xla::GpuOptProvider>());
});
