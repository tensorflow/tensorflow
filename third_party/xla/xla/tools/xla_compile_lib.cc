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

#include "xla/tools/xla_compile_lib.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/duration.pb.h"
#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "llvm-c/Target.h"
#include "llvm/TargetParser/Host.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/cpu/export_hlo.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/core/autotuner/autotuner_cache.h"
#include "xla/backends/gpu/export_hlo.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/se/stream_executor_executable.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/cpu/cpu_compiler.h"
#include "xla/service/cpu/cpu_symbol_repository.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/service/symbol_repository.h"
#include "xla/service/xla_compile_result.pb.h"
#include "xla/shape.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tools/xla_cpu_compile_lib.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/env_time.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/platform/status_to_from_proto.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {

static absl::StatusOr<stream_executor::StreamExecutor*> GetStreamExecutor(
    stream_executor::Platform* platform, int ordinal) {
  auto executor_or = platform->ExecutorForDevice(ordinal);
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      executor_or.status(),
      "Failed to initialize attached GPU. If you want to compile devicelessly, "
      "make sure to specify a target device (e.g., "
      "--target_platform_version=nvidia_h100).");
  return executor_or;
}

// Returns true if `a` and `b` name the same GPU platform, in any spelling the
// platform registry accepts (e.g. "gb300", "oberon_b300", "NVIDIA GB300").
static bool IsSameGpuPlatform(absl::string_view a, absl::string_view b) {
  absl::StatusOr<const GpuPlatformConfig*> config_a = GetGpuPlatformConfig(a);
  absl::StatusOr<const GpuPlatformConfig*> config_b = GetGpuPlatformConfig(b);
  if (config_a.ok() && config_b.ok()) {
    return *config_a == *config_b;
  }
  return a == b;
}

// Combines --gpu_topology with --target_platform_version: a topology that
// names no platform takes it from `target_platform_version`, and one that
// names a different platform is an error.
static absl::StatusOr<GpuTopology> ApplyTargetPlatformVersion(
    GpuTopology topology, absl::string_view target_platform_version) {
  if (topology.platform_version().empty()) {
    return GetGpuTopologyForPlatform(
        target_platform_version, topology.num_partitions(),
        topology.num_hosts_per_partition(), topology.num_devices_per_host());
  }
  if (!IsSameGpuPlatform(topology.platform_version(),
                         target_platform_version)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "gpu_topology is for platform '", topology.platform_version(),
        "', but target_platform_version is '", target_platform_version, "'."));
  }
  return topology;
}

static absl::StatusOr<std::string> CompileGpuExecutable(
    std::unique_ptr<HloModule> hlo_module,
    std::optional<Compiler::GpuTargetConfig> target_config,
    CompilationResult& result, int32_t num_partitions, int32_t num_replicas,
    absl::string_view target_platform_version, bool use_attached_device,
    std::optional<GpuTopology> gpu_topology) {
  ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                   xla::PlatformUtil::CanonicalPlatformName("gpu"));
  platform_name = absl::AsciiStrToUpper(platform_name);
  const bool aot = target_config.has_value() || gpu_topology.has_value() ||
                   !target_platform_version.empty() || use_attached_device;

  ABSL_ASSIGN_OR_RETURN(
      se::Platform::Id platform_id,
      xla::PlatformUtil::GetPlatformIdFromCanonicalName(platform_name));
  ABSL_ASSIGN_OR_RETURN(auto gpu_compiler, Compiler::GetForPlatform(platform_id));
  // Set the number of replicas and partitions in the HLO module
  // config only if they are non-trivial (meaning passed as command line
  // flags), otherwise the values from the HLO module will be used.
  if (num_replicas > 1) {
    hlo_module->mutable_config().set_replica_count(num_replicas);
  } else {
    num_replicas = hlo_module->config().replica_count();
  }
  if (num_partitions > 1) {
    hlo_module->mutable_config().set_num_partitions(num_partitions);
  } else {
    num_partitions = hlo_module->config().num_partitions();
  }

  if (aot) {
    AotCompilationOptions aot_options(platform_id);
    std::optional<GpuTopology> topology;

    // TODO(aliia): remove target_config from the arguments of xla_compile_lib
    // altogether and use the GetGpuTopologyForPlatform constructor by
    // default.
    if (gpu_topology.has_value()) {
      // An explicit topology to describe a multi-host target.
      topology = *std::move(gpu_topology);
      if (!target_platform_version.empty()) {
        ABSL_ASSIGN_OR_RETURN(topology,
                         ApplyTargetPlatformVersion(*std::move(topology),
                                                    target_platform_version));
      }
      if (target_config.has_value()) {
        topology = topology->CopyWithNewTargetConfig(*target_config);
      }
      if (!topology->has_gpu_target_config()) {
        return absl::InvalidArgumentError(
            "The GPU topology is missing the platform name. "
            "Prefix the topology with the platform, e.g. "
            "'<platform>:1x2x4', or pass gpu_target_config.");
      }
      const int64_t num_devices =
          static_cast<int64_t>(std::max(num_partitions, 1)) *
          std::max(num_replicas, 1);
      if (topology->number_of_devices() != num_devices) {
        return absl::InvalidArgumentError(absl::StrCat(
            "The GPU topology has ", topology->number_of_devices(),
            " devices (", topology->num_partitions(), " slices x ",
            topology->num_hosts_per_partition(), " hosts per slice x ",
            topology->num_devices_per_host(),
            " devices per host), but the module runs on ", num_devices,
            " devices (", num_partitions, " partitions x ", num_replicas,
            " replicas)."));
      }
      aot_options.set_gpu_topology(*topology);
    } else if (!target_platform_version.empty()) {
      ABSL_ASSIGN_OR_RETURN(topology,
                       GetGpuTopologyForPlatform(
                           target_platform_version, num_partitions,
                           /*num_hosts_per_partition=*/1, num_replicas));
      aot_options.set_gpu_topology(*topology);

    } else if (target_config.has_value()) {
      topology = GpuTopology(
          /*platform_version=*/"", /*num_partitions=*/num_partitions,
          /*num_hosts_per_partition=*/1,
          /*num_devices_per_host=*/num_replicas, *target_config);
      aot_options.set_gpu_topology(*topology);
    }

    // Host and Target platforms must match for AOT compile
    if (topology.has_value() && topology->has_gpu_target_config()) {
      std::string target_platform_name =
          topology->gpu_target_config().platform_name;
      ABSL_ASSIGN_OR_RETURN(se::Platform::Id target_platform_id,
                       xla::PlatformUtil::GetPlatformIdFromCanonicalName(
                           target_platform_name));
      if (platform_id != target_platform_id) {
        return absl::FailedPreconditionError(
            absl::StrCat("Attempting to AOT compile for ", target_platform_name,
                         ", but the current platform is ", platform_name, "."));
      }
    }

    if (use_attached_device) {
      ABSL_ASSIGN_OR_RETURN(
          auto platform,
          stream_executor::PlatformManager::PlatformWithName(platform_name));
      ABSL_ASSIGN_OR_RETURN(stream_executor::StreamExecutor * stream_executor,
                       GetStreamExecutor(platform, 0));

      aot_options.set_executor(stream_executor);
    } else {
      // Needed to make existing paths that compile CuDNN FMHA custom calls
      // pass.
      // TODO(b/505264161): Remove this when the flag is enabled by default.
      DebugOptions& debug_options =
          hlo_module->mutable_config().mutable_debug_options();
      const DebugOptions::CudnnDevicelessCompilationMode mode =
          debug_options.xla_gpu_cudnn_deviceless_compilation_mode();
      if (mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_UNSET ||
          mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_DISABLED) {
        debug_options.set_xla_gpu_cudnn_deviceless_compilation_mode(
            DebugOptions::CUDNN_DEVICELESS_COMPILATION_AUTO);
      }
    }

    // We need the optimized module, so we call RunHloPasses ourselves above.
    aot_options.set_run_backend_only(true);

    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        gpu_compiler->CompileAheadOfTime(std::move(hlo_module), aot_options));
    if (!aot_results.empty() && aot_results[0]->optimized_module() != nullptr) {
      *result.mutable_hlo_module() =
          aot_results[0]->optimized_module()->ToProto();
    }
    xla::CompileOptions compile_options;
    compile_options.executable_build_options.set_num_replicas(num_replicas);
    compile_options.executable_build_options.set_num_partitions(num_partitions);

    PjRtPlatformId pjrt_platform_id;
    if (platform_id == stream_executor::cuda::kCudaPlatformId) {
      pjrt_platform_id = xla::CudaId();
    } else if (platform_id == stream_executor::rocm::kROCmPlatformId) {
      pjrt_platform_id = xla::RocmId();
    } else if (platform_id == stream_executor::sycl::kSyclPlatformId) {
      pjrt_platform_id = xla::SyclId();
    } else {
      return absl::NotFoundError(absl::StrCat(
          "Could not determine PjRtPlatformId for platform: ", platform_name));
    }

    auto stream_executor_executable = tsl::MakeRef<StreamExecutorExecutable>(
        pjrt_platform_id, compile_options, std::move(aot_results),
        /*num_replicas=*/num_replicas,
        /*num_partitions=*/num_partitions, /*name=*/"xla_compile",
        /*fingerprint=*/"fake_fingerprint",
        /*default_memory_kind=*/"fake_memory_kind");
    return stream_executor_executable->SerializeExecutable();
  }
  ABSL_ASSIGN_OR_RETURN(
      auto platform,
      stream_executor::PlatformManager::PlatformWithName(platform_name));
  Compiler::CompileOptions compile_options;
  ABSL_ASSIGN_OR_RETURN(stream_executor::StreamExecutor * stream_executor,
                   GetStreamExecutor(platform, 0));
  auto allocator =
      std::make_unique<stream_executor::StreamExecutorAddressAllocator>(
          stream_executor);
  compile_options.device_allocator = allocator.get();

  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<Executable>> executables,
                   gpu_compiler->Compile(std::move(hlo_module),
                                         {stream_executor}, compile_options));
  *result.mutable_hlo_module() = executables[0]->module().ToProto();
  return executables[0]->module().ToString();
}

absl::StatusOr<std::string> CompileExecutable(
    std::unique_ptr<HloModule> hlo_module, BackendType backend,
    std::optional<Compiler::GpuTargetConfig> gpu_target_config,
    std::optional<Compiler::CpuTargetConfig> cpu_target_config,
    int32_t num_partitions, int32_t num_replicas, CompilationResult& result,
    absl::string_view target_platform_version, bool use_attached_device,
    const CpuSanitizerOptions& cpu_sanitizer_options,
    std::optional<GpuTopology> gpu_topology) {
  if (backend == BackendType::kCpu) {
    if (num_replicas > 1) {
      hlo_module->mutable_config().set_replica_count(num_replicas);
    }
    if (num_partitions > 1) {
      hlo_module->mutable_config().set_num_partitions(num_partitions);
    }
    std::optional<cpu::TargetMachineOptions> target_options = std::nullopt;
    if (cpu_target_config.has_value()) {
      target_options = cpu_target_config->cpu_target_machine_options;
    }
    return AotCompileCpuExecutable(std::move(hlo_module),
                                   std::move(target_options), &result,
                                   cpu_sanitizer_options);
  }
  return CompileGpuExecutable(
      std::move(hlo_module), std::move(gpu_target_config), result,
      num_partitions, num_replicas, target_platform_version,
      use_attached_device, std::move(gpu_topology));
}

absl::Status WriteResultFile(const absl::string_view result_output_file,
                             TimerStats& stats,
                             CompilationResult& compilation_result) {
  if (result_output_file.empty()) {
    return absl::OkStatus();
  }
  absl::MutexLock ml(stats.stats_mutex);
  const double secs = std::floor(stats.cumulative_secs);
  const double nanos =
      (stats.cumulative_secs - secs) * tsl::EnvTime::kSecondsToNanos;
  google::protobuf::Duration duration;
  duration.set_seconds(secs);
  duration.set_nanos(nanos);

  *compilation_result.mutable_perf_stats()->mutable_compilation_duration() =
      duration;
  *compilation_result.mutable_perf_stats()->mutable_total_duration() = duration;

  return tsl::WriteBinaryProto(
      tsl::Env::Default(), std::string(result_output_file), compilation_result);
}

absl::StatusOr<std::unique_ptr<HloModule>> LoadModule(
    const absl::string_view module_path) {
  auto format = std::string(tsl::io::Extension(module_path));
  if (format == "hlo" || format == "txt" || format == "pb") {
    return LoadModuleFromFile(
        std::string(module_path), format, hlo_module_loader_details::Config(),
        [&](HloModuleConfig* c) {}, nullptr);
  }
  std::string module_string;
  ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
      tsl::Env::Default(), std::string(module_path), &module_string));

  // Parse MHLO module.
  auto threading = mlir::MLIRContext::Threading::DISABLED;
  auto ctx = std::make_unique<mlir::MLIRContext>(threading);

  ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                   ParseMlirModuleString(module_string, *ctx));

  // Convert Mhlo to Hlo Module.
  XlaComputation xla_computation;
  ABSL_RETURN_IF_ERROR(MlirToXlaComputation(*module, xla_computation,
                                       /*use_tuple_args=*/false,
                                       /*return_tuple=*/false,
                                       /*exec_build_options=*/nullptr));
  HloModuleProto hlo_module_proto = xla_computation.proto();

  ABSL_ASSIGN_OR_RETURN(ProgramShape shape, xla_computation.GetProgramShape());
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  HloModuleConfig config(shape);
  config.set_debug_options(debug_options);
  return HloModule::CreateFromProto(hlo_module_proto, config);
}

static absl::StatusOr<std::unique_ptr<HloModuleAndMetadata>>
ReadModuleFromSymbolRepo(absl::string_view symbol_repo,
                         absl::string_view symbol_reference,
                         BackendType backend) {
  std::unique_ptr<HloModuleAndMetadata> mod;
  ABSL_ASSIGN_OR_RETURN(
      mod, LookupSymbolInRepository(symbol_repo, symbol_reference, backend));
  if (mod == nullptr) {
    return absl::NotFoundError(
        absl::StrCat("Could not find ", symbol_reference, " in ", symbol_repo));
  }
  return mod;
}

static std::unique_ptr<Compiler::CpuTargetConfig> ReadCpuTargetConfigFromModule(
    HloModuleAndMetadata* mod) {
  if (auto* data = absl::down_cast<cpu::CpuBackendSpecificData*>(
          mod->backend_specific_data.get());
      data != nullptr && data->target_machine_options.has_value()) {
    return std::make_unique<Compiler::CpuTargetConfig>(
        *data->target_machine_options);
  }

  return nullptr;
}

namespace internal {

static absl::once_flag targets_init;

static void InitializeTargets() {
  // Initialize all LLVM targets so we can cross compile.
#if XLA_LLVM_AARCH32_AVAILABLE
  LLVMInitializeARMTarget();
  LLVMInitializeARMTargetInfo();
  LLVMInitializeARMTargetMC();
  LLVMInitializeARMAsmParser();
  LLVMInitializeARMAsmPrinter();
#endif
#if XLA_LLVM_AARCH64_AVAILABLE
  LLVMInitializeAArch64Target();
  LLVMInitializeAArch64TargetInfo();
  LLVMInitializeAArch64TargetMC();
  LLVMInitializeAArch64AsmParser();
  LLVMInitializeAArch64AsmPrinter();
#endif
#if XLA_LLVM_HEXAGON_AVAILABLE
  LLVMInitializeHexagonTarget();
  LLVMInitializeHexagonTargetInfo();
  LLVMInitializeHexagonTargetMC();
  LLVMInitializeHexagonAsmParser();
  LLVMInitializeHexagonAsmPrinter();
#endif
#if XLA_LLVM_POWERPC_AVAILABLE
  LLVMInitializePowerPCTarget();
  LLVMInitializePowerPCTargetInfo();
  LLVMInitializePowerPCTargetMC();
  LLVMInitializePowerPCAsmParser();
  LLVMInitializePowerPCAsmPrinter();
#endif
#if XLA_LLVM_S390X_AVAILABLE
  LLVMInitializeSystemZTarget();
  LLVMInitializeSystemZTargetInfo();
  LLVMInitializeSystemZTargetMC();
  LLVMInitializeSystemZAsmParser();
  LLVMInitializeSystemZAsmPrinter();
#endif
#if XLA_LLVM_X86_AVAILABLE
  LLVMInitializeX86Target();
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86TargetMC();
  LLVMInitializeX86AsmParser();
  LLVMInitializeX86AsmPrinter();
#endif
}

}  // namespace internal

static absl::StatusOr<std::unique_ptr<HloModuleConfig>> LoadModuleConfig(
    absl::string_view config_file) {
  HloModuleConfigProto config_proto;
  std::string file_content;
  ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
      tsl::Env::Default(), std::string(config_file), &file_content));
  google::protobuf::TextFormat::Parser parser;
  parser.AllowUnknownField(true);
  if (!parser.ParseFromString(file_content, &config_proto)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse HloModuleConfigProto from ", config_file));
  }

  return HloModuleConfig::CreateFromProto(config_proto);
}

absl::Status XlaCompileMain(const XlaCompileOptions& options) {
  absl::call_once(internal::targets_init, &internal::InitializeTargets);
  std::unique_ptr<HloModule> hlo_module;
  if (options.platform != "cpu" && options.platform != "gpu") {
    return absl::UnimplementedError(
        absl::StrCat("platform", options.platform, " is not supported"));
  }

  if (options.output_file.empty() && options.result_output_file.empty()) {
    return absl::InvalidArgumentError(
        "At least one of output_file and result_output_file is required");
  }

  const BackendType backend =
      (options.platform == "gpu" ? BackendType::kGpu : BackendType::kCpu);

  std::optional<Compiler::GpuTargetConfig> gpu_cfg = std::nullopt;
  std::optional<Compiler::CpuTargetConfig> cpu_cfg = std::nullopt;
  absl::string_view symbol_repo = options.repo_options.symbol_repo;
  if (absl::string_view symbol_id = options.repo_options.symbol_id;
      !symbol_id.empty()) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModuleAndMetadata> mod,
                     ReadModuleFromSymbolRepo(symbol_repo, symbol_id, backend));

    hlo_module = std::move(mod->hlo_module);
    if (backend == BackendType::kGpu) {
      if (mod->target_config != nullptr) {
        gpu_cfg = std::move(*mod->target_config);
      }
    } else if (backend == BackendType::kCpu) {
      if (auto target_config = ReadCpuTargetConfigFromModule(mod.get());
          target_config != nullptr) {
        cpu_cfg = std::move(*target_config);
      }
    }
  } else {
    ABSL_ASSIGN_OR_RETURN(hlo_module, LoadModule(options.module_path));
  }

  // Override partitioning parameters with values from HloModuleConfig if it is
  // provided.
  int num_partitions = options.num_partitions;
  int num_replicas = options.num_replicas;
  bool use_shardy_partitioner = options.use_shardy_partitioner;
  if (!options.module_config_path.empty()) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModuleConfig> loaded_config,
                     LoadModuleConfig(options.module_config_path));
    if (!loaded_config->has_entry_computation_layout() &&
        hlo_module->config().has_entry_computation_layout()) {
      loaded_config->SetComputationLayoutIfExists(
          hlo_module->config()
              .entry_computation_layout()
              .ComputeProgramShape());
    }
    hlo_module->set_config(*loaded_config);
    num_partitions = loaded_config->num_partitions();
    num_replicas = loaded_config->replica_count();
    use_shardy_partitioner = loaded_config->use_shardy_partitioner();
  }

  if (absl::string_view optimized_symbol_id =
          options.repo_options.optimized_symbol_id;
      backend == BackendType::kCpu && !cpu_cfg.has_value() &&
      !optimized_symbol_id.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModuleAndMetadata> optimized_mod,
        ReadModuleFromSymbolRepo(symbol_repo, optimized_symbol_id, backend));

    if (auto target_config = ReadCpuTargetConfigFromModule(optimized_mod.get());
        target_config != nullptr) {
      cpu_cfg = std::move(*target_config);
    }
  }

  xla::TimerStats stats;
  xla::ScopedLoggingTimer timer("compilation", true, "xla_compile_main.cc", 1,
                                &stats);
  CompilationResult compilation_result;
  absl::Cleanup cleanup([&] {
    // Make sure we stop the timer if compilation failed.
    timer.StopAndLog();
    if (!options.result_output_file.empty()) {
      TF_QCHECK_OK(WriteResultFile(options.result_output_file, stats,
                                   compilation_result));
    }
  });
  // Run AOT compilation.
  if (backend == BackendType::kGpu) {
    if (absl::string_view gpu_target_config_path =
            options.gpu_options.gpu_target_config_path;
        !gpu_target_config_path.empty()) {
      // Parse GpuTargetConfig.
      stream_executor::GpuTargetConfigProto gpu_target_config_proto;
      ABSL_RETURN_IF_ERROR(tsl::ReadTextProto(tsl::Env::Default(),
                                         gpu_target_config_path,
                                         &gpu_target_config_proto));

      ABSL_ASSIGN_OR_RETURN(gpu_cfg, Compiler::GpuTargetConfig::FromProto(
                                    gpu_target_config_proto));

      if (absl::string_view autotune_results_path =
              options.gpu_options.autotune_results_path;
          !autotune_results_path.empty() &&
          hlo_module->config().debug_options().xla_gpu_autotune_level() > 0) {
        ABSL_RETURN_IF_ERROR(gpu::AutotunerCache::LoadAutotuneResultsFromFile(
            autotune_results_path));
      }
    }
    if (options.gpu_options.use_attached_device) {
      gpu_cfg = std::nullopt;
    }
  } else if (backend == BackendType::kCpu) {
    if (absl::string_view cpu_target_config_path =
            options.cpu_options.cpu_target_config_path;
        !cpu_target_config_path.empty()) {
      xla::cpu::TargetMachineOptionsProto proto;
      ABSL_RETURN_IF_ERROR(tsl::ReadTextProto(tsl::Env::Default(),
                                         cpu_target_config_path, &proto));
      ABSL_ASSIGN_OR_RETURN(cpu::TargetMachineOptions target_machine_options,
                       cpu::TargetMachineOptions::FromProto(proto));
      cpu_cfg =
          std::make_optional<Compiler::CpuTargetConfig>(target_machine_options);
    } else if (!options.cpu_options.target_triple.empty() ||
               !options.cpu_options.target_cpu.empty() ||
               !options.cpu_options.target_features.empty()) {
      std::string target_triple = options.cpu_options.target_triple;
      if (target_triple.empty()) {
        if (cpu_cfg.has_value() &&
            cpu_cfg->cpu_target_machine_options.has_value() &&
            !cpu_cfg->cpu_target_machine_options->triple().empty()) {
          target_triple = cpu_cfg->cpu_target_machine_options->triple();
        } else {
          target_triple = llvm::sys::getDefaultTargetTriple();
        }
      }
      cpu::TargetMachineOptions target_machine_options(
          target_triple, options.cpu_options.target_cpu,
          options.cpu_options.target_features);
      cpu_cfg =
          std::make_optional<Compiler::CpuTargetConfig>(target_machine_options);
    }
  }
  if (use_shardy_partitioner) {
    hlo_module->mutable_config().set_use_shardy_partitioner(true);
  }
  if (options.force_auto_layout) {
    // AotCompilationOptions does not support forcing auto layout, so clearing
    // it on the hlo module level.
    for (int i = 0;
         i < hlo_module->mutable_entry_computation_layout()->parameter_count();
         ++i) {
      hlo_module->mutable_entry_computation_layout()
          ->mutable_parameter_layout(i)
          ->Clear();
    }
    hlo_module->mutable_entry_computation_layout()
        ->mutable_result_layout()
        ->Clear();
    hlo_module->mutable_config()
        .mutable_debug_options()
        .set_xla_pjrt_allow_auto_layout_in_hlo(true);
  }

  if (!options.gpu_options.target_platform_version.empty() &&
      gpu_cfg.has_value()) {
    return absl::InvalidArgumentError(
        "target_platform_version and gpu_target_config_path are mutually "
        "exclusive. Consider only passing the target_platform_version.");
  }

  std::optional<GpuTopology> gpu_topology;
  if (!options.gpu_options.gpu_topology.empty()) {
    ABSL_ASSIGN_OR_RETURN(gpu_topology,
                     ParseGpuTopology(options.gpu_options.gpu_topology));
  }

  auto result = CompileExecutable(
      std::move(hlo_module), backend, std::move(gpu_cfg), std::move(cpu_cfg),
      num_partitions, num_replicas, compilation_result,
      options.gpu_options.target_platform_version,
      options.gpu_options.use_attached_device,
      options.cpu_options.sanitizer_options, std::move(gpu_topology));
  *compilation_result.mutable_status() = tsl::StatusToProto(result.status());
  if (!result.ok()) {
    return result.status();
  }

  if (!options.output_file.empty()) {
    ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(tsl::Env::Default(),
                                           options.output_file, *result));
  }

  if (options.repo_options.wait_for_uploads) {
    if (backend == BackendType::kCpu) {
      cpu::MaybeWaitForUploads();
    } else {
      gpu::MaybeWaitForUploads();
    }
  }
  return absl::OkStatus();
}

}  // namespace xla
