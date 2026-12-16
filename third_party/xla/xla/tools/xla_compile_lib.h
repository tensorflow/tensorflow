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

#ifndef XLA_TOOLS_XLA_COMPILE_LIB_H_
#define XLA_TOOLS_XLA_COMPILE_LIB_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/symbol_repository.h"
#include "xla/service/xla_compile_result.pb.h"
#include "xla/tools/xla_cpu_compile_lib.h"
#include "xla/util.h"

namespace xla {

// Compiles the provided module for the given platform.
// When compiling for GPU, if the target config or target platform version is
// provided, the compilation will be  deviceless AOT. If use_attached_device is
// set to true, we still compile AOT but provide access to the attached GPU. If
// none of the above is provided, an attached GPU will be used.

// When compiling for CPU, the compilation will always be AOT. If a result is
// provided, the post-optimization module will be stored in it.
// `cpu_sanitizer_options` selects sanitizer instrumentation of the generated
// CPU code.
//
// This is the expected entry point to the compilation functionality.
absl::StatusOr<std::string> CompileExecutable(
    std::unique_ptr<HloModule> hlo_module, BackendType backend,
    std::optional<Compiler::GpuTargetConfig> gpu_target_config,
    std::optional<Compiler::CpuTargetConfig> cpu_target_config,
    int32_t num_partitions, int32_t num_replicas, CompilationResult& result,
    absl::string_view target_platform_version = "",
    bool use_attached_device = false,
    const CpuSanitizerOptions& cpu_sanitizer_options = {},
    std::optional<GpuTopology> gpu_topology = std::nullopt);

// Merges the measured duration into compilation_result and writes
// compilation_result to result_output_file in the wire format.
absl::Status WriteResultFile(absl::string_view result_output_file,
                             TimerStats& stats,
                             CompilationResult& compilation_result);

// Loads the HLO, MHLO, or StableHLO module at the given file path.
absl::StatusOr<std::unique_ptr<HloModule>> LoadModule(
    absl::string_view module_path);

struct XlaCompileOptions {
  // Fully backend-independent options.
  std::string module_path;
  std::string module_config_path;
  std::string output_file;
  std::string platform;
  std::string result_output_file;
  bool use_shardy_partitioner = false;
  bool force_auto_layout = false;
  int32_t num_partitions = 1;
  int32_t num_replicas = 1;

  // Options for SymbolRepository lookup.
  struct SymbolRepoOptions {
    std::string symbol_repo;
    std::string symbol_id;
    std::string optimized_symbol_id;
    bool wait_for_uploads = false;
  };

  // GPU-specific options.
  struct GpuOptions {
    std::string gpu_target_config_path;
    bool use_attached_device = false;
    std::string autotune_results_path;
    std::string target_platform_version;
    // Target GPU topology for AOT compilation, as accepted by
    // ParseGpuTopology: an inline spec
    // `[<platform>:]<slices>x<hosts_per_slice>x<gpus_per_host>` or a
    // GpuTopologyProto file. A slice is a fast-interconnect(NVlink) domain.
    std::string gpu_topology;
  };

  // CPU-specific options.
  struct CpuOptions {
    std::string target_cpu;
    std::string target_features;
    std::string target_triple;
    std::string cpu_target_config_path;
    CpuSanitizerOptions sanitizer_options;
  };

  SymbolRepoOptions repo_options;
  GpuOptions gpu_options;
  CpuOptions cpu_options;
};

// Full entry point if you want to wrap a binary around this functionality. See
// flag definitions in ../service/xla_compile_main.cc for semantics, which
// correspond to fields in XlaCompileOptions.
absl::Status XlaCompileMain(const XlaCompileOptions& compile_options);

}  // namespace xla

#endif  // XLA_TOOLS_XLA_COMPILE_LIB_H_
