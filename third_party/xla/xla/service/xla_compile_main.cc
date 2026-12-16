/* Copyright 2022 The OpenXLA Authors.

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

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tools/xla_compile_lib.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/platform/init_main.h"

namespace xla {
namespace xla_compile {

const char kUsageHeader[] =
    "xla_compile performs ahead-of-time compilation of an MHLO, StableHLO or "
    "HLO module,\nresulting in an AotCompilationResult compiled for CPU or GPU."
    "\n"
    "A typical invocation looks like this:\n"
    "\n"
    "   $ xla_compile --module_file=mymodule.mlir --output_file=output "
    "--platform=cpu"
    "\n"
    "For GPU, either the attached GPU or a simulated one may be used. To use "
    "a simulated device, set --gpu_target_config to a textproto file "
    "containing a GpuTargetConfigProto for the device you wish to simulate. To "
    "use the attached GPU, do not set this flag. When compiling with the "
    "attached device, --output_file will contain a text-format HLO module "
    "instead of an AotCompilationResult."
    "\n"
    "HLO may also be looked up in a symbol repository (see symbol_repository.h"
    ") by passing --symbol_repository to a linked-in symbol repository "
    "implementation and setting --symbol_reference to a reference of a symbol "
    "understood by that repository."
    "\n";

}  // end namespace xla_compile
}  // end namespace xla

// Read the input file containing the MHLO module, and write a Serialized
// AotCompilationResult or Executable to the output file.
int main(int argc, char* argv[]) {
  xla::XlaCompileOptions options;
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("module_file", &options.module_path,
                "The path to the HLO, MHLO or StableHLO file"),
      tsl::Flag("module_config_file", &options.module_config_path,
                "The path to the HloModuleConfig file. Should contain "
                "serialized HloModuleConfig proto as a textproto."),
      tsl::Flag("output_file", &options.output_file,
                "The path to the output file. Required if --result_output_file "
                "is not set. Setting output_file=sponge will dump the compiled "
                "module as a sponge artifact."),
      tsl::Flag("platform", &options.platform,
                "The platform on which the built executable runs"),
      tsl::Flag("gpu_target_config",
                &options.gpu_options.gpu_target_config_path,
                "The path to a text-format GpuTargetConfig. If not provided, "
                "an attached GPU will be used."),
      tsl::Flag("autotune_results", &options.gpu_options.autotune_results_path,
                "The path to AutotuneResults, optional when compiling for"
                " GPU. Only used if autotuning is enabled in XLA_FLAGS."),
      tsl::Flag("symbol_repo", &options.repo_options.symbol_repo,
                "Which SymbolRepository to look up --symbol_reference in. If "
                "the repository contains a target config (GpuTargetConfig or "
                "TargetMachineOptionsProto), it will be used unless overridden "
                "by CLI flags."),
      tsl::Flag("symbol_reference", &options.repo_options.symbol_id,
                "Symbol ID to look up in a SymbolRepository. Overrides "
                "--module_file."),
      tsl::Flag("optimized_symbol_reference",
                &options.repo_options.optimized_symbol_id,
                "Optimized symbol ID to look up in a SymbolRepository for CPU "
                "target machine options when --symbol_reference does not "
                "provide them."),

      tsl::Flag("use_attached_device", &options.gpu_options.use_attached_device,
                "Whether to use the attached GPU or not. Overrides the "
                "AOT-vs-device-backed inference based on the presence of "
                "--gpu_target_config, which is relevant when a GpuTargetConfig "
                "can be found in the symbol repository."),
      tsl::Flag("wait_for_uploads", &options.repo_options.wait_for_uploads,
                "Whether to wait for uploads to a symbol repository to "
                "complete. See export_hlo.h for more on uploads."),
      tsl::Flag("result_output_file", &options.result_output_file,
                "File to write a serialized xla.CompilationResult proto to. "
                "Required if --output_file is not set."),
      tsl::Flag("cpu_target_config",
                &options.cpu_options.cpu_target_config_path,
                "The path to a text-format TargetMachineOptionsProto. If not "
                "provided, host target machine options or "
                "--target_cpu/--target_features/--target_triple will be used."),
      tsl::Flag("target_cpu", &options.cpu_options.target_cpu,
                "The target cpu."),
      tsl::Flag("target_features", &options.cpu_options.target_features,
                "The target features."),
      tsl::Flag("target_triple", &options.cpu_options.target_triple,
                "The target triple."),
      tsl::Flag("sanitize_memory",
                &options.cpu_options.sanitizer_options.sanitize_memory,
                "Instrument the generated CPU code with MemorySanitizer."),
      tsl::Flag(
          "sanitize_memory_track_origins",
          &options.cpu_options.sanitizer_options.sanitize_memory_track_origins,
          "MemorySanitizer origin tracking level for the generated CPU "
          "code (0=disabled, 1=without store history, 2=with store "
          "history). Setting to >0 implies --sanitize_memory."),
      tsl::Flag("use_shardy_partitioner", &options.use_shardy_partitioner,
                "Whether to use the Shardy partitioner."),
      tsl::Flag("force_auto_layout", &options.force_auto_layout,
                "Whether to clear the layouts from the loaded module and "
                "allow xla to choose them automatically."),
      tsl::Flag("num_partitions", &options.num_partitions,
                "The number of partitions."),
      tsl::Flag("num_replicas", &options.num_replicas,
                "The number of replicas."),
      tsl::Flag(
          "gpu_topology", &options.gpu_options.gpu_topology,
          "Target GPU topology for AOT compilation: either an inline spec "
          "([<platform>:]<slices>x<hosts_per_slice>x<gpus_per_host>, where a "
          "slice is an fast-interconnect(NVlink) domain, e.g. 'gb300:1x2x4') "
          "or "
          "a GpuTopologyProto file. This is needed for multi-host "
          "modules otherwise the topology is derived from the module which "
          "assumes a single host."),
      tsl::Flag(
          "target_platform_version",
          &options.gpu_options.target_platform_version,
          "The name of the target platform version, e.g. 'oberon_b200'. If "
          "present, the target config path will be ignored and deduced "
          "automatically. This flag is expected to be used when "
          "cross-compiling for GPU, to pipe through the correct host target "
          "machine options."),
  };

  std::string usage = xla::xla_compile::kUsageHeader;
  usage += tsl::Flags::Usage(argv[0], flag_list);
  if (argc > 1 && absl::string_view(argv[1]) == "--help") {
    std::cerr << usage << "\n";
    return 0;
  }

  bool parsed_flags_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  QCHECK(parsed_flags_ok) << "\n" << usage;

  tsl::port::InitMain(usage.c_str(), &argc, &argv);

  if (options.output_file == "sponge") {
    options.output_file =
        absl::StrCat(std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"), "/output.txt");
  }
  absl::Status result = xla::XlaCompileMain(options);
  if (!result.ok()) {
    LOG(ERROR) << "Compilation failed: " << result;
    return 1;
  }

  LOG(INFO) << "Compilation succeeded";
  return 0;
}
