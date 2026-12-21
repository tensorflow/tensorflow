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

// Utility for launching some HLO text that supports multiple hosts/devices.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/debug_options_flags.h"
#include "xla/pjrt/gpu/allocator_config.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/service/hlo_module_util.h"
#include "xla/tools/multihost_hlo_runner/create_client.h"
#include "xla/tools/multihost_hlo_runner/functional_hlo_runner.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/tsl/util/fixed_option_set_flag.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/init_main.h"
#include "tsl/platform/path.h"
namespace {
const char* const kUsage = R"(
This tool lets you run an HLO module on one or more GPUs.
You can also pass in debug option flags for the HloModule.

Note that SPMD options are set inside the module header (number of partitions
and number of replicas), as those are fixed for a given module.

Usage:

  bazel run hlo_runner_main -- /path/to/module.hlo

The tool can be used to just compile the HLO and not run it:

  bazel run hlo_runner_main -- /path/to/module1.hlo --compile_only=true

Note that multiple HLOs can also be launched:

  bazel run hlo_runner_main -- /path/to/module1.hlo /path/to/module2.hlo

If multiple HLOs are launched, we assume that they are encoded in the same
format (HLO text by default). Running multiple HLOs is convenient when replaying
all HLOs from an execution dump, with e.g.:

  bazel run hlo_runner_main -- /dump/hlo_*before_optimizations.txt


Mock GPU usage:
  bazel run hlo_runner_main -- --enable_mock_nccl=true /path/to/hlo_module.hlo

Tip: If the input generation takes too long or uses too much host memory,
consider using --hlo_argument_mode=uninitialized.
)";

// Statistic over the per-repeat execution times reported in the profile CSV.
enum class AggregationType { kMean, kMedian };

struct HloRunnerConfig {
  std::string input_format_str = "text";
  xla::InputFormat input_format;
  std::string output_mode_str = "return_outputs";
  bool should_run = true;
  bool compile_only = false;
  bool enable_mock_nccl = false;
  int run_single_shard_id = -1;
  std::string dump_output_literal_to = "";
  int task_id = 0;
  int num_nodes = 1;
  std::string device_type_str = "gpu";
  std::string address_str = "";
  std::optional<int32_t> num_replicas = std::nullopt;
  std::optional<int32_t> num_partitions = std::nullopt;
  bool log_output = false;
  bool run_xla_backend_only = false;
  bool disable_all_hlo_passes = false;
  bool use_spmd_partitioning = false;
  bool use_shardy_partitioner = false;
  bool is_spmd_partitioned_module = false;
  std::string xla_dump_to = "";
  bool xla_dump_as_text = false;
  bool xla_dump_as_proto = false;
  std::string hlo_argument_mode = "use_random_inputs";
  int random_seed = -1;
  int32_t while_execution_count = -1;
  bool remove_infeed_outfeed = true;
  bool compile_as_stablehlo = false;
  bool use_layouts_from_hlo_module = false;
  bool force_auto_layout = false;
  bool verify_executable_fingerprint_across_processes = true;
  int32_t num_repeats = 1;
  int32_t num_repeats_with_profiler = 1;
  bool recreate_profiler_session_between_repeats = false;
  std::string rotate_buffers_between_repeats = "no";
  std::string execution_options_path = "";
  int64_t gpu_client_initialization_timeout_sec = 300;
  float gpu_client_mem_fraction = xla::GpuAllocatorConfig{}.memory_fraction;
  bool profile_execution = false;
  std::string append_profile_to_csv_file = "";
  std::string profile_csv_statistic = "mean";
  std::string xla_gpu_dump_xspace_to = "";
};

}  // namespace

namespace xla {

static void PreprocessFlags(HloRunnerConfig& opts) {
  if (opts.is_spmd_partitioned_module) {
    opts.use_spmd_partitioning = true;
    opts.disable_all_hlo_passes = true;
  } else if (opts.use_spmd_partitioning) {
    opts.disable_all_hlo_passes = false;
  }
}

static absl::StatusOr<FunctionalHloRunner::ModuleArgumentMode>
ArgumentModeFromString(absl::string_view text) {
  if (text == "use_device_id_as_input") {
    return FunctionalHloRunner::ModuleArgumentMode::kUseDeviceIdAsInput;
  } else if (text == "use_random_inputs") {
    return FunctionalHloRunner::ModuleArgumentMode::kUseRandomInputs;
  } else if (text == "use_shared_random_inputs") {
    return FunctionalHloRunner::ModuleArgumentMode::kUseSharedRandomInputs;
  } else if (text == "use_zeros_as_input") {
    return FunctionalHloRunner::ModuleArgumentMode::kUseZerosAsInput;
  } else if (text == "uninitialized") {
    return FunctionalHloRunner::ModuleArgumentMode::kUninitialized;
  } else if (text == "use_random_normal_inputs") {
    return FunctionalHloRunner::ModuleArgumentMode::kUseRandomNormalInputs;
  }
  return absl::InvalidArgumentError(
      absl::StrCat(R"(Invalid --hlo_argument_mode specified. Expected one of: )"
                   R"("use_device_id_as_input", "use_random_inputs", )"
                   R"("use_shared_random_inputs", "use_zeros_as_input", )"
                   R"("uninitialized", or "use_random_normal_inputs". Got: )",
                   text));
}

static const FixedOptionSetFlagParser<AggregationType>&
GetAggregationTypeParser() {
  static const auto& parser = GetFixedOptionSetFlagParser<AggregationType>(
      {{"mean", AggregationType::kMean}, {"median", AggregationType::kMedian}});
  return parser;
}

static absl::StatusOr<FunctionalHloRunner::PreprocessingOptions>
PreprocessingOptionsFromFlags(const HloRunnerConfig& opts) {
  FunctionalHloRunner::PreprocessingOptions out;
  out.spmd_partitioned_mode =
      opts.is_spmd_partitioned_module
          ? FunctionalHloRunner::SpmdPartitionedMode::kIsSpmdPartitionedModule
          : FunctionalHloRunner::SpmdPartitionedMode::
                kIsNotSpmdPartitionedModule;
  out.while_execution_count =
      opts.while_execution_count > 0
          ? std::make_optional(opts.while_execution_count)
          : std::nullopt;
  out.remove_infeed_outfeed = opts.remove_infeed_outfeed;
  out.verify_executable_fingerprint_across_processes =
      opts.verify_executable_fingerprint_across_processes;
  return out;
}

static absl::StatusOr<FunctionalHloRunner::RunningOptions>
RunningOptionsFromFlags(const HloRunnerConfig& opts) {
  FunctionalHloRunner::RunningOptions out;
  ABSL_ASSIGN_OR_RETURN(out.module_argument_mode,
                   ArgumentModeFromString(opts.hlo_argument_mode));
  std::string error;
  if (!FunctionalHloRunner::AbslParseFlag(opts.output_mode_str,
                                          &out.module_output_mode, &error)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid --output_mode specified. ", error,
                     " Got: ", opts.output_mode_str));
  }

  if (opts.num_repeats < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "--num_repeats must be at least 1, got: ", opts.num_repeats));
  }
  if (opts.num_repeats_with_profiler < 0 ||
      opts.num_repeats_with_profiler > opts.num_repeats) {
    return absl::InvalidArgumentError(absl::StrCat(
        "--num_repeats_with_profiler must be between 0 and --num_repeats (",
        opts.num_repeats, "), got: ", opts.num_repeats_with_profiler));
  }

  out.num_repeats = static_cast<size_t>(opts.num_repeats);
  out.num_repeats_with_profiler =
      static_cast<size_t>(opts.num_repeats_with_profiler);
  out.recreate_profiler_session_between_repeats =
      opts.recreate_profiler_session_between_repeats;
  if (!FunctionalHloRunner::AbslParseFlag(opts.rotate_buffers_between_repeats,
                                          &out.rotate_buffers_between_repeats,
                                          &error)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid --rotate_buffers_between_repeats specified. ",
                     error, " Got: ", opts.rotate_buffers_between_repeats));
  }
  out.log_input_output_mode =
      opts.log_output ? FunctionalHloRunner::LogOutputMode::kLogOutput
                      : FunctionalHloRunner::LogOutputMode::kNotLogOutput;
  return out;
}

static absl::StatusOr<FunctionalHloRunner::RawCompileOptions>
RawCompileOptionsFromFlags(const HloRunnerConfig& opts,
                           const DebugOptions& debug_options) {
  FunctionalHloRunner::RawCompileOptions out;
  out.hlo_passes_mode =
      opts.run_xla_backend_only
          ? FunctionalHloRunner::HloPassesMode::kRunXLABackendOnly
          : (opts.disable_all_hlo_passes
                 ? FunctionalHloRunner::HloPassesMode::kDisableAllHloPasses
                 : FunctionalHloRunner::HloPassesMode::kStandardCompile);
  out.spmd_mode =
      opts.use_spmd_partitioning
          ? (opts.use_shardy_partitioner
                 ? FunctionalHloRunner::SpmdMode::kUseShardyPartitioning
                 : FunctionalHloRunner::SpmdMode::kUseSpmdPartitioning)
          : FunctionalHloRunner::SpmdMode::kNotUseSpmdPartitioning;
  if (!opts.execution_options_path.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        out.execution_options,
        FunctionalHloRunner::LoadExecutionOptions(opts.execution_options_path));
  }
  out.debug_options = debug_options;
  out.num_replicas = opts.num_replicas;
  out.num_partitions = opts.num_partitions;
  out.xla_dump_to = opts.xla_dump_to;
  out.xla_text_dump_mode =
      opts.xla_dump_as_text
          ? FunctionalHloRunner::XlaTextDumpMode::kDumpAsText
          : FunctionalHloRunner::XlaTextDumpMode::kNotDumpAsText;
  out.xla_proto_dump_mode =
      opts.xla_dump_as_proto
          ? FunctionalHloRunner::XlaProtoDumpMode::kDumpAsProto
          : FunctionalHloRunner::XlaProtoDumpMode::kNotDumpAsProto;
  out.xla_gpu_dump_xspace_to = opts.xla_gpu_dump_xspace_to;
  return out;
}

struct CSVProfileTimeWriter {
  constexpr static const char kCSVSep = ',';

  CSVProfileTimeWriter(const HloRunnerConfig& opts, AggregationType statistic)
      : csv_file_path_(opts.append_profile_to_csv_file), statistic_(statistic) {
    // Use different CSV file for each node since they can use shared file
    // system.
    if (opts.num_nodes > 1) {
      csv_file_path_ = absl::StrCat(csv_file_path_, "_", opts.task_id);
    }
    csv_file_path_ += ".csv";
    new_file_ = !tsl::Env::Default()->FileExists(csv_file_path_).ok();
    run_time_ = absl::FormatTime("%Y-%m-%d %H:%M:%S", absl::Now(),
                                 absl::LocalTimeZone());
  }

  void append_row(absl::string_view hlo_file,
                  const std::vector<ExecutionProfile>& exec_profiles) {
    size_t num_repeats = exec_profiles.size();
    if (num_repeats == 0) {
      exec_time_ms_[hlo_file] = 0.0;
      return;
    }
    // Drop the first repeat, which is a warmup run. A lone repeat is all we
    // have, so report it as is.
    absl::Span<const ExecutionProfile> profiles = exec_profiles;
    if (num_repeats > 1) {
      profiles.remove_prefix(1);
    }
    exec_time_ms_[hlo_file] = ComputeStatistic(profiles) / 1e6;
  }

  ~CSVProfileTimeWriter() {
    if (exec_time_ms_.empty()) {
      return;
    }
    std::unique_ptr<tsl::WritableFile> fout;
    if (!tsl::Env::Default()->NewAppendableFile(csv_file_path_, &fout).ok()) {
      LOG(ERROR) << "Failed to open CSV file " << csv_file_path_;
      return;
    }
    // Column headers are appended only once if a CSV file does not exist.
    if (new_file_) {
      std::vector<std::string> paths;
      paths.reserve(exec_time_ms_.size());
      for (const auto& [hlo_file, _] : exec_time_ms_) {
        paths.push_back(hlo_file);
      }
      std::string prefix = tsl::io::CommonPathPrefix(paths);
      fout->Append("Datetime").IgnoreError();
      for (const auto& [hlo_file, _] : exec_time_ms_) {
        auto fname = hlo_file.substr(prefix.size());
        fout->Append(kCSVSep + fname).IgnoreError();
      }
      fout->Append("\n").IgnoreError();
    }
    fout->Append(run_time_).IgnoreError();
    for (const auto& [_, time_ms] : exec_time_ms_) {
      fout->Append(absl::StrFormat("%c %.4gms", kCSVSep, time_ms))
          .IgnoreError();
    }
    fout->Append("\n").IgnoreError();
  }

 private:
  // Computes statistic_ over the compute times in ns of a non-empty set of
  // profiles. An even-sized median averages the two middle times.
  double ComputeStatistic(absl::Span<const ExecutionProfile> profiles) const {
    size_t n = profiles.size();
    switch (statistic_) {
      case AggregationType::kMean: {
        double total_ns = absl::c_accumulate(
            profiles, 0.0, [](double sum, const ExecutionProfile& profile) {
              return sum + profile.compute_time_ns();
            });
        return total_ns / n;
      }
      case AggregationType::kMedian: {
        std::vector<double> times_ns;
        times_ns.reserve(n);
        for (const ExecutionProfile& profile : profiles) {
          times_ns.push_back(profile.compute_time_ns());
        }
        // Partitioning around the upper middle leaves the lower middle as the
        // largest time before it.
        auto mid = times_ns.begin() + n / 2;
        absl::c_nth_element(times_ns, mid);
        if (n % 2 != 0) {
          return *mid;
        }
        return 0.5 * (*std::max_element(times_ns.begin(), mid) + *mid);
      }
    }
    LOG(FATAL) << "Unknown AggregationType " << static_cast<int>(statistic_);
  }

  std::string csv_file_path_, run_time_;
  bool new_file_;
  AggregationType statistic_;
  // Use a btree map to sort the HLO files by name.
  absl::btree_map<std::string, double> exec_time_ms_;
};  // struct CSVProfileTimeWriter

static absl::Status RunMultihostHloRunner(int argc, char** argv,
                                          HloRunnerConfig& opts) {
  if (std::string error;
      !AbslParseFlag(opts.input_format_str, &opts.input_format, &error)) {
    return absl::InvalidArgumentError(error);
  }
  AggregationType profile_csv_statistic;
  if (std::string error; !GetAggregationTypeParser().Parse(
          opts.profile_csv_statistic, &profile_csv_statistic, &error)) {
    return absl::InvalidArgumentError(
        absl::StrCat("--profile_csv_statistic: ", error));
  }

  PreprocessFlags(opts);

  if (opts.run_single_shard_id >= 0) {
    opts.enable_mock_nccl = true;
    opts.task_id = opts.run_single_shard_id;

    std::string hlo_file = (argc > 1) ? argv[1] : "";
    ABSL_ASSIGN_OR_RETURN(auto resolve_result,
                     FunctionalHloRunner::ResolveTopology(
                         opts.num_replicas, opts.num_partitions, hlo_file,
                         opts.input_format));

    opts.num_replicas = resolve_result.topology.num_replicas;
    opts.num_partitions = resolve_result.topology.num_partitions;
    opts.num_nodes = resolve_result.topology.num_nodes;
  }

  DebugOptions debug_options = GetDebugOptionsFromFlags();
  if (opts.enable_mock_nccl) {
    debug_options.set_xla_gpu_shard_autotuning(false);
  }

  ABSL_ASSIGN_OR_RETURN(
      xla::FunctionalHloRunner::PreprocessingOptions preproc_options,
      PreprocessingOptionsFromFlags(opts));
  preproc_options.annotate_while_loop_trip_count = true;
  ABSL_ASSIGN_OR_RETURN(
      xla::FunctionalHloRunner::RawCompileOptions raw_compile_options,
      RawCompileOptionsFromFlags(opts, debug_options));
  ABSL_ASSIGN_OR_RETURN(xla::FunctionalHloRunner::RunningOptions running_options,
                   RunningOptionsFromFlags(opts));

  // tsl::Flags::Parse() leaves unknown flags in argv, we assume that those are
  // HLO files to run. Note that argv[0] is the binary name and is excluded.
  QCHECK_GT(argc, 1) << "No HLO file specified";
  QCHECK(opts.dump_output_literal_to.empty() || argc == 2)
      << "Can only dump output literal when single input file is specified";

  std::unique_ptr<std::minstd_rand0> engine = nullptr;
  if (opts.random_seed != -1) {
    engine = std::make_unique<std::minstd_rand0>(opts.random_seed);
  }

  QCHECK_GT(opts.gpu_client_mem_fraction, 0.0);
  QCHECK_LT(opts.gpu_client_mem_fraction, 1.0);

  PjRtEnvironment env;
  std::unique_ptr<HLORunnerProfiler> hlo_runner_profiler;
  if (opts.device_type_str == "gpu") {
    xla::GpuClientOptions gpu_options;
    gpu_options.node_id = opts.task_id;
    gpu_options.num_nodes = opts.num_nodes;
    gpu_options.enable_mock_nccl = opts.enable_mock_nccl;
    gpu_options.allocator_config.memory_fraction = opts.gpu_client_mem_fraction;
    ABSL_ASSIGN_OR_RETURN(
        env, xla::GetPjRtEnvironmentForGpu(
                 opts.address_str, gpu_options,
                 absl::Seconds(opts.gpu_client_initialization_timeout_sec)));
    // Create a GPURunnerProfiler to profile GPU executions to save xspace data
    // to disk.
    if (env.client != nullptr && !opts.xla_gpu_dump_xspace_to.empty()) {
      ABSL_ASSIGN_OR_RETURN(hlo_runner_profiler,
                       HLORunnerProfiler::Create(opts.xla_gpu_dump_xspace_to,
                                                 /*keep_xspace=*/false));
      running_options.profiler = hlo_runner_profiler.get();
    }
  } else if (opts.device_type_str == "host") {
    ABSL_ASSIGN_OR_RETURN(env, xla::GetPjRtEnvironmentForHostCpu());
    if (env.client != nullptr && !opts.xla_gpu_dump_xspace_to.empty()) {
      ABSL_ASSIGN_OR_RETURN(hlo_runner_profiler,
                       HLORunnerProfiler::Create(opts.xla_gpu_dump_xspace_to,
                                                 /*keep_xspace=*/false));
      running_options.profiler = hlo_runner_profiler.get();
    }
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unrecognized device type ", opts.device_type_str,
                     ". Expected \"gpu\" or \"host\""));
  }
  CHECK(env.client != nullptr);

  std::vector<ExecutionProfile> execution_profiles;
  std::unique_ptr<CSVProfileTimeWriter> csv_writer;

  if (opts.profile_execution) {
    running_options.execution_profiles = &execution_profiles;
    if (!opts.append_profile_to_csv_file.empty()) {
      csv_writer =
          std::make_unique<CSVProfileTimeWriter>(opts, profile_csv_statistic);
    }
  }

  for (int c = 1; c < argc; c++) {
    const char* hlo_file = argv[c];
    execution_profiles.clear();
    if (opts.should_run && !opts.compile_only) {
      std::cout << "\n** Running " << hlo_file << " **\n";
      ABSL_RETURN_IF_ERROR(xla::FunctionalHloRunner::LoadAndRunAndDump(
          *env.client, preproc_options, raw_compile_options, running_options,
          hlo_file, opts.input_format, opts.dump_output_literal_to,
          opts.task_id, opts.num_nodes, env.kv_store, engine.get()));
    } else {
      std::cout << "\n** Compiling " << hlo_file << " **\n";
      ABSL_RETURN_IF_ERROR(FunctionalHloRunner::LoadAndCompile(
                          *env.client, preproc_options, raw_compile_options,
                          argv[c], opts.input_format, opts.task_id)
                          .status());
    }

    for (size_t i = 0; i < execution_profiles.size(); ++i) {
      std::cout << "## Execution time, file=" << hlo_file << " repeat=" << i
                << " duration=" << execution_profiles[i].compute_time_ns()
                << "ns" << std::endl;
    }
    if (csv_writer != nullptr) {
      csv_writer->append_row(hlo_file, execution_profiles);
    }
  }
  return absl::OkStatus();
}

}  // namespace xla

namespace {

// This function is parsing only the debug options file, because we cannot wait
// till all the flags are parsed. If the debug_options file exists, then we have
// to first consider the debug_options from that file, then XLA_FLAGS, and then
// the command line flags. Hence, we parse the debug_options file first.
std::optional<absl::string_view> GetDebugOptionsFileName(int argc,
                                                         char* argv[]) {
  for (int i = 1; i < argc; ++i) {
    absl::string_view arg = argv[i];
    if (absl::StrContains(arg, "--debug_options_file")) {
      auto eq_idx = arg.find('=');
      if (eq_idx != absl::string_view::npos) {
        return arg.substr(eq_idx + 1);
      } else {
        LOG(QFATAL) << "No value provided for --debug_options_file. Expected "
                    << "--debug_options_file=<filename>";
      }
    }
  }
  return std::nullopt;
}
}  // namespace

int main(int argc, char** argv) {
  HloRunnerConfig opts;
  std::string unused_debug_options_filename;
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("input_format", &opts.input_format_str,
                "HLO input mode: text, proto_text, proto_binary, "
                "snapshot_proto_binary, unoptimized_snapshot_proto_binary, or "
                "unoptimized_snapshot_proto_text"),
      // --run and --compile_only does the same thing, remove --run when it is
      // safe to do so to avoid breaking 3P workflows.
      tsl::Flag("compile_only", &opts.compile_only,
                "Compiles a module without running it"),
      tsl::Flag("run", &opts.should_run, "Compiles and runs a module"),
      tsl::Flag("dump_output_literal_to", &opts.dump_output_literal_to,
                "A path to which the HLO output will be dumped. "
                "Example: /a/b/literal.txt."),
      tsl::Flag("task_id", &opts.task_id, "Borg task id."),
      tsl::Flag("device_type", &opts.device_type_str, "Device type: gpu, host"),
      tsl::Flag("num_nodes", &opts.num_nodes,
                "Number of nodes (hosts). If greater than 1, a distributed "
                "service will be created for task_id 0"),
      tsl::Flag(
          "enable_mock_nccl", &opts.enable_mock_nccl,
          "Should we simulate multi-hosts run with mock nccl collectives?"),
      tsl::Flag(
          "run_single_shard_id", &opts.run_single_shard_id,
          "Run only a single shard of a multi-GPU workload. Specifying a "
          "non-negative value will automatically enable mock NCCL, set the "
          "task_id to this shard ID, and infer the total number of shards from "
          "the HLO module config."),
      tsl::Flag("address", &opts.address_str,
                "Coordinator address with port for when num_nodes > 1. "
                "Example: 127.0.0.1:12345"),
      tsl::Flag(
          "num_replicas",
          [&opts](int32_t val) {
            if (val >= 0) {
              opts.num_replicas = val;
            } else {
              opts.num_replicas = std::nullopt;
            }
            return true;
          },
          -1,
          "The number of replicas; set to -1 for multihost "
          "execution, which then uses all devices on all host."),
      tsl::Flag(
          "num_partitions",
          [&opts](int32_t val) {
            if (val >= 0) {
              opts.num_partitions = val;
            } else {
              opts.num_partitions = std::nullopt;
            }
            return true;
          },
          -1, "Number of partitions for SPMD."),
      tsl::Flag("log_output", &opts.log_output,
                "Log the input and output to stderr."),
      tsl::Flag("run_xla_backend_only", &opts.run_xla_backend_only,
                "Call only XLA's RunBackend during the compilation. "
                "This is used to run a post-optimization HLO module "
                "(dumped as 'xxx.after_optimizations.hlo.xxx'"),
      tsl::Flag("disable_all_hlo_passes", &opts.disable_all_hlo_passes,
                "Disable HLO passes or not."),
      tsl::Flag("use_spmd_partitioning", &opts.use_spmd_partitioning,
                "Partition the module using SPMD."),
      tsl::Flag("use_shardy_partitioner", &opts.use_shardy_partitioner,
                "Partition the module using Shardy."),
      tsl::Flag("is_spmd_partitioned_module", &opts.is_spmd_partitioned_module,
                "The module is the partitioned result of SPMD. Setting this "
                "flag also "
                "disables all HLO passes and sets use_spmd_partitioning."),
      tsl::Flag("xla_dump_to", &opts.xla_dump_to,
                "A directory to dump xla debug data to."),
      tsl::Flag("xla_dump_as_text", &opts.xla_dump_as_text,
                "Whether to dump xla debug data as text."),
      tsl::Flag("xla_dump_as_proto", &opts.xla_dump_as_proto,
                "Whether to dump xla debug data as protobuf."),
      tsl::Flag("hlo_argument_mode", &opts.hlo_argument_mode,
                "Specify how arguments to the HLO module are generated. "
                "Accepted values: "
                "use_device_id_as_input, use_random_inputs, "
                "use_shared_random_inputs, use_zeros_as_input, "
                "uninitialized, or use_random_normal_inputs."),
      tsl::Flag("random_seed", &opts.random_seed,
                "Seed to be used for generating random inputs when "
                "`hlo_argument_mode` is set to use_random_inputs or "
                "use_shared_random_inputs."),
      tsl::Flag("while_execution_count", &opts.while_execution_count,
                "If set to a positive number, flatten all while loops to "
                "a certain number of iterations."),
      tsl::Flag("remove_infeed_outfeed", &opts.remove_infeed_outfeed,
                "If set, we will remove all infeed and outfeed operations."),
      tsl::Flag("compile_as_stablehlo", &opts.compile_as_stablehlo,
                "If set, convert the module to StableHLO before passing to "
                "PjRt for compilation."),
      tsl::Flag("use_layouts_from_hlo_module",
                &opts.use_layouts_from_hlo_module,
                "If set, use layouts from the HLO module's "
                "entry_computation_layout."),
      tsl::Flag("force_auto_layout", &opts.force_auto_layout,
                "If set, force auto layout."),
      tsl::Flag("verify_executable_fingerprint_across_processes",
                &opts.verify_executable_fingerprint_across_processes,
                "If set, all processes check after compilation that they "
                "compiled the same executable and fail otherwise. Processes "
                "that run different executables usually hang."),
      tsl::Flag("num_repeats", &opts.num_repeats,
                "Repeatedly execute the HLO for this many times."),
      tsl::Flag("num_repeats_with_profiler", &opts.num_repeats_with_profiler,
                "The last `num_repeats_with_profiler` repeats out of "
                "`num_repeats` will be profiled."),
      tsl::Flag("recreate_profiler_session_between_repeats",
                &opts.recreate_profiler_session_between_repeats,
                "Whether to recreate the profiler session between repeats when "
                "profiling more than one repeat."),
      tsl::Flag("rotate_buffers_between_repeats",
                &opts.rotate_buffers_between_repeats,
                "Rotate device buffers between repeats: 'no' (default), "
                "'input_output' (alternate 2 live I/O buffer sets), or "
                "'input_output_and_temp' (also rotate the temp buffer)."),
      tsl::Flag("execution_options_path", &opts.execution_options_path,
                "A path to a protobuf text file which stores the "
                "ExecutionOptions message for this HLO module."),
      tsl::Flag("gpu_client_initialization_timeout_sec",
                &opts.gpu_client_initialization_timeout_sec,
                "A timeout, in seconds, for the GPU client initialization. "
                "Only used for multi-node GPU runs"),
      tsl::Flag("gpu_client_mem_fraction", &opts.gpu_client_mem_fraction,
                "The maximum fraction of available memory to allocate in range "
                "of (0.0, 1.0). Same as XLA_CLIENT_MEM_FRACTION in the Python "
                "client. Only used with the BFC allocator."),
      tsl::Flag("profile_execution", &opts.profile_execution,
                "If set, we will profile the execution and print the results."),
      tsl::Flag(
          "append_profile_to_csv_file", &opts.append_profile_to_csv_file,
          "A path to a CSV file ('.csv' extension is added automatically) "
          "to save the averaged profile results to. Takes effect only if "
          "--profile_execution is set. If the file does not exist, it "
          "will be created with a header row listing all input hlo files. "
          "Otherwise, new results will be appended to the existing file."),
      tsl::Flag(
          "profile_csv_statistic", &opts.profile_csv_statistic,
          "The statistic --append_profile_to_csv_file reports over the "
          "per-repeat execution times, excluding the warmup repeat. One of: "
          "mean (default), median."),
      tsl::Flag("xla_gpu_dump_xspace_to", &opts.xla_gpu_dump_xspace_to,
                "A directory to dump xspace data for GPU profiling."),
      // This option is not used during parsing, but it is added here for
      // documentation, and for ensuring that the parser knows this should be
      // ignored if present.
      tsl::Flag("debug_options_file", &unused_debug_options_filename,
                "A file containing debug options to be passed to the HLO "
                "module. The file should contain a serialized DebugOptions "
                "proto message. The order of precedence: command line flags > "
                "XLA_FLAGS > debug_options_file > default flags."),
      tsl::Flag(
          "output_mode", &opts.output_mode_str,
          "Specify whether outputs are returned after execution. "
          "Possible values: return_outputs (default), not_return_outputs, "
          "return_device_0_outputs (return outputs only from logical device "
          "0). "
          "If outputs are not returned, outputs are still computed but the "
          "potentially slow device-to-host copy is skipped."),
  };

  xla::AppendDebugOptionsFlags(&flag_list);

  auto debugOptionsFilename = GetDebugOptionsFileName(argc, argv);
  if (debugOptionsFilename.has_value()) {
    xla::ParseFlagsFromDebugOptionsFile(debugOptionsFilename.value());
  }
  xla::ParseDebugOptionFlagsFromEnv(true);

  // The usage string includes the message at the top of the file, the
  // DebugOptions flags and the flags defined above.
  const std::string kUsageString =
      absl::StrCat(kUsage, "\n\n", tsl::Flags::Usage(argv[0], flag_list));
  bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  tsl::port::InitMain(kUsageString.c_str(), &argc, &argv);
  if (!parse_ok) {
    // Print the usage using cerr to avoid truncation by LOG.
    std::cerr << kUsageString;
    return 1;
  }
  absl::Status s = xla::RunMultihostHloRunner(argc, argv, opts);
  if (!s.ok()) {
    std::cerr << s;
    return 1;
  }

  return 0;
}
