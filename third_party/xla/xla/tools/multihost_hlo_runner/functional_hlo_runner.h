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

#ifndef XLA_TOOLS_MULTIHOST_HLO_RUNNER_FUNCTIONAL_HLO_RUNNER_H_
#define XLA_TOOLS_MULTIHOST_HLO_RUNNER_FUNCTIONAL_HLO_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/client/executable_build_options.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/tools/multihost_hlo_runner/hlo_input_output_format.h"
#include "xla/tools/multihost_hlo_runner/hlo_runner_profiler.h"
#include "xla/tools/multihost_hlo_runner/profiler_interface.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {

// FunctionalHloRunner takes an HLO module as input and runs the HLO module
// on a single or multiple hosts with various options (e.g. SPMD). The HLO
// module can be pre- or post-optimizations.
namespace FunctionalHloRunner {

using LiteralVec = std::vector<Literal>;
using ShapeVec = std::vector<Shape>;
using PerDeviceLiteralVecType = absl::btree_map<int, LiteralVec>;
using PerDeviceShapeVecType = absl::btree_map<int, ShapeVec>;
using PerDeviceIndexVecType = absl::btree_map<int, std::vector<int>>;

struct HloModuleAndArguments {
  std::unique_ptr<HloModule> hlo_module;

  // The outer `std::vector` represents the list of shards. The inner
  // `std::vector<Literal>` represents a list of arguments for a single shard
  // partition.
  std::vector<std::vector<Literal>> arguments;
};

enum class LogOutputMode { kLogOutput, kNotLogOutput };

enum class HloPassesMode {
  // Call only XLA's RunBackend during the compilation. This is used to run a
  // post-optimization HLO module (dumped as
  // 'xxx.after_optimizations.hlo.xxx').
  kRunXLABackendOnly,
  // Calls Compile (i.e., both RunHloPasses and RunBackend) to compile the
  // module, but disables all HLO passes.
  kDisableAllHloPasses,
  // Standard XLA compilation by calling Compile (or both RunHloPasses and
  // RunBackend). This is used to run a pre-optimizations module.
  kStandardCompile
};

enum class SpmdMode : int8_t {
  kUseSpmdPartitioning,    // Use the GSPMD partitioner for partitioning.
  kUseShardyPartitioning,  // Use the Shardy partitioner for partitioning.
  kNotUseSpmdPartitioning  // Do not perform partitioning.
};

enum class SpmdPartitionedMode {
  kIsSpmdPartitionedModule,
  kIsNotSpmdPartitionedModule
};

enum class XlaTextDumpMode { kDumpAsText, kNotDumpAsText };

enum class XlaProtoDumpMode { kDumpAsProto, kNotDumpAsProto };

enum class ModuleArgumentMode {
  // Use device ID (casted to proper type) as arguments.
  kUseDeviceIdAsInput,
  // Use random values as arguments.
  kUseRandomInputs,
  // Use random values as arguments, and different local devices share the
  // same argument values.
  kUseSharedRandomInputs,
  // Use arguments which have all of their bytes set to 0 (not respecting any
  // constraints on the range).
  kUseZerosAsInput,
  // Use uninitialized device buffers as arguments (not respecting any
  // constraints on the range). This drastically reduces
  // the host memory usage and the startup time.
  kUninitialized,
  // Use random values from a normal distribution as arguments.
  kUseRandomNormalInputs,
};

bool AbslParseFlag(absl::string_view text, ModuleArgumentMode* argument_mode,
                   std::string* error);
std::string AbslUnparseFlag(ModuleArgumentMode argument_mode);

enum class ModuleOutputMode {
  // Return output from all devices.
  kReturnOutputs,
  // Do not return output from any device.
  kNotReturnOutputs,
  // Return the output only from the logical device 0.
  kReturnDevice0Outputs
};

bool AbslParseFlag(absl::string_view text, ModuleOutputMode* output_mode,
                   std::string* error);
std::string AbslUnparseFlag(ModuleOutputMode output_mode);

enum class RotateBuffersMode {
  // Do not rotate buffers between repeats.
  kNo,
  // Pre-allocate 2 live sets of input/output buffers and alternate between them
  // on each repeat so every repeat sees distinct device addresses.
  kInputOutput,
  // Same as kInputOutput, and also ping-pong a dummy buffer matching the
  // executable's temp allocation size between repeats so the temp buffer
  // address rotates as well.
  kInputOutputAndTemp,
};

bool AbslParseFlag(absl::string_view text, RotateBuffersMode* mode,
                   std::string* error);
std::string AbslUnparseFlag(RotateBuffersMode mode);

// The options controlling the preprocessing of the HLO before it's compiled
// and executed.
struct PreprocessingOptions {
  // This indicates whether the module is the partitioned result of SPMD. If
  // yes, we will add (replicated) sharding annotations to the module.
  SpmdPartitionedMode spmd_partitioned_mode =
      SpmdPartitionedMode::kIsNotSpmdPartitionedModule;
  // If set, we will flatten all while loops to the specified number of
  // iterations.
  std::optional<int> while_execution_count = std::nullopt;
  // If set, we will remove all infeed and outfeed operations.
  bool remove_infeed_outfeed = true;

  // If set, we will flatten all conditional operations by setting default
  // branch index to N-1 for indexed conditionals. Default PRED is false for
  // predicated conditionals if conditional_value is not set.
  bool flatten_conditional = false;

  // If set, used as default predicate value for predicated conditional ops.
  bool conditional_value = false;

  // If set, convert the module to StableHLO before passing to PjRt for
  // compilation.
  bool compile_as_stablehlo = false;

  // Use layouts from the HLO module.
  bool use_layouts_from_hlo_module = false;

  // Force auto layout.
  bool force_auto_layout = false;

  // Should we flatten all while loops?
  bool flatten_while_loop() const { return while_execution_count.has_value(); }

  // Set / update known_trip_count in while loop backend config.
  bool annotate_while_loop_trip_count = false;

  // If set, and the compile options contain a key-value store and more than
  // one process, all processes compare the fingerprints of their compiled
  // executables and fail if they differ. Processes that run different
  // executables (e.g. because autotuning picked different configs) can issue
  // collectives in a different order, which usually leads to a hang.
  bool verify_executable_fingerprint_across_processes = true;

  // Is the module the partitioned result of SPMD?
  bool is_spmd_partitioned_module() const {
    return spmd_partitioned_mode ==
           SpmdPartitionedMode::kIsSpmdPartitionedModule;
  }
};

// The options controlling the compilation of the HLO module.
//
// A CompileOptions object can be created from this with CreateCompileOptions.
struct RawCompileOptions {
  HloPassesMode hlo_passes_mode = HloPassesMode::kStandardCompile;
  SpmdMode spmd_mode = SpmdMode::kNotUseSpmdPartitioning;
  // We can set additional build options by specifying an ExecutionOptions
  // message.
  //
  // It can also specify the number of replicas and partitions - in
  // that case we don't have to set num_replicas and num_partitions.
  std::optional<ExecutionOptions> execution_options = std::nullopt;
  // We can set debug options directly without the other options in
  // ExecutionOptions. We will prefer the debug options from ExecutionOptions
  // though, if it exists.
  DebugOptions debug_options;
  std::optional<int> num_replicas = 1;
  std::optional<int> num_partitions = 1;
  // See the comment on xla::MultiSliceConfig.
  std::optional<int> num_slices = std::nullopt;
  // A directory to dump xla debug data to.
  std::string xla_dump_to = "";

  XlaTextDumpMode xla_text_dump_mode = XlaTextDumpMode::kNotDumpAsText;
  XlaProtoDumpMode xla_proto_dump_mode = XlaProtoDumpMode::kNotDumpAsProto;
  // A directory to dump xspace data to (GPU profiler only).
  std::string xla_gpu_dump_xspace_to = "";
};

struct TopologyConfig {
  int num_replicas;
  int num_partitions;
  int num_nodes;
};

struct ResolveTopologyResult {
  TopologyConfig topology;
  // The loaded module and arguments, if they were loaded during resolution.
  std::optional<HloModuleAndArguments> loaded_module;
};

// The options controlling the execution of the HLO module.
struct RunningOptions {
  // Option controlling the inputs of the HLO.
  ModuleArgumentMode module_argument_mode =
      ModuleArgumentMode::kUseRandomInputs;
  // Option controlling the outputs of the HLO.
  ModuleOutputMode module_output_mode = ModuleOutputMode::kReturnOutputs;
  // Repeatedly execute the HLO for this many times.
  size_t num_repeats = 1;
  // The last `num_repeats_with_profiler` repeats out of `num_repeats` will be
  // profiled. Default is 1, i.e., the last repeat will be profiled.
  size_t num_repeats_with_profiler = 1;
  // If true, we recreate the profiler session between repeats when profiling
  // more than one repeat.
  bool recreate_profiler_session_between_repeats = false;
  size_t base_run_id = 0;
  // If true, we recreate the buffers between repeats to reset of effect of
  // buffer donation.
  bool recreate_buffers_between_repeats = false;
  // Controls whether to rotate input/output (and optionally temp) device buffer
  // addresses between repeats.
  RotateBuffersMode rotate_buffers_between_repeats = RotateBuffersMode::kNo;
  // This indicates whether we log the inputs and outputs to stderr.
  LogOutputMode log_input_output_mode = LogOutputMode::kNotLogOutput;
  const MultiSliceConfigInterface* multi_slice_config = nullptr;
  bool multipass_profiling = false;
  ProfilerInterface* profiler = nullptr;
  // If not null, profiles will be stored for this run, one per repeat.
  // Note that the first repeat is a warmup run, and uses less precise
  // profiling method.
  std::vector<ExecutionProfile>* execution_profiles = nullptr;
  // Optional callback invoked before each repeat, e.g., to synchronize
  // multi-host workers before execution. Runs after argument preparation
  // and outside `total_run_time`/`ExecuteOnDevices` timing. Unlike
  // `after_arguments_ready_callback`, this is called on every repeat, even
  // when `recreate_buffers_between_repeats` is false.
  std::function<absl::Status()> sync_before_repeat_launch_callback = nullptr;
  // If not null, stores the cumulative wall-clock duration spent inside
  // `PjRtLoadedExecutable::Execute` (including awaiting returned execution
  // futures) across all repeats, excluding input generation, host-to-device
  // argument transfers, `after_arguments_ready_callback`, profiler
  // serialization/upload, and output D2H fetches.
  absl::Duration* total_run_time = nullptr;
  // Optional callback invoked after local argument buffers are prepared and
  // ready on device (and strictly before starting profiler capture or timing
  // `PjRtLoadedExecutable::Execute`), e.g. to synchronize multi-host workers
  // after argument generation. `step` is the 0-based argument-preparation index
  // within this `Run` call.
  std::function<absl::Status(size_t step)> after_arguments_ready_callback =
      nullptr;

  // Should we log the inputs and outputs to stderr?
  bool log_input_output() const {
    return log_input_output_mode == LogOutputMode::kLogOutput;
  }
};


struct ReplicasAndPartitions {
  int replicas = 1;
  int partitions = 1;
};

// Loads an ExecutionOptions proto (which can be used in RawCompileOptions).
absl::StatusOr<ExecutionOptions> LoadExecutionOptions(absl::string_view path);

// Creates the compilation options.
//
// If RawCompileOptions::num_slices is set, the
// CompileOptions::device_assignment has to be set manually.
absl::StatusOr<CompileOptions> CreateCompileOptions(
    const PjRtClient& client,
    const FunctionalHloRunner::RawCompileOptions& raw_options, int task_id = 0,
    int num_nodes = 1,
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store = nullptr);

// Same as above, but uses `topology` instead of a client, so that compile
// options can be created for ahead-of-time compilation (see the `Compile`
// overload that takes a `PjRtTopologyDescription`) on a machine without the
// target devices. If no device assignment is provided, the default device
// assignment of `topology` for process `task_id` is used.
absl::StatusOr<CompileOptions> CreateCompileOptions(
    const PjRtTopologyDescription& topology,
    const FunctionalHloRunner::RawCompileOptions& raw_options, int task_id = 0,
    int num_nodes = 1,
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store = nullptr);

// Runs on HLO module and dumps the output if needed.
//
// This is the highest level API in this file.
absl::Status LoadAndRunAndDump(
    PjRtClient& client,
    const xla::FunctionalHloRunner::PreprocessingOptions& preproc_options,
    const xla::FunctionalHloRunner::RawCompileOptions& raw_compile_options,
    const xla::FunctionalHloRunner::RunningOptions& running_options,
    absl::string_view hlo_file, InputFormat input_format,
    std::string dump_output_to = "", int task_id = 0, int num_nodes = 1,
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store = nullptr,
    std::minstd_rand0* engine = nullptr);

// Loads an HLO module from hlo_file according to input_format and run it.
// The HLO module is run with the provided arguments if the arguments map is
// not empty. Otherwise, use arguments from the HLO file or fake arguments.
// The hlo file might be a HLO snapshot and thus contain arguments, otherwise
// it is run with fake arguments.
absl::StatusOr<PerDeviceLiteralVecType> LoadAndRun(
    PjRtClient& client, const PreprocessingOptions& preproc_options,
    const CompileOptions& compile_options,
    const RunningOptions& running_options, absl::string_view hlo_file,
    InputFormat input_format, const PerDeviceLiteralVecType& arguments = {},
    std::minstd_rand0* engine = nullptr);

// Loads an HLO module from hlo_file according to input_format and compiles it.
// The compiled executable is dumped to the specified path if the path is not
// empty.
absl::Status LoadAndCompileAndDump(
    PjRtClient& client,
    const xla::FunctionalHloRunner::PreprocessingOptions& preproc_options,
    const xla::FunctionalHloRunner::RawCompileOptions& raw_compile_options,
    absl::string_view hlo_file, InputFormat input_format,
    std::string dump_executable_to = "", int task_id = 0, int num_nodes = 1,
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store = nullptr,
    bool use_gpu_count_workaround = true);

// Loads and compiles an HLO for debugging purposes.
//
// This function allows compiling multi-device HLOs on machines with fewer
// devices.
absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> LoadAndCompile(
    PjRtClient& client, const PreprocessingOptions& preproc_options,
    const RawCompileOptions& raw_compile_options, absl::string_view hlo_file,
    InputFormat input_format, int task_id = 0, int num_nodes = 1,
    std::shared_ptr<xla::KeyValueStoreInterface> kv_store = nullptr,
    bool use_gpu_count_workaround = true);

// Compiles and runs the given HLO module with the given arguments for each
// device. The given arguments is a map from device ID to a list of arguments.
// If the arguments map is empty, the HLO module is run with fake arguments.
absl::StatusOr<PerDeviceLiteralVecType> CompileAndRun(
    PjRtClient& client, const PreprocessingOptions& preproc_options,
    const CompileOptions& compile_options,
    const RunningOptions& running_options, HloModule* hlo_module,
    const PerDeviceLiteralVecType& arguments = {},
    std::minstd_rand0* engine = nullptr);

absl::StatusOr<PerDeviceLiteralVecType> CompileAndRun(
    PjRtClient& client, const PreprocessingOptions& preproc_options,
    const CompileOptions& compile_options,
    const RunningOptions& running_options, MaybeOwningMlirModule module,
    const PerDeviceLiteralVecType& arguments = {},
    std::minstd_rand0* engine = nullptr);

// Compiles the HLO module.
absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> Compile(
    PjRtClient& client, HloModule* hlo_module,
    const PreprocessingOptions& preproc_options,
    const CompileOptions& compile_options);

// Ahead-of-time compilation using the PjRtTopologyDescription that's passed
// instead of using the registered topology. This enables reproduction of
// compilation based on captured information.
absl::StatusOr<PjRtExecutableRef> Compile(
    PjRtClient& client, HloModule* hlo_module,
    const PreprocessingOptions& preproc_options,
    const CompileOptions& compile_options,
    const PjRtTopologyDescription& topology);

// Runs the executable.
absl::StatusOr<PerDeviceLiteralVecType> Run(
    PjRtClient& client, PjRtLoadedExecutable* executable,
    const PerDeviceLiteralVecType& arguments,
    const RunningOptions& running_options, std::minstd_rand0* engine = nullptr);

absl::StatusOr<HloModuleAndArguments> LoadHloModuleAndArguments(
    absl::string_view hlo_file, InputFormat input_format);

// Resolves num_replicas and num_partitions by checking the provided values.
// If they are empty (std::nullopt or negative), it tries to infer them from
// `already_loaded_module` if provided, or by loading the module from
// `hlo_file`.
// If they still cannot be resolved, they default to 1.
// `num_nodes` is calculated as `num_replicas * num_partitions`.
absl::StatusOr<ResolveTopologyResult> ResolveTopology(
    std::optional<int> num_replicas, std::optional<int> num_partitions,
    absl::string_view hlo_file = "",
    InputFormat input_format = InputFormat::kText,
    const HloModule* already_loaded_module = nullptr);

// This would ideally be private, but we need it for the implementation of
// MultihostHloRunner.
absl::Status PrepareHloModuleForCompilation(
    HloModule* hlo_module, const DebugOptions& debug_options,
    const PreprocessingOptions& preproc_options);
// This would ideally be private, but we need it for the implementation of
// MultihostHloRunner.
absl::StatusOr<CompileOptions> CompleteCompileOptions(
    const HloModule& hlo_module, CompileOptions compile_options,
    const PreprocessingOptions&);

absl::Status DumpOutput(
    const FunctionalHloRunner::PerDeviceLiteralVecType& output,
    absl::string_view dump_output_to, int task_id,
    OutputFormat output_format = OutputFormat::kText);

// Publishes `fingerprint` in `kv_store` and returns an error if any of the
// other processes published a different fingerprint. All `process_count`
// processes need to call this with the same `key_prefix` and their own
// `process_index`. An empty fingerprint means that it's unknown, in which case
// the check passes.
//
// `Compile` calls this when `verify_executable_fingerprint_across_processes`
// is set. It's only exposed for testing.
absl::Status VerifyExecutableFingerprintAcrossProcesses(
    KeyValueStoreInterface& kv_store, absl::string_view key_prefix,
    int process_index, int process_count, absl::string_view fingerprint,
    absl::Duration timeout);

}  // namespace FunctionalHloRunner

void AddShardingAnnotationsToSpmdPartitionedModule(HloModule* hlo_module);

}  // namespace xla

#endif  // XLA_TOOLS_MULTIHOST_HLO_RUNNER_FUNCTIONAL_HLO_RUNNER_H_
