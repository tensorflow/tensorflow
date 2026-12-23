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

#ifndef XLA_PJRT_PJRT_EXECUTABLE_H_
#define XLA_PJRT_PJRT_EXECUTABLE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "google/protobuf/descriptor.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/client/executable_build_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/compiled_memory_stats.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/executable_metadata.pb.h"
#include "xla/pjrt/proto/execute_options.pb.h"
#include "xla/runtime/device_id.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

class CustomOptions;

class PjRtClient;

// Provides configuration for implementations that support compile and execute
// spanning multiple slices. A slice is a set of devices connected by dedicated
// high speed interconnect. Connectivity between slices is typically over data
// center networks. Concrete implementations of MultiSliceConfig contain
// environment specific information to enable communication between devices on
// different slices. Passed as options during compile and execute.
// Implementations that do not support this are allowed to pass nullptr.
class MultiSliceConfig;

class MultiSliceConfigInterface : public PJRT_MultiSlice_Config {
 public:
  void AddRef() const;
  void DropRef() const;
  bool IsUnique() const;

  static MultiSliceConfigInterface* FromC(PJRT_MultiSlice_Config* c_config) {
    return static_cast<MultiSliceConfigInterface*>(c_config);
  }
  static const MultiSliceConfigInterface* FromC(
      const PJRT_MultiSlice_Config* c_config) {
    return static_cast<const MultiSliceConfigInterface*>(c_config);
  }
  PJRT_MultiSlice_Config* ToCApiPtr() { return this; }
  const PJRT_MultiSlice_Config* ToCApiPtr() const { return this; }

  int32_t NumSlices() const;
  int32_t SliceId() const;
  absl::flat_hash_map<int32_t, int32_t> NumDevicesPerSlice() const;
  std::string Serialize() const;
  absl::StatusOr<std::optional<GlobalDeviceId>> GetSliceLocalDeviceId(
      int64_t multi_slice_device_id) const;

  template <typename T>
  T* down_cast();

  template <typename T>
  const T* down_cast() const;

 protected:
  MultiSliceConfigInterface() = default;
  ~MultiSliceConfigInterface() = default;
  MultiSliceConfigInterface(const MultiSliceConfigInterface&) = delete;
  MultiSliceConfigInterface& operator=(const MultiSliceConfigInterface&) =
      delete;
};

class MultiSliceConfig : public MultiSliceConfigInterface,
                         public tsl::ReferenceCounted<MultiSliceConfig> {
 public:
  using tsl::ReferenceCounted<MultiSliceConfig>::AddRef;
  using tsl::ReferenceCounted<MultiSliceConfig>::DropRef;
  using tsl::ReferenceCounted<MultiSliceConfig>::IsUnique;

  MultiSliceConfig();
  virtual ~MultiSliceConfig();

  // Returns the total number of slices.
  virtual int32_t NumSlices() const = 0;

  // Returns the SliceID at this host - an integer in [0, NumSlices)
  virtual int32_t SliceId() const = 0;

  // Returns the number of devices on each slice indexed by SliceId.
  virtual absl::flat_hash_map<int32_t, int32_t> NumDevicesPerSlice() const = 0;

  // Returns a serialized proto representing MultiSliceConfig.
  virtual std::string Serialize() const = 0;

  // Translates a multi-slice device ID from a DeviceAssignment into a
  // slice-local GlobalDeviceId if the device is on `SliceId()`, or
  // `std::nullopt` if the device is on a non-local slice.
  virtual absl::StatusOr<std::optional<GlobalDeviceId>> GetSliceLocalDeviceId(
      int64_t multi_slice_device_id) const {
    return absl::UnimplementedError("GetSliceLocalDeviceId is not supported.");
  }

 private:
  friend class MultiSliceConfigInterface;
  static const PJRT_MultiSlice_Config_FunctionTable kMultiSliceConfigVtable;
};

template <typename T>
T* MultiSliceConfigInterface::down_cast() {
  if (vtable != &MultiSliceConfig::kMultiSliceConfigVtable) {
    return nullptr;
  }
  auto* cpp_config = static_cast<MultiSliceConfig*>(
      static_cast<PJRT_MultiSlice_Config*>(this));
  return dynamic_cast<T*>(cpp_config);
}

template <typename T>
const T* MultiSliceConfigInterface::down_cast() const {
  if (vtable != &MultiSliceConfig::kMultiSliceConfigVtable) {
    return nullptr;
  }
  auto* cpp_config = static_cast<const MultiSliceConfig*>(
      static_cast<const PJRT_MultiSlice_Config*>(this));
  return dynamic_cast<const T*>(cpp_config);
}

using MultiSliceConfigRef = tsl::RCReference<const MultiSliceConfigInterface>;

struct CompileOptions {
  // The layouts of the arguments that the computation should expect.
  std::optional<std::vector<Shape>> argument_layouts;

  // If true, the supplied computation expects its arguments to be wrapped in a
  // tuple and passed as a single parameter.
  bool parameter_is_tupled_arguments = false;

  // Flattened output indices that should use individual definition events when
  // supported. Other outputs use the primary execute event.
  absl::flat_hash_set<int> individually_defined_output_indices;

  // XLA's compilation time options.
  ExecutableBuildOptions executable_build_options;

  // If true, the executable can be run on any device. May only be true if
  // !executable_build_options.has_device_assignment(), so only applies to
  // single-device executables. Beware: on GPUs, sometimes an executable
  // compiled for one device doesn't run on another.
  bool compile_portable_executable = false;

  // XLA compilation profile version.
  int64_t profile_version = 0;

  // Set multi_slice_config to trigger compilation for DCN connected multi
  // slice operation.
  MultiSliceConfigRef multi_slice_config;
  std::string serialized_multi_slice_config = "";

  void set_multi_slice_config(MultiSliceConfigRef config) {
    multi_slice_config = std::move(config);
  }

  const MultiSliceConfigInterface* get_multi_slice_config() const {
    return multi_slice_config.get();
  }

  // Key-value string pairs, parsed in order to set miscellaneous options,
  // overriding if appropriate.
  using OptionOverride = std::variant<std::string, bool, int64_t, double>;
  using EnvironmentOptionOverrides =
      std::vector<std::pair<std::string, OptionOverride>>;
  EnvironmentOptionOverrides env_option_overrides;

  std::optional<xla::gpu::GpuTargetConfig> gpu_target_config;

  // Allow to modify the input MLIR / XLA program.
  // This is used to run passes on the MLIR parameter without having to clone it
  // first, thus saving memory. Additionally, it allows us to deallocate the
  // MLIR later in the compile, when we don't use it anymore.
  bool allow_in_place_mlir_modification = false;

  // Used to indicate the precision configuration.
  PrecisionConfig::Precision matrix_unit_operand_precision =
      PrecisionConfig::DEFAULT;

  // Applies env_option_overrides to executable_build_options.debug_options().
  absl::Status ApplyAllOptionOverrides();

  // Applies a single option to executable_build_options.debug_options().
  absl::Status ApplyOption(const std::string& key, const OptionOverride& value);

  absl::Status ApplyOptionFromString(
      const tsl::protobuf::FieldDescriptor* field, const std::string& value);

  static absl::StatusOr<EnvironmentOptionOverrides> LoadEnvOptionOverrides(
      const google::protobuf::Map<std::string, xla::OptionOverrideProto>&
          env_option_overrides);

  // Serialize the CompileOptions into a CompileOptionsProto.
  absl::StatusOr<CompileOptionsProto> ToProto() const;

  // Deserialize the CompileOptionsProto into a CompileOptions.
  static absl::StatusOr<CompileOptions> FromProto(
      const CompileOptionsProto& proto);
};

// Returns true if the compilation is an early exit compilation.
bool IsEarlyExitCompilation(const xla::CompileOptions& compile_options);

struct LoadOptions {
  // Origin of the subslice of the target topology to run computation on.
  std::optional<xla::PjRtDeviceDimensions> computation_origin;

  // multi_slice_config to associate with the executable during load of a multi
  // slice operation.
  const MultiSliceConfigInterface* multi_slice_config = nullptr;
};

class ExecuteContext {
 public:
  virtual ~ExecuteContext() = default;
  virtual absl::string_view kind() const { return "base"; }

  ffi::ExecutionContext& ffi_context() { return ffi_context_; }
  const ffi::ExecutionContext& ffi_context() const { return ffi_context_; }

 private:
  // XLA FFI execution context is a mechanism to attach arbitrary user data to
  // a particular call of PjRtLoadedExecutable::Execute and forward it to custom
  // calls implemented as XLA FFI handlers.
  ffi::ExecutionContext ffi_context_;
};

struct PjRtTransferMetadata {
  // May be invalid if
  // ExecuteOptions::use_major_to_minor_data_layout_for_callbacks is true for
  // this execution.
  Shape device_shape;
};

class PjRtChunk;
class CopyToDeviceStream;

struct SendCallback {
  int64_t channel_id;
  // The callback for retrieving the send value. It will be invoked once for
  // each invocation of the corresponding Send op in the HLO program (So it can
  // be invoked multiple times if it is in a loop). Currently there is no
  // guarantee that the callback here will be invoked in the same order as their
  // corresponding HLO Send ops. The callback can also return errors to indicate
  // the execution should fail.
  //
  // IMPORTANT: the implementation might NOT signal the error to the execution,
  // and the execution will run to completion with UNDEFINED DATA returned by
  // the callback. If there is any potential control flow that depends on the
  // value of the returned data, an error return is unsafe.
  //
  // TODO(chky): Currently the callback invocation order may not be consistent
  // with the HLO send op invocation order, due to limitations in some PjRt
  // implementation. Consider making it strictly the same order as HLO program.
  std::function<absl::Status(const PjRtTransferMetadata& metadata,
                             PjRtChunk chunk, size_t total_size_in_bytes,
                             bool done)>
      callback;
};

struct RecvCallback {
  int64_t channel_id;
  // The callback for feeding the recv value. It will be invoked once for each
  // invocation of the corresponding Recv op in the HLO program (So it can be
  // invoked multiple times if it is in a loop). Currently there is no
  // guarantee that the callback here will be invoked in the same order as their
  // corresponding HLO Recv ops.
  std::function<void(const PjRtTransferMetadata& metadata,
                     std::unique_ptr<CopyToDeviceStream> stream)>
      callback;
};

struct HloOutputCallback {
  int64_t callback_id;
  int num_operands;
  // The callback for receiving reconstructed HLO output literals.
  //
  // Arguments:
  // - replica_id: The ID of the replica this output corresponds to.
  // - partition_id: The ID of the manual partition.
  // - literals: The reconstructed tensor values produced by the HLO
  // instruction.
  //             Missing operands are represented by nullptr.
  std::function<void(int64_t replica_id, int64_t partition_id,
                     absl::Span<std::shared_ptr<const Literal> const> literals)>
      callback;
};

struct ExecuteOptions {
  // If non-zero, identifies this execution as part of a potentially
  // multi-device launch. This can be used to detect scheduling errors, e.g. if
  // multi-host programs are launched in different orders on different hosts,
  // the launch IDs may be used by the runtime to detect the mismatch.
  int32_t launch_id = 0;
  // If non-null, an opaque context passed to an execution that may be used to
  // supply additional arguments to a derived class of PjRtExecutable. It is
  // a caller responsibility to ensure that the context is valid for the
  // duration of the execution.
  const ExecuteContext* context = nullptr;
  // If true, check that the PjRtBuffer argument shapes match the compiled
  // shapes. Otherwise, any shape with the right size on device may be passed.
  bool strict_shape_checking = false;

  // Set multi_slice_config when the computation spans multiple slices. The
  // config should match what was used during compilation to generate this
  // executable.
  const MultiSliceConfigInterface* multi_slice_config = nullptr;

  // The send/recv callbacks for PjRt execution. The first level span is for
  // multi-device parallel execution, the second level vector contains the
  // callbacks for all send/recv ops in the executable. These callbacks can be
  // stateful and the user code is responsible for managing the states here.
  // These callbacks must outlive the execution.
  absl::Span<const std::vector<SendCallback>> send_callbacks;
  absl::Span<const std::vector<RecvCallback>> recv_callbacks;
  // The HLO output callbacks for PjRt execution. These callbacks are used to
  // receive reconstructed HLO instruction output literals. Unlike send/recv
  // callbacks, this is a flat span since a single callback instance handles
  // invocations across all replicas and partitions, with the `replica_id` and
  // `partition_id` passed directly as arguments. These callbacks must outlive
  // the execution.
  absl::Span<const HloOutputCallback> hlo_output_callbacks;

  // If true, send callbacks are passed PjRtChunks in major-to-minor layout, and
  // recv functions should pass major-to-minor chunks to
  // CopyToDeviceStream::AddChunk.
  //
  // If false, send callbacks are passed PjRtChunks in the on-device layout
  // specified in the PjRtTransferMetadata, and recv functions should similarly
  // pass device-layout chunks to CopyToDeviceStream::AddChunk.
  bool use_major_to_minor_data_layout_for_callbacks = false;

  // The `execution_mode` decides whether the execution will be invoked in the
  // caller thread or launched to a separate thread. By default, the
  // implementation may choose either strategy or use a heuristic to decide.
  // Currently it is only applied to CPU implementations
  enum class ExecutionMode { kDefault = 0, kSynchronous, kAsynchronous };
  ExecutionMode execution_mode = ExecutionMode::kDefault;

  // If not null, measure the execution profile and store it.
  ExecutionProfile* execution_profile = nullptr;

  // A set of indices denoting the input buffers that should not be donated.
  // An input buffer may be non-donable, for example, if it is referenced more
  // than once. Since such runtime information is not available at compile time,
  // the compiler might mark the input as `may-alias`, which could lead PjRt to
  // donate the input buffer when it should not. By defining this set of
  // indices, a higher-level PjRt caller can instruct PjRtClient not to donate
  // specific input buffers.
  absl::flat_hash_set<int> non_donatable_input_indices;

  // Execution stream ID identifies the series of executions that must be
  // executed in program order.  Executions with different execution stream IDs
  // may be executed in any order and concurrently.
  int64_t execution_stream_id = 0;

  // If non-null, per-execution custom options passed to the runtime.
  std::shared_ptr<const CustomOptions> custom_options;

  // The `call_location` field is used to pass down call site location
  // information from higher-level frameworks like JAX and PyTorch to the PJRT
  // plugin. This field stores the source location (e.g., file:line) of the
  // Python code that triggered the execution of this compiled program. This
  // differs from the source location metadata stored in `OpMetadata`, which
  // refers to the origin of individual operations within the HLO module.
  // The plugin can use `call_location` for debugging and error reporting,
  // allowing users to pinpoint which program execution led to an issue.
  // The `call_location` pointer is owned by the caller and must point to a
  // null-terminated string. It is only valid for the duration of the C API
  // call. The plugin must copy the string if it needs to be stored.
  std::string call_location = "";

  // The latest known incarnation ids for all alive tasks, keyed by task id.
  absl::flat_hash_map<int, IncarnationId> incarnations;

  // The PRNG seed to use for execution. A seed of 0 means that the seed is not
  // set and that the default seed (usually random) should be used.
  int64_t seed = 0;

  // If true, use arena allocation for output buffers. When this is true, a
  // single device buffer is allocated for all output buffers, and each output
  // buffer is a sub-buffer of the arena. The allocated arena will be released
  // only after all the sub-buffers are deleted.
  bool use_output_arena = false;

  absl::StatusOr<ExecuteOptionsProto> ToProto() const;
  static absl::StatusOr<ExecuteOptions> FromProto(
      const ExecuteOptionsProto& proto);

  // Pretty-printing for ExecutionMode enum.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const ExecutionMode& mode) {
    absl::Format(&sink, "%s", [&] {
      switch (mode) {
        case ExecutionMode::kDefault:
          return "default";
        case ExecutionMode::kSynchronous:
          return "synchronous";
        case ExecutionMode::kAsynchronous:
          return "asynchronous";
      }
    }());
  }
};

class PjRtExecutable;
class PjRtExecutableInterface;
using PjRtExecutableRef = tsl::RCReference<PjRtExecutableInterface>;

class PjRtExecutableInterface : public PJRT_Executable {
 public:
  void AddRef();
  void DropRef();

  static PjRtExecutableInterface* FromC(PJRT_Executable* c_executable) {
    return static_cast<PjRtExecutableInterface*>(c_executable);
  }
  static const PjRtExecutableInterface* FromC(
      const PJRT_Executable* c_executable) {
    return static_cast<const PjRtExecutableInterface*>(c_executable);
  }
  PJRT_Executable* ToCApiPtr() { return this; }
  const PJRT_Executable* ToCApiPtr() const { return this; }

  int num_replicas() const;
  int num_partitions() const;
  int64_t SizeOfGeneratedCodeInBytes() const;
  absl::string_view name() const;
  absl::StatusOr<std::shared_ptr<HloModule>> GetHloModule() const;
  absl::StatusOr<std::vector<std::shared_ptr<HloModule>>> GetHloModules() const;
  std::optional<HloModuleProto> GetUnoptimizedHloModule() const;
  absl::StatusOr<std::vector<Shape>> GetOutputShapes() const;
  absl::StatusOr<std::vector<std::vector<PrimitiveType>>>
  GetOutputElementTypes() const;
  absl::StatusOr<std::vector<std::vector<DimensionVector>>>
  GetOutputDimensions() const;
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetParameterLayouts() const;
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetOutputLayouts() const;
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const;
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const;
  std::optional<std::vector<OpSharding>> GetParameterShardings() const;
  std::optional<std::vector<OpSharding>> GetOutputShardings() const;
  absl::StatusOr<CompiledMemoryStats> GetCompiledMemoryStats() const;
  absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
  GetCostAnalysis() const;
  absl::StatusOr<std::string> SerializeExecutable() const;
  absl::StatusOr<std::unique_ptr<PjRtExecutableAbiVersion>> GetAbiVersion()
      const;
  absl::StatusOr<std::string> FingerprintExecutable() const;
  absl::StatusOr<struct CompileOptions> GetCompileOptions() const;

  template <typename T>
  T* down_cast();

  template <typename T>
  const T* down_cast() const;

 protected:
  PjRtExecutableInterface() = default;
  ~PjRtExecutableInterface() = default;
  PjRtExecutableInterface(const PjRtExecutableInterface&) = delete;
  PjRtExecutableInterface& operator=(const PjRtExecutableInterface&) = delete;
};

class PjRtExecutable : public PjRtExecutableInterface,
                       public tsl::ReferenceCounted<PjRtExecutable> {
 public:
  using tsl::ReferenceCounted<PjRtExecutable>::AddRef;
  using tsl::ReferenceCounted<PjRtExecutable>::DropRef;

  PjRtExecutable();
  virtual ~PjRtExecutable();

  virtual int num_replicas() const = 0;

  virtual int num_partitions() const = 0;

  virtual int64_t SizeOfGeneratedCodeInBytes() const = 0;

  // Unique name for this executable, e.g., HloModule name.
  virtual absl::string_view name() const = 0;

  // Return HloModule (optimized).
  virtual absl::StatusOr<std::shared_ptr<HloModule>> GetHloModule() const {
    return absl::UnimplementedError("GetHloModule is not implemented");
  }

  // Return an array of HloModule (optimized) per partition.
  virtual absl::StatusOr<std::vector<std::shared_ptr<HloModule>>>
  GetHloModules() const;

  // Unoptimized hlo module.
  virtual std::optional<HloModuleProto> GetUnoptimizedHloModule() const {
    return std::nullopt;
  }

  // Returns an output Shape per program, the size should be equal to
  // `GetHloModules()`.
  virtual absl::StatusOr<std::vector<Shape>> GetOutputShapes() const;

  // Returns a list of element types for each output, the size of the outer list
  // should be equal to `GetHloModules()`.
  virtual absl::StatusOr<std::vector<std::vector<PrimitiveType>>>
  GetOutputElementTypes() const;

  // Returns a list of dimensions for each output, the size of the outer list
  // should be equal to `GetHloModules()`.
  virtual absl::StatusOr<std::vector<std::vector<DimensionVector>>>
  GetOutputDimensions() const;

  // Returns the layout of each input parameter.
  virtual absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetParameterLayouts() const;

  // Returns the layout of each output.
  virtual absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetOutputLayouts() const;

  // Returns a list of lists of memory kind strings for parameter. The returned
  // value is `[num_programs, num_parameters]`. The size of the outer list
  // should be equal to `GetHloModules()`. Under SPMD, one can use
  // `GetParameterMemoryKinds().front()`.
  virtual absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const = 0;

  // Returns a list of lists of memory kind strings for output. The returned
  // value is `[num_programs, num_output]`. The size of the outer list should be
  // equal to `GetHloModules()`. Under SPMD, one can use
  // `GetOutputMemoryKinds().front()`.
  virtual absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const = 0;

  // Returns a list of parameter OpSharding protos.
  virtual std::optional<std::vector<OpSharding>> GetParameterShardings() const;

  // Returns a list of output OpSharding protos.
  virtual std::optional<std::vector<OpSharding>> GetOutputShardings() const;

  // Return memory stats that allow callers to estimate device memory usage
  // when running this executable.
  virtual absl::StatusOr<CompiledMemoryStats> GetCompiledMemoryStats() const {
    return absl::UnimplementedError(
        "GetCompiledMemoryStats is not implemented.");
  }

  // Returns named values for cost properties of this executable (such as
  // operations, size of input/outputs, and run time estimate). Properties may
  // differ for different platforms.
  virtual absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
  GetCostAnalysis() const {
    return absl::UnimplementedError("GetCostAnalysis is not implemented.");
  }

  // Serialize this executable into a string and return the value.
  virtual absl::StatusOr<std::string> SerializeExecutable() const {
    return absl::UnimplementedError("SerializeExecutable is not implemented.");
  }

  virtual absl::StatusOr<std::unique_ptr<PjRtExecutableAbiVersion>>
  GetAbiVersion() const {
    return absl::UnimplementedError("GetAbiVersion is not implemented.");
  }

  // Return a fingerprint of this executable.
  virtual absl::StatusOr<std::string> FingerprintExecutable() const {
    return absl::UnimplementedError(
        "FingerprintExecutable is not implemented.");
  }

  virtual absl::StatusOr<struct CompileOptions> GetCompileOptions() const {
    return absl::UnimplementedError("GetCompileOptions is not implemented.");
  }

 private:
  friend class PjRtExecutableInterface;
  using CApiDtor = void (*)(void*);
  struct UserData {
    void* data;
    CApiDtor dtor;
  };
  static void* GetOrCreateUserDataImpl(PJRT_Executable* executable,
                                       const void* key,
                                       void* (*create)(PJRT_Executable*),
                                       CApiDtor dtor);
  static const PJRT_Executable_FunctionTable kExecutableVtable;

  mutable absl::Mutex user_data_mu_;
  std::vector<std::pair<const void*, UserData>> user_data_
      ABSL_GUARDED_BY(user_data_mu_);
};

template <typename T>
T* PjRtExecutableInterface::down_cast() {
  if (vtable != &PjRtExecutable::kExecutableVtable) {
    return nullptr;
  }
  auto* cpp_exec =
      static_cast<PjRtExecutable*>(static_cast<PJRT_Executable*>(this));
  return dynamic_cast<T*>(cpp_exec);
}

template <typename T>
const T* PjRtExecutableInterface::down_cast() const {
  if (vtable != &PjRtExecutable::kExecutableVtable) {
    return nullptr;
  }
  auto* cpp_exec = static_cast<const PjRtExecutable*>(
      static_cast<const PJRT_Executable*>(this));
  return dynamic_cast<const T*>(cpp_exec);
}

class PjRtExecutableUtil {
 public:
  static absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
  RunHloCostAnalysis(const PjRtExecutable& executable,
                     HloCostAnalysis* hlo_cost_analysis);

  static absl::StatusOr<absl::flat_hash_map<std::string, PjRtValueType>>
  RunHloCostAnalysis(
      const std::vector<std::shared_ptr<xla::HloModule>>& hlo_modules,
      HloCostAnalysis* hlo_cost_analysis);
};

}  // namespace xla

#endif  // XLA_PJRT_PJRT_EXECUTABLE_H_
