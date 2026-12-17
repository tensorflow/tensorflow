/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_RUNTIME_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_THUNK_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/command_buffer_requests.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/ffi_kernel_registry.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/runtime/thunk_kind.pb.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/util/unique_any.h"
#include "xla/util.h"

namespace xla {
class CustomOptions;
}  // namespace xla

namespace xla::gpu {

// Thunk acts as the bridge between IrEmitter and GpuExecutable. It stores the
// metadata IrEmitter generates for GpuExecutable to invoke an HloInstruction.
//
// Thunk provides the Initialize and ExecuteOnStream interface for GpuExecutable
// to initialize and execute the invocation respectively. Its subclasses are
// supposed to override these interfaces to launch a generated kernel or call an
// external library function (such as operations in cuBLAS).
//
// Thunks have three execution stages:
//
// (1) Prepare: at this stage Thunk can request shared resources required at run
//     time, i.e. collective thunks request collective cliques. Executable(s)
//     will coordinate resource acquisition.
//
// (2) Initialize: at this stage Thunk must initialize all internal state
//     required for execution, maybe using resources requested at prepare stage.
//
// (3) Execute: at this stage Thunk must launch "work" on underlying device
//     using given stream, and it's expected that all expensive initialization
//     is completed at earlier stages.
//
// This is thread-compatible. Thunk implementation should expect that it will be
// called concurrently from multiple threads, for different run ids and for
// different devices (stream executors). For partitioned XLA programs the
// expectation is that all local participants execute simultaneously on
// different threads and coordinate resource acquisition via rendezvous.
class Thunk {
 public:
  using BufferUses = absl::InlinedVector<BufferUse, 4>;
  using ResourceUses = absl::InlinedVector<ResourceUse, 1>;

  enum Kind {
    // # go/keep-sorted start
    kAllGather,
    kAllReduce,
    kAllToAll,
    kAsyncDone,
    kAsyncStart,
    kBuffersDebugChecksum,
    kBuffersDebugFloatCheck,
    kCollectiveBroadcast,
    kCollectiveKernel,
    kCollectiveMetadata,
    kCollectivePermute,
    kCollectiveReduce,
    kCommand,
    kCommandBuffer,
    kConditional,
    kConvolution,
    kConvolutionReorder,
    kCopy,
    kCuDnn,
    kCublasLtMatmul,
    kCustomCall,
    kCustomKernel,
    kDynamicSliceFusion,
    kFft,
    kGemm,
    kGroup,
    kHostExecuteDone,
    kHostExecuteStart,
    kHostRecv,
    kHostRecvDone,
    kHostSend,
    kHostSendDone,
    kInfeed,
    kKernel,
    kMemset32BitValue,
    kMemzero,
    kNorm,
    kOutfeed,
    kPartitionId,
    kRaggedAllToAll,
    kRecv,
    kReduceScatter,
    kReplicaId,
    kRngGetAndUpdateState,
    kRngSeed,
    kSend,
    kSequential,
    kTriangularSolve,
    kWhile
    // go/keep-sorted end
  };

  static ThunkKindProto KindToProto(Kind kind);
  static absl::StatusOr<Thunk::Kind> KindFromProto(ThunkKindProto kind);

  // TODO(ezhulenev): This should become a part of StreamExecutor library, but
  // for now we keep it here as a Thunk implementation detail. It's not yet
  // clear what else should become a part of "executable source", we likely
  // need to keep some information about available symbols and signatures.
  struct ExecutableSource {
    static const BinaryMap& EmptyDnnCompiledGraphs();

    absl::string_view text;            // PTX for NVIDIA backend
    absl::Span<const uint8_t> binary;  // CUBIN for NVIDIA backends
    // Serialized cuDNN graphs keyed by fingerprint. Not owned; defaults to an
    // empty map.
    const BinaryMap* absl_nonnull dnn_compiled_graphs =
        &EmptyDnnCompiledGraphs();
  };

  // Metadata associated with a Thunk,
  // including profiling and stream execution info.
  struct ThunkInfo {
    ThunkInfo() = default;  // Disable implicit constructors.

    // Deserializes a ThunkInfo from a ThunkInfoProto.
    // Returns an error if the proto is invalid.
    static absl::StatusOr<Thunk::ThunkInfo> FromProto(
        const ThunkInfoProto& proto);

    static ThunkInfo WithProfileAnnotation(const HloInstruction* instr,
                                           ThunkId thunk_id);

    std::string profile_annotation;

    ThunkId thunk_id = ThunkId{0};
    // Only used in kConcurrentRegions mode to determine dependencies between
    // thunks. See Thunk::concurrent_region_id() for more details.
    std::optional<int64_t> concurrent_region_id;

    // Serializes a ThunkInfo to a ThunkInfoProto.
    ThunkInfoProto ToProto() const;
  };

  //===--------------------------------------------------------------------===//
  // ExecutionScopedState
  //===--------------------------------------------------------------------===//

  // Thunks themself instantiated once per XLA program (GpuExecutable), and the
  // same Thunk is reused for all concurrent executions. Thunks state is shared
  // between all concurrently executing XLA programs (and must be carefully
  // synchronized). `ExecutionScopedState` is a container that allows thunks to
  // put an arbitrary state that will have an execution scope, i.e. it will be
  // automatically destroyed when GpuExecutable finishes execution. This allows
  // thunks to pass arbitrary state between stages (from prepare to initialize
  // and then to execute), without having to create a globally synchronized map
  // and it also guarantees correct state life time, as leaving state in a map
  // might lead to "leaks", as the map will be destroyed only when the
  // executable is destroyed. It also thread-safe by construction as all thunks
  // for a GPU program run sequentially from a single thread.
  using ExecutionScopedState = absl::flat_hash_map<ThunkId, tsl::UniqueAny>;

  //===--------------------------------------------------------------------===//
  // PrepareParams
  //===--------------------------------------------------------------------===//

  // Parameters passed to Prepare. At thunk prepare time we do not launch any
  // work or do any expensive initialization and only pass resource requirements
  // back to executable, i.e. request collective cliques required at run time.
  struct PrepareParams {
    PrepareParams(se::StreamExecutor* absl_nonnull executor,
                  const BufferAllocations* absl_nonnull buffer_allocations,
                  CommandBufferRequests* absl_nonnull command_buffer_requests,
                  FfiKernelRegistry* absl_nonnull ffi_kernel_registry)
        : executor(executor),
          buffer_allocations(buffer_allocations),
          command_buffer_requests(command_buffer_requests),
          ffi_kernel_registry(ffi_kernel_registry) {}

    PrepareParams(const CollectiveParams* collective_params,
                  CollectiveCliqueRequests* collective_clique_requests,
                  CollectiveMemoryRequests* collective_memory_requests,
                  se::StreamExecutor* absl_nonnull executor,
                  const BufferAllocations* absl_nonnull buffer_allocations,
                  ExecutionScopedState* execution_scoped_state,
                  const CustomOptions* custom_options,
                  CommandBufferRequests* absl_nonnull command_buffer_requests,
                  FfiKernelRegistry* absl_nonnull ffi_kernel_registry)
        : collective_params(collective_params),
          collective_clique_requests(collective_clique_requests),
          collective_memory_requests(collective_memory_requests),
          executor(executor),
          buffer_allocations(buffer_allocations),
          execution_scoped_state(execution_scoped_state),
          custom_options(custom_options),
          command_buffer_requests(command_buffer_requests),
          ffi_kernel_registry(ffi_kernel_registry) {}

    // Parameters for executing collective operations.
    const CollectiveParams* collective_params = nullptr;
    // Clique requests for preparing collective communicators.
    CollectiveCliqueRequests* collective_clique_requests = nullptr;
    // Collective memory requests for preparing symmetric allocations.
    CollectiveMemoryRequests* collective_memory_requests = nullptr;

    // Stream executor for the thunk.
    se::StreamExecutor* absl_nonnull executor;
    // Buffer allocations for the thunk.
    const BufferAllocations* absl_nonnull buffer_allocations;
    // Execution scoped state shared between prepare, initialize and execute.
    ExecutionScopedState* execution_scoped_state = nullptr;

    // Per-execution custom options.
    const CustomOptions* custom_options = nullptr;

    // Command buffer execution requests configured during prepare.
    CommandBufferRequests* absl_nonnull command_buffer_requests;

    // Executable-scoped registry of FFI device kernels.
    FfiKernelRegistry* absl_nonnull ffi_kernel_registry;
  };

  //===--------------------------------------------------------------------===//
  // InitializeParams
  //===--------------------------------------------------------------------===//

  // Parameters passed to Initialize. At thunk initialization time we do not
  // launch any "work" on device and only initialize thunks for execution, i.e.
  // we pre-load kernels on device and instantiate all command buffers.
  struct InitializeParams {
    InitializeParams(
        const CommandBufferRequests* absl_nonnull command_buffer_requests,
        FfiKernelRegistry* absl_nonnull ffi_kernel_registry)
        : command_buffer_requests(command_buffer_requests),
          ffi_kernel_registry(ffi_kernel_registry) {}

    InitializeParams(
        se::StreamExecutor* executor, ExecutableSource src,
        const BufferAllocations* buffer_allocations, se::Stream* stream,
        se::Stream* command_buffer_trace_stream,
        const CommandBufferRequests* absl_nonnull command_buffer_requests,
        FfiKernelRegistry* absl_nonnull ffi_kernel_registry)
        : executor(executor),
          src(std::move(src)),
          buffer_allocations(buffer_allocations),
          stream(stream),
          command_buffer_trace_stream(command_buffer_trace_stream),
          command_buffer_requests(command_buffer_requests),
          ffi_kernel_registry(ffi_kernel_registry) {}

    InitializeParams(
        se::StreamExecutor* executor, ExecutableSource src,
        const BufferAllocations* buffer_allocations, se::Stream* stream,
        se::Stream* command_buffer_trace_stream,
        CollectiveParams* collective_params,
        CollectiveCliques* collective_cliques,
        CollectiveMemory* collective_memory,
        const CustomOptions* custom_options,
        const ffi::ExecutionContext* ffi_execution_context,
        int local_device_count, ExecutionScopedState* execution_scoped_state,
        std::optional<absl::Span<const BufferAllocation::Index>>
            persistent_alloc_indices,
        const CommandBufferRequests* absl_nonnull command_buffer_requests,
        FfiKernelRegistry* absl_nonnull ffi_kernel_registry)
        : executor(executor),
          src(std::move(src)),
          buffer_allocations(buffer_allocations),
          stream(stream),
          command_buffer_trace_stream(command_buffer_trace_stream),
          collective_params(collective_params),
          collective_cliques(collective_cliques),
          collective_memory(collective_memory),
          custom_options(custom_options),
          ffi_execution_context(ffi_execution_context),
          local_device_count(local_device_count),
          execution_scoped_state(execution_scoped_state),
          persistent_alloc_indices(persistent_alloc_indices),
          command_buffer_requests(command_buffer_requests),
          ffi_kernel_registry(ffi_kernel_registry) {}

    se::StreamExecutor* executor = nullptr;
    ExecutableSource src;

    const BufferAllocations* buffer_allocations = nullptr;

    // Main compute stream that will be used, passed via `ExecuteParams` to
    // `ExecuteOnStream`. It can be used to initialize on-device "state" (i.e.
    // various control structures) at command buffer recording time (we use it
    // to initialize NCCL execution plans on device when we trace NCCL
    // operations into command buffers);
    se::Stream* stream = nullptr;

    // Auxiliary stream for tracing command buffers. We use a separate stream to
    // avoid accidental tracing of unrelated activities on a main stream.
    se::Stream* command_buffer_trace_stream = nullptr;

    // Parameters for executing collective operations.
    CollectiveParams* collective_params = nullptr;

    // Collective cliques acquired based on clique requests.
    CollectiveCliques* collective_cliques = nullptr;

    // Collective memory acquired based on memory requests.
    CollectiveMemory* collective_memory = nullptr;

    // Per-execution custom options.
    const CustomOptions* custom_options = nullptr;

    // XLA FFI execution context.
    const ffi::ExecutionContext* ffi_execution_context = nullptr;

    // Total local device count.
    int local_device_count = 0;

    // Execution scoped state shared between prepare, initialize and execute.
    ExecutionScopedState* execution_scoped_state = nullptr;

    // Optional allocation indices whose device addresses are stable for this
    // execution. The value is absent only while the allocation address policy
    // is undecided (e.g. during the VA remapping profiling window); when
    // absent, command buffer lowering is disabled for this step and
    // CommandBufferThunk executes its fallback thunk sequence instead.
    // Producers must pass a valid - possibly empty - span once the policy is
    // decided. Once present, the allocation indices must remain unchanged;
    // consumers may rely on this invariant without revalidating the vector on
    // each step.
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices = std::nullopt;

    // Command buffer execution requests collected during prepare.
    const CommandBufferRequests* absl_nonnull command_buffer_requests;

    // Executable-scoped registry of FFI device kernels.
    FfiKernelRegistry* absl_nonnull ffi_kernel_registry;

    // Backend-pooled streams leased for locality-domain execution. Command
    // buffers use these same stream identities during initialization and
    // execution so child graphs are never recorded on an ordinary stream.
    absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
        locality_domain_streams;
  };

  //===--------------------------------------------------------------------===//
  // ExecuteParams
  //===--------------------------------------------------------------------===//

  // Parameters passed to ExecuteOnStream. ExecuteOnStream is responsible for
  // launching "work" on device, i.e. it launches kernels, executes command
  // buffers and calls into libraries (cuBLAS, cuDNN etc.).
  struct ExecuteParams {
    // Constructs execute parameters from an executable run options. Return
    // error if run options are misconfigured.
    static ExecuteParams Create(
        const ServiceExecutableRunOptions& run_options,
        const BufferAllocations& buffer_allocations, se::Stream* stream,
        se::Stream* command_buffer_trace_stream,
        CollectiveParams* collective_params,
        CollectiveCliques* collective_cliques,
        CollectiveMemory* collective_memory,
        std::vector<se::Stream*> additional_compute_streams = {},
        ExecutionScopedState* execution_scoped_state = nullptr,
        std::optional<absl::Span<const BufferAllocation::Index>>
            persistent_alloc_indices = std::nullopt,
        absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
            locality_domain_streams = {});

    // Constructs execute parameters from an existing parameters but with
    // different buffer allocations.
    static ExecuteParams CloneWithNewAllocations(
        const ExecuteParams& params,
        const BufferAllocations& buffer_allocations);

    // Creates a clone of *this parameters with a new compute stream.
    ExecuteParams WithComputeStream(se::Stream* stream) const;

    const BufferAllocations* buffer_allocations;  // never null

    // Main compute stream on which thunks launch operations.
    se::Stream* stream;

    // Auxiliary stream for tracing command buffers. We use a separate stream to
    // avoid accidental tracing of unrelated activities on a main stream.
    se::Stream* command_buffer_trace_stream;

    // Parameters for executing collective operations.
    CollectiveParams* collective_params;

    // Collective cliques acquired based on resource requests.
    CollectiveCliques* collective_cliques;

    // Collective memory acquired based on memory requests.
    CollectiveMemory* collective_memory;

    // Streams for moving data between host and device.
    se::Stream* device_to_host_stream;
    se::Stream* host_to_device_stream;

    // Send/Recv callbacks passed to XLA from PjRt.
    SendDeviceMemoryFunction* send_device_memory_function;
    RecvDeviceMemoryFunction* recv_device_memory_function;

    // Per-execution custom options.
    const CustomOptions* custom_options;

    // XLA FFI execution context.
    const ffi::ExecutionContext* ffi_execution_context;

    // Additional compute streams on which thunks can launch operations.
    std::vector<se::Stream*> additional_compute_streams;

    // Backend-pooled leased streams indexed by locality domain.
    absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
        locality_domain_streams;

    // Execution scoped state shared between prepare, initialize and execute.
    ExecutionScopedState* execution_scoped_state = nullptr;

    LaunchOrdering* launch_ordering = nullptr;

    // Event the thunk records on its launch on stream, null without ordering.
    absl::StatusOr<stream_executor::Event*> TakeLaunchEvent(
        const Thunk* thunk, stream_executor::Stream* stream) const;

    bool mock_collectives = false;
    int64_t execution_id = 0;

    uint64_t rng_seed = 0;

    // Optional allocation indices whose device addresses are stable for this
    // execution. The value is absent only while the allocation address policy
    // is undecided (e.g. during the VA remapping profiling window); when
    // absent, command buffer lowering is disabled for this step and
    // CommandBufferThunk executes its fallback thunk sequence instead.
    // Producers must pass a valid - possibly empty - span once the policy is
    // decided. Once present, the allocation indices must remain unchanged;
    // consumers may rely on this invariant without revalidating the vector on
    // each step.
    std::optional<absl::Span<const BufferAllocation::Index>>
        persistent_alloc_indices = std::nullopt;

   private:
    friend class CommandBufferThunk;

    ExecuteParams(const BufferAllocations* buffer_allocations,
                  se::Stream* stream, se::Stream* command_buffer_trace_stream,
                  CollectiveParams* collective_params,
                  CollectiveCliques* collective_cliques,
                  CollectiveMemory* collective_memory,
                  se::Stream* device_to_host_stream,
                  se::Stream* host_to_device_stream,
                  SendDeviceMemoryFunction* send_device_memory_function,
                  RecvDeviceMemoryFunction* recv_device_memory_function,
                  const CustomOptions* custom_options,
                  const ffi::ExecutionContext* ffi_execution_context,
                  std::vector<se::Stream*> additional_compute_streams = {},
                  ExecutionScopedState* execution_scoped_state = nullptr,
                  bool mock_collectives = false, int64_t execution_id = 0,
                  uint64_t rng_seed = 0,
                  std::optional<absl::Span<const BufferAllocation::Index>>
                      persistent_alloc_indices = std::nullopt,
                  absl::flat_hash_map<LocalityDomainStreamId, se::Stream*>
                      locality_domain_streams = {});
  };

  //===--------------------------------------------------------------------===//

  Thunk(Kind kind, ThunkInfo thunk_info)
      : kind_(kind), thunk_info_(std::move(thunk_info)) {}
  virtual ~Thunk() = default;
  Thunk(const Thunk&) = delete;
  Thunk& operator=(const Thunk&) = delete;

  virtual std::string ToString(int indent) const { return ""; }
  Kind kind() const { return kind_; }
  absl::string_view profile_annotation() const {
    return thunk_info_.profile_annotation;
  }
  const ThunkInfo& thunk_info() const { return thunk_info_; }

  // Prepares thunk for execution.
  //
  // This may be called multiple times. Its main purpose is to pass resource
  // requests up to the parent executable so it can acquire them before
  // initialization and execution.
  virtual absl::Status Prepare(const PrepareParams& params) {
    return absl::OkStatus();
  }

  // Initializes thunk for execution.
  //
  // This may be called multiple times. Its main purpose is to give us a chance
  // to do initialization outside of ExecuteOnStream() so that the
  // time spent initializing doesn't count towards our execution profile.
  //
  // Precondition: Prepare(initialize_params) has been called.
  virtual absl::Status Initialize(const InitializeParams& params) {
    return absl::OkStatus();
  }

  // Executes thunk on the given stream. This method must be called after
  // Initialize and can be called multiple times over Thunk's lifetime.
  //
  // Precondition: Initialize(initialize_params) has been called.
  virtual absl::Status ExecuteOnStream(const ExecuteParams& params) = 0;

  // Returns device buffers used by the thunk.
  //
  // The order of the buffers in returned vector is consistent across calls.
  //
  // Buffer uses do not include buffers that might be used by nested thunks,
  // they must be collected separately by walking the nested thunks using `Walk`
  // API.
  virtual BufferUses buffer_uses() const = 0;

  // Returns resources used by this thunk.
  //
  // The order of the resources in returned vector is consistent across calls.
  //
  // Resource uses do not include resources that might be used by nested thunks,
  // they must be collected separately by walking the nested thunks using `Walk`
  // API.
  virtual ResourceUses resource_uses() const { return {}; }

  static absl::string_view KindToString(Thunk::Kind kind);

  template <typename Sink>
  friend void AbslStringify(Sink& sink, Kind kind) {
    sink.Append(KindToString(kind));
  }

  // Returns `true` if this thunk requires inter-GPU communication.
  bool IsCollective() const;

  // Return type for `Walk` callbacks. All callbacks must return `void` or all
  // must return `absl::Status`.
  template <typename Arg, typename... Fs>
    requires((std::is_void_v<std::invoke_result_t<Fs, Arg>> && ...) ||
             (std::is_same_v<std::invoke_result_t<Fs, Arg>, absl::Status> &&
              ...))
  using WalkResult = std::common_type_t<std::invoke_result_t<Fs, Arg>...>;

  // Recursively walks all the thunks nested inside *this one and calls the
  // user-provided callback on every thunk. Always starts traversal with *this,
  // and traverses thunks in DFS order.
  template <typename F>
  WalkResult<Thunk*, F> Walk(F&& callback);
  template <typename F>
  WalkResult<const Thunk*, F> Walk(F&& callback) const;

  // Recursively walks all thunks in DFS order. Calls `pre_order` before
  // visiting nested thunks and `post_order` after visiting them.
  template <typename PreOrder, typename PostOrder>
  WalkResult<Thunk*, PreOrder, PostOrder> Walk(PreOrder&& pre_order,
                                               PostOrder&& post_order);
  template <typename PreOrder, typename PostOrder>
  WalkResult<const Thunk*, PreOrder, PostOrder> Walk(
      PreOrder&& pre_order, PostOrder&& post_order) const;

  // Recursively applies transformation to all nested thunks inside *this one.
  // Transformation can be applied optionally by returning the argument back to
  // the caller. Any error during transformation leaves the thunk in an invalid
  // state. Traverses thunks in reverse-DFS order (transforms innermost thunk
  // first).
  using Transformer = absl::FunctionRef<absl::StatusOr<std::unique_ptr<Thunk>>(
      std::unique_ptr<Thunk>)>;
  virtual absl::Status TransformNested(Transformer callback) {
    return absl::OkStatus();
  }

  // Serializes the thunk into a `ThunkProto`.
  virtual absl::StatusOr<ThunkProto> ToProto() const = 0;

  // Serializes the metadata of the thunk into a `ThunkMetadataProto`.
  ThunkMetadataProto ToMetadataProto() const;

  // This declares a deserializer callback that `FromProto` Thunk factory
  // functions can use to deserialize sub messages.
  using Deserializer =
      absl::AnyInvocable<absl::StatusOr<std::unique_ptr<Thunk>>(
          const ThunkProto&) const>;

  using DeserializerWithCustomAllocations =
      absl::AnyInvocable<absl::StatusOr<std::unique_ptr<Thunk>>(
          const ThunkProto&, absl::Span<const BufferAllocation>) const>;

  // In scheduling mode kConcurrentRegions, thunks sequences are divided into
  // regions. Thunks can be executed concurrently within the same region, but
  // regions will be executed sequentially.
  // See ConcurrentRegionsHloOrdering::Initialize for how these are assigned.
  std::optional<uint64_t> concurrent_region_id() const {
    return thunk_info_.concurrent_region_id;
  }
  void set_concurrent_region_id(uint64_t concurrent_region_id) {
    thunk_info_.concurrent_region_id = concurrent_region_id;
  }

  void set_profile_annotation(absl::string_view profile_annotation) {
    thunk_info_.profile_annotation = std::string(profile_annotation);
  }

 protected:
  friend class ThunkSequence;

  // Walks all nested thunks and calls `pre_order` and `post_order` for them.
  using Walker = absl::FunctionRef<absl::Status(Thunk*)>;
  using ConstWalker = absl::FunctionRef<absl::Status(const Thunk*)>;
  virtual absl::Status WalkNested(Walker pre_order, Walker post_order);
  virtual absl::Status WalkNested(ConstWalker pre_order,
                                  ConstWalker post_order) const;

 private:
  Kind kind_;
  ThunkInfo thunk_info_;
};

// A sequence of thunks.
class ThunkSequence : public std::vector<std::unique_ptr<Thunk>> {
 public:
  ThunkSequence() = default;
  explicit ThunkSequence(int64_t len);
  explicit ThunkSequence(std::vector<std::unique_ptr<Thunk>> thunks);

  ThunkSequence(ThunkSequence&&) = default;
  ThunkSequence& operator=(ThunkSequence&&) = default;

  // Returns an empty thunk sequence.
  static ThunkSequence Empty();

  // Creates a thunks sequence from a single thunk.
  static ThunkSequence Of(std::unique_ptr<Thunk> thunk);

  // Appends a thunk to this sequence and returns a pointer to it.
  Thunk* Append(std::unique_ptr<Thunk> thunk);

  // Constructs a new thunk in place, appends it to this sequence and returns a
  // pointer to it.
  template <typename T, typename... Args>
    requires std::is_base_of_v<Thunk, T>
  Thunk* Emplace(Args&&... args) {
    return Append(std::make_unique<T>(std::forward<Args>(args)...));
  }

  // Creates a thunk sequence by constructing a single thunk of type `T`.
  template <typename T, typename... Args>
    requires std::is_base_of_v<Thunk, T>
  static ThunkSequence Of(Args&&... args) {
    return ThunkSequence::Of(std::make_unique<T>(std::forward<Args>(args)...));
  }

  // Walks/Transforms all thunks nested in *this sequence.
  absl::Status WalkNested(Thunk::Walker callback);
  absl::Status WalkNested(Thunk::ConstWalker callback) const;
  absl::Status WalkNested(Thunk::Walker pre_order, Thunk::Walker post_order);
  absl::Status WalkNested(Thunk::ConstWalker pre_order,
                          Thunk::ConstWalker post_order) const;
  absl::Status TransformNested(Thunk::Transformer callback);

  // Creates a human-readable representation of a thunk sequence. For each thunk
  // prints its id, kind, nearest buffer dependencies (prev/next), and the
  // thunk-specific description. Useful for diagnosing suboptimal schedules.
  std::string ToString(int indent) const;
};

using AsyncThunkSequence = tsl::Future<ThunkSequence>;

std::ostream& operator<<(std::ostream& os, Thunk::Kind kind);

// Returns if the thunk implements a reduction collective (all-reduce or
// reduce-scatter).
bool IsReductionCollective(Thunk::Kind kind);

// Returns the metadata from all thunks in the given thunk sequence.
ThunkMetadataListProto GetMetadataListProtoFromThunkGraph(
    const ThunkSequence& thunk_sequence);

//===----------------------------------------------------------------------===//
// Thunk templates implementation.
//===----------------------------------------------------------------------===//

template <typename F>
Thunk::WalkResult<Thunk*, F> Thunk::Walk(F&& callback) {
  if constexpr (std::is_void_v<WalkResult<Thunk*, F>>) {
    Walk([&callback](Thunk* thunk) {
      callback(thunk);
      return absl::OkStatus();
    }).IgnoreError();  // Error can never happen here.
  } else {
    ABSL_RETURN_IF_ERROR(callback(this));
    return WalkNested(Walker([&](Thunk* thunk) { return callback(thunk); }),
                      Walker([](Thunk*) { return absl::OkStatus(); }));
  }
}

template <typename F>
Thunk::WalkResult<const Thunk*, F> Thunk::Walk(F&& callback) const {
  Thunk* self = const_cast<Thunk*>(this);  // NOLINT
  return self->Walk([&callback](Thunk* thunk) {
    return callback(static_cast<const Thunk*>(thunk));
  });
}

template <typename PreOrder, typename PostOrder>
Thunk::WalkResult<Thunk*, PreOrder, PostOrder> Thunk::Walk(
    PreOrder&& pre_order, PostOrder&& post_order) {
  if constexpr (std::is_void_v<WalkResult<Thunk*, PreOrder, PostOrder>>) {
    Walk(
        [&pre_order](Thunk* thunk) {
          pre_order(thunk);
          return absl::OkStatus();
        },
        [&post_order](Thunk* thunk) {
          post_order(thunk);
          return absl::OkStatus();
        })
        .IgnoreError();  // Error can never happen here.
  } else {
    ABSL_RETURN_IF_ERROR(pre_order(this));
    ABSL_RETURN_IF_ERROR(WalkNested(Walker(pre_order), Walker(post_order)));
    return post_order(this);
  }
}

template <typename PreOrder, typename PostOrder>
Thunk::WalkResult<const Thunk*, PreOrder, PostOrder> Thunk::Walk(
    PreOrder&& pre_order, PostOrder&& post_order) const {
  Thunk* self = const_cast<Thunk*>(this);  // NOLINT
  return self->Walk(
      [&pre_order](Thunk* thunk) {
        return pre_order(static_cast<const Thunk*>(thunk));
      },
      [&post_order](Thunk* thunk) {
        return post_order(static_cast<const Thunk*>(thunk));
      });
}

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_THUNK_H_
