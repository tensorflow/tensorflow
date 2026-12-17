/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_CPU_RUNTIME_THUNK_H_
#define XLA_BACKENDS_CPU_RUNTIME_THUNK_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/base/no_destructor.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/backends/cpu/runtime/buffer_allocations.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/parallel_for_runner.h"
#include "xla/backends/cpu/runtime/xfeed_manager.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/runtime/resource_use.h"
#include "xla/service/device_assignment.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/chain.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/platform.h"

struct ynn_threadpool;

namespace Eigen {
struct ThreadPoolDevice;
}  // namespace Eigen

namespace xla {
class CustomOptions;
}  // namespace xla

namespace xla::cpu {

// Forward declare.
class ThunkSequence;
class ThunkExecutor;

// Thunk is the basic unit of execution for the XLA CPU runtime.
//
// This is thread-compatible. Thunk implementation should expect that it will be
// called concurrently from multiple threads, for different run ids and for
// different devices. For partitioned XLA programs the expectation is that all
// local participants execute simultaneously on different threads and coordinate
// resource acquisition via rendezvous.
//
// This is XLA CPU's counterpart of the XLA GPU runtime Thunk.
class Thunk {
 public:
  enum class Kind {
    kCall,
    kCollective,
    kConditional,
    kConvolution,
    kCopy,
    kCustomCall,
    kDot,
    kFft,
    kInfeed,
    kKernel,
    kOutfeed,
    kPartitionId,
    kReplicaId,
    kRngGetAndUpdateState,
    kRngSeed,
    kSort,
    kTopK,
    kWhile,
    kYnnFusion,
    kOneDnnFusion,
  };

  static absl::string_view KindToString(Kind kind);

  template <typename Sink>
  friend void AbslStringify(Sink& sink, Kind kind) {
    sink.Append(KindToString(kind));
  }

  struct Info {
    std::string op_name;
    std::string module_name;
    int64_t module_id;
  };

  Thunk(Kind kind, Info info);

  Thunk(const Thunk&) = delete;
  Thunk& operator=(const Thunk&) = delete;

  virtual ~Thunk() = default;

  Kind kind() const { return kind_; }
  const Info& info() const { return info_; }

  // Returns the list of buffers used by a thunk. Thunk executor relies on this
  // information to execute thunks concurrently and to avoid data races.
  using BufferUses = absl::InlinedVector<BufferUse, 4>;
  virtual BufferUses buffer_uses() const = 0;

  // Returns the list of resources used by a thunk. Thunk executor relies on
  // this information to execute thunks concurrently and to avoid data races. In
  // contrast to buffer uses, only a handful of thunks are expected to use
  // resources, so we define a default implementation for `resource_uses()`
  // that returns an empty vector.
  using ResourceUses = absl::InlinedVector<ResourceUse, 4>;
  virtual ResourceUses resource_uses() const { return {}; }

  // Returns the list of nested thunk sequences together with their names (i.e.
  // for ConditionalThunk it returns thunk sequences for all branches).
  using NamedThunkSequence = std::pair<std::string, const ThunkSequence*>;
  virtual std::vector<NamedThunkSequence> nested_thunks() const { return {}; }

  //===--------------------------------------------------------------------===//
  // TaskRunner
  //===--------------------------------------------------------------------===//

  using Task = std::function<void()>;

  // An abstract task runner that can be used by a ThunkExecutor (including
  // thunk executors for nested computations in conditional or while thunks) for
  // running tasks corresponding to thunk execution. It can be a simple inline
  // executor that runs tasks on the same thread, or a runner backed by a thread
  // pool. By default XLA:CPU uses task runner that shares underlying thread
  // pool with the intra-op thread pool used for compute tasks. We deliberately
  // do not prescribe task runner to be Eigen or any other particular thread
  // pool, and let users make the choice.
  class TaskRunner {
   public:
    virtual ~TaskRunner() = default;
    virtual void operator()(Task task) = 0;
  };

  //===--------------------------------------------------------------------===//
  // ExecuteSession
  //===--------------------------------------------------------------------===//

  // ExecuteSession controls the number of task runner threads that can
  // execute thunks concurrently (all thunks in a sequence, including thunks in
  // nested computations). We limit the number of worker threads that process
  // ready thunks concurrently to avoid overheads of launching too many tasks.
  // Once the size of a ready queue exceeds the split threshold, we try to
  // offload processing of the tail of the ready queue to the task runner.
  //
  // We use best-effort strategy to limit the number of worker threads (we rely
  // on non-atomic pair of compare and add operations for efficiency), and don't
  // guarantee that the number of concurrent workers is always below the limit,
  // in some cases it can temporarily go above the limit.
  //
  // Execution session only controls the number of additional workers, and the
  // main thread that kicks off the execution is not counted towards the limit.
  class ExecuteSession {
   public:
    // TODO(ezhulenev): Number of workers and split threshold should be
    // configurable with XLA_FLAGS. Also, we should find representative
    // benchmarks to determine the optimal default values.
    static constexpr int64_t kMaxWorkers = 4;
    static constexpr int64_t kSplitThreshold = 8;

    // We use std::shared_ptr as a "lock" where grabbing a copy of the shared
    // pointer means joining the session executing a thunk sequence. We rely on
    // shared pointer to keep track of the number of workers executing a thunk
    // sequence because it is automatically manages atomic counter for us.
    using Lock = std::shared_ptr<std::nullopt_t>;

    ExecuteSession(int64_t max_workers, int64_t split_threshold);

    // Joins the execute session and increments the number of session workers.
    Lock Join() const { return lock_; }

    // Tries to join the execute session. Returns empty lock if the session
    // has reached the maximum number of workers.
    Lock TryJoin() const {
      return num_workers() >= max_workers_ ? nullptr : lock_;
    }

    int64_t num_workers() const { return lock_.use_count() - 1; }
    int64_t max_workers() const { return max_workers_; }
    int64_t split_threshold() const { return split_threshold_; }

   private:
    Lock lock_;
    int64_t max_workers_;
    int64_t split_threshold_;
  };

  //===--------------------------------------------------------------------===//
  // CollectiveExecuteParams
  //===--------------------------------------------------------------------===//

  // Parameters capturing all the details required for collective execution
  // of XLA executables (multiple partitions and replicas).
  struct CollectiveExecuteParams {
    static absl::StatusOr<CollectiveExecuteParams> Create(
        const ExecutableRunOptions* run_options);

    RunId run_id;

    int64_t local_device_ordinal;
    GlobalDeviceId global_device_id;

    const DeviceAssignment* device_assignment = nullptr;
    CpuCollectives* collectives = nullptr;
    std::optional<DevicePlacement> device_placement;

    CollectiveExecuteParams(RunId run_id, int64_t local_device_ordinal,
                            GlobalDeviceId global_device_id,
                            const DeviceAssignment* device_assignment,
                            CpuCollectives* collectives,
                            std::optional<LogicalDeviceId> logical_id);
  };

  //===--------------------------------------------------------------------===//
  // CustomCallExecuteParams
  //===--------------------------------------------------------------------===//

  // Parameters capturing all the details required for custom call execution of
  // XLA executables.
  struct CustomCallExecuteParams {
    static absl::StatusOr<CustomCallExecuteParams> Create(
        const ExecutableRunOptions* run_options);

    RunId run_id;
    int32_t device_ordinal;
    const Eigen::ThreadPoolDevice* intra_op_thread_pool = nullptr;
    const ffi::ExecutionContext* ffi_execution_context = nullptr;

    CustomCallExecuteParams(RunId run_id, int32_t device_ordinal,
                            const Eigen::ThreadPoolDevice* intra_op_thread_pool,
                            const ffi::ExecutionContext* ffi_execution_context);
  };

  //===--------------------------------------------------------------------===//
  // YnnParams
  //===--------------------------------------------------------------------===//

  // Parameters capturing all the details required for running YNNPACK fusions.
  // `ynn_threadpool` is forward-declared and lazily initialized with a
  // function-pointer deleter so that `:thunk` doesn't need to depend on YNNPACK
  // (avoiding binary size bloat for targets that don't use YNNPACK).
  class YnnParams {
   public:
    using Threadpool =
        std::unique_ptr<ynn_threadpool, void (*)(ynn_threadpool*)>;

    // Lazily initializes and returns the threadpool. `factory` is invoked at
    // most once per execution.
    const Threadpool& GetOrCreateThreadpool(
        absl::FunctionRef<Threadpool()> factory) const {
      absl::call_once(once_, [&] { threadpool_ = factory(); });
      return threadpool_;
    }

   private:
    mutable absl::once_flag once_;
    mutable Threadpool threadpool_ = {nullptr, nullptr};
  };

  //===--------------------------------------------------------------------===//
  // ExecuteParams
  //===--------------------------------------------------------------------===//

  // Parameters passed to Execute. Execute is responsible for launching "work"
  // on device, i.e., it launches host kernels, calls into libraries, etc.
  struct ExecuteParams {
    FunctionLibrary* function_library = nullptr;
    const BufferAllocations* buffer_allocations = nullptr;
    XfeedManager* xfeed = nullptr;
    const Eigen::ThreadPoolDevice* intra_op_threadpool = nullptr;
    TaskRunner* task_runner = nullptr;
    CollectiveExecuteParams* collective_params = nullptr;
    CustomCallExecuteParams* custom_call_params = nullptr;
    int64_t run_id = -1;          // -1 means no run id is set.
    int64_t device_ordinal = -1;  // -1 means no device ordinal is set.
    ExecuteSession session = ExecuteSession(ExecuteSession::kMaxWorkers,
                                            ExecuteSession::kSplitThreshold);
    uint64_t rng_seed = 0;

    // Per-execution custom options.
    const CustomOptions* custom_options = nullptr;

    YnnParams ynn_params;

    // Optional fork-join parallel runner injected by the caller. When set,
    // thunks dispatch intra-op parallel work through it instead of
    // `intra_op_threadpool`.
    ParallelForRunner* parallel_for_runner = nullptr;

    // Returns true if parallel intra-op execution is available (either via
    // `parallel_for_runner` or an `intra_op_threadpool` with a non-null pool).
    bool HasIntraOpThreadPool() const;

    // Returns the number of intra-op threads available (1 if none).
    int NumIntraOpThreads() const;

    // Executes `work(i)` for `i` in `[0, num_tasks)` using
    // `parallel_for_runner` if set, otherwise `intra_op_threadpool` via
    // `Worker::Parallelize` (or inline if neither is set).
    template <typename Work>
    tsl::AsyncValueRef<tsl::Chain> Parallelize(size_t num_tasks,
                                               Work&& work) const {
      if (num_tasks == 0) {
        return Thunk::OkExecuteEvent();
      }
      if (num_tasks == 1 || !HasIntraOpThreadPool()) {
        for (size_t i = 0; i < num_tasks; ++i) {
          work(i);
        }
        return Thunk::OkExecuteEvent();
      }
      if (parallel_for_runner != nullptr) {
        parallel_for_runner->ParallelFor(
            num_tasks, [&](size_t i, size_t /*worker_id*/) { work(i); });
        return Thunk::OkExecuteEvent();
      }
      return ParallelizeWithEigenPool(num_tasks, std::forward<Work>(work));
    }

   private:
    tsl::AsyncValueRef<tsl::Chain> ParallelizeWithEigenPool(
        size_t num_tasks, std::function<void(size_t)> work) const;
  };

  // An execute event that becomes ready when all tasks are completed.
  using ExecuteEvent = tsl::Chain;

  // Returns ExecuteEvent that is immediately ready with OK status.
  static tsl::AsyncValueRef<ExecuteEvent> OkExecuteEvent() {
    return ok_event_->AsRef();
  }

  bool IsOkExecuteEvent(const tsl::AsyncValueRef<ExecuteEvent>& event) const {
    return event.AsPtr() == ok_event_->AsPtr();
  }

  bool IsOkExecuteEvent(tsl::AsyncValuePtr<ExecuteEvent> event) const {
    return event == ok_event_->AsPtr();
  }

  // Thunk execution must be asynchronous and never block the caller thread,
  // especially waiting for work submitted into the `intra_op_threadpool`,
  // because thunks themselves are executed on the same thread pool.
  //
  // Thunk execution completion must be reported via the `ExecuteEvent`.
  virtual tsl::AsyncValueRef<ExecuteEvent> Execute(
      const ExecuteParams& params) = 0;

  // Returns `true` if thunk execution uses thread pool(s) not owned by the
  // XLA:CPU runtime, i.e. thunk execution happens asynchronously on the IO
  // event manager thread pool. Thunk executor takes extra care to resume
  // execution using the TaskRunner passed via the ExecuteParams, otherwise we
  // can accidentally take over the thread pool that we do not own. By default
  // thunk execution is resumed on a thread that sets the ExecuteEvent async
  // value concrete.
  virtual bool ExecutesOnExternalThreadPool() const { return false; }

  // Returns `true` if thunk execution may block the caller thread.
  //
  // Although thunks are expected to be non-blocking, and signal completion via
  // asynchronous ExecuteEvent, some thunks may block during execution. Thunk
  // executor will launch such thunks as separate tasks using the provided
  // runner to avoid blocking the execution of the other ready thunks.
  //
  // WARNING: It's important that thunks that may block and wait for completion
  // of launched tasks use work stealing mechanism to avoid deadlocks. Simply
  // waiting on a condition variable (non work stealing parallel for loop), is
  // a 100% guaranteed way to deadlock. For example, Worker::Parallelize
  // implementation does work stealing by default, and it's safe to block host
  // on the returned async value.
  virtual bool ExecuteMayBlock() const { return false; }

 protected:
  // Returns `true` if thunk should check buffer slices bounds, alignment, etc.
  // In optimized builds, we skip buffer slices checks, and assume that all
  // buffer slices are valid, as overhead of buffer slices checks adds up and
  // become measurable on a hot path of executing tiny thunks.
  static constexpr bool ShouldCheckBufferSlices() {
    if constexpr (tsl::kIsDebugBuild) {
      return true;
    } else {
      return false;
    }
  }

 private:
  friend class ThunkExecutor;

  // Encodes thunk info into the TraceMe compatible format. Used by
  // ThunkExecutor to create TraceMe annotations for profiler.
  std::string TraceMeEncode(int64_t run_id, int64_t device_ordinal) const;

  Kind kind_;
  Info info_;

  // Execute event that is immediately ready with OK status.
  static absl::NoDestructor<tsl::AsyncValueOwningRef<ExecuteEvent>> ok_event_;
};

std::ostream& operator<<(std::ostream& os, Thunk::Kind kind);

// A sequence of thunks to execute.
class ThunkSequence : public std::vector<std::unique_ptr<Thunk>> {
 public:
  using BufferUses = Thunk::BufferUses;
  using ResourceUses = Thunk::ResourceUses;

  ThunkSequence() = default;

  // Returns an empty thunk sequence.
  static ThunkSequence Empty() { return ThunkSequence(); }

  // Returns a thunk sequence that contains a single thunk of type `T`. Uses
  // factory constructor `T::Create()` to create the thunk.
  template <typename T, typename... Args>
  static absl::StatusOr<ThunkSequence> Of(Args&&... args) {
    static_assert(std::is_base_of_v<Thunk, T>,
                  "ThunkSequence::Of() requires `T` to be a `Thunk` subclass.");
    ABSL_ASSIGN_OR_RETURN(auto thunk, T::Create(std::forward<Args>(args)...));
    return ThunkSequence(std::move(thunk));
  }

  BufferUses buffer_uses() const;
  ResourceUses resource_uses() const;

  // Invokes `fn` on each thunk in the sequence, recursing into nested thunks.
  void ForEach(absl::FunctionRef<void(const Thunk&)> fn) const;

  // Invokes `fn` on each thunk in the sequence, recursing into nested thunks.
  // Returns early if `fn` returns an error status on any of the thunks.
  absl::Status ForEachWithStatus(
      absl::FunctionRef<absl::Status(const Thunk&)> fn) const;

  // Appends the given thunk sequence to the end of this one.
  void Append(ThunkSequence other);

 private:
  explicit ThunkSequence(std::unique_ptr<Thunk> thunk);
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_THUNK_H_
