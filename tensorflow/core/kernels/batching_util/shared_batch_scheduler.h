/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_SHARED_BATCH_SCHEDULER_H_
#define TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_SHARED_BATCH_SCHEDULER_H_

#include <stddef.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/criticality.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler_utils.h"
#include "tensorflow/core/kernels/batching_util/batch_stats.h"
#include "tensorflow/core/kernels/batching_util/periodic_function.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/gtl/map_util.h"
#include "tensorflow/core/lib/strings/strcat.h"
#include "tensorflow/core/platform/cpu_info.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/errors.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/mutex.h"
#include "tensorflow/core/platform/notification.h"
#include "tensorflow/core/platform/thread_annotations.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/profiler/lib/traceme.h"
#include "tensorflow/core/profiler/lib/traceme_encode.h"
#include "tsl/platform/errors.h"
#include "tsl/profiler/lib/connected_traceme.h"
#include "tsl/profiler/lib/context_types.h"
#include "tsl/profiler/lib/traceme.h"

namespace tensorflow {
namespace serving {
namespace internal {
template <typename TaskType>
class Queue;
}  // namespace internal
}  // namespace serving
}  // namespace tensorflow

namespace tensorflow {
namespace serving {

// A batch scheduler for server instances that service multiple request types
// (e.g. multiple machine-learned models, or multiple versions of a model served
// concurrently), or even multiple distinct tasks for a given request. The
// scheduler multiplexes batches of different kinds of tasks onto a fixed-size
// thread pool (each batch contains tasks of a single type), in a carefully
// controlled manner. A common configuration is to set the number of threads
// equal to the number of hardware accelerator units, in which case the
// scheduler takes care of multiplexing the task types onto the shared hardware,
// in a manner that is both fair and efficient.
//
// Semantically, SharedBatchScheduler behaves like having N instances of
// BasicBatchScheduler (see basic_batch_scheduler.h), one per task type. The
// difference is that under the covers there is a single shared thread pool,
// instead of N independent ones, with their sharing deliberately coordinated.
//
// SharedBatchScheduler does not implement the BatchScheduler API; rather, it
// presents an abstraction of "queues", where each queue corresponds to one type
// of task. Tasks submitted to a given queue are placed in their own batches,
// and cannot be mixed with other tasks. Queues can be added and deleted
// dynamically, to accommodate e.g. versions of a model being brought up and
// down over the lifetime of a server.
//
// The batch thread pool round-robins through the queues, running one batch
// from a queue and then moving to the next queue. Each queue behaves like a
// BasicBatchScheduler instance, in the sense that it has maximum batch size and
// timeout parameters, which govern when a batch is eligible to be processed.
//
// Each queue is independently configured with a maximum size (in terms of the
// maximum number of batches worth of enqueued tasks). For online serving, it is
// recommended that the queue sizes be configured such that the sum of the sizes
// of the active queues roughly equal the number of batch threads. (The idea is
// that if all threads become available at roughly the same time, there will be
// enough enqueued work for them to take on, but no more.)
//
// If queue sizes are configured in the manner suggested above, the maximum time
// a task can spend in a queue before being placed in a batch and assigned to a
// thread for processing, is the greater of:
//  - the maximum time to process one batch of tasks from any active queue
//  - the configured timeout parameter for the task's queue (which can be 0)
//
// For bulk processing jobs and throughput-oriented benchmarks, you may want to
// set the maximum queue size to a large value.
//
// TODO(b/26539183): Support queue servicing policies other than round-robin.
// E.g. let each queue specify a "share" (an int >= 1), so e.g. with queues A
// and B having shares 1 and 2 respectively, the servicing pattern is ABBABB...
//
//
// PERFORMANCE TUNING: See README.md.
//
template <typename TaskType>
class SharedBatchScheduler
    : public std::enable_shared_from_this<SharedBatchScheduler<TaskType>> {
 public:
  using BatchTaskUniquePtr = std::unique_ptr<Batch<TaskType>>;

  using ProcessBatchCallback =
      std::variant<std::function<void(BatchTaskUniquePtr)>,
                   std::function<void(BatchTaskUniquePtr,
                                      std::vector<std::unique_ptr<TaskType>>)>>;
  // TODO(b/25089730): Tune defaults based on best practices as they develop.
  struct Options {
    // The name to use for the pool of batch threads.
    std::string thread_pool_name = {"batch_threads"};

    // The number of threads to use to process batches.
    // Must be >= 1, and should be tuned carefully.
    int num_batch_threads = port::MaxParallelism();

    // Total number of warmup threads, which will only process warmup requests.
    // Unlike real requests, warmup requests are CPU bound. Hence, when
    // `use_global_scheduler` is enabled, a separate thread pool for warmup
    // requests is useful to decrease model warmup time and derisk starving the
    // thread pool with warmup requests while serving live traffic.
    int num_warmup_batch_threads = 0;

    // The environment to use.
    // (Typically only overridden by test code.)
    Env* env = Env::Default();

    // If true, when multiple queues have available batches to process, they
    // will be prioritized based on a (priority, arrival_time) key.
    bool rank_queues = false;

    // If true, Create() will return a global instance of the scheduler. The
    // options provided in the first Create() call are used to initialize the
    // global scheduler, except that subsequent Create() calls grow
    // `num_batch_threads` and `num_warmup_batch_threads` to the largest values
    // requested.
    bool use_global_scheduler = false;

    // If non-empty, Create() will return the instance shared by all callers
    // that pass the same key, creating it on first use. The options of the
    // creating call are used, except that `num_batch_threads` and
    // `num_warmup_batch_threads` grow to the largest values requested.
    // Create() fails with InvalidArgument if `rank_queues` or `env` differs
    // from that of the existing instance, or if `use_global_scheduler` is also
    // set. The `env` must outlive every caller and queue that uses the key.
    // Unlike the global scheduler, the instance is kept alive only by caller
    // references and live or draining queues; once all callers and queues have
    // released it, a subsequent Create() with the same key creates a new
    // instance (even if the previous destructor is still joining its threads).
    std::string shared_scheduler_key;

    // The startup delay for the batch threads. Useful for testing.
    int64_t batch_threads_startup_delay_micros = 0;
  };
  // Ownership is shared between the caller of Create() and any queues created
  // via AddQueue().
  static absl::Status Create(
      const Options& options,
      std::shared_ptr<SharedBatchScheduler<TaskType>>* scheduler);

  virtual ~SharedBatchScheduler();

  // Adds a queue to which tasks may be submitted. The returned queue implements
  // the BatchScheduler API. Each queue has its own set of scheduling options,
  // and its own callback to process batches of tasks submitted to the queue.
  //
  // The returned queue's destructor blocks until all tasks submitted to it have
  // been processed.
  struct QueueOptions {
    // The size limit of an input batch to the queue.
    //
    // If `enable_large_batch_splitting` is True, 'input_batch_size_limit'
    // should be greater or equal than `max_execution_batch_size`; otherwise
    // `input_batch_size_limit` should be equal to `max_execution_batch_size`.
    size_t input_batch_size_limit = 1000;

    // If a task has been enqueued for this amount of time (in microseconds),
    // and a thread is available, the scheduler will immediately form a batch
    // from enqueued tasks and assign the batch to the thread for processing,
    // even if the batch's size is below 'input_batch_size_limit'.
    //
    // This parameter offers a way to bound queue latency, so that a task isn't
    // stuck in the queue indefinitely waiting for enough tasks to arrive to
    // make a full batch. (The latency bound is given in the class documentation
    // above.)
    //
    // The goal is to smooth out batch sizes under low request rates, and thus
    // avoid latency spikes.
    int64_t batch_timeout_micros = 0;

    // The maximum allowable number of enqueued (accepted by Schedule() but
    // not yet being processed on a batch thread) tasks in terms of batches.
    // If this limit is reached, Schedule() will return an UNAVAILABLE error.
    // See the class documentation above for guidelines on how to tune this
    // parameter.
    //
    // Must be positive, or else invalid argument error will be returned at
    // queue creation time.
    //
    // If `enable_priority_aware_batch_scheduler` is true, this field is not
    // enforced, since batches are only constructed by batch threads; queue size
    // is controlled by `PriorityAwareSchedulerOptions` instead.
    size_t max_enqueued_batches = 10;

    // If true, queue implementation would split one input batch task into
    // subtasks (as specified by `split_input_task_func` below) and fit subtasks
    // into different batches.
    //
    // For usage of `split_input_task_func`, please see its comment.
    bool enable_large_batch_splitting = false;

    // `input_task`: a unit of task to be split.
    // `first_output_task_size`: task size of first output.
    // `max_execution_batch_size`: Maximum size of each batch.
    // `output_tasks`: A list of output tasks after split.
    //
    // REQUIRED:
    // 1) All `output_tasks` should be non-empty tasks.
    // 2) Sizes of `output_tasks` add up to size of `input_task`.
    //
    // ON FAILURE:
    // The function should leave `input_task` and `output_tasks` as they are,
    // as BatchResourceBase::SplitInputTask() does. What happens next depends
    // on when the queue splits the task:
    // - When the task is scheduled: Schedule() returns the error, and the
    //   caller keeps the task.
    // - When a batch is formed (if `enable_priority_aware_batch_scheduler` is
    //   true, or when a low priority task is merged into the open batch with
    //   the kPriorityMerge policy): the queue fails the task, i.e. finishes it
    //   with the error. If the function took the task nevertheless, the queue
    //   finishes the subtasks that the function left in `output_tasks`
    //   instead (entries may be null), which must complete the task.
    //
    // NOTE:
    // Instantiations of `TaskType` may vary, so it's up to caller to define
    // how (e.g., which members to access) to split input tasks.
    std::function<absl::Status(
        std::unique_ptr<TaskType>* input_task, int first_output_task_size,
        int input_batch_size_limit,
        std::vector<std::unique_ptr<TaskType>>* output_tasks)>
        split_input_task_func;

    // The maximum size of each enqueued batch (i.e., in
    // `high_priority_batches_`).
    //
    // The scheduler may form batches of any size between 1 and this number
    // (inclusive). If there is a need to quantize the batch sizes, i.e. only
    // submit batches whose size is in a small set of allowed sizes, that can be
    // done by adding padding in the process-batch callback.
    size_t max_execution_batch_size = 1000;

    // If non-empty, contains configured batch sizes.
    std::vector<int32_t> allowed_batch_sizes;

    // If true, the padding will not be appended.
    //
    // Setting `disable_padding` to true is not supported when
    // `enable_priority_aware_batch_scheduler` is true; `AddQueue` logs a
    // warning and overrides it to false.
    bool disable_padding = false;

    // The padding policy to use.
    //
    // See the documentation for kPadUpPolicy for details.
    std::string batch_padding_policy = std::string(kPadUpPolicy);

    // If positive, the queue declines to schedule a batch while this many of
    // its batches are being processed by batch threads. Batches processed by
    // warmup threads do not count towards the limit (when
    // `num_warmup_batch_threads` is 0, warmup tasks run on batch threads and
    // do count). If zero, the number of batches being processed is limited only
    // by the number of batch threads. Negative values are rejected with
    // InvalidArgument at queue creation time.
    int max_in_flight_batches = 0;

    // A pointer to a ModelBatchStats instance for this model. To be used for
    // cost-based padding policy selection.
    //
    // If null, some other padding policy will be used if a cost-based one is
    // requested.
    ModelBatchStats* model_batch_stats = nullptr;

    // If true, queue implementation would split high priority and low priority
    // inputs into two sub queues.
    bool enable_priority_queue = false;

    // A separate set of queue options for different priority inputs.
    // Use iff `enable_priority_queue` is true.
    struct PriorityQueueOptions {
      // See QueueOptions.max_execution_batch_size
      size_t max_execution_batch_size = 0;
      // See QueueOptions.batch_timeout_micros
      int64_t batch_timeout_micros = 0;
      // See QueueOptions.input_batch_size_limit
      size_t input_batch_size_limit = 0;
      // See QueueOptions.max_enqueued_batches
      size_t max_enqueued_batches = 0;
      // See QueueOptions.allowed_batch_sizes
      std::vector<int32_t> allowed_batch_sizes;
    };
    // A subset of queue options for high priority input. These options are
    // currently not being used in favor of the equivalents options at the
    // QueueOptions level.
    PriorityQueueOptions high_priority_queue_options;
    // A subset of queue options for low priority input.
    PriorityQueueOptions low_priority_queue_options;

    // A policy that determines the mixed priority batching behavior. It is
    // effective only when enable_priority_queue is true.
    // When `enable_priority_aware_batch_scheduler` is true, this option is
    // ignored
    // -- batches are formed with as many requests as possible up to
    // `max_execution_batch_size`, with tasks of any priority, based on
    // criticality.
    MixedPriorityBatchingPolicy mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;

    // If true, use priority aware scheduler.
    // This enables the scheduler to support multiple priority levels based on
    // request criticality, with higher-criticality tasks prioritized over
    // lower-criticality ones when forming batches. This differs from
    // `enable_priority_queue`, which only supports two levels of priority (high
    // and low) and defines policies for mixing tasks of different priorities in
    // batches.
    bool enable_priority_aware_batch_scheduler = false;

    // Options for priority aware scheduler.
    // Used iff `enable_priority_aware_batch_scheduler` is true.
    // If `enable_priority_aware_batch_scheduler` is true, this struct controls
    // the size of the queue.
    struct PriorityAwareSchedulerOptions {
      // The maximum sum of task sizes to enqueue.
      size_t max_queue_depth = 200;
      // If true, the priority aware batch scheduler will resplit tasks into
      // smaller batches if needed.
      bool enable_task_resplit = false;
      // If true, the batch scheduler lazily filters tasks whose RPC deadline
      // has expired or were cancelled before they are sent for execution.
      bool enable_lazy_cancellation_filtering = false;
      // A map of criticality to batch timeout in micros.
      // Requires: if nonempty, specifies a timeout for each criticality.
      absl::flat_hash_map<tsl::criticality::Criticality, int64_t>
          criticality_batch_timeout_micros;
    };

    PriorityAwareSchedulerOptions priority_aware_scheduler_options;
  };
  // This method is marked virtual for testing purposes only.
  virtual absl::Status AddQueue(
      const QueueOptions& options, ProcessBatchCallback process_batch_callback,
      std::unique_ptr<BatchScheduler<TaskType>>* queue);

 protected:
  explicit SharedBatchScheduler(const Options& options);

 private:
  void GetNextWorkItem_Locked(internal::Queue<TaskType>** queue_for_batch_out,
                              BatchTaskUniquePtr* batch_to_process_out)
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // The code executed in 'batch_threads_'. Obtains a batch to process from the
  // queue pointed to by 'next_queue_to_schedule_', and processes it. If that
  // queue declines to provide a batch to process, moves onto the next queue. If
  // no queues provide a batch to process, just sleeps briefly and exits.
  void ThreadLogic();

  // The code executed in 'warmup_threads_'. Obtains a warmup batch to process
  // from the queue pointed to by 'next_queue_to_schedule_', and processes it.
  // If that queue declines to provide a warmup batch to process, moves onto the
  // next queue. If no queues provide a warmup batch to process, just exits.
  void WarmupThreadLogic();

  // Called by `AddQueue`.
  absl::Status AddQueueAfterRewritingOptions(
      const QueueOptions& options, ProcessBatchCallback process_batch_callback,
      std::unique_ptr<BatchScheduler<TaskType>>* queue);

  // Called by `Create` when `options.shared_scheduler_key` is non-empty. Sets
  // `scheduler` to the scheduler of the key, creating it if there is none.
  // Returns InvalidArgument, leaving `scheduler` unchanged, if the scheduler
  // exists with a different `rank_queues` or `env`.
  static absl::Status GetOrCreateSharedScheduler(
      const Options& options,
      std::shared_ptr<SharedBatchScheduler<TaskType>>* scheduler);

  // Grows `batch_threads_` and `warmup_threads_` up to the counts specified in
  // `options` if they exceed the current thread pool sizes.
  void MaybeGrowThreads(const Options& options);

  static bool BatchExists(const BatchTaskUniquePtr& batch_to_process);

  const Options options_;

  mutex mu_;

  // A list of queues. (We use std::list instead of std::vector to ensure that
  // iterators are not invalidated by adding/removing elements. It also offers
  // efficient removal of elements from the middle.)
  using QueueList = std::list<std::unique_ptr<internal::Queue<TaskType>>>;

  // All "active" queues, i.e. ones that either:
  //  - have not been removed, or
  //  - have been removed but are not yet empty.
  QueueList queues_ TF_GUARDED_BY(mu_);

  // An iterator over 'queues_', pointing to the queue from which the next
  // available batch thread should grab work.
  typename QueueList::iterator next_queue_to_schedule_ TF_GUARDED_BY(mu_);

  // Used by idle batch threads to wait for work to enter the system. Notified
  // whenever a batch becomes schedulable.
  condition_variable schedulable_batch_cv_;

  // Used by idle warmup threads to wait for work to enter the system. Notified
  // whenever a warmup batch becomes schedulable.
  condition_variable warmup_scheduler_cv_;

  // Threads that process batches obtained from the queues.
  std::vector<std::unique_ptr<PeriodicFunction>> batch_threads_
      TF_GUARDED_BY(mu_);

  // Threads that process only warmup batches obtained from the queues.
  std::vector<std::unique_ptr<PeriodicFunction>> warmup_threads_
      TF_GUARDED_BY(mu_);

  SharedBatchScheduler(const SharedBatchScheduler&) = delete;
  void operator=(const SharedBatchScheduler&) = delete;
};

//////////
// Implementation details follow. API users need not read.

namespace internal {
// Fails a task that `split_input_task_func` failed to split with `status`. If
// the function left the task in `task`, finishes it with the error. Otherwise
// the function took the task: finishes the subtasks that it made, in
// `output_tasks`, for the task to complete with the error.
template <typename TaskType>
void FinishTaskOfFailedSplit(
    const absl::Status& status, const std::unique_ptr<TaskType>& task,
    const std::vector<std::unique_ptr<TaskType>>& output_tasks) {
  if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
    if (task != nullptr) {
      task->FinishTask(status);
      return;
    }
    for (const std::unique_ptr<TaskType>& output_task : output_tasks) {
      if (output_task != nullptr) {
        output_task->FinishTask(status);
      }
    }
  }
}

// A priority queue of tasks, designed to be used with
// SharedBatchScheduler when `enable_priority_aware_batch_scheduler` is true.
// Tasks are stored in a priority queue ordered by criticality, latency
// priority, admission order, and arrival time. When forming a batch, tasks are
// drawn based on their priority: higher criticality tasks first, then higher
// latency priority ones, then lower admission order ones. Tasks that tie on
// all three are processed in FIFO order.
template <typename TaskType>
class PriorityTaskQueue {
 public:
  // Orderable key of a task: the task with the smallest key is processed first.
  // That is the task with the highest criticality, then the highest latency
  // priority, then the lowest admission order, then the earliest start time.
  struct TaskPriorityKey {
    tsl::criticality::Criticality criticality;
    int32_t latency_priority;
    int64_t admission_order;
    uint64_t start_time_micros;

    // Returns the key of a task with the given criticality and start time,
    // default latency priority, and unset admission order.
    static constexpr TaskPriorityKey FromCriticality(
        tsl::criticality::Criticality criticality, uint64_t start_time_micros) {
      return {criticality, kDefaultLatencyPriority, kUnsetAdmissionOrder,
              start_time_micros};
    }

    constexpr bool operator<(const TaskPriorityKey& other) const {
      if (criticality != other.criticality) {
        return criticality > other.criticality;
      }
      if (latency_priority != other.latency_priority) {
        return latency_priority > other.latency_priority;
      }
      if (admission_order != other.admission_order) {
        return admission_order < other.admission_order;
      }
      return start_time_micros < other.start_time_micros;
    }
  };

  explicit PriorityTaskQueue(
      const std::vector<int32_t>& allowed_batch_sizes,
      absl::string_view batch_padding_policy, size_t max_queue_depth,
      std::function<
          absl::Status(std::unique_ptr<TaskType>* input_task,
                       int first_output_task_size, int input_batch_size_limit,
                       std::vector<std::unique_ptr<TaskType>>* output_tasks)>
          split_input_task_func,
      bool enable_large_batch_splitting, bool enable_task_resplit,
      bool enable_lazy_cancellation_filtering, size_t max_execution_batch_size,
      int64_t batch_timeout_micros,
      const absl::flat_hash_map<tsl::criticality::Criticality, int64_t>&
          criticality_batch_timeout_micros,
      bool disable_padding, ModelBatchStats* model_batch_stats, Env* env)
      : start_times_(batch_timeout_micros, criticality_batch_timeout_micros),
        allowed_batch_sizes_(allowed_batch_sizes),
        batch_padding_policy_(batch_padding_policy),
        max_queue_depth_(max_queue_depth),
        split_input_task_func_(split_input_task_func),
        enable_large_batch_splitting_(enable_large_batch_splitting),
        enable_task_resplit_(enable_task_resplit),
        enable_lazy_cancellation_filtering_(enable_lazy_cancellation_filtering),
        max_execution_batch_size_(max_execution_batch_size),
        disable_padding_(disable_padding),
        model_batch_stats_(model_batch_stats),
        env_(env) {}

  // If queue has capacity, adds task to queue and returns OK.
  // If task is larger than max_queue_depth_, returns InvalidArgumentError
  // without evicting any task.
  // If queue doesn't have capacity:
  // - If task has a strictly higher (criticality, latency_priority) than the
  //   lowest priority task in queue, evicts lowest priority tasks until there
  //   is capacity, adds task to queue and returns OK. Within the lowest
  //   (criticality, latency_priority), the task with the highest (or unset)
  //   admission order is evicted first. Tasks of the same criticality and
  //   latency priority never evict each other, regardless of admission order.
  // - Otherwise, returns UnavailableError.
  // The entire task is either accepted or rejected; partial acceptance is not
  // supported.
  absl::Status AddTask(std::unique_ptr<TaskType>* task,
                       uint64_t start_time_micros) {
    // A task larger than the whole queue can never be admitted, so reject it
    // with a permanent error before evicting lower-priority tasks on its
    // behalf.
    if ((*task)->size() > max_queue_depth_) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Task size %zu is larger than the max queue depth %zu.",
          (*task)->size(), max_queue_depth_));
    }

    const TaskPriorityKey new_task_key{
        GetCriticality(**task), GetLatencyPriority(**task),
        GetAdmissionOrder(**task), start_time_micros};

    while ((*task)->size() > max_queue_depth_ - current_queue_size_ &&
           !tasks_.empty()) {
      // Evict if necessary
      auto it = std::prev(tasks_.end());
      const QueueEntry& eviction_candidate = *it;

      // The entry that would be processed last: of the lowest (criticality,
      // latency_priority), the one with the highest (or unset) admission order.
      // Only evict across strictly different (criticality, latency_priority)
      // bands to avoid intra-band eviction cascades under retries.
      absl::string_view eviction_reason;
      if (new_task_key.criticality > eviction_candidate.key.criticality) {
        eviction_reason = kPriorityQueueEvictionReasonCriticality;
      } else if (new_task_key.criticality ==
                     eviction_candidate.key.criticality &&
                 new_task_key.latency_priority >
                     eviction_candidate.key.latency_priority) {
        eviction_reason = kPriorityQueueEvictionReasonLatencyPriority;
      }

      if (!eviction_reason.empty()) {
        // Evict lower-priority tasks to make room for a higher-priority task,
        // even if the higher-priority task may end up being rejected. This is
        // necessary to prevent priority inversion, where a low-priority task
        // could occupy queue space and prevent a high-priority task from being
        // admitted.
        QueueEntry evicted_entry = RemoveEntryInternal(it);
        RecordPriorityQueueEvictedTaskMetrics(evicted_entry.task->size(),
                                              eviction_reason);

        if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
          evicted_entry.task->FinishTask(absl::UnavailableError(absl::StrFormat(
              "Task evicted due to priority queue full. Reason: %s.",
              eviction_reason)));
        }
      } else {
        return absl::UnavailableError(
            "The priority queue to which this task was submitted is full; "
            "and the task priority is too low to evict other tasks.");
      }
    }

    // The task fits at this point: the loop only exits without returning when
    // there is room for the task or the queue is empty, and an empty queue has
    // room for any task that passed the size check above.
    DCHECK_LE((*task)->size(), max_queue_depth_ - current_queue_size_);
    AddEntryInternal({std::move(*task), new_task_key});
    return absl::OkStatus();
  }

  // Returns tasks whose sizes sum up to `size`; highest priority tasks are
  // considered first. Within a priority, tasks with a lower admission order
  // are considered first, then tasks that came first.
  std::vector<std::unique_ptr<TaskType>> RemoveTask(int size) {
    std::vector<std::unique_ptr<TaskType>> tasks_to_schedule;
    int remaining_size = size;

    // Get current timestamp outside the loop to avoid repeated calls.
    const absl::Time now = absl::FromUnixMicros(env_->NowMicros());

    while (remaining_size > 0 && !tasks_.empty()) {
      auto it = tasks_.begin();

      // TODO(b/491965163): Consider optimizing by evicting the highest priority
      // task if the shared status is an error potentially due to an evicted
      // sibling/sub-task.

      // Lazy cancellation: skip cancelled/timed-out tasks first.
      if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
        if (enable_lazy_cancellation_filtering_) {
          if (it->task->IsDeadlineExceeded(now)) {
            QueueEntry timed_out_entry = RemoveEntryInternal(it);
            RecordLazyCancelledTaskMetrics(
                timed_out_entry.task->size(),
                kLazyCancellationReasonDeadlineExceeded);
            timed_out_entry.task->FinishTask(absl::DeadlineExceededError(
                "Task cancelled: RPC deadline exceeded."));
            continue;
          }
          if (it->task->IsCancelled()) {
            QueueEntry cancelled_entry = RemoveEntryInternal(it);
            RecordLazyCancelledTaskMetrics(cancelled_entry.task->size(),
                                           kLazyCancellationReasonRpcCancelled);
            cancelled_entry.task->FinishTask(
                absl::CancelledError("Task cancelled: RPC is cancelled."));
            continue;
          }
        }
      }

      // If task fits just add it to tasks_to_schedule.
      if (it->task->size() <= remaining_size) {
        QueueEntry highest_priority_entry = RemoveEntryInternal(it);
        remaining_size -= highest_priority_entry.task->size();
        tasks_to_schedule.push_back(std::move(highest_priority_entry.task));
        continue;
      }

      // If task does not fit, check if we can split it.
      if (CanSplitTask(*(it->task))) {
        QueueEntry highest_priority_entry = RemoveEntryInternal(it);
        std::unique_ptr<TaskType> highest_priority_task_ptr =
            std::move(highest_priority_entry.task);
        std::vector<std::unique_ptr<TaskType>> output_tasks;
        absl::Status status =
            split_input_task_func_(&highest_priority_task_ptr, remaining_size,
                                   max_execution_batch_size_, &output_tasks);

        if (!status.ok()) {
          LOG_EVERY_N_SEC(ERROR, 60) << "Failed to split task: " << status;
          // Fail the task. It is not put back in the queue: its split would
          // be tried again for every batch, ahead of the tasks behind it.
          FinishTaskOfFailedSplit(status, highest_priority_task_ptr,
                                  output_tasks);
          // Fill the batch from the tasks behind it, as for a cancelled task.
          continue;
        }

        // First task fits.
        remaining_size -= output_tasks[0]->size();

        tasks_to_schedule.push_back(std::move(output_tasks[0]));

        for (size_t i = 1; i < output_tasks.size(); ++i) {
          AddEntryInternal(
              {std::move(output_tasks[i]), highest_priority_entry.key});
        }
      }

      // The task does not fit and we cannot split it. Leave it for the next
      // batch to prevent priority inversion.
      break;
    }
    return tasks_to_schedule;
  }

  // Returns the key of the task that RemoveTask() considers first, or
  // nullopt if the queue is empty.
  std::optional<TaskPriorityKey> PeekTaskPriorityKey() const {
    if (tasks_.empty()) {
      return std::nullopt;
    }
    return tasks_.begin()->key;
  }

  bool empty() const { return tasks_.empty(); }

  int num_tasks() const { return tasks_.size(); }

  size_t size() const { return current_queue_size_; }

  size_t max_queue_depth() const { return max_queue_depth_; }

  bool IsSchedulable() const {
    if (empty()) return false;
    return size() >= max_execution_batch_size_ ||
           start_times_.HasTimedOutRequest(env_->NowMicros());
  }

  // Returns the current number of enqueued tasks with the given criticality.
  int num_tasks(tsl::criticality::Criticality criticality) const {
    return gtl::FindWithDefault(num_tasks_by_criticality_, criticality, 0);
  }

  // Returns the current summed size (sum of task sizes) of all enqueued tasks
  // with the given criticality.
  size_t size(tsl::criticality::Criticality criticality) const {
    return gtl::FindWithDefault(size_by_criticality_, criticality, size_t{0});
  }

  // Returns a batch of tasks from the queue if the batch is ready to be
  // executed. Otherwise, returns nullptr.
  // BatchPaddingPolicy is applied to determine the optimal batch size.
  std::unique_ptr<Batch<TaskType>> ScheduleBatch() {
    if (!IsSchedulable()) {
      return nullptr;
    }
    size_t candidate_size =
        std::min(static_cast<size_t>(size()), max_execution_batch_size_);
    int32_t tasks_to_schedule = ApplyBatchPaddingPolicy(
        candidate_size, allowed_batch_sizes_, disable_padding_,
        batch_padding_policy_, model_batch_stats_);
    std::vector<std::unique_ptr<TaskType>> tasks =
        RemoveTask(tasks_to_schedule);

    // If batching down yielded no tasks (e.g. the head task is unsplittable and
    // larger than tasks_to_schedule), fall back to initial candidate_size to
    // avoid livelock.
    if (tasks.empty() && tasks_to_schedule < candidate_size) {
      tasks = RemoveTask(candidate_size);
    }

    // If no tasks could be dequeued (e.g. all tasks were filtered out by lazy
    // cancellation), return nullptr to avoid scheduling an empty batch.
    if (tasks.empty()) {
      return nullptr;
    }

    auto batch = std::make_unique<Batch<TaskType>>();
    for (auto& t : tasks) {
      batch->AddTask(std::move(t), env_->NowMicros());
    }
    batch->Close();
    return batch;
  }

 private:
  // Admission order of the tasks that do not have one. These are processed
  // after the tasks of the same criticality and latency priority that do.
  static constexpr int64_t kUnsetAdmissionOrder =
      std::numeric_limits<int64_t>::max();

  static constexpr int32_t kDefaultLatencyPriority = 0;
  static constexpr int32_t kNumLatencyPriorities = 2;

  struct QueueEntry {
    std::unique_ptr<TaskType> task;
    TaskPriorityKey key;

    // If qe1 < qe2, then qe1 is higher priority than qe2.
    bool operator<(const QueueEntry& other) const { return key < other.key; }
  };

  // Tracks the start times of requests and computes whether any request has
  // timed out.
  // This class is not thread-safe. Callers must handle synchronization.
  // Requires: all time arguments are provided in micros.
  class StartTimes {
   public:
    StartTimes(int64_t default_batch_timeout,
               const absl::flat_hash_map<tsl::criticality::Criticality,
                                         int64_t>& criticality_batch_timeouts)
        : default_batch_timeout_(default_batch_timeout),
          criticality_batch_timeouts_(criticality_batch_timeouts) {}

    void Insert(tsl::criticality::Criticality criticality,
                uint64_t start_time) {
      start_times_by_criticality_[criticality].insert(start_time);
    }

    void Erase(tsl::criticality::Criticality criticality, uint64_t start_time) {
      auto& start_times = start_times_by_criticality_[criticality];
      auto it = start_times.find(start_time);
      if (it != start_times.end()) {
        start_times.erase(it);
      }
    }

    bool HasTimedOutRequest(uint64_t now) const {
      for (const auto& [criticality, start_times] :
           start_times_by_criticality_) {
        if (start_times.empty()) continue;
        uint64_t earliest_start_time = *start_times.begin();
        int64_t effective_timeout = gtl::FindWithDefault(
            criticality_batch_timeouts_, criticality, default_batch_timeout_);
        if (now >= earliest_start_time + effective_timeout) {
          return true;
        }
      }
      return false;
    }

   private:
    absl::flat_hash_map<tsl::criticality::Criticality,
                        absl::btree_multiset<uint64_t>>
        start_times_by_criticality_;
    const int64_t default_batch_timeout_;
    const absl::flat_hash_map<tsl::criticality::Criticality, int64_t>
        criticality_batch_timeouts_;
  };

  tsl::criticality::Criticality GetCriticality(const TaskType& task) const {
    if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
      return task.criticality();
    }
    return tsl::criticality::Criticality::kSheddable;
  }

  int32_t GetLatencyPriority(const TaskType& task) const {
    if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
      const int32_t latency_priority = task.latency_priority();
      if (latency_priority >= 0 && latency_priority < kNumLatencyPriorities) {
        return latency_priority;
      }
    }
    return kDefaultLatencyPriority;
  }

  int64_t GetAdmissionOrder(const TaskType& task) const {
    if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
      return task.admission_order().value_or(kUnsetAdmissionOrder);
    }
    return kUnsetAdmissionOrder;
  }

  void AddEntryInternal(QueueEntry entry) {
    current_queue_size_ += entry.task->size();
    num_tasks_by_criticality_[entry.key.criticality] += 1;
    size_by_criticality_[entry.key.criticality] += entry.task->size();
    start_times_.Insert(entry.key.criticality, entry.key.start_time_micros);
    tasks_.insert(std::move(entry));
  }

  QueueEntry RemoveEntryInternal(
      typename std::multiset<QueueEntry>::iterator it) {
    auto node = tasks_.extract(it);
    QueueEntry& entry = node.value();
    current_queue_size_ -= entry.task->size();
    num_tasks_by_criticality_[entry.key.criticality] -= 1;
    size_by_criticality_[entry.key.criticality] -= entry.task->size();
    start_times_.Erase(entry.key.criticality, entry.key.start_time_micros);
    return std::move(entry);
  }

  bool CanSplitTask(const TaskType& task) const {
    if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
      // If a BatchTask is a subtask, we can split it if task resplitting and
      // large batch splitting are enabled.
      if (task.is_subtask()) {
        return enable_task_resplit_ && enable_large_batch_splitting_;
      }
    }
    return enable_large_batch_splitting_;
  }

  std::multiset<QueueEntry> tasks_;
  StartTimes start_times_;
  size_t current_queue_size_ = 0;

  // Per-criticality bookkeeping for the currently-enqueued tasks. Maintained
  // incrementally by AddEntryInternal/RemoveEntryInternal so that queue state
  // can be exported as tfstreamz metrics without scanning the multiset. A
  // criticality that has never been enqueued is absent; read these through the
  // num_tasks()/size() accessors, which treat a missing key as zero.
  absl::flat_hash_map<tsl::criticality::Criticality, int>
      num_tasks_by_criticality_;
  absl::flat_hash_map<tsl::criticality::Criticality, size_t>
      size_by_criticality_;

  const std::vector<int32_t> allowed_batch_sizes_;
  const std::string batch_padding_policy_;
  const size_t max_queue_depth_;
  const std::function<absl::Status(
      std::unique_ptr<TaskType>* input_task, int first_output_task_size,
      int input_batch_size_limit,
      std::vector<std::unique_ptr<TaskType>>* output_tasks)>
      split_input_task_func_;
  const bool enable_large_batch_splitting_;
  const bool enable_task_resplit_ = false;
  const bool enable_lazy_cancellation_filtering_;
  const size_t max_execution_batch_size_;
  const bool disable_padding_;
  ModelBatchStats* const model_batch_stats_;
  Env* const env_;
};

// A task queue for SharedBatchScheduler. Accepts tasks and accumulates them
// into batches, and dispenses those batches to be processed via a "pull"
// interface. The queue's behavior is governed by maximum batch size, timeout
// and maximum queue length parameters; see their documentation in
// SharedBatchScheduler.
//
// The queue is implemented as a deque of batches, with these invariants:
//  - The number of batches is between 1 and 'options_.max_enqueued_batches'.
//  - The back-most batch is open; the rest are closed.
//
// Submitted tasks are added to the open batch. If that batch doesn't have room
// but the queue isn't full, then that batch is closed and a new open batch is
// started.
//
// Batch pull requests are handled by dequeuing the front-most batch if it is
// closed. If the front-most batch is open (i.e. the queue contains only one
// batch) and has reached the timeout, it is immediately closed and returned;
// otherwise no batch is returned for the request.
template <typename TaskType>
class Queue {
 public:
  using ProcessBatchCallbackWithoutPaddingTasks =
      std::function<void(std::unique_ptr<Batch<TaskType>>)>;
  using ProcessBatchCallbackWithPaddingTasks =
      std::function<void(std::unique_ptr<Batch<TaskType>>,
                         std::vector<std::unique_ptr<TaskType>>)>;
  using ProcessBatchCallback =
      std::variant<ProcessBatchCallbackWithoutPaddingTasks,
                   ProcessBatchCallbackWithPaddingTasks>;

  using SchedulableBatchCallback = std::function<void()>;
  using SplitInputTaskIntoSubtasksCallback = std::function<absl::Status(
      std::unique_ptr<TaskType>* input_task, int open_batch_remaining_slot,
      int max_execution_batch_size,
      std::vector<std::unique_ptr<TaskType>>* output_tasks)>;
  // Orderable key representing the priority of a batch. Higher priority
  // batches will be prioritized for execution first (when using
  // rank_queues=true).
  // - A smaller key value is higher priority than a larger one.
  // - This is the priority of the first task of the batch. The exact values
  //   used are an implementation detail of PeekBatchPriority().
  using BatchPriorityKey =
      typename PriorityTaskQueue<TaskType>::TaskPriorityKey;

  Queue(const typename SharedBatchScheduler<TaskType>::QueueOptions& options,
        Env* env, bool enable_warmup_queue,
        ProcessBatchCallback process_batch_callback,
        SchedulableBatchCallback schedulable_batch_callback,
        SchedulableBatchCallback schedulable_warmup_batch_callback);

  // Illegal to destruct unless the queue is empty.
  ~Queue();

  // Submits a task to the queue, with the same semantics as
  // BatchScheduler::Schedule().
  absl::Status Schedule(std::unique_ptr<TaskType>* task);

  // Returns the number of enqueued tasks, with the same semantics as
  // BatchScheduler::NumEnqueuedTasks().
  size_t NumEnqueuedTasks() const;

  // Returns the queue capacity, with the same semantics as
  // BatchScheduler::SchedulingCapacity().
  size_t SchedulingCapacity() const;

  // Returns a snapshot of the per-criticality priority queue state, or nullopt
  // when `enable_priority_aware_batch_scheduler` is false (in which case there
  // is no priority-aware queue to report on). See PriorityQueueState in
  // batch_scheduler.h.
  std::optional<PriorityQueueState> GetPriorityQueueState() const;

  // Returns the maximum allowed size of tasks submitted to the queue.
  size_t max_task_size() const { return options_.input_batch_size_limit; }

  // Returns the maximum allowed size of tasks to be executed.
  // Returned value would be less than or equal to the maximum allowed input
  // size that's provided by caller of batch scheduler.
  size_t max_execution_batch_size() const { return max_execution_batch_size_; }

  // Called by a thread that is ready to process a batch, to request one from
  // this queue. Either returns a batch that is ready to be processed, or
  // nullptr if the queue declines to schedule a batch at this time. If it
  // returns a batch, the batch is guaranteed to be closed.
  typename SharedBatchScheduler<TaskType>::BatchTaskUniquePtr ScheduleBatch();

  // Called by a warmup thread to request a batch from this queue.
  // Returns a batch of warmup tasks if available, or nullptr.
  std::unique_ptr<Batch<TaskType>> ScheduleWarmupBatch();

  // Without mutating the queue, checks if ScheduleBatch() will return a valid
  // batch and if so will return the priority of that batch.
  std::optional<BatchPriorityKey> PeekBatchPriority() const;

  // Retrieves the low priority tasks that can be padded to a high priority
  // batch of the specified size.
  std::vector<std::unique_ptr<TaskType>> GetLowPriorityTasksForPadding(
      size_t batch_size);

  // Processes a batch that has been returned earlier by ScheduleBatch().
  void ProcessBatch(std::unique_ptr<Batch<TaskType>> batch,
                    std::vector<std::unique_ptr<TaskType>> padding_task);

  // Processes a batch that has been returned earlier by ScheduleWarmupBatch().
  void ProcessWarmupBatch(std::unique_ptr<Batch<TaskType>> batch);

  // Determines whether the queue is empty, i.e. has no tasks waiting or being
  // processed.
  bool IsEmpty() const;

  // Marks the queue closed, and waits until it is empty.
  void CloseAndWaitUntilEmpty();

  bool closed() const TF_NO_THREAD_SAFETY_ANALYSIS { return closed_.load(); }

  void EnableWarmupQueue() {
    mutex_lock l(mu_);
    enable_warmup_queue_ = true;
  }

 private:
  PriorityTaskQueue<TaskType> tasks_priority_queue_ TF_GUARDED_BY(mu_);

  // Computes the max_execution_batch_size of the queue based on queue options.
  static size_t GetMaxExecutionBatchSize(
      const typename SharedBatchScheduler<TaskType>::QueueOptions& options) {
    // If `enable_large_batch_splitting`, returns `max_execution_batch_size`
    // configured by user options directly; returns `input_batch_size_limit`
    // otherwise.
    //
    // Note `input_batch_size_limit` is used for backward compatibitliy ->
    // users may not specify `max_execution_batch_size` explicitly.
    if (options.enable_large_batch_splitting) {
      return options.max_execution_batch_size;
    } else {
      return options.input_batch_size_limit;
    }
  }

  // Same as IsEmpty(), but assumes the caller already holds a lock on 'mu_'.
  bool IsEmptyInternal() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Wakes up CloseAndWaitUntilEmpty(), if it is waiting, once the queue is
  // empty.
  void NotifyIfEmpty() TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns true iff `max_in_flight_batches` is set and this queue already has
  // that many batches being processed by batch threads.
  bool IsAtInFlightBatchLimit() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return options_.max_in_flight_batches > 0 &&
           num_batches_being_processed_ >= options_.max_in_flight_batches;
  }

  // Invokes `process_batch_callback_` on `batch`.
  void InvokeProcessBatchCallback(
      std::unique_ptr<Batch<TaskType>> batch,
      std::vector<std::unique_ptr<TaskType>> padding_task);

  // Returns true iff the task is a low priority task based on the queue option.
  bool IsLowPriorityTask(std::unique_ptr<TaskType>* task);

  // Returns true iff the task is a warmup task based on the queue option.
  bool IsWarmupTask(std::unique_ptr<TaskType>* task)
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Implementation of Schedule above. Enqueues `task` as it
  // is or split it inline (eagerly) to form batches to be processed by
  // `Queue<TaskType>::ProcessBatch`
  absl::Status ScheduleWithoutOrEagerSplitImpl(std::unique_ptr<TaskType>* task)
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Pads the open batch until it is full with low priority tasks.
  void PadOpenBatchWithLowPriorityTasks() TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Closes the open batch residing at the back of std::deque, and inserts a
  // fresh open batch behind it.
  void StartNewBatch() TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Split `input task` into `output_tasks` according to 'task_sizes'.
  absl::Status SplitInputBatchIntoSubtasks(
      std::unique_ptr<TaskType>* input_task,
      std::vector<std::unique_ptr<TaskType>>* output_tasks)
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns whether PeekBatchPriorityImpl() returns a priority: the queue is
  // below `max_in_flight_batches`, and either the priority-aware queue is
  // schedulable or a legacy closed/open batch is schedulable. Does not cover
  // standalone low-priority batches from ScheduleLowPriorityBatch().
  bool HasSchedulableBatch() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  std::optional<BatchPriorityKey> PeekBatchPriorityImpl() const
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Determines whether the low priority tasks in `low_priority_tasks_` can
  // form a batch on their own. If yes, returns a batch that is ready to be
  // processed. Otherwise, returns an empty unique_ptr.
  std::unique_ptr<Batch<TaskType>> ScheduleLowPriorityBatch()
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Same as SchedulingCapacity(), but assumes the caller already holds a
  // lock on 'mu_'.
  size_t SchedulingCapacityInternal() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns an error if queue doesn't have capacity for this task.
  //
  // `task` must outlive this method.
  absl::Status ValidateBatchTaskQueueCapacity(TaskType* task) const
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns an error if the low priority task queue doesn't have capacity for
  // this task using the low priority batch options. Since the low priority
  // tasks are not batched until they get scheduled, it only checks that a
  // single task does not it exceed input batch size limit and the total size
  // of the tasks in the queue does not exceed the max batch size * max
  // enqueued batch sizes.
  absl::Status ValidateLowPriorityTaskQueueCapacity(const TaskType& task) const
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // The task size of the last batch in the queue.
  size_t tail_batch_task_size() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns the number of enqueued batches.
  int64_t num_enqueued_batches() const TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Gets the appropriate batches.
  std::deque<std::unique_ptr<Batch<TaskType>>>& GetBatches()
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Gets the appropriate batches (const version).
  const std::deque<std::unique_ptr<Batch<TaskType>>>& GetBatches() const
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Gets the low priority task queue.
  TaskQueue<TaskType>& GetLowPriorityTaskQueue()
      TF_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Retrieves the tasks up to the specified size from the low priority task
  // queue. It will immediately return an empty vector when
  // enable_priority_queue is false.
  std::vector<std::unique_ptr<TaskType>> GetLowPriorityTasks(size_t size);

  const typename SharedBatchScheduler<TaskType>::QueueOptions options_;

  // The environment to use.
  Env* env_;

  // If true, queue implementation splits warmup inputs from regular inputs,
  // which will be processed by a separate pool of warmup threads.
  // Requires: `num_warmup_batch_threads` > 0 in the scheduler's options.
  bool enable_warmup_queue_ TF_GUARDED_BY(mu_) = false;

  // The maximum batch size to be executed by `Queue::ProcessBatch`.
  // See the comment of QueueOptions and helper function
  // `GetMaxExecutionBatchSize` for more details on what it means.
  const size_t max_execution_batch_size_;

  // A callback invoked to process a batch of work units. Always invoked from
  // a batch or warmup thread.
  ProcessBatchCallback process_batch_callback_;

  // A callback invoked to notify the scheduler that a new batch has become
  // schedulable.
  SchedulableBatchCallback schedulable_batch_callback_;

  // A callback invoked to notify the scheduler that a new warmup batch has
  // become schedulable.
  SchedulableBatchCallback schedulable_warmup_batch_callback_;

  mutable mutex mu_;

  // Whether this queue can accept new tasks. This variable is monotonic: it
  // starts as false, and then at some point gets set to true and remains true
  // for the duration of this object's life.
  std::atomic<bool> closed_ TF_GUARDED_BY(mu_){false};

  // The enqueued tasks for warmup inputs.
  // There should be at most one warmup task in the queue at any given time.
  TaskQueue<TaskType> warmup_tasks_ TF_GUARDED_BY(mu_);

  // The enqueued tasks for low priority inputs.
  // Each element corresponds to a task to be dequeued. These tasks to be
  // consumed by `Queue<TaskType>::ProcessBatch` to either pad the high
  // priority batches below or form their own batch to be executed.
  TaskQueue<TaskType> low_priority_tasks_ TF_GUARDED_BY(mu_);

  // The enqueued batches for high priority input.
  // Each element corresponds to a task to be dequeued and processed by
  // `Queue<TaskType>::ProcessBatch`.
  std::deque<std::unique_ptr<Batch<TaskType>>> high_priority_batches_
      TF_GUARDED_BY(mu_);

  // The counter of the TraceMe context ids.
  uint64_t traceme_context_id_counter_ TF_GUARDED_BY(mu_) = 0;

  // The time at which the first task was added to the open (back-most) batch
  // in 'high_priority_batches_'. Valid iff that batch contains at least one
  // task.
  //
  // Note that when using a batch padding policy other than PAD_UP, this field
  // might contain an approximate value.
  uint64_t open_batch_start_time_micros_ TF_GUARDED_BY(mu_);

  // Whether this queue contains a batch that is eligible to be scheduled.
  // Used to keep track of when to call 'schedulable_batch_callback_'.
  bool schedulable_batch_ TF_GUARDED_BY(mu_) = false;

  // The number of batches currently being processed by batch threads.
  // Incremented in ScheduleBatch() and decremented in ProcessBatch().
  int num_batches_being_processed_ TF_GUARDED_BY(mu_) = 0;

  // The number of batches currently being processed by warmup threads.
  // Incremented in ScheduleWarmupBatch() and decremented in
  // ProcessWarmupBatch().
  int num_warmup_batches_being_processed_ TF_GUARDED_BY(mu_) = 0;

  // Used by CloseAndWaitUntilEmpty() to wait until the queue is empty, for
  // the case in which the queue is not empty when CloseAndWaitUntilEmpty()
  // starts. NotifyIfEmpty() notifies and resets it once the queue is empty.
  absl::Notification* empty_notification_ TF_GUARDED_BY(mu_) = nullptr;

  Queue(const Queue&) = delete;
  void operator=(const Queue&) = delete;
};

// A RAII-style object that points to a Queue and implements
// the BatchScheduler API. To be handed out to clients who call AddQueue().
template <typename TaskType>
class QueueHandle : public BatchScheduler<TaskType> {
 public:
  QueueHandle(std::shared_ptr<SharedBatchScheduler<TaskType>> scheduler,
              Queue<TaskType>* queue);
  ~QueueHandle() override;

  absl::Status Schedule(std::unique_ptr<TaskType>* task) override;
  size_t NumEnqueuedTasks() const override;
  size_t SchedulingCapacity() const override;

  size_t max_task_size() const override { return queue_->max_task_size(); }

  std::optional<PriorityQueueState> GetPriorityQueueState() const override {
    return queue_->GetPriorityQueueState();
  }

 private:
  // The scheduler that owns 'queue_'.
  std::shared_ptr<SharedBatchScheduler<TaskType>> scheduler_;

  // The queue this handle wraps. Owned by 'scheduler_', which keeps it alive at
  // least until this class's destructor closes it.
  Queue<TaskType>* queue_;

  QueueHandle(const QueueHandle&) = delete;
  void operator=(const QueueHandle&) = delete;
};

}  // namespace internal

template <typename TaskType>
absl::Status SharedBatchScheduler<TaskType>::Create(
    const Options& options,
    std::shared_ptr<SharedBatchScheduler<TaskType>>* scheduler) {
  if (options.num_batch_threads < 1) {
    return errors::InvalidArgument("num_batch_threads must be positive; was ",
                                   options.num_batch_threads);
  }

  if (options.use_global_scheduler && !options.shared_scheduler_key.empty()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "use_global_scheduler and shared_scheduler_key must not both be set; "
        "shared_scheduler_key was '%s'",
        options.shared_scheduler_key));
  }

  if (options.use_global_scheduler) {
    static std::shared_ptr<SharedBatchScheduler<TaskType>>* global_scheduler =
        [&]() {
          return new std::shared_ptr<SharedBatchScheduler<TaskType>>(
              new SharedBatchScheduler<TaskType>(options));
        }();
    (*global_scheduler)->MaybeGrowThreads(options);
    *scheduler = *global_scheduler;
    return absl::OkStatus();
  }

  if (!options.shared_scheduler_key.empty()) {
    return GetOrCreateSharedScheduler(options, scheduler);
  }

  scheduler->reset(new SharedBatchScheduler<TaskType>(options));
  return absl::OkStatus();
}

template <typename TaskType>
absl::Status SharedBatchScheduler<TaskType>::GetOrCreateSharedScheduler(
    const Options& options,
    std::shared_ptr<SharedBatchScheduler<TaskType>>* scheduler) {
  // The registry holds only weak references, so a shared scheduler is
  // destroyed (joining its threads) when its last user releases it, and never
  // while `registry->mu` is held.
  struct Registry {
    mutex mu;
    absl::flat_hash_map<std::string,
                        std::weak_ptr<SharedBatchScheduler<TaskType>>>
        schedulers TF_GUARDED_BY(mu);
  };
  static auto* registry = new Registry();

  std::shared_ptr<SharedBatchScheduler<TaskType>> shared_scheduler;
  bool created = false;
  {
    mutex_lock l(registry->mu);
    absl::erase_if(registry->schedulers,
                   [](const auto& entry) { return entry.second.expired(); });
    std::weak_ptr<SharedBatchScheduler<TaskType>>& entry =
        registry->schedulers[options.shared_scheduler_key];
    shared_scheduler = entry.lock();
    if (shared_scheduler == nullptr) {
      shared_scheduler.reset(new SharedBatchScheduler<TaskType>(options));
      entry = shared_scheduler;
      created = true;
    }
  }
  if (!created) {
    // The existing scheduler keeps its options, so a caller that needs other
    // ones cannot share it.
    if (options.rank_queues != shared_scheduler->options_.rank_queues) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Shared batch scheduler '%s' already exists with rank_queues=%s; "
          "rank_queues was %s",
          options.shared_scheduler_key,
          shared_scheduler->options_.rank_queues ? "true" : "false",
          options.rank_queues ? "true" : "false"));
    }
    if (options.env != shared_scheduler->options_.env) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Shared batch scheduler '%s' already exists with a different env",
          options.shared_scheduler_key));
    }
    shared_scheduler->MaybeGrowThreads(options);
  }
  *scheduler = std::move(shared_scheduler);
  return absl::OkStatus();
}

template <typename TaskType>
SharedBatchScheduler<TaskType>::~SharedBatchScheduler() {
  // Wait until the batch threads finish clearing out and deleting the closed
  // queues.
  for (;;) {
    {
      mutex_lock l(mu_);
      if (queues_.empty()) {
        break;
      }
    }
    const int64_t kSleepTimeMicros = 100;
    options_.env->SleepForMicroseconds(kSleepTimeMicros);
  }
  // Delete the batch threads before allowing state the threads may access (e.g.
  // 'mu_') to be deleted. The threads are moved out under the lock and joined
  // outside it, since they acquire 'mu_'.
  std::vector<std::unique_ptr<PeriodicFunction>> batch_threads;
  std::vector<std::unique_ptr<PeriodicFunction>> warmup_threads;
  {
    mutex_lock l(mu_);
    batch_threads = std::move(batch_threads_);
    warmup_threads = std::move(warmup_threads_);
  }
  batch_threads.clear();
  // Warmup threads sleep for a long time, so we need to notify them to
  // wake up and exit.
  warmup_scheduler_cv_.notify_all();
  warmup_threads.clear();
}

template <typename TaskType>
absl::Status SharedBatchScheduler<TaskType>::AddQueue(
    const QueueOptions& options, ProcessBatchCallback process_batch_callback,
    std::unique_ptr<BatchScheduler<TaskType>>* queue) {
  QueueOptions rewrite_options = options;
  if ((!rewrite_options.enable_large_batch_splitting) &&
      rewrite_options.max_enqueued_batches == 0) {
    // Many existing models (with very low QPS) rely on this option to be >0.
    // Rewrite and set this to one and retain old behavior to allow such models
    // to continue to work.
    //
    // Note, technically an invalid-argument error should be returned, but
    // that may break such models.
    rewrite_options.max_enqueued_batches = 1;
  }
  if (rewrite_options.enable_priority_aware_batch_scheduler &&
      rewrite_options.disable_padding) {
    LOG(WARNING) << "disable_padding is not supported when "
                    "enable_priority_aware_batch_scheduler is true; overriding "
                    "disable_padding to false.";
    rewrite_options.disable_padding = false;
  }
  return AddQueueAfterRewritingOptions(rewrite_options, process_batch_callback,
                                       queue);
}

template <typename TaskType>
absl::Status SharedBatchScheduler<TaskType>::AddQueueAfterRewritingOptions(
    const QueueOptions& options, ProcessBatchCallback process_batch_callback,
    std::unique_ptr<BatchScheduler<TaskType>>* queue) {
  if (options.input_batch_size_limit == 0) {
    return errors::InvalidArgument(
        "input_batch_size_limit must be positive; was ",
        options.input_batch_size_limit);
  }
  if (options.batch_timeout_micros < 0) {
    return errors::InvalidArgument(
        "batch_timeout_micros must be non-negative; was ",
        options.batch_timeout_micros);
  }
  if (options.max_enqueued_batches == 0) {
    return errors::InvalidArgument(
        "max_enqueued_batches must be positive; was ",
        options.max_enqueued_batches);
  }
  if (options.max_in_flight_batches < 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("max_in_flight_batches must be non-negative; was %d",
                        options.max_in_flight_batches));
  }

  if (options.enable_large_batch_splitting &&
      options.split_input_task_func == nullptr) {
    return errors::InvalidArgument(
        "split_input_task_func must be specified when split_input_task is "
        "true: ",
        options.enable_large_batch_splitting);
  }

  if (options.enable_large_batch_splitting &&
      (options.input_batch_size_limit < options.max_execution_batch_size)) {
    return errors::InvalidArgument(
        "When enable_large_batch_splitting is true, input_batch_size_limit "
        "must be "
        "greater than or equal to max_execution_batch_size.",
        options.enable_large_batch_splitting, options.input_batch_size_limit,
        options.max_execution_batch_size);
  }

  if (options.enable_priority_aware_batch_scheduler) {
    const auto& criticality_timeouts = options.priority_aware_scheduler_options
                                           .criticality_batch_timeout_micros;
    for (const auto& [criticality, timeout] : criticality_timeouts) {
      if (timeout < 0) {
        return absl::InvalidArgumentError(
            absl::StrFormat("criticality_batch_timeout_micros must contain "
                            "nonnegative values; found negative timeout %d for "
                            "criticality %d.",
                            timeout, static_cast<int>(criticality)));
      }
    }
    if (!criticality_timeouts.empty()) {
      for (const auto criticality :
           tsl::criticality::kAllCriticalitiesDescending) {
        if (!criticality_timeouts.contains(criticality)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "criticality_batch_timeout_micros must specify timeouts for each "
              "criticality, but criticality %d is missing.",
              static_cast<int>(criticality)));
        }
      }
    }
    if (options.mixed_priority_batching_policy !=
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize) {
      LOG(WARNING)
          << "Mixed priority batching policy is not supported when "
             "enable_priority_aware_batch_scheduler is true. Priority aware "
             "batch scheduler's default behavior of padding with low priority "
             "tasks up to the max batch size will be used. User set policy: "
          << GetMixedPriorityBatchingPolicyString(
                 options.mixed_priority_batching_policy)
                 .value_or("unknown");
    }
    if (options.priority_aware_scheduler_options.max_queue_depth == 0) {
      return absl::InvalidArgumentError(
          "If enable_priority_aware_batch_scheduler is true, "
          "max_queue_depth must be positive.");
    }
  }

  auto schedulable_batch_callback = [this] {
    mutex_lock l(mu_);
    schedulable_batch_cv_.notify_one();
  };
  auto schedulable_warmup_batch_callback = [this] {
    mutex_lock l(mu_);
    warmup_scheduler_cv_.notify_one();
  };
  auto internal_queue =
      std::unique_ptr<internal::Queue<TaskType>>(new internal::Queue<TaskType>(
          options, options_.env, /*enable_warmup_queue=*/false,
          process_batch_callback, schedulable_batch_callback,
          schedulable_warmup_batch_callback));
  auto handle = std::unique_ptr<BatchScheduler<TaskType>>(
      new internal::QueueHandle<TaskType>(this->shared_from_this(),
                                          internal_queue.get()));
  {
    mutex_lock l(mu_);
    if (!warmup_threads_.empty()) {
      internal_queue->EnableWarmupQueue();
    }
    queues_.push_back(std::move(internal_queue));
    if (next_queue_to_schedule_ == queues_.end()) {
      next_queue_to_schedule_ = queues_.begin();
    }
  }
  *queue = std::move(handle);
  return absl::OkStatus();
}

template <typename TaskType>
SharedBatchScheduler<TaskType>::SharedBatchScheduler(const Options& options)
    : options_(options), next_queue_to_schedule_(queues_.end()) {
  MaybeGrowThreads(options);
}

template <typename TaskType>
void SharedBatchScheduler<TaskType>::MaybeGrowThreads(const Options& options) {
  mutex_lock l(mu_);
  const size_t old_num_batch_threads = batch_threads_.size();
  const size_t old_num_warmup_threads = warmup_threads_.size();
  PeriodicFunction::Options periodic_fn_options;
  periodic_fn_options.thread_name_prefix =
      strings::StrCat(options_.thread_pool_name, "_");
  periodic_fn_options.startup_delay_micros =
      options_.batch_threads_startup_delay_micros;
  periodic_fn_options.env = options_.env;
  // MaybeGrowThreads() may be called multiple times for global or keyed
  // schedulers; start from the current pool size so only additional threads are
  // spawned.
  for (int i = static_cast<int>(old_num_batch_threads);
       i < options.num_batch_threads; ++i) {
    auto thread = std::make_unique<PeriodicFunction>(
        [this] { this->ThreadLogic(); },
        0 /* function invocation interval time */, periodic_fn_options);
    batch_threads_.push_back(std::move(thread));
  }
  int num_warmup_batch_threads =
      std::min(options.num_warmup_batch_threads, port::MaxParallelism());
  for (int i = static_cast<int>(old_num_warmup_threads);
       i < num_warmup_batch_threads; ++i) {
    auto thread = std::make_unique<PeriodicFunction>(
        [this] { this->WarmupThreadLogic(); },
        0 /* function invocation interval time */, periodic_fn_options);
    warmup_threads_.push_back(std::move(thread));
  }
  if (!options_.shared_scheduler_key.empty() &&
      (batch_threads_.size() > old_num_batch_threads ||
       warmup_threads_.size() > old_num_warmup_threads)) {
    LOG(INFO) << "Shared batch scheduler '" << options_.shared_scheduler_key
              << "' now has " << batch_threads_.size() << " batch threads and "
              << warmup_threads_.size() << " warmup threads.";
  }
  if (old_num_warmup_threads == 0 && !warmup_threads_.empty()) {
    for (auto& queue : queues_) {
      queue->EnableWarmupQueue();
    }
  }
}

template <typename TaskType>
bool SharedBatchScheduler<TaskType>::BatchExists(
    const BatchTaskUniquePtr& batch_to_process) {
  return batch_to_process != nullptr;
}

template <typename TaskType>
void SharedBatchScheduler<TaskType>::GetNextWorkItem_Locked(
    internal::Queue<TaskType>** queue_for_batch_out,
    BatchTaskUniquePtr* batch_to_process_out) {
  BatchTaskUniquePtr batch_to_process;
  internal::Queue<TaskType>* queue_for_batch = nullptr;
  std::optional<typename internal::Queue<TaskType>::BatchPriorityKey>
      batch_priority_key;
  const int num_queues = queues_.size();
  for (int num_queues_tried = 0;
       !BatchExists(batch_to_process) && num_queues_tried < num_queues;
       ++num_queues_tried) {
    DCHECK(next_queue_to_schedule_ != queues_.end());

    // If a closed queue has no batch to schedule and is empty, it will never
    // yield any further batches so we can drop it. (A closed queue at its
    // `max_in_flight_batches` limit also has no batch to schedule, but it is
    // not empty while its batches are being processed.) To avoid a race, we
    // take a snapshot of the queue's closedness state *before* calling
    // ScheduleBatch().
    const bool queue_closed = (*next_queue_to_schedule_)->closed();

    bool queue_has_work = false;

    if (options_.rank_queues) {
      auto key = (*next_queue_to_schedule_)->PeekBatchPriority();
      queue_has_work = key.has_value();
      if (key.has_value() && (!batch_priority_key.has_value() ||
                              key.value() < batch_priority_key.value())) {
        batch_priority_key = key;
        queue_for_batch = next_queue_to_schedule_->get();
      }
    } else {
      // Ask '*next_queue_to_schedule_' if it wants us to process a batch.
      batch_to_process = (*next_queue_to_schedule_)->ScheduleBatch();
      queue_has_work = BatchExists(batch_to_process);

      if (queue_has_work) {
        queue_for_batch = next_queue_to_schedule_->get();
      }
    }

    // Advance 'next_queue_to_schedule_'.
    if (queue_closed && (*next_queue_to_schedule_)->IsEmpty() &&
        !queue_has_work) {
      // We've encountered a closed queue with no work to do. Drop it.
      DCHECK_NE(queue_for_batch, next_queue_to_schedule_->get());
      next_queue_to_schedule_ = queues_.erase(next_queue_to_schedule_);
    } else {
      ++next_queue_to_schedule_;
    }
    if (next_queue_to_schedule_ == queues_.end() && !queues_.empty()) {
      // We've hit the end. Wrap to the first queue.
      next_queue_to_schedule_ = queues_.begin();
    }
  }

  if (options_.rank_queues && batch_priority_key.has_value()) {
    batch_to_process = queue_for_batch->ScheduleBatch();
  }

  *queue_for_batch_out = queue_for_batch;
  *batch_to_process_out = std::move(batch_to_process);
}

template <typename TaskType>
void SharedBatchScheduler<TaskType>::ThreadLogic() {
  // A batch to process next (or nullptr if no work to do).
  BatchTaskUniquePtr batch_to_process;
  // The queue with which 'batch_to_process' is associated.
  internal::Queue<TaskType>* queue_for_batch = nullptr;
  {
    mutex_lock l(mu_);
    while (true) {
      GetNextWorkItem_Locked(&queue_for_batch, &batch_to_process);
      if (BatchExists(batch_to_process)) break;
      // We couldn't find any work to do. Wait until a new batch becomes
      // schedulable, or some time has elapsed, before checking again.
      const int64_t kTimeoutMillis =
          1;  // The smallest accepted granule of time.
      WaitForMilliseconds(&l, &schedulable_batch_cv_, kTimeoutMillis);
      if (queues_.empty()) return;
    }
  }

  size_t batch_size_to_schedule = batch_to_process->size();
  queue_for_batch->ProcessBatch(
      std::move(batch_to_process),
      queue_for_batch->GetLowPriorityTasksForPadding(batch_size_to_schedule));
}

template <typename TaskType>
void SharedBatchScheduler<TaskType>::WarmupThreadLogic() {
  BatchTaskUniquePtr batch_to_process = nullptr;
  internal::Queue<TaskType>* queue_for_batch = nullptr;
  {
    mutex_lock l(mu_);
    while (true) {
      if (queues_.empty()) return;
      // Select the first queue with a warmup batch. Fairness between queues is
      // unimportant for processing warmup batches.
      for (auto& queue : queues_) {
        batch_to_process = queue->ScheduleWarmupBatch();
        if (BatchExists(batch_to_process)) {
          queue_for_batch = queue.get();
          break;
        }
      }
      if (queue_for_batch != nullptr) break;

      // No warmup batch found. Wait until a warmup batch is schedulable, or
      // one second has elapsed, before checking again.
      const int64_t kTimeoutMillis = 1000;
      WaitForMilliseconds(&l, &warmup_scheduler_cv_, kTimeoutMillis);
    }
  }

  queue_for_batch->ProcessWarmupBatch(std::move(batch_to_process));
}

namespace internal {

template <typename TaskType>
Queue<TaskType>::Queue(
    const typename SharedBatchScheduler<TaskType>::QueueOptions& options,
    Env* env, bool enable_warmup_queue,
    ProcessBatchCallback process_batch_callback,
    SchedulableBatchCallback schedulable_batch_callback,
    SchedulableBatchCallback schedulable_warmup_batch_callback)
    : tasks_priority_queue_(
          options.allowed_batch_sizes, options.batch_padding_policy,
          options.priority_aware_scheduler_options.max_queue_depth,
          options.split_input_task_func, options.enable_large_batch_splitting,
          options.priority_aware_scheduler_options.enable_task_resplit,
          options.priority_aware_scheduler_options
              .enable_lazy_cancellation_filtering,
          GetMaxExecutionBatchSize(options), options.batch_timeout_micros,
          options.priority_aware_scheduler_options
              .criticality_batch_timeout_micros,
          options.disable_padding, options.model_batch_stats, env),
      options_(options),
      env_(env),
      enable_warmup_queue_(enable_warmup_queue),
      max_execution_batch_size_(GetMaxExecutionBatchSize(options_)),
      process_batch_callback_(process_batch_callback),
      schedulable_batch_callback_(schedulable_batch_callback),
      schedulable_warmup_batch_callback_(schedulable_warmup_batch_callback) {
  // Set the higher 32 bits of traceme_context_id_counter_ to be the creation
  // time of the queue. This prevents the batches in different queues to have
  // the same traceme_context_id_counter_.
  traceme_context_id_counter_ = (absl::GetCurrentTimeNanos() & 0xFFFFFFFF)
                                << 32;
  GetBatches().emplace_back(new Batch<TaskType>);
}

template <typename TaskType>
Queue<TaskType>::~Queue() {
  mutex_lock l(mu_);
  DCHECK(IsEmptyInternal());
  GetBatches().back()->Close();
}

template <typename TaskType>
bool Queue<TaskType>::IsWarmupTask(std::unique_ptr<TaskType>* task) {
  if (!enable_warmup_queue_) {
    return false;
  }
  if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
    return (*task)->is_warmup();
  }
  return false;
}

template <typename TaskType>
bool Queue<TaskType>::IsLowPriorityTask(std::unique_ptr<TaskType>* task) {
  if (!options_.enable_priority_queue) {
    return false;
  }

  // The criticality is defined only when the task is a derived class of
  // BatchTask.
  if constexpr (std::is_base_of_v<BatchTask, TaskType>) {
    // TODO(b/316379576): Make the criticality and priority configurable.
    return ((*task)->criticality() ==
                tsl::criticality::Criticality::kSheddablePlus ||
            (*task)->criticality() ==
                tsl::criticality::Criticality::kSheddable);
  }

  // Otherwise, consider it a high priority task and return false.
  return false;
}

template <typename TaskType>
absl::Status Queue<TaskType>::ScheduleWithoutOrEagerSplitImpl(
    std::unique_ptr<TaskType>* task) {
  // TODO(b/161857471):
  // Add test coverage when when concurrent incoming batches arrives and
  // use up all queue capacity.
  TF_RETURN_IF_ERROR(ValidateBatchTaskQueueCapacity((*task).get()));

  std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();

  const int64_t open_batch_remaining_slot =
      max_execution_batch_size() - batches.back()->size();

  const int64_t input_task_size = (*task)->size();

  std::vector<std::unique_ptr<TaskType>> output_tasks;

  if (input_task_size <= open_batch_remaining_slot ||
      !options_.enable_large_batch_splitting) {
    // This is the fast path when input doesn't need to be split.
    output_tasks.push_back(std::move(*task));
  } else {
    TF_RETURN_IF_ERROR(SplitInputBatchIntoSubtasks(task, &output_tasks));
  }

  for (int i = 0; i < output_tasks.size(); ++i) {
    if (batches.back()->size() + output_tasks[i]->size() >
        max_execution_batch_size()) {
      StartNewBatch();
    }
    if (batches.back()->empty()) {
      open_batch_start_time_micros_ = env_->NowMicros();
    }
    tsl::profiler::TraceMeProducer trace_me(
        [&output_tasks, i] {
          return profiler::TraceMeEncode("ScheduleOutputTask",
                                         {{"size", output_tasks[i]->size()}});
        },
        tsl::profiler::ContextType::kSharedBatchScheduler,
        batches.back()->traceme_context_id());
    batches.back()->AddTask(std::move(output_tasks[i]), env_->NowMicros());
  }

  return absl::OkStatus();
}

template <typename TaskType>
void Queue<TaskType>::PadOpenBatchWithLowPriorityTasks() {
  std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();

  const bool should_pad = options_.enable_priority_queue &&
                          options_.mixed_priority_batching_policy ==
                              MixedPriorityBatchingPolicy::kPriorityMerge &&
                          batches.size() == 1;
  if (!should_pad) {
    return;
  }

  // If true, the next low priority task couldn't fit in the remaining space of
  // the open batch.
  bool out_of_space = false;

  while (!low_priority_tasks_.empty() && !out_of_space) {
    const int64_t open_batch_remaining_slot =
        max_execution_batch_size() - batches.back()->size();
    if (open_batch_remaining_slot <= 0) {
      // Terminate early if the open batch is full. Remaining low priority tasks
      // will be re-checked during the next batch formation opportunity.
      return;
    }

    uint64_t task_time = low_priority_tasks_.EarliestTaskStartTime().value();
    std::unique_ptr<TaskType> task = low_priority_tasks_.RemoveTask();

    const int64_t input_task_size = task->size();

    std::vector<std::unique_ptr<TaskType>> output_tasks;

    if (input_task_size <= open_batch_remaining_slot ||
        !options_.enable_large_batch_splitting) {
      // This is the fast path when input doesn't need to be split.
      output_tasks.push_back(std::move(task));
    } else {
      absl::Status status = SplitInputBatchIntoSubtasks(&task, &output_tasks);
      if (!status.ok()) {
        LOG_EVERY_N_SEC(ERROR, 60)
            << "Failed to split low priority task: " << status;
        // Fail the task rather than drop it, for its request to complete.
        FinishTaskOfFailedSplit(status, task, output_tasks);
        continue;
      }
    }

    for (int i = 0; i < output_tasks.size(); ++i) {
      if (batches.back()->size() + output_tasks[i]->size() >
          max_execution_batch_size()) {
        low_priority_tasks_.PrependTask(std::move(output_tasks[i]), task_time);
        out_of_space = true;
        // NOTE: Future iterations of this loop will also hit this case but are
        // needed to re-add all the unused tasks to the low priority queue.
        continue;
      }

      if (batches.back()->empty()) {
        open_batch_start_time_micros_ = task_time;
      } else {
        open_batch_start_time_micros_ =
            std::min(open_batch_start_time_micros_, task_time);
      }

      tsl::profiler::TraceMeProducer trace_me(
          [&output_tasks, i] {
            return profiler::TraceMeEncode("ScheduleOutputTask",
                                           {{"size", output_tasks[i]->size()}});
          },
          tsl::profiler::ContextType::kSharedBatchScheduler,
          batches.back()->traceme_context_id());

      batches.back()->AddTask(std::move(output_tasks[i]), task_time);
    }
  }
}

template <typename TaskType>
absl::Status Queue<TaskType>::Schedule(std::unique_ptr<TaskType>* task) {
  const bool large_batch_splitting = options_.enable_large_batch_splitting;
  tsl::profiler::TraceMe trace_me([task, large_batch_splitting] {
    return profiler::TraceMeEncode(
        large_batch_splitting ? "ScheduleWithEagerSplit"
                              : "ScheduleWithoutSplit",
        {{"batching_input_task_size", (*task)->size()}});
  });

  bool notify_of_schedulable_batch = false;
  bool notify_of_schedulable_warmup_batch = false;
  {
    mutex_lock l(mu_);

    DCHECK(!closed_);

    if (IsWarmupTask(task)) {
      if (!warmup_tasks_.empty()) {
        return absl::InvalidArgumentError(
            "Warmup queue only supports one task at a time.");
      }
      warmup_tasks_.AddTask(std::move(*task), env_->NowMicros());
      notify_of_schedulable_warmup_batch = true;
    } else {
      if (options_.enable_priority_aware_batch_scheduler) {
        if ((*task)->size() > options_.input_batch_size_limit) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Task size %d is larger than maximum input batch size %d",
              (*task)->size(), options_.input_batch_size_limit));
        }
        TF_RETURN_IF_ERROR(
            tasks_priority_queue_.AddTask(task, env_->NowMicros()));
      } else if (IsLowPriorityTask(task)) {
        // Insert the task to the low priority task queue instead of the high
        // priority batch queue below.
        TF_RETURN_IF_ERROR(ValidateLowPriorityTaskQueueCapacity(**task));
        low_priority_tasks_.AddTask(std::move(*task), env_->NowMicros());
      } else {
        TF_RETURN_IF_ERROR(ScheduleWithoutOrEagerSplitImpl(task));
      }

      // Check if the batch queue has a schedulable batch and mark it
      // schedulable if it is not already marked.
      if (!schedulable_batch_ && HasSchedulableBatch()) {
        schedulable_batch_ = true;
        notify_of_schedulable_batch = true;
      }
    }
  }

  if (notify_of_schedulable_batch) {
    schedulable_batch_callback_();
  }
  if (notify_of_schedulable_warmup_batch) {
    schedulable_warmup_batch_callback_();
  }

  return absl::OkStatus();
}

template <typename TaskType>
size_t Queue<TaskType>::NumEnqueuedTasks() const {
  size_t num_enqueued_tasks = 0;
  mutex_lock l(mu_);
  if (options_.enable_priority_aware_batch_scheduler) {
    return tasks_priority_queue_.num_tasks() + warmup_tasks_.num_tasks();
  }
  for (const auto& batch : GetBatches()) {
    num_enqueued_tasks += batch->num_tasks();
  }
  return num_enqueued_tasks + low_priority_tasks_.num_tasks() +
         warmup_tasks_.num_tasks();
}

template <typename TaskType>
std::optional<PriorityQueueState> Queue<TaskType>::GetPriorityQueueState()
    const {
  if (!options_.enable_priority_aware_batch_scheduler) {
    return std::nullopt;
  }
  PriorityQueueState state;
  mutex_lock l(mu_);
  // Every band is populated, including empty ones, so that consumers exporting
  // one gauge cell per criticality reset idle bands to zero instead of leaving
  // them at their last non-zero value.
  for (const tsl::criticality::Criticality criticality :
       tsl::criticality::kAllCriticalitiesDescending) {
    state.num_tasks[criticality] = tasks_priority_queue_.num_tasks(criticality);
    state.size[criticality] = tasks_priority_queue_.size(criticality);
  }
  state.max_queue_depth = tasks_priority_queue_.max_queue_depth();
  return state;
}

template <typename TaskType>
size_t Queue<TaskType>::SchedulingCapacity() const {
  mutex_lock l(mu_);
  return SchedulingCapacityInternal();
}

template <typename TaskType>
size_t Queue<TaskType>::SchedulingCapacityInternal() const {
  if (options_.enable_priority_aware_batch_scheduler) {
    size_t depth = tasks_priority_queue_.size();
    if (depth >= tasks_priority_queue_.max_queue_depth()) return 0;
    return tasks_priority_queue_.max_queue_depth() - depth;
  }
  const int64_t num_new_batches_schedulable =
      static_cast<int64_t>(options_.max_enqueued_batches) -
      this->num_enqueued_batches();
  const int64_t execution_batch_size_limit = max_execution_batch_size();
  const int64_t open_batch_capacity =
      execution_batch_size_limit - this->tail_batch_task_size();
  // Note the returned value is guaranteed to be not negative, since
  // enqueue operation could only happen if queue has enough capacity.
  return (num_new_batches_schedulable * execution_batch_size_limit) +
         open_batch_capacity;
}

template <typename TaskType>
absl::Status Queue<TaskType>::ValidateBatchTaskQueueCapacity(
    TaskType* task) const {
  // Check if the task size is larger than the batch size limit, regardless of
  // the batch capacity.
  if (task->size() > options_.input_batch_size_limit) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Task size %d is larger than maximum input batch size %d", task->size(),
        options_.input_batch_size_limit));
  }

  if (options_.enable_large_batch_splitting) {
    if (task->size() > SchedulingCapacityInternal()) {
      return errors::Unavailable(
          "The batch scheduling queue to which this task was submitted is "
          "full; task size is ",
          task->size(), " but scheduling capacity is only ",
          SchedulingCapacityInternal(),
          " (num_enqueued_batches=", num_enqueued_batches(),
          ", max_enqueued_batches=", options_.max_enqueued_batches,
          ", open_batch_size=", tail_batch_task_size(),
          ", max_execution_batch_size=", max_execution_batch_size(), ")");
    }
    return absl::OkStatus();
  }

  // NOTE, the capacity checking below is loose and is retained
  // for backward compatibility that was broken due to the merge of no-split
  // and eager split.
  // There are existing clients/models that rely on the loose check
  // and can get errors after the merge. Retaining the old behavior
  // allows such models to continue to work.
  //
  // We need to revisit/remove this check after we fix model configs.
  const std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();
  if (batches.back()->size() + task->size() > options_.input_batch_size_limit) {
    if (batches.size() >= options_.max_enqueued_batches) {
      return errors::Unavailable(
          "The batch scheduling queue to which this task was submitted is "
          "full; currently ",
          batches.size(), " batches enqueued and max_enqueued_batches is ",
          options_.max_enqueued_batches);
    }
  }
  return absl::OkStatus();
}

template <typename TaskType>
absl::Status Queue<TaskType>::ValidateLowPriorityTaskQueueCapacity(
    const TaskType& task) const {
  // Unlike the high priority batch capacity validation where having only
  // input_batch_size_limit without max_execution_batch_size is allowed, it
  // doesn't have the backward compatibility check and always assume that
  // max_execution_batch_size is present.
  if (task.size() >
      options_.low_priority_queue_options.max_execution_batch_size) {
    return absl::UnavailableError(absl::StrFormat(
        "The low priority task queue to which this task was submitted has "
        "max_execution_batch_size=%d and the task size is %d",
        options_.low_priority_queue_options.max_execution_batch_size,
        task.size()));
  }
  if (low_priority_tasks_.size() + task.size() >
      options_.low_priority_queue_options.max_enqueued_batches *
          options_.low_priority_queue_options.max_execution_batch_size) {
    return absl::UnavailableError(absl::StrFormat(
        "The low priority task queue to which this task was submitted does not "
        "have the capacity to handle this task; currently the low priority "
        "queue has %d tasks enqueued and the submitted task size is %d while "
        "max_enqueued_batches=%d and max_execution_batch_size=%d",
        low_priority_tasks_.size(), task.size(),
        options_.low_priority_queue_options.max_enqueued_batches,
        options_.low_priority_queue_options.max_execution_batch_size));
  }
  return absl::OkStatus();
}

template <typename TaskType>
typename SharedBatchScheduler<TaskType>::BatchTaskUniquePtr
Queue<TaskType>::ScheduleBatch() {
  // The batch to schedule, which we may populate below. (If left as nullptr,
  // that means we are electing not to schedule a batch at this time.)
  std::unique_ptr<Batch<TaskType>> batch_to_schedule;

  {
    mutex_lock l(mu_);

    if (IsAtInFlightBatchLimit()) {
      // ProcessBatch() notifies the scheduler once a batch finishes, if this
      // queue still has a schedulable batch.
      schedulable_batch_ = false;
      return nullptr;
    }

    if (options_.enable_priority_aware_batch_scheduler) {
      batch_to_schedule = tasks_priority_queue_.ScheduleBatch();
    } else {
      std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();

      // Consider closing the open batch at this time, to schedule it.
      if (batches.size() == 1 && HasSchedulableBatch()) {
        // Just in time merging of low priority tasks into the open batch.
        PadOpenBatchWithLowPriorityTasks();
        // Support BatchPaddingPolicy::kBatchDown and
        // BatchPaddingPolicy::kMinimizeTpuCostPerRequest. We do this before
        // starting a new batch because starting a new batch will close the old
        // batch, making it read-only.
        Batch<TaskType>& old_batch = *batches[0];
        if (!old_batch.empty()) {
          uint64_t old_batch_time = old_batch.EarliestTaskStartTime().value();
          std::vector<std::unique_ptr<TaskType>> trimmed_tasks;
          MaybeBatchDown(
              /* batch= */ old_batch,
              /* allowed_batch_sizes= */ options_.allowed_batch_sizes,
              /* disable_padding= */ options_.disable_padding,
              /* batch_padding_policy= */ options_.batch_padding_policy,
              /* model_batch_stats= */ options_.model_batch_stats,
              /* out_trimmed_tasks= */ trimmed_tasks);

          StartNewBatch();

          // Move the trimmed tasks, if any, into the new batch.
          Batch<TaskType>& new_batch = *batches[1];
          for (std::unique_ptr<TaskType>& task : trimmed_tasks) {
            new_batch.AddTask(std::move(task), old_batch_time);
          }
          if (!new_batch.empty()) {
            // TODO - b/325954758: Reconsider the starting time of a trimmed
            // batch.
            //
            // Ideally, we'd set open_batch_start_time_micros_ to time we
            // received the first task in the open batch, but we don't have this
            // information here. For now, we're trying as alternative solution
            // that doesn't require adding time to each task: assume that
            // requests arrived at a steady rate and therefore use a point
            // between the old value of open_batch_start_time_micros_ and NOW.
            //
            // Let's say that originally, the batch had 10 requests, and we want
            // to schedule a batch of size 8 and leave 2 requests in the open
            // batch (new_batch). Then, variable `position` is 0.8, which means
            // we have to set open_batch_start_time_micros_ to be at a position
            // of 80% between open_batch_start_time_micros_ and now.
            double position = static_cast<double>(old_batch.size()) /
                              (old_batch.size() + new_batch.size());
            open_batch_start_time_micros_ +=
                (env_->NowMicros() - open_batch_start_time_micros_) * position;
          }
        }
      }

      if (batches.size() >= 2) {
        // There is at least one closed batch that is ready to be scheduled.
        batch_to_schedule = std::move(batches.front());
        batches.pop_front();
      }

      if (batch_to_schedule == nullptr) {
        // If there was no schedulable batch in the batch queue, try to schedule
        // from the low priority task queue.
        batch_to_schedule = ScheduleLowPriorityBatch();
      }
    }

    if (batch_to_schedule == nullptr) {
      // There is no batch that can be scheduled,
      // mark the condition false and return the nullptr.
      schedulable_batch_ = false;
      // The queue may have become empty without a batch: its last tasks were
      // cancelled or failed to split.
      NotifyIfEmpty();
      return batch_to_schedule;
    }

    // Otherwise, increment the counter and return the batch.
    ++num_batches_being_processed_;
  }
  return batch_to_schedule;
}

template <typename TaskType>
std::vector<std::unique_ptr<TaskType>> Queue<TaskType>::GetLowPriorityTasks(
    size_t size) {
  std::vector<std::unique_ptr<TaskType>> low_priority_tasks_to_pad;
  // If priority queue is not enabled, immediately return instead of attempting
  // to acquire a lock.
  if (!options_.enable_priority_queue || size == 0)
    return low_priority_tasks_to_pad;
  {
    mutex_lock l(mu_);
    low_priority_tasks_to_pad = GetLowPriorityTaskQueue().RemoveTask(size);
  }
  return low_priority_tasks_to_pad;
}

template <typename TaskType>
std::vector<std::unique_ptr<TaskType>>
Queue<TaskType>::GetLowPriorityTasksForPadding(size_t batch_size) {
  size_t target_batch_size;
  switch (options_.mixed_priority_batching_policy) {
    case MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize:
      target_batch_size = max_execution_batch_size();
      break;
    case MixedPriorityBatchingPolicy::
        kLowPriorityPaddingWithNextAllowedBatchSize:
      target_batch_size = GetNextAllowedBatchSize(
          batch_size, options_.allowed_batch_sizes, options_.disable_padding);
      break;
    default:
      target_batch_size = 0;
      break;
  }

  if (target_batch_size <= batch_size) {
    return {};
  }
  return GetLowPriorityTasks(target_batch_size - batch_size);
}

template <typename TaskType>
void Queue<TaskType>::InvokeProcessBatchCallback(
    std::unique_ptr<Batch<TaskType>> batch,
    std::vector<std::unique_ptr<TaskType>> padding_task) {
  tsl::profiler::TraceMeConsumer trace_me(
      [&] {
        return profiler::TraceMeEncode(
            "ProcessBatch", {{"batch_size_before_padding", batch->size()},
                             {"_r", 2} /*root_event*/});
      },
      tsl::profiler::ContextType::kSharedBatchScheduler,
      batch->traceme_context_id());

  if (std::holds_alternative<ProcessBatchCallbackWithoutPaddingTasks>(
          process_batch_callback_)) {
    std::get<ProcessBatchCallbackWithoutPaddingTasks>(process_batch_callback_)(
        std::move(batch));
  } else {
    std::get<ProcessBatchCallbackWithPaddingTasks>(process_batch_callback_)(
        std::move(batch), std::move(padding_task));
  }
}

template <typename TaskType>
void Queue<TaskType>::ProcessBatch(
    std::unique_ptr<Batch<TaskType>> batch,
    std::vector<std::unique_ptr<TaskType>> padding_task) {
  InvokeProcessBatchCallback(std::move(batch), std::move(padding_task));

  // Copied under the lock so that this queue, which may be deleted once the
  // lock is released, is not accessed afterwards.
  SchedulableBatchCallback schedulable_batch_callback;
  {
    mutex_lock l(mu_);
    const bool was_at_in_flight_batch_limit = IsAtInFlightBatchLimit();
    --num_batches_being_processed_;
    // While at its in-flight batch limit, the queue reports no schedulable
    // batch, so newly enqueued tasks did not notify the scheduler. Notify it
    // now that the queue can schedule a batch again.
    if (was_at_in_flight_batch_limit) {
      schedulable_batch_ = HasSchedulableBatch();
      if (schedulable_batch_) {
        schedulable_batch_callback = schedulable_batch_callback_;
      }
    }
    NotifyIfEmpty();
  }
  if (schedulable_batch_callback) {
    schedulable_batch_callback();
  }
}

template <typename TaskType>
void Queue<TaskType>::ProcessWarmupBatch(
    std::unique_ptr<Batch<TaskType>> batch) {
  InvokeProcessBatchCallback(std::move(batch), /*padding_task=*/{});

  mutex_lock l(mu_);
  --num_warmup_batches_being_processed_;
  NotifyIfEmpty();
}

template <typename TaskType>
bool Queue<TaskType>::IsEmpty() const {
  mutex_lock l(mu_);
  return IsEmptyInternal();
}

template <typename TaskType>
void Queue<TaskType>::CloseAndWaitUntilEmpty() {
  absl::Notification empty;
  {
    mutex_lock l(mu_);
    closed_ = true;
    if (IsEmptyInternal()) {
      empty.Notify();
    } else {
      // Arrange for NotifyIfEmpty() to notify when the queue becomes empty.
      empty_notification_ = &empty;
    }
  }
  empty.WaitForNotification();
}

template <typename TaskType>
bool Queue<TaskType>::IsEmptyInternal() const {
  if (options_.enable_priority_aware_batch_scheduler) {
    return num_batches_being_processed_ == 0 &&
           num_warmup_batches_being_processed_ == 0 &&
           tasks_priority_queue_.empty() && warmup_tasks_.empty();
  }
  const std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();
  return num_batches_being_processed_ == 0 &&
         num_warmup_batches_being_processed_ == 0 && batches.size() == 1 &&
         batches.back()->empty() && low_priority_tasks_.empty() &&
         warmup_tasks_.empty();
}

template <typename TaskType>
void Queue<TaskType>::NotifyIfEmpty() {
  if (empty_notification_ != nullptr && IsEmptyInternal()) {
    // Reset: CloseAndWaitUntilEmpty() destroys the notification once it is
    // notified.
    std::exchange(empty_notification_, nullptr)->Notify();
  }
}

template <typename TaskType>
void Queue<TaskType>::StartNewBatch() {
  std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();
  batches.back()->Close();
  batches.emplace_back(new Batch<TaskType>(++traceme_context_id_counter_));
}

template <typename TaskType>
absl::Status Queue<TaskType>::SplitInputBatchIntoSubtasks(
    std::unique_ptr<TaskType>* input_task,
    std::vector<std::unique_ptr<TaskType>>* output_tasks) {
  const int open_batch_remaining_slot =
      max_execution_batch_size() - this->tail_batch_task_size();
  return options_.split_input_task_func(
      std::move(input_task), open_batch_remaining_slot,
      max_execution_batch_size(), std::move(output_tasks));
}

template <typename TaskType>
bool Queue<TaskType>::HasSchedulableBatch() const {
  return PeekBatchPriorityImpl().has_value();
}

template <typename TaskType>
std::optional<typename Queue<TaskType>::BatchPriorityKey>
Queue<TaskType>::PeekBatchPriority() const {
  {
    mutex_lock l(mu_);
    return PeekBatchPriorityImpl();
  }
}

template <typename TaskType>
std::optional<typename Queue<TaskType>::BatchPriorityKey>
Queue<TaskType>::PeekBatchPriorityImpl() const {
  if (IsAtInFlightBatchLimit()) {
    return std::nullopt;
  }
  if (options_.enable_priority_aware_batch_scheduler) {
    if (!tasks_priority_queue_.IsSchedulable()) {
      return std::nullopt;
    }
    return tasks_priority_queue_.PeekTaskPriorityKey();
  }

  // Batches of high and low priority tasks have the priority of CRITICAL and
  // SHEDDABLE_PLUS tasks of priority aware queues, respectively.
  const auto kHighPriority = tsl::criticality::Criticality::kCritical;
  const auto kLowPriority = tsl::criticality::Criticality::kSheddablePlus;

  const std::deque<std::unique_ptr<Batch<TaskType>>>& batches = GetBatches();

  if (batches.size() >= 2) {
    Batch<TaskType>* batch = batches.front().get();
    return BatchPriorityKey::FromCriticality(
        kHighPriority, batch->EarliestTaskStartTime().value());
  }

  Batch<TaskType>* open_batch = batches.back().get();

  size_t effective_batch_size = open_batch->size();
  uint64_t effective_start_time_micros = open_batch_start_time_micros_;
  int64_t effective_batch_timeout_micros = options_.batch_timeout_micros;
  if (effective_batch_size == 0) {
    // open_batch_start_time_micros_ is not valid for an empty batch.
    effective_start_time_micros = env_->NowMicros();
  }

  if (options_.enable_priority_queue &&
      options_.mixed_priority_batching_policy ==
          MixedPriorityBatchingPolicy::kPriorityMerge) {
    if (effective_batch_size == 0) {
      effective_batch_timeout_micros =
          options_.low_priority_queue_options.batch_timeout_micros;
    }

    effective_batch_size += low_priority_tasks_.size();

    auto low_priority_earliest_start_time =
        low_priority_tasks_.EarliestTaskStartTime();
    if (low_priority_earliest_start_time.has_value()) {
      effective_start_time_micros = std::min(effective_start_time_micros,
                                             *low_priority_earliest_start_time);
    }
  }

  if (effective_batch_size == 0) {
    return std::nullopt;
  }

  bool schedulable = closed_ ||
                     effective_batch_size >= max_execution_batch_size() ||
                     env_->NowMicros() >= effective_start_time_micros +
                                              effective_batch_timeout_micros;

  if (!schedulable) {
    return std::nullopt;
  }

  const auto priority = open_batch->empty() ? kLowPriority : kHighPriority;
  return BatchPriorityKey::FromCriticality(priority,
                                           effective_start_time_micros);
}

template <typename TaskType>
std::unique_ptr<Batch<TaskType>> Queue<TaskType>::ScheduleLowPriorityBatch() {
  std::unique_ptr<Batch<TaskType>> batch_to_schedule;
  if (!options_.enable_priority_queue || low_priority_tasks_.empty() ||
      options_.mixed_priority_batching_policy ==
          MixedPriorityBatchingPolicy::kPriorityMerge) {
    // Return early if priority queue is disabled or there is no low priority
    // task. Note that the priority_merge policy does all scheduling in
    // ScheduleBatch().
    return batch_to_schedule;
  }
  if (env_->NowMicros() <
          *low_priority_tasks_.EarliestTaskStartTime() +
              options_.low_priority_queue_options.batch_timeout_micros &&
      low_priority_tasks_.size() <
          options_.low_priority_queue_options.max_execution_batch_size) {
    // Return early if the low priority tasks can't fill up the max batch size
    // and the earliest task didn't time out.
    return batch_to_schedule;
  }
  if (!GetBatches().empty() && !GetBatches().front()->empty()) {
    // Return early if there is a non-empty high priority batch in the queue.
    return batch_to_schedule;
  }

  batch_to_schedule = std::make_unique<Batch<TaskType>>();
  for (std::unique_ptr<TaskType>& task : low_priority_tasks_.RemoveTask(
           options_.low_priority_queue_options.max_execution_batch_size)) {
    batch_to_schedule->AddTask(std::move(task), env_->NowMicros());
  }
  batch_to_schedule->Close();

  return batch_to_schedule;
}

template <typename TaskType>
std::unique_ptr<Batch<TaskType>> Queue<TaskType>::ScheduleWarmupBatch() {
  mutex_lock l(mu_);
  std::unique_ptr<Batch<TaskType>> batch_to_schedule;
  if (std::unique_ptr<TaskType> task = warmup_tasks_.RemoveTask()) {
    batch_to_schedule = std::make_unique<Batch<TaskType>>();
    batch_to_schedule->AddTask(std::move(task), env_->NowMicros());
    batch_to_schedule->Close();
    ++num_warmup_batches_being_processed_;
  }
  return batch_to_schedule;
}

template <typename TaskType>
size_t Queue<TaskType>::tail_batch_task_size() const {
  return GetBatches().back()->size();
}

template <typename TaskType>
int64_t Queue<TaskType>::num_enqueued_batches() const {
  return GetBatches().size();
}

template <typename TaskType>
std::deque<std::unique_ptr<Batch<TaskType>>>& Queue<TaskType>::GetBatches() {
  return high_priority_batches_;
}

template <typename TaskType>
const std::deque<std::unique_ptr<Batch<TaskType>>>&
Queue<TaskType>::GetBatches() const {
  return high_priority_batches_;
}

template <typename TaskType>
TaskQueue<TaskType>& Queue<TaskType>::GetLowPriorityTaskQueue() {
  return low_priority_tasks_;
}

template <typename TaskType>
QueueHandle<TaskType>::QueueHandle(
    std::shared_ptr<SharedBatchScheduler<TaskType>> scheduler,
    Queue<TaskType>* queue)
    : scheduler_(scheduler), queue_(queue) {}

template <typename TaskType>
QueueHandle<TaskType>::~QueueHandle() {
  queue_->CloseAndWaitUntilEmpty();
}

template <typename TaskType>
absl::Status QueueHandle<TaskType>::Schedule(std::unique_ptr<TaskType>* task) {
  return queue_->Schedule(task);
}

template <typename TaskType>
size_t QueueHandle<TaskType>::NumEnqueuedTasks() const {
  return queue_->NumEnqueuedTasks();
}

template <typename TaskType>
size_t QueueHandle<TaskType>::SchedulingCapacity() const {
  return queue_->SchedulingCapacity();
}

}  // namespace internal

}  // namespace serving
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_SHARED_BATCH_SCHEDULER_H_
