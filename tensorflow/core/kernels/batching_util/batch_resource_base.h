/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_BATCH_RESOURCE_BASE_H_
#define TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_BATCH_RESOURCE_BASE_H_

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/criticality.h"
#include "tensorflow/core/common_runtime/cost_measurement_registry.h"
#include "tensorflow/core/common_runtime/request_cost.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/kernels/batching_util/adaptive_shared_batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler_utils.h"
#include "tensorflow/core/kernels/batching_util/shared_batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/threadsafe_status.h"
#include "tensorflow/core/platform/context.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/platform/thread_annotations.h"
#include "tensorflow/core/protobuf/config.pb.h"

namespace tensorflow {
namespace serving {

// Options used to create a batch resource.
struct BatchResourceOptions {
  int32_t num_batch_threads;
  int32_t max_batch_size;
  int32_t batch_timeout_micros;
  int32_t max_enqueued_batches;
  std::vector<int32_t> allowed_batch_sizes;
  std::string batch_padding_policy{kPadUpPolicy};
  int32_t low_priority_max_batch_size;
  int32_t low_priority_batch_timeout_micros;
  int32_t low_priority_max_enqueued_batches;
  std::vector<int32_t> low_priority_allowed_batch_sizes;
  MixedPriorityBatchingPolicy mixed_priority_batching_policy;
  bool enable_priority_aware_batch_scheduler;
  bool enable_priority_task_queue = false;
  bool enable_priority_aware_batch_scheduler_resplit;
  bool enable_batching_task_lazy_cancellation;
  int32_t num_warmup_batch_threads;
  std::vector<int64_t> per_criticality_batch_timeout_micros;
};

// Base class for resource that encapsulating the state and logic for batching
// tensors.
class BatchResourceBase : public ResourceBase {
 public:
  // Given a BatchTask (from one op invocation) with 'num_outputs'== M and
  // split into N sub tasks, TensorMatrix is a N X M matrix.
  // Namely, TensorMatrix[i][j] indicates the i-th split tensor of j-th output;
  // concatenating tensors along the 2nd dimension gives a output tensor.
  typedef std::vector<std::vector<Tensor>> TensorMatrix;

  // One task to be batched, corresponds to a `slice` of input from one batch-op
  // invocation.
  //
  // Given input from one batch-op invocation or a subtask that is split from
  // the input from an invocation, a `slice` is:
  // 1) Split each Tensor in `BatchTask::inputs` along the 0th dimension.
  // 2) 'split_index' is calculated along the 0-th dimension.
  // A subtask may itself be re-split, allowing arbitrary nesting.
  //
  // Note input from one batch-op invocation is valid and considered a
  // specialized `slice`.
  struct BatchTask : public tensorflow::serving::BatchTask {
    BatchTask() : criticality_val(tsl::criticality::GetCriticality()) {};

    BatchTask(AsyncOpKernel::DoneCallback done_callback,
              std::shared_ptr<ThreadSafeStatus> status)
        : status(status),
          done_callback(std::move(done_callback)),
          criticality_val(tsl::criticality::GetCriticality()) {}

    // A unique ID to identify this invocation of Batch.
    int64_t guid;

    Context propagated_context;

    std::vector<Tensor> inputs;
    std::vector<Tensor> captured_inputs;
    OpKernelContext* context;

    // The index of this split, along the 0-th dimension of input from op
    // invocation.
    int split_index = 0;

    // Two-dimensional tensor matrix where output of all splits of task is
    // collected. The splits can be further split; BatchTask supports
    // arbitrary levels of splits.
    // Ownership shared by:
    // 1) each split of task (to fill one row in this matrix) and
    // 2) callback that runs to merge output of individual splits for an op
    // invocation, after all splits complete.
    std::shared_ptr<TensorMatrix> output;

    bool is_partial = false;

    uint64 start_time;

    // Absolute RPC deadline. When set, the task is considered expired if
    // absl::Now() > rpc_deadline. Defaults to nullopt (no enforcement).
    std::optional<absl::Time> rpc_deadline;

    // Callback: returns true if client actively cancelled the RPC.
    std::function<bool()> is_rpc_cancelled;

    size_t size() const override { return inputs[0].shape().dim_size(0); }

    bool is_subtask() const override { return is_partial; }

    bool IsDeadlineExceeded(absl::Time now) const override;

    bool IsCancelled() const override;

    // Create a split task from this one. The caller needs to setup the inputs
    // of the new task
    std::unique_ptr<BatchTask> CreateSplitTask(
        int split_index, AsyncOpKernel::DoneCallback done_callback);

    // RequestCost is for collecting the cost and must outlive the batching
    // processing.
    //
    // For example, to collect cost in rpc processing, `request_cost` is owned
    // by rpc handler and points to the RequestCost of an rpc which provides
    // the inputs to this BatchTask.
    //
    // After the batch processing, the request cost will be incremented with
    // this task's processing costs.
    RequestCost* request_cost = nullptr;

    // Returns the criticality associated with the task.
    tsl::criticality::Criticality criticality() const override {
      return criticality_val;
    };

    // The latency priority and admission order of the task. See
    // serving::BatchTask.
    int32_t latency_priority_val = 0;
    std::optional<int64_t> admission_order_val;

    int32_t latency_priority() const override { return latency_priority_val; }

    std::optional<int64_t> admission_order() const override {
      return admission_order_val;
    }

    // If nonzero, make a batch of this size entirely out of padding. This
    // batch is processed, but is not propagated to the kernel outputs.
    int forced_warmup_batch_size = 0;

    // If true, the task is a warmup task.
    bool is_warmup_task = false;

    bool is_warmup() const override { return is_warmup_task; }

    // 'status' records error (could be from any split) if at least one split
    // returns error, OK otherwise.
    // Ownership is shared by individual splits and callback.
    std::shared_ptr<ThreadSafeStatus> status;

    // Note the done callback MUST NOT (although unlikely in practice) attempt
    // to acquire the queue's lock — e.g., by calling methods like Schedule() on
    // the same queue — as this may lead to deadlock.
    void set_done_callback(AsyncOpKernel::DoneCallback callback) {
      done_callback = std::move(callback);
    }

   protected:
    void FinishTaskImpl(const absl::Status& status) override {
      WithContext wc(this->propagated_context);

      if (!status.ok()) {
        this->status->Update(status);
      }
      if (this->done_callback) {
        this->done_callback();
        // Clear the callback to avoid double deletion.
        this->done_callback = nullptr;
      }
    }

    virtual std::unique_ptr<BatchTask> CreateDerivedTask() {
#if defined(PLATFORM_GOOGLE)
      // ScopedCriticality is needed to ensure that the criticality is set
      // correctly for the derived task.
      tsl::criticality::ScopedCriticality scoped_criticality(
          this->criticality());
#endif
      return std::make_unique<BatchTask>();
    }

   private:
    AsyncOpKernel::DoneCallback done_callback;

    // Criticality associated with the task.
    ::tsl::criticality::Criticality criticality_val;
  };

  // Appending a T suffix to make the type alias different to those in
  // tensorflow::serving namespace, because some versions of compiler complain
  // about changing meaning of the symbols.
  using BatcherT = SharedBatchScheduler<BatchResourceBase::BatchTask>;
  using AdaptiveBatcherT =
      AdaptiveSharedBatchScheduler<BatchResourceBase::BatchTask>;
  using BatcherQueueT = BatchScheduler<BatchResourceBase::BatchTask>;
  using BatchT = Batch<BatchResourceBase::BatchTask>;

  BatchResourceBase(bool has_process_batch_function,
                    std::shared_ptr<BatcherT> batcher,
                    const BatcherT::QueueOptions& batcher_queue_options,
                    std::vector<int32> allowed_batch_sizes)
      : has_process_batch_function_(has_process_batch_function),
        batcher_(std::move(batcher)),
        batcher_queue_options_(batcher_queue_options),
        allowed_batch_sizes_(std::move(allowed_batch_sizes)),
        allowed_batch_sizes_str_(absl::StrJoin(allowed_batch_sizes_, ",")) {}

  BatchResourceBase(bool has_process_batch_function,
                    std::shared_ptr<AdaptiveBatcherT> batcher,
                    const AdaptiveBatcherT::QueueOptions& batcher_queue_options,
                    std::vector<int32> allowed_batch_sizes)
      : has_process_batch_function_(has_process_batch_function),
        adaptive_batcher_(std::move(batcher)),
        adaptive_batcher_queue_options_(batcher_queue_options),
        allowed_batch_sizes_(std::move(allowed_batch_sizes)),
        allowed_batch_sizes_str_(absl::StrJoin(allowed_batch_sizes_, ",")) {}

  void set_session_metadata(tensorflow::SessionMetadata session_metadata) {
    session_metadata_ = std::move(session_metadata);
  }

  const SessionMetadata& session_metadata() const { return session_metadata_; }

  using CreateBatchTaskFn =
      std::function<StatusOr<std::unique_ptr<BatchTask>>()>;

  // Like `RegisterInput`, but extra "dummy" batches are processed for each
  // batch size. Only the real request's outputs are propagated to the caller.
  Status RegisterWarmupInputs(int64_t guid, OpKernelContext* context,
                              const string& batcher_queue_name,
                              const CreateBatchTaskFn& create_batch_task_fn,
                              AsyncOpKernel::DoneCallback done);
  // Ingests data from one invocation of the batch op. The data is enqueued to
  // be combined with others into a batch, asynchronously.
  // `CreateBatchTaskFn` should be used to instantiate fields added to a
  // child class of `BatchTask` by the caller.
  Status RegisterInput(int64_t guid, OpKernelContext* context,
                       const string& batcher_queue_name,
                       const CreateBatchTaskFn& create_batch_task_fn,
                       AsyncOpKernel::DoneCallback done_callback,
                       int forced_warmup_batch_size = 0);

  static BatcherT::QueueOptions GetBatcherQueueOptions(
      int32_t num_batch_threads, int32_t max_batch_size,
      int32_t batch_timeout_micros, int32_t max_enqueued_batches,
      const std::vector<int32>& allowed_batch_sizes,
      bool enable_large_batch_splitting, bool disable_padding);

  static BatcherT::QueueOptions GetBatcherQueueOptions(
      int32_t num_batch_threads, int32_t max_batch_size,
      int32_t batch_timeout_micros, int32_t max_enqueued_batches,
      const std::vector<int32>& allowed_batch_sizes,
      bool enable_large_batch_splitting, bool disable_padding,
      absl::string_view batch_padding_policy,
      int32_t low_priority_max_batch_size,
      int32_t low_priority_batch_timeout_micros,
      int32_t low_priority_max_enqueued_batches,
      const std::vector<int32>& low_priority_allowed_batch_sizes,
      MixedPriorityBatchingPolicy mixed_priority_batching_policy,
      bool enable_priority_task_queue,
      bool enable_priority_aware_batch_scheduler_resplit,
      bool enable_batching_task_lazy_cancellation,
      const std::vector<int64_t>& per_criticality_batch_timeout_micros);

  static AdaptiveBatcherT::QueueOptions GetAdaptiveBatcherQueueOptions(
      int32_t max_batch_size, int32_t batch_timeout_micros,
      int32_t max_enqueued_batches, bool enable_large_batch_splitting,
      const std::vector<int32>& allowed_batch_sizes, bool disable_padding);

  // Returns whether a batch op with `options` should use `PriorityTaskQueue`.
  // - If `enable_priority_aware_batch_scheduler` is true, always returns true.
  // - Otherwise, if `enable_priority_task_queue` is true, returns false (with a
  //   warning) when `mixed_priority_batching_policy` is `kPriorityIsolation`
  //   with `low_priority_max_batch_size > 0` so the op stays on the legacy
  //   queue and preserves priority isolation; otherwise returns true.
  static bool ShouldEnablePriorityTaskQueue(
      const BatchResourceOptions& options);

  // Returns the `SharedBatchScheduler` options for a batch op with `options`:
  // - Copies `num_batch_threads` and `num_warmup_batch_threads` from `options`.
  // - If `mixed_priority_batching_policy` is `kPriorityMerge` or
  //   `enable_priority_aware_batch_scheduler` is true, selects the
  //   process-wide scheduler with queues ranked by priority.
  // - Otherwise (including `enable_priority_task_queue` without
  //   `enable_priority_aware_batch_scheduler`), configures a private scheduler.
  static BatcherT::Options GetBatcherOptions(
      const BatchResourceOptions& options);

  // Split 'input' of 'input_task_ptr' along 0th dimension, into a list of
  // 'output_tasks'.
  // Task sizes are determined by
  // 1) open_batch_remaining_slot
  // 2) max_batch_size
  // 3) size-of-input-task
  // in a way that
  // 1) Task sizes add up to `size-of-input-task`.
  // 2) Task sizes from left to right are like
  //    [open_batch_remaining_slot, max_batch_size, max_batch_size, ...,
  //    `size-of-input-task` - `sum-of-previous-elements`].
  //
  // REQUIRES:
  // Caller should make sure size-of-input-task is greater than
  // open_batch_remaining_slot.
  static Status SplitInputTask(
      std::unique_ptr<BatchTask>* input_task_ptr, int open_batch_remaining_slot,
      int max_batch_size,
      std::vector<std::unique_ptr<BatchTask>>* output_tasks);

  // Splits the batch costs to each task.
  //
  // Inputs:
  // 1) batch_cost_measurements, which provides the total cost of each type;
  // 2) processed_size, it's the batch size plus the padding amount;
  // 3) batch, provides the batch size and input sizes.
  //
  // Outputs:
  // The request_cost in each batch task will be updated.
  // - This function will use two approaches to split the batch cost (if it's
  //   non-zero), thus two costs will be output.
  //   1) smeared cost: batch cost is split proportionally to each task's size,
  //      and paddings do not share any cost;
  //   2) non-smeared cost: batch cost is split proportionally to each task or
  //      padding's size. Here padding's cost is not assigned to any tasks.
  // - This function will also record the metrics of this batch in each task,
  //   including:
  //   1) the batch size;
  //   2) the input size from this task;
  //   3) the padding amount.
  static void SplitBatchCostsAndRecordMetrics(
      const std::string& model_name, const std::string& op_name,
      const std::vector<std::unique_ptr<CostMeasurement>>&
          batch_cost_measurements,
      int64_t processed_size, BatchT& batch);

  // Records information about the delay between a task being registered and
  // that task being scheduled into a batch.
  static void RecordBatchDelayMetrics(
      const BatchResourceBase::BatchT& batch, const std::string& model_name,
      const std::string& op_name, int64_t processed_size,
      absl::Time batch_schedule_time,
      std::optional<absl::Duration> batch_timeout);

 private:
  // Implementation of calling the process batch function.
  virtual void ProcessFuncBatchImpl(
      const BatchResourceBase::BatchTask& last_task,
      absl::Span<const Tensor> inputs, std::vector<Tensor>* combined_outputs,
      std::function<void(const Status&)> done) const = 0;

  // Validates that it's legal to combine the tasks in 'batch' into a batch.
  // Assumes the batch is non-empty.
  static Status ValidateBatch(const BatchT& batch);

  // Returns a boolean indicating whether a batch is formed from low priority
  // tasks only or not.
  bool IsLowPriorityBatch(const BatchT& batch) const;

  // Returns the smallest entry in 'allowed_batch_sizes_' that is greater than
  // or equal to 'batch_size'. If 'allowed_batch_sizes_' is empty, simply
  // returns 'batch_size'.
  int RoundToLowestAllowedBatchSize(int batch_size,
                                    bool is_low_priority_batch = false) const;

  // Helper function to propagate the status to the task's context and call the
  // done callback on the task.
  void CleanUpFunctionHelper(BatchTask& task, const Status& status) const;

  // Concatenates the input tensors of the tasks from the batch and the
  // unbatched task vector. When padding is enabled in the batcher queue, they
  // are padded with garbage value up to the nearest allowed batch size.
  Status ConcatInputTensors(
      const BatchT& batch,
      const std::vector<std::unique_ptr<BatchTask>>& unbatched_tasks,
      OpKernelContext* context,
      std::vector<Tensor>* concatenated_tensors) const;

  // Splits each tensor in `combined_outputs` along dimension 0 and gives each
  // task in `batch` and `unbatched_tasks` its rows; padding rows are dropped.
  // When every task's rows start at an aligned address and the batch has no
  // more padding rows than task rows, the tasks get zero-copy slices of
  // `combined_outputs` instead of copies. A slice keeps the whole batched
  // output allocated, including the other tasks' rows and the padding, until it
  // is released, and `Tensor::AllocatedBytes()` on a slice reports the size of
  // the whole batched output. Callers that keep a task's outputs after the
  // batch finishes, such as caches or asynchronous post-processing, therefore
  // keep the whole batched output allocated.
  Status SplitOutputTensors(
      const std::vector<Tensor>& combined_outputs, BatchT* batch,
      std::vector<std::unique_ptr<BatchTask>>& unbatched_tasks) const;

  void ProcessFuncBatch(
      std::unique_ptr<BatchT> batch,
      std::vector<std::unique_ptr<BatchTask>> unbatched_tasks = {}) const;

  // Processes a batch of one or more BatchTask entries.
  void ProcessBatch(std::unique_ptr<BatchT> batch) const;

  // Callback function that wraps the Process*Batch functions above. The caller
  // of the callback must guarantee that the unique pointers passed as argument
  // are not null.
  void ProcessBatchCallBack(
      std::unique_ptr<Batch<BatchTask>> batch,
      std::vector<std::unique_ptr<BatchTask>> unbatched_tasks);

  // Emits an index tensor, which the Unbatch op will use to un-concatenate
  // the tensor and attribute the pieces to the right batch keys. The index
  // tensor contains, for each input: [batch_key, start_offset, end_offset]
  // where start_offset and end_offset represent the range of entries in the
  // concatenated tensors that belong to that input.
  //
  // Emits the result to the output at 'output_index' using 'context'.
  static Status EmitIndexTensor(OpKernelContext* context, const BatchT& batch,
                                int output_index);

  // Looks up the batcher queue for 'queue_name'. If it didn't previously exist,
  // creates it.
  //
  // The model_name and op_name are the names of the current model and
  // operation, respectively.
  Status LookupOrCreateBatcherQueue(const string& queue_name,
                                    const string& model_name,
                                    const string& op_name,
                                    BatcherQueueT** queue);

  // Returns the batch timeout for the configured scheduler, or nullopt if the
  // scheduler does not have such a parameter.
  std::optional<absl::Duration> GetBatchTimeout() const;

  SessionMetadata session_metadata_;

  absl::Mutex outstanding_batch_mu_;
  int num_outstanding_batched_items_ TF_GUARDED_BY(outstanding_batch_mu_) = 0;

  // True if user specified a batch processing function for this resource.
  const bool has_process_batch_function_;
  // A batch scheduler, and options for creating queues.
  std::shared_ptr<BatcherT> batcher_;
  BatcherT::QueueOptions batcher_queue_options_;

  // A batch scheduler, and options for creating queues.
  std::shared_ptr<AdaptiveBatcherT> adaptive_batcher_;
  AdaptiveBatcherT::QueueOptions adaptive_batcher_queue_options_;

  // A collection of batcher queues, keyed on queue name.
  // TODO(olston): Garbage-collect unused queues (perhaps simply remove empty
  // ones (with a time delay?); it's okay if they get recreated later).
  mutable mutex batcher_queues_mu_;
  std::map<string, std::unique_ptr<BatcherQueueT>> batcher_queues_
      TF_GUARDED_BY(batcher_queues_mu_);

  std::vector<int32> allowed_batch_sizes_;
  // A concatenated string of <allowed_batch_sizes_>, separated by ",". This is
  // used to record batching parameter.
  string allowed_batch_sizes_str_;
};

}  // namespace serving
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_KERNELS_BATCHING_UTIL_BATCH_RESOURCE_BASE_H_
