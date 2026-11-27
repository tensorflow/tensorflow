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

#include "tensorflow/core/kernels/batching_util/batch_resource_base.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/fixed_array.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/bind_front.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/optional.h"
#include "xla/tsl/platform/criticality.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/common_runtime/cost_constants.h"
#include "tensorflow/core/common_runtime/cost_measurement.h"
#include "tensorflow/core/common_runtime/cost_util.h"
#include "tensorflow/core/common_runtime/request_cost.h"
#include "tensorflow/core/common_runtime/request_cost_accessor.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_util.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler_utils.h"
#include "tensorflow/core/kernels/batching_util/batch_stats.h"
#include "tensorflow/core/kernels/batching_util/concat_split_util.h"
#include "tensorflow/core/kernels/batching_util/input_split_metadata.h"
#include "tensorflow/core/kernels/batching_util/threadsafe_status.h"
#include "tensorflow/core/kernels/batching_util/warmup.h"
#include "tensorflow/core/lib/gtl/cleanup.h"
#include "tensorflow/core/lib/monitoring/counter.h"
#include "tensorflow/core/lib/monitoring/gauge.h"
#include "tensorflow/core/lib/monitoring/percentile_sampler.h"
#include "tensorflow/core/lib/monitoring/sampler.h"
#include "tensorflow/core/lib/monitoring/types.h"
#include "tensorflow/core/platform/context.h"
#include "tensorflow/core/platform/env_time.h"
#include "tensorflow/core/platform/mutex.h"
#include "tensorflow/core/util/incremental_barrier.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

namespace tensorflow {
namespace serving {
namespace {

using ::tensorflow::concat_split_util::Concat;
using ::tensorflow::concat_split_util::Split;
using TensorMatrix = std::vector<std::vector<Tensor>>;

// Struct to hold the output TensorMatrix and split index for a subtask that is
// being re-split. This is used to correctly populate the output TensorMatrix
// when a subtask is re-split.
struct InputSubtaskInfo {
  InputSubtaskInfo(std::shared_ptr<TensorMatrix> output, int split_index)
      : output(std::move(output)), split_index(split_index) {}

  std::shared_ptr<TensorMatrix> output;
  int split_index;
};

// TODO(b/181883417): Replace with RecordPaddingSizeV2.
void RecordPaddingSize(int32_t padding_size, const std::string& model_name,
                       int32_t execution_batch_size,
                       const std::string& op_name) {
  static auto* cell = tensorflow::monitoring::PercentileSampler<3>::New(
      {"/tensorflow/serving/batching/padding_size",
       "Tracks the padding size distribution on batches by model_name (if "
       "available).",
       "model_name", "execution_batch_size", "op_name"},
      /*percentiles=*/{25.0, 50.0, 75.0, 90.0, 95.0, 99.0},
      /*max_samples=*/1024, tensorflow::monitoring::UnitOfMeasure::kNumber);
  cell->GetCell(model_name, absl::StrCat(execution_batch_size), op_name)
      ->Add(static_cast<double>(padding_size));
}

std::vector<double> GetBucketLimitsForPaddingSizeV2() {
  // Bucket containing 0 has bounds [-2/3, 2/3).
  // Remaining buckets are centered at powers of 2 and have bounds:
  // [(2/3) * 2^i, (4/3) * 2^i) for i = 1, ..., 13.
  // Largest bucket has range: [(2/3) *  2^14, DBL_MAX]

  std::vector<double> bucket_limits;
  // populate bound for zero bucket
  bucket_limits.push_back(-2.0 / 3.0);
  // populate rest of bounds
  double bound = 2.0 / 3.0;
  double growth_factor = 2;
  for (int i = 0; i < 16; i++) {
    bucket_limits.push_back(bound);
    bound *= growth_factor;
  }
  return bucket_limits;
}

static auto* padding_size_v2_sampler = tensorflow::monitoring::Sampler<3>::New(
    {"/tensorflow/serving/batching/padding_size_v2",
     "Tracks the padding size distribution on batches by model_name (if "
     "available).",
     "model_name", "execution_batch_size", "op_name"},
    monitoring::Buckets::Explicit(GetBucketLimitsForPaddingSizeV2()));

void RecordPaddingSizeV2(int32_t padding_size, const std::string& model_name,
                         int32_t execution_batch_size,
                         const std::string& op_name) {
  padding_size_v2_sampler
      ->GetCell(model_name, absl::StrCat(execution_batch_size), op_name)
      ->Add(static_cast<double>(padding_size));
}

// TODO(b/181883417): Replace with RecordInputBatchSizeV2.
void RecordInputBatchSize(int32_t batch_size, const std::string& model_name,
                          const std::string& op_name) {
  static auto* cell = tensorflow::monitoring::PercentileSampler<2>::New(
      {"/tensorflow/serving/batching/input_batch_size",
       "Tracks the batch size distribution on the inputs by model_name (if "
       "available).",
       "model_name", "op_name"},
      /*percentiles=*/{25.0, 50.0, 75.0, 90.0, 95.0, 99.0},
      /*max_samples=*/1024, tensorflow::monitoring::UnitOfMeasure::kNumber);
  cell->GetCell(model_name, op_name)->Add(static_cast<double>(batch_size));
}

void RecordInputStatsV2(int32_t batch_size, const std::string& model_name,
                        const std::string& op_name,
                        const tsl::criticality::Criticality& criticality) {
  static auto* cell = tensorflow::monitoring::Sampler<3>::New(
      {"/tensorflow/serving/batching/input_batch_size_v2",
       "Tracks the batch size distribution on the inputs by model_name (if "
       "available).",
       "model_name", "op_name", "criticality"},
      // Buckets centered at powers of 2, and have bounds:
      // [(2/3) * 2^i, (4/3) * 2^i] for i = 0, ..., 13.
      // Largest bucket has range: [(2/3) *  2^14, DBL_MAX]
      monitoring::Buckets::Exponential(2.0 / 3.0, 2, 15));
  const std::string criticality_str = absl::StrCat(criticality);
  cell->GetCell(model_name, op_name, criticality_str)
      ->Add(static_cast<double>(batch_size));

  static auto* num_tasks_counter = tensorflow::monitoring::Counter<3>::New(
      "/tensorflow/serving/batching/input_num_tasks",
      "Tracks the number of batches submitted to the batching scheduler.",
      "model_name", "op_name", "criticality");
  num_tasks_counter->GetCell(model_name, op_name, criticality_str)
      ->IncrementBy(1);
}

// Records the per-criticality state of the priority-aware batch scheduler's
// queue as tfstreamz metrics. This gives per-criticality visibility into queue
// utilization (à la wiz/main models) for the TFRT priority aware scheduler.
//
// Exports, labeled by (model_name, op_name, criticality):
//   - priority_queue_num_tasks: current number of enqueued tasks (Gauge).
//   - priority_queue_size:      current summed task size enqueued (Gauge).
// And, labeled by (model_name, op_name):
//   - priority_queue_max_depth: configured capacity, for utilization%.
void RecordPriorityQueueState(const PriorityQueueState& state,
                              absl::string_view model_name,
                              absl::string_view op_name) {
  static auto* num_tasks_gauge = monitoring::Gauge<int64_t, 3>::New(
      "/tensorflow/serving/batching/priority_queue_num_tasks",
      "Current number of tasks enqueued in the priority aware batch scheduler "
      "queue, by criticality.",
      "model_name", "op_name", "criticality");
  static auto* size_gauge = monitoring::Gauge<int64_t, 3>::New(
      "/tensorflow/serving/batching/priority_queue_size",
      "Current summed size (sum of task sizes) of tasks enqueued in the "
      "priority aware batch scheduler queue, by criticality.",
      "model_name", "op_name", "criticality");
  static auto* max_depth_gauge = monitoring::Gauge<int64_t, 2>::New(
      "/tensorflow/serving/batching/priority_queue_max_depth",
      "The maximum depth (capacity, in summed task size) of the priority aware "
      "batch scheduler queue.",
      "model_name", "op_name");

  // Iterate over every criticality band rather than over the maps, so that a
  // band that is absent (i.e. has no enqueued tasks) is published as zero
  // instead of leaving its gauge cell at the last non-zero value.
  for (const tsl::criticality::Criticality criticality :
       tsl::criticality::kAllCriticalitiesDescending) {
    const std::string criticality_str = absl::StrCat(criticality);
    const auto num_tasks_it = state.num_tasks.find(criticality);
    const auto size_it = state.size.find(criticality);
    num_tasks_gauge->GetCell(model_name, op_name, criticality_str)
        ->Set(num_tasks_it == state.num_tasks.end() ? 0 : num_tasks_it->second);
    size_gauge->GetCell(model_name, op_name, criticality_str)
        ->Set(size_it == state.size.end()
                  ? 0
                  : static_cast<int64_t>(size_it->second));
  }

  max_depth_gauge->GetCell(model_name, op_name)
      ->Set(static_cast<int64_t>(state.max_queue_depth));
}

// Record the actual batch size without padding.
void RecordBatchSize(int32_t batch_size, const std::string& model_name,
                     const std::string& op_name) {
  static auto* cell = tensorflow::monitoring::Sampler<2>::New(
      {"/tensorflow/serving/batching/batch_size",
       "Tracks the batch size distribution on the batch result by model_name "
       "(if available).",
       "model_name", "op_name"},
      monitoring::Buckets::Exponential(1, 1.5, 20));
  cell->GetCell(model_name, op_name)->Add(static_cast<double>(batch_size));
}

void RecordProcessedBatchSize(int32_t batch_size, const std::string& model_name,
                              const std::string& op_name) {
  static auto* cell = tensorflow::monitoring::PercentileSampler<2>::New(
      {"/tensorflow/serving/batching/processed_batch_size",
       "Tracks the batch size distribution on processing by model_name (if "
       "available).",
       "model_name", "op_name"},
      /*percentiles=*/{25.0, 50.0, 75.0, 90.0, 95.0, 99.0},
      /*max_samples=*/1024, tensorflow::monitoring::UnitOfMeasure::kNumber);
  cell->GetCell(model_name, op_name)->Add(static_cast<double>(batch_size));
}

static auto* processed_batch_size_v2_counter = monitoring::Counter<3>::New(
    "/tensorflow/serving/batching/processed_batch_size_v2",
    "Tracks the batch size on processing by model_name and op name (if "
    "available).",
    "model_name", "op_name", "batch_size");

// Export the exact number instead of the distribution of processed batch size.
void RecordProcessedBatchSizeV2(int32_t batch_size,
                                const std::string& model_name,
                                const std::string& op_name) {
  processed_batch_size_v2_counter
      ->GetCell(model_name, op_name, std::to_string(batch_size))
      ->IncrementBy(1);
}

// TODO(b/181883417): Replace with RecordBatchDelayUsV2.
void RecordBatchDelayUs(int64_t batch_delay_us, const std::string& model_name,
                        const std::string& op_name, int32_t batch_size) {
  static auto* cell = monitoring::PercentileSampler<3>::New(
      {"/tensorflow/serving/batching/batch_delay_us",
       "Tracks the batching delay (in microseconds) for inputs by model_name "
       "(if available).",
       "model_name", "op_name", "processed_batch_size"},
      /*percentiles=*/{25.0, 50.0, 75.0, 90.0, 95.0, 99.0},
      /*max_samples=*/1024, monitoring::UnitOfMeasure::kTime);
  cell->GetCell(model_name, op_name, std::to_string(batch_size))
      ->Add(static_cast<double>(batch_delay_us));
}

void RecordBatchDelayUsV2(int64_t batch_delay_us, const std::string& model_name,
                          const std::string& op_name, int32_t batch_size,
                          absl::string_view criticality_str) {
  static auto* cell = tensorflow::monitoring::Sampler<4>::New(
      {"/tensorflow/serving/batching/batch_delay_us_v2",
       "Tracks the batching delay (in microseconds) for inputs by model_name "
       "(if available).",
       "model_name", "op_name", "processed_batch_size", "criticality"},
      // It's 27 buckets with the last bucket being 2^26 to DBL_MAX;
      // so the limits are [1, 2, 4, 8, ..., 64 * 1024 * 1024, DBL_MAX].
      monitoring::Buckets::Exponential(1, 2, 27));
  cell->GetCell(model_name, op_name, std::to_string(batch_size),
                criticality_str)
      ->Add(static_cast<double>(batch_delay_us));
}

void RecordQueueingDelayUsV2(int64_t queueing_delay_us,
                             absl::string_view model_name,
                             absl::string_view op_name, int32_t batch_size,
                             absl::string_view criticality_str) {
  static auto* cell = tensorflow::monitoring::Sampler<4>::New(
      {"/tensorflow/serving/batching/queueing_delay_us_v2",
       "Tracks the queueing delay (in microseconds) for inputs by model_name "
       "(if available).",
       "model_name", "op_name", "processed_batch_size", "criticality"},
      // It's 27 buckets with the last bucket being 2^26 to DBL_MAX;
      // so the limits are [1, 2, 4, 8, ..., 64 * 1024 * 1024, DBL_MAX].
      monitoring::Buckets::Exponential(1, 2, 27));
  cell->GetCell(std::string(model_name), std::string(op_name),
                std::to_string(batch_size), criticality_str)
      ->Add(static_cast<double>(queueing_delay_us));
}

void RecordBatchTaskSizeSum(int32_t batch_task_size,
                            int32_t unbatched_task_size,
                            const std::string& model_name,
                            const std::string& op_name) {
  static auto* cell = tensorflow::monitoring::Counter<3>::New(
      "/tensorflow/serving/batching/batch_task_size_sum",
      "Tracks the sum of the task sizes in a batch.", "model_name", "op_name",
      "is_batched");
  cell->GetCell(model_name, op_name, "true")->IncrementBy(batch_task_size);
  cell->GetCell(model_name, op_name, "false")->IncrementBy(unbatched_task_size);
}

void RecordBatchParamBatchTimeoutMicros(int64_t batch_timeout_micros,
                                        const std::string& model_name,
                                        const std::string& op_name) {
  static auto* cell = monitoring::Gauge<int64_t, 2>::New(
      "/tensorflow/serving/batching/batch_timeout_micros",
      "Tracks how long a request can wait before being processed by a batch.",
      "model_name", "op_name");
  cell->GetCell(model_name, op_name)->Set(batch_timeout_micros);
}

void RecordBatchParamMaxBatchSize(int64_t max_batch_size,
                                  const std::string& model_name,
                                  const std::string& op_name) {
  static auto* cell = monitoring::Gauge<int64_t, 2>::New(
      "/tensorflow/serving/batching/max_batch_size",
      "Tracks the maximum size of a batch.", "model_name", "op_name");
  cell->GetCell(model_name, op_name)->Set(max_batch_size);
}

void RecordBatchParamPaddingPolicy(const std::string& batch_padding_policy,
                                   const std::string& model_name,
                                   const std::string& op_name) {
  static auto* cell = monitoring::Gauge<std::string, 2>::New(
      "/tensorflow/serving/batching/configured_batch_padding_policy",
      "The value of BatchFunction.batch_padding_policy attribute.",
      "model_name", "op_name");
  cell->GetCell(model_name, op_name)->Set(batch_padding_policy);
}

static auto* mixed_priority_batching_policy_value =
    monitoring::Gauge<std::string, 3>::New(
        "/tensorflow/serving/batching/mixed_priority_batching_policy",
        "The value of BatchFunction.mixed_priority_batching_policy attribute.",
        "model_name", "op_name", "enable_priority_queue");

void RecordBatchParamMixedPriorityBatchingPolicy(
    MixedPriorityBatchingPolicy mixed_priority_batching_policy,
    bool enable_priority_queue, const std::string& model_name,
    const std::string& op_name) {
  auto policy_str =
      GetMixedPriorityBatchingPolicyString(mixed_priority_batching_policy);
  if (policy_str.ok()) {
    mixed_priority_batching_policy_value
        ->GetCell(model_name, op_name, enable_priority_queue ? "true" : "false")
        ->Set(std::string(*policy_str));
  }
}

void RecordBatchParamMaxEnqueuedBatches(int64_t max_enqueued_batches,
                                        const std::string& model_name,
                                        const std::string& op_name) {
  static auto* cell = monitoring::Gauge<int64_t, 2>::New(
      "/tensorflow/serving/batching/max_enqueued_batches",
      "Tracks the maximum number of enqueued batches.", "model_name",
      "op_name");
  cell->GetCell(model_name, op_name)->Set(max_enqueued_batches);
}

void RecordBatchParamAllowedBatchSizes(const std::string& allowed_batch_sizes,
                                       const std::string& model_name,
                                       const std::string& op_name) {
  static auto* cell = monitoring::Gauge<std::string, 2>::New(
      "/tensorflow/serving/batching/allowed_batch_sizes",
      "Tracks the sizes that are allowed to form a batch.", "model_name",
      "op_name");
  cell->GetCell(model_name, op_name)->Set(allowed_batch_sizes);
}

void RecordBatchCosts(const std::string& model_name,
                      const int64_t processed_size,
                      const absl::string_view cost_type,
                      const absl::Duration total_cost) {
  static auto* cell = tensorflow::monitoring::Sampler<3>::New(
      {"/tensorflow/serving/batching/costs",
       "Tracks the batch costs (in microseconds) by model name and processed "
       "size.",
       "model_name", "processed_size", "cost_type"},
      // It's 27 buckets with the last bucket being 2^26 to DBL_MAX;
      // so the limits are [1, 2, 4, 8, ..., 64 * 1024 * 1024 (~64s), DBL_MAX].
      monitoring::Buckets::Exponential(1, 2, 27));
  cell->GetCell(model_name, std::to_string(processed_size),
                std::string(cost_type))
      ->Add(absl::ToDoubleMicroseconds(total_cost));
}

const std::string& GetModelName(OpKernelContext* ctx) {
  static std::string* kModelNameUnset = new std::string("model_name_unset");
  if (!ctx->session_metadata()) return *kModelNameUnset;
  if (ctx->session_metadata()->name().empty()) return *kModelNameUnset;
  return ctx->session_metadata()->name();
}

// Returns the sum of the task sizes. The caller must guarantee that the
// unique_ptrs in the argument vectors are not null.
int GetTotalTaskSize(
    const std::vector<std::unique_ptr<BatchResourceBase::BatchTask>>& tasks) {
  int tasks_size = 0;
  for (const auto& task : tasks) {
    tasks_size += task->size();
  }
  return tasks_size;
}

// Concatenates the output tensors from all subtasks of a split input task
// for a single output index into one combined output tensor.
//
// Returns an error if any subtask tensor at `output_index` is uninitialized
// or if the concatenation itself fails.
absl::Status ConcatSplitTaskOutput(TensorMatrix& split_task_output,
                                   int output_index, OpKernelContext* context,
                                   Tensor* output_tensor) {
  // Concat would memcpy each input tensor to one output tensor.
  // In this context, Concat can be further optimized to get rid of
  // some (probably all) memcpy when input tensors are slices of another
  // copy.
  std::vector<Tensor> to_concatenate;
  to_concatenate.reserve(split_task_output.size());

  for (int j = 0; j < split_task_output.size(); ++j) {
    Tensor& tensor = split_task_output[j][output_index];
    // Defensive validation: catch tensors with null data pointers that
    // may have slipped past the status check. This can happen if:
    // 1. A subtask completed with OK status but failed to populate
    // outputs
    // 2. Memory corruption caused buf_->data() to become null
    // 3. A race condition between status update and tensor population
    if (!tensor.IsInitialized()) {
      return absl::InternalError(absl::StrCat(
          "Split task output tensor not initialized for batch index ", j,
          ", output index ", output_index,
          ". This may indicate a silent failure in the split task."));
    }
    // Move tensors from the matrix into the concat list
    to_concatenate.push_back(std::move(tensor));
  }

  return Concat(context, to_concatenate, output_tensor);
}

// Splits `batched_output` along dimension 0 into one piece per task with the
// given `task_sizes` and stores the pieces in `split_tensors`. The last
// `padding_size` rows of `batched_output` are padding, which no task receives.
//
// If the padding is no larger than the task rows and every piece starts at an
// aligned address, the pieces are zero-copy `Tensor::Slice` views of
// `batched_output`. Each view holds a reference to the whole batched buffer,
// which is freed only when the last view is released. So a task that keeps its
// output also keeps the other tasks' rows and the padding allocated, whereas a
// copy would keep only its own rows. Likewise, `Tensor::AllocatedBytes()` on a
// view reports the size of the whole buffer. The padding limit keeps the buffer
// at most twice the size of the task rows.
//
// Otherwise, falls back to `tensor::Split`, which copies each piece into a
// newly allocated tensor and leaves the padding to be freed with
// `batched_output`. Dtypes that `tensor::Split` rejects, such as DT_VARIANT
// and DT_RESOURCE, always take this path, so they fail as before instead of
// succeeding only for some shapes and padding sizes.
absl::Status SplitBatchedOutputTensor(const Tensor& batched_output,
                                      const std::vector<int64_t>& task_sizes,
                                      int64_t padding_size,
                                      std::vector<Tensor>* split_tensors) {
  split_tensors->clear();
  const Tensor task_rows =
      batched_output.Slice(0, batched_output.dim_size(0) - padding_size);
  const DataType dtype = batched_output.dtype();
  if (!(DataTypeCanUseMemcpy(dtype) || dtype == DT_STRING) ||
      padding_size > task_rows.dim_size(0)) {
    return tensor::Split(task_rows, task_sizes, split_tensors);
  }
  split_tensors->reserve(task_sizes.size());
  int64_t start = 0;
  for (const int64_t size : task_sizes) {
    Tensor slice = task_rows.Slice(start, start + size);
    if (!slice.IsAligned()) {
      split_tensors->clear();
      return tensor::Split(task_rows, task_sizes, split_tensors);
    }
    split_tensors->push_back(std::move(slice));
    start += size;
  }
  return absl::OkStatus();
}

}  // namespace

std::unique_ptr<BatchResourceBase::BatchTask>
BatchResourceBase::BatchTask::CreateSplitTask(
    int split_index, AsyncOpKernel::DoneCallback done_callback) {
  std::unique_ptr<BatchTask> task = CreateDerivedTask();

  task->guid = this->guid;
  task->propagated_context = Context(ContextKind::kThread);
  task->inputs.reserve(this->inputs.size());
  task->captured_inputs = this->captured_inputs;
  task->context = this->context;
  task->set_done_callback(std::move(done_callback));
  task->split_index = split_index;
  task->output = this->output;
  task->status = this->status;
  task->is_partial = true;
  task->start_time = this->start_time;
  task->request_cost = this->request_cost;
  task->forced_warmup_batch_size = this->forced_warmup_batch_size;
  task->is_warmup_task = this->is_warmup_task;
  task->rpc_deadline = this->rpc_deadline;
  task->is_rpc_cancelled = this->is_rpc_cancelled;
  task->latency_priority_val = this->latency_priority_val;
  task->admission_order_val = this->admission_order_val;

  return task;
}

bool BatchResourceBase::BatchTask::IsDeadlineExceeded(absl::Time now) const {
  return rpc_deadline.has_value() && now > *rpc_deadline;
}

bool BatchResourceBase::BatchTask::IsCancelled() const {
  return is_rpc_cancelled && is_rpc_cancelled();
}

std::string GetTensorNamesAndShapesString(const OpKernelContext* context,
                                          const OpInputList& tensors) {
  std::stringstream out;
  int i = 0;
  for (const Tensor& tensor : tensors) {
    out << " - " << context->op_kernel().requested_input(i++) << " has shape "
        << tensor.shape().DebugString() << "\n";
  }
  return out.str();
}

absl::Status BatchResourceBase::RegisterWarmupInputs(
    int64_t guid, OpKernelContext* context,
    const std::string& batcher_queue_name,
    const CreateBatchTaskFn& create_batch_task_fn,
    AsyncOpKernel::DoneCallback done) {
  auto shared_status = std::make_shared<ThreadSafeStatus>();
  auto create_batch_task_fn_share_status = [&create_batch_task_fn,
                                            &shared_status]() {
    auto batch_task = create_batch_task_fn();
    if (!batch_task.ok()) {
      return batch_task;
    }
    (*batch_task)->status = shared_status;
    return batch_task;
  };
  struct WarmupState {
    WarmupState(size_t count, OpKernelContext* context,
                std::shared_ptr<ThreadSafeStatus> status,
                AsyncOpKernel::DoneCallback done)
        : remaining(count),
          context(context),
          status(std::move(status)),
          done(std::move(done)) {}

    void Complete(size_t count) {
      if (remaining.fetch_sub(count, std::memory_order_acq_rel) == count) {
        AsyncOpKernel::DoneCallback final_done = std::move(done);
        context->SetStatus(status->status());
        final_done();
      }
    }

    std::atomic<size_t> remaining;
    OpKernelContext* context;
    std::shared_ptr<ThreadSafeStatus> status;
    AsyncOpKernel::DoneCallback done;
  };
  const size_t total_tasks = allowed_batch_sizes_.size() + 1;
  auto state = std::make_shared<WarmupState>(total_tasks, context,
                                             shared_status, std::move(done));
  auto task_done = [state]() { state->Complete(1); };
  auto handle_enqueue_error = [&](size_t enqueued_count,
                                  const absl::Status& status) -> absl::Status {
    if (enqueued_count == 0) {
      return status;
    }
    // Keep `context` alive until already-enqueued tasks finish by returning OK
    // and completing via the shared countdown once those tasks drain.
    shared_status->Update(status);
    state->Complete(total_tasks - enqueued_count);
    return absl::OkStatus();
  };
  // Enqueue warmup batches.
  for (size_t i = 0; i < allowed_batch_sizes_.size(); ++i) {
    absl::Status status = RegisterInput(guid, context, batcher_queue_name,
                                        create_batch_task_fn_share_status,
                                        task_done, allowed_batch_sizes_[i]);
    if (!status.ok()) {
      return handle_enqueue_error(i, status);
    }
  }
  // Enqueue real batch if the other batches were enqueued successfully.
  absl::Status status =
      RegisterInput(guid, context, batcher_queue_name,
                    create_batch_task_fn_share_status, std::move(task_done));
  if (!status.ok()) {
    return handle_enqueue_error(allowed_batch_sizes_.size(), status);
  }
  return absl::OkStatus();
}

absl::Status BatchResourceBase::RegisterInput(
    int64_t guid, OpKernelContext* context,
    const std::string& batcher_queue_name,
    const CreateBatchTaskFn& create_batch_task_fn,
    AsyncOpKernel::DoneCallback done_callback, int forced_warmup_batch_size) {
  TF_ASSIGN_OR_RETURN(std::unique_ptr<BatchTask> batch_components,
                      create_batch_task_fn());
  batch_components->start_time = EnvTime::NowNanos();
  batch_components->guid = guid;
  batch_components->propagated_context = Context(ContextKind::kThread);

  OpInputList tensors;
  TF_RETURN_IF_ERROR(context->input_list("in_tensors", &tensors));
  batch_components->inputs.reserve(tensors.size());
  for (const Tensor& tensor : tensors) {
    if (tensor.shape().dims() == 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Batching input tensors must have at least one dimension.\nBelow are "
          "the input tensors: \n",
          GetTensorNamesAndShapesString(context, tensors)));
    }
    if (tensors.size() >= 2 &&
        tensor.shape().dim_size(0) != tensors[0].shape().dim_size(0)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Batching input tensors supplied in a given op invocation must "
          "have equal 0th-dimension size.\nBelow are the input tensors: \n",
          GetTensorNamesAndShapesString(context, tensors)));
    }
    batch_components->inputs.push_back(tensor);
  }
  RecordInputBatchSize(tensors[0].shape().dim_size(0), GetModelName(context),
                       context->op_kernel().name());
  RecordInputStatsV2(tensors[0].shape().dim_size(0), GetModelName(context),
                     context->op_kernel().name(),
                     batch_components->criticality());
  if (batcher_) {
    RecordBatchParamBatchTimeoutMicros(
        batcher_queue_options_.batch_timeout_micros, GetModelName(context),
        context->op_kernel().name());
    RecordBatchParamMaxBatchSize(
        batcher_queue_options_.max_execution_batch_size, GetModelName(context),
        context->op_kernel().name());
    RecordBatchParamMaxEnqueuedBatches(
        batcher_queue_options_.max_enqueued_batches, GetModelName(context),
        context->op_kernel().name());
    RecordBatchParamPaddingPolicy(
        this->batcher_queue_options_.batch_padding_policy,
        GetModelName(context), context->op_kernel().name());
    RecordBatchParamMixedPriorityBatchingPolicy(
        this->batcher_queue_options_.mixed_priority_batching_policy,
        this->batcher_queue_options_.enable_priority_queue,
        GetModelName(context), context->op_kernel().name());
  } else if (adaptive_batcher_) {
    RecordBatchParamBatchTimeoutMicros(
        adaptive_batcher_queue_options_.batch_timeout_micros,
        GetModelName(context), context->op_kernel().name());
    RecordBatchParamMaxBatchSize(adaptive_batcher_queue_options_.max_batch_size,
                                 GetModelName(context),
                                 context->op_kernel().name());
    RecordBatchParamMaxEnqueuedBatches(
        adaptive_batcher_queue_options_.max_enqueued_batches,
        GetModelName(context), context->op_kernel().name());
  } else {
    return absl::InternalError("No batcher defined.");
  }
  RecordBatchParamAllowedBatchSizes(allowed_batch_sizes_str_,
                                    GetModelName(context),
                                    context->op_kernel().name());

  // Degenerate case where the input is empty. Just return an empty tensor.
  if (tensors[0].shape().dim_size(0) == 0) {
    for (int i = 0; i < context->num_outputs(); i++) {
      Tensor* empty_output;
      AllocatorAttributes cpu_alloc;
      cpu_alloc.set_on_host(true);
      TF_RETURN_IF_ERROR(context->allocate_output(i, TensorShape({0}),
                                                  &empty_output, cpu_alloc));
    }
    batch_components->set_done_callback(std::move(done_callback));
    batch_components->FinishTask(absl::OkStatus());
    return absl::OkStatus();
  }
  OpInputList captured_tensors;
  const auto captured_status =
      context->input_list("captured_tensors", &captured_tensors);
  if (captured_status.ok()) {
    batch_components->captured_inputs.reserve(captured_tensors.size());
    for (const Tensor& captured_tensor : captured_tensors) {
      batch_components->captured_inputs.push_back(captured_tensor);
    }
  }
  batch_components->context = context;
  batch_components->split_index = 0;
  batch_components->output = std::make_shared<TensorMatrix>();
  if (!batch_components->status) {
    // A shared status has already been injected if `RegisterWarmupInputs`
    // was called. If not, create the `ThreadSafeStatus` and tie the setting
    // of the kernel context's status to this shared status.
    batch_components->status = std::make_shared<ThreadSafeStatus>();
    batch_components->set_done_callback(
        [done_callback = std::move(done_callback),
         shared_status = batch_components->status, context = context]() {
          context->SetStatus(shared_status->status());
          done_callback();
        });
  } else {
    // Otherwise `RegisterWarmupInputs` was called and already setup the
    // `done_callback` and `status` correctly for this `BatchTask`.
    batch_components->set_done_callback(std::move(done_callback));
  }
  batch_components->forced_warmup_batch_size = forced_warmup_batch_size;
  batch_components->is_warmup_task = forced_warmup_batch_size > 0;

  std::unique_ptr<RequestCostAccessor> request_cost_accessor =
      CreateRequestCostAccessor();
  if (request_cost_accessor) {
    batch_components->request_cost = request_cost_accessor->GetRequestCost();
  }

  BatcherQueueT* batcher_queue;
  TF_RETURN_IF_ERROR(LookupOrCreateBatcherQueue(
      /* queue_name= */ batcher_queue_name,
      /* model_name= */ GetModelName(context),
      /* op_name= */ context->op_kernel().name(), /* queue= */ &batcher_queue));

  const bool splitting_enabled =
      batcher_
          ? batcher_queue_options_.enable_large_batch_splitting
          : adaptive_batcher_queue_options_.split_input_task_func != nullptr;
  if (forced_warmup_batch_size > 0 && splitting_enabled &&
      batch_components->size() > 1) {
    const size_t max_input_task_size =
        batcher_
            ? batcher_queue_options_.input_batch_size_limit
            : static_cast<size_t>(
                  adaptive_batcher_queue_options_.max_input_task_size.value_or(
                      adaptive_batcher_queue_options_.max_batch_size));
    if (batch_components->size() <= max_input_task_size) {
      // ConcatInputTensors only repeats row 0 for dummy warmup tasks; slicing
      // to 1 row avoids splitting inputs larger than max_execution_batch_size
      // into redundant forced-size executions while still letting inputs above
      // the input size limit be rejected.
      for (Tensor& input : batch_components->inputs) {
        input = input.Slice(0, 1);
      }
    }
  }

  if (!session_metadata().name().empty()) {
    WarmupStateRegistry::Key key(session_metadata().name(),
                                 session_metadata().version());
    // TODO(b/597617397): Support non-blocking warmup task isolation in
    // AdaptiveSharedBatchScheduler and remove outstanding_batch_mu_.
    if (adaptive_batcher_) {
      absl::MutexLock lock(outstanding_batch_mu_);
      if (GetGlobalWarmupStateRegistry().Lookup(key)) {
        outstanding_batch_mu_.Await({+[](int* num_outstanding_batched_items) {
                                       return *num_outstanding_batched_items ==
                                              0;
                                     },
                                     &num_outstanding_batched_items_});
        batch_components->is_warmup_task = true;
      }
      num_outstanding_batched_items_ += batch_components->size();
    } else if (GetGlobalWarmupStateRegistry().Lookup(key)) {
      // SharedBatchScheduler keeps warmup tasks isolated in single-task batches
      // without blocking caller threads.
      batch_components->is_warmup_task = true;
    }
  }

  // Capture the metric label strings before Schedule(): once the task is
  // scheduled, a background thread may run its done_callback and free
  // `context`, so reading `context` afterwards would be a use-after-free.
  const std::string model_name = GetModelName(context);
  const std::string op_name = context->op_kernel().name();

  absl::Status schedule_status = batcher_queue->Schedule(&batch_components);

  // Export per-criticality queue utilization metrics for the priority aware
  // batch scheduler. GetPriorityQueueState() returns nullopt when the priority
  // aware scheduler is disabled, in which case nothing is recorded. This runs
  // after Schedule() so the snapshot reflects the just-enqueued task.
  if (std::optional<PriorityQueueState> priority_queue_state =
          batcher_queue->GetPriorityQueueState();
      priority_queue_state.has_value()) {
    RecordPriorityQueueState(*priority_queue_state, model_name, op_name);
  }

  return schedule_status;
}

/*static*/ BatchResourceBase::BatcherT::QueueOptions
BatchResourceBase::GetBatcherQueueOptions(
    int32_t num_batch_threads, int32_t max_batch_size,
    int32_t batch_timeout_micros, int32_t max_enqueued_batches,
    const std::vector<int32_t>& allowed_batch_sizes,
    bool enable_large_batch_splitting, bool disable_padding) {
  return GetBatcherQueueOptions(
      num_batch_threads, max_batch_size, batch_timeout_micros,
      max_enqueued_batches, allowed_batch_sizes, enable_large_batch_splitting,
      disable_padding,
      /*batch_padding_policy=*/kPadUpPolicy,
      /*low_priority_max_batch_size=*/0,
      /*low_priority_batch_timeout_micros=*/0,
      /*low_priority_max_enqueued_batches=*/0,
      /*low_priority_allowed_batch_sizes=*/{},
      /*mixed_priority_batching_policy*/
      MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
      /*enable_priority_task_queue=*/false,
      /*enable_priority_aware_batch_scheduler_resplit=*/false,
      /*enable_batching_task_lazy_cancellation=*/false,
      /*per_criticality_batch_timeout_micros=*/{});
}

/*static*/ BatchResourceBase::BatcherT::QueueOptions
BatchResourceBase::GetBatcherQueueOptions(
    int32_t num_batch_threads, int32_t max_batch_size,
    int32_t batch_timeout_micros, int32_t max_enqueued_batches,
    const std::vector<int32_t>& allowed_batch_sizes,
    bool enable_large_batch_splitting, bool disable_padding,
    absl::string_view batch_padding_policy, int32_t low_priority_max_batch_size,
    int32_t low_priority_batch_timeout_micros,
    int32_t low_priority_max_enqueued_batches,
    const std::vector<int32_t>& low_priority_allowed_batch_sizes,
    MixedPriorityBatchingPolicy mixed_priority_batching_policy,
    bool enable_priority_task_queue,
    bool enable_priority_aware_batch_scheduler_resplit,
    bool enable_batching_task_lazy_cancellation,
    const std::vector<int64_t>& per_criticality_batch_timeout_micros) {
  BatcherT::QueueOptions batcher_queue_options;
  batcher_queue_options.input_batch_size_limit = max_batch_size;
  batcher_queue_options.max_enqueued_batches = max_enqueued_batches;
  batcher_queue_options.batch_timeout_micros = batch_timeout_micros;
  batcher_queue_options.batch_padding_policy =
      std::string(batch_padding_policy);
  if (low_priority_max_batch_size > 0) {
    batcher_queue_options.enable_priority_queue = true;
  }
  if (enable_priority_task_queue && disable_padding) {
    LOG(WARNING) << "disable_padding is not supported when "
                    "enable_priority_task_queue is true; overriding "
                    "disable_padding to false.";
    disable_padding = false;
  }
  LOG(INFO) << "Batcher queue options: "
            << "num_batch_threads=" << num_batch_threads << ", "
            << "max_batch_size=" << max_batch_size << ", "
            << "batch_timeout_micros=" << batch_timeout_micros << ", "
            << "max_enqueued_batches=" << max_enqueued_batches << ", "
            << "allowed_batch_sizes=["
            << absl::StrJoin(allowed_batch_sizes, ",") << "], "
            << "enable_large_batch_splitting=" << enable_large_batch_splitting
            << ", "
            << "disable_padding=" << disable_padding << ", "
            << "batch_padding_policy=" << batch_padding_policy << ", "
            << "low_priority_max_batch_size=" << low_priority_max_batch_size
            << ", "
            << "low_priority_batch_timeout_micros="
            << low_priority_batch_timeout_micros << ", "
            << "low_priority_max_enqueued_batches="
            << low_priority_max_enqueued_batches << ", "
            << "low_priority_allowed_batch_sizes=["
            << absl::StrJoin(low_priority_allowed_batch_sizes, ",") << "], "
            << "mixed_priority_batching_policy="
            << static_cast<int>(mixed_priority_batching_policy) << ", "
            << "enable_priority_task_queue=" << enable_priority_task_queue
            << ", "
            << "enable_priority_aware_batch_scheduler_resplit="
            << enable_priority_aware_batch_scheduler_resplit << ", "
            << "enable_batching_task_lazy_cancellation="
            << enable_batching_task_lazy_cancellation << ", "
            << "per_criticality_batch_timeout_micros=["
            << absl::StrJoin(per_criticality_batch_timeout_micros, ",") << "]";
  if (enable_priority_task_queue) {
    batcher_queue_options.enable_priority_task_queue = true;

    int64_t effective_max_execution_batch_size = max_batch_size;
    if (!allowed_batch_sizes.empty()) {
      effective_max_execution_batch_size = *allowed_batch_sizes.rbegin();
    }
    int64_t total_allowed_enqueued_entries =
        effective_max_execution_batch_size * max_enqueued_batches;

    batcher_queue_options.priority_aware_scheduler_options.max_queue_depth =
        std::max(total_allowed_enqueued_entries, static_cast<int64_t>(1));
    batcher_queue_options.priority_aware_scheduler_options.enable_task_resplit =
        enable_priority_aware_batch_scheduler_resplit;
    batcher_queue_options.priority_aware_scheduler_options
        .enable_lazy_cancellation_filtering =
        enable_batching_task_lazy_cancellation;

    size_t num_elements =
        std::min(tsl::criticality::kAllCriticalitiesDescending.size(),
                 per_criticality_batch_timeout_micros.size());
    for (size_t i = 0; i < num_elements; ++i) {
      auto criticality = tsl::criticality::kAllCriticalitiesDescending[i];
      int64_t timeout = per_criticality_batch_timeout_micros[i];
      batcher_queue_options.priority_aware_scheduler_options
          .criticality_batch_timeout_micros[criticality] = timeout;
    }
  }
  batcher_queue_options.high_priority_queue_options.input_batch_size_limit =
      max_batch_size;
  batcher_queue_options.high_priority_queue_options.max_enqueued_batches =
      max_enqueued_batches;
  batcher_queue_options.high_priority_queue_options.batch_timeout_micros =
      batch_timeout_micros;
  batcher_queue_options.low_priority_queue_options.input_batch_size_limit =
      low_priority_max_batch_size;
  batcher_queue_options.low_priority_queue_options.max_enqueued_batches =
      low_priority_max_enqueued_batches;
  batcher_queue_options.low_priority_queue_options.batch_timeout_micros =
      low_priority_batch_timeout_micros;
  if (low_priority_allowed_batch_sizes.empty()) {
    batcher_queue_options.low_priority_queue_options.max_execution_batch_size =
        low_priority_max_batch_size;
  } else {
    batcher_queue_options.low_priority_queue_options.max_execution_batch_size =
        *low_priority_allowed_batch_sizes.rbegin();
  }
  batcher_queue_options.low_priority_queue_options.allowed_batch_sizes =
      low_priority_allowed_batch_sizes;
  batcher_queue_options.mixed_priority_batching_policy =
      mixed_priority_batching_policy;
  batcher_queue_options.enable_large_batch_splitting =
      enable_large_batch_splitting;
  if (enable_large_batch_splitting) {
    batcher_queue_options.split_input_task_func =
        [](std::unique_ptr<BatchTask>* input_task,
           int open_batch_remaining_slot, int max_batch_size,
           std::vector<std::unique_ptr<BatchTask>>* output_tasks)
        -> absl::Status {
      return SplitInputTask(input_task, open_batch_remaining_slot,
                            max_batch_size, output_tasks);
    };
  }
  if (allowed_batch_sizes.empty()) {
    batcher_queue_options.max_execution_batch_size = max_batch_size;
    batcher_queue_options.high_priority_queue_options.max_execution_batch_size =
        max_batch_size;
  } else {
    batcher_queue_options.max_execution_batch_size =
        *allowed_batch_sizes.rbegin();
    batcher_queue_options.high_priority_queue_options.max_execution_batch_size =
        *allowed_batch_sizes.rbegin();
    batcher_queue_options.allowed_batch_sizes = allowed_batch_sizes;
  }
  batcher_queue_options.disable_padding = disable_padding;

  return batcher_queue_options;
}

/*static*/ BatchResourceBase::AdaptiveBatcherT::QueueOptions
BatchResourceBase::GetAdaptiveBatcherQueueOptions(
    int32_t max_batch_size, int32_t batch_timeout_micros,
    int32_t max_enqueued_batches, bool enable_large_batch_splitting,
    const std::vector<int32_t>& allowed_batch_sizes, bool disable_padding) {
  AdaptiveBatcherT::QueueOptions batcher_queue_options;
  batcher_queue_options.max_input_task_size =
      std::make_optional(max_batch_size);
  batcher_queue_options.max_enqueued_batches = max_enqueued_batches;
  batcher_queue_options.batch_timeout_micros = batch_timeout_micros;
  if (allowed_batch_sizes.empty()) {
    batcher_queue_options.max_batch_size = max_batch_size;
  } else {
    batcher_queue_options.max_batch_size = *allowed_batch_sizes.rbegin();
  }

  if (enable_large_batch_splitting) {
    batcher_queue_options.split_input_task_func =
        [](std::unique_ptr<BatchTask>* input_task,
           int open_batch_remaining_slot, int max_batch_size,
           std::vector<std::unique_ptr<BatchTask>>* output_tasks)
        -> absl::Status {
      return SplitInputTask(input_task, open_batch_remaining_slot,
                            max_batch_size, output_tasks);
    };
  }
  batcher_queue_options.disable_padding = disable_padding;

  return batcher_queue_options;
}

/*static*/ bool BatchResourceBase::ShouldEnablePriorityTaskQueue(
    const BatchResourceOptions& options) {
  if (options.enable_priority_aware_batch_scheduler) {
    return true;
  }
  if (!options.enable_priority_task_queue) {
    return false;
  }
  if (options.mixed_priority_batching_policy ==
          MixedPriorityBatchingPolicy::kPriorityIsolation &&
      options.low_priority_max_batch_size > 0) {
    LOG(WARNING) << "enable_priority_task_queue is ignored when "
                    "mixed_priority_batching_policy is priority_isolation with "
                    "low_priority_max_batch_size > 0; falling back to legacy "
                    "batch queue to preserve priority isolation.";
    return false;
  }
  return true;
}

/*static*/ BatchResourceBase::BatcherT::Options
BatchResourceBase::GetBatcherOptions(const BatchResourceOptions& options) {
  BatcherT::Options batcher_options;
  batcher_options.num_batch_threads = options.num_batch_threads;
  batcher_options.num_warmup_batch_threads = options.num_warmup_batch_threads;
  if (options.mixed_priority_batching_policy ==
          MixedPriorityBatchingPolicy::kPriorityMerge ||
      options.enable_priority_aware_batch_scheduler) {
    batcher_options.use_global_scheduler = true;
    batcher_options.rank_queues = true;
  }
  return batcher_options;
}

/*static*/ absl::Status BatchResourceBase::ValidateBatch(const BatchT& batch) {
  for (int task_idx = 0; task_idx < batch.num_tasks(); ++task_idx) {
    const BatchResourceBase::BatchTask& task = batch.task(task_idx);

    if (task.inputs.size() != batch.task(0).inputs.size()) {
      return absl::InvalidArgumentError(
          "Batching inputs must have equal number of edges");
    }
  }

  return absl::OkStatus();
}

bool BatchResourceBase::IsLowPriorityBatch(const BatchT& batch) const {
  if (batcher_queue_options_.enable_priority_task_queue) {
    return false;
  }
  if (!batcher_queue_options_.enable_priority_queue) return false;
  if (batch.empty()) return false;

  // TODO(b/316379576): Once the criticality and priority become configurable,
  // this should rely on the batch parameters instead of the hard coded value.
  return batch.task(0).criticality() ==
             tsl::criticality::Criticality::kSheddablePlus ||
         batch.task(0).criticality() ==
             tsl::criticality::Criticality::kSheddable;
}

// Returns the smallest entry in 'allowed_batch_sizes_' that is greater than
// or equal to 'batch_size'. If 'allowed_batch_sizes_' is empty, simply
// returns 'batch_size'.
int BatchResourceBase::RoundToLowestAllowedBatchSize(
    int batch_size, bool is_low_priority_batch) const {
  const std::vector<int32_t>& allowed_batch_sizes =
      is_low_priority_batch ? batcher_queue_options_.low_priority_queue_options
                                  .allowed_batch_sizes
                            : allowed_batch_sizes_;

  return GetNextAllowedBatchSize(batch_size, allowed_batch_sizes,
                                 batcher_queue_options_.disable_padding);
}

absl::Status BatchResourceBase::ConcatInputTensors(
    const BatchT& batch,
    const std::vector<std::unique_ptr<BatchTask>>& unbatched_tasks,
    OpKernelContext* context, std::vector<Tensor>* concatenated_tensors) const {
  if (batch.num_tasks() == 0) {
    return absl::InvalidArgumentError("Empty batch.");
  }

  int unbatched_tasks_size = GetTotalTaskSize(unbatched_tasks);
  const bool just_for_warmup = batch.task(0).forced_warmup_batch_size > 0;
  const int padded_batch_size =
      just_for_warmup
          ? batch.task(0).forced_warmup_batch_size
          : RoundToLowestAllowedBatchSize(batch.size() + unbatched_tasks_size,
                                          IsLowPriorityBatch(batch));
  const int padding_amount =
      just_for_warmup ? padded_batch_size
                      : padded_batch_size - batch.size() - unbatched_tasks_size;
  tsl::profiler::TraceMe trace_me(
      [padded_batch_size, padding_amount,
       disable_padding = batcher_queue_options_.disable_padding]() {
        return tsl::profiler::TraceMeEncode(
            "ConcatInputTensors",
            {{"batch_size_after_padding", padded_batch_size},
             {"padding_amount", padding_amount},
             {"disable_padding", disable_padding}});
      });
  RecordBatchTaskSizeSum(batch.size(), unbatched_tasks_size,
                         GetModelName(context), context->op_kernel().name());

  // TODO(b/316379576): Add metrics for the breakdown between the size of the
  // original batch size and the unbatched task size and update the batch size
  // to include the unbatched tasks.
  RecordPaddingSize(padding_amount, GetModelName(context), padded_batch_size,
                    context->op_kernel().name());
  RecordPaddingSizeV2(padding_amount, GetModelName(context), padded_batch_size,
                      context->op_kernel().name());
  RecordProcessedBatchSize(padded_batch_size, GetModelName(context),
                           context->op_kernel().name());
  RecordProcessedBatchSizeV2(padded_batch_size, GetModelName(context),
                             context->op_kernel().name());
  RecordBatchSize(batch.size(), GetModelName(context),
                  context->op_kernel().name());

  // All tasks should have the same number of input edges.
  const int num_inputs = batch.task(0).inputs.size();
  concatenated_tensors->reserve(num_inputs);

  // Process each input one at a time (the typical case has just one). When
  // `just_for_warmup` is true, the real data is not added. Otherwise, the real
  // data is added to the front of each `concatenated_tensor`.
  for (int i = 0; i < num_inputs; ++i) {
    // Concatenate the tasks ith input tensors into a big output tensor.
    std::vector<Tensor> to_concatenate;
    if (just_for_warmup) {
      to_concatenate.reserve(padding_amount);
    } else {
      to_concatenate.reserve(batch.num_tasks() + unbatched_tasks.size() +
                             padding_amount);
      for (int task_idx = 0; task_idx < batch.num_tasks(); ++task_idx) {
        to_concatenate.push_back(batch.task(task_idx).inputs.at(i));
      }
      for (int task_idx = 0; task_idx < unbatched_tasks.size(); ++task_idx) {
        to_concatenate.push_back(unbatched_tasks[task_idx]->inputs.at(i));
      }
    }

    // Add padding as needed if padding is allowed. Use the first row of the
    // first task's tensor as the data for padding.
    if (padding_amount != 0) {
      const Tensor& padding_source = batch.task(0).inputs.at(i);
      Tensor padding;
      if (padding_source.shape().dim_size(0) == 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Cannot use an empty tensor with zero rows as padding when "
            "batching. (Input ",
            i, " got shape ", padding_source.shape().DebugString(), ".)"));
      }
      if (padding_source.shape().dim_size(0) == 1) {
        padding = padding_source;
      } else {
        padding = padding_source.Slice(0, 1);
      }
      for (int i = 0; i < padding_amount; ++i) {
        to_concatenate.push_back(padding);
      }
    }

    Tensor concatenated_tensor;
    absl::Status concat_status =
        Concat(context, to_concatenate, &concatenated_tensor);
    TF_RETURN_IF_ERROR(concat_status);
    concatenated_tensors->push_back(concatenated_tensor);
  }
  return absl::OkStatus();
}

/*static*/ absl::Status BatchResourceBase::SplitInputTask(
    std::unique_ptr<BatchTask>* input_task_ptr, int open_batch_remaining_slot,
    int max_batch_size, std::vector<std::unique_ptr<BatchTask>>* output_tasks) {
  BatchTask& raw_input_task = **input_task_ptr;
  const int64_t input_task_size = raw_input_task.size();
  DCHECK_GT(input_task_size, 0);

  const internal::InputSplitMetadata input_split_metadata(
      input_task_size, open_batch_remaining_slot, max_batch_size);
  const absl::FixedArray<int>& task_sizes = input_split_metadata.task_sizes();
  const int num_batches = task_sizes.size();
  const std::vector<int64_t> output_task_sizes(task_sizes.begin(),
                                               task_sizes.end());

  // Split every input tensor before taking ownership of `*input_task_ptr` or
  // constructing `IncrementalBarrier`, so that on failure `*input_task_ptr` and
  // `output_tasks` are left untouched.
  const int num_input_tensors = raw_input_task.inputs.size();
  std::vector<std::vector<Tensor>> split_tensors_per_input;
  split_tensors_per_input.reserve(num_input_tensors);
  for (int i = 0; i < num_input_tensors; ++i) {
    std::vector<Tensor> split_tensors;
    const Tensor& input_tensor = raw_input_task.inputs[i];
    // TODO(b/154140947):
    // Figure out the optimal implementation of Split, by using
    // 'Tensor::Slice' and eliminating unnecessary memcpy as much as possible.
    const absl::Status split_status =
        Split(raw_input_task.context, input_tensor, output_task_sizes,
              &split_tensors);
    if (!split_status.ok()) {
      return absl::InternalError(
          absl::StrCat("When splitting input, Tensor split operation failed: ",
                       split_status.message()));
    }
    if (split_tensors.size() != output_task_sizes.size()) {
      return absl::InternalError(absl::StrCat(
          "When splitting input, tensor split operation did not work as "
          "expected; got ",
          split_tensors.size(), " splits; expected ",
          output_task_sizes.size()));
    }
    split_tensors_per_input.push_back(std::move(split_tensors));
  }

  std::shared_ptr<BatchTask> input_task = std::move(*input_task_ptr);

  std::optional<InputSubtaskInfo> input_subtask_info = std::nullopt;
  std::shared_ptr<TensorMatrix> split_task_output;
  if (input_task->is_subtask()) {
    // If the input task is already a subtask, we store its current output and
    // split index so that we can place the output of the new subtasks in the
    // correct position in the original output TensorMatrix.
    // This will only be triggered when using PriorityTaskQueue as its task
    // queue is not FIFO, but takes priority and start time into account.
    input_subtask_info =
        InputSubtaskInfo(input_task->output, input_task->split_index);
    split_task_output = std::make_shared<TensorMatrix>();
  } else {
    // If the input task is not a subtask, we use its output to store the
    // output of the new subtasks directly.
    split_task_output = input_task->output;
  }

  split_task_output->resize(num_batches);
  for (int i = 0; i < num_batches; ++i) {
    (*split_task_output)[i].resize(input_task->context->num_outputs());
  }

  // `split_task_done_callback` runs only after all split tasks are complete.
  std::function<void()> split_task_done_callback =
      [input_task, split_task_output, input_subtask_info]() mutable {
        // Check if any split task has already failed (e.g. due to eviction from
        // the priority queue). If so, skip the output concatenation — the
        // output TensorMatrix may contain uninitialized entries that would
        // cause a crash in Concat/memcpy.
        absl::Status task_status = input_task->status->status();
        if (!task_status.ok()) {
          input_task->FinishTask(task_status);
          return;
        }
        OpKernelContext* context = input_task->context;
        absl::Status final_status = absl::OkStatus();
        const int num_output = context->num_outputs();

        for (int i = 0; i < num_output; ++i) {
          Tensor output_tensor;
          if (absl::Status status = ConcatSplitTaskOutput(
                  *split_task_output, i, context, &output_tensor);
              !status.ok()) {
            // Aggregate status (FinishTask will perform the final Update)
            final_status.Update(status);
            continue;
          }

          if (input_task->forced_warmup_batch_size == 0) {
            if (input_subtask_info.has_value()) {
              (*input_subtask_info->output)[input_subtask_info->split_index]
                                           [i] = std::move(output_tensor);
            } else {
              input_task->context->set_output(i, std::move(output_tensor));
            }
          }
        }
        input_task->FinishTask(final_status);
      };

  IncrementalBarrier barrier(split_task_done_callback);

  output_tasks->reserve(num_batches);
  for (int i = 0; i < num_batches; i++) {
    std::unique_ptr<BatchTask> subtask =
        input_task->CreateSplitTask(i, barrier.Inc());
    // Set the output tensor matrix for the subtask.
    // For immediate subtasks, this is a shared pointer to the original output
    // tensor matrix.
    // For re-split subtasks, this is a new temporary tensor matrix that will
    // be used to place the output of the new subtasks in the correct position.
    subtask->output = split_task_output;
    // Move the split parts of every input tensor into the new task.
    for (int j = 0; j < num_input_tensors; ++j) {
      subtask->inputs.push_back(std::move(split_tensors_per_input[j][i]));
    }
    output_tasks->push_back(std::move(subtask));
  }
  return absl::OkStatus();
}

absl::Status BatchResourceBase::SplitOutputTensors(
    const std::vector<Tensor>& combined_outputs, BatchT* batch,
    std::vector<std::unique_ptr<BatchTask>>& unbatched_tasks) const {
  DCHECK_GE(batch->num_tasks(), 1);
  if (batch->num_tasks() < 1) {
    return absl::InternalError(absl::StrCat(
        "Batch size expected to be positive; was ", batch->num_tasks()));
  }

  std::vector<int64_t> task_sizes;
  task_sizes.reserve(batch->num_tasks() + unbatched_tasks.size());
  for (int i = 0; i < batch->num_tasks(); ++i) {
    task_sizes.push_back(batch->task(i).size());
  }
  for (int i = 0; i < unbatched_tasks.size(); ++i) {
    task_sizes.push_back(unbatched_tasks[i]->size());
  }
  int unbatched_tasks_size = GetTotalTaskSize(unbatched_tasks);
  const int padding_size =
      batcher_queue_options_.disable_padding
          ? 0
          : RoundToLowestAllowedBatchSize(batch->size() + unbatched_tasks_size,
                                          IsLowPriorityBatch(*batch)) -
                batch->size() - unbatched_tasks_size;

  DCHECK_EQ(batch->task(0).context->num_outputs(), combined_outputs.size());
  int combined_outputs_size = combined_outputs.size();
  if (combined_outputs_size != batch->task(0).context->num_outputs()) {
    return absl::InternalError("Wrong number of batched output tensors");
  }

  // Split each element of `combined_outputs` according to task sizes
  // within the batch, and use this to populate context outputs.
  for (int i = 0, iter_limit = combined_outputs.size(); i < iter_limit; ++i) {
    const Tensor& output_tensor = combined_outputs[i];
    if (output_tensor.shape().dims() == 0) {
      return absl::FailedPreconditionError(
          "Batched output tensor has 0 dimensions");
    }
    int64_t zeroth_dim_output_tensor_size = output_tensor.shape().dim_size(0);
    if (zeroth_dim_output_tensor_size !=
        static_cast<int64_t>(batch->size() + unbatched_tasks_size +
                             padding_size)) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Batched output tensor's 0th dimension does not equal the sum of "
          "the 0th dimension sizes of the input tensors. "
          "0th dimension size: ",
          zeroth_dim_output_tensor_size, "; batch size: ", batch->size(),
          "; unbatched tasks size: ", unbatched_tasks_size,
          "; padding size: ", padding_size));
    }

    std::vector<Tensor> split_tensor;
    const absl::Status split_status = SplitBatchedOutputTensor(
        output_tensor, task_sizes, padding_size, &split_tensor);
    DCHECK(split_status.ok()) << split_status;
    if (!split_status.ok()) {
      return absl::InternalError(absl::StrCat("Tensor split operation failed: ",
                                              split_status.message()));
    }
    DCHECK_EQ(split_tensor.size(), task_sizes.size());
    if (split_tensor.size() != task_sizes.size()) {
      return absl::InternalError(absl::StrCat(
          "Tensor split operation did not work as expected; got ",
          split_tensor.size(), " splits; expected ", task_sizes.size()));
    }

    for (int j = 0; j < batch->num_tasks(); ++j) {
      BatchTask& task = *(batch->mutable_task(j));
      if (task.is_partial) {
        std::vector<Tensor>& tensor_vector = (*task.output)[task.split_index];
        tensor_vector[i] = std::move(split_tensor[j]);
      } else {
        task.context->set_output(i, split_tensor[j]);
      }
    }
    for (int j = 0; j < unbatched_tasks.size(); ++j) {
      // The unbatched tasks are not split, so no need to handle the partial
      // case separately.
      unbatched_tasks[j]->context->set_output(
          i, split_tensor[batch->num_tasks() + j]);
    }
  }

  return absl::OkStatus();
}

void BatchResourceBase::CleanUpFunctionHelper(
    BatchTask& task, const absl::Status& status) const {
  if (!status.ok() &&
      absl::StrContains(status.message(),
                        "Function was cancelled before it was started")) {
    // Do not propagate this error; Prefer a more helpful error message.
    LOG(ERROR) << "ERROR!!!! " << status.message();
    task.FinishTask(absl::OkStatus());
    return;
  }
  task.FinishTask(status);
}

void BatchResourceBase::ProcessFuncBatch(
    std::unique_ptr<BatchT> batch,
    std::vector<std::unique_ptr<BatchTask>> unbatched_tasks) const {
  if (batch->empty()) {
    return;
  }

  // We use the 'propagated_context' from one of the threads which setup one
  // of the tasks. This will propagate any common context over all the threads
  // which are running this Session, of which this BatchOp is a part.
  WithContext wc(batch->task(batch->num_tasks() - 1).propagated_context);

  // TODO(b/185852990): Add a unit test to check the context is correctly set.
  // Creates the CostMeasurements within the same context that runs the Session.
  const CostMeasurement::Context batching_context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements =
      CreateCostMeasurements(batching_context);

  auto& last_task = batch->task(batch->num_tasks() - 1);
  OpKernelContext* last_task_context = last_task.context;
  const std::string& model_name = GetModelName(last_task_context);
  const std::string& op_name = last_task_context->op_kernel().name();

  // Regardless of the outcome, we need to propagate the status to the
  // individual tasks and signal that they are done. We use MakeCleanup() to
  // ensure that this happens no matter how we exit the method below.
  absl::Status status;
  bool cleanup_done = false;
  int64_t processed_size = batch->size();
  auto cleanup_fn = [&](const absl::Status& status) {
    if (cleanup_done) {
      return;
    }
    // TODO(b/316379576): Update this to take the unbatch task cost into
    // consideration when excluding the wasted cost and propagate cost to the
    // unbatched tasks.
    SplitBatchCostsAndRecordMetrics(
        /* model_name= */ model_name, /* op_name= */ op_name,
        batch_cost_measurements, processed_size, *batch);
    // Clear the measurements before unblocking the batch task, as measurements
    // are associated with the task's thread context.
    batch_cost_measurements.clear();
    for (int i = 0; i < batch->num_tasks(); ++i) {
      CleanUpFunctionHelper(*batch->mutable_task(i), status);
    }
    for (int i = 0; i < unbatched_tasks.size(); ++i) {
      CleanUpFunctionHelper(*unbatched_tasks[i], status);
    }
    cleanup_done = true;
  };

  auto finally =
      gtl::MakeCleanup([&cleanup_fn, &status] { cleanup_fn(status); });

  status = ValidateBatch(*batch);
  if (!status.ok()) {
    return;
  }

  std::vector<Tensor> concatenated_tensors;
  status = ConcatInputTensors(*batch, unbatched_tasks, last_task_context,
                              &concatenated_tensors);
  processed_size =
      RoundToLowestAllowedBatchSize(batch->size(), IsLowPriorityBatch(*batch));
  if (!status.ok()) {
    return;
  }

  std::vector<Tensor> combined_outputs;
  std::vector<Tensor> args(concatenated_tensors.begin(),
                           concatenated_tensors.end());
  const auto& captured_inputs =
      batch->task(batch->num_tasks() - 1).captured_inputs;
  args.insert(args.end(), captured_inputs.begin(), captured_inputs.end());

  RecordBatchDelayMetrics(
      *batch, model_name, op_name, processed_size,
      /*batch_schedule_time=*/absl::FromUnixNanos(EnvTime::NowNanos()),
      GetBatchTimeout());

  // Releases the cleanup method here, because the callback of the function
  // library runtime will handle it now.
  finally.release();
  ProcessFuncBatchImpl(last_task, args, &combined_outputs,
                       [&](const absl::Status& run_status) {
                         absl::Status final_status;
                         auto run_finally = gtl::MakeCleanup([&]() {
                           // We do the cleanup here as an optimization, so that
                           // it runs in the underlying TF inter-op threadpool.
                           // Running it in the threadpool, let's the ensuing
                           // ops be scheduled faster, because the executor will
                           // add them to the front of the threadpool's task
                           // queue rather than the end.
                           cleanup_fn(final_status);
                         });
                         final_status = run_status;
                         if (!final_status.ok()) {
                           return;
                         }
                         if (last_task.forced_warmup_batch_size == 0) {
                           final_status = SplitOutputTensors(
                               combined_outputs, batch.get(), unbatched_tasks);
                         }
                       });
}

// Processes a batch of one or more BatchTask entries.
void BatchResourceBase::ProcessBatch(std::unique_ptr<BatchT> batch) const {
  if (batch->empty()) {
    return;
  }

  // We use the 'propagated_context' from one of the threads which setup one
  // of the tasks. This will propagate any common context over all the threads
  // which are running this Session, of which this BatchOp is a part.
  WithContext wc(batch->task(batch->num_tasks() - 1).propagated_context);

  // TODO(b/185852990): Add a unit test to check the context is correctly set.
  // Creates the CostMeasurement within the same context that runs the Session.
  const CostMeasurement::Context batching_context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements =
      CreateCostMeasurements(batching_context);

  int64_t processed_size = batch->size();

  OpKernelContext* last_task_context =
      batch->task(batch->num_tasks() - 1).context;
  const std::string& model_name = GetModelName(last_task_context);
  const std::string& op_name = last_task_context->op_kernel().name();

  auto batch_cost_cleanup = gtl::MakeCleanup([&] {
    SplitBatchCostsAndRecordMetrics(
        /* model_name= */ model_name, /* op_name= */ op_name,
        batch_cost_measurements, processed_size, *batch);
  });

  const absl::Status validate_status = ValidateBatch(*batch);
  if (!validate_status.ok()) {
    batch->mutable_task(batch->num_tasks() - 1)->FinishTask(validate_status);
    return;
  }

  // All tasks should have the same number of input edges.
  const int num_input_edges = batch->task(0).inputs.size();
  std::vector<Tensor> concatenated_tensors;
  const absl::Status concat_status =
      ConcatInputTensors(*batch, {}, last_task_context, &concatenated_tensors);
  processed_size =
      RoundToLowestAllowedBatchSize(batch->size(), IsLowPriorityBatch(*batch));
  if (!concat_status.ok()) {
    batch->mutable_task(batch->num_tasks() - 1)->FinishTask(concat_status);
    return;
  }

  // Process each input edge one at a time (the typical case has just one).
  for (int i = 0; i < num_input_edges; ++i) {
    last_task_context->set_output(i, concatenated_tensors[i]);

    // Emit batch->num_tasks() - 1 empty output tensors.
    for (int task_idx = 0; task_idx < batch->num_tasks() - 1; ++task_idx) {
      BatchTask* task = batch->mutable_task(task_idx);
      TensorShape output_shape(task->inputs[i].shape());
      output_shape.set_dim(0, 0);
      Tensor* output = nullptr;
      absl::Status s = task->context->allocate_output(i, output_shape, &output);
      if (!s.ok()) {
        task->FinishTask(s);
        return;
      }
    }
  }
  // Emit batch->num_tasks() - 1 empty index tensors.
  for (int task_idx = 0; task_idx < batch->num_tasks() - 1; ++task_idx) {
    BatchTask* task = batch->mutable_task(task_idx);
    TensorShape index_shape({0, 3});
    Tensor* output = nullptr;
    absl::Status s =
        task->context->allocate_output(num_input_edges, index_shape, &output);
    if (!s.ok()) {
      task->FinishTask(s);
      return;
    }
  }
  // Emit all ID tensors.
  for (int task_idx = 0; task_idx < batch->num_tasks(); ++task_idx) {
    BatchTask* task = batch->mutable_task(task_idx);
    Tensor* id;
    absl::Status s = task->context->allocate_output(num_input_edges + 1,
                                                    TensorShape({}), &id);
    if (!s.ok()) {
      task->FinishTask(s);
      return;
    }
    id->scalar<int64_t>()() = task->guid;
  }

  absl::Status emit_status =
      EmitIndexTensor(last_task_context, *batch, num_input_edges);
  if (!emit_status.ok()) {
    batch->mutable_task(batch->num_tasks() - 1)->FinishTask(emit_status);
    return;
  }

  // Signal done for each element of the batch. (At this point, the contexts
  // are no longer guaranteed to remain live.)
  for (int task_idx = 0; task_idx < batch->num_tasks(); ++task_idx) {
    batch->mutable_task(task_idx)->FinishTask(absl::OkStatus());
  }
}

/*static*/ absl::Status BatchResourceBase::EmitIndexTensor(
    OpKernelContext* context, const BatchT& batch, int output_index) {
  const TensorShape index_shape({batch.num_tasks(), 3});
  Tensor* index = nullptr;
  TF_RETURN_IF_ERROR(
      context->allocate_output(output_index, index_shape, &index));
  auto index_flat = index->shaped<int64_t, 2>({batch.num_tasks(), 3});
  size_t offset = 0;
  for (int task_idx = 0; task_idx < batch.num_tasks(); ++task_idx) {
    const BatchTask& task = batch.task(task_idx);
    index_flat(task_idx, 0) = task.guid;
    index_flat(task_idx, 1) = offset;
    index_flat(task_idx, 2) = offset + task.size();
    offset += task.size();
  }
  return absl::OkStatus();
}

void BatchResourceBase::ProcessBatchCallBack(
    std::unique_ptr<Batch<BatchTask>> batch,
    std::vector<std::unique_ptr<BatchTask>> unbatched_tasks) {
  if (adaptive_batcher_ && !session_metadata().name().empty()) {
    absl::MutexLock lock(outstanding_batch_mu_);
    num_outstanding_batched_items_ -= batch->size();
  }
  if (!has_process_batch_function_) {
    ProcessBatch(std::move(batch));
  } else {
    ProcessFuncBatch(std::move(batch), std::move(unbatched_tasks));
  }
}

absl::Status BatchResourceBase::LookupOrCreateBatcherQueue(
    const std::string& queue_name, const std::string& model_name,
    const std::string& op_name, BatcherQueueT** queue) {
  mutex_lock l(batcher_queues_mu_);

  auto it = batcher_queues_.find(queue_name);
  if (it != batcher_queues_.end()) {
    *queue = it->second.get();
    return absl::OkStatus();
  }

  std::unique_ptr<BatcherQueueT> new_queue;
  if (batcher_) {
    BatcherT::QueueOptions batcher_queue_options = batcher_queue_options_;
    batcher_queue_options.model_batch_stats = &GlobalBatchStatsRegistry().model(
        /* model_name= */ model_name, /* op_name= */ op_name);

    TF_RETURN_IF_ERROR(batcher_->AddQueue(
        batcher_queue_options,
        absl::bind_front(&BatchResourceBase::ProcessBatchCallBack, this),
        &new_queue));
  } else if (adaptive_batcher_) {
    std::function<void(std::unique_ptr<Batch<BatchTask>>)>
        reduced_process_batch_callback = [this](std::unique_ptr<BatchT> batch) {
          ProcessBatchCallBack(std::move(batch), {});
        };
    TF_RETURN_IF_ERROR(adaptive_batcher_->AddQueue(
        adaptive_batcher_queue_options_, reduced_process_batch_callback,
        &new_queue));
  } else {
    return absl::InternalError("No batcher defined.");
  }
  *queue = new_queue.get();
  batcher_queues_[queue_name] = std::move(new_queue);
  return absl::OkStatus();
}

std::optional<absl::Duration> BatchResourceBase::GetBatchTimeout() const {
  if (batcher_) {
    return absl::Microseconds(batcher_queue_options_.batch_timeout_micros);
  }
  if (adaptive_batcher_) {
    return absl::Microseconds(
        adaptive_batcher_queue_options_.batch_timeout_micros);
  }
  return std::nullopt;
}

void BatchResourceBase::SplitBatchCostsAndRecordMetrics(
    const std::string& model_name, const std::string& op_name,
    const std::vector<std::unique_ptr<CostMeasurement>>&
        batch_cost_measurements,
    const int64_t processed_size, BatchT& batch) {
  absl::flat_hash_map<std::string, absl::Duration> batch_costs;
  // 1. Split the batch costs to each task.
  for (const auto& batch_cost_measurement : batch_cost_measurements) {
    if (batch_cost_measurement->GetTotalCost() <= absl::ZeroDuration()) {
      continue;
    }
    if (batch.size() == 0) {  // NOLINT: empty() checks the batch contains 0
                              // tasks. size() gets the sum of task sizes.
      LOG_EVERY_N_SEC(ERROR, 60)
          << "Non-zero cost collected but the batch size is 0.";
      return;
    }
    if (processed_size == 0) {
      LOG_EVERY_N_SEC(ERROR, 60)
          << "Non-zero cost collected but the processed size is 0.";
      return;
    }
    const absl::string_view cost_type = batch_cost_measurement->GetCostType();
    const absl::Duration total_cost = batch_cost_measurement->GetTotalCost();
    batch_costs[cost_type] = total_cost;

    // Smeared batch cost: cost for processing this batch.
    RecordBatchCosts(model_name, processed_size,
                     absl::StrCat(cost_type, kWithSmearSuffix), total_cost);
    // Non-smeared batch cost: cost for processing inputs in this batch, i.e.
    // cost for processing paddings is excluded.
    RecordBatchCosts(model_name, processed_size,
                     absl::StrCat(cost_type, kNoSmearSuffix),
                     total_cost / processed_size * batch.size());

    // Register batch stats for in-process use.
    if (cost_type == kTpuCostName) {
      ModelBatchStats& model_stats = GlobalBatchStatsRegistry().model(
          /* model_name= */ model_name, /* op_name= */ op_name);
      model_stats.batch_size(processed_size).tpu_cost().Register(total_cost);
      // batch.size() is the size of the original batch before padding.
      model_stats.RegisterProcessedSize(batch.size());
    }

    for (int i = 0; i < batch.num_tasks(); i++) {
      RequestCost* request_cost = batch.task(i).request_cost;
      // Skip recording the cost if the request_cost is null.
      if (!request_cost) continue;

      // Smeared cost: cost of paddings are assigned to each task.
      const auto cost_with_smear =
          total_cost / batch.size() * batch.task(i).size();

      // Non-smeared cost: cost of paddings are not assigned to any tasks.
      const auto cost_no_smear =
          total_cost / processed_size * batch.task(i).size();

      request_cost->RecordCost(
          {{absl::StrCat(cost_type, kWithSmearSuffix), cost_with_smear},
           {absl::StrCat(cost_type, kNoSmearSuffix), cost_no_smear}});
    }
  }

  // 2. Records the batch metrics in each task.
  const int64_t padding_size = processed_size - batch.size();
  for (int i = 0; i < batch.num_tasks(); i++) {
    RequestCost* request_cost = batch.task(i).request_cost;
    // Skip recording the metrics if the request_cost is null.
    if (!request_cost) continue;

    request_cost->RecordBatchMetrics(RequestCost::BatchMetrics{
        processed_size, static_cast<int64_t>(batch.task(i).size()),
        padding_size, batch_costs});
  }
}

void BatchResourceBase::RecordBatchDelayMetrics(
    const BatchResourceBase::BatchT& batch, const std::string& model_name,
    const std::string& op_name, int64_t processed_size,
    absl::Time batch_schedule_time,
    std::optional<absl::Duration> batch_timeout) {
  absl::Time earliest_task_start_time = absl::InfiniteFuture();
  for (int i = 0; i < batch.num_tasks(); ++i) {
    earliest_task_start_time =
        std::min(earliest_task_start_time,
                 absl::FromUnixNanos(batch.task(i).start_time));
  }
  for (int i = 0; i < batch.num_tasks(); ++i) {
    const BatchResourceBase::BatchTask& task = batch.task(i);

    const absl::Time start_time = absl::FromUnixNanos(task.start_time);
    const absl::Duration total_scheduler_delay =
        batch_schedule_time - start_time;

    // The duration from when the task was enqueued to when the earliest task in
    // its batch has been in the queue for a duration of batch_timeout (i.e.
    // when the task is eligible being scheduled into a batch, regardless of the
    // number of tasks in the queue) is considered as batching delay, and the
    // remaining duration in the queue is considered as queueing delay.
    const absl::Duration remaining_batch_timeout =
        std::max(earliest_task_start_time +
                     batch_timeout.value_or(absl::ZeroDuration()) - start_time,
                 absl::ZeroDuration());
    const absl::Duration batching_delay =
        std::min(remaining_batch_timeout, total_scheduler_delay);
    const absl::Duration queueing_delay =
        total_scheduler_delay - batching_delay;

    const std::string criticality_str = absl::StrCat(task.criticality());
    RecordBatchDelayUs(absl::ToInt64Microseconds(total_scheduler_delay),
                       model_name, op_name, processed_size);
    RecordBatchDelayUsV2(absl::ToInt64Microseconds(total_scheduler_delay),
                         model_name, op_name, processed_size, criticality_str);
    RecordQueueingDelayUsV2(absl::ToInt64Microseconds(queueing_delay),
                            model_name, op_name, processed_size,
                            criticality_str);

    RequestCost* request_cost = task.request_cost;
    // Skip recording the cost if the request_cost is null.
    if (!request_cost) continue;

    request_cost->RecordMetrics(
        {{"batching_delay_msecs", absl::ToDoubleMilliseconds(batching_delay)},
         {"batch_queueing_delay_msecs",
          absl::ToDoubleMilliseconds(queueing_delay)}});
  }
}

}  // namespace serving
}  // namespace tensorflow
