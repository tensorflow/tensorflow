/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(PLATFORM_GOOGLE)
#include "base/context.h"
#endif
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/lib/monitoring/cell_reader.h"
#include "xla/tsl/lib/monitoring/test_utils.h"
#include "xla/tsl/platform/criticality.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/common_runtime/cost_constants.h"
#include "tensorflow/core/common_runtime/cost_measurement.h"
#include "tensorflow/core/common_runtime/cost_measurement_registry.h"
#include "tensorflow/core/common_runtime/request_cost.h"
#include "tensorflow/core/framework/device.h"
#include "tensorflow/core/framework/device_factory.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/numeric_types.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler_utils.h"
#include "tensorflow/core/kernels/batching_util/batch_stats.h"
#include "tensorflow/core/kernels/batching_util/shared_batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/threadsafe_status.h"
#include "tensorflow/core/kernels/batching_util/warmup.h"
#include "tensorflow/core/lib/monitoring/cell_reader.h"
#include "tensorflow/core/platform/context.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/test_benchmark.h"
#include "tensorflow/core/public/session_options.h"
#include "tensorflow/core/public/version.h"
#include "tsl/platform/refcount.h"

namespace tensorflow {
namespace serving {
namespace {

using ::tensorflow::monitoring::testing::CellReader;
using ::tensorflow::monitoring::testing::Histogram;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(BatchTaskCriticalityTest, CriticalityDefaultsToCritical) {
  BatchResourceBase::BatchTask batch_task;
  EXPECT_EQ(batch_task.criticality(), tsl::criticality::Criticality::kCritical);
}

TEST(BatchTaskTest, IsDeadlineExceeded) {
  BatchResourceBase::BatchTask task;
  const absl::Time now = absl::Now();

  task.rpc_deadline = now + absl::Seconds(10);
  EXPECT_FALSE(task.IsDeadlineExceeded(now));

  task.rpc_deadline = now - absl::Seconds(10);
  EXPECT_TRUE(task.IsDeadlineExceeded(now));
}

TEST(BatchTaskTest, IsCancelled) {
  BatchResourceBase::BatchTask task;

  bool cancelled = false;
  task.is_rpc_cancelled = [&cancelled]() { return cancelled; };
  EXPECT_FALSE(task.IsCancelled());

  cancelled = true;
  EXPECT_TRUE(task.IsCancelled());
}

TEST(BatchTaskTest, CreateSplitTaskCopiesFields) {
  BatchResourceBase::BatchTask task;
  task.rpc_deadline = absl::Now() + absl::Seconds(10);
  bool cancelled = false;
  task.is_rpc_cancelled = [&cancelled]() { return cancelled; };
  task.is_warmup_task = true;

  std::unique_ptr<BatchResourceBase::BatchTask> split_task =
      task.CreateSplitTask(0, []() {});

  EXPECT_EQ(split_task->rpc_deadline, task.rpc_deadline);
  EXPECT_FALSE(split_task->IsCancelled());
  cancelled = true;
  EXPECT_TRUE(split_task->IsCancelled());
  EXPECT_TRUE(split_task->is_warmup());
}

struct PriorityTestParams {
  std::string test_name;
  bool enable_large_batch_splitting;
  MixedPriorityBatchingPolicy mixed_priority_batching_policy;
  // The expected number of batches for each allowed batch size.
  absl::flat_hash_map<int, int> expected_batch_size_count;
  // The expected sum of padding sizes for each allowed batch size.
  absl::flat_hash_map<int, int> expected_batch_size_padding_sum;
  bool enable_batching_task_lazy_cancellation = false;
};

class TestBatchResourceBase : public BatchResourceBase {
 public:
  using BatchResourceBase::BatchResourceBase;

  std::string DebugString() const override { return "TestBatchResourceBase"; }

 protected:
  // Simple function that returns the input tensors as the output tensors.
  void ProcessFuncBatchImpl(
      const BatchResourceBase::BatchTask& last_task,
      absl::Span<const Tensor> inputs, std::vector<Tensor>* combined_outputs,
      std::function<void(const absl::Status&)> done) const override {
    for (const auto& input : inputs) {
      combined_outputs->push_back(input);
    }
    done(absl::OkStatus());
  }
};

class FailBatchResource : public BatchResourceBase {
 public:
  using BatchResourceBase::BatchResourceBase;

  std::string DebugString() const override { return "FailBatchResource"; }

 protected:
  void ProcessFuncBatchImpl(
      const BatchResourceBase::BatchTask& last_task,
      absl::Span<const Tensor> inputs, std::vector<Tensor>* combined_outputs,
      std::function<void(const absl::Status&)> done) const override {
    done(absl::CancelledError("Function was cancelled"));
  }
};

class BatchResourceBaseWithPriorityTest
    : public ::testing::TestWithParam<PriorityTestParams> {
 protected:
  void SetUp() override {
    processed_batch_size_v2_reader_ = std::make_unique<CellReader<int64_t>>(
        "/tensorflow/serving/batching/processed_batch_size_v2");
    padding_size_v2_reader_ = std::make_unique<CellReader<Histogram>>(
        "/tensorflow/serving/batching/padding_size_v2");
    mixed_priority_policy_reader_ = std::make_unique<CellReader<std::string>>(
        "/tensorflow/serving/batching/mixed_priority_batching_policy");
    priority_queue_max_depth_reader_ = std::make_unique<CellReader<int64_t>>(
        "/tensorflow/serving/batching/priority_queue_max_depth");
    // Create device_.
    device_ = DeviceFactory::NewDevice("CPU", SessionOptions{},
                                       "/job:a/replica:0/task:0");
    // Create batch_kernel_node_def.
    NodeDefBuilder batch_function_builder("my_batch_node", "BatchFunction");
    batch_function_builder.Attr("max_batch_size", 16);
    batch_function_builder.Attr("num_batch_threads", 6);
    batch_function_builder.Attr("allowed_batch_sizes", {4, 8, 12, 16});
    batch_function_builder.Attr("batch_timeout_micros", 3000000);
    batch_function_builder.Attr("max_enqueued_batches", 6);
    batch_function_builder.Attr("enable_large_batch_splitting", true);
    batch_function_builder.Attr("Tin", {DataType::DT_INT64});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{
        NodeDefBuilder::NodeOut({"n1", 0, DataType::DT_INT64})});
    batch_function_builder.Attr("Tcaptured", std::vector<DataType>{});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{});
    batch_function_builder.Attr("Tout", {DataType::DT_INT64});
    NameAttrList f;
    f.set_name("func_to_batch");
    batch_function_builder.Attr("f", f);
    NodeDef batch_kernel_node_def;
    CHECK_OK(batch_function_builder.Finalize(&batch_kernel_node_def));

    // Create batch_kernel_.
    absl::Status op_kernel_creation_status;
    batch_kernel_ =
        CreateOpKernel(DEVICE_CPU, device_.get(), device_->GetAllocator({}),
                       batch_kernel_node_def, TF_GRAPH_DEF_VERSION,
                       &op_kernel_creation_status);
    CHECK_OK(op_kernel_creation_status);
    CHECK(batch_kernel_ != nullptr);

    // Create input tensors.
    input_tensor_ = Tensor(DataType::DT_INT64, TensorShape({3, 4}));
    input_tensor_.flat<int64_t>().setZero();
    input_tensor_values_ = {
        TensorValue(&input_tensor_),
    };

    // Fill-in session_metadata_.
    session_metadata_.set_name("my_model_name");

    // Fill-in params_.
    params_.device = device_.get();
    params_.op_kernel = batch_kernel_.get();
    params_.inputs = input_tensor_values_;
    params_.session_metadata = &session_metadata_;

    // Create context_.
    context_ = std::make_unique<OpKernelContext>(&params_);
  }

  std::unique_ptr<CellReader<int64_t>> processed_batch_size_v2_reader_;
  std::unique_ptr<CellReader<Histogram>> padding_size_v2_reader_;
  std::unique_ptr<CellReader<std::string>> mixed_priority_policy_reader_;
  std::unique_ptr<CellReader<int64_t>> priority_queue_max_depth_reader_;
  std::unique_ptr<Device> device_;
  std::unique_ptr<OpKernel> batch_kernel_;
  Tensor input_tensor_;
  std::vector<TensorValue> input_tensor_values_;
  SessionMetadata session_metadata_;
  OpKernelContext::Params params_;
  std::unique_ptr<OpKernelContext> context_;
};

#if defined(PLATFORM_GOOGLE)
TEST(BatchTaskCriticalityTest, CriticalitySuccessfullyPropagated) {
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> batch_tasks;
  // Tasks created with the scoped criticalities must have proper criticalities
  // set.
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCriticalPlus);
    ASSERT_EQ(tsl::criticality::GetCriticality(),
              tsl::criticality::Criticality::kCriticalPlus);
    batch_tasks.push_back(std::make_unique<BatchResourceBase::BatchTask>());
  }
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCritical);
    ASSERT_EQ(tsl::criticality::GetCriticality(),
              tsl::criticality::Criticality::kCritical);
    batch_tasks.push_back(std::make_unique<BatchResourceBase::BatchTask>());
  }
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kSheddablePlus);
    ASSERT_EQ(tsl::criticality::GetCriticality(),
              tsl::criticality::Criticality::kSheddablePlus);
    batch_tasks.push_back(std::make_unique<BatchResourceBase::BatchTask>());
  }
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kSheddable);
    ASSERT_EQ(tsl::criticality::GetCriticality(),
              tsl::criticality::Criticality::kSheddable);
    batch_tasks.push_back(std::make_unique<BatchResourceBase::BatchTask>());
  }
  batch_tasks.push_back(std::make_unique<BatchResourceBase::BatchTask>());
  EXPECT_EQ(batch_tasks[0]->criticality(),
            tsl::criticality::Criticality::kCriticalPlus);
  EXPECT_EQ(batch_tasks[1]->criticality(),
            tsl::criticality::Criticality::kCritical);
  EXPECT_EQ(batch_tasks[2]->criticality(),
            tsl::criticality::Criticality::kSheddablePlus);
  EXPECT_EQ(batch_tasks[3]->criticality(),
            tsl::criticality::Criticality::kSheddable);
  EXPECT_EQ(batch_tasks[4]->criticality(),
            tsl::criticality::Criticality::kCritical);
}

TEST_P(BatchResourceBaseWithPriorityTest, BatchingWithMixedPriorityPolicy) {
  int num_requests = 6;
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = num_requests;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  std::vector<int32_t> allowed_batch_sizes = {4, 8, 12, 16};
  int max_batch_size = 16;
  int64_t batch_timeout = absl::ToInt64Microseconds(absl::Seconds(3));
  // Make the low priority batch timeout longer than the high priority batch
  // so the low priority tasks can be padded to the high priority batch instead
  // of forming a separate batch.
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/num_requests, /*max_batch_size=*/max_batch_size,
          /*batch_timeout_micros=*/batch_timeout,
          /*max_enqueued_batches=*/num_requests, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/
          GetParam().enable_large_batch_splitting,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/max_batch_size,
          /*low_priority_batch_timeout_micros=*/batch_timeout * 3,
          /*low_priority_max_enqueued_batches=*/num_requests,
          /*low_priority_allowed_batch_sizes=*/allowed_batch_sizes,
          /*mixed_priority_batching_policy=*/
          GetParam().mixed_priority_batching_policy,
          /*enable_priority_task_queue=*/false,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/
          GetParam().enable_batching_task_lazy_cancellation,
          /*per_criticality_batch_timeout_micros=*/{});
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new TestBatchResourceBase(true, batcher, queue_options,
                                allowed_batch_sizes));

  std::vector<std::unique_ptr<OpKernelContext>> contexts;
  for (int i = 0; i < num_requests; ++i) {
    contexts.push_back(std::make_unique<OpKernelContext>(&params_));
  }

  absl::BlockingCounter blocking_counter(num_requests);
  for (int i = 0; i < num_requests; ++i) {
    auto create_batch_task_fn = [&]() {
      // The first 3 requests are assigned with the default high priority, while
      // the last 3 requests are set to low priority.
      std::unique_ptr<BatchResourceBase::BatchTask> batch_task;
      if (i >= 3) {
        tsl::criticality::ScopedCriticality scoped_criticality(
            tsl::criticality::Criticality::kSheddable);
        batch_task = std::make_unique<BatchResourceBase::BatchTask>();
      } else {
        batch_task = std::make_unique<BatchResourceBase::BatchTask>();
      }
      return batch_task;
    };
    auto done_callback = [&]() { blocking_counter.DecrementCount(); };
    TF_ASSERT_OK(batch_resource->RegisterInput(
        /*guid=*/i, contexts[i].get(),
        /*batcher_queue_name=*/"batcher_queue_name",
        /*create_batch_task_fn=*/create_batch_task_fn,
        /*done_callback=*/done_callback,
        /*forced_warmup_batch_size=*/0));
  }
  blocking_counter.Wait();

  TF_ASSERT_OK_AND_ASSIGN(absl::string_view policy_str,
                          GetMixedPriorityBatchingPolicyString(
                              GetParam().mixed_priority_batching_policy));
  EXPECT_EQ(mixed_priority_policy_reader_->Read("my_model_name",
                                                "my_batch_node", "true"),
            policy_str);

  for (const auto& [batch_size, expected_count] :
       GetParam().expected_batch_size_count) {
    EXPECT_EQ(processed_batch_size_v2_reader_->Delta(
                  "my_model_name", "my_batch_node", absl::StrCat(batch_size)),
              expected_count);
  }
  for (const auto& [batch_size, expected_padding_sum] :
       GetParam().expected_batch_size_padding_sum) {
    EXPECT_EQ(
        padding_size_v2_reader_
            ->Delta("my_model_name", absl::StrCat(batch_size), "my_batch_node")
            .sum(),
        expected_padding_sum);
  }
}

TEST_F(BatchResourceBaseWithPriorityTest,
       PriorityAwareSchedulerExportsQueueStateMetrics) {
  int num_requests = 6;
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = num_requests;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  std::vector<int32_t> allowed_batch_sizes = {4, 8, 12, 16};
  int max_batch_size = 16;
  int64_t batch_timeout = absl::ToInt64Microseconds(absl::Seconds(3));
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/num_requests, /*max_batch_size=*/max_batch_size,
          /*batch_timeout_micros=*/batch_timeout,
          /*max_enqueued_batches=*/num_requests, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/max_batch_size,
          /*low_priority_batch_timeout_micros=*/batch_timeout * 3,
          /*low_priority_max_enqueued_batches=*/num_requests,
          /*low_priority_allowed_batch_sizes=*/allowed_batch_sizes,
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/true,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new TestBatchResourceBase(true, batcher, queue_options,
                                allowed_batch_sizes));

  std::vector<std::unique_ptr<OpKernelContext>> contexts;
  for (int i = 0; i < num_requests; ++i) {
    contexts.push_back(std::make_unique<OpKernelContext>(&params_));
  }

  absl::BlockingCounter blocking_counter(num_requests);
  for (int i = 0; i < num_requests; ++i) {
    auto create_batch_task_fn =
        []() -> absl::StatusOr<std::unique_ptr<BatchResourceBase::BatchTask>> {
      return std::make_unique<BatchResourceBase::BatchTask>();
    };
    auto done_callback = [&]() { blocking_counter.DecrementCount(); };
    TF_ASSERT_OK(batch_resource->RegisterInput(
        /*guid=*/i, contexts[i].get(),
        /*batcher_queue_name=*/"batcher_queue_name",
        /*create_batch_task_fn=*/create_batch_task_fn,
        /*done_callback=*/done_callback,
        /*forced_warmup_batch_size=*/0));
  }
  blocking_counter.Wait();

  // The priority aware scheduler should have exported the max_queue_depth
  // gauge, which is deterministic (does not depend on batch draining timing).
  // max_queue_depth = max_enqueued_batches * max_execution_batch_size.
  EXPECT_GT(
      priority_queue_max_depth_reader_->Read("my_model_name", "my_batch_node"),
      0);
}

TEST_F(BatchResourceBaseWithPriorityTest,
       PriorityAwareSchedulerPadsSheddableOnlyBatchWithHighAllowedSizes) {
  class BlockFirstBatchResource : public TestBatchResourceBase {
   public:
    BlockFirstBatchResource(std::shared_ptr<BatcherT> batcher,
                            const BatcherT::QueueOptions& queue_options,
                            std::vector<int32_t> allowed_batch_sizes,
                            absl::Notification* first_batch_started,
                            absl::Notification* unblock_first_batch)
        : TestBatchResourceBase(true, std::move(batcher), queue_options,
                                std::move(allowed_batch_sizes)),
          first_batch_started_(first_batch_started),
          unblock_first_batch_(unblock_first_batch) {}

   protected:
    void ProcessFuncBatchImpl(
        const BatchResourceBase::BatchTask& last_task,
        absl::Span<const Tensor> inputs, std::vector<Tensor>* combined_outputs,
        std::function<void(const absl::Status&)> done) const override {
      if (!first_batch_started_->HasBeenNotified()) {
        first_batch_started_->Notify();
        unblock_first_batch_->WaitForNotification();
      }
      TestBatchResourceBase::ProcessFuncBatchImpl(last_task, inputs,
                                                  combined_outputs, done);
    }

   private:
    absl::Notification* first_batch_started_;
    absl::Notification* unblock_first_batch_;
  };

  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = 1;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  // Allowed batch sizes for the high-priority queue include 16, whereas
  // low_priority_allowed_batch_sizes only goes up to 8. PriorityTaskQueue forms
  // a 4-task sheddable batch of total size 12 (each task has size 3), which
  // must pad using allowed_batch_sizes ({4, 8, 16} -> 16), not
  // low_priority_allowed_batch_sizes ({4, 8}).
  std::vector<int32_t> high_allowed = {4, 8, 16};
  std::vector<int32_t> low_allowed = {4, 8};
  int64_t batch_timeout = absl::ToInt64Microseconds(absl::Milliseconds(10));
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/16,
          /*batch_timeout_micros=*/batch_timeout,
          /*max_enqueued_batches=*/6, high_allowed,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/8,
          /*low_priority_batch_timeout_micros=*/batch_timeout,
          /*low_priority_max_enqueued_batches=*/6,
          /*low_priority_allowed_batch_sizes=*/low_allowed,
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/true,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  absl::Notification first_batch_started;
  absl::Notification unblock_first_batch;
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new BlockFirstBatchResource(batcher, queue_options, high_allowed,
                                  &first_batch_started, &unblock_first_batch));

  // Hold the single batch thread with a blocker task so all 4 sheddable tasks
  // are enqueued together before the next batch is formed.
  std::vector<std::unique_ptr<OpKernelContext>> contexts;
  for (int i = 0; i < 5; ++i) {
    contexts.push_back(std::make_unique<OpKernelContext>(&params_));
  }
  absl::BlockingCounter counter(5);
  TF_ASSERT_OK(batch_resource->RegisterInput(
      /*guid=*/0, contexts[0].get(),
      /*batcher_queue_name=*/"sheddable_pad_queue",
      []() { return std::make_unique<BatchResourceBase::BatchTask>(); },
      [&counter]() { counter.DecrementCount(); },
      /*forced_warmup_batch_size=*/0));
  first_batch_started.WaitForNotification();

  for (int i = 1; i < 5; ++i) {
    auto create_batch_task_fn = []() {
      tsl::criticality::ScopedCriticality scoped_criticality(
          tsl::criticality::Criticality::kSheddable);
      return std::make_unique<BatchResourceBase::BatchTask>();
    };
    TF_ASSERT_OK(batch_resource->RegisterInput(
        /*guid=*/i, contexts[i].get(),
        /*batcher_queue_name=*/"sheddable_pad_queue", create_batch_task_fn,
        [&counter]() { counter.DecrementCount(); },
        /*forced_warmup_batch_size=*/0));
  }
  unblock_first_batch.Notify();
  counter.Wait();

  EXPECT_EQ(processed_batch_size_v2_reader_->Delta("my_model_name",
                                                   "my_batch_node", "16"),
            1);
  EXPECT_EQ(
      padding_size_v2_reader_->Delta("my_model_name", "16", "my_batch_node")
          .sum(),
      4);
}

INSTANTIATE_TEST_SUITE_P(
    BatchResourceBaseWithPriorityTests, BatchResourceBaseWithPriorityTest,
    ::testing::ValuesIn<PriorityTestParams>({
        // allowed_batch_sizes = {4, 8, 12, 16}.
        // 6 requests in total and each request has task size 3.
        // 3 requests with high priority and 3 requests with low priority.
        // With priority_isolation policy, the high priority tasks and low
        // priority tasks are batched separately. There are 2 batches. Each one
        // has 3 tasks and total size is 12. Each batch has 3 paddings.
        {
            "priority_isolation",
            /*enable_large_batch_splitting=*/true,
            MixedPriorityBatchingPolicy::kPriorityIsolation,
            /*expected_batch_size_count=*/
            {{4, 0}, {8, 0}, {12, 2}, {16, 0}},
            /*expected_batch_size_padding_sum=*/
            {{4, 0}, {8, 0}, {12, 6}, {16, 0}},
        },
        // With priority_merge policy, high priority tasks and low priority
        // tasks are batched together. The total size of all tasks is 18 which
        // exceeds the max batch size 16. The last low priority task is split
        // into two tasks of size 1 and size 2. There are 2 batches. First batch
        // has 6 tasks and total size is 16. No padding for the first batch. The
        // second batch has 1 task of size 2 and is padded to size 4.
        {
            "priority_merge_enable_splitting",
            /*enable_large_batch_splitting=*/true,
            MixedPriorityBatchingPolicy::kPriorityMerge,
            /*expected_batch_size_count=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
            /*expected_batch_size_padding_sum=*/
            {{4, 2}, {8, 0}, {12, 0}, {16, 0}},
        },
        // With priority_merge policy, high priority tasks and low priority
        // tasks are batched together. Since splitting is disabled, there are 2
        // batches. First batch has 5 tasks, total size is 15 and is padded to
        // size 16. The second batch has 1 low priority task of size 3 and is
        // padded to size 4.
        {
            "priority_merge_disable_splitting",
            /*enable_large_batch_splitting=*/false,
            MixedPriorityBatchingPolicy::kPriorityMerge,
            /*expected_batch_size_count=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
            /*expected_batch_size_padding_sum=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
        },
        // With padding_with_max_batch_size policy, high priority tasks and low
        // priority tasks are batched to the max batch size and there is no
        // splitting for low priority tasks. 3 high priority tasks and 2 low
        // priority tasks are batched together. The first batch has total size
        // of 15 and is padded to size 16. The second batch has 1 low priority
        // task of size 3 and is padded to size 4.
        {
            "padding_with_max_batch_size",
            /*enable_large_batch_splitting=*/true,
            MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
            /*expected_batch_size_count=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
            /*expected_batch_size_padding_sum=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
        },
        // With padding_with_next_allowed_batch_size policy, high priority tasks
        // and low priority tasks are batched to the next allowed batch size. 3
        // high priority tasks and 1 low priority tasks are batched together.
        // The first batch has total size of 12. No padding for batch 1. The
        // second batch has 2 low priority tasks (total size 6) and is padded to
        // size 8.
        {
            "low_priority_padding_with_next_allowed_batch_size",
            /*enable_large_batch_splitting=*/true,
            MixedPriorityBatchingPolicy::
                kLowPriorityPaddingWithNextAllowedBatchSize,
            /*expected_batch_size_count=*/
            {{4, 0}, {8, 1}, {12, 1}, {16, 0}},
            /*expected_batch_size_padding_sum=*/
            {{4, 0}, {8, 2}, {12, 0}, {16, 0}},
        },
        // Same as above but disabled large batch splitting.
        {
            "low_priority_padding_with_next_allowed_batch_size_disable_"
            "splitting",
            /*enable_large_batch_splitting=*/false,
            MixedPriorityBatchingPolicy::
                kLowPriorityPaddingWithNextAllowedBatchSize,
            /*expected_batch_size_count=*/
            {{4, 0}, {8, 1}, {12, 1}, {16, 0}},
            /*expected_batch_size_padding_sum=*/
            {{4, 0}, {8, 2}, {12, 0}, {16, 0}},
        },
        // Same as padding_with_max_batch_size but with lazy cancellation
        // enabled. Verifies that the flag is accepted and does not change
        // batching behavior (since priority-aware scheduler is disabled in
        // this test).
        {
            "padding_with_max_batch_size_lazy_cancellation",
            /*enable_large_batch_splitting=*/true,
            MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
            /*expected_batch_size_count=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
            /*expected_batch_size_padding_sum=*/
            {{4, 1}, {8, 0}, {12, 0}, {16, 1}},
            /*enable_batching_task_lazy_cancellation=*/true,
        },
    }),
    [](const ::testing::TestParamInfo<
        BatchResourceBaseWithPriorityTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(GetBatcherQueueOptionsTest,
     LazyCancellationEnabled_PropagatedToSchedulerOptions) {
  std::vector<int32_t> allowed_batch_sizes = {4, 8};
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/8,
          /*batch_timeout_micros=*/1000,
          /*max_enqueued_batches=*/10, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/8,
          /*low_priority_batch_timeout_micros=*/1000,
          /*low_priority_max_enqueued_batches=*/10,
          /*low_priority_allowed_batch_sizes=*/allowed_batch_sizes,
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/true,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/true,
          /*per_criticality_batch_timeout_micros=*/{});
  EXPECT_TRUE(queue_options.priority_aware_scheduler_options
                  .enable_lazy_cancellation_filtering);
}

TEST(GetBatcherQueueOptionsTest,
     PriorityAwareSchedulerOverridesDisablePaddingToFalse) {
  std::vector<int32_t> allowed_batch_sizes = {4, 8};
  BatchResourceBase::BatcherT::QueueOptions priority_aware_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/8,
          /*batch_timeout_micros=*/1000,
          /*max_enqueued_batches=*/10, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/true, kPadUpPolicy,
          /*low_priority_max_batch_size=*/8,
          /*low_priority_batch_timeout_micros=*/1000,
          /*low_priority_max_enqueued_batches=*/10,
          /*low_priority_allowed_batch_sizes=*/allowed_batch_sizes,
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/true,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  EXPECT_FALSE(priority_aware_options.disable_padding);

  BatchResourceBase::BatcherT::QueueOptions standard_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/8,
          /*batch_timeout_micros=*/1000,
          /*max_enqueued_batches=*/10, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/true, kPadUpPolicy,
          /*low_priority_max_batch_size=*/8,
          /*low_priority_batch_timeout_micros=*/1000,
          /*low_priority_max_enqueued_batches=*/10,
          /*low_priority_allowed_batch_sizes=*/allowed_batch_sizes,
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/false,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  EXPECT_TRUE(standard_options.disable_padding);
}
#endif

// Regression test for b/466418871: When SplitInputTask creates subtasks with
// shared TensorMatrix and IncrementalBarrier, and those subtasks are evicted
// from the priority queue (FinishTask called with UnavailableError before
// outputs are populated), the IncrementalBarrier callback must not crash trying
// to Concat uninitialized tensor data.
class SplitInputTaskTest : public ::testing::Test {
 protected:
  void SetUp() override {
    device_ = DeviceFactory::NewDevice("CPU", SessionOptions{},
                                       "/job:a/replica:0/task:0");
    NodeDefBuilder batch_function_builder("my_batch_node", "BatchFunction");
    batch_function_builder.Attr("max_batch_size", 16);
    batch_function_builder.Attr("num_batch_threads", 1);
    batch_function_builder.Attr("allowed_batch_sizes", {4, 8, 16});
    batch_function_builder.Attr("batch_timeout_micros", 1000000);
    batch_function_builder.Attr("max_enqueued_batches", 10);
    batch_function_builder.Attr("enable_large_batch_splitting", true);
    batch_function_builder.Attr("Tin", {DataType::DT_INT64});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{
        NodeDefBuilder::NodeOut({"n1", 0, DataType::DT_INT64})});
    batch_function_builder.Attr("Tcaptured", std::vector<DataType>{});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{});
    batch_function_builder.Attr("Tout", {DataType::DT_INT64});
    NameAttrList f;
    f.set_name("func_to_batch");
    batch_function_builder.Attr("f", f);
    NodeDef batch_kernel_node_def;
    CHECK_OK(batch_function_builder.Finalize(&batch_kernel_node_def));

    absl::Status op_kernel_creation_status;
    batch_kernel_ =
        CreateOpKernel(DEVICE_CPU, device_.get(), device_->GetAllocator({}),
                       batch_kernel_node_def, TF_GRAPH_DEF_VERSION,
                       &op_kernel_creation_status);
    CHECK_OK(op_kernel_creation_status);

    input_tensor_ = Tensor(DataType::DT_INT64, TensorShape({6, 4}));
    input_tensor_.flat<int64_t>().setZero();
    input_tensor_values_ = {TensorValue(&input_tensor_)};

    params_.device = device_.get();
    params_.op_kernel = batch_kernel_.get();
    params_.inputs = input_tensor_values_;
    context_ = std::make_unique<OpKernelContext>(&params_);
  }

  std::unique_ptr<Device> device_;
  std::unique_ptr<OpKernel> batch_kernel_;
  Tensor input_tensor_;
  std::vector<TensorValue> input_tensor_values_;
  OpKernelContext::Params params_;
  std::unique_ptr<OpKernelContext> context_;
};

TEST_F(SplitInputTaskTest, EvictedSubtasksDoNotCrash) {
  // Set up a BatchTask with a real OpKernelContext, shared output and status.
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(
      Tensor(DataType::DT_INT64, TensorShape({6, 4})));  // size = 6
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  // Capture shared status before SplitInputTask moves the task.
  auto shared_status = task->status;

  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  // Split the task: open_batch_remaining_slot=2, max_batch_size=4.
  // Input size 6 > 2, so it splits into [2, 4] = 2 subtasks.
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> output_tasks;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &output_tasks));
  ASSERT_EQ(output_tasks.size(), 2);

  // Simulate eviction: call FinishTask(UnavailableError) on ALL subtasks
  // without populating their outputs. This is exactly what happens when
  // PriorityTaskQueue::AddTask evicts split subtasks.
  for (auto& subtask : output_tasks) {
    subtask->FinishTask(
        absl::UnavailableError("Task evicted due to priority queue full."));
  }

  // The IncrementalBarrier callback should fire after all subtasks finish.
  // Without the fix (checking status before Concat), this would attempt to
  // Concat uninitialized TensorMatrix entries and set_output on the context.
  // With the fix, it skips Concat entirely and no output is set.
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // Verify the error was propagated.
  EXPECT_EQ(shared_status->status().code(), absl::StatusCode::kUnavailable);

  // Key behavioral assertion: With the fix, the early exit skips Concat and
  // set_output, so no output is set on the context. Without the fix, Concat
  // runs on empty tensors and set_output IS called.
  EXPECT_EQ(context_->mutable_output(0), nullptr);
}

TEST_F(SplitInputTaskTest, ResplitAlreadySplitTask) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(Tensor(DataType::DT_INT64, TensorShape({6, 4})));
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  std::shared_ptr<BatchResourceBase::TensorMatrix> parent_output = task->output;
  std::shared_ptr<ThreadSafeStatus> shared_status = task->status;

  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> first_split;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &first_split));
  ASSERT_EQ(first_split.size(), 2);
  EXPECT_EQ(first_split[0]->size(), 2);
  EXPECT_EQ(first_split[1]->size(), 4);
  EXPECT_TRUE(first_split[0]->is_partial);
  EXPECT_TRUE(first_split[1]->is_partial);

  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> second_split;
  auto subtask1 = std::move(first_split[1]);
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask1, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &second_split));
  ASSERT_EQ(second_split.size(), 2);
  EXPECT_EQ(second_split[0]->size(), 1);
  EXPECT_EQ(second_split[1]->size(), 3);
  EXPECT_TRUE(second_split[0]->is_partial);
  EXPECT_TRUE(second_split[1]->is_partial);

  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> third_split;
  auto subtask2 = std::move(second_split[1]);
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask2, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &third_split));
  ASSERT_EQ(third_split.size(), 2);
  EXPECT_EQ(third_split[0]->size(), 1);
  EXPECT_EQ(third_split[1]->size(), 2);
  EXPECT_TRUE(third_split[0]->is_partial);
  EXPECT_TRUE(third_split[1]->is_partial);

  EXPECT_EQ(parent_output->size(), 2);

  Tensor out0(DataType::DT_INT64, TensorShape({2, 4}));
  out0.flat<int64_t>().setConstant(10);
  (*first_split[0]->output)[first_split[0]->split_index][0] = out0;

  Tensor out_resplit0(DataType::DT_INT64, TensorShape({1, 4}));
  out_resplit0.flat<int64_t>().setConstant(20);
  (*second_split[0]->output)[second_split[0]->split_index][0] = out_resplit0;

  Tensor out_resplit1(DataType::DT_INT64, TensorShape({1, 4}));
  out_resplit1.flat<int64_t>().setConstant(30);
  (*third_split[0]->output)[third_split[0]->split_index][0] = out_resplit1;

  Tensor out_resplit2(DataType::DT_INT64, TensorShape({2, 4}));
  out_resplit2.flat<int64_t>().setConstant(40);
  (*third_split[1]->output)[third_split[1]->split_index][0] = out_resplit2;

  // Finish the subtasks. Note that the resplitted parent subtasks will be
  // finished when its children are finished.
  first_split[0]->FinishTask(absl::OkStatus());

  second_split[0]->FinishTask(absl::OkStatus());

  for (auto& sub : third_split) {
    sub->FinishTask(absl::OkStatus());
  }

  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  EXPECT_TRUE(shared_status->status().ok());

  const Tensor* final_output = context_->mutable_output(0);
  ASSERT_NE(final_output, nullptr);
  EXPECT_EQ(final_output->shape(), TensorShape({6, 4}));

  auto flat = final_output->flat<int64_t>();
  for (int i = 0; i < 2 * 4; ++i) {
    EXPECT_EQ(flat(i), 10);
  }
  for (int i = 2 * 4; i < 3 * 4; ++i) {
    EXPECT_EQ(flat(i), 20);
  }
  for (int i = 3 * 4; i < 4 * 4; ++i) {
    EXPECT_EQ(flat(i), 30);
  }
  for (int i = 4 * 4; i < 6 * 4; ++i) {
    EXPECT_EQ(flat(i), 40);
  }
}

TEST_F(SplitInputTaskTest, SubtasksKeepLatencyPriorityAndAdmissionOrder) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(Tensor(DataType::DT_INT64, TensorShape({6, 4})));
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;
  task->latency_priority_val = 1;
  task->admission_order_val = 7;
  task->set_done_callback([]() {});

  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> split;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &split));
  ASSERT_EQ(split.size(), 2);
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> resplit;
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &split[1], /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &resplit));
  ASSERT_EQ(resplit.size(), 2);

  for (const auto* subtask :
       {split[0].get(), resplit[0].get(), resplit[1].get()}) {
    EXPECT_EQ(subtask->latency_priority(), 1);
    EXPECT_EQ(subtask->admission_order(), 7);
  }

  // Finish the subtasks with an error: they have no output.
  split[0]->FinishTask(absl::UnavailableError("No output"));
  for (auto& subtask : resplit) {
    subtask->FinishTask(absl::UnavailableError("No output"));
  }
}

TEST_F(SplitInputTaskTest, EvictedResplitSubtasksDoNotCrash) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(
      Tensor(DataType::DT_INT64, TensorShape({6, 4})));  // size = 6
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  auto shared_status = task->status;

  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  // First split: [2, 4]
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> first_split;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &first_split));
  ASSERT_EQ(first_split.size(), 2);
  EXPECT_EQ(first_split[0]->size(), 2);
  EXPECT_EQ(first_split[1]->size(), 4);
  EXPECT_TRUE(first_split[0]->is_partial);
  EXPECT_TRUE(first_split[1]->is_partial);

  // Re-split the second subtask (size 4) into [1, 3].
  auto subtask1 = std::move(first_split[1]);
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> second_split;
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask1, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &second_split));
  ASSERT_EQ(second_split.size(), 2);
  EXPECT_EQ(second_split[0]->size(), 1);
  EXPECT_EQ(second_split[1]->size(), 3);
  EXPECT_TRUE(second_split[0]->is_partial);
  EXPECT_TRUE(second_split[1]->is_partial);

  // Third split: re-split second_split[1] (size 3) into [1, 2].
  auto subtask2 = std::move(second_split[1]);
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> third_split;
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask2, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &third_split));
  ASSERT_EQ(third_split.size(), 2);
  EXPECT_EQ(third_split[0]->size(), 1);
  EXPECT_EQ(third_split[1]->size(), 2);
  EXPECT_TRUE(third_split[0]->is_partial);
  EXPECT_TRUE(third_split[1]->is_partial);

  // first_split[0] and second_split[0] finish OK (outputs unpopulated — they
  // will never be concat'd because the error from the third split causes the
  // barrier callbacks to skip concat).
  first_split[0]->FinishTask(absl::OkStatus());
  second_split[0]->FinishTask(absl::OkStatus());

  // Evict all third-split subtasks without populating outputs.
  for (auto& sub : third_split) {
    sub->FinishTask(
        absl::UnavailableError("Task evicted due to priority queue full."));
  }

  // The chained barrier callbacks should fire without crashing:
  //   third_split barrier  → sees error, skips concat, FinishTask(error)
  //   second_split barrier → sees error, skips concat, FinishTask(error)
  //   first_split barrier  → sees error, skips concat, FinishTask(error)
  //   → done notification
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // Verify the error was propagated through all three levels.
  EXPECT_EQ(shared_status->status().code(), absl::StatusCode::kUnavailable);
  EXPECT_EQ(context_->mutable_output(0), nullptr);
}

// When the priority-aware scheduler cannot split a task while forming a batch,
// the request must fail with the split error instead of crashing the scheduler.
TEST_F(SplitInputTaskTest, PriorityAwareSplitFailureFailsRequest) {
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = 1;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  std::vector<int32_t> allowed_batch_sizes = {4};
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/12,
          /*batch_timeout_micros=*/50 * 1000,
          /*max_enqueued_batches=*/3, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/0,
          /*low_priority_batch_timeout_micros=*/0,
          /*low_priority_max_enqueued_batches=*/0,
          /*low_priority_allowed_batch_sizes=*/{},
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/true,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new TestBatchResourceBase(true, batcher, queue_options,
                                allowed_batch_sizes));

  // The request has 9 rows, more than the only allowed batch size (4), so it
  // has to be split when a batch is formed. The split fails because
  // concat_split_util::Split() does not support quantized types.
  Tensor input_tensor(DataType::DT_QINT8, TensorShape({9, 4}));
  std::vector<TensorValue> input_tensor_values = {TensorValue(&input_tensor)};
  OpKernelContext::Params params;
  params.device = device_.get();
  params.op_kernel = batch_kernel_.get();
  params.inputs = input_tensor_values;
  OpKernelContext context(&params);

  absl::Notification done;
  auto create_batch_task_fn =
      []() -> absl::StatusOr<std::unique_ptr<BatchResourceBase::BatchTask>> {
    return std::make_unique<BatchResourceBase::BatchTask>();
  };
  TF_ASSERT_OK(batch_resource->RegisterInput(
      /*guid=*/0, &context,
      /*batcher_queue_name=*/"batcher_queue_name",
      /*create_batch_task_fn=*/create_batch_task_fn,
      /*done_callback=*/[&done]() { done.Notify(); },
      /*forced_warmup_batch_size=*/0));

  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_EQ(context.status().code(), absl::StatusCode::kInternal);
  EXPECT_THAT(context.status().message(),
              ::testing::HasSubstr("Tensor split operation failed"));
}

TEST_F(SplitInputTaskTest, SplitInputTaskFailureLeavesInputTaskIntact) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  // First tensor splits cleanly; second tensor (DT_QINT8) fails Split(),
  // exercising partial-progress rollback across multiple input tensors.
  task->inputs.push_back(Tensor(DataType::DT_INT64, TensorShape({6, 4})));
  task->inputs.push_back(Tensor(DataType::DT_QINT8, TensorShape({6, 4})));
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  auto shared_status = task->status;
  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> output_tasks;
  absl::Status status =
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &output_tasks);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("Tensor split operation failed"));

  ASSERT_NE(task, nullptr);
  EXPECT_EQ(task->inputs.size(), 2);
  EXPECT_TRUE(task->output->empty());
  EXPECT_TRUE(output_tasks.empty());
  EXPECT_FALSE(done.HasBeenNotified());
  TF_EXPECT_OK(shared_status->status());
}

TEST_F(SplitInputTaskTest, EagerSplitFailureReturnsErrorWithoutLeaking) {
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = 1;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  std::vector<int32_t> allowed_batch_sizes = {4};
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/1, /*max_batch_size=*/12,
          /*batch_timeout_micros=*/50 * 1000,
          /*max_enqueued_batches=*/3, allowed_batch_sizes,
          /*enable_large_batch_splitting=*/true,
          /*disable_padding=*/false, kPadUpPolicy,
          /*low_priority_max_batch_size=*/0,
          /*low_priority_batch_timeout_micros=*/0,
          /*low_priority_max_enqueued_batches=*/0,
          /*low_priority_allowed_batch_sizes=*/{},
          /*mixed_priority_batching_policy=*/
          MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize,
          /*enable_priority_task_queue=*/false,
          /*enable_priority_aware_batch_scheduler_resplit=*/false,
          /*enable_batching_task_lazy_cancellation=*/false,
          /*per_criticality_batch_timeout_micros=*/{});
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new TestBatchResourceBase(true, batcher, queue_options,
                                allowed_batch_sizes));

  Tensor input_tensor(DataType::DT_QINT8, TensorShape({9, 4}));
  std::vector<TensorValue> input_tensor_values = {TensorValue(&input_tensor)};
  OpKernelContext::Params params;
  params.device = device_.get();
  params.op_kernel = batch_kernel_.get();
  params.inputs = input_tensor_values;
  OpKernelContext context(&params);

  absl::Notification done;
  auto create_batch_task_fn =
      []() -> absl::StatusOr<std::unique_ptr<BatchResourceBase::BatchTask>> {
    return std::make_unique<BatchResourceBase::BatchTask>();
  };
  absl::Status status = batch_resource->RegisterInput(
      /*guid=*/0, &context,
      /*batcher_queue_name=*/"batcher_queue_name",
      /*create_batch_task_fn=*/create_batch_task_fn,
      /*done_callback=*/[&done]() { done.Notify(); },
      /*forced_warmup_batch_size=*/0);

  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("Tensor split operation failed"));
  EXPECT_FALSE(done.HasBeenNotified());
}

TEST_F(SplitInputTaskTest, EvictedSiblingTaskAllowsResplit) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(Tensor(DataType::DT_INT64, TensorShape({12, 4})));
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  auto shared_status = task->status;

  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  // Split the task: open_batch_remaining_slot=2, max_batch_size=4.
  // Input size 12 > 2, so it splits into [2, 4, 4, 2] = 4 subtasks.
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> first_split;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &first_split));
  ASSERT_EQ(first_split.size(), 4);
  EXPECT_EQ(first_split[0]->size(), 2);
  EXPECT_EQ(first_split[1]->size(), 4);
  EXPECT_EQ(first_split[2]->size(), 4);
  EXPECT_EQ(first_split[3]->size(), 2);
  EXPECT_TRUE(first_split[0]->is_partial);
  EXPECT_TRUE(first_split[1]->is_partial);
  EXPECT_TRUE(first_split[2]->is_partial);
  EXPECT_TRUE(first_split[3]->is_partial);

  // Finish the first subtask OK.
  first_split[0]->FinishTask(absl::OkStatus());

  // Evict the fourth subtask.
  first_split[3]->FinishTask(
      absl::UnavailableError("Task evicted due to priority queue full."));

  // Verify that the shared status is now an error.
  EXPECT_FALSE(shared_status->status().ok());
  EXPECT_EQ(shared_status->status().code(), absl::StatusCode::kUnavailable);

  // Re-split the second subtask (size 4) into [1, 3].
  auto subtask1 = std::move(first_split[1]);
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> second_split;
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask1, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &second_split));
  ASSERT_EQ(second_split.size(), 2);
  EXPECT_EQ(second_split[0]->size(), 1);
  EXPECT_EQ(second_split[1]->size(), 3);
  EXPECT_TRUE(second_split[0]->is_partial);
  EXPECT_TRUE(second_split[1]->is_partial);

  // Verify that the shared status is still an error.
  EXPECT_FALSE(shared_status->status().ok());
  EXPECT_EQ(shared_status->status().code(), absl::StatusCode::kUnavailable);

  first_split[2]->FinishTask(absl::OkStatus());
  // Finish the new subtasks.
  for (auto& sub : second_split) {
    sub->FinishTask(absl::OkStatus());
  }

  // The done callback should fire.
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  // Verify that the error was preserved.
  EXPECT_EQ(shared_status->status().code(), absl::StatusCode::kUnavailable);
}

#if defined(PLATFORM_GOOGLE)
TEST_F(SplitInputTaskTest, SplitTasksKeepCriticalityOfOriginalRequest) {
  // Create a task under kSheddablePlus criticality.
  std::unique_ptr<BatchResourceBase::BatchTask> task;
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kSheddablePlus);
    task = std::make_unique<BatchResourceBase::BatchTask>();
  }
  ASSERT_EQ(task->criticality(), tsl::criticality::Criticality::kSheddablePlus);

  task->inputs.push_back(Tensor(DataType::DT_INT64, TensorShape({6, 4})));
  task->context = context_.get();
  task->output = std::make_shared<BatchResourceBase::TensorMatrix>();
  task->status = std::make_shared<ThreadSafeStatus>();
  task->guid = 0;
  task->start_time = 0;

  absl::Notification done;
  task->set_done_callback([&done]() { done.Notify(); });

  // Split the task outside the ScopedCriticality scope. The calling thread's
  // criticality is the default (kCritical), but the split tasks should
  // inherit the original task's criticality (kSheddablePlus).
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> output_tasks;
  TF_ASSERT_OK(
      BatchResourceBase::SplitInputTask(&task, /*open_batch_remaining_slot=*/2,
                                        /*max_batch_size=*/4, &output_tasks));
  ASSERT_EQ(output_tasks.size(), 2);
  EXPECT_EQ(output_tasks[0]->size(), 2);
  EXPECT_EQ(output_tasks[1]->size(), 4);

  // Verify all subtasks inherited the original criticality.
  for (const auto& subtask : output_tasks) {
    EXPECT_EQ(subtask->criticality(),
              tsl::criticality::Criticality::kSheddablePlus);
  }

  // Re-split the second subtask and verify criticality is preserved through
  // multiple levels of splitting.
  auto subtask1 = std::move(output_tasks[1]);
  std::vector<std::unique_ptr<BatchResourceBase::BatchTask>> second_split;
  TF_ASSERT_OK(BatchResourceBase::SplitInputTask(
      &subtask1, /*open_batch_remaining_slot=*/1,
      /*max_batch_size=*/4, &second_split));
  ASSERT_EQ(second_split.size(), 2);
  EXPECT_EQ(second_split[0]->size(), 1);
  EXPECT_EQ(second_split[1]->size(), 3);

  // Verify criticality is preserved through re-splitting.
  for (const auto& subtask : second_split) {
    EXPECT_EQ(subtask->criticality(),
              tsl::criticality::Criticality::kSheddablePlus);
  }

  // Clean up: finish all subtasks to avoid leaking the IncrementalBarrier.
  output_tasks[0]->FinishTask(absl::OkStatus());
  for (auto& sub : second_split) {
    sub->FinishTask(absl::OkStatus());
  }
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(5)));
}
#endif

class TestTpuCostMeasurement : public CostMeasurement {
 public:
  using CostMeasurement::CostMeasurement;

  absl::Duration GetTotalCost() override { return absl::Milliseconds(100); }
  absl::string_view GetCostType() const override { return "test_tpu"; }
};
REGISTER_COST_MEASUREMENT("test_tpu", TestTpuCostMeasurement);

class TestGcuCostMeasurement : public CostMeasurement {
 public:
  using CostMeasurement::CostMeasurement;

  absl::Duration GetTotalCost() override { return absl::Milliseconds(200); }
  absl::string_view GetCostType() const override { return "test_gcu"; }
};
REGISTER_COST_MEASUREMENT("test_gcu", TestGcuCostMeasurement);

std::unique_ptr<BatchResourceBase::BatchTask> MakeBatchTask(
    const int64_t task_size, RequestCost* request_cost,
    absl::Time start_time = absl::UnixEpoch()) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->inputs.push_back(Tensor(DT_DOUBLE, TensorShape({task_size, 1})));
  task->request_cost = request_cost;
  task->start_time = absl::ToUnixNanos(start_time);
  return task;
}

TEST(SplitBatchCostsAndRecordMetricsTest, SkipOnNoCostMeasurement) {
  BatchResourceBase::BatchT batch;
  RequestCost cost;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost));
  batch.Close();

  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/16,
      batch);
  EXPECT_TRUE(batch.task(0).request_cost->GetCosts().empty());
  EXPECT_THAT(batch.task(0).request_cost->GetBatchMetrics(),
              ::testing::ElementsAre(::testing::FieldsAre(
                  /*processed_size=*/16, /*input_size=*/1, /*padding_size=*/15,
                  ::testing::IsEmpty())));
}

TEST(SplitBatchCostsAndRecordMetricsTest, SkipOnZeroCost) {
  BatchResourceBase::BatchT batch;
  RequestCost cost;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost));
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("no_op", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/16,
      batch);
  EXPECT_TRUE(batch.task(0).request_cost->GetCosts().empty());
  EXPECT_THAT(batch.task(0).request_cost->GetBatchMetrics(),
              ::testing::ElementsAre(::testing::FieldsAre(
                  /*processed_size=*/16, /*input_size=*/1, /*padding_size=*/15,
                  ::testing::IsEmpty())));
}

TEST(SplitBatchCostsAndRecordMetricsTest, SkipOnZeroBatchSize) {
  BatchResourceBase::BatchT batch;
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_tpu", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/0,
      batch);
}

TEST(SplitBatchCostsAndRecordMetricsTest, SkipOnNoRequestCost) {
  BatchResourceBase::BatchT batch;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, nullptr));
  batch.AddTask(MakeBatchTask(/*task_size=*/9, nullptr));
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_tpu", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/16,
      batch);

  EXPECT_EQ(batch.task(0).request_cost, nullptr);
  EXPECT_EQ(batch.task(1).request_cost, nullptr);
}

TEST(SplitBatchCostsAndRecordMetricsTest, SplitSingleCostType) {
  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1));
  batch.AddTask(MakeBatchTask(/*task_size=*/9, &cost2));
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_tpu", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/20,
      batch);

  EXPECT_THAT(
      batch.task(0).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(10)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(5))));
  EXPECT_THAT(
      batch.task(0).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/1, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100))))));
  EXPECT_THAT(
      batch.task(1).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(90)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(45))));
  EXPECT_THAT(
      batch.task(1).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/9, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100))))));
}

TEST(SplitBatchCostsAndRecordMetricsTest, SplitMultiCostTypes) {
  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1));
  batch.AddTask(MakeBatchTask(/*task_size=*/9, &cost2));
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_tpu", context));
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_gcu", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/20,
      batch);

  EXPECT_THAT(
      batch.task(0).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(10)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(5)),
                           Pair("test_gcu_with_smear", absl::Milliseconds(20)),
                           Pair("test_gcu_no_smear", absl::Milliseconds(10))));
  EXPECT_THAT(
      batch.task(0).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/1, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100)),
                               Pair("test_gcu", absl::Milliseconds(200))))));

  EXPECT_THAT(
      batch.task(1).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(90)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(45)),
                           Pair("test_gcu_with_smear", absl::Milliseconds(180)),
                           Pair("test_gcu_no_smear", absl::Milliseconds(90))));
  EXPECT_THAT(
      batch.task(1).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/9, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100)),
                               Pair("test_gcu", absl::Milliseconds(200))))));
}

TEST(SplitBatchCostsAndRecordMetricsTest, SplitOnlyNonZeroCostTypes) {
  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1));
  batch.AddTask(MakeBatchTask(/*task_size=*/9, &cost2));
  batch.Close();

  CostMeasurement::Context context{/*is_per_query=*/false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("no_op", context));
  batch_cost_measurements.push_back(
      CostMeasurementRegistry::CreateByNameOrNull("test_tpu", context));
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      "model_name", "op_name", batch_cost_measurements, /*processed_size=*/20,
      batch);

  EXPECT_THAT(
      batch.task(0).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(10)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(5))));
  EXPECT_THAT(
      batch.task(0).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/1, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100))))));

  EXPECT_THAT(
      batch.task(1).request_cost->GetCosts(),
      UnorderedElementsAre(Pair("test_tpu_with_smear", absl::Milliseconds(90)),
                           Pair("test_tpu_no_smear", absl::Milliseconds(45))));
  EXPECT_THAT(
      batch.task(1).request_cost->GetBatchMetrics(),
      ::testing::ElementsAre(::testing::FieldsAre(
          /*processed_size=*/20, /*input_size=*/9, /*padding_size=*/10,
          UnorderedElementsAre(Pair("test_tpu", absl::Milliseconds(100))))));
}

TEST(SplitBatchCostsAndRecordMetricsTest, UpdatesGlobalBatchStats) {
  // Create batch_cost_measurements with one TPU cost.
  class FakeTpuCostMeasurement : public CostMeasurement {
   public:
    using CostMeasurement::CostMeasurement;
    absl::Duration GetTotalCost() override { return absl::Hours(555); }
    absl::string_view GetCostType() const override { return kTpuCostName; }
  };
  CostMeasurement::Context context{/* is_per_query= */ false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      std::make_unique<FakeTpuCostMeasurement>(context));

  // Create a non-empty batch.
  BatchResourceBase::BatchT batch;
  batch.AddTask(MakeBatchTask(/* task_size= */ 1, nullptr));
  batch.Close();

  // Pick a model name that no other test would pick. This is so that we are
  // sure that the CPU cost for this model name has either never been reported
  // before or, if this test is executed multiple times, has been reported by
  // this only.
  const char kModelName[] = "test_updates_global_batch_stats";

  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      /* model_name= */ kModelName, /* op_name= */ "op_name",
      batch_cost_measurements, /* processed_size= */ 17, batch);

  EXPECT_EQ(GlobalBatchStatsRegistry()
                .model(/* model_name= */ kModelName, /* op_name= */ "op_name")
                .batch_size(17)
                .tpu_cost()
                .mean(),
            absl::Hours(555));
}

TEST(SplitBatchCostsAndRecordMetricsTest, GlobalBatchStatsProcessedSize) {
  // Create batch_cost_measurements with one TPU cost.
  class FakeTpuCostMeasurement : public CostMeasurement {
   public:
    using CostMeasurement::CostMeasurement;
    absl::Duration GetTotalCost() override { return absl::Hours(555); }
    absl::string_view GetCostType() const override { return kTpuCostName; }
  };
  CostMeasurement::Context context{/* is_per_query= */ false};
  std::vector<std::unique_ptr<CostMeasurement>> batch_cost_measurements;
  batch_cost_measurements.push_back(
      std::make_unique<FakeTpuCostMeasurement>(context));

  // Create a non-empty batch.
  BatchResourceBase::BatchT batch;
  batch.AddTask(MakeBatchTask(/* task_size= */ 1, nullptr));
  batch.Close();

  // Pick a model name that no other test would pick. This is so that we are
  // sure that the CPU cost for this model name has either never been reported
  // before or, if this test is executed multiple times, has been reported by
  // this only.
  const char kModelName[] = "test_global_batch_stats_processed_size";

  // Get the original cumulative processed size.
  int original_cumulative_processed_size =
      GlobalBatchStatsRegistry()
          .model(/* model_name= */ kModelName, /* op_name= */ "op_name")
          .cumulative_processed_size();

  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      /* model_name= */ kModelName, /* op_name= */ "op_name",
      batch_cost_measurements, /* processed_size= */ 17, batch);

  // Expect the cumulative processed size to be updated correctly. Note
  // that even though the batch size is 17, there is only one non-padding task,
  // so the cumulative processed size should be
  // original_cumulative_processed_size + 1.
  EXPECT_EQ(GlobalBatchStatsRegistry()
                .model(/* model_name= */ kModelName, /* op_name= */ "op_name")
                .cumulative_processed_size(),
            original_cumulative_processed_size + 1);

  // Add a second processed batch with three non-padding tasks and a different
  // total batch size.
  BatchResourceBase::BatchT batch2;
  batch2.AddTask(MakeBatchTask(/* task_size= */ 1, nullptr));
  batch2.AddTask(MakeBatchTask(/* task_size= */ 1, nullptr));
  batch2.AddTask(MakeBatchTask(/* task_size= */ 1, nullptr));
  batch2.Close();
  BatchResourceBase::SplitBatchCostsAndRecordMetrics(
      /* model_name= */ kModelName, /* op_name= */ "op_name",
      batch_cost_measurements, /* processed_size= */ 8, batch2);

  // Expect the cumulative processed size to be updated correctly.
  EXPECT_EQ(GlobalBatchStatsRegistry()
                .model(/* model_name= */ kModelName, /* op_name= */ "op_name")
                .cumulative_processed_size(),
            original_cumulative_processed_size + 4);
}

TEST(RecordBatchDelayMetricsTest,
     TwoRequestsWithNoQueueingDelayAndSchedulingAtBatchTimeout) {
  const absl::Duration batch_timeout = absl::Seconds(1);
  const absl::Duration task2_delay = batch_timeout / 4;
  const absl::Time task1_start_time = absl::Now();
  const absl::Time task2_start_time = task1_start_time + task2_delay;
  const absl::Time batch_schedule_time = task1_start_time + batch_timeout;

  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1, task1_start_time));
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost2, task2_start_time));
  batch.Close();

  BatchResourceBase::RecordBatchDelayMetrics(
      batch, "model_name", "op_name", /*processed_size=*/20,
      batch_schedule_time, batch_timeout);

  EXPECT_THAT(
      batch.task(0).request_cost->GetMetrics(),
      UnorderedElementsAre(Pair("batching_delay_msecs",
                                absl::ToDoubleMilliseconds(batch_timeout)),
                           Pair("batch_queueing_delay_msecs", 0)));
  EXPECT_THAT(batch.task(1).request_cost->GetMetrics(),
              UnorderedElementsAre(
                  Pair("batching_delay_msecs",
                       absl::ToDoubleMilliseconds(batch_timeout - task2_delay)),
                  Pair("batch_queueing_delay_msecs", 0)));
}

TEST(RecordBatchDelayMetricsTest,
     TwoRequestsWithNoQueueingDelayAndSchedulingAfterSecondRequest) {
  const absl::Duration batch_timeout = absl::Seconds(1);
  const absl::Duration task2_delay = batch_timeout / 4;
  const absl::Duration scheduling_delay = batch_timeout / 10;
  const absl::Time task1_start_time = absl::Now();
  const absl::Time task2_start_time = task1_start_time + task2_delay;
  const absl::Time batch_schedule_time =
      task1_start_time + task2_delay + scheduling_delay;

  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1, task1_start_time));
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost2, task2_start_time));
  batch.Close();

  BatchResourceBase::RecordBatchDelayMetrics(
      batch, "model_name", "op_name", /*processed_size=*/20,
      batch_schedule_time, batch_timeout);

  EXPECT_THAT(
      batch.task(0).request_cost->GetMetrics(),
      UnorderedElementsAre(
          Pair("batching_delay_msecs",
               absl::ToDoubleMilliseconds(task2_delay + scheduling_delay)),
          Pair("batch_queueing_delay_msecs", 0)));
  EXPECT_THAT(
      batch.task(1).request_cost->GetMetrics(),
      UnorderedElementsAre(Pair("batching_delay_msecs",
                                absl::ToDoubleMilliseconds(scheduling_delay)),
                           Pair("batch_queueing_delay_msecs", 0)));
}

TEST(RecordBatchDelayMetricsTest, TwoRequestWithQueueingDelay) {
  const absl::Duration batch_timeout = absl::Seconds(1);
  const absl::Duration task2_delay = batch_timeout / 4;
  const absl::Duration queueing_delay = 5 * batch_timeout;
  const absl::Time task1_start_time = absl::Now();
  const absl::Time task2_start_time = task1_start_time + task2_delay;
  const absl::Time batch_schedule_time =
      task1_start_time + batch_timeout + queueing_delay;

  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1, task1_start_time));
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost2, task2_start_time));
  batch.Close();

  BatchResourceBase::RecordBatchDelayMetrics(
      batch, "model_name", "op_name", /*processed_size=*/20,
      batch_schedule_time, batch_timeout);

  EXPECT_THAT(
      batch.task(0).request_cost->GetMetrics(),
      UnorderedElementsAre(Pair("batching_delay_msecs",
                                absl::ToDoubleMilliseconds(batch_timeout)),
                           Pair("batch_queueing_delay_msecs",
                                absl::ToDoubleMilliseconds(queueing_delay))));
  EXPECT_THAT(batch.task(1).request_cost->GetMetrics(),
              UnorderedElementsAre(
                  Pair("batching_delay_msecs",
                       absl::ToDoubleMilliseconds(batch_timeout - task2_delay)),
                  Pair("batch_queueing_delay_msecs",
                       absl::ToDoubleMilliseconds(queueing_delay))));
}

TEST(RecordBatchDelayMetricsTest,
     TwoRequestsWithQueueingDelayAndSecondArrivingAfterBatchTimeout) {
  const absl::Duration batch_timeout = absl::Seconds(1);
  const absl::Duration task2_delay = 3 * batch_timeout;
  const absl::Duration queueing_delay = 5 * batch_timeout;
  const absl::Time task1_start_time = absl::Now();
  const absl::Time task2_start_time = task1_start_time + task2_delay;
  const absl::Time batch_schedule_time =
      task1_start_time + task2_delay + queueing_delay;

  BatchResourceBase::BatchT batch;
  RequestCost cost1, cost2;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost1, task1_start_time));
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost2, task2_start_time));
  batch.Close();

  BatchResourceBase::RecordBatchDelayMetrics(
      batch, "model_name", "op_name", /*processed_size=*/20,
      batch_schedule_time, batch_timeout);

  EXPECT_THAT(batch.task(0).request_cost->GetMetrics(),
              UnorderedElementsAre(
                  Pair("batching_delay_msecs",
                       absl::ToDoubleMilliseconds(batch_timeout)),
                  Pair("batch_queueing_delay_msecs",
                       absl::ToDoubleMilliseconds(task2_delay - batch_timeout +
                                                  queueing_delay))));
  EXPECT_THAT(
      batch.task(1).request_cost->GetMetrics(),
      UnorderedElementsAre(Pair("batching_delay_msecs", 0),
                           Pair("batch_queueing_delay_msecs",
                                absl::ToDoubleMilliseconds(queueing_delay))));
}

TEST(RecordBatchDelayMetricsTest, StreamzBatchAndQueueingDelayUsV2) {
  auto batch_delay_v2_reader = std::make_unique<CellReader<Histogram>>(
      "/tensorflow/serving/batching/batch_delay_us_v2");
  auto queueing_delay_v2_reader = std::make_unique<CellReader<Histogram>>(
      "/tensorflow/serving/batching/queueing_delay_us_v2");

  const absl::Duration batch_timeout = absl::Seconds(1);
  const absl::Duration queueing_delay = absl::Seconds(5);
  const absl::Time task_start_time = absl::Now();
  const absl::Time batch_schedule_time =
      task_start_time + batch_timeout + queueing_delay;
  const int64_t processed_size = 20;

  BatchResourceBase::BatchT batch;
  RequestCost cost;
  batch.AddTask(MakeBatchTask(/*task_size=*/1, &cost, task_start_time));
  batch.Close();

  BatchResourceBase::RecordBatchDelayMetrics(
      batch, "model_name", "op_name", processed_size, batch_schedule_time,
      batch_timeout);

  const std::string criticality_str = absl::StrCat(batch.task(0).criticality());
  EXPECT_GT(batch_delay_v2_reader
                ->Delta("model_name", "op_name", std::to_string(processed_size),
                        criticality_str)
                .num(),
            0);
  EXPECT_GT(queueing_delay_v2_reader
                ->Delta("model_name", "op_name", std::to_string(processed_size),
                        criticality_str)
                .num(),
            0);
}

class BatchResourceBaseTest : public ::testing::Test {
 protected:
  // Like BatchResourceBase but overrides abstract methods, one of which
  // notifies the exposed process_func_batch_called() notification.
  class MyBatchResource : public BatchResourceBase {
   public:
    using BatchResourceBase::BatchResourceBase;

    std::string DebugString() const override { return ""; }

    void ProcessFuncBatchImpl(
        const BatchResourceBase::BatchTask& /* last_task */,
        absl::Span<const Tensor> /* inputs */,
        std::vector<Tensor>* /* combined_outputs */,
        std::function<void(const absl::Status&)> /* done */) const override {
      process_func_batch_called_.Notify();
    }

    absl::Notification& process_func_batch_called() {
      return process_func_batch_called_;
    }

   private:
    mutable absl::Notification process_func_batch_called_;
  };

  // Base-from-member so `process_fn` outlives `~BatchResourceBase()`, which
  // waits for in-flight `ProcessFuncBatchImpl` calls when closing its queues.
  struct ProcessFnHolder {
    using ProcessFn = std::function<void(
        const BatchResourceBase::BatchTask&, absl::Span<const Tensor>,
        std::vector<Tensor>*, std::function<void(const absl::Status&)>)>;
    ProcessFn process_fn;
  };

  class CallbackBatchResource : private ProcessFnHolder,
                                public BatchResourceBase {
   public:
    using ProcessFn = ProcessFnHolder::ProcessFn;
    CallbackBatchResource(std::shared_ptr<BatcherT> batcher,
                          const BatcherT::QueueOptions& queue_options,
                          std::vector<int32_t> allowed_batch_sizes,
                          ProcessFn fn)
        : ProcessFnHolder{std::move(fn)},
          BatchResourceBase(/*has_process_batch_function=*/true,
                            std::move(batcher), queue_options,
                            std::move(allowed_batch_sizes)) {}
    std::string DebugString() const override { return "CallbackBatchResource"; }

   private:
    void ProcessFuncBatchImpl(
        const BatchTask& last_task, absl::Span<const Tensor> inputs,
        std::vector<Tensor>* combined_outputs,
        std::function<void(const absl::Status&)> done) const override {
      process_fn(last_task, inputs, combined_outputs, std::move(done));
    }
  };

  using BatcherT = BatchResourceBase::BatcherT;
  using BatchTask = BatchResourceBase::BatchTask;
  struct WarmupModel {
    SessionMetadata metadata;
    WarmupStateRegistry::Handle handle;
  };

  static absl::StatusOr<std::unique_ptr<BatchTask>> CreateDefaultTask() {
    return std::make_unique<BatchTask>();
  }
  static bool WaitFor(absl::Notification& n) {
    return n.WaitForNotificationWithTimeout(absl::Seconds(10));
  }
  static auto NotifyOnExit(absl::Notification* n) {
    return absl::MakeCleanup([n] {
      if (!n->HasBeenNotified()) n->Notify();
    });
  }
  static BatcherT::QueueOptions WarmupQueueOpts(
      int max_batch_size, std::vector<int32_t> allowed = {}, bool split = false,
      int threads = 1) {
    return BatchResourceBase::GetBatcherQueueOptions(
        threads, max_batch_size, /*batch_timeout_micros=*/100 * 1000 * 1000,
        /*max_enqueued_batches=*/1, allowed, split, /*disable_padding=*/false);
  }
  static absl::StatusOr<WarmupModel> RegisterWarmupModel(absl::string_view name,
                                                         bool warmup_all) {
    WarmupModel model;
    model.metadata.set_name(name);
    model.metadata.set_version(1);
    auto data = std::make_unique<WarmupStateRegistry::PerModelData>();
    data->warmup_all_batch_sizes = warmup_all;
    auto handle = GetGlobalWarmupStateRegistry().Register(
        WarmupStateRegistry::Key(model.metadata.name(), 1), std::move(data));
    if (!handle.ok()) return handle.status();
    model.handle = std::move(*handle);
    return model;
  }
  static absl::StatusOr<tsl::core::RefCountPtr<CallbackBatchResource>>
  MakeWarmupResource(int threads, const BatcherT::QueueOptions& opts,
                     std::vector<int32_t> allowed,
                     CallbackBatchResource::ProcessFn fn,
                     const SessionMetadata* metadata = nullptr) {
    std::shared_ptr<BatcherT> batcher;
    if (auto s = BatcherT::Create(
            {.num_batch_threads = threads, .num_warmup_batch_threads = 0},
            &batcher);
        !s.ok()) {
      return s;
    }
    tsl::core::RefCountPtr<CallbackBatchResource> res(new CallbackBatchResource(
        std::move(batcher), opts, std::move(allowed), std::move(fn)));
    if (metadata != nullptr) res->set_session_metadata(*metadata);
    return res;
  }

  BatchResourceBaseTest() {
    // The whole point of this test fixture is to create a usable batch function
    // context, context_.

    // Create device_.
    device_ = DeviceFactory::NewDevice("CPU", SessionOptions{},
                                       "/job:a/replica:0/task:0");

    // Create batch_kernel_node_def.
    NodeDefBuilder batch_function_builder("my_batch_node", "BatchFunction");
    batch_function_builder.Attr("max_batch_size", 128);
    batch_function_builder.Attr("num_batch_threads", 8);
    batch_function_builder.Attr("allowed_batch_sizes", {2, 4, 8});
    batch_function_builder.Attr("batch_timeout_micros", 100);
    batch_function_builder.Attr("max_enqueued_batches", 100);
    batch_function_builder.Attr("enable_large_batch_splitting", true);
    std::vector<DataType> input_dtypes = {DataType::DT_INT64,
                                          DataType::DT_INT64};
    std::vector<NodeDefBuilder::NodeOut> inputs;
    inputs.push_back(NodeDefBuilder::NodeOut({"n1", 0, DataType::DT_INT64}));
    inputs.push_back(NodeDefBuilder::NodeOut({"n2", 1, DataType::DT_INT64}));
    batch_function_builder.Attr("Tin", input_dtypes);
    batch_function_builder.Input(inputs);
    batch_function_builder.Attr("Tcaptured", {DataType::DT_INT64});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{
        NodeDefBuilder::NodeOut({"n3", 1, DataType::DT_INT64})});
    batch_function_builder.Attr("Tout", {DataType::DT_INT64});
    NameAttrList f;
    f.set_name("func_to_batch");
    batch_function_builder.Attr("f", f);
    NodeDef batch_kernel_node_def;
    TF_CHECK_OK(batch_function_builder.Finalize(&batch_kernel_node_def));

    // Create batch_kernel_.
    absl::Status op_kernel_creation_status;
    batch_kernel_ =
        CreateOpKernel(DEVICE_CPU, device_.get(), device_->GetAllocator({}),
                       batch_kernel_node_def, TF_GRAPH_DEF_VERSION,
                       &op_kernel_creation_status);
    TF_CHECK_OK(op_kernel_creation_status);
    CHECK(batch_kernel_ != nullptr);

    // Create input tensors.
    input_tensor_ = Tensor(DataType::DT_INT64, TensorShape({5, 2, 1}));
    input_tensor_values_ = {
        TensorValue(&input_tensor_),
        TensorValue(&input_tensor_),
        TensorValue(&input_tensor_),
    };

    // Fill-in session_metadata_.
    session_metadata_.set_name("my_model_name");

    // Fill-in params_.
    params_.device = device_.get();
    params_.op_kernel = batch_kernel_.get();
    params_.inputs = input_tensor_values_;
    params_.session_metadata = &session_metadata_;

    // Create context_.
    context_ = std::make_unique<OpKernelContext>(&params_);
  }

  std::unique_ptr<Device> device_;

  std::unique_ptr<OpKernel> batch_kernel_;

  Tensor input_tensor_;
  std::vector<TensorValue> input_tensor_values_;

  SessionMetadata session_metadata_;

  OpKernelContext::Params params_;

  std::unique_ptr<OpKernelContext> context_;
};

TEST_F(BatchResourceBaseTest, PassesCorrectModelBatchStatsToSbs) {
  using BatchTask = BatchResourceBase::BatchTask;
  using SharedBatchScheduler = SharedBatchScheduler<BatchTask>;

  // Like SharedBatchScheduler but exposes the last QueueOptions passed to
  // AddQueue as queue_options().
  class MySharedBatchScheduler : public SharedBatchScheduler {
   public:
    MySharedBatchScheduler()
        : SharedBatchScheduler::SharedBatchScheduler({.num_batch_threads = 1}) {
    }

    absl::Status AddQueue(
        const QueueOptions& options,
        ProcessBatchCallback process_batch_callback,
        std::unique_ptr<BatchScheduler<BatchTask>>* queue) override {
      queue_options_ = options;
      return SharedBatchScheduler::AddQueue(options, process_batch_callback,
                                            queue);
    }

    const QueueOptions& queue_options() const { return queue_options_; }

   private:
    QueueOptions queue_options_;
  };

  auto batcher = std::make_shared<MySharedBatchScheduler>();

  MyBatchResource* my_batch_resource = new MyBatchResource(
      /* has_process_batch_function */ true,
      /* batcher= */ batcher,
      /* batcher_queue_options */ {},
      /* allowed_batch_sizes */ {});

  TF_CHECK_OK(my_batch_resource->RegisterInput(
      /* guid= */
      0,
      /* context= */ context_.get(),
      /* batcher_queue_name= */ "batcher_queue_name",
      /* create_batch_task_fn= */
      []() -> absl::StatusOr<std::unique_ptr<BatchResourceBase::BatchTask>> {
        return std::make_unique<BatchResourceBase::BatchTask>();
      },
      /* done_callback= */ [] {}, /* forced_warmup_batch_size= */ 0));

  EXPECT_EQ(batcher->queue_options().model_batch_stats,
            &GlobalBatchStatsRegistry().model(/* model_name= */ "my_model_name",
                                              /* op_name= */ "my_batch_node"));

  // Wait for the batch timeout to expire and the scheduler to dump the only
  // scheduled task back to the batch resource. If we don't do this, the
  // scheduler will do this itself on destruction, when the resource has already
  // been destroyed.
  my_batch_resource->process_func_batch_called().WaitForNotificationWithTimeout(
      absl::Seconds(1));

  // This is how we have to destroy the BatchResource.
  my_batch_resource->Unref();
}

TEST_F(BatchResourceBaseTest, RegisterInputDoesNotBlockDuringWarmup) {
  TF_ASSERT_OK_AND_ASSIGN(auto model,
                          RegisterWarmupModel("brb_nonblocking_warmup", false));
  absl::Notification first_started, release_first, all_done;
  absl::Mutex mu;
  std::vector<int64_t> observed_sizes;
  OpKernelContext ctx1(&params_), ctx2(&params_), ctx3(&params_);
  std::atomic<int> remaining{3};
  auto fn = [&](const auto&, auto in, auto* out, auto done) {
    bool first = false;
    {
      absl::MutexLock lock(mu);
      first = observed_sizes.empty();
      observed_sizes.push_back(in[0].dim_size(0));
    }
    if (first) {
      first_started.Notify();
      release_first.WaitForNotification();
    }
    out->push_back(in[0]);
    done(absl::OkStatus());
  };
  TF_ASSERT_OK_AND_ASSIGN(
      auto res,
      MakeWarmupResource(1, WarmupQueueOpts(100), {}, fn, &model.metadata));
  auto notify_first = NotifyOnExit(&release_first);
  auto on_done = [&] {
    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      all_done.Notify();
    }
  };
  auto reg = [&](int id, OpKernelContext* c) {
    return res->RegisterInput(id, c, "q", CreateDefaultTask, on_done);
  };
  TF_ASSERT_OK(reg(1, &ctx1));
  ASSERT_TRUE(WaitFor(first_started));
  // Both subsequent calls return immediately while the first batch is paused.
  TF_ASSERT_OK(reg(2, &ctx2));
  TF_ASSERT_OK(reg(3, &ctx3));
  release_first.Notify();
  ASSERT_TRUE(WaitFor(all_done));
  for (auto* c : {&ctx1, &ctx2, &ctx3}) TF_EXPECT_OK(c->status());
  absl::MutexLock lock(mu);
  EXPECT_THAT(observed_sizes, ::testing::ElementsAre(5, 5, 5));
}

TEST_F(BatchResourceBaseTest, RegisterWarmupInputsWithLargeBatchSplitting) {
  auto input_flat = input_tensor_.flat<int64_t>();
  for (int64_t i = 0; i < input_flat.size(); ++i) input_flat(i) = 10 + i;
  TF_ASSERT_OK_AND_ASSIGN(auto model,
                          RegisterWarmupModel("brb_large_split_warmup", true));
  const std::vector<int32_t> allowed = {2, 4};
  absl::Mutex mu;
  std::vector<std::pair<int, int64_t>> calls;
  absl::Notification done;
  auto record = [&](const auto& task, auto in, auto* out, auto batch_done) {
    {
      absl::MutexLock lock(mu);
      calls.emplace_back(task.forced_warmup_batch_size, in[0].dim_size(0));
    }
    out->push_back(in[0]);
    batch_done(absl::OkStatus());
  };
  // Size 5 exceeds max_execution_batch_size (4) but fits max_batch_size (16):
  // dummies run once each; real task splits into [4, 1] (padded to [4, 2]).
  auto opts = WarmupQueueOpts(16, allowed, /*split=*/true, /*threads=*/2);
  TF_ASSERT_OK_AND_ASSIGN(
      auto res, MakeWarmupResource(2, opts, allowed, record, &model.metadata));
  TF_ASSERT_OK(res->RegisterWarmupInputs(
      1, context_.get(), "q", CreateDefaultTask, [&] { done.Notify(); }));
  ASSERT_TRUE(WaitFor(done));
  TF_EXPECT_OK(context_->status());
  const Tensor* out = context_->mutable_output(0);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(out->shape(), input_tensor_.shape());
  EXPECT_THAT(
      absl::MakeConstSpan(out->flat<int64_t>().data(), out->NumElements()),
      ::testing::ElementsAreArray(input_flat.data(), input_flat.size()));
  absl::MutexLock lock(mu);
  EXPECT_THAT(calls, UnorderedElementsAre(Pair(2, 2), Pair(4, 4), Pair(0, 4),
                                          Pair(0, 2)));
}

TEST_F(BatchResourceBaseTest, RegisterWarmupInputsDoesNotBlockRealBatchWorker) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto model, RegisterWarmupModel("brb_nonblocking_reg_warmup", true));
  BatcherT::QueueOptions opts{.input_batch_size_limit = 16,
                              .max_execution_batch_size = 8,
                              .allowed_batch_sizes = {2, 8}};
  absl::Notification dummy_started, release_dummy, real_done, overall_done;
  absl::Mutex mu;
  std::vector<int> observed;
  auto fn = [&](const auto& task, auto in, auto* out, auto done) {
    {
      absl::MutexLock lock(mu);
      observed.push_back(task.forced_warmup_batch_size);
    }
    if (task.forced_warmup_batch_size == 8) {
      dummy_started.Notify();
      release_dummy.WaitForNotification();
    }
    out->push_back(in[0]);
    done(absl::OkStatus());
    if (task.forced_warmup_batch_size == 0) real_done.Notify();
  };
  TF_ASSERT_OK_AND_ASSIGN(
      auto res, MakeWarmupResource(2, opts, {2, 8}, fn, &model.metadata));
  auto notify_dummy = NotifyOnExit(&release_dummy);
  TF_ASSERT_OK(res->RegisterWarmupInputs(1, context_.get(), "q",
                                         CreateDefaultTask,
                                         [&] { overall_done.Notify(); }));
  ASSERT_TRUE(WaitFor(dummy_started));
  ASSERT_TRUE(WaitFor(real_done));
  EXPECT_FALSE(overall_done.HasBeenNotified());
  release_dummy.Notify();
  ASSERT_TRUE(WaitFor(overall_done));
  TF_EXPECT_OK(context_->status());
  absl::MutexLock lock(mu);
  EXPECT_THAT(observed, UnorderedElementsAre(2, 8, 0));
}

TEST_F(BatchResourceBaseTest, RegisterWarmupInputsPartialEnqueueFailure) {
  BatcherT::QueueOptions opts{.input_batch_size_limit = 16,
                              .max_execution_batch_size = 16};
  // fail_at=0 returns synchronously with 0 done calls; fail_at=1 fails while
  // the first dummy is paused and drains asynchronously with 1 done call.
  for (int fail_at : {0, 1}) {
    absl::Notification started, release, overall_done;
    std::atomic<int> done_count{0};
    absl::Mutex mu;
    std::vector<int> observed;
    OpKernelContext ctx(&params_);
    auto fn = [&](const auto& task, auto in, auto* out, auto done) {
      {
        absl::MutexLock lock(mu);
        observed.push_back(task.forced_warmup_batch_size);
      }
      if (task.forced_warmup_batch_size == 2) {
        started.Notify();
        release.WaitForNotification();
      }
      out->push_back(in[0]);
      done(absl::OkStatus());
    };
    TF_ASSERT_OK_AND_ASSIGN(auto res, MakeWarmupResource(1, opts, {2, 8}, fn));
    auto notify_release = NotifyOnExit(&release);
    int calls = 0;
    auto create_task = [&]() -> absl::StatusOr<std::unique_ptr<BatchTask>> {
      if (calls++ != fail_at) return CreateDefaultTask();
      if (fail_at > 0) EXPECT_TRUE(WaitFor(started));
      return absl::ResourceExhaustedError("injected");
    };
    absl::Status status =
        res->RegisterWarmupInputs(1, &ctx, "q", create_task, [&] {
          if (done_count.fetch_add(1, std::memory_order_acq_rel) == 0) {
            overall_done.Notify();
          }
        });
    if (fail_at == 0) {
      EXPECT_EQ(status.code(), absl::StatusCode::kResourceExhausted);
      EXPECT_EQ(done_count.load(std::memory_order_acquire), 0);
      absl::MutexLock lock(mu);
      EXPECT_TRUE(observed.empty());
    } else {
      TF_EXPECT_OK(status);
      EXPECT_FALSE(overall_done.HasBeenNotified());
      release.Notify();
      ASSERT_TRUE(WaitFor(overall_done));
      EXPECT_EQ(done_count.load(std::memory_order_acquire), 1);
      EXPECT_EQ(ctx.status().code(), absl::StatusCode::kResourceExhausted);
      absl::MutexLock lock(mu);
      EXPECT_THAT(observed, ::testing::ElementsAre(2));
    }
  }
}

TEST_F(BatchResourceBaseTest, ProcessFuncBatchPropagatesError) {
  using BatchTask = BatchResourceBase::BatchTask;
  using SharedBatchScheduler = SharedBatchScheduler<BatchTask>;

  std::shared_ptr<SharedBatchScheduler> batcher;
  TF_ASSERT_OK(
      SharedBatchScheduler::Create({.num_batch_threads = 1}, &batcher));

  tsl::core::RefCountPtr<FailBatchResource> batch_resource(
      new FailBatchResource(/*has_process_batch_function=*/true, batcher, {},
                            /*allowed_batch_sizes=*/{}));

  absl::Notification done;
  TF_ASSERT_OK(batch_resource->RegisterInput(
      /*guid=*/0, context_.get(), "queue",
      []() -> absl::StatusOr<std::unique_ptr<BatchTask>> {
        return std::make_unique<BatchTask>();
      },
      [&done]() { done.Notify(); },
      /*forced_warmup_batch_size=*/0));

  done.WaitForNotification();
  EXPECT_EQ(context_->status().code(), absl::StatusCode::kCancelled);
  EXPECT_THAT(context_->status().message(),
              ::testing::HasSubstr("Function was cancelled"));
}

TEST_F(BatchResourceBaseTest, ConfiguredBatchPaddingPolicyMetric) {
  tensorflow::monitoring::testing::CellReader<std::string> metric(
      "/tensorflow/serving/batching/configured_batch_padding_policy");

  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_CHECK_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      {.num_batch_threads = 1}, &batcher));

  MyBatchResource* my_batch_resource = new MyBatchResource(
      /* has_process_batch_function */ true,
      /* batcher= */ batcher,
      /* batcher_queue_options */
      MyBatchResource::BatcherT::QueueOptions{
          .batch_padding_policy{kMinimizeTpuCostPerRequestPolicy},
      },
      /* allowed_batch_sizes */ {});

  TF_CHECK_OK(my_batch_resource->RegisterInput(
      /* guid= */
      0, /* context= */ context_.get(),
      /* batcher_queue_name= */ "batcher_queue_name",
      /* create_batch_task_fn= */
      []() -> absl::StatusOr<std::unique_ptr<BatchResourceBase::BatchTask>> {
        return std::make_unique<BatchResourceBase::BatchTask>();
      },
      /* done_callback= */ [] {}, /* forced_warmup_batch_size= */ 0));

  EXPECT_EQ(metric.Read(/* model_name= */ "my_model_name",
                        /* op_name= */ "my_batch_node"),
            kMinimizeTpuCostPerRequestPolicy);

  // Wait for the batch timeout to expire and the scheduler to dump the only
  // scheduled task back to the batch resource. If we don't do this, the
  // scheduler will do this itself on destruction, when the resource has already
  // been destroyed.
  my_batch_resource->process_func_batch_called().WaitForNotificationWithTimeout(
      absl::Seconds(1));

  // This is how we have to destroy the BatchResource.
  my_batch_resource->Unref();
}

struct MaxExecutionBatchSizeTestParams {
  std::string test_name;
  bool enable_large_batch_splitting;
  int max_batch_size;
  std::vector<int> allowed_batch_sizes;
  absl::flat_hash_map<int, int> expected_batch_size_and_count;
  absl::flat_hash_map<int, int> expected_batch_size_and_padding_sum;
};

class BatchResourceBaseMaxExecutionBatchSizeTest
    : public ::testing::TestWithParam<MaxExecutionBatchSizeTestParams> {
 protected:
  void SetUp() override {
    processed_batch_size_v2_reader_ = std::make_unique<CellReader<int64_t>>(
        "/tensorflow/serving/batching/processed_batch_size_v2");
    padding_size_v2_reader_ = std::make_unique<CellReader<Histogram>>(
        "/tensorflow/serving/batching/padding_size_v2");
    // Create device_.
    device_ = DeviceFactory::NewDevice("CPU", SessionOptions{},
                                       "/job:a/replica:0/task:0");
    // Create batch_kernel_node_def.
    NodeDefBuilder batch_function_builder("my_batch_node", "BatchFunction");
    batch_function_builder.Attr("max_batch_size", GetParam().max_batch_size);
    batch_function_builder.Attr("num_batch_threads", 6);
    batch_function_builder.Attr("allowed_batch_sizes",
                                GetParam().allowed_batch_sizes);
    batch_function_builder.Attr("batch_timeout_micros", 3000000);
    batch_function_builder.Attr("max_enqueued_batches", 6);
    batch_function_builder.Attr("enable_large_batch_splitting",
                                GetParam().enable_large_batch_splitting);
    batch_function_builder.Attr("Tin", {DataType::DT_INT64});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{
        NodeDefBuilder::NodeOut({"n1", 0, DataType::DT_INT64})});
    batch_function_builder.Attr("Tcaptured", std::vector<DataType>{});
    batch_function_builder.Input(std::vector<NodeDefBuilder::NodeOut>{});
    batch_function_builder.Attr("Tout", {DataType::DT_INT64});
    NameAttrList f;
    f.set_name("func_to_batch");
    batch_function_builder.Attr("f", f);
    NodeDef batch_kernel_node_def;
    CHECK_OK(batch_function_builder.Finalize(&batch_kernel_node_def));

    // Create batch_kernel_.
    absl::Status op_kernel_creation_status;
    batch_kernel_ =
        CreateOpKernel(DEVICE_CPU, device_.get(), device_->GetAllocator({}),
                       batch_kernel_node_def, TF_GRAPH_DEF_VERSION,
                       &op_kernel_creation_status);
    CHECK_OK(op_kernel_creation_status);
    CHECK(batch_kernel_ != nullptr);

    // Create input tensors.
    input_tensor_ = Tensor(DataType::DT_INT64, TensorShape({1, 4}));
    input_tensor_.flat<int64_t>().setZero();
    input_tensor_values_ = {
        TensorValue(&input_tensor_),
    };

    // Fill-in session_metadata_.
    session_metadata_.set_name("my_model_name");

    // Fill-in params_.
    params_.device = device_.get();
    params_.op_kernel = batch_kernel_.get();
    params_.inputs = input_tensor_values_;
    params_.session_metadata = &session_metadata_;

    // Create context_.
    context_ = std::make_unique<OpKernelContext>(&params_);
  }

  std::unique_ptr<CellReader<int64_t>> processed_batch_size_v2_reader_;
  std::unique_ptr<CellReader<Histogram>> padding_size_v2_reader_;
  std::unique_ptr<Device> device_;
  std::unique_ptr<OpKernel> batch_kernel_;
  Tensor input_tensor_;
  std::vector<TensorValue> input_tensor_values_;
  SessionMetadata session_metadata_;
  OpKernelContext::Params params_;
  std::unique_ptr<OpKernelContext> context_;
};

TEST_P(BatchResourceBaseMaxExecutionBatchSizeTest,
       MaxExecutionBatchSizeIsRespected) {
  int num_requests = 10;
  SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
  batcher_options.num_batch_threads = num_requests;
  std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
  TF_ASSERT_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
      batcher_options, &batcher));
  int64_t batch_timeout = absl::ToInt64Microseconds(absl::Seconds(3));
  BatchResourceBase::BatcherT::QueueOptions queue_options =
      TestBatchResourceBase::GetBatcherQueueOptions(
          /*num_batch_threads=*/num_requests,
          /*max_batch_size=*/GetParam().max_batch_size,
          /*batch_timeout_micros=*/batch_timeout,
          /*max_enqueued_batches=*/num_requests, GetParam().allowed_batch_sizes,
          /*enable_large_batch_splitting=*/
          GetParam().enable_large_batch_splitting,
          /*disable_padding=*/false);
  tsl::core::RefCountPtr<BatchResourceBase> batch_resource(
      new TestBatchResourceBase(true, batcher, queue_options,
                                GetParam().allowed_batch_sizes));

  std::vector<std::unique_ptr<OpKernelContext>> contexts;
  for (int i = 0; i < num_requests; ++i) {
    contexts.push_back(std::make_unique<OpKernelContext>(&params_));
  }

  absl::BlockingCounter blocking_counter(num_requests);
  for (int i = 0; i < num_requests; ++i) {
    auto create_batch_task_fn = [&]() {
      return std::make_unique<BatchResourceBase::BatchTask>();
    };
    auto done_callback = [&]() { blocking_counter.DecrementCount(); };
    TF_ASSERT_OK(batch_resource->RegisterInput(
        /*guid=*/i, contexts[i].get(),
        /*batcher_queue_name=*/"batcher_queue_name",
        /*create_batch_task_fn=*/create_batch_task_fn,
        /*done_callback=*/done_callback,
        /*forced_warmup_batch_size=*/0));
  }
  blocking_counter.Wait();

  for (const auto& [batch_size, expected_count] :
       GetParam().expected_batch_size_and_count) {
    EXPECT_EQ(processed_batch_size_v2_reader_->Delta(
                  "my_model_name", "my_batch_node", absl::StrCat(batch_size)),
              expected_count);
  }
  for (const auto& [batch_size, expected_padding_sum] :
       GetParam().expected_batch_size_and_padding_sum) {
    EXPECT_EQ(
        padding_size_v2_reader_
            ->Delta("my_model_name", absl::StrCat(batch_size), "my_batch_node")
            .sum(),
        expected_padding_sum);
  }
}

INSTANTIATE_TEST_SUITE_P(
    BatchResourceBaseMaxExecutionBatchSizeTests,
    BatchResourceBaseMaxExecutionBatchSizeTest,
    ::testing::ValuesIn<MaxExecutionBatchSizeTestParams>({
        // There are 10 requests and each request has task size 1. When batch
        // splitting is enabled and allowed_batch_sizes is empty, the
        // max_execution_batch_size is assigned by the max_batch_size 16. Since
        // allowed_batch_sizes is empty, any batch size <= 16 is allowed.
        // Therefore an input batch of size 10 is processed directly with no
        // padding.
        {
            "batch_splitting_enabled_and_allowed_batch_sizes_empty",
            /*enable_large_batch_splitting=*/true,
            /*max_batch_size=*/16,
            /*allowed_batch_sizes=*/{},
            /*expected_batch_size_and_count=*/{{10, 1}},
            /*expected_batch_size_and_padding_sum=*/{{10, 0}},
        },
        // Same requests as above. With batch splitting disabled,
        // max_execution_batch_size is set by input_batch_size_limit, which
        // inherits its value from max_batch_size (16). Since
        // allowed_batch_sizes is empty, any batch size <= 16 is permitted.
        // Therefore, an input batch of size 10 is processed directly with no
        // padding.
        {
            "batch_splitting_disabled_and_allowed_batch_sizes_empty",
            /*enable_large_batch_splitting=*/false,
            /*max_batch_size=*/16,
            /*allowed_batch_sizes=*/{},
            /*expected_batch_size_and_count=*/{{10, 1}},
            /*expected_batch_size_and_padding_sum=*/{{10, 0}},
        },
        // Same requests as above. When batch splitting is enabled and
        // allowed_batch_sizes is not empty, the max_execution_batch_size is
        // assigned to the largest allowed_batch_size 8. There are two batches.
        // The first batch has 8 requests with total size 8, no padding. The
        // second batch has 2 requests with total size 2, padding to size 4
        // with 2 paddings.
        {
            "batch_splitting_enabled_and_allowed_batch_sizes_not_empty",
            /*enable_large_batch_splitting=*/true,
            /*max_batch_size=*/16,
            /*allowed_batch_sizes=*/{4, 8},
            /*expected_batch_size_and_count=*/{{4, 1}, {8, 1}},
            /*expected_batch_size_and_padding_sum=*/{{4, 2}, {8, 0}},
        },
        // Same requests as above. When batch splitting is disabled, the
        // max_execution_batch_size is assigned to the max_batch_size 16. Since
        // allowed_batch_sizes is not empty and the padding policy is pad up,
        // there is one batch of total size 10 which is padded to size 16 with 6
        // paddings.
        {
            "batch_splitting_disabled_and_allowed_batch_sizes_not_empty",
            /*enable_large_batch_splitting=*/false,
            /*max_batch_size=*/16,
            /*allowed_batch_sizes=*/{4, 8, 16},
            /*expected_batch_size_and_count=*/{{4, 0}, {8, 0}, {16, 1}},
            /*expected_batch_size_and_padding_sum=*/{{4, 0}, {8, 0}, {16, 6}},
        },
    }),
    [](const ::testing::TestParamInfo<
        BatchResourceBaseMaxExecutionBatchSizeTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(BatchTaskTest, FinishTaskPropagatesErrorStatus) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->status = std::make_shared<ThreadSafeStatus>();

  bool callback_invoked = false;
  task->set_done_callback([&]() { callback_invoked = true; });

  // Simulate an error
  absl::Status error = absl::InternalError("Something went wrong");
  task->FinishTask(error);

  EXPECT_TRUE(callback_invoked);
  EXPECT_EQ(task->status->status(), error);
}

TEST(BatchTaskTest, FinishTaskIsIdempotent) {
  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->status = std::make_shared<ThreadSafeStatus>();

  int call_count = 0;
  task->set_done_callback([&]() { call_count++; });

  // Call it twice
  task->FinishTask(absl::OkStatus());
  task->FinishTask(absl::OkStatus());

  // Should only run once
  EXPECT_EQ(call_count, 1);
}

#if defined(PLATFORM_GOOGLE)
TEST(BatchTaskTest, FinishTaskRestoresContext) {
  base::WithDeadline wd(absl::Now() + absl::Hours(1));

  Context initial_context(ContextKind::kThread);

  auto task = std::make_unique<BatchResourceBase::BatchTask>();
  task->status = std::make_shared<ThreadSafeStatus>();

  // Create a distinct context (default/empty) to propagate.
  Context unique_context(ContextKind::kDefault);

  // Move the unique context into the task.
  task->propagated_context = std::move(unique_context);

  bool callback_invoked = false;
  task->set_done_callback([&]() {
    callback_invoked = true;
    // Verify that the callback runs in the propagated context (kDefault).
    EXPECT_TRUE(Context(ContextKind::kThread) ==
                Context(ContextKind::kDefault));
    // Verify it is NOT running in the initial context.
    EXPECT_FALSE(Context(ContextKind::kThread) == initial_context);
  });

  task->FinishTask(absl::OkStatus());

  EXPECT_TRUE(callback_invoked);
  // Verify that the context was restored to the initial context.
  EXPECT_TRUE(Context(ContextKind::kThread) == initial_context);
}
#endif  // defined(PLATFORM_GOOGLE)

class GetBatcherOptionsTest : public ::testing::Test {
 protected:
  GetBatcherOptionsTest() {
    options_.num_batch_threads = 4;
    options_.num_warmup_batch_threads = 2;
    options_.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    options_.enable_priority_aware_batch_scheduler = true;
  }

  BatchResourceOptions options_{};
};

TEST_F(GetBatcherOptionsTest, PriorityAwareOpsUseGlobalScheduler) {
  for (bool enable_priority_task_queue : {false, true}) {
    options_.enable_priority_aware_batch_scheduler = true;
    options_.enable_priority_task_queue = enable_priority_task_queue;
    BatchResourceBase::BatcherT::Options batcher_options =
        BatchResourceBase::GetBatcherOptions(options_);
    EXPECT_TRUE(batcher_options.use_global_scheduler);
    EXPECT_TRUE(batcher_options.rank_queues);
    EXPECT_EQ(batcher_options.num_batch_threads, 4);
    EXPECT_EQ(batcher_options.num_warmup_batch_threads, 2);
  }
}

TEST_F(GetBatcherOptionsTest,
       PriorityMergeUsesGlobalSchedulerRegardlessOfFlags) {
  options_.mixed_priority_batching_policy =
      MixedPriorityBatchingPolicy::kPriorityMerge;
  for (bool enable_priority_aware : {false, true}) {
    for (bool enable_priority_task_queue : {false, true}) {
      options_.enable_priority_aware_batch_scheduler = enable_priority_aware;
      options_.enable_priority_task_queue = enable_priority_task_queue;
      BatchResourceBase::BatcherT::Options batcher_options =
          BatchResourceBase::GetBatcherOptions(options_);
      EXPECT_TRUE(batcher_options.use_global_scheduler);
      EXPECT_TRUE(batcher_options.rank_queues);
      EXPECT_EQ(batcher_options.num_batch_threads, 4);
      EXPECT_EQ(batcher_options.num_warmup_batch_threads, 2);
    }
  }
}

TEST_F(GetBatcherOptionsTest, PriorityTaskQueueOnlyUsesPrivateScheduler) {
  options_.enable_priority_aware_batch_scheduler = false;
  options_.enable_priority_task_queue = true;
  BatchResourceBase::BatcherT::Options batcher_options =
      BatchResourceBase::GetBatcherOptions(options_);
  EXPECT_FALSE(batcher_options.use_global_scheduler);
  EXPECT_FALSE(batcher_options.rank_queues);
  EXPECT_EQ(batcher_options.num_batch_threads, 4);
  EXPECT_EQ(batcher_options.num_warmup_batch_threads, 2);
}

TEST_F(GetBatcherOptionsTest, OtherOpsUseOwnScheduler) {
  options_.enable_priority_aware_batch_scheduler = false;
  options_.enable_priority_task_queue = false;
  BatchResourceBase::BatcherT::Options batcher_options =
      BatchResourceBase::GetBatcherOptions(options_);
  EXPECT_FALSE(batcher_options.use_global_scheduler);
  EXPECT_FALSE(batcher_options.rank_queues);
  EXPECT_EQ(batcher_options.num_batch_threads, 4);
  EXPECT_EQ(batcher_options.num_warmup_batch_threads, 2);
}

TEST(ShouldEnablePriorityTaskQueueTest,
     PriorityAwareAlwaysUsesPriorityTaskQueue) {
  BatchResourceOptions options{};
  options.enable_priority_aware_batch_scheduler = true;
  options.mixed_priority_batching_policy =
      MixedPriorityBatchingPolicy::kPriorityIsolation;
  options.low_priority_max_batch_size = 8;
  for (bool enable_priority_task_queue : {false, true}) {
    options.enable_priority_task_queue = enable_priority_task_queue;
    EXPECT_TRUE(BatchResourceBase::ShouldEnablePriorityTaskQueue(options));
  }
}

TEST(ShouldEnablePriorityTaskQueueTest,
     PriorityTaskQueueFallsBackToLegacyForPriorityIsolation) {
  BatchResourceOptions options{};
  options.enable_priority_aware_batch_scheduler = false;
  options.enable_priority_task_queue = true;
  options.mixed_priority_batching_policy =
      MixedPriorityBatchingPolicy::kPriorityIsolation;

  options.low_priority_max_batch_size = 8;
  EXPECT_FALSE(BatchResourceBase::ShouldEnablePriorityTaskQueue(options));

  // Without a low-priority queue, `priority_isolation` is a no-op.
  options.low_priority_max_batch_size = 0;
  EXPECT_TRUE(BatchResourceBase::ShouldEnablePriorityTaskQueue(options));

  // Other policies with a low-priority queue use PriorityTaskQueue.
  options.low_priority_max_batch_size = 8;
  options.mixed_priority_batching_policy =
      MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
  EXPECT_TRUE(BatchResourceBase::ShouldEnablePriorityTaskQueue(options));
}

TEST(ShouldEnablePriorityTaskQueueTest, DisabledWhenNeitherFlagSet) {
  BatchResourceOptions options{};
  options.enable_priority_aware_batch_scheduler = false;
  options.enable_priority_task_queue = false;
  EXPECT_FALSE(BatchResourceBase::ShouldEnablePriorityTaskQueue(options));
}

class PreallocatedOutputBatchResource : public BatchResourceBase {
 public:
  PreallocatedOutputBatchResource(
      std::shared_ptr<BatcherT> batcher,
      const BatcherT::QueueOptions& batcher_queue_options,
      std::vector<int32_t> allowed_batch_sizes,
      std::vector<Tensor> combined_outputs)
      : BatchResourceBase(/*has_process_batch_function=*/true,
                          std::move(batcher), batcher_queue_options,
                          std::move(allowed_batch_sizes)),
        combined_outputs_(std::move(combined_outputs)) {}

  std::string DebugString() const override {
    return "PreallocatedOutputBatchResource";
  }

 protected:
  void ProcessFuncBatchImpl(
      const BatchResourceBase::BatchTask& last_task,
      absl::Span<const Tensor> inputs, std::vector<Tensor>* combined_outputs,
      std::function<void(const absl::Status&)> done) const override {
    *combined_outputs = combined_outputs_;
    done(absl::OkStatus());
  }

 private:
  std::vector<Tensor> combined_outputs_;
};

// Runs single-row tasks through a `BatchFunction` kernel whose batched function
// returns `combined_outputs`. The zeroth-dimension size of `combined_outputs`
// is the only allowed batch size. Every task feeds the same `inputs`, which
// must have a zeroth-dimension size of 1. A batch runs as soon as it is full,
// or after `batch_timeout_micros` with padding up to the batch size.
class BatchRunner {
 public:
  BatchRunner(std::vector<Tensor> inputs, std::vector<Tensor> combined_outputs,
              int intra_op_parallelism_threads = 0,
              int32_t batch_timeout_micros = 1000000)
      : inputs_(std::move(inputs)) {
    CHECK(!combined_outputs.empty());
    const int32_t batch_size =
        static_cast<int32_t>(combined_outputs.front().dim_size(0));
    SessionOptions session_options;
    session_options.config.set_intra_op_parallelism_threads(
        intra_op_parallelism_threads);
    device_ = DeviceFactory::NewDevice("CPU", session_options,
                                       "/job:a/replica:0/task:0");

    std::vector<DataType> input_types;
    std::vector<NodeDefBuilder::NodeOut> node_inputs;
    for (size_t i = 0; i < inputs_.size(); ++i) {
      input_types.push_back(inputs_[i].dtype());
      node_inputs.push_back(NodeDefBuilder::NodeOut(
          {absl::StrCat("in", i), 0, inputs_[i].dtype()}));
      input_values_.push_back(TensorValue(&inputs_[i]));
    }
    std::vector<DataType> output_types;
    for (const Tensor& output : combined_outputs) {
      output_types.push_back(output.dtype());
    }

    NodeDefBuilder builder("batch_node", "BatchFunction");
    builder.Attr("max_batch_size", batch_size);
    builder.Attr("num_batch_threads", 1);
    builder.Attr("allowed_batch_sizes", {batch_size});
    builder.Attr("batch_timeout_micros", batch_timeout_micros);
    builder.Attr("max_enqueued_batches", 10);
    builder.Attr("enable_large_batch_splitting", false);
    builder.Attr("Tin", input_types);
    builder.Input(node_inputs);
    builder.Attr("Tcaptured", std::vector<DataType>{});
    builder.Input(std::vector<NodeDefBuilder::NodeOut>{});
    builder.Attr("Tout", output_types);
    NameAttrList f;
    f.set_name("func_to_batch");
    builder.Attr("f", f);
    NodeDef node_def;
    CHECK_OK(builder.Finalize(&node_def));

    absl::Status status;
    kernel_ =
        CreateOpKernel(DEVICE_CPU, device_.get(), device_->GetAllocator({}),
                       node_def, TF_GRAPH_DEF_VERSION, &status);
    CHECK_OK(status);

    SharedBatchScheduler<BatchResourceBase::BatchTask>::Options batcher_options;
    batcher_options.num_batch_threads = 1;
    std::shared_ptr<SharedBatchScheduler<BatchResourceBase::BatchTask>> batcher;
    CHECK_OK(SharedBatchScheduler<BatchResourceBase::BatchTask>::Create(
        batcher_options, &batcher));
    resource_.reset(new PreallocatedOutputBatchResource(
        std::move(batcher),
        TestBatchResourceBase::GetBatcherQueueOptions(
            /*num_batch_threads=*/1, batch_size, batch_timeout_micros,
            /*max_enqueued_batches=*/10, /*allowed_batch_sizes=*/{batch_size},
            /*enable_large_batch_splitting=*/false, /*disable_padding=*/false),
        /*allowed_batch_sizes=*/{batch_size}, std::move(combined_outputs)));

    params_.device = device_.get();
    params_.op_kernel = kernel_.get();
    params_.inputs = input_values_;
  }

  BatchRunner(const BatchRunner&) = delete;
  BatchRunner& operator=(const BatchRunner&) = delete;

  // Parameters for constructing the task contexts passed to `RunBatch`.
  OpKernelContext::Params* params() { return &params_; }

  // Runs one batch with a task for each of `contexts`, which must not outnumber
  // the batch size, and waits until every task finishes.
  void RunBatch(absl::Span<OpKernelContext* const> contexts) {
    absl::BlockingCounter counter(static_cast<int>(contexts.size()));
    auto create_task = []() {
      return std::make_unique<BatchResourceBase::BatchTask>();
    };
    auto done_cb = [&counter]() { counter.DecrementCount(); };
    for (size_t i = 0; i < contexts.size(); ++i) {
      CHECK_OK(resource_->RegisterInput(/*guid=*/i, contexts[i], "queue",
                                        create_task, done_cb,
                                        /*forced_warmup_batch_size=*/0));
    }
    counter.Wait();
  }

  // Runs one batch of two tasks and discards its outputs, for benchmark loops
  // with a batch size of 2.
  void RunBatchAndDiscardOutputs() {
    OpKernelContext ctx0(&params_);
    OpKernelContext ctx1(&params_);
    RunBatch({&ctx0, &ctx1});
    testing::DoNotOptimize(ctx0.mutable_output(0));
    testing::DoNotOptimize(ctx1.mutable_output(0));
  }

 private:
  std::vector<Tensor> inputs_;
  std::vector<TensorValue> input_values_;
  std::unique_ptr<Device> device_;
  std::unique_ptr<OpKernel> kernel_;
  tsl::core::RefCountPtr<BatchResourceBase> resource_;
  OpKernelContext::Params params_;
};

TEST(SplitOutputTensorsTest,
     UsesZeroCopySliceWhenAlignedAndCopiesWhenUnaligned) {
  Tensor input_tensor(DataType::DT_FLOAT, TensorShape({1, 4}));
  input_tensor.flat<float>().setZero();

  // Output 0: each row is 16 floats (64 bytes), a multiple of
  // `EIGEN_MAX_ALIGN_BYTES`, so both task slices are aligned.
  Tensor combined_aligned(DataType::DT_FLOAT, TensorShape({2, 16}));
  auto aligned_mat = combined_aligned.matrix<float>();
  for (int i = 0; i < 16; ++i) {
    aligned_mat(0, i) = 100.0f + i;
    aligned_mat(1, i) = 200.0f + i;
  }

  // Output 1: each row is 3 floats (12 bytes), so the second task slice is not
  // aligned to `EIGEN_MAX_ALIGN_BYTES`.
  Tensor combined_unaligned(DataType::DT_FLOAT, TensorShape({2, 3}));
  auto unaligned_mat = combined_unaligned.matrix<float>();
  for (int i = 0; i < 3; ++i) {
    unaligned_mat(0, i) = 10.0f + i;
    unaligned_mat(1, i) = 20.0f + i;
  }

  BatchRunner runner({input_tensor}, {combined_aligned, combined_unaligned});
  OpKernelContext ctx0(runner.params());
  OpKernelContext ctx1(runner.params());
  runner.RunBatch({&ctx0, &ctx1});
  TF_ASSERT_OK(ctx0.status());
  TF_ASSERT_OK(ctx1.status());

  // Verify aligned output 0 shares the underlying buffer (zero-copy Slice).
  const Tensor* out0_task0 = ctx0.mutable_output(0);
  const Tensor* out0_task1 = ctx1.mutable_output(0);
  ASSERT_NE(out0_task0, nullptr);
  ASSERT_NE(out0_task1, nullptr);
  EXPECT_EQ(out0_task0->shape(), TensorShape({1, 16}));
  EXPECT_EQ(out0_task1->shape(), TensorShape({1, 16}));
  EXPECT_EQ(out0_task0->tensor_data().data(),
            combined_aligned.tensor_data().data());
  EXPECT_EQ(out0_task1->tensor_data().data(),
            combined_aligned.tensor_data().data() + 16 * sizeof(float));
  for (int i = 0; i < 16; ++i) {
    EXPECT_FLOAT_EQ(out0_task0->flat<float>()(i), 100.0f + i) << "at i=" << i;
    EXPECT_FLOAT_EQ(out0_task1->flat<float>()(i), 200.0f + i) << "at i=" << i;
  }

  // Verify unaligned output 1 is accurately copied.
  const Tensor* out1_task0 = ctx0.mutable_output(1);
  const Tensor* out1_task1 = ctx1.mutable_output(1);
  ASSERT_NE(out1_task0, nullptr);
  ASSERT_NE(out1_task1, nullptr);
  EXPECT_EQ(out1_task0->shape(), TensorShape({1, 3}));
  EXPECT_EQ(out1_task1->shape(), TensorShape({1, 3}));
  EXPECT_FALSE(out1_task0->SharesBufferWith(combined_unaligned));
  EXPECT_FALSE(out1_task1->SharesBufferWith(combined_unaligned));
  for (int i = 0; i < 3; ++i) {
    EXPECT_FLOAT_EQ(out1_task0->flat<float>()(i), 10.0f + i) << "at i=" << i;
    EXPECT_FLOAT_EQ(out1_task1->flat<float>()(i), 20.0f + i) << "at i=" << i;
  }
}

TEST(SplitOutputTensorsTest, SplitsQuantizedOutputs) {
  // `concat_split_util::Split` rejects quantized dtypes, whereas
  // `tensor::Split` supports every memcpy-able dtype. Quantized outputs must
  // still be zero-copy sliced when aligned and copied otherwise.
  Tensor input_tensor(DataType::DT_FLOAT, TensorShape({1, 4}));
  input_tensor.flat<float>().setZero();

  // Output 0: each row is 64 bytes, a multiple of `EIGEN_MAX_ALIGN_BYTES`, so
  // both task slices are aligned.
  Tensor combined_aligned(DataType::DT_QINT8, TensorShape({2, 64}));
  auto aligned_mat = combined_aligned.matrix<qint8>();
  for (int i = 0; i < 64; ++i) {
    aligned_mat(0, i) = qint8(i);
    aligned_mat(1, i) = qint8(-1 - i);
  }

  // Output 1: each row is 3 bytes, so the second task slice is unaligned.
  Tensor combined_unaligned(DataType::DT_QINT8, TensorShape({2, 3}));
  auto unaligned_mat = combined_unaligned.matrix<qint8>();
  for (int i = 0; i < 3; ++i) {
    unaligned_mat(0, i) = qint8(10 + i);
    unaligned_mat(1, i) = qint8(20 + i);
  }

  BatchRunner runner({input_tensor}, {combined_aligned, combined_unaligned});
  OpKernelContext ctx0(runner.params());
  OpKernelContext ctx1(runner.params());
  runner.RunBatch({&ctx0, &ctx1});
  TF_ASSERT_OK(ctx0.status());
  TF_ASSERT_OK(ctx1.status());

  const Tensor* out0_task0 = ctx0.mutable_output(0);
  const Tensor* out0_task1 = ctx1.mutable_output(0);
  ASSERT_NE(out0_task0, nullptr);
  ASSERT_NE(out0_task1, nullptr);
  EXPECT_EQ(out0_task0->shape(), TensorShape({1, 64}));
  EXPECT_EQ(out0_task1->shape(), TensorShape({1, 64}));
  EXPECT_TRUE(out0_task0->SharesBufferWith(combined_aligned));
  EXPECT_TRUE(out0_task1->SharesBufferWith(combined_aligned));
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(out0_task0->flat<qint8>()(i).value, i) << "at i=" << i;
    EXPECT_EQ(out0_task1->flat<qint8>()(i).value, -1 - i) << "at i=" << i;
  }

  const Tensor* out1_task0 = ctx0.mutable_output(1);
  const Tensor* out1_task1 = ctx1.mutable_output(1);
  ASSERT_NE(out1_task0, nullptr);
  ASSERT_NE(out1_task1, nullptr);
  EXPECT_EQ(out1_task0->shape(), TensorShape({1, 3}));
  EXPECT_EQ(out1_task1->shape(), TensorShape({1, 3}));
  EXPECT_FALSE(out1_task0->SharesBufferWith(combined_unaligned));
  EXPECT_FALSE(out1_task1->SharesBufferWith(combined_unaligned));
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(out1_task0->flat<qint8>()(i).value, 10 + i) << "at i=" << i;
    EXPECT_EQ(out1_task1->flat<qint8>()(i).value, 20 + i) << "at i=" << i;
  }
}

TEST(SplitOutputTensorsTest, SlicesWhenPaddingIsAtMostTaskRows) {
  // A lone task runs after the batch timeout, in a batch padded from one row to
  // two. The padding is no larger than the task rows, so the task gets
  // zero-copy slices of its own row, which also keep the padding row alive.
  Tensor input_tensor(DataType::DT_FLOAT, TensorShape({1, 4}));
  input_tensor.flat<float>().setZero();

  // Output 0: each row is 16 floats (64 bytes), a multiple of
  // `EIGEN_MAX_ALIGN_BYTES`, so both rows start at aligned addresses.
  Tensor combined_aligned(DataType::DT_FLOAT, TensorShape({2, 16}));
  auto aligned_mat = combined_aligned.matrix<float>();
  for (int i = 0; i < 16; ++i) {
    aligned_mat(0, i) = 100.0f + i;
    aligned_mat(1, i) = 200.0f + i;
  }

  // Output 1: the padding row starts 12 bytes into the buffer, which is not
  // aligned to `EIGEN_MAX_ALIGN_BYTES`. No task receives the padding row, so it
  // does not force a copy.
  Tensor combined_unaligned_padding(DataType::DT_FLOAT, TensorShape({2, 3}));
  auto unaligned_mat = combined_unaligned_padding.matrix<float>();
  for (int i = 0; i < 3; ++i) {
    unaligned_mat(0, i) = 10.0f + i;
    unaligned_mat(1, i) = 20.0f + i;
  }

  BatchRunner runner({input_tensor},
                     {combined_aligned, combined_unaligned_padding},
                     /*intra_op_parallelism_threads=*/0,
                     /*batch_timeout_micros=*/1000);
  OpKernelContext ctx(runner.params());
  runner.RunBatch({&ctx});
  TF_ASSERT_OK(ctx.status());

  const Tensor* out0 = ctx.mutable_output(0);
  ASSERT_NE(out0, nullptr);
  EXPECT_EQ(out0->shape(), TensorShape({1, 16}));
  EXPECT_EQ(out0->tensor_data().data(), combined_aligned.tensor_data().data());
  for (int i = 0; i < 16; ++i) {
    EXPECT_FLOAT_EQ(out0->flat<float>()(i), 100.0f + i) << "at i=" << i;
  }

  const Tensor* out1 = ctx.mutable_output(1);
  ASSERT_NE(out1, nullptr);
  EXPECT_EQ(out1->shape(), TensorShape({1, 3}));
  EXPECT_EQ(out1->tensor_data().data(),
            combined_unaligned_padding.tensor_data().data());
  for (int i = 0; i < 3; ++i) {
    EXPECT_FLOAT_EQ(out1->flat<float>()(i), 10.0f + i) << "at i=" << i;
  }
}

TEST(SplitOutputTensorsTest, CopiesWhenPaddingExceedsTaskRows) {
  // A lone task runs after the batch timeout, in a batch padded from one row to
  // four. The padding is larger than the task rows, so the task gets a copy of
  // its own row that does not share the batched buffer.
  Tensor input_tensor(DataType::DT_FLOAT, TensorShape({1, 4}));
  input_tensor.flat<float>().setZero();

  // Each row is 16 floats (64 bytes), a multiple of `EIGEN_MAX_ALIGN_BYTES`, so
  // every row starts at an aligned address.
  Tensor combined(DataType::DT_FLOAT, TensorShape({4, 16}));
  auto mat = combined.matrix<float>();
  for (int row = 0; row < 4; ++row) {
    for (int i = 0; i < 16; ++i) {
      mat(row, i) = 100.0f * (row + 1) + i;
    }
  }

  BatchRunner runner({input_tensor}, {combined},
                     /*intra_op_parallelism_threads=*/0,
                     /*batch_timeout_micros=*/1000);
  OpKernelContext ctx(runner.params());
  runner.RunBatch({&ctx});
  TF_ASSERT_OK(ctx.status());

  const Tensor* out = ctx.mutable_output(0);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(out->shape(), TensorShape({1, 16}));
  EXPECT_FALSE(out->SharesBufferWith(combined));
  for (int i = 0; i < 16; ++i) {
    EXPECT_FLOAT_EQ(out->flat<float>()(i), 100.0f + i) << "at i=" << i;
  }
}

// Returns `num_tensors` float tensors of shape [`dim0`, `dim1`] filled with
// `value`.
std::vector<Tensor> MakeFloatTensors(int num_tensors, int64_t dim0,
                                     int64_t dim1, float value) {
  std::vector<Tensor> tensors;
  tensors.reserve(num_tensors);
  for (int i = 0; i < num_tensors; ++i) {
    tensors.emplace_back(DataType::DT_FLOAT, TensorShape({dim0, dim1}));
    tensors.back().flat<float>().setConstant(value);
  }
  return tensors;
}

// `test_benchmark.h` provides `BENCHMARK` and `::testing::benchmark::State`
// without re-exporting the headers that define them. `misc-include-cleaner`
// asks for those headers instead, but the one it suggests for `BENCHMARK` does
// not exist in the benchmark library that open-source TensorFlow builds with.
// NOLINTBEGIN(misc-include-cleaner)
void BM_SplitOutputTensorsBs2(::testing::benchmark::State& state) {
  const int64_t bytes_per_req = state.range(0);
  BatchRunner runner(
      /*inputs=*/MakeFloatTensors(1, /*dim0=*/1, /*dim1=*/16, 0.0f),
      /*combined_outputs=*/
      MakeFloatTensors(1, /*dim0=*/2, bytes_per_req / sizeof(float), 1.0f),
      /*intra_op_parallelism_threads=*/16);
  for (auto s : state) {
    runner.RunBatchAndDiscardOutputs();
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * 2 *
                          bytes_per_req);
}

BENCHMARK(BM_SplitOutputTensorsBs2)
    ->UseRealTime()
    ->MeasureProcessCPUTime()
    ->Arg(65536)
    ->Arg(1048576)
    ->Arg(12824576);

void BM_ConcatInputTensorsBs2(::testing::benchmark::State& state) {
  const int64_t bytes_per_req = state.range(0);
  constexpr int kNumInputs = 20;
  BatchRunner runner(
      /*inputs=*/MakeFloatTensors(kNumInputs, /*dim0=*/1,
                                  bytes_per_req / sizeof(float), 1.0f),
      /*combined_outputs=*/MakeFloatTensors(1, /*dim0=*/2, /*dim1=*/16, 0.0f),
      /*intra_op_parallelism_threads=*/16);
  for (auto s : state) {
    runner.RunBatchAndDiscardOutputs();
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * 2 *
                          kNumInputs * bytes_per_req);
}

BENCHMARK(BM_ConcatInputTensorsBs2)
    ->UseRealTime()
    ->MeasureProcessCPUTime()
    ->Arg(8192)
    ->Arg(12288)
    ->Arg(16384)
    ->Arg(32768);

// Batches and unbatches a function with many inputs and outputs: 20 inputs of
// 24 KB and 62 outputs of about 202 KB per request.
void BM_BatchResourceManyTensorsBs2EndToEnd(
    ::testing::benchmark::State& state) {
  constexpr int kNumInputs = 20;
  constexpr int64_t kInputFloatsPerTensor = 6144;  // 24 KB/req, 48 KB/batch
  constexpr int kNumOutputs = 62;
  // ~202 KB/req (~12.23 MB total)
  constexpr int64_t kOutputFloatsPerTensor = 51712;
  BatchRunner runner(
      /*inputs=*/MakeFloatTensors(kNumInputs, /*dim0=*/1, kInputFloatsPerTensor,
                                  1.0f),
      /*combined_outputs=*/
      MakeFloatTensors(kNumOutputs, /*dim0=*/2, kOutputFloatsPerTensor, 2.0f),
      /*intra_op_parallelism_threads=*/16);
  for (auto s : state) {
    runner.RunBatchAndDiscardOutputs();
  }
  const int64_t total_bytes_per_batch = 2 *
                                        (kNumInputs * kInputFloatsPerTensor +
                                         kNumOutputs * kOutputFloatsPerTensor) *
                                        sizeof(float);
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          total_bytes_per_batch);
}

BENCHMARK(BM_BatchResourceManyTensorsBs2EndToEnd)
    ->UseRealTime()
    ->MeasureProcessCPUTime();
// NOLINTEND(misc-include-cleaner)

}  // namespace
}  // namespace serving
}  // namespace tensorflow
