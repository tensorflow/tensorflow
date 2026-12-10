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

#include "tensorflow/core/kernels/batching_util/shared_batch_scheduler.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/call_once.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/fixed_array.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/lib/monitoring/cell_reader.h"
#include "xla/tsl/platform/criticality.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler.h"
#include "tensorflow/core/kernels/batching_util/batch_scheduler_utils.h"
#include "tensorflow/core/kernels/batching_util/batch_stats.h"
#include "tensorflow/core/kernels/batching_util/fake_clock_env.h"
#include "tensorflow/core/kernels/batching_util/input_split_metadata.h"
#include "tensorflow/core/platform/cpu_info.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"
#include "tensorflow/core/protobuf/error_codes.pb.h"

namespace tensorflow {
namespace serving {
namespace {

using ::tensorflow::serving::internal::kLazyCancellationReasonDeadlineExceeded;
using ::tensorflow::serving::internal::kLazyCancellationReasonRpcCancelled;
using ::tensorflow::serving::internal::kPriorityQueueEvictionReasonCriticality;
using ::tensorflow::serving::internal::
    kPriorityQueueEvictionReasonLatencyPriority;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::NotNull;
using ::testing::Pair;
using ::tsl::monitoring::testing::CellReader;

class FakeTask : public BatchTask {
 public:
  explicit FakeTask(size_t size, tsl::criticality::Criticality criticality =
                                     tsl::criticality::Criticality::kCritical)
      : size_(size), criticality_(criticality) {}

  FakeTask(size_t size, tsl::criticality::Criticality criticality,
           std::shared_ptr<absl::Notification> done_notification,
           std::shared_ptr<absl::Status> status_storage)
      : size_(size),
        criticality_(criticality),
        done_notification_(std::move(done_notification)),
        status_storage_(std::move(status_storage)) {}

  ~FakeTask() override = default;

  size_t size() const override { return size_; }

  tsl::criticality::Criticality criticality() const override {
    return criticality_;
  }

  int32_t latency_priority() const override { return latency_priority_; }
  void set_latency_priority(int32_t latency_priority) {
    latency_priority_ = latency_priority;
  }

  std::optional<int64_t> admission_order() const override {
    return admission_order_;
  }
  void set_admission_order(std::optional<int64_t> admission_order) {
    admission_order_ = admission_order;
  }

  bool is_subtask() const override { return is_subtask_; }
  void set_is_subtask(bool is_subtask) { is_subtask_ = is_subtask; }

  bool is_warmup() const override { return is_warmup_; }
  void set_is_warmup(bool is_warmup) { is_warmup_ = is_warmup; }

  bool IsDeadlineExceeded(absl::Time now) const override {
    return deadline_.has_value() && now > *deadline_;
  }

  bool IsCancelled() const override { return cancelled_; }

  void set_deadline(absl::Time deadline) { deadline_ = deadline; }
  void set_cancelled(bool cancelled) { cancelled_ = cancelled; }

  void FinishTaskImpl(const absl::Status& status) override {
    if (status_storage_ != nullptr) {
      *status_storage_ = status;
    }
    if (done_notification_ != nullptr) {
      done_notification_->Notify();
    }
  }

 private:
  const size_t size_;
  const tsl::criticality::Criticality criticality_;
  int32_t latency_priority_ = 0;
  std::optional<int64_t> admission_order_;
  std::shared_ptr<absl::Notification> done_notification_;
  std::shared_ptr<absl::Status> status_storage_;
  bool is_subtask_ = false;
  bool is_warmup_ = false;
  std::optional<absl::Time> deadline_;
  bool cancelled_ = false;

  FakeTask(const FakeTask&) = delete;
  void operator=(const FakeTask&) = delete;
};

// Fake task that doesn't inherit BatchTask and doesn't define criticality. The
// shared batch scheduler should still work with this task.
class FakeTaskWithoutCriticality {
 public:
  explicit FakeTaskWithoutCriticality(size_t size) : size_(size) {}

  ~FakeTaskWithoutCriticality() = default;

  size_t size() const { return size_; }

 private:
  const size_t size_;

  FakeTaskWithoutCriticality(const FakeTaskWithoutCriticality&) = delete;
  void operator=(const FakeTaskWithoutCriticality&) = delete;
};

using Queue = BatchScheduler<FakeTask>;
using Scheduler = SharedBatchScheduler<FakeTask>;
using QueueOptions = Scheduler::QueueOptions;
using SplitFunc = std::function<absl::Status(
    std::unique_ptr<FakeTask>* input_task, int first_output_task_size,
    int input_batch_size_limit,
    std::vector<std::unique_ptr<FakeTask>>* output_tasks)>;

// Creates a FakeTask of size 'task_size' and 'criticality', and calls
// 'scheduler->Schedule()' on that task. Returns the resulting status.
// 'criticality' defaults to kCritical.
absl::Status ScheduleTask(size_t task_size, BatchScheduler<FakeTask>* scheduler,
                          tsl::criticality::Criticality criticality =
                              tsl::criticality::Criticality::kCritical) {
  auto task = std::make_unique<FakeTask>(task_size, criticality);
  absl::Status status = scheduler->Schedule(&task);
  // Schedule() should have consumed 'task' if it returned Status::OK.
  if (status.ok() && task != nullptr) {
    return absl::InternalError("Task should have been consumed.");
  }
  return status;
}

// Helper function similar to the function above. Creates a FakeTask of size
// 'task_size' and calls 'scheduler->Schedule()' on that task. Returns the
// resulting status.
void ScheduleTaskWithoutCriticality(
    size_t task_size, BatchScheduler<FakeTaskWithoutCriticality>* scheduler) {
  auto task = std::make_unique<FakeTaskWithoutCriticality>(task_size);
  TF_ASSERT_OK(scheduler->Schedule(&task));
  // Schedule() should have consumed 'task' if it returned Status::OK.
  ASSERT_EQ(task, nullptr);
}

// Creates a thread that waits on 'start' and then advances the fake clock in
// 'env' in a loop until 'stop' is notified. Useful for allowing objects that
// use the clock to be destroyed.
std::unique_ptr<Thread> CreateFakeClockAdvancerThread(
    test_util::FakeClockEnv* env, absl::Notification* start,
    absl::Notification* stop) {
  return std::unique_ptr<Thread>(Env::Default()->StartThread(
      {}, "FakeClockAdvancerThread", [env, start, stop] {
        start->WaitForNotification();
        while (!stop->HasBeenNotified()) {
          env->AdvanceByMicroseconds(10);
          Env::Default()->SleepForMicroseconds(10);
        }
      }));
}

// Creates a shared-batch-scheduler.
absl::StatusOr<std::shared_ptr<Scheduler>> CreateSharedBatchScheduler(
    int num_batch_threads, Env* env = Env::Default(), bool rank_queues = false,
    bool use_global_scheduler = false,
    int64_t batch_threads_startup_delay_micros = 0) {
  Scheduler::Options options;
  options.num_batch_threads = num_batch_threads;
  options.env = env;
  options.rank_queues = rank_queues;
  options.use_global_scheduler = use_global_scheduler;
  options.batch_threads_startup_delay_micros =
      batch_threads_startup_delay_micros;

  std::shared_ptr<Scheduler> shared_batch_scheduler;
  absl::Status status = Scheduler::Create(options, &shared_batch_scheduler);
  if (!status.ok()) {
    return status;
  }
  return shared_batch_scheduler;
}

// Creates a queue with the given `queue_options`.
//
// Caller takes ownership of returned queue.
absl::StatusOr<std::unique_ptr<Queue>> CreateQueue(
    std::shared_ptr<Scheduler> scheduler, Scheduler::QueueOptions queue_options,
    internal::Queue<FakeTask>::ProcessBatchCallback process_batch_callback) {
  std::unique_ptr<BatchScheduler<FakeTask>> queue;
  absl::Status status =
      scheduler->AddQueue(queue_options, process_batch_callback, &queue);
  if (!status.ok()) {
    return status;
  }
  return queue;
}

// Creates QueueOptions based on input parameters.
QueueOptions CreateQueueOptions(size_t max_execution_batch_size,
                                size_t input_batch_size_limit,
                                size_t batch_timeout_micros,
                                size_t max_enqueued_batches,
                                bool enable_large_batch_splitting,
                                SplitFunc split_func,
                                bool enable_priority_queue = false) {
  QueueOptions queue_options;
  queue_options.max_enqueued_batches = max_enqueued_batches;
  queue_options.max_execution_batch_size = max_execution_batch_size;
  queue_options.input_batch_size_limit = input_batch_size_limit;
  queue_options.batch_timeout_micros = batch_timeout_micros;
  queue_options.enable_large_batch_splitting = enable_large_batch_splitting;
  queue_options.enable_priority_queue = enable_priority_queue;
  if (enable_large_batch_splitting) {
    queue_options.split_input_task_func = split_func;
  }
  return queue_options;
}

class SharedBatchSchedulerTestBase {
 public:
  SharedBatchSchedulerTestBase() = default;
  virtual ~SharedBatchSchedulerTestBase() = default;

 protected:
  QueueOptions CreateQueueOptions(size_t max_execution_batch_size,
                                  size_t input_batch_size_limit,
                                  size_t batch_timeout_micros,
                                  size_t max_enqueued_batches,
                                  bool enable_priority_queue = false) {
    return tensorflow::serving::CreateQueueOptions(
        max_execution_batch_size, input_batch_size_limit, batch_timeout_micros,
        max_enqueued_batches, enable_input_batch_split(), get_split_func(),
        enable_priority_queue);
  }
  virtual bool enable_input_batch_split() const = 0;

  SplitFunc get_split_func() const {
    if (enable_input_batch_split()) {
      return [](std::unique_ptr<FakeTask>* input_task,
                int open_batch_remaining_slot, int max_batch_size,
                std::vector<std::unique_ptr<FakeTask>>* output_tasks)
                 -> absl::Status {
        std::unique_ptr<FakeTask> owned_input_task = std::move(*input_task);
        const int input_task_size = owned_input_task->size();

        const internal::InputSplitMetadata input_split_metadata(
            input_task_size, open_batch_remaining_slot, max_batch_size);

        const absl::FixedArray<int> task_sizes =
            input_split_metadata.task_sizes();
        const int num_batches = task_sizes.size();

        output_tasks->resize(num_batches);
        for (int i = 0; i < num_batches; i++) {
          (*output_tasks)[i] = std::make_unique<FakeTask>(
              task_sizes[i], owned_input_task->criticality());
          (*output_tasks)[i]->set_latency_priority(
              owned_input_task->latency_priority());
          (*output_tasks)[i]->set_admission_order(
              owned_input_task->admission_order());
          (*output_tasks)[i]->set_is_subtask(true);
        }

        return absl::OkStatus();
      };
    }
    return nullptr;
  }
};

class SharedBatchSchedulerTest : public ::testing::TestWithParam<bool>,
                                 public SharedBatchSchedulerTestBase {
 protected:
  bool enable_input_batch_split() const override { return GetParam(); }
};

TEST_P(SharedBatchSchedulerTest, Basic) {
  for (int num_batch_threads : {1, 2, 3}) {
    for (const bool delete_scheduler_early : {false, true}) {
      for (const bool delete_queue_1_early : {false, true}) {
        bool queue_0_callback_called = false;
        auto queue_0_callback =
            [&queue_0_callback_called](std::unique_ptr<Batch<FakeTask>> batch) {
              queue_0_callback_called = true;
              ASSERT_TRUE(batch->IsClosed());
              ASSERT_EQ(3, batch->num_tasks());
              EXPECT_EQ(1, batch->task(0).size());
              EXPECT_EQ(3, batch->task(1).size());
              EXPECT_EQ(5, batch->task(2).size());
            };
        bool queue_1_callback_called = false;
        auto queue_1_callback =
            [&queue_1_callback_called](std::unique_ptr<Batch<FakeTask>> batch) {
              queue_1_callback_called = true;
              ASSERT_TRUE(batch->IsClosed());
              ASSERT_EQ(2, batch->num_tasks());
              EXPECT_EQ(2, batch->task(0).size());
              EXPECT_EQ(4, batch->task(1).size());
            };
        {
          TF_ASSERT_OK_AND_ASSIGN(
              std::shared_ptr<Scheduler> scheduler,
              CreateSharedBatchScheduler(num_batch_threads));

          // Create two queues.

          const size_t input_batch_size_limit = 10;
          const size_t batch_timeout_micros = 1 * 1000 * 1000;  // 1 second
          const size_t max_enqueued_batches = 2;
          const auto queue_options =
              CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                                 batch_timeout_micros, max_enqueued_batches);
          TF_ASSERT_OK_AND_ASSIGN(
              std::unique_ptr<Queue> queue_0,
              CreateQueue(scheduler, queue_options, queue_0_callback));

          TF_ASSERT_OK_AND_ASSIGN(
              std::unique_ptr<Queue> queue_1,
              CreateQueue(scheduler, queue_options, queue_1_callback));

          if (delete_scheduler_early) {
            // Delete our copy of the scheduler. The queues should keep it alive
            // under the covers.
            scheduler = nullptr;
          }

          // Submit tasks to the two queues, and (optionally) remove the queues.
          TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue_0.get()));
          TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue_1.get()));
          TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue_0.get()));
          TF_ASSERT_OK(ScheduleTask(/*task_size=*/4, queue_1.get()));
          if (delete_queue_1_early) {
            queue_1 = nullptr;
          }
          TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue_0.get()));
        }
        EXPECT_TRUE(queue_0_callback_called);
        EXPECT_TRUE(queue_1_callback_called);
      }
    }
  }
}

TEST_P(SharedBatchSchedulerTest,
       CallbackWithTaskVectorOkWithPriorityQueueEnabled) {
  bool queue_0_callback_called = false;
  auto queue_0_callback = [&queue_0_callback_called](
                              std::unique_ptr<Batch<FakeTask>> batch,
                              std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_0_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(3, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(5, batch->task(2).size());
    EXPECT_EQ(0, tasks.size());
  };
  bool queue_1_callback_called = false;
  auto queue_1_callback = [&queue_1_callback_called](
                              std::unique_ptr<Batch<FakeTask>> batch,
                              std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_1_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(2, batch->task(0).size());
    EXPECT_EQ(4, batch->task(1).size());
    EXPECT_EQ(0, tasks.size());
  };
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create two queues.
    const QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue_0,
        CreateQueue(scheduler, queue_options, queue_0_callback));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue_1,
        CreateQueue(scheduler, queue_options, queue_1_callback));

    // Submit tasks to the two queues.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue_0.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue_1.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue_0.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/4, queue_1.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue_0.get()));
  }
  EXPECT_TRUE(queue_0_callback_called);
  EXPECT_TRUE(queue_1_callback_called);
}

TEST_P(SharedBatchSchedulerTest,
       CallbackWithTaskVectorOkWithPriorityQueueDisabled) {
  bool queue_0_callback_called = false;
  auto queue_0_callback = [&queue_0_callback_called](
                              std::unique_ptr<Batch<FakeTask>> batch,
                              std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_0_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(3, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(5, batch->task(2).size());
    EXPECT_EQ(0, tasks.size());
  };
  bool queue_1_callback_called = false;
  auto queue_1_callback = [&queue_1_callback_called](
                              std::unique_ptr<Batch<FakeTask>> batch,
                              std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_1_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(2, batch->task(0).size());
    EXPECT_EQ(4, batch->task(1).size());
    EXPECT_EQ(0, tasks.size());
  };
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create two queues.
    const QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/false);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue_0,
        CreateQueue(scheduler, queue_options, queue_0_callback));
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue_1,
        CreateQueue(scheduler, queue_options, queue_1_callback));

    // Submit tasks to the two queues.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue_0.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue_1.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue_0.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/4, queue_1.get()));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue_0.get()));
  }
  EXPECT_TRUE(queue_0_callback_called);
  EXPECT_TRUE(queue_1_callback_called);
}

// The task in the shared batch scheduler template parameter does not define
// criticality priority queue. It should work as if the priority queue is
// disabled.
TEST_P(
    SharedBatchSchedulerTest,
    CallbackWithTaskVectorOkWithPriorityQueueEnabledWithCriticalitylessTask) {
  bool queue_0_callback_called = false;
  auto queue_0_callback =
      [&queue_0_callback_called](
          std::unique_ptr<Batch<FakeTaskWithoutCriticality>> batch,
          std::vector<std::unique_ptr<FakeTaskWithoutCriticality>> tasks) {
        queue_0_callback_called = true;
        ASSERT_TRUE(batch->IsClosed());
        ASSERT_EQ(3, batch->num_tasks());
        EXPECT_EQ(1, batch->task(0).size());
        EXPECT_EQ(3, batch->task(1).size());
        EXPECT_EQ(5, batch->task(2).size());
        EXPECT_EQ(0, tasks.size());
      };
  bool queue_1_callback_called = false;
  auto queue_1_callback =
      [&queue_1_callback_called](
          std::unique_ptr<Batch<FakeTaskWithoutCriticality>> batch,
          std::vector<std::unique_ptr<FakeTaskWithoutCriticality>> tasks) {
        queue_1_callback_called = true;
        ASSERT_TRUE(batch->IsClosed());
        ASSERT_EQ(2, batch->num_tasks());
        EXPECT_EQ(2, batch->task(0).size());
        EXPECT_EQ(4, batch->task(1).size());
        EXPECT_EQ(0, tasks.size());
      };
  {
    SharedBatchScheduler<FakeTaskWithoutCriticality>::Options options;
    options.num_batch_threads = 3;
    options.env = Env::Default();

    std::shared_ptr<SharedBatchScheduler<FakeTaskWithoutCriticality>>
        shared_batch_scheduler;
    TF_ASSERT_OK(SharedBatchScheduler<FakeTaskWithoutCriticality>::Create(
        options, &shared_batch_scheduler));

    // Create two queues.

    SharedBatchScheduler<FakeTaskWithoutCriticality>::QueueOptions
        queue_options;
    queue_options.input_batch_size_limit = 10;
    queue_options.batch_timeout_micros = 1000 * 1000;
    queue_options.max_enqueued_batches = 2;
    queue_options.enable_large_batch_splitting = enable_input_batch_split();
    queue_options.split_input_task_func =
        [](std::unique_ptr<FakeTaskWithoutCriticality>* input_task,
           int open_batch_remaining_slot, int max_batch_size,
           std::vector<std::unique_ptr<FakeTaskWithoutCriticality>>*
               output_tasks) -> absl::Status {
      std::unique_ptr<FakeTaskWithoutCriticality> owned_input_task =
          std::move(*input_task);
      const int input_task_size = owned_input_task->size();

      const internal::InputSplitMetadata input_split_metadata(
          input_task_size, open_batch_remaining_slot, max_batch_size);

      const absl::FixedArray<int> task_sizes =
          input_split_metadata.task_sizes();
      const int num_batches = task_sizes.size();

      output_tasks->resize(num_batches);
      for (int i = 0; i < num_batches; i++) {
        (*output_tasks)[i] =
            std::make_unique<FakeTaskWithoutCriticality>(task_sizes[i]);
      }

      return absl::OkStatus();
    };
    queue_options.max_execution_batch_size = 10;
    queue_options.enable_priority_queue = true;

    std::unique_ptr<BatchScheduler<FakeTaskWithoutCriticality>> queue_0;
    TF_ASSERT_OK(shared_batch_scheduler->AddQueue(queue_options,
                                                  queue_0_callback, &queue_0));
    std::unique_ptr<BatchScheduler<FakeTaskWithoutCriticality>> queue_1;
    TF_ASSERT_OK(shared_batch_scheduler->AddQueue(queue_options,
                                                  queue_1_callback, &queue_1));

    // Submit tasks to the two queues.
    ScheduleTaskWithoutCriticality(1, queue_0.get());
    ScheduleTaskWithoutCriticality(2, queue_1.get());
    ScheduleTaskWithoutCriticality(3, queue_0.get());
    ScheduleTaskWithoutCriticality(4, queue_1.get());
    ScheduleTaskWithoutCriticality(5, queue_0.get());
  }
  EXPECT_TRUE(queue_0_callback_called);
  EXPECT_TRUE(queue_1_callback_called);
}

TEST_P(SharedBatchSchedulerTest, ObeyBatchSizeConstraint) {
  // Set up a fake clock, which only advances when we explicitly tell it to.
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);
  // Set up a callback that captures the batches' task sizes.
  absl::Mutex mu;
  std::vector<std::vector<size_t>> callback_data;
  absl::Notification all_batches_processed;
  auto callback = [&mu, &callback_data, &all_batches_processed](
                      std::unique_ptr<Batch<FakeTask>> batch) {
    ASSERT_TRUE(batch->IsClosed());
    std::vector<size_t> batch_data;
    batch_data.reserve(batch->num_tasks());
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch_data.push_back(batch->mutable_task(i)->size());
    }
    {
      absl::MutexLock l(mu);
      callback_data.push_back(batch_data);
      if (callback_data.size() == 2) {
        all_batches_processed.Notify();
      }
    }
  };

  // Run a batch scheduler and inject some tasks.
  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/2, &env));

    const size_t input_batch_size_limit = 10;
    const size_t batch_timeout_micros = 10 * 1000;  // 10 milli-seconds
    const size_t max_enqueued_batches = 2;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(
            scheduler,
            CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                               batch_timeout_micros, max_enqueued_batches),
            callback));

    if (enable_input_batch_split()) {
      // First batch.
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get()));

      // Second batch
      // Task spans over first batch and second batch, so contributes two tasks.
      TF_EXPECT_OK(
          ScheduleTask(/*task_size=*/3 /* (3+5) + 3 > 10 */, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    } else {
      // First batch.
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get()));

      // Second batch (due to size overage).
      TF_EXPECT_OK(
          ScheduleTask(/*task_size=*/3 /* (3+5) + 3 > 10 */, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get()));
      // (Empty third batch, since the second batch exactly hit the size limit,
      // which should never get sent to the callback.)
    }

    // Advance clock to trigger batch processing.
    env.AdvanceByMicroseconds(20 * 1000);
    all_batches_processed.WaitForNotification();
    // Expect a certain grouping of the tasks into batches.
    if (enable_input_batch_split()) {
      EXPECT_THAT(
          callback_data,
          ::testing::UnorderedElementsAreArray(std::vector<std::vector<size_t>>{
              std::vector<size_t>{3, 5, 2}, std::vector<size_t>{1, 1, 6, 1}}));
    } else {
      EXPECT_THAT(callback_data,
                  ::testing::UnorderedElementsAreArray(
                      std::vector<std::vector<size_t>>{{3, 5}, {3, 1, 6}}));
    }
    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerTest, ObeysTimeout) {
  // Set up a fake clock, which only advances when we explicitly tell it to.
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed,
        third_batch_processed;
    bool notify_first_batch = false, notify_second_batch = false,
         notify_third_batch = false;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      ASSERT_TRUE(batch->IsClosed());
      if (notify_first_batch && (!first_batch_processed.HasBeenNotified())) {
        first_batch_processed.Notify();
        return;
      }
      if (notify_second_batch && (!second_batch_processed.HasBeenNotified())) {
        second_batch_processed.Notify();
        return;
      }
      if (notify_third_batch && (!third_batch_processed.HasBeenNotified())) {
        third_batch_processed.Notify();
        return;
      }

      EXPECT_TRUE(false) << "Unexpected condition";
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    const size_t input_batch_size_limit = 4;
    const size_t batch_timeout_micros = 10;
    const size_t max_enqueued_batches = 2;
    QueueOptions options =
        CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                           batch_timeout_micros, max_enqueued_batches);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // Create an underfull batch, and ensure that it gets processed when the
    // clock hits the timeout.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    env.AdvanceByMicroseconds(9);
    Env::Default()->SleepForMicroseconds(10 * 1000 /* 10 milliseconds */);
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    notify_first_batch = true;
    env.AdvanceByMicroseconds(1);
    first_batch_processed.WaitForNotification();

    // Start creating a batch, while leaving the clock well below the timeout.
    // Then submit a new task that overflows into the next batch, causing
    // the original batch to close.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get()));
    Env::Default()->SleepForMicroseconds(10 * 1000 /* 10 milliseconds */);
    EXPECT_FALSE(second_batch_processed.HasBeenNotified());
    notify_second_batch = true;
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get()));
    second_batch_processed.WaitForNotification();

    // Allow the third batch to hit its timeout, and ensure it gets closed at
    // the right time.
    env.AdvanceByMicroseconds(9);
    Env::Default()->SleepForMicroseconds(10 * 1000 /* 10 milliseconds */);
    EXPECT_FALSE(third_batch_processed.HasBeenNotified());
    notify_third_batch = true;
    env.AdvanceByMicroseconds(1);
    third_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerTest, ObeysTimeoutWithRealClock) {
  absl::Notification first_batch_processed, second_batch_processed;
  auto callback = [&first_batch_processed, &second_batch_processed](
                      std::unique_ptr<Batch<FakeTask>> batch) {
    ASSERT_TRUE(batch->IsClosed());
    if (batch->size() == 1) {
      first_batch_processed.Notify();
    } else if (batch->size() == 2) {
      second_batch_processed.Notify();
    } else {
      EXPECT_TRUE(false) << "Unexpected batch size";
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/2));

  const size_t input_batch_size_limit = 10;
  const size_t batch_timeout_micros = 100 * 1000;  // 100 milliseconds
  const size_t max_enqueued_batches = 2;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> queue,
      CreateQueue(
          scheduler,
          CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                             batch_timeout_micros, max_enqueued_batches),
          callback));

  // Submit a single task that doesn't fill up the batch.
  // Ensure that it gets processed due to the timeout.
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
  first_batch_processed.WaitForNotification();

  // Do it again.
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get()));
  second_batch_processed.WaitForNotification();
}

TEST_P(SharedBatchSchedulerTest,
       WithZeroTimeoutBatchesScheduledAsSoonAsThreadIsAvailable) {
  // Set up a fake clock, and never advance the time.
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed;
    auto callback = [&first_batch_processed, &second_batch_processed](
                        std::unique_ptr<Batch<FakeTask>> batch) {
      ASSERT_TRUE(batch->IsClosed());
      if (batch->size() == 1) {
        first_batch_processed.Notify();
      } else if (batch->size() == 2) {
        second_batch_processed.Notify();
      } else {
        EXPECT_TRUE(false) << "Unexpected batch size";
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/2, &env));

    // Set a large batch size, so that we don't hit the batch size limit.
    const size_t batch_size_limit = 100;
    // Process a batch as soon as a thread is available.
    const size_t batch_timeout_micros = 0;
    const size_t max_enqueued_batches = 2;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(
            scheduler,
            CreateQueueOptions(batch_size_limit, batch_size_limit,
                               batch_timeout_micros, max_enqueued_batches),
            callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    first_batch_processed.WaitForNotification();
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get()));
    second_batch_processed.WaitForNotification();

    // Shut everything down.
    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerTest, Fairness) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification queue_0_first_batch_scheduled,
        queue_0_first_batch_proceed, queue_0_second_batch_scheduled;
    auto queue_0_callback = [&queue_0_first_batch_scheduled,
                             &queue_0_first_batch_proceed,
                             &queue_0_second_batch_scheduled](
                                std::unique_ptr<Batch<FakeTask>> batch) {
      if (!queue_0_first_batch_scheduled.HasBeenNotified()) {
        queue_0_first_batch_scheduled.Notify();
        queue_0_first_batch_proceed.WaitForNotification();
      } else if (!queue_0_second_batch_scheduled.HasBeenNotified()) {
        queue_0_second_batch_scheduled.Notify();
      }
    };

    absl::Notification queue_1_first_batch_scheduled,
        queue_1_first_batch_proceed;
    auto queue_1_callback =
        [&queue_1_first_batch_scheduled,
         &queue_1_first_batch_proceed](std::unique_ptr<Batch<FakeTask>> batch) {
          queue_1_first_batch_scheduled.Notify();
          queue_1_first_batch_proceed.WaitForNotification();
        };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));
    size_t input_batch_size_limit = 10;
    QueueOptions queue_options = CreateQueueOptions(
        input_batch_size_limit, input_batch_size_limit,
        1 /* batch_timeout_micros */, 100 /* give plenty of room */);
    std::vector<std::unique_ptr<BatchScheduler<FakeTask>>> queues(2);
    TF_EXPECT_OK(
        scheduler->AddQueue(queue_options, queue_0_callback, &queues[0]));
    TF_EXPECT_OK(
        scheduler->AddQueue(queue_options, queue_1_callback, &queues[1]));

    // Enqueue a batch-filling task to queue 0, and wait for it to get
    // scheduled.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queues[0].get()));
    env.AdvanceByMicroseconds(1);
    queue_0_first_batch_scheduled.WaitForNotification();

    // Enqueue two more batch-filling tasks to queue 0.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queues[0].get()));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queues[0].get()));

    // Enqueue one task to queue 1, and then advance the clock so it becomes
    // eligible for scheduling due to the timeout. Ensure that the queue 1 batch
    // gets scheduled before the next queue 0 one.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queues[1].get()));
    env.AdvanceByMicroseconds(1);
    queue_0_first_batch_proceed.Notify();
    queue_1_first_batch_scheduled.WaitForNotification();
    Env::Default()->SleepForMicroseconds(10 * 1000 /* 10 milliseconds */);
    EXPECT_FALSE(queue_0_second_batch_scheduled.HasBeenNotified());

    // Shut everything down.
    queue_1_first_batch_proceed.Notify();
    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerTest, ConstMethods) {
  for (const int max_enqueued_batches : {1, 2, 5}) {
    absl::Notification processing, proceed;
    auto callback = [&processing,
                     &proceed](std::unique_ptr<Batch<FakeTask>> batch) {
      if (!processing.HasBeenNotified()) {
        processing.Notify();
      }
      proceed.WaitForNotification();
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1));

    const size_t input_batch_size_limit = 2;
    const size_t batch_timeout_micros = 0;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(
            scheduler,
            CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                               batch_timeout_micros, max_enqueued_batches),
            callback));

    EXPECT_EQ(2, queue->max_task_size());
    EXPECT_EQ(0, queue->NumEnqueuedTasks());
    EXPECT_EQ(max_enqueued_batches * 2, queue->SchedulingCapacity());

    // Get one batch going on the thread, and keep the thread blocked until
    // we're done testing the maximum queue length.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get()));
    processing.WaitForNotification();
    EXPECT_EQ(0, queue->NumEnqueuedTasks());

    // We should be able to enqueue 'max_enqueued_batches'*2 tasks without
    // issue.
    for (int i = 0; i < max_enqueued_batches; ++i) {
      EXPECT_EQ(i * 2, queue->NumEnqueuedTasks());
      EXPECT_EQ((max_enqueued_batches - i) * 2, queue->SchedulingCapacity());
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
      EXPECT_EQ((i * 2) + 1, queue->NumEnqueuedTasks());
      EXPECT_EQ((max_enqueued_batches - i) * 2 - 1,
                queue->SchedulingCapacity());
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    }
    EXPECT_EQ(max_enqueued_batches * 2, queue->NumEnqueuedTasks());
    EXPECT_EQ(0, queue->SchedulingCapacity());

    // Attempting to enqueue one more task should yield an UNAVAILABLE error.
    EXPECT_THAT(ScheduleTask(/*task_size=*/1, queue.get()),
                absl_testing::StatusIs(
                    error::UNAVAILABLE,
                    HasSubstr("The batch scheduling queue to which this "
                              "task was submitted is full")));

    EXPECT_EQ(max_enqueued_batches * 2, queue->NumEnqueuedTasks());
    EXPECT_EQ(0, queue->SchedulingCapacity());

    proceed.Notify();
  }
}

TEST_P(SharedBatchSchedulerTest, OneFullQueueDoesntBlockOtherQueues) {
  absl::Notification queue_0_processing, queue_0_proceed;
  auto queue_0_callback = [&queue_0_processing, &queue_0_proceed](
                              std::unique_ptr<Batch<FakeTask>> batch) {
    if (!queue_0_processing.HasBeenNotified()) {
      queue_0_processing.Notify();
      queue_0_proceed.WaitForNotification();
    }
  };

  absl::Notification queue_1_first_batch_processed,
      queue_1_second_batch_processed, queue_1_third_batch_processed;
  auto queue_1_callback =
      [&queue_1_first_batch_processed, &queue_1_second_batch_processed,
       &queue_1_third_batch_processed](std::unique_ptr<Batch<FakeTask>> batch) {
        if (batch->size() == 1) {
          queue_1_first_batch_processed.Notify();
        } else if (batch->size() == 2) {
          queue_1_second_batch_processed.Notify();
        } else if (batch->size() == 3) {
          queue_1_third_batch_processed.Notify();
        } else {
          EXPECT_TRUE(false) << "Unexpected batch size";
        }
      };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/2));

  const size_t input_batch_size_limit = 10;
  const size_t batch_timeout_micros = 0;
  const size_t max_enqueued_batches = 2;
  QueueOptions queue_options =
      CreateQueueOptions(input_batch_size_limit, input_batch_size_limit,
                         batch_timeout_micros, max_enqueued_batches);

  std::unique_ptr<BatchScheduler<FakeTask>> queue_0;
  TF_EXPECT_OK(scheduler->AddQueue(queue_options, queue_0_callback, &queue_0));
  std::unique_ptr<BatchScheduler<FakeTask>> queue_1;
  TF_EXPECT_OK(scheduler->AddQueue(queue_options, queue_1_callback, &queue_1));

  // Clog up queue 0.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue_0.get()));
  queue_0_processing.WaitForNotification();
  absl::Status queue_0_status;
  do {
    queue_0_status = ScheduleTask(/*task_size=*/1, queue_0.get());
  } while (queue_0_status.ok());
  EXPECT_EQ(error::UNAVAILABLE, queue_0_status.code());

  // Ensure that queue 1 still behaves normally, and lets us process tasks.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue_1.get()));
  queue_1_first_batch_processed.WaitForNotification();
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue_1.get()));
  queue_1_second_batch_processed.WaitForNotification();
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue_1.get()));
  queue_1_third_batch_processed.WaitForNotification();

  // Let poor queue 0 drain.
  queue_0_proceed.Notify();
}

TEST_P(SharedBatchSchedulerTest, QueueDestructorBlocksUntilAllTasksProcessed) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    int current_batch = 0;
    absl::Notification first_callback_started;
    const int kMaxEnqueuedBatches = 3;
    std::vector<absl::Notification> callback_proceed(kMaxEnqueuedBatches);
    auto callback =
        [&current_batch, &first_callback_started,
         &callback_proceed](std::unique_ptr<Batch<FakeTask>> batch) {
          if (current_batch == 0) {
            first_callback_started.Notify();
          }
          callback_proceed[current_batch].WaitForNotification();
          ++current_batch;
        };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    const size_t batch_size_limit = 10;
    const size_t batch_timeout_micros = 0;
    const size_t max_enqueued_batches = 2;
    QueueOptions queue_options =
        CreateQueueOptions(batch_size_limit, batch_size_limit,
                           batch_timeout_micros, max_enqueued_batches);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, queue_options, callback));

    // Clog up the queue.
    int num_enqueued_batches = 0;
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get()));
    ++num_enqueued_batches;
    env.AdvanceByMicroseconds(1);
    first_callback_started.WaitForNotification();
    for (int i = 0; i < 2; ++i) {
      TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get()));
      ++num_enqueued_batches;
    }
    EXPECT_EQ(kMaxEnqueuedBatches, num_enqueued_batches);
    EXPECT_EQ(error::UNAVAILABLE,
              ScheduleTask(/*task_size=*/10, queue.get()).code());

    // Destroy the queue. The destructor should block until all tasks have been
    // processed.
    absl::Notification destroy_queue_thread_started, queue_destroyed;
    std::unique_ptr<Thread> destroy_queue_thread(Env::Default()->StartThread(
        {}, "DestroyQueueThread",
        [&queue, &destroy_queue_thread_started, &queue_destroyed] {
          destroy_queue_thread_started.Notify();
          queue = nullptr;
          queue_destroyed.Notify();
        }));
    destroy_queue_thread_started.WaitForNotification();
    for (int i = 0; i < num_enqueued_batches; ++i) {
      Env::Default()->SleepForMicroseconds(10 * 1000 /* 10 milliseconds */);
      EXPECT_FALSE(queue_destroyed.HasBeenNotified());
      callback_proceed[i].Notify();
    }

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// Tests that queue configured with zero `max_enqueued_batches` get one queue.
// Note, technically an invalid-argument error should be returned.
// Since existing models (with very low QPS) rely on the rewrite, retain the
// old behavior so such models continue to work.
TEST_P(SharedBatchSchedulerTest, ZeroQueueRewrittenToOneQueue) {
  auto callback = [](std::unique_ptr<Batch<FakeTask>> batch) {
    // do nothing.
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/2));

  const size_t input_batch_size_limit = 10;
  const size_t batch_timeout_micros = 100 * 1000;  // 100 milliseconds
  const size_t max_enqueued_batches = 0;
  std::unique_ptr<Queue> queue;
  if (enable_input_batch_split()) {
    EXPECT_THAT(
        scheduler->AddQueue(tensorflow::serving::CreateQueueOptions(
                                input_batch_size_limit, input_batch_size_limit,
                                batch_timeout_micros, max_enqueued_batches,
                                enable_input_batch_split(), get_split_func()),
                            callback, &queue),
        absl_testing::StatusIs(error::INVALID_ARGUMENT,
                               "max_enqueued_batches must be positive; was 0"));
  } else {
    TF_ASSERT_OK(
        scheduler->AddQueue(tensorflow::serving::CreateQueueOptions(
                                input_batch_size_limit, input_batch_size_limit,
                                batch_timeout_micros, max_enqueued_batches,
                                enable_input_batch_split(), get_split_func()),
                            callback, &queue));
    EXPECT_EQ(queue->SchedulingCapacity(), input_batch_size_limit);
  }
}

TEST_P(SharedBatchSchedulerTest, BatchPaddingPolicyBatchDown) {
  // Set up a fake clock, which only advances when we explicitly tell it to.
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed;
    absl::Notification second_batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      if (!first_batch_processed.HasBeenNotified()) {
        // This is the main expectation of the test.
        //
        // The scheduler should  have trimmed the batch to a smaller allowed
        // size which requires no padding.
        EXPECT_EQ(batch->size(), 2);

        first_batch_processed.Notify();
        return;
      }

      if (!second_batch_processed.HasBeenNotified()) {
        // Leftovers after the first batch.
        EXPECT_EQ(batch->size(), 1);

        second_batch_processed.Notify();
        return;
      }

      ADD_FAILURE() << "Batch callback must not be invoked more than expected";
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options =
        CreateQueueOptions(/* max_execution_batch_size= */ 10,
                           /* input_batch_size_limit= */ 10,
                           /* batch_timeout_micros= */ 10,
                           /* max_enqueued_batches= */ 10);

    // The most interesting option for this test.
    options.allowed_batch_sizes = {1, 2, 4, 8};
    options.batch_padding_policy = kBatchDownPolicy;

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // Schedule some tasks and ensure the scheduler calls the callback after a
    // batch timeout has expired.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get()));
    env.AdvanceByMicroseconds(options.batch_timeout_micros);
    first_batch_processed.WaitForNotification();

    // Ensure the scheduler correctly updates the starting time of the new
    // batch. We should only wait 2/3 of the batch timeout now.
    auto new_batch_timeout_micros = options.batch_timeout_micros * 2 / 3;
    env.AdvanceByMicroseconds(new_batch_timeout_micros - 1);
    EXPECT_FALSE(second_batch_processed.WaitForNotificationWithTimeout(
        absl::Milliseconds(10)));
    env.AdvanceByMicroseconds(1);
    second_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// TODO(b/161857471):
// Add test coverage when input-split and no-split returns differently.
INSTANTIATE_TEST_SUITE_P(Parameter, SharedBatchSchedulerTest,
                         ::testing::Bool());

class SharedBatchSchedulerPriorityTest
    : public ::testing::TestWithParam<
          std::tuple<bool, MixedPriorityBatchingPolicy>>,
      public SharedBatchSchedulerTestBase {
 protected:
  bool enable_input_batch_split() const override {
    return std::get<0>(GetParam());
  }

  MixedPriorityBatchingPolicy mixed_priority_batching_policy() const {
    return std::get<1>(GetParam());
  }
};

TEST_P(SharedBatchSchedulerPriorityTest,
       InvalidLowPriorityTaskWithPriorityQueueEnabled) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_called = true;
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/100, /*input_batch_size_limit=*/100,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 1;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 1;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        mixed_priority_batching_policy();
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    EXPECT_THAT(
        ScheduleTask(/*task_size=*/10, queue.get(),
                     tsl::criticality::Criticality::kSheddablePlus),
        absl_testing::StatusIs(
            absl::StatusCode::kUnavailable,
            HasSubstr(
                "The low priority task queue to which this task was submitted "
                "has max_execution_batch_size=1 and the task size is 10")));
  }
  EXPECT_FALSE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityTest,
       InvalidLowPriorityTaskWithQueueFullWithPriorityQueueEnabledNew) {
  absl::Notification processing, proceed;
  auto queue_callback = [&processing, &proceed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    if (!processing.HasBeenNotified()) {
      processing.Notify();
    }
    proceed.WaitForNotification();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions queue_options = CreateQueueOptions(
      /*max_execution_batch_size=*/100, /*input_batch_size_limit=*/100,
      /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
      /*enable_priority_queue=*/true);
  queue_options.low_priority_queue_options.max_execution_batch_size = 10;
  queue_options.low_priority_queue_options.batch_timeout_micros =
      1 * 1000 * 1000;
  queue_options.low_priority_queue_options.input_batch_size_limit = 10;
  queue_options.low_priority_queue_options.max_enqueued_batches = 2;
  queue_options.mixed_priority_batching_policy =
      mixed_priority_batching_policy();
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> queue,
      CreateQueue(scheduler, queue_options, queue_callback));

  // Schedule one task and block the thread.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));
  processing.WaitForNotification();
  EXPECT_EQ(0, queue->NumEnqueuedTasks());

  // Adding tasks up to size 20 should be fine.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kSheddablePlus));
  EXPECT_EQ(1, queue->NumEnqueuedTasks());
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kSheddablePlus));
  EXPECT_EQ(2, queue->NumEnqueuedTasks());

  // Adding one more task should result in an error.
  EXPECT_THAT(
      ScheduleTask(/*task_size=*/1, queue.get(),
                   tsl::criticality::Criticality::kSheddablePlus),
      absl_testing::StatusIs(
          absl::StatusCode::kUnavailable,
          HasSubstr("The low priority task queue to which this task was "
                    "submitted does not have the capacity to handle this task; "
                    "currently the low priority queue has 20 tasks enqueued "
                    "and the submitted task size is 1 while "
                    "max_enqueued_batches=2 and max_execution_batch_size=10")));

  // Unblock the thread.
  proceed.Notify();
}

TEST_P(SharedBatchSchedulerPriorityTest,
       CallbackWithTaskVectorOkWithPriorityQueueDisabledWithPrioritySet) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(3, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(5, batch->task(2).size());
    EXPECT_EQ(0, tasks.size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue disabled.
    const QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/false);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityTest,
       LowPriorityTaskOnlyAtMaxBatchSizeWithPriorityQueueEnabled) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(3, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(5, batch->task(2).size());
    EXPECT_TRUE(tasks.empty());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/100, /*input_batch_size_limit=*/100,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 9;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        mixed_priority_batching_policy();
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit low priority tasks to fill up the max batch size.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kSheddablePlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddablePlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityTest,
       LowPriorityTaskOnlyAtTimeoutWithPriorityQueueEnabled) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(3, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(5, batch->task(2).size());
    EXPECT_TRUE(tasks.empty());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/100, /*input_batch_size_limit=*/100,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 20;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        mixed_priority_batching_policy();
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit low priority tasks that wouldn't fill up the max batch size, but
    // they should still be scheduled due to timeout.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kSheddablePlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddablePlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

// Lazy split is to be removed. The mixed priority batching is only supported
// when the lazy split is not enabled.
INSTANTIATE_TEST_SUITE_P(
    Parameter, SharedBatchSchedulerPriorityTest,
    ::testing::Values(
        std::make_tuple(
            /*enable_input_batch_split=*/true,
            MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize),
        std::make_tuple(/*enable_input_batch_split=*/true,
                        MixedPriorityBatchingPolicy::
                            kLowPriorityPaddingWithNextAllowedBatchSize),
        std::make_tuple(
            /*enable_input_batch_split=*/false,
            MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize),
        std::make_tuple(/*enable_input_batch_split=*/false,
                        MixedPriorityBatchingPolicy::
                            kLowPriorityPaddingWithNextAllowedBatchSize),
        std::make_tuple(
            /*enable_input_batch_split=*/false,
            MixedPriorityBatchingPolicy::kPriorityIsolation),
        std::make_tuple(/*enable_input_batch_split=*/false,
                        MixedPriorityBatchingPolicy::kPriorityIsolation),
        std::make_tuple(/*enable_input_batch_split=*/false,
                        MixedPriorityBatchingPolicy::kPriorityMerge),
        std::make_tuple(/*enable_input_batch_split=*/true,
                        MixedPriorityBatchingPolicy::kPriorityMerge)));

using SharedBatchSchedulerPriorityPolicyTest = SharedBatchSchedulerTest;

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       HighPriorityBatchPaddedUptoMaxBatchSize) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    // Skip if this was called already, which is the low priority task only
    // batch case.
    if (queue_callback_called) return;

    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(2, tasks.size());
    EXPECT_EQ(3, tasks[0]->size());
    EXPECT_EQ(3, tasks[1]->size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue. The high priority batch is padded by the low
    // priority tasks only up to 10, which is the max batch size.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       HighPriorityBatchPaddedUptoMaxAvailableBatchSize) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(1, tasks.size());
    EXPECT_EQ(3, tasks[0]->size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue. The high priority batch is padded by the low
    // priority tasks only up to 7, since there is no more available low
    // priority task.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       HighPriorityBatchPaddedUptoNextAllowedBatchSize) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    // Skip if this was called already, which is the low priority task only
    // batch case.
    if (queue_callback_called) return;

    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(2, tasks.size());
    EXPECT_EQ(2, tasks[0]->size());
    EXPECT_EQ(2, tasks[1]->size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.allowed_batch_sizes = {2, 8, 16};
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy = MixedPriorityBatchingPolicy::
        kLowPriorityPaddingWithNextAllowedBatchSize;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue. The high priority batch is padded by the low
    // priority tasks only up to 8, which is the next allowed batch size.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       HighPriorityBatchNotPaddedWhenAllowedBatchSizeMissing) {
  bool queue_callback_called = false;
  auto queue_callback = [&queue_callback_called](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    // Skip if this was called already, which is the low priority task only
    // batch case.
    if (queue_callback_called) return;

    queue_callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
    EXPECT_EQ(0, tasks.size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy = MixedPriorityBatchingPolicy::
        kLowPriorityPaddingWithNextAllowedBatchSize;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue. The high priority batch is padded by the low
    // priority tasks up to 10, which is the max batch size because the allowed
    // batch sizes are missing.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_TRUE(queue_callback_called);
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       HighPriorityBatchNotPaddedWithLowPriorityTasks) {
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    // The first batch must be high priority only batch.
    if (queue_callback_counter++ == 0) {
      ASSERT_TRUE(batch->IsClosed());
      ASSERT_EQ(2, batch->num_tasks());
      EXPECT_EQ(1, batch->task(0).size());
      EXPECT_EQ(3, batch->task(1).size());
      return;
    }

    // The next batch must be the low priority only batch.
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(3, batch->task(0).size());
    EXPECT_EQ(3, batch->task(1).size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/3));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityIsolation;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    // Submit tasks to the queue. The high priority batch and the low priority
    // batch are scheduled separately.
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
  }
  EXPECT_EQ(queue_callback_counter, 2);
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedLowPriorityTimeout) {
  // With the kPriorityMerge strategy, a pure low priority batch can be
  // scheduled after the timeout has elapsed.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter, &first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(1, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(queue_callback_counter, 1);
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    env.AdvanceByMicroseconds(2 * 1000 * 1000);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedHighPriorityTimeout) {
  // With the kPriorityMerge strategy, a pure high priority batch can be
  // scheduled after the timeout has elapsed.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter, &first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(1, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(queue_callback_counter, 1);
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    env.AdvanceByMicroseconds(2 * 1000 * 1000);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedLowPriorityCompleteBatch) {
  // With the kPriorityMerge strategy, a pure low priority batch can be
  // scheduled immediately if the max_execution_batch_size is hit.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  auto queue_callback = [&first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(1, batch->num_tasks());
    EXPECT_EQ(10, batch->task(0).size());
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    // NOTE: The fake env clock is not advanced.
    first_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedHighPriorityCompleteBatch) {
  // With the kPriorityMerge strategy, a pure high priority batch can be
  // scheduled immediately if the max_execution_batch_size is hit.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  auto queue_callback = [&first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(1, batch->num_tasks());
    EXPECT_EQ(10, batch->task(0).size());
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    // NOTE: The fake env clock is not advanced.
    first_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedMixedPriorityBatchAfterHighPriorityTimeout) {
  // With the kPriorityMerge strategy, if there are both low and high priority
  // tasks, the timeout will be measured from the earliest task (in this case a
  // low priority task). After the timeout elapsed the high and low pri tasks
  // will be concatenated together.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter, &first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(2, batch->num_tasks());
    EXPECT_EQ(3, batch->task(0).size());  // High pri task
    EXPECT_EQ(2, batch->task(1).size());  // Low pri task
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    env.AdvanceByMicroseconds(500 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    env.AdvanceByMicroseconds(1000 * 1000);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedMixedPriorityBatchAfterLowPriorityTimeout) {
  // With the kPriorityMerge strategy, if there are both low and high priority
  // tasks, the timeout will be measured from the earliest task (in this case a
  // low priority task). After the timeout elapsed the high and low pri tasks
  // will be concatenated together.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter, &first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(2, batch->num_tasks());
    EXPECT_EQ(3, batch->task(0).size());  // High pri task
    EXPECT_EQ(2, batch->task(1).size());  // Low pri task
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(500 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    env.AdvanceByMicroseconds(1000 * 1000);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedMixedPriorityBatchTimeoutBoundaryRace) {
  // Verifies that when the clock advances across the batch timeout boundary
  // during ScheduleBatch(), the open batch is not closed and scheduled without
  // first merging eligible low-priority tasks under kPriorityMerge.
  class SteppingClockEnv : public EnvWrapper {
   public:
    explicit SteppingClockEnv(test_util::FakeClockEnv* fake_clock_env)
        : EnvWrapper(fake_clock_env), fake_clock_env_(fake_clock_env) {}

    void SetStepOnNowMicros(int step_micros) {
      step_micros_.store(step_micros, std::memory_order_relaxed);
    }

    uint64_t NowMicros() const override {
      const uint64_t now = fake_clock_env_->NowMicros();
      const int step = step_micros_.load(std::memory_order_relaxed);
      if (step > 0) {
        fake_clock_env_->AdvanceByMicroseconds(step);
      }
      return now;
    }

   private:
    test_util::FakeClockEnv* const fake_clock_env_;
    std::atomic<int> step_micros_{0};
  };

  test_util::FakeClockEnv env(Env::Default());
  SteppingClockEnv stepping_env(&env);
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [&queue_callback_counter, &first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    EXPECT_TRUE(batch->IsClosed());
    if (queue_callback_counter == 1) {
      EXPECT_EQ(2, batch->num_tasks());
      if (batch->num_tasks() == 2) {
        EXPECT_EQ(3, batch->task(0).size());  // High pri task
        EXPECT_EQ(2, batch->task(1).size());  // Low pri task
      }
      first_batch_processed.Notify();
    }
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &stepping_env, /*rank_queues=*/false,
            /*use_global_scheduler=*/false,
            /*batch_threads_startup_delay_micros=*/999 * 1000));
    env.BlockUntilThreadsAsleep(1);

    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(500 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    // Wake the batch thread at t = 999,998 us, 2 us before the 1 s timeout
    // measured from the low priority task at t = 0. Each NowMicros() read
    // then advances the clock by 1 us. PeriodicFunction::RunLoop consumes
    // one read on wake, so the first schedulability check lands at
    // 999,999 us and the next read lands on the boundary. Before the fix,
    // the pad check and the close check straddled the boundary and closed
    // the batch without the low priority task.
    stepping_env.SetStepOnNowMicros(1);
    env.AdvanceByMicroseconds(499 * 1000 + 998);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedMixedPriorityCompleteBatch) {
  // With the kPriorityMerge strategy, if there are enough of low + high
  // priority inputs to form a complete batch, it will be scheduled immediately.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  auto queue_callback = [&first_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(3, batch->num_tasks());
    EXPECT_EQ(5, batch->task(0).size());  // High pri task
    EXPECT_EQ(2, batch->task(1).size());  // Low pri task
    EXPECT_EQ(3, batch->task(2).size());  // Low pri task
    EXPECT_FALSE(first_batch_processed.HasBeenNotified());
    first_batch_processed.Notify();
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    first_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedMixedPriorityBatchSplitting) {
  // With the kPriorityMerge strategy, if there are too many low and high
  // priority inputs, the high priority tasks and part of the low pri tasks will
  // be scheduled immediately and the remaining low pri tasks overflowing the
  // max execution batch size will be scheduled later.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed, second_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback = [this, &queue_callback_counter, &first_batch_processed,
                         &second_batch_processed](
                            std::unique_ptr<Batch<FakeTask>> batch,
                            std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());
    EXPECT_LE(queue_callback_counter, 2);

    if (enable_input_batch_split()) {
      if (queue_callback_counter == 1) {
        EXPECT_EQ(2, batch->num_tasks());
        EXPECT_EQ(6, batch->task(0).size());  // High pri task
        EXPECT_EQ(4, batch->task(1).size());  // Low pri task (batch split)
        first_batch_processed.Notify();
      }

      if (queue_callback_counter == 2) {
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(3, batch->task(0).size());  // Low pri remainder
        second_batch_processed.Notify();
      }
    } else {
      if (queue_callback_counter == 1) {
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(6, batch->task(0).size());  // High pri task
        first_batch_processed.Notify();
      }

      if (queue_callback_counter == 2) {
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(7, batch->task(0).size());  // Low pri remainder
        second_batch_processed.Notify();
      }
    }
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, queue_options, queue_callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/7, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    env.AdvanceByMicroseconds(2 * 1000 * 1000);
    second_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 2);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       PriorityMergedRankingMultipleQueues) {
  // Testing that kPriorityMerge strategy + rank_queues when combined will total
  // order the processing of batches.

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  /*
  Total ordering will be:
  - Queue 3 (high pri, time = 3)
  - Queue 4 (high + low pri, time = 4)
  - Queue 2 (low pri, time = 1)
  - Queue 1 (low pri, time = 2)
  */
  absl::Notification last_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback1 = [&queue_callback_counter, &last_batch_processed](
                             std::unique_ptr<Batch<FakeTask>> batch,
                             std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    EXPECT_TRUE(batch->IsClosed());

    EXPECT_EQ(queue_callback_counter, 4);
    EXPECT_EQ(1, batch->num_tasks());
    EXPECT_EQ(5, batch->task(0).size());
    last_batch_processed.Notify();
  };

  auto queue_callback2 = [&queue_callback_counter](
                             std::unique_ptr<Batch<FakeTask>> batch,
                             std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());

    EXPECT_EQ(queue_callback_counter, 3);
    ASSERT_EQ(1, batch->num_tasks());
    EXPECT_EQ(4, batch->task(0).size());
  };

  auto queue_callback3 = [&queue_callback_counter](
                             std::unique_ptr<Batch<FakeTask>> batch,
                             std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());

    EXPECT_EQ(queue_callback_counter, 1);
    ASSERT_EQ(1, batch->num_tasks());
    EXPECT_EQ(6, batch->task(0).size());
  };

  auto queue_callback4 = [&queue_callback_counter](
                             std::unique_ptr<Batch<FakeTask>> batch,
                             std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());

    EXPECT_EQ(queue_callback_counter, 2);
    ASSERT_EQ(2, batch->num_tasks());
    EXPECT_EQ(1, batch->task(0).size());
    EXPECT_EQ(2, batch->task(1).size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env, /*rank_queues=*/true));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue1,
        CreateQueue(scheduler, queue_options, queue_callback1));

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue2,
        CreateQueue(scheduler, queue_options, queue_callback2));

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue3,
        CreateQueue(scheduler, queue_options, queue_callback3));

    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue4,
        CreateQueue(scheduler, queue_options, queue_callback4));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/4, queue2.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue1.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue3.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    env.AdvanceByMicroseconds(1 * 1000);

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue4.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/2, queue4.get(),
                              tsl::criticality::Criticality::kSheddable));
    env.AdvanceByMicroseconds(1 * 1000);

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    env.AdvanceByMicroseconds(2 * 1000 * 1000);
    last_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 4);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest, PriorityMergedRankingFullBatch) {
  // Testing that kPriorityMerge strategy + rank_queues when there is >=1 full
  // batches (so PeekBatchPriority() shouldn't just look at the last partially
  // full one).

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  absl::Notification first_batch_processed;
  int queue_callback_counter = 0;
  auto queue_callback1 = [&queue_callback_counter, &first_batch_processed](
                             std::unique_ptr<Batch<FakeTask>> batch,
                             std::vector<std::unique_ptr<FakeTask>> tasks) {
    queue_callback_counter++;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(1, batch->num_tasks());
    EXPECT_EQ(queue_callback_counter == 1 ? 10 : 1, batch->task(0).size());
    if (queue_callback_counter == 1) {
      first_batch_processed.Notify();
    }
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env, /*rank_queues=*/true));

    // Create a queue with the priority queue enabled.
    QueueOptions queue_options = CreateQueueOptions(
        /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
        /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2,
        /*enable_priority_queue=*/true);
    queue_options.low_priority_queue_options.max_execution_batch_size = 10;
    queue_options.low_priority_queue_options.batch_timeout_micros =
        1 * 1000 * 1000;
    queue_options.low_priority_queue_options.input_batch_size_limit = 10;
    queue_options.low_priority_queue_options.max_enqueued_batches = 2;
    queue_options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kPriorityMerge;
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue1,
        CreateQueue(scheduler, queue_options, queue_callback1));

    Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);
    EXPECT_EQ(queue_callback_counter, 0);

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue1.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue1.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    first_batch_processed.WaitForNotification();
    EXPECT_EQ(queue_callback_counter, 1);

    start_teardown.Notify();
  }

  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityPolicyTest,
       ReuseGlobalSchedulerAcrossCreations) {
  Scheduler* scheduler_ptr = nullptr;

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler1,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, Env::Default(),
                                   /*rank_queues=*/false,
                                   /*use_global_scheduler=*/true));

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler2,
        CreateSharedBatchScheduler(/*num_batch_threads=*/2, Env::Default(),
                                   /*rank_queues=*/false,
                                   /*use_global_scheduler=*/true));

    scheduler_ptr = scheduler1.get();

    EXPECT_EQ(scheduler1.get(), scheduler2.get());
  }

  // Allow time for any async destruction to complete.
  Env::Default()->SleepForMicroseconds(100 * 1000 /* 100ms */);

  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Scheduler> scheduler3,
      CreateSharedBatchScheduler(/*num_batch_threads=*/3, Env::Default(),
                                 /*rank_queues=*/false,
                                 /*use_global_scheduler=*/true));
  EXPECT_EQ(scheduler_ptr, scheduler3.get());

  // Attempt to create a queue. If this crashes then the global scheduler was
  // incorrectly destroyed.
  QueueOptions queue_options = CreateQueueOptions(
      /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
      /*batch_timeout_micros=*/1 * 1000 * 1000, /*max_enqueued_batches=*/2);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> queue1,
      CreateQueue(scheduler3, queue_options,
                  [](std::unique_ptr<Batch<FakeTask>>,
                     std::vector<std::unique_ptr<FakeTask>>) {}));

  // Future use_global_scheduler=false calls should continue to create distinct
  // schedulers.
  TF_ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Scheduler> scheduler4,
      CreateSharedBatchScheduler(
          /*num_batch_threads=*/4, Env::Default(), /*rank_queues=*/false,
          /*use_global_scheduler=*/false));
  EXPECT_NE(scheduler_ptr, scheduler4.get());
}

// Lazy split is to be removed. The mixed priority batching is only supported
// when the lazy split is not enabled.
INSTANTIATE_TEST_SUITE_P(Parameter, SharedBatchSchedulerPriorityPolicyTest,
                         ::testing::Bool());

#ifdef PLATFORM_GOOGLE
// This benchmark relies on https://github.com/google/benchmark features,
// (in particular, `Benchmark::ThreadRange`) not available in open-sourced TF
//  codebase.

static std::vector<std::unique_ptr<Queue>>* queues =
    new std::vector<std::unique_ptr<Queue>>();

// Store queue labels, which are used to label benchmark results.
static std::vector<std::string>* queue_labels = new std::vector<std::string>();

// Create queues and add them to `queues` to keep them alive.
// Adds labels in `queue_labels`.
void CreateQueues() {
  // The split function is guaranteed (in the context of test) to process task
  // of size one, so it adds `input_task` into `output_tasks` directly, and
  // simulates a computation that takes some cpu cycles and time to complete.
  auto split_func_for_size_one_task =
      [](std::unique_ptr<FakeTask>* input_task, int open_batch_remaining_slot,
         int max_batch_size,
         std::vector<std::unique_ptr<FakeTask>>* output_tasks) -> absl::Status {
    output_tasks->push_back(std::move(*input_task));

    absl::Notification notify;
    std::thread busy_waiter([&] {
      while (!notify.HasBeenNotified()) {
      }
    });

    std::thread notifier([&] {
      Env::Default()->SleepForMicroseconds(1);
      notify.Notify();
    });
    busy_waiter.join();
    notifier.join();
    return absl::OkStatus();
  };

  internal::Queue<FakeTask>::ProcessBatchCallback process_batch_callback =
      [](std::unique_ptr<Batch<FakeTask>> task) {
        // process_batch_callback is supposed to take ownership of `task`.
        // do nothing since `task` will be freed up when the callback returns.
      };
  const size_t max_execution_batch_size = 64;
  const size_t input_batch_size_limit = 128;
  const size_t batch_timeout_micros = 10;
  // Each queue has its own shared-batch-scheduler with the same parameter, so
  // scheduling behavior are approximately the same.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler1,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/5));
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler2,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/5));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> queue1,
      CreateQueue(scheduler1,
                  CreateQueueOptions(
                      max_execution_batch_size, input_batch_size_limit,
                      batch_timeout_micros, INT_MAX /* unbounded queue */,
                      true /* enable_large_batch_splitting */,
                      split_func_for_size_one_task),
                  process_batch_callback));
  queues->push_back(std::move(queue1));
  queue_labels->push_back(std::string("EagerSplit"));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> queue2,
      CreateQueue(
          scheduler2,
          CreateQueueOptions(
              max_execution_batch_size, input_batch_size_limit,
              batch_timeout_micros, INT_MAX /* unbounded queue */,
              false /* enable_large_batch_splitting */, nullptr /* no func */),
          process_batch_callback));
  queues->push_back(std::move(queue2));
  queue_labels->push_back(std::string("NoSplit"));
}

void BM_QueueSchedule(::testing::benchmark::State& state) {
  static absl::once_flag once;
  absl::call_once(once, []() { CreateQueues(); });

  const int queue_index = state.range(1);
  Queue* queue = (*queues)[queue_index].get();

  const std::string label =
      absl::StrCat(state.threads(), "-Threads", (*queue_labels)[queue_index]);
  state.SetLabel(label);
  for (auto s : state) {
    for (int i = 0; i < state.range(0); i++) {
      auto batch_task = std::make_unique<FakeTask>(1);

      auto status = queue->Schedule(&batch_task);
      tensorflow::testing::DoNotOptimize(status);
    }
  }
}

BENCHMARK(BM_QueueSchedule)->Apply([](benchmark::internal::Benchmark* b) {
  const int smt = tensorflow::port::CPUIDNumSMT();
  // CPUIDNumSMT() returns 0 on non-x86 architectures (such as Arm) or when SMT
  // detection is unsupported. Default to 1 in that case.
  const int max_threads =
      std::max(1, port::NumSchedulableCPUs() * (smt > 0 ? smt : 1));
  b->ThreadRange(1, max_threads);

  for (int queue_index : {0, 1, 2}) {
    b->ArgPair(10000, queue_index);
  }
});

#endif  // PLATFORM_GOOGLE

class SharedBatchSchedulerPriorityAwareTest
    : public ::testing::TestWithParam<bool>,
      public SharedBatchSchedulerTestBase {
 protected:
  bool enable_input_batch_split() const override { return GetParam(); }

  QueueOptions CreatePriorityAwareQueueOptions(
      size_t max_execution_batch_size, size_t batch_timeout_micros,
      size_t max_queue_depth, bool enable_task_resplit = false) {
    QueueOptions options;
    options.enable_priority_aware_batch_scheduler = true;
    options.max_execution_batch_size = max_execution_batch_size;
    options.input_batch_size_limit = max_execution_batch_size;
    options.batch_timeout_micros = batch_timeout_micros;
    options.priority_aware_scheduler_options.max_queue_depth = max_queue_depth;
    options.priority_aware_scheduler_options.enable_task_resplit =
        enable_task_resplit;
    options.enable_large_batch_splitting = enable_input_batch_split();
    if (enable_input_batch_split()) {
      options.split_input_task_func = get_split_func();
      options.input_batch_size_limit = max_execution_batch_size * 10;
    }
    options.batch_padding_policy = kPadUpPolicy;
    options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    return options;
  }
};

TEST_P(SharedBatchSchedulerPriorityAwareTest, InvalidOptions) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  std::map<tsl::criticality::Criticality, size_t> queue_sizes;
  queue_sizes[tsl::criticality::Criticality::kCritical] = 2;

  // Test missing queue sizes
  {
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10, /*batch_timeout_micros=*/1000,
        /*max_queue_depth=*/2);
    options.priority_aware_scheduler_options.max_queue_depth = 0;

    std::unique_ptr<BatchScheduler<FakeTask>> queue;
    auto status = scheduler->AddQueue(options, [](auto) {}, &queue);
    EXPECT_FALSE(status.ok());
  }

  // Test negative criticality_batch_timeout_micros
  {
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10, /*batch_timeout_micros=*/1000,
        /*max_queue_depth=*/2);
    options.priority_aware_scheduler_options
        .criticality_batch_timeout_micros = {
        {tsl::criticality::Criticality::kCriticalPlus, 1000},
        {tsl::criticality::Criticality::kCritical, -2000}};  // Negative element

    std::unique_ptr<BatchScheduler<FakeTask>> queue;
    auto status = scheduler->AddQueue(options, [](auto) {}, &queue);
    EXPECT_FALSE(status.ok());
    EXPECT_THAT(status.message(),
                HasSubstr("criticality_batch_timeout_micros must contain "
                          "nonnegative values"));
  }
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, ValidOptions) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  std::map<tsl::criticality::Criticality, size_t> queue_sizes;
  queue_sizes[tsl::criticality::Criticality::kCritical] = 2;

  {
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10, /*batch_timeout_micros=*/1000,
        /*max_queue_depth=*/2);

    options.batch_padding_policy = kPadUpPolicy;
    options.disable_padding = false;
    options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;

    std::unique_ptr<BatchScheduler<FakeTask>> queue;
    auto status = scheduler->AddQueue(options, [](auto) {}, &queue);
    EXPECT_TRUE(status.ok());
  }

  // Non-kPadUpPolicy padding policy is valid with one allowed batch size.
  {
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10, /*batch_timeout_micros=*/1000,
        /*max_queue_depth=*/2);

    options.batch_padding_policy = kBatchDownPolicy;
    options.disable_padding = false;
    options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    options.allowed_batch_sizes = {10};

    std::unique_ptr<BatchScheduler<FakeTask>> queue;
    auto status = scheduler->AddQueue(options, [](auto) {}, &queue);
    EXPECT_TRUE(status.ok());
  }

  // Non-kPadUpPolicy padding policy is valid with one allowed batch size.
  {
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10, /*batch_timeout_micros=*/1000,
        /*max_queue_depth=*/2);

    options.batch_padding_policy = kMinimizeTpuCostPerRequestPolicy;
    options.disable_padding = false;
    options.mixed_priority_batching_policy =
        MixedPriorityBatchingPolicy::kLowPriorityPaddingWithMaxBatchSize;
    options.allowed_batch_sizes = {10};

    std::unique_ptr<BatchScheduler<FakeTask>> queue;
    auto status = scheduler->AddQueue(options, [](auto) {}, &queue);
    EXPECT_TRUE(status.ok());
  }
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, BasicScheduling) {
  bool callback_called = false;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    callback_called = true;
    ASSERT_TRUE(batch->IsClosed());
    ASSERT_EQ(1, batch->num_tasks());
    EXPECT_EQ(10, batch->task(0).size());
  };

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/10);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_ASSERT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                              tsl::criticality::Criticality::kCritical));
  }
  EXPECT_TRUE(callback_called);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, BasicSchedulingWithNotification) {
  absl::Notification processed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(1, batch->num_tasks());
    EXPECT_EQ(10, batch->task(0).size());
    processed.Notify();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/10);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  TF_ASSERT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kCritical));

  processed.WaitForNotification();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, InvalidTaskSize) {
  QueueOptions options =
      CreatePriorityAwareQueueOptions(10, 1000, /*max_queue_depth=*/2);

  // Input batch size limit is 10 if splitting is disabled, 100 if enabled.

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, [](auto) {}));

  size_t task_size = options.input_batch_size_limit + 1;
  std::string expected_error = "Task size " + std::to_string(task_size) +
                               " is larger than maximum input batch size " +
                               std::to_string(options.input_batch_size_limit);

  EXPECT_THAT(ScheduleTask(task_size, queue.get(),
                           tsl::criticality::Criticality::kCritical),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr(expected_error)));
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, SchedulingAtMaxBatchSize) {
  absl::Notification processed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(2, batch->num_tasks());
    EXPECT_EQ(5, batch->task(0).size());
    EXPECT_EQ(5, batch->task(1).size());
    processed.Notify();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  // Set a large timeout to ensure the batch is scheduled due to size, not
  // timeout.
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/20 * 1000 * 1000, /*max_queue_depth=*/10);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCritical));

  EXPECT_TRUE(processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, SchedulingAtTimeout) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      EXPECT_TRUE(batch->IsClosed());
      EXPECT_EQ(2, batch->num_tasks());
      EXPECT_EQ(5, batch->task(0).size());
      EXPECT_EQ(4, batch->task(1).size());
      processed.Notify();
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_ASSERT_OK(ScheduleTask(/*task_size=*/4, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(processed.WaitForNotificationWithTimeout(absl::Seconds(5)));

    // Notify start_teardown to start the thread that advances time, which is
    // needed for SharedBatchScheduler destructor to complete.
    start_teardown.Notify();
  }
  // Notify stop_teardown to stop the thread.
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, PerCriticalityTimeout) {
  // Part 1: C+ triggers timeout after hitting C+ specific batch timeout.
  {
    test_util::FakeClockEnv env(Env::Default());
    absl::Notification start_teardown, stop_teardown;
    std::unique_ptr<Thread> teardown_thread =
        CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

    {
      absl::Notification processed;
      auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
        EXPECT_TRUE(batch->IsClosed());
        EXPECT_EQ(2, batch->num_tasks());
        EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                  batch->task(0).criticality());
        EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                  batch->task(1).criticality());
        processed.Notify();
      };

      TF_ASSERT_OK_AND_ASSIGN(
          std::shared_ptr<Scheduler> scheduler,
          CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

      QueueOptions options = CreatePriorityAwareQueueOptions(
          /*max_execution_batch_size=*/10,
          /*batch_timeout_micros=*/120, /*max_queue_depth=*/10);

      // Set per-criticality timeouts. kCriticalPlus has a very small timeout.
      options.priority_aware_scheduler_options
          .criticality_batch_timeout_micros = {
          {tsl::criticality::Criticality::kCriticalPlus, 100},
          {tsl::criticality::Criticality::kCritical, 5000},
          {tsl::criticality::Criticality::kSheddablePlus, 5000},
          {tsl::criticality::Criticality::kSheddable, 5000}};

      TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                              CreateQueue(scheduler, options, callback));

      // Schedule an S task (starts at time 0).
      TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                                tsl::criticality::Criticality::kSheddable));

      // Advance time by slightly less than 100.
      env.AdvanceByMicroseconds(99);

      // Schedule a C+ task (starts at time 99).
      TF_ASSERT_OK(ScheduleTask(/*task_size=*/4, queue.get(),
                                tsl::criticality::Criticality::kCriticalPlus));

      // Advance time by 50. Total time 149.
      // S age: 149. C+ age: 50.
      env.AdvanceByMicroseconds(50);

      // Should NOT have timed out yet; the S request has crossed the default
      // timeout, but has not hit the S specific timeout.
      EXPECT_FALSE(
          processed.WaitForNotificationWithTimeout(absl::Milliseconds(100)));

      // Advance time by 51. Total time 200.
      // Sheddable age: 200. CriticalPlus age: 101.
      env.AdvanceByMicroseconds(51);

      // C+ request has hit the timeout. The scheduler should fire a batch.
      EXPECT_TRUE(processed.WaitForNotificationWithTimeout(absl::Seconds(5)));

      start_teardown.Notify();
    }
    stop_teardown.Notify();
  }

  // Part 2: S triggers timeout only after hitting S specific batch timeout.
  {
    test_util::FakeClockEnv env(Env::Default());
    absl::Notification start_teardown, stop_teardown;
    std::unique_ptr<Thread> teardown_thread =
        CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

    {
      absl::Notification processed;
      auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
        EXPECT_TRUE(batch->IsClosed());
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                  batch->task(0).criticality());
        processed.Notify();
      };

      TF_ASSERT_OK_AND_ASSIGN(
          std::shared_ptr<Scheduler> scheduler,
          CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

      QueueOptions options = CreatePriorityAwareQueueOptions(
          /*max_execution_batch_size=*/10,
          /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);

      // Set per-criticality timeouts.
      options.priority_aware_scheduler_options
          .criticality_batch_timeout_micros = {
          {tsl::criticality::Criticality::kCriticalPlus, 1000},
          {tsl::criticality::Criticality::kCritical, 1000},
          {tsl::criticality::Criticality::kSheddablePlus, 1000},
          {tsl::criticality::Criticality::kSheddable, 5000}};

      TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                              CreateQueue(scheduler, options, callback));

      // Schedule a Sheddable task (starts at time 0).
      TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                                tsl::criticality::Criticality::kSheddable));

      // Advance time by 1001. Total time 1001.
      env.AdvanceByMicroseconds(1001);

      // Should NOT have timed out yet; C/C+ and default timeout is 1000us,
      // but S timeout is 5000us.
      EXPECT_FALSE(
          processed.WaitForNotificationWithTimeout(absl::Milliseconds(100)));

      // Advance time by 4000. Total time 5001.
      env.AdvanceByMicroseconds(4000);

      // S request has hit the timeout. The scheduler should fire a batch.
      EXPECT_TRUE(processed.WaitForNotificationWithTimeout(absl::Seconds(5)));

      start_teardown.Notify();
    }
    stop_teardown.Notify();
  }
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, MixedPriorityBatching) {
  // Test that tasks of different priorities are batched together and high
  // priority comes first.
  absl::Notification block_thread, thread_blocked;
  absl::Notification batch_processed;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == 10 && batch->num_tasks() == 1) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else {
      // Mixed batch
      EXPECT_EQ(2, batch->num_tasks());
      // High priority first
      EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                batch->task(0).criticality());
      EXPECT_EQ(4, batch->task(0).size());
      // Low priority second
      EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                batch->task(1).criticality());
      EXPECT_EQ(6, batch->task(1).size());
      batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/10);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Block thread
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule Low Priority (6)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                            tsl::criticality::Criticality::kSheddable));

  // 3. Schedule High Priority (4)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/4, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // 4. Unblock
  block_thread.Notify();

  batch_processed.WaitForNotification();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, MixedPriorityBatchingHighLoad) {
  // Test that if we have more than max_batch_size tasks, we select highest
  // criticality tasks first.
  absl::Notification block_thread, thread_blocked;
  absl::Notification first_batch_processed;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == 10 && batch->num_tasks() == 1 &&
        batch->task(0).criticality() ==
            tsl::criticality::Criticality::kCritical) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else {
      // This is the batch we care about.
      if (!first_batch_processed.HasBeenNotified()) {
        EXPECT_TRUE(batch->IsClosed());
        // We expect the two High Priority tasks (size 5 each) = 10.
        EXPECT_EQ(2, batch->num_tasks());
        EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                  batch->task(0).criticality());
        EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                  batch->task(1).criticality());
        first_batch_processed.Notify();
      }
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Block thread with a Critical task (size 10)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule Low Priority (5)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kSheddable));

  // 3. Schedule High Priority (5)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // 4. Schedule High Priority (5)
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // Total queued: 15. Max batch: 10.
  // Should pick 2 High Priority tasks.

  // 5. Unblock
  block_thread.Notify();

  first_batch_processed.WaitForNotification();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, RemoveTaskSkipsExpiredTask) {
  absl::Notification block_thread, thread_blocked;
  absl::Notification batch_processed;
  const int kBlockerTaskSize = 10;
  const int kLiveTaskSize = 5;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == kBlockerTaskSize && batch->num_tasks() == 1) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else {
      EXPECT_TRUE(batch->IsClosed());
      // The expired task should be skipped; only the live task remains.
      EXPECT_EQ(batch->num_tasks(), 1);
      EXPECT_EQ(kLiveTaskSize, batch->task(0).size());
      batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);
  options.priority_aware_scheduler_options.enable_lazy_cancellation_filtering =
      true;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  CellReader<int64_t> cancelled_task_count_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_count");
  CellReader<int64_t> cancelled_task_size_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_size");

  // 1. Block thread
  TF_ASSERT_OK(ScheduleTask(kBlockerTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule an expired task.
  auto done_notification = std::make_shared<absl::Notification>();
  auto status = std::make_shared<absl::Status>();
  const int kExpiredTaskSize = 3;
  auto task = std::make_unique<FakeTask>(
      kExpiredTaskSize, tsl::criticality::Criticality::kCriticalPlus,
      done_notification, status);
  task->set_deadline(absl::Now() - absl::Seconds(1));  // Expired
  TF_ASSERT_OK(queue->Schedule(&task));

  // 3. Schedule a live task.
  TF_ASSERT_OK(ScheduleTask(kLiveTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // 4. Unblock
  block_thread.Notify();

  batch_processed.WaitForNotification();

  // Verify FinishTask was called on the expired task with DeadlineExceeded.
  done_notification->WaitForNotification();
  EXPECT_THAT(*status,
              absl_testing::StatusIs(absl::StatusCode::kDeadlineExceeded,
                                     HasSubstr("RPC deadline exceeded")));

  // Verify cancellation metrics were incremented.
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            1);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            kExpiredTaskSize);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, RemoveTaskSkipsCancelledTask) {
  absl::Notification block_thread, thread_blocked;
  absl::Notification batch_processed;
  const int kBlockerTaskSize = 10;
  const int kLiveTaskSize = 5;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == kBlockerTaskSize && batch->num_tasks() == 1) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else {
      EXPECT_TRUE(batch->IsClosed());
      // The cancelled task should be skipped; only the live task remains.
      EXPECT_EQ(batch->num_tasks(), 1);
      EXPECT_EQ(kLiveTaskSize, batch->task(0).size());
      batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);
  options.priority_aware_scheduler_options.enable_lazy_cancellation_filtering =
      true;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  CellReader<int64_t> cancelled_task_count_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_count");
  CellReader<int64_t> cancelled_task_size_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_size");

  // 1. Block thread
  TF_ASSERT_OK(ScheduleTask(kBlockerTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule a cancelled task.
  auto done_notification = std::make_shared<absl::Notification>();
  auto status = std::make_shared<absl::Status>();
  const int kCancelledTaskSize = 3;
  auto task = std::make_unique<FakeTask>(
      kCancelledTaskSize, tsl::criticality::Criticality::kCriticalPlus,
      done_notification, status);
  task->set_cancelled(true);
  TF_ASSERT_OK(queue->Schedule(&task));

  // 3. Schedule a live task.
  TF_ASSERT_OK(ScheduleTask(kLiveTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // 4. Unblock
  block_thread.Notify();

  batch_processed.WaitForNotification();

  // Verify FinishTask was called on the cancelled task with Cancelled.
  done_notification->WaitForNotification();
  EXPECT_THAT(*status, absl_testing::StatusIs(absl::StatusCode::kCancelled,
                                              HasSubstr("RPC is cancelled")));

  // Verify cancellation metrics were incremented.
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            1);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            kCancelledTaskSize);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       ScheduleBatchReturnsNullptrWhenAllTasksLazyCancelled) {
  absl::Notification block_thread, thread_blocked;
  absl::Notification live_batch_processed;
  const int kBlockerTaskSize = 10;
  const int kExpiredTaskSize = 3;
  const int kCancelledTaskSize = 2;
  const int kLiveTaskSize = 4;

  int processed_empty_batch_count = 0;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == kBlockerTaskSize && batch->num_tasks() == 1) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else if (batch->empty()) {
      processed_empty_batch_count++;
    } else {
      EXPECT_TRUE(batch->IsClosed());
      EXPECT_EQ(batch->num_tasks(), 1);
      EXPECT_EQ(batch->task(0).size(), kLiveTaskSize);
      live_batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);
  options.priority_aware_scheduler_options.enable_lazy_cancellation_filtering =
      true;

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  CellReader<int64_t> cancelled_task_count_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_count");
  CellReader<int64_t> cancelled_task_size_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_size");

  // 1. Block thread
  TF_ASSERT_OK(ScheduleTask(kBlockerTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule an expired task and a cancelled task.
  auto done_notification1 = std::make_shared<absl::Notification>();
  auto status1 = std::make_shared<absl::Status>();
  auto task1 = std::make_unique<FakeTask>(
      kExpiredTaskSize, tsl::criticality::Criticality::kCriticalPlus,
      done_notification1, status1);
  task1->set_deadline(absl::Now() - absl::Seconds(1));  // Expired
  TF_ASSERT_OK(queue->Schedule(&task1));

  auto done_notification2 = std::make_shared<absl::Notification>();
  auto status2 = std::make_shared<absl::Status>();
  auto task2 = std::make_unique<FakeTask>(
      kCancelledTaskSize, tsl::criticality::Criticality::kCriticalPlus,
      done_notification2, status2);
  task2->set_cancelled(true);
  TF_ASSERT_OK(queue->Schedule(&task2));

  // 3. Unblock
  block_thread.Notify();

  // Verify FinishTask was called on both tasks with appropriate errors.
  done_notification1->WaitForNotification();
  EXPECT_THAT(*status1,
              absl_testing::StatusIs(absl::StatusCode::kDeadlineExceeded,
                                     HasSubstr("RPC deadline exceeded")));

  done_notification2->WaitForNotification();
  EXPECT_THAT(*status2, absl_testing::StatusIs(absl::StatusCode::kCancelled,
                                               HasSubstr("RPC is cancelled")));

  // Verify cancellation metrics were incremented.
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            1);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            kExpiredTaskSize);
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            1);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            kCancelledTaskSize);

  // 4. Verify thread remains healthy and can process subsequent live tasks.
  TF_ASSERT_OK(ScheduleTask(kLiveTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));
  live_batch_processed.WaitForNotification();
  // Verify that no empty batches were processed.
  EXPECT_EQ(processed_empty_batch_count, 0);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       RemoveTaskDoesNotLazyFilterWhenDisabled) {
  // Verify that expired/cancelled tasks are delivered normally when
  // enable_lazy_cancellation_filtering is false (the default).
  absl::Notification block_thread, thread_blocked;
  absl::Notification batch_processed;

  const int kBlockerTaskSize = 10;
  const int kExpiredTaskSize = 3;
  const int kCancelledTaskSize = 2;

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->size() == kBlockerTaskSize && batch->num_tasks() == 1) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    } else {
      EXPECT_TRUE(batch->IsClosed());
      // Both tasks should be in the batch (neither expired nor cancelled task
      // is filtered when the flag is disabled).
      EXPECT_EQ(batch->num_tasks(), 2);
      EXPECT_EQ(batch->task(0).size() + batch->task(1).size(),
                kExpiredTaskSize + kCancelledTaskSize);
      batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  CellReader<int64_t> cancelled_task_count_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_count");
  CellReader<int64_t> cancelled_task_size_reader(
      "/tensorflow/serving/batching/lazy_cancelled_task_size");

  // 1. Block thread
  TF_ASSERT_OK(ScheduleTask(kBlockerTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule an expired task.
  auto task1 = std::make_unique<FakeTask>(
      kExpiredTaskSize, tsl::criticality::Criticality::kCriticalPlus);
  task1->set_deadline(absl::Now() - absl::Seconds(1));  // Expired
  TF_ASSERT_OK(queue->Schedule(&task1));

  // 3. Schedule a cancelled task.
  auto task2 = std::make_unique<FakeTask>(
      kCancelledTaskSize, tsl::criticality::Criticality::kCriticalPlus);
  task2->set_cancelled(true);
  TF_ASSERT_OK(queue->Schedule(&task2));

  // 4. Unblock
  block_thread.Notify();

  batch_processed.WaitForNotification();

  // Verify cancellation metrics were NOT incremented.
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            0);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonDeadlineExceeded)),
            0);
  EXPECT_EQ(cancelled_task_count_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            0);
  EXPECT_EQ(cancelled_task_size_reader.Delta(
                std::string(kLazyCancellationReasonRpcCancelled)),
            0);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, MixedPriorityBatchingTimeout) {
  // Test that even with a timeout pending on a low priority task, if higher
  // priority tasks arrive and fill the batch (or are selected), they are
  // preferred.
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification block_thread, thread_blocked;
    absl::Notification first_batch_processed;

    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      if (batch->size() == 10 && batch->num_tasks() == 1 &&
          batch->task(0).criticality() ==
              tsl::criticality::Criticality::kCritical) {
        thread_blocked.Notify();
        block_thread.WaitForNotification();
      } else {
        if (!first_batch_processed.HasBeenNotified()) {
          EXPECT_TRUE(batch->IsClosed());
          // Expect High Priority task (size 10)
          EXPECT_EQ(1, batch->num_tasks());
          EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                    batch->task(0).criticality());
          first_batch_processed.Notify();
        }
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/60);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // 1. Block thread
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    thread_blocked.WaitForNotification();

    // 2. Schedule Low Priority (5).
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    // 3. Advance clock to force timeout on Low Priority task.
    env.AdvanceByMicroseconds(2000 * 1000);

    // 4. Schedule High Priority (10).
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    // Total queued: 15. Max: 10. Low priority is timed out.
    // Expect High Priority task to be selected first due to criticality.

    // 5. Unblock
    block_thread.Notify();

    first_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, PriorityOrdering) {
  absl::Notification block_thread, thread_blocked, resume_thread;
  absl::Notification first_batch_processed, second_batch_processed,
      third_batch_processed;

  int batch_count = 0;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    batch_count++;
    if (batch_count == 1) {
      // First batch acts as a blocker.
      thread_blocked.Notify();
      block_thread.WaitForNotification();
      first_batch_processed.Notify();
    } else if (batch_count == 2) {
      // Should be high priority.
      EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                batch->task(0).criticality());
      second_batch_processed.Notify();
    } else if (batch_count == 3) {
      // Should be low priority.
      EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                batch->task(0).criticality());
      third_batch_processed.Notify();
    }
  };
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/20);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule a task to block the thread.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule low priority task.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kSheddable));

  // 3. Schedule high priority task.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/10, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // 4. Unblock thread.
  block_thread.Notify();

  first_batch_processed.WaitForNotification();
  second_batch_processed.WaitForNotification();
  third_batch_processed.WaitForNotification();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, QueueSizeLimit) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/2);

  // We need a callback that does nothing or blocks to fill the queue.
  absl::Notification block, proceed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!block.HasBeenNotified()) {
      block.Notify();
      proceed.WaitForNotification();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule one task to occupy the thread.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  block.WaitForNotification();

  // 2. Schedule tasks to fill the queue.
  // Queue size is 2.
  // We have 1 task running (popped from queue).
  // So we can enqueue 2 more tasks.

  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));

  // Next one should fail.
  EXPECT_FALSE(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical)
                   .ok());

  proceed.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, LargeBatchSplitting) {
  if (!enable_input_batch_split()) {
    return;
  }

  absl::Notification processed_1, processed_2;
  int batch_count = 0;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    EXPECT_TRUE(batch->IsClosed());
    EXPECT_EQ(10, batch->size());  // Batch size limit
    batch_count++;
    if (batch_count == 1) {
      processed_1.Notify();
    } else if (batch_count == 2) {
      processed_2.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/20);

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // Schedule task larger than batch size (20).
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/20, queue.get(),
                            tsl::criticality::Criticality::kCritical));

  processed_1.WaitForNotification();
  processed_2.WaitForNotification();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, BatchSplittingAcrossTwoTasks) {
  if (!enable_input_batch_split()) {
    return;
  }

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed;
    int batch_count = 0;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      batch_count++;
      if (batch_count == 1) {
        EXPECT_EQ(10, batch->size());
        EXPECT_EQ(2, batch->num_tasks());
        EXPECT_EQ(6, batch->task(0).size());
        EXPECT_EQ(4, batch->task(1).size());
        first_batch_processed.Notify();
      } else if (batch_count == 2) {
        EXPECT_EQ(2, batch->size());
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(2, batch->task(0).size());
        second_batch_processed.Notify();
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/12);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    EXPECT_TRUE(first_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(second_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       BatchSplittingAcrossTwoTasksMixedPriority) {
  if (!enable_input_batch_split()) {
    return;
  }

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed;
    int batch_count = 0;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      batch_count++;
      if (batch_count == 1) {
        EXPECT_EQ(10, batch->size());
        EXPECT_EQ(2, batch->num_tasks());
        EXPECT_EQ(tsl::criticality::Criticality::kCriticalPlus,
                  batch->task(0).criticality());
        EXPECT_EQ(6, batch->task(0).size());
        EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                  batch->task(1).criticality());
        EXPECT_EQ(4, batch->task(1).size());
        first_batch_processed.Notify();
      } else if (batch_count == 2) {
        EXPECT_EQ(2, batch->size());
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(tsl::criticality::Criticality::kSheddable,
                  batch->task(0).criticality());
        EXPECT_EQ(2, batch->task(0).size());
        second_batch_processed.Notify();
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/20);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    EXPECT_TRUE(first_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(second_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       NumEnqueuedTasksAndSchedulingCapacity) {
  // Define queue sizes.
  std::map<tsl::criticality::Criticality, size_t> queue_sizes;
  queue_sizes[tsl::criticality::Criticality::kCritical] = 2;
  // Total capacity = 2.

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/2);

  absl::Notification processing, proceed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!processing.HasBeenNotified()) {
      processing.Notify();
    }
    proceed.WaitForNotification();
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  EXPECT_EQ(0, queue->NumEnqueuedTasks());
  EXPECT_EQ(2, queue->SchedulingCapacity());

  // Schedule one task to occupy the thread.
  // Use task size 1 to avoid confusion between count-based capacity
  // (PriorityQueue) and size-based capacity check (LargeBatchSplitting).
  const size_t kTaskSize = 1;
  TF_EXPECT_OK(ScheduleTask(kTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  processing.WaitForNotification();

  // Task is processed, removed from queue.
  EXPECT_EQ(0, queue->NumEnqueuedTasks());
  EXPECT_EQ(2, queue->SchedulingCapacity());

  // Enqueue 1 task.
  TF_EXPECT_OK(ScheduleTask(kTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  EXPECT_EQ(1, queue->NumEnqueuedTasks());
  EXPECT_EQ(1, queue->SchedulingCapacity());

  // Enqueue another task.
  TF_EXPECT_OK(ScheduleTask(kTaskSize, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  EXPECT_EQ(2, queue->NumEnqueuedTasks());
  EXPECT_EQ(0, queue->SchedulingCapacity());

  proceed.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, RankQueuesPriority) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Mutex mu;
    std::vector<std::string> execution_order;
    absl::Notification all_processed;
    auto callback_high = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      absl::MutexLock l(mu);
      execution_order.push_back("high");
      LOG(INFO) << "Executed high priority batch";
      if (execution_order.size() == 2) all_processed.Notify();
    };
    auto callback_low = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      absl::MutexLock l(mu);
      execution_order.push_back("low");
      LOG(INFO) << "Executed low priority batch";
      if (execution_order.size() == 2) all_processed.Notify();
    };

    // Rank queues = true.
    // Delay batch threads startup so that queues are created and tasks are
    // scheduled before the threads start. Otherwise, there may be a race
    // between ThreadLogic() and ScheduleTask().
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env,
            /*rank_queues=*/true, /*use_global_scheduler=*/false,
            /*batch_threads_startup_delay_micros=*/100));

    // Queue 1: Will have CriticalPlus task (Higher priority).
    QueueOptions options1 =
        CreatePriorityAwareQueueOptions(/*max_execution_batch_size=*/10,
                                        /*batch_timeout_micros=*/1000,
                                        /*max_queue_depth=*/20);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue_high,
                            CreateQueue(scheduler, options1, callback_high));

    // Queue 2: Will have Critical task (Lower priority).
    QueueOptions options2 =
        CreatePriorityAwareQueueOptions(/*max_execution_batch_size=*/10,
                                        /*batch_timeout_micros=*/1000,
                                        /*max_queue_depth=*/20);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue_low,
                            CreateQueue(scheduler, options2, callback_low));

    // Schedule tasks.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue_low.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue_high.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    // Wait for batch thread to start up and go to sleep.
    env.BlockUntilThreadsAsleep(1);

    // Advance clock to trigger timeouts.
    env.AdvanceByMicroseconds(2000);
    all_processed.WaitForNotification();

    // Expect High then Low.
    absl::MutexLock l(mu);
    EXPECT_EQ(2, execution_order.size());
    EXPECT_EQ("high", execution_order[0]);
    EXPECT_EQ("low", execution_order[1]);

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, TaskLargerThanQueueDepth) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000, /*max_queue_depth=*/5);

  auto callback = [](std::unique_ptr<Batch<FakeTask>> batch) {};
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // Task size 6 > 5. Should fail with permanent error.
  EXPECT_THAT(
      ScheduleTask(/*task_size=*/6, queue.get(),
                   tsl::criticality::Criticality::kCritical),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Task size 6 is larger than the max queue depth 5")));
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       TaskLargerThanQueueDepthDoesNotEvict) {
  using tsl::criticality::Criticality;
  // Use a thread pool of 1 and a blocker task to keep tasks enqueued.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000, /*max_queue_depth=*/5);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  TF_ASSERT_OK(
      ScheduleTask(/*task_size=*/1, queue.get(), Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // Enqueue two low priority tasks. Total size 4 <= 5.
  auto done_notification1 = std::make_shared<absl::Notification>();
  auto status1 = std::make_shared<absl::Status>();
  auto task1 = std::make_unique<FakeTask>(/*size=*/2, Criticality::kSheddable,
                                          done_notification1, status1);
  TF_EXPECT_OK(queue->Schedule(&task1));

  auto done_notification2 = std::make_shared<absl::Notification>();
  auto status2 = std::make_shared<absl::Status>();
  auto task2 = std::make_unique<FakeTask>(/*size=*/2, Criticality::kSheddable,
                                          done_notification2, status2);
  TF_EXPECT_OK(queue->Schedule(&task2));

  // Task size 6 > 5 cannot be admitted no matter how many tasks are evicted,
  // so it must be rejected with a permanent error without evicting the low
  // priority tasks or taking ownership of the rejected task.
  auto oversized_task =
      std::make_unique<FakeTask>(/*size=*/6, Criticality::kCritical);
  EXPECT_THAT(
      queue->Schedule(&oversized_task),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Task size 6 is larger than the max queue depth 5")));
  EXPECT_NE(oversized_task, nullptr);
  EXPECT_FALSE(done_notification1->HasBeenNotified());
  EXPECT_FALSE(done_notification2->HasBeenNotified());
  EXPECT_EQ(queue->NumEnqueuedTasks(), 2);
  EXPECT_EQ(queue->SchedulingCapacity(), 1);

  // Unblock and verify that the low priority tasks complete successfully.
  block_thread.Notify();
  done_notification1->WaitForNotification();
  TF_EXPECT_OK(*status1);
  done_notification2->WaitForNotification();
  TF_EXPECT_OK(*status2);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       TaskEqualToQueueDepthEvictsAndSucceeds) {
  using tsl::criticality::Criticality;
  // Use a thread pool of 1 and a blocker task to keep tasks enqueued.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000, /*max_queue_depth=*/5);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  TF_ASSERT_OK(
      ScheduleTask(/*task_size=*/1, queue.get(), Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // Enqueue two low priority tasks. Total size 4 <= 5.
  auto done_notification1 = std::make_shared<absl::Notification>();
  auto status1 = std::make_shared<absl::Status>();
  auto task1 = std::make_unique<FakeTask>(/*size=*/2, Criticality::kSheddable,
                                          done_notification1, status1);
  TF_EXPECT_OK(queue->Schedule(&task1));

  auto done_notification2 = std::make_shared<absl::Notification>();
  auto status2 = std::make_shared<absl::Status>();
  auto task2 = std::make_unique<FakeTask>(/*size=*/2, Criticality::kSheddable,
                                          done_notification2, status2);
  TF_EXPECT_OK(queue->Schedule(&task2));

  // Task size 5 == max_queue_depth fits once both lower-priority tasks are
  // evicted.
  auto done_notification3 = std::make_shared<absl::Notification>();
  auto status3 = std::make_shared<absl::Status>();
  auto task3 = std::make_unique<FakeTask>(/*size=*/5, Criticality::kCritical,
                                          done_notification3, status3);
  TF_EXPECT_OK(queue->Schedule(&task3));
  EXPECT_EQ(task3, nullptr);

  done_notification1->WaitForNotification();
  EXPECT_THAT(*status1, absl_testing::StatusIs(absl::StatusCode::kUnavailable,
                                               HasSubstr("Task evicted")));
  done_notification2->WaitForNotification();
  EXPECT_THAT(*status2, absl_testing::StatusIs(absl::StatusCode::kUnavailable,
                                               HasSubstr("Task evicted")));
  EXPECT_EQ(queue->NumEnqueuedTasks(), 1);
  EXPECT_EQ(queue->SchedulingCapacity(), 0);

  // Unblock and verify that the admitted high priority task completes.
  block_thread.Notify();
  done_notification3->WaitForNotification();
  TF_EXPECT_OK(*status3);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, EvictionOfLowestPriorityTasks) {
  // Use a thread pool of 1 to control execution order.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/2);

  absl::Notification block_thread, thread_blocked, resume_thread;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule a blocker task to occupy the thread.
  // This task is removed from the queue immediately to be processed.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule two low priority tasks to fill the queue.
  auto done_notification1 = std::make_shared<absl::Notification>();
  auto status1 = std::make_shared<absl::Status>();
  auto task1 = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kSheddable, done_notification1,
      status1);
  TF_EXPECT_OK(queue->Schedule(&task1));

  auto done_notification2 = std::make_shared<absl::Notification>();
  auto status2 = std::make_shared<absl::Status>();
  auto task2 = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kSheddable, done_notification2,
      status2);
  TF_EXPECT_OK(queue->Schedule(&task2));

  EXPECT_EQ(2, queue->NumEnqueuedTasks());

  // 3. Schedule a high priority task. The queue is full, so this should trigger
  // eviction of the lowest priority task (task2, since it's the newest low
  // priority).
  auto done_notification3 = std::make_shared<absl::Notification>();
  auto status3 = std::make_shared<absl::Status>();
  auto task3 = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kCritical, done_notification3,
      status3);
  TF_EXPECT_OK(queue->Schedule(&task3));

  // 4. Verify that task2 was evicted.
  done_notification2->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, status2->code());
  EXPECT_THAT(status2->message(), HasSubstr("Task evicted"));

  // 5. Verify task1 is still pending (not evicted).
  EXPECT_FALSE(done_notification1->HasBeenNotified());

  // 6. Verify task3 is pending (enqueued).
  EXPECT_FALSE(done_notification3->HasBeenNotified());

  EXPECT_EQ(2, queue->NumEnqueuedTasks());

  // 7. Schedule another low priority task. Since it is not strictly higher
  // priority than the lowest priority task in the queue, it should fail with
  // Unavailable.
  auto done_notification4 = std::make_shared<absl::Notification>();
  auto status4 = std::make_shared<absl::Status>();
  auto task4 = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kSheddable, done_notification4,
      status4);
  EXPECT_EQ(absl::StatusCode::kUnavailable, queue->Schedule(&task4).code());

  // 8. Schedule another high priority task (CriticalPlus).
  // Current queue: [task3 (Critical), task1 (Sheddable)].
  // Lowest is task1 (Sheddable).
  // New task (CriticalPlus) > task1 (Sheddable).
  // Should evict task1.
  auto done_notification5 = std::make_shared<absl::Notification>();
  auto status5 = std::make_shared<absl::Status>();
  auto task5 = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kCriticalPlus,
      done_notification5, status5);
  TF_EXPECT_OK(queue->Schedule(&task5));

  // Verify task1 evicted.
  done_notification1->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, status1->code());

  EXPECT_EQ(2, queue->NumEnqueuedTasks());  // task3 and task5.

  // Unblock.
  block_thread.Notify();
  // Verify tasks 3 and 5 complete successfully.
  done_notification3->WaitForNotification();
  TF_EXPECT_OK(*status3);
  done_notification5->WaitForNotification();
  TF_EXPECT_OK(*status5);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, PriorityQueueStateReporting) {
  using ::tsl::criticality::Criticality;
  // Use a thread pool of 1 and a blocker task to keep tasks enqueued so that we
  // can observe the per-criticality queue state.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  // max_queue_depth of 5 (in summed task size).
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/5);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // Initially the queue is empty.
  {
    std::optional<PriorityQueueState> state = queue->GetPriorityQueueState();
    ASSERT_TRUE(state.has_value());
    EXPECT_EQ(state->max_queue_depth, 5);
    // Every criticality band is reported, including the empty ones, so that
    // consumers can reset idle bands to zero.
    ASSERT_EQ(state->num_tasks.size(),
              tsl::criticality::kAllCriticalitiesDescending.size());
    ASSERT_EQ(state->size.size(),
              tsl::criticality::kAllCriticalitiesDescending.size());
    for (const Criticality criticality :
         tsl::criticality::kAllCriticalitiesDescending) {
      EXPECT_EQ(state->num_tasks.at(criticality), 0);
      EXPECT_EQ(state->size.at(criticality), 0);
    }
  }

  // Occupy the (only) batch thread with a blocker task so subsequent tasks
  // remain in the queue.
  TF_EXPECT_OK(
      ScheduleTask(/*task_size=*/1, queue.get(), Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // Enqueue tasks of various criticalities (total size 4 <= max_queue_depth 5).
  auto sheddable_done = std::make_shared<absl::Notification>();
  auto sheddable_status = std::make_shared<absl::Status>();
  auto sheddable_task = std::make_unique<FakeTask>(
      /*size=*/2, Criticality::kSheddable, sheddable_done, sheddable_status);
  TF_EXPECT_OK(queue->Schedule(&sheddable_task));

  auto critical_done = std::make_shared<absl::Notification>();
  auto critical_status = std::make_shared<absl::Status>();
  auto critical_task = std::make_unique<FakeTask>(
      /*size=*/1, Criticality::kCritical, critical_done, critical_status);
  TF_EXPECT_OK(queue->Schedule(&critical_task));

  // Verify per-criticality occupancy.
  {
    std::optional<PriorityQueueState> state = queue->GetPriorityQueueState();
    ASSERT_TRUE(state.has_value());
    EXPECT_EQ(state->num_tasks.at(Criticality::kSheddable), 1);
    EXPECT_EQ(state->size.at(Criticality::kSheddable), 2);
    EXPECT_EQ(state->num_tasks.at(Criticality::kCritical), 1);
    EXPECT_EQ(state->size.at(Criticality::kCritical), 1);
  }

  // Fill the queue and force eviction of the sheddable task by submitting a
  // higher-priority task that does not fit otherwise.
  // Current queue size = 3 (size 2 sheddable + size 1 critical), capacity 5.
  // Add a critical-plus task of size 3 -> total would be 6 > 5, so the lowest
  // priority task (sheddable, size 2) is evicted.
  auto critical_plus_done = std::make_shared<absl::Notification>();
  auto critical_plus_status = std::make_shared<absl::Status>();
  auto critical_plus_task = std::make_unique<FakeTask>(
      /*size=*/3, Criticality::kCriticalPlus, critical_plus_done,
      critical_plus_status);
  TF_EXPECT_OK(queue->Schedule(&critical_plus_task));

  // The sheddable task should have been evicted.
  sheddable_done->WaitForNotification();
  EXPECT_EQ(sheddable_status->code(), absl::StatusCode::kUnavailable);

  {
    std::optional<PriorityQueueState> state = queue->GetPriorityQueueState();
    ASSERT_TRUE(state.has_value());
    // Sheddable task evicted: no longer enqueued.
    EXPECT_EQ(state->num_tasks.at(Criticality::kSheddable), 0);
    EXPECT_EQ(state->size.at(Criticality::kSheddable), 0);
    // Critical and critical-plus tasks remain.
    EXPECT_EQ(state->num_tasks.at(Criticality::kCritical), 1);
    EXPECT_EQ(state->size.at(Criticality::kCritical), 1);
    EXPECT_EQ(state->num_tasks.at(Criticality::kCriticalPlus), 1);
    EXPECT_EQ(state->size.at(Criticality::kCriticalPlus), 3);
  }

  // Unblock and let remaining tasks drain.
  block_thread.Notify();
  critical_done->WaitForNotification();
  TF_EXPECT_OK(*critical_status);
  critical_plus_done->WaitForNotification();
  TF_EXPECT_OK(*critical_plus_status);
}

TEST(SharedBatchSchedulerNonPriorityAwareTest,
     GetPriorityQueueStateReturnsNullopt) {
  // When the priority aware scheduler is disabled, GetPriorityQueueState()
  // should return nullopt so that no per-criticality metrics are exported.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));
  QueueOptions options = tensorflow::serving::CreateQueueOptions(
      /*max_execution_batch_size=*/10, /*input_batch_size_limit=*/10,
      /*batch_timeout_micros=*/1000, /*max_enqueued_batches=*/2,
      /*enable_large_batch_splitting=*/false, /*split_func=*/nullptr,
      /*enable_priority_queue=*/false);
  std::unique_ptr<BatchScheduler<FakeTask>> queue;
  TF_ASSERT_OK(scheduler->AddQueue(options, [](auto) {}, &queue));
  EXPECT_FALSE(queue->GetPriorityQueueState().has_value());
}

// Tests that Schedule() notifies the scheduler when a task closes a batch,
// although the batch that the task opens is not schedulable yet.
TEST(SharedBatchSchedulerNonPriorityAwareTest,
     ScheduleNotifiesWhenTaskClosesBatch) {
  test_util::FakeClockEnv env(Env::Default());
  QueueOptions queue_options;
  queue_options.input_batch_size_limit = 3;
  queue_options.max_execution_batch_size = 3;
  queue_options.batch_timeout_micros = 100;
  queue_options.max_enqueued_batches = 10;
  int schedulable_notifications = 0;
  internal::Queue<FakeTask> queue(
      queue_options, &env, /*enable_warmup_queue=*/false,
      [](std::unique_ptr<Batch<FakeTask>>) {},
      [&schedulable_notifications] { ++schedulable_notifications; }, [] {});

  // The open batch is neither full nor timed out.
  auto task_1 = std::make_unique<FakeTask>(2);
  TF_ASSERT_OK(queue.Schedule(&task_1));
  EXPECT_EQ(schedulable_notifications, 0);

  // The second task does not fit into the open batch: it closes that batch and
  // opens another one, which is neither full nor timed out.
  auto task_2 = std::make_unique<FakeTask>(2);
  TF_ASSERT_OK(queue.Schedule(&task_2));
  EXPECT_EQ(schedulable_notifications, 1);

  // Empty the queue, as its destructor expects.
  env.AdvanceByMicroseconds(100);
  while (std::unique_ptr<Batch<FakeTask>> batch = queue.ScheduleBatch()) {
    queue.ProcessBatch(std::move(batch), /*padding_task=*/{});
  }
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       EvictionOfMultipleTasksSameCriticality) {
  // Use a thread pool of 1 to control execution order.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/10);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule a blocker task to occupy the thread.
  // Size 1.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule four low priority tasks (Sheddable, size 2 each).
  // Total queue usage: 2*4 = 8. Max depth 10.
  std::vector<std::shared_ptr<absl::Notification>> done_notifications;
  std::vector<std::shared_ptr<absl::Status>> statuses;

  for (int i = 0; i < 4; ++i) {
    done_notifications.push_back(std::make_shared<absl::Notification>());
    statuses.push_back(std::make_shared<absl::Status>());
    auto task = std::make_unique<FakeTask>(
        /*size=*/2, tsl::criticality::Criticality::kSheddable,
        done_notifications.back(), statuses.back());
    TF_EXPECT_OK(queue->Schedule(&task));
  }

  // 3. Schedule a high priority task (Critical, size 5).
  // Queue usage: 8. Capacity: 10. Available: 2.
  // Need: 5. Missing: 3.
  // Should evict 2 newest Sheddable tasks (2 * 2 = 4).
  auto high_pri_done = std::make_shared<absl::Notification>();
  auto high_pri_status = std::make_shared<absl::Status>();
  auto high_pri_task = std::make_unique<FakeTask>(
      /*size=*/5, tsl::criticality::Criticality::kCritical, high_pri_done,
      high_pri_status);
  TF_EXPECT_OK(queue->Schedule(&high_pri_task));

  // 4. Verify eviction.
  // Task 0 and 1 (oldest) should remain.
  // Task 2 and 3 (newest) should be evicted.
  done_notifications[2]->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[2]->code());
  done_notifications[3]->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[3]->code());

  EXPECT_FALSE(done_notifications[0]->HasBeenNotified());
  EXPECT_FALSE(done_notifications[1]->HasBeenNotified());
  EXPECT_FALSE(high_pri_done->HasBeenNotified());

  // 5. Unblock and verify completion.
  block_thread.Notify();

  done_notifications[0]->WaitForNotification();
  TF_EXPECT_OK(*statuses[0]);
  done_notifications[1]->WaitForNotification();
  TF_EXPECT_OK(*statuses[1]);
  high_pri_done->WaitForNotification();
  TF_EXPECT_OK(*high_pri_status);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       EvictionOfMultipleTasksDifferentCriticalities) {
  // Use a thread pool of 1 to control execution order.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/20,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/20);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule a blocker task to occupy the thread.
  // Size 1.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule two low priority tasks (Sheddable, size 2 each).
  std::vector<std::shared_ptr<absl::Notification>> done_notifications;
  std::vector<std::shared_ptr<absl::Status>> statuses;

  for (int i = 0; i < 2; ++i) {
    done_notifications.push_back(std::make_shared<absl::Notification>());
    statuses.push_back(std::make_shared<absl::Status>());
    auto task = std::make_unique<FakeTask>(
        /*size=*/2, tsl::criticality::Criticality::kSheddable,
        done_notifications.back(), statuses.back());
    TF_EXPECT_OK(queue->Schedule(&task));
  }

  // 3. Schedule two medium priority tasks (SheddablePlus, size 5 each).
  for (int i = 0; i < 2; ++i) {
    done_notifications.push_back(std::make_shared<absl::Notification>());
    statuses.push_back(std::make_shared<absl::Status>());
    auto task = std::make_unique<FakeTask>(
        /*size=*/5, tsl::criticality::Criticality::kSheddablePlus,
        done_notifications.back(), statuses.back());
    TF_EXPECT_OK(queue->Schedule(&task));
  }

  // Current queue state:
  // T0 (Sheddable, 2)
  // T1 (Sheddable, 2)
  // T2 (SheddablePlus, 5)
  // T3 (SheddablePlus, 5)
  // Total usage: 4 + 10 = 14.
  // Capacity: 20. Available: 6.

  // 4. Schedule a high priority task (Critical, size 12).
  // Needs 12. Available 6. Missing 6.
  // Candidates for eviction (sorted by criticality then arrival time):
  // 1. T0 (Sheddable, 2)
  // 2. T1 (Sheddable, 2)
  // 3. T3 (SheddablePlus, 5) - Newest SheddablePlus
  // 4. T2 (SheddablePlus, 5) - Oldest SheddablePlus

  // Eviction logic:
  // - Evict T0 (Recovered 2. Total 8. Missing 4).
  // - Evict T1 (Recovered 2. Total 10. Missing 2).
  // - Evict T3 (Recovered 5. Total 15. Sufficient).
  // T2 should remain.

  auto high_pri_done = std::make_shared<absl::Notification>();
  auto high_pri_status = std::make_shared<absl::Status>();
  auto high_pri_task = std::make_unique<FakeTask>(
      /*size=*/12, tsl::criticality::Criticality::kCritical, high_pri_done,
      high_pri_status);
  TF_EXPECT_OK(queue->Schedule(&high_pri_task));

  // 5. Verify eviction.
  // T0, T1, T3 evicted.
  done_notifications[0]->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[0]->code());
  done_notifications[1]->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[1]->code());
  done_notifications[3]->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[3]->code());

  // T2 (SheddablePlus, oldest) should remain.
  EXPECT_FALSE(done_notifications[2]->HasBeenNotified());
  EXPECT_FALSE(high_pri_done->HasBeenNotified());

  // 6. Unblock and verify completion.
  block_thread.Notify();

  done_notifications[2]->WaitForNotification();
  TF_EXPECT_OK(*statuses[2]);
  high_pri_done->WaitForNotification();
  TF_EXPECT_OK(*high_pri_status);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       EvictionGreedyInsufficientMultipleTasks) {
  // Use a thread pool of 1 to control execution order.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/20,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/20);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      // Blocker task
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Schedule a blocker task to occupy the thread.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Schedule tasks of different priorities.
  // Sheddable (Size 5)
  auto done_sheddable = std::make_shared<absl::Notification>();
  auto status_sheddable = std::make_shared<absl::Status>();
  auto task_sheddable = std::make_unique<FakeTask>(
      /*task_size=*/5, tsl::criticality::Criticality::kSheddable,
      done_sheddable, status_sheddable);
  TF_EXPECT_OK(queue->Schedule(&task_sheddable));

  // SheddablePlus (Size 5)
  auto done_sheddable_plus = std::make_shared<absl::Notification>();
  auto status_sheddable_plus = std::make_shared<absl::Status>();
  auto task_sheddable_plus = std::make_unique<FakeTask>(
      /*size=*/5, tsl::criticality::Criticality::kSheddablePlus,
      done_sheddable_plus, status_sheddable_plus);
  TF_EXPECT_OK(queue->Schedule(&task_sheddable_plus));

  // CriticalPlus (Size 5)
  auto done_critical_plus = std::make_shared<absl::Notification>();
  auto status_critical_plus = std::make_shared<absl::Status>();
  auto task_critical_plus = std::make_unique<FakeTask>(
      /*size=*/5, tsl::criticality::Criticality::kCriticalPlus,
      done_critical_plus, status_critical_plus);
  TF_EXPECT_OK(queue->Schedule(&task_critical_plus));

  // Current queue state:
  // Sheddable (5)
  // SheddablePlus (5)
  // CriticalPlus (5)
  // Total usage: 16. Capacity: 20. Available: 4.

  // 3. Schedule a Critical task (Size 16).
  // Needs 16. Available 5. Missing 11.
  // Evictable candidates:
  // - Sheddable (5)
  // - SheddablePlus (5)
  // Total Evictable: 10.
  // Even if we evict both, we get 5 + 10 = 15 < 16.
  // CriticalPlus (5) cannot be evicted because CriticalPlus > Critical.
  // "Greedy" eviction means we evict Sheddable and SheddablePlus anyway,
  // then realize it's still not enough, so the new task fails too.

  auto high_pri_done = std::make_shared<absl::Notification>();
  auto high_pri_status = std::make_shared<absl::Status>();
  auto high_pri_task = std::make_unique<FakeTask>(
      /*size=*/16, tsl::criticality::Criticality::kCritical, high_pri_done,
      high_pri_status);

  // The schedule should fail.
  EXPECT_EQ(absl::StatusCode::kUnavailable,
            queue->Schedule(&high_pri_task).code());

  // 4. Verify Side Effects (Greedy Eviction).
  // Sheddable should be evicted.
  done_sheddable->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, status_sheddable->code());

  // SheddablePlus should be evicted.
  done_sheddable_plus->WaitForNotification();
  EXPECT_EQ(absl::StatusCode::kUnavailable, status_sheddable_plus->code());

  // CriticalPlus should remain.
  EXPECT_FALSE(done_critical_plus->HasBeenNotified());

  // 5. Unblock and verify CriticalPlus completion.
  block_thread.Notify();
  done_critical_plus->WaitForNotification();
  TF_EXPECT_OK(*status_critical_plus);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       EvictionTasksSumToMoreThanRequired) {
  // Use a thread pool of 1 to control execution order.
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  // Queue depth 40.
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/20,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/40);

  absl::Notification block_thread, thread_blocked;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (!thread_blocked.HasBeenNotified()) {
      thread_blocked.Notify();
      block_thread.WaitForNotification();
    }
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // 1. Block thread.
  TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                            tsl::criticality::Criticality::kCritical));
  thread_blocked.WaitForNotification();

  // 2. Enqueue Tasks.
  // We want to fill the queue such that 11 slots are available.
  // Capacity 40.
  // T1 (Sheddable): 9
  // T2 (Sheddable): 16
  // T3 (Sheddable): 4
  // Total: 9 + 16 + 4 = 29.
  // Available: 11.

  std::vector<std::shared_ptr<absl::Notification>> done_notifications;
  std::vector<std::shared_ptr<absl::Status>> statuses;
  std::vector<int> sizes = {9, 16, 4};

  for (int size : sizes) {
    done_notifications.push_back(std::make_shared<absl::Notification>());
    statuses.push_back(std::make_shared<absl::Status>());
    auto task = std::make_unique<FakeTask>(
        size, tsl::criticality::Criticality::kSheddable,
        done_notifications.back(), statuses.back());
    TF_EXPECT_OK(queue->Schedule(&task));
  }

  // 3. New Task (Critical, 20).
  // Available 11. Need 20. Deficit 9.
  // Should evict T3 (4). Recovered 4. Deficit 5.
  // Should evict T2 (16). Recovered 16. Total Recovered 20.
  // T1 (9) should remain.
  auto high_pri_done = std::make_shared<absl::Notification>();
  auto high_pri_status = std::make_shared<absl::Status>();
  auto high_pri_task = std::make_unique<FakeTask>(
      /*size=*/20, tsl::criticality::Criticality::kCritical, high_pri_done,
      high_pri_status);
  TF_EXPECT_OK(queue->Schedule(&high_pri_task));

  // 4. Verify T2 and T3 evicted. T1 remains.
  done_notifications[2]->WaitForNotification();  // T3
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[2]->code());
  done_notifications[1]->WaitForNotification();  // T2
  EXPECT_EQ(absl::StatusCode::kUnavailable, statuses[1]->code());

  EXPECT_FALSE(done_notifications[0]->HasBeenNotified());  // T1

  // 5. Unblock.
  block_thread.Notify();

  done_notifications[0]->WaitForNotification();
  TF_EXPECT_OK(*statuses[0]);
  high_pri_done->WaitForNotification();
  TF_EXPECT_OK(*high_pri_status);
}

// Regression test for b/466418871: When large batch splitting is enabled with
// the priority-aware scheduler, RemoveTask() can split a task and re-queue the
// remaining subtasks. If a higher-priority task then causes those subtasks to
// be evicted, the scheduler must not crash.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       SplitSubtaskEvictionDoesNotCrash) {
  if (!enable_input_batch_split()) {
    GTEST_SKIP() << "Test only applies when large batch splitting is enabled.";
  }

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                          CreateSharedBatchScheduler(/*num_batch_threads=*/1));

  // Small queue depth so eviction is easy to trigger.
  // max_execution_batch_size=5, input_batch_size_limit=50 (10x),
  // max_queue_depth=10.
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/5,
      /*batch_timeout_micros=*/1000 * 1000, /*max_queue_depth=*/10);

  absl::Notification batch_processed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    for (int i = 0; i < batch->num_tasks(); ++i) {
      batch->mutable_task(i)->FinishTask(absl::OkStatus());
    }
    if (!batch_processed.HasBeenNotified()) {
      batch_processed.Notify();
    }
  };

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                          CreateQueue(scheduler, options, callback));

  // Schedule a large low-priority task (size 9 > max_execution_batch_size=5).
  // It sits in the priority queue as a single entry of size 9.
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/9, queue.get(),
                            tsl::criticality::Criticality::kSheddable));

  // Schedule a high-priority task (size 5). Queue capacity is 10, currently
  // holds 9 (low-pri). New total would be 14 > 10, so AddTask evicts the
  // low-priority task to make room. The evicted task's FinishTask is called
  // with UnavailableError. This must not crash.
  TF_ASSERT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                            tsl::criticality::Criticality::kCriticalPlus));

  // Only the high-priority batch should be processed (the low-pri was evicted).
  EXPECT_TRUE(
      batch_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

// Tests that CloseAndWaitUntilEmpty() returns when ScheduleBatch() empties the
// queue without a batch, as its last tasks were lazily cancelled.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       LazyCancellationThatEmptiesQueueWakesUpClose) {
  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/4, /*batch_timeout_micros=*/0,
      /*max_queue_depth=*/10);
  options.priority_aware_scheduler_options.enable_lazy_cancellation_filtering =
      true;
  internal::Queue<FakeTask> queue(
      options, Env::Default(), /*enable_warmup_queue=*/false,
      [](std::unique_ptr<Batch<FakeTask>> batch) {}, [] {}, [] {});

  auto expired_task = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kCritical);
  expired_task->set_deadline(absl::Now() - absl::Seconds(1));
  TF_ASSERT_OK(queue.Schedule(&expired_task));
  auto cancelled_task = std::make_unique<FakeTask>(
      /*size=*/1, tsl::criticality::Criticality::kCritical);
  cancelled_task->set_cancelled(true);
  TF_ASSERT_OK(queue.Schedule(&cancelled_task));

  std::unique_ptr<Thread> close_thread(Env::Default()->StartThread(
      {}, "CloseThread", [&queue] { queue.CloseAndWaitUntilEmpty(); }));
  while (!queue.closed()) {
    Env::Default()->SleepForMicroseconds(100);
  }
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);
  // Wait for CloseAndWaitUntilEmpty() to return.
  close_thread.reset();
  EXPECT_TRUE(queue.IsEmpty());
  // ScheduleBatch() can run again once CloseAndWaitUntilEmpty() has returned.
  // It must not use the notification of CloseAndWaitUntilEmpty() then, which
  // is destroyed. Only sanitizer builds detect it if it does.
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);
}

// Returns a split function that fails. If `*consume_task` is true, it first
// consumes the task, which a split function should not do when it fails, and
// makes the first of two subtasks, which it gives `subtask_status`.
SplitFunc FailingSplitFunc(const bool* consume_task,
                           std::shared_ptr<absl::Status> subtask_status) {
  return [consume_task, subtask_status](
             std::unique_ptr<FakeTask>* input_task, int first_output_task_size,
             int input_batch_size_limit,
             std::vector<std::unique_ptr<FakeTask>>* output_tasks) {
    if (*consume_task) {
      output_tasks->resize(2);
      (*output_tasks)[0] = std::make_unique<FakeTask>(
          first_output_task_size, (*input_task)->criticality(),
          /*done_notification=*/nullptr, subtask_status);
      input_task->reset();
    }
    return absl::InternalError("Split failed");
  };
}

// Tests that when the split function fails, the task is not put back in the
// queue. It is finished with the error if the split function left it.
// Otherwise, the subtasks that the split function made are finished with the
// error.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       SplitFailureFinishesTaskOrSubtasks) {
  if (!enable_input_batch_split()) {
    return;
  }

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/4, /*batch_timeout_micros=*/0,
      /*max_queue_depth=*/10);
  bool consume_task = false;
  auto subtask_status = std::make_shared<absl::Status>();
  options.split_input_task_func =
      FailingSplitFunc(&consume_task, subtask_status);
  internal::Queue<FakeTask> queue(
      options, Env::Default(), /*enable_warmup_queue=*/false,
      [](std::unique_ptr<Batch<FakeTask>> batch) {}, [] {}, [] {});

  auto task_status = std::make_shared<absl::Status>();
  auto task = std::make_unique<FakeTask>(
      /*size=*/6, tsl::criticality::Criticality::kCritical,
      /*done_notification=*/nullptr, task_status);
  TF_ASSERT_OK(queue.Schedule(&task));
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);
  EXPECT_EQ(queue.NumEnqueuedTasks(), 0);
  EXPECT_EQ(task_status->code(), absl::StatusCode::kInternal);

  consume_task = true;
  task = std::make_unique<FakeTask>(
      /*size=*/6, tsl::criticality::Criticality::kCritical);
  TF_ASSERT_OK(queue.Schedule(&task));
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);
  EXPECT_EQ(queue.NumEnqueuedTasks(), 0);
  EXPECT_EQ(subtask_status->code(), absl::StatusCode::kInternal);
}

// Tests that when the split function fails for the task at the head of the
// queue, the batch is filled from the tasks behind it.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       SplitFailureFillsBatchFromTasksBehind) {
  if (!enable_input_batch_split()) {
    return;
  }

  QueueOptions options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/4, /*batch_timeout_micros=*/0,
      /*max_queue_depth=*/10);
  const bool consume_task = false;
  options.split_input_task_func =
      FailingSplitFunc(&consume_task, /*subtask_status=*/nullptr);
  internal::Queue<FakeTask> queue(
      options, Env::Default(), /*enable_warmup_queue=*/false,
      [](std::unique_ptr<Batch<FakeTask>> batch) {}, [] {}, [] {});

  // The task of the highest priority does not fit in a batch, so the queue
  // splits it, which fails. The two tasks behind it make up a batch.
  auto task_status = std::make_shared<absl::Status>();
  auto task = std::make_unique<FakeTask>(
      /*size=*/6, tsl::criticality::Criticality::kCriticalPlus,
      /*done_notification=*/nullptr, task_status);
  TF_ASSERT_OK(queue.Schedule(&task));
  for (int i = 0; i < 2; ++i) {
    task = std::make_unique<FakeTask>(/*size=*/2,
                                      tsl::criticality::Criticality::kCritical);
    TF_ASSERT_OK(queue.Schedule(&task));
  }

  std::unique_ptr<Batch<FakeTask>> batch = queue.ScheduleBatch();
  EXPECT_EQ(task_status->code(), absl::StatusCode::kInternal);
  ASSERT_NE(batch, nullptr);
  EXPECT_EQ(batch->num_tasks(), 2);
  EXPECT_EQ(batch->size(), 4);
  queue.ProcessBatch(std::move(batch), /*padding_task=*/{});
  EXPECT_TRUE(queue.IsEmpty());
}

// Tests that when the split of a low priority task that is merged into the
// open batch fails, the task is not dropped. It is finished with the error if
// the split function left it. Otherwise, the subtasks that the split function
// made are finished with the error.
TEST(SharedBatchSchedulerPriorityMergeTest,
     SplitFailureFinishesTaskOrSubtasks) {
  bool consume_task = false;
  auto subtask_status = std::make_shared<absl::Status>();
  QueueOptions options = CreateQueueOptions(
      /*max_execution_batch_size=*/4, /*input_batch_size_limit=*/4,
      /*batch_timeout_micros=*/0, /*max_enqueued_batches=*/2,
      /*enable_large_batch_splitting=*/true,
      FailingSplitFunc(&consume_task, subtask_status),
      /*enable_priority_queue=*/true);
  options.low_priority_queue_options.max_execution_batch_size = 4;
  options.low_priority_queue_options.input_batch_size_limit = 4;
  options.low_priority_queue_options.batch_timeout_micros = 0;
  options.low_priority_queue_options.max_enqueued_batches = 2;
  options.mixed_priority_batching_policy =
      MixedPriorityBatchingPolicy::kPriorityMerge;
  internal::Queue<FakeTask> queue(
      options, Env::Default(), /*enable_warmup_queue=*/false,
      [](std::unique_ptr<Batch<FakeTask>> batch) {}, [] {}, [] {});

  // Schedules a high priority task of size 2 and a low priority task of size
  // 3 with `low_priority_status`, and forms a batch. The low priority task
  // does not fit in the space that the high priority task leaves in the batch,
  // so the queue splits it when it merges it into the batch.
  auto schedule_tasks_and_process_batch =
      [&queue](std::shared_ptr<absl::Status> low_priority_status) {
        auto high_priority_task = std::make_unique<FakeTask>(
            /*size=*/2, tsl::criticality::Criticality::kCritical);
        TF_ASSERT_OK(queue.Schedule(&high_priority_task));
        auto low_priority_task = std::make_unique<FakeTask>(
            /*size=*/3, tsl::criticality::Criticality::kSheddable,
            /*done_notification=*/nullptr, std::move(low_priority_status));
        TF_ASSERT_OK(queue.Schedule(&low_priority_task));
        std::unique_ptr<Batch<FakeTask>> batch = queue.ScheduleBatch();
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->size(), 2);
        queue.ProcessBatch(std::move(batch), /*padding_task=*/{});
        EXPECT_TRUE(queue.IsEmpty());
      };

  auto task_status = std::make_shared<absl::Status>();
  schedule_tasks_and_process_batch(task_status);
  EXPECT_EQ(task_status->code(), absl::StatusCode::kInternal);

  consume_task = true;
  schedule_tasks_and_process_batch(/*low_priority_status=*/nullptr);
  EXPECT_EQ(subtask_status->code(), absl::StatusCode::kInternal);
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, PreventDoubleSplitting) {
  if (!enable_input_batch_split()) {
    return;
  }

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed,
        third_batch_processed;
    int batch_count = 0;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      batch_count++;
      if (batch_count == 1) {
        EXPECT_EQ(10, batch->size());
        EXPECT_EQ(2, batch->num_tasks());
        // Expect all of first scheduled task are processed.
        EXPECT_EQ(8, batch->task(0).size());
        // Expect 2 of second scheduled task are processed, with 2 being split.
        EXPECT_EQ(2, batch->task(1).size());
        first_batch_processed.Notify();
      } else if (batch_count == 2) {
        // Expect only batch size of 9 from a single, critical, task is
        // processed because resplitting of sheddable task of remaining size 2
        // is not allowed.
        EXPECT_EQ(9, batch->size());
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(9, batch->task(0).size());
        second_batch_processed.Notify();
      } else if (batch_count == 3) {
        // Expect remaining size 2 of second scheduled task is processed.
        EXPECT_EQ(2, batch->size());
        EXPECT_EQ(1, batch->num_tasks());
        EXPECT_EQ(2, batch->task(0).size());
        third_batch_processed.Notify();
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/20);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/8, queue.get(),
                              tsl::criticality::Criticality::kSheddable));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/4, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    EXPECT_TRUE(first_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/9, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(second_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(third_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest, ResplitHonorsPriority) {
  if (!enable_input_batch_split()) {
    return;
  }

  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed, second_batch_processed,
        third_batch_processed;
    int batch_count = 0;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      batch_count++;
      if (batch_count == 1) {
        EXPECT_EQ(10, batch->size());
        EXPECT_EQ(2, batch->num_tasks());
        // Expect all of critical plus task are processed.
        EXPECT_EQ(6, batch->task(0).size());
        // Expect 4 of critical task are processed, with 4 being split.
        EXPECT_EQ(4, batch->task(1).size());
        first_batch_processed.Notify();
      } else if (batch_count == 2) {
        EXPECT_EQ(10, batch->size());
        // Expect two tasks, newly scheduled critical plus and critical.
        EXPECT_EQ(2, batch->num_tasks());
        // 8 from newly scheduled critical plus.
        EXPECT_EQ(8, batch->task(0).size());
        // 2 from critical with remaining 2 being resplit.
        EXPECT_EQ(2, batch->task(1).size());
        second_batch_processed.Notify();
      } else if (batch_count == 3) {
        EXPECT_EQ(7, batch->size());
        EXPECT_EQ(2, batch->num_tasks());
        // 2 from remaining critical task.
        EXPECT_EQ(2, batch->task(0).size());
        // 5 from sheddable task.
        EXPECT_EQ(5, batch->task(1).size());
        third_batch_processed.Notify();
      }
    };

    TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Scheduler> scheduler,
                            CreateSharedBatchScheduler(
                                /*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/20,
        /*enable_task_resplit=*/true);

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // We deliberately schedule 19 tasks to make sure that the second batch is
    // not formed immediately after the first one.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/6, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/8, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/5, queue.get(),
                              tsl::criticality::Criticality::kSheddable));

    EXPECT_TRUE(first_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/8, queue.get(),
                              tsl::criticality::Criticality::kCriticalPlus));

    // Advance by 100 microseconds to form the second batch.
    env.AdvanceByMicroseconds(100);
    EXPECT_TRUE(second_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    // Hit timeout for the third batch.
    env.AdvanceByMicroseconds(1001);
    EXPECT_TRUE(third_batch_processed.WaitForNotificationWithTimeout(
        absl::Seconds(10)));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       WarmupQueueIsCompatibleWithPriorityAwareScheduler) {
  std::shared_ptr<Scheduler> shared_batch_scheduler;
  Scheduler::Options scheduler_options;
  scheduler_options.num_batch_threads = 1;
  scheduler_options.num_warmup_batch_threads = 1;
  TF_ASSERT_OK(Scheduler::Create(scheduler_options, &shared_batch_scheduler));

  absl::Notification batch_processing_started, batch_processing_continue;
  absl::Notification warmup_processing_started, warmup_processing_continue;
  QueueOptions queue_options = CreatePriorityAwareQueueOptions(
      /*max_execution_batch_size=*/10,
      /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);

  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->task(0).is_warmup()) {
      warmup_processing_started.Notify();
      warmup_processing_continue.WaitForNotification();
    } else {
      batch_processing_started.Notify();
      batch_processing_continue.WaitForNotification();
    }
  };
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> warmup_queue,
      CreateQueue(shared_batch_scheduler, queue_options, callback));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Queue> real_queue,
      CreateQueue(shared_batch_scheduler, queue_options, callback));

  // Schedule a regular task.
  auto regular_task = std::make_unique<FakeTask>(1);
  TF_EXPECT_OK(real_queue->Schedule(&regular_task));

  // Wait for regular task to start processing.
  EXPECT_TRUE(batch_processing_started.WaitForNotificationWithTimeout(
      absl::Seconds(10)));

  // Schedule a warmup task.
  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);
  TF_EXPECT_OK(warmup_queue->Schedule(&warmup_task));

  // Wait for warmup task to start processing.
  // If they share the same thread pool (of size 1), this would block forever
  // because regular task is holding the thread. Since they have separate pools,
  // this should succeed.
  EXPECT_TRUE(warmup_processing_started.WaitForNotificationWithTimeout(
      absl::Seconds(10)));

  // Unblock both.
  batch_processing_continue.Notify();
  warmup_processing_continue.Notify();
}

// Tests that kBatchDownPolicy adjusts the batch size to the previous allowed
// batch size and rest of the tasks are scheduled in a subsequent batch.
TEST_P(SharedBatchSchedulerPriorityAwareTest, BatchPaddingPolicyBatchDown) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed;
    absl::Notification second_batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      EXPECT_TRUE(batch->IsClosed());
      if (!first_batch_processed.HasBeenNotified()) {
        // With 3 tasks of size 1 (total=3) and allowed_batch_sizes={2, 4, 8},
        // BATCH_DOWN trims candidate size 3 to the previous allowed size 2.
        EXPECT_EQ(batch->size(), 2);
        first_batch_processed.Notify();
        return;
      }
      if (!second_batch_processed.HasBeenNotified()) {
        // The 1 leftover task is re-queued and scheduled in a second batch.
        EXPECT_EQ(batch->size(), 1);
        second_batch_processed.Notify();
        return;
      }
      ADD_FAILURE() << "Unexpected batch callback invocation";
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/8,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    options.allowed_batch_sizes = {2, 4, 8};
    options.batch_padding_policy = kBatchDownPolicy;

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    // Trigger batch timeout.
    env.AdvanceByMicroseconds(1001);
    first_batch_processed.WaitForNotification();

    // Trigger batch timeout for the second batch.
    env.AdvanceByMicroseconds(1001);
    second_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// Tests that kMinimizeTpuCostPerRequestPolicy uses ModelBatchStats to decide
// whether to batch down or pad up. When batch-down is cheaper per request, the
// batch is trimmed and the leftover tasks are scheduled in a subsequent batch.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       BatchPaddingPolicyMinimizeTpuCostPerRequest) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    // Set up ModelBatchStats so that batch-down is cheaper per request.
    // With allowed_batch_sizes={2, 4, 8} and candidate_size=3:
    //   pad_up_size=4, batch_down_size=2
    //   cost_per_request(pad_up)  = cost(4) / candidate_size = 3.1s / 3 ≈ 1.03s
    //   cost_per_request(batch_down) = cost(2) / batch_down_size = 2.0s / 2
    //   = 1.0s
    // Since 1.0s < 1.03s, the policy should batch down to size 2.
    ModelBatchStats model_batch_stats;
    model_batch_stats.batch_size(2).tpu_cost().Register(absl::Seconds(2));
    model_batch_stats.batch_size(4).tpu_cost().Register(absl::Seconds(3.1));

    absl::Notification first_batch_processed;
    absl::Notification second_batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      EXPECT_TRUE(batch->IsClosed());
      if (!first_batch_processed.HasBeenNotified()) {
        // With 3 tasks of size 1 (total=3) and allowed_batch_sizes={2, 4, 8},
        // kMinimizeTpuCostPerRequestPolicy trims candidate size 3 to 2 because
        // batch-down is cheaper per request.
        EXPECT_EQ(batch->size(), 2);
        first_batch_processed.Notify();
        return;
      }
      if (!second_batch_processed.HasBeenNotified()) {
        // The 1 leftover task is re-queued and scheduled in a second batch.
        EXPECT_EQ(batch->size(), 1);
        second_batch_processed.Notify();
        return;
      }
      ADD_FAILURE() << "Unexpected batch callback invocation";
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/8,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    options.allowed_batch_sizes = {2, 4, 8};
    options.batch_padding_policy = kMinimizeTpuCostPerRequestPolicy;
    options.model_batch_stats = &model_batch_stats;

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    // Trigger batch timeout.
    env.AdvanceByMicroseconds(1001);
    first_batch_processed.WaitForNotification();

    // Trigger batch timeout for the second batch.
    env.AdvanceByMicroseconds(1001);
    second_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// Tests that when an unsplittable task of size > batch_down_size is at the
// head of the queue with kMinimizeTpuCostPerRequestPolicy, batching down to
// the smaller size is skipped and the scheduler falls back to candidate_size,
// avoiding empty-batch spin loop.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       MinimizeTpuCostPerRequestUnsplittableTaskFallsBackToCandidateSize) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    // Set up ModelBatchStats so that batch-down is cheaper per request.
    // With allowed_batch_sizes={2, 4, 8} and candidate_size=3:
    //   pad_up_size=4, batch_down_size=2
    //   cost_per_request(pad_up)  = cost(4) / candidate_size = 3.1s / 3 ≈ 1.03s
    //   cost_per_request(batch_down) = cost(2) / batch_down_size = 2.0s / 2
    //   = 1.0s
    // Since 1.0s < 1.03s, the policy should batch down to size 2.
    ModelBatchStats model_batch_stats;
    model_batch_stats.batch_size(2).tpu_cost().Register(absl::Seconds(2));
    model_batch_stats.batch_size(4).tpu_cost().Register(absl::Seconds(3.1));

    absl::Notification batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      EXPECT_TRUE(batch->IsClosed());
      // Candidate size 3 with cost model prefers batch-down size 2.
      // Since task size 3 > 2 is unsplittable, trimming is skipped and the
      // batch is processed at candidate_size 3.
      EXPECT_EQ(batch->size(), 3);
      batch_processed.Notify();
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/8,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    options.allowed_batch_sizes = {2, 4, 8};
    options.batch_padding_policy = kMinimizeTpuCostPerRequestPolicy;
    options.model_batch_stats = &model_batch_stats;
    // Disable large batch splitting to ensure the task is considered
    // unsplittable.
    options.enable_large_batch_splitting = false;

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // Schedule 1 task of size 3.
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/3, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    // Trigger batch timeout.
    env.AdvanceByMicroseconds(1001);
    batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// Tests that AddQueue overrides disable_padding to false when
// enable_priority_aware_batch_scheduler is true, so batch_padding_policy is
// still applied.
TEST_P(SharedBatchSchedulerPriorityAwareTest, OverridesDisablePaddingToFalse) {
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    absl::Notification first_batch_processed;
    absl::Notification second_batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      EXPECT_TRUE(batch->IsClosed());
      if (!first_batch_processed.HasBeenNotified()) {
        // Because disable_padding is overridden to false, kBatchDownPolicy
        // trims candidate size 3 to allowed batch size 2 instead of leaving it
        // unpadded at 3.
        EXPECT_EQ(batch->size(), 2);
        first_batch_processed.Notify();
        return;
      }
      if (!second_batch_processed.HasBeenNotified()) {
        EXPECT_EQ(batch->size(), 1);
        second_batch_processed.Notify();
        return;
      }
      ADD_FAILURE() << "Unexpected batch callback invocation";
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/4,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    options.allowed_batch_sizes = {2, 4};
    options.batch_padding_policy = kBatchDownPolicy;
    options.disable_padding = true;

    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));
    TF_EXPECT_OK(ScheduleTask(/*task_size=*/1, queue.get(),
                              tsl::criticality::Criticality::kCritical));

    // Trigger batch timeout.
    env.AdvanceByMicroseconds(1001);
    first_batch_processed.WaitForNotification();

    // Trigger batch timeout for the second batch.
    env.AdvanceByMicroseconds(1001);
    second_batch_processed.WaitForNotification();

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

std::unique_ptr<FakeTask> MakePriorityTask(
    size_t size, tsl::criticality::Criticality criticality,
    int32_t latency_priority, std::optional<int64_t> admission_order,
    std::shared_ptr<absl::Status> status_storage = nullptr) {
  auto task = std::make_unique<FakeTask>(size, criticality,
                                         /*done_notification=*/nullptr,
                                         std::move(status_storage));
  task->set_latency_priority(latency_priority);
  task->set_admission_order(admission_order);
  return task;
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       OrdersByCriticalityLatencyPriorityAndAdmissionOrder) {
  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    std::vector<size_t> processed_task_sizes;
    absl::Notification batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      for (int i = 0; i < batch->num_tasks(); ++i) {
        processed_task_sizes.push_back(batch->task(i).size());
      }
      batch_processed.Notify();
    };

    // Delay batch threads startup so that all the tasks are scheduled before
    // the threads start.
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env, /*rank_queues=*/false,
            /*use_global_scheduler=*/false,
            /*batch_threads_startup_delay_micros=*/100));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/100,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/100);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // The tasks are identified by their size.
    auto schedule = [&](size_t size, Criticality criticality,
                        int32_t latency_priority,
                        std::optional<int64_t> admission_order) {
      auto task = MakePriorityTask(size, criticality, latency_priority,
                                   admission_order);
      TF_EXPECT_OK(queue->Schedule(&task));
    };
    schedule(1, Criticality::kSheddable, 0, std::nullopt);
    schedule(2, Criticality::kCritical, 0, std::nullopt);
    schedule(3, Criticality::kCritical, 0, 5);
    schedule(4, Criticality::kCritical, 0, 5);
    schedule(5, Criticality::kCritical, 0, -1);
    schedule(6, Criticality::kCritical, 0, 0);
    schedule(7, Criticality::kCritical, 1, std::nullopt);
    // A latency priority other than 1 is treated as 0.
    schedule(8, Criticality::kCritical, 2, std::nullopt);
    schedule(9, Criticality::kCriticalPlus, 0, std::nullopt);
    schedule(10, Criticality::kSheddable, 1, std::nullopt);

    env.BlockUntilThreadsAsleep(1);
    env.AdvanceByMicroseconds(2000);
    batch_processed.WaitForNotification();

    // Higher criticality tasks first, then higher latency priority ones, then
    // lower admission order ones with the tasks without one last, then the
    // tasks scheduled first.
    EXPECT_THAT(processed_task_sizes,
                ElementsAre(9, 7, 5, 6, 3, 4, 2, 8, 10, 1));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       EvictsOnlyLowerPriorityBandsAndPicksVictimByAdmissionOrder) {
  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    CellReader<int64_t> evicted_task_count_reader(
        "/tensorflow/serving/batching/priority_queue_evicted_task_count");
    CellReader<int64_t> evicted_task_size_reader(
        "/tensorflow/serving/batching/priority_queue_evicted_task_size");

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // The tasks stay in the queue until teardown: they do not fill a batch and
    // the clock does not reach the batch timeout.
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/3);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, options,
                    [](std::unique_ptr<Batch<FakeTask>> batch) {}));

    // Schedules a task of size 1 with the given priority metadata and optional
    // eviction status sink.
    auto schedule = [&](Criticality criticality, int32_t latency_priority,
                        std::optional<int64_t> admission_order,
                        std::shared_ptr<absl::Status> eviction_status) {
      auto task = MakePriorityTask(/*size=*/1, criticality, latency_priority,
                                   admission_order, std::move(eviction_status));
      return queue->Schedule(&task);
    };

    // Fill the queue with three (kCritical, LP=0) tasks: two with
    // admission_order=2 at distinct timestamps and one with no admission order.
    auto first_status = std::make_shared<absl::Status>();
    TF_EXPECT_OK(schedule(Criticality::kCritical, 0, 2, first_status));
    env.AdvanceByMicroseconds(1);
    auto second_status = std::make_shared<absl::Status>();
    TF_EXPECT_OK(schedule(Criticality::kCritical, 0, 2, second_status));
    auto third_status = std::make_shared<absl::Status>();
    TF_EXPECT_OK(
        schedule(Criticality::kCritical, 0, std::nullopt, third_status));

    // Tasks of the same (criticality, latency_priority) are rejected even when
    // they have a smaller admission order (or have one while queued tasks have
    // none): admission_order does not trigger intra-band eviction.
    EXPECT_EQ(schedule(Criticality::kCritical, 0, std::nullopt, nullptr).code(),
              absl::StatusCode::kUnavailable);
    EXPECT_EQ(schedule(Criticality::kCritical, 0, 1, nullptr).code(),
              absl::StatusCode::kUnavailable);
    TF_EXPECT_OK(*first_status);
    TF_EXPECT_OK(*second_status);
    TF_EXPECT_OK(*third_status);
    EXPECT_EQ(evicted_task_count_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonCriticality)),
              0);
    EXPECT_EQ(evicted_task_count_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonLatencyPriority)),
              0);

    // A task with higher latency priority (LP=1) evicts the LP=0 task that
    // would be processed last: the third task, which has no admission order.
    auto lp1_first_status = std::make_shared<absl::Status>();
    TF_EXPECT_OK(
        schedule(Criticality::kCritical, 1, std::nullopt, lp1_first_status));
    EXPECT_THAT(*third_status,
                absl_testing::StatusIs(
                    absl::StatusCode::kUnavailable,
                    AllOf(HasSubstr("Task evicted due to priority queue full."),
                          HasSubstr("higher_latency_priority"))));
    TF_EXPECT_OK(*first_status);
    TF_EXPECT_OK(*second_status);

    // A second LP=1 task evicts the remaining LP=0 task that would be
    // processed last: the second task, which has the same admission order as
    // the first task but arrived later.
    auto lp1_second_status = std::make_shared<absl::Status>();
    TF_EXPECT_OK(schedule(Criticality::kCritical, 1, 5, lp1_second_status));
    EXPECT_THAT(*second_status,
                absl_testing::StatusIs(
                    absl::StatusCode::kUnavailable,
                    AllOf(HasSubstr("Task evicted due to priority queue full."),
                          HasSubstr("higher_latency_priority"))));
    TF_EXPECT_OK(*first_status);
    EXPECT_EQ(evicted_task_count_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonLatencyPriority)),
              2);
    EXPECT_EQ(evicted_task_size_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonLatencyPriority)),
              2);

    // A task with higher criticality (kCriticalPlus, LP=0) evicts the lowest
    // (criticality, latency_priority) task: the remaining (kCritical, LP=0)
    // task (`first_status`), reporting higher_criticality as the reason.
    TF_EXPECT_OK(
        schedule(Criticality::kCriticalPlus, 0, std::nullopt, nullptr));
    EXPECT_THAT(*first_status,
                absl_testing::StatusIs(
                    absl::StatusCode::kUnavailable,
                    AllOf(HasSubstr("Task evicted due to priority queue full."),
                          HasSubstr("higher_criticality"))));
    TF_EXPECT_OK(*lp1_first_status);
    TF_EXPECT_OK(*lp1_second_status);

    // Another kCriticalPlus task evicts the (kCritical, LP=1) task with no
    // admission order (`lp1_first_status`), keeping `lp1_second_status`.
    TF_EXPECT_OK(
        schedule(Criticality::kCriticalPlus, 0, std::nullopt, nullptr));
    EXPECT_THAT(*lp1_first_status,
                absl_testing::StatusIs(
                    absl::StatusCode::kUnavailable,
                    AllOf(HasSubstr("Task evicted due to priority queue full."),
                          HasSubstr("higher_criticality"))));
    TF_EXPECT_OK(*lp1_second_status);
    EXPECT_EQ(evicted_task_count_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonCriticality)),
              2);
    EXPECT_EQ(evicted_task_size_reader.Delta(
                  std::string(kPriorityQueueEvictionReasonCriticality)),
              2);

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

// Tests that a task times out even if it is not at the head of the queue.
TEST_P(SharedBatchSchedulerPriorityAwareTest,
       TimeoutOfTaskBehindLowerAdmissionOrderTask) {
  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    std::vector<size_t> processed_task_sizes;
    absl::Notification batch_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      for (int i = 0; i < batch->num_tasks(); ++i) {
        processed_task_sizes.push_back(batch->task(i).size());
      }
      batch_processed.Notify();
    };

    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    // The tasks are identified by their size.
    auto older_task = MakePriorityTask(/*size=*/1, Criticality::kCritical,
                                       /*latency_priority=*/0,
                                       /*admission_order=*/2);
    TF_EXPECT_OK(queue->Schedule(&older_task));

    env.AdvanceByMicroseconds(600);
    auto newer_task = MakePriorityTask(/*size=*/2, Criticality::kCritical,
                                       /*latency_priority=*/0,
                                       /*admission_order=*/1);
    TF_EXPECT_OK(queue->Schedule(&newer_task));

    // The older task times out. The newer one is ahead of it in the queue and
    // has not timed out.
    env.AdvanceByMicroseconds(401);
    EXPECT_TRUE(
        batch_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
    EXPECT_THAT(processed_task_sizes, ElementsAre(2, 1));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       SplitTaskKeepsLatencyPriorityAndAdmissionOrder) {
  if (!enable_input_batch_split()) {
    return;
  }

  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    // The admission order and size of the tasks of each batch.
    std::vector<std::vector<std::pair<int64_t, size_t>>> batches;
    absl::Notification all_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      std::vector<std::pair<int64_t, size_t>>& tasks = batches.emplace_back();
      for (int i = 0; i < batch->num_tasks(); ++i) {
        tasks.emplace_back(*batch->task(i).admission_order(),
                           batch->task(i).size());
      }
      if (batches.size() == 3) all_processed.Notify();
    };

    // Delay batch threads startup so that all the tasks are scheduled before
    // the threads start.
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env, /*rank_queues=*/false,
            /*use_global_scheduler=*/false,
            /*batch_threads_startup_delay_micros=*/100));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/4,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/20);
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Queue> queue,
                            CreateQueue(scheduler, options, callback));

    auto first_task = MakePriorityTask(/*size=*/6, Criticality::kCritical,
                                       /*latency_priority=*/1,
                                       /*admission_order=*/1);
    TF_EXPECT_OK(queue->Schedule(&first_task));
    auto second_task = MakePriorityTask(/*size=*/4, Criticality::kCritical,
                                        /*latency_priority=*/1,
                                        /*admission_order=*/2);
    TF_EXPECT_OK(queue->Schedule(&second_task));

    env.BlockUntilThreadsAsleep(1);
    env.AdvanceByMicroseconds(2000);
    all_processed.WaitForNotification();

    // The rest of the first task, which does not fit in the first batch, is
    // processed before the second task.
    EXPECT_THAT(batches, ElementsAre(ElementsAre(Pair(1, 4)),
                                     ElementsAre(Pair(1, 2), Pair(2, 2)),
                                     ElementsAre(Pair(2, 2))));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       RankQueuesByLatencyPriorityAndAdmissionOrder) {
  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    std::vector<size_t> processed_task_sizes;
    absl::Notification all_processed;
    auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
      processed_task_sizes.push_back(batch->task(0).size());
      if (processed_task_sizes.size() == 3) all_processed.Notify();
    };

    // Rank queues = true.
    // Delay batch threads startup so that all the tasks are scheduled before
    // the threads start.
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(
            /*num_batch_threads=*/1, &env,
            /*rank_queues=*/true, /*use_global_scheduler=*/false,
            /*batch_threads_startup_delay_micros=*/100));

    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/20);
    std::vector<std::unique_ptr<Queue>> queues(3);
    for (std::unique_ptr<Queue>& queue : queues) {
      TF_ASSERT_OK_AND_ASSIGN(queue, CreateQueue(scheduler, options, callback));
    }

    // Each queue has one task, identified by its size.
    auto task = MakePriorityTask(/*size=*/1, Criticality::kCritical,
                                 /*latency_priority=*/0, /*admission_order=*/2);
    TF_EXPECT_OK(queues[0]->Schedule(&task));
    task = MakePriorityTask(/*size=*/2, Criticality::kCritical,
                            /*latency_priority=*/0, /*admission_order=*/1);
    TF_EXPECT_OK(queues[1]->Schedule(&task));
    task = MakePriorityTask(/*size=*/3, Criticality::kCritical,
                            /*latency_priority=*/1, /*admission_order=*/3);
    TF_EXPECT_OK(queues[2]->Schedule(&task));

    env.BlockUntilThreadsAsleep(1);
    env.AdvanceByMicroseconds(2000);
    all_processed.WaitForNotification();

    // The queue of the higher latency priority task first, then the queue of
    // the lower admission order task.
    EXPECT_THAT(processed_task_sizes, ElementsAre(3, 2, 1));

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

TEST_P(SharedBatchSchedulerPriorityAwareTest,
       PriorityQueueStateSumsLatencyPriorities) {
  using ::tsl::criticality::Criticality;
  test_util::FakeClockEnv env(Env::Default());
  absl::Notification start_teardown, stop_teardown;
  std::unique_ptr<Thread> teardown_thread =
      CreateFakeClockAdvancerThread(&env, &start_teardown, &stop_teardown);

  {
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/1, &env));

    // The tasks stay in the queue until teardown: they do not fill a batch and
    // the clock does not advance.
    QueueOptions options = CreatePriorityAwareQueueOptions(
        /*max_execution_batch_size=*/10,
        /*batch_timeout_micros=*/1000, /*max_queue_depth=*/10);
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Queue> queue,
        CreateQueue(scheduler, options,
                    [](std::unique_ptr<Batch<FakeTask>> batch) {}));

    auto task = MakePriorityTask(/*size=*/2, Criticality::kCritical,
                                 /*latency_priority=*/0, std::nullopt);
    TF_EXPECT_OK(queue->Schedule(&task));
    task = MakePriorityTask(/*size=*/3, Criticality::kCritical,
                            /*latency_priority=*/1, std::nullopt);
    TF_EXPECT_OK(queue->Schedule(&task));

    std::optional<PriorityQueueState> state = queue->GetPriorityQueueState();
    EXPECT_TRUE(state.has_value());
    if (state.has_value()) {
      EXPECT_EQ(state->num_tasks.at(Criticality::kCritical), 2);
      EXPECT_EQ(state->size.at(Criticality::kCritical), 5);
    }

    start_teardown.Notify();
  }
  stop_teardown.Notify();
}

INSTANTIATE_TEST_SUITE_P(Parameter, SharedBatchSchedulerPriorityAwareTest,
                         ::testing::Bool());

// A task type that does not derive from BatchTask has no criticality, latency
// priority, or admission order. The priority-aware scheduler should process
// such tasks in FIFO order.
TEST(SharedBatchSchedulerPriorityAwareCriticalitylessTaskTest,
     SchedulesTasksInFifoOrder) {
  using CriticalitylessScheduler =
      SharedBatchScheduler<FakeTaskWithoutCriticality>;

  bool callback_called = false;
  auto callback =
      [&](std::unique_ptr<Batch<FakeTaskWithoutCriticality>> batch) {
        callback_called = true;
        ASSERT_TRUE(batch->IsClosed());
        ASSERT_EQ(3, batch->num_tasks());
        EXPECT_EQ(2, batch->task(0).size());
        EXPECT_EQ(3, batch->task(1).size());
        EXPECT_EQ(5, batch->task(2).size());
      };
  {
    CriticalitylessScheduler::Options options;
    options.num_batch_threads = 1;
    std::shared_ptr<CriticalitylessScheduler> scheduler;
    TF_ASSERT_OK(CriticalitylessScheduler::Create(options, &scheduler));

    CriticalitylessScheduler::QueueOptions queue_options;
    queue_options.enable_priority_aware_batch_scheduler = true;
    queue_options.max_execution_batch_size = 10;
    queue_options.input_batch_size_limit = 10;
    queue_options.batch_timeout_micros = 1000 * 1000;
    queue_options.priority_aware_scheduler_options.max_queue_depth = 10;
    queue_options.batch_padding_policy = kPadUpPolicy;

    std::unique_ptr<BatchScheduler<FakeTaskWithoutCriticality>> queue;
    TF_ASSERT_OK(scheduler->AddQueue(queue_options, callback, &queue));

    // The task sizes sum to max_execution_batch_size, so the batch is
    // schedulable without waiting for the timeout.
    ScheduleTaskWithoutCriticality(2, queue.get());
    ScheduleTaskWithoutCriticality(3, queue.get());
    ScheduleTaskWithoutCriticality(5, queue.get());
  }
  EXPECT_TRUE(callback_called);
}

TEST(SharedBatchSchedulerPriorityPolicyTest,
     WarmupTasksProcessedBySeparateThreadPool) {
  // Create scheduler with 1 batch thread and 1 warmup thread.
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.num_warmup_batch_threads = 1;
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  // Create queue with warmup enabled.
  Scheduler::QueueOptions queue_options;
  queue_options.input_batch_size_limit = 10;
  queue_options.max_enqueued_batches = 10;

  absl::Notification batch_processing_started, batch_processing_continue;
  absl::Notification warmup_processing_started, warmup_processing_continue;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->task(0).is_warmup()) {
      warmup_processing_started.Notify();
      warmup_processing_continue.WaitForNotification();
    } else {
      batch_processing_started.Notify();
      batch_processing_continue.WaitForNotification();
    }
  };

  std::unique_ptr<BatchScheduler<FakeTask>> warmup_queue;
  std::unique_ptr<BatchScheduler<FakeTask>> real_queue;
  TF_ASSERT_OK(scheduler->AddQueue(queue_options, callback, &warmup_queue));
  TF_ASSERT_OK(scheduler->AddQueue(queue_options, callback, &real_queue));

  // Schedule a regular task.
  auto regular_task = std::make_unique<FakeTask>(1);
  TF_EXPECT_OK(real_queue->Schedule(&regular_task));

  // Wait for regular task to start processing.
  EXPECT_TRUE(batch_processing_started.WaitForNotificationWithTimeout(
      absl::Seconds(10)));

  // Schedule a warmup task.
  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);
  TF_EXPECT_OK(warmup_queue->Schedule(&warmup_task));

  // Wait for warmup task to start processing.
  // If they share the same thread pool (of size 1), this would block forever
  // because regular task is holding the thread. Since they have separate pools,
  // this should succeed.
  EXPECT_TRUE(warmup_processing_started.WaitForNotificationWithTimeout(
      absl::Seconds(10)));

  // Unblock both.
  batch_processing_continue.Notify();
  warmup_processing_continue.Notify();
}

// Tests that CloseAndWaitUntilEmpty() returns once the last warmup batch of
// the queue is processed, and that its notification is not used afterwards.
TEST(SharedBatchSchedulerPriorityPolicyTest,
     WarmupBatchThatEmptiesQueueWakesUpClose) {
  Scheduler::QueueOptions options;
  options.input_batch_size_limit = 10;
  options.max_enqueued_batches = 10;
  internal::Queue<FakeTask> queue(
      options, Env::Default(), /*enable_warmup_queue=*/true,
      [](std::unique_ptr<Batch<FakeTask>> batch) {}, [] {}, [] {});

  auto task = std::make_unique<FakeTask>(1);
  task->set_is_warmup(true);
  TF_ASSERT_OK(queue.Schedule(&task));
  std::unique_ptr<Batch<FakeTask>> batch = queue.ScheduleWarmupBatch();
  ASSERT_NE(batch, nullptr);

  std::unique_ptr<Thread> close_thread(Env::Default()->StartThread(
      {}, "CloseThread", [&queue] { queue.CloseAndWaitUntilEmpty(); }));
  while (!queue.closed()) {
    Env::Default()->SleepForMicroseconds(100);
  }
  queue.ProcessWarmupBatch(std::move(batch));
  // Wait for CloseAndWaitUntilEmpty() to return.
  close_thread.reset();
  EXPECT_TRUE(queue.IsEmpty());
  // ScheduleBatch() can run again once CloseAndWaitUntilEmpty() has returned.
  // It must not use the notification of CloseAndWaitUntilEmpty() then, which
  // is destroyed. Only sanitizer builds detect it if it does.
  EXPECT_EQ(queue.ScheduleBatch(), nullptr);
}

TEST(SharedBatchSchedulerPriorityPolicyTest, WarmupQueueCapacityTest) {
  // Create scheduler with 1 batch thread and 1 warmup thread.
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.num_warmup_batch_threads = 1;
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  // Create queue with warmup enabled.
  Scheduler::QueueOptions queue_options;
  queue_options.input_batch_size_limit = 10;
  queue_options.max_enqueued_batches = 10;

  absl::Notification t1_running, t1_continue;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->task(0).size() == 1) {
      t1_running.Notify();
      t1_continue.WaitForNotification();
    }
  };

  std::unique_ptr<BatchScheduler<FakeTask>> warmup_queue;
  TF_ASSERT_OK(scheduler->AddQueue(queue_options, callback, &warmup_queue));

  // Schedule a warmup task (size 1).
  auto task1 = std::make_unique<FakeTask>(1);
  task1->set_is_warmup(true);
  TF_EXPECT_OK(warmup_queue->Schedule(&task1));

  // Wait for the first task to start processing.
  EXPECT_TRUE(t1_running.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Schedule another warmup task (size 2).
  // This should succeed because the first task is being processed (so it's not
  // in the queue), and the queue limit is 1.
  auto task2 = std::make_unique<FakeTask>(2);
  task2->set_is_warmup(true);
  TF_EXPECT_OK(warmup_queue->Schedule(&task2));

  // Schedule a third warmup task (size 3).
  // This should fail because the second task is still in the queue.
  auto task3 = std::make_unique<FakeTask>(3);
  task3->set_is_warmup(true);
  EXPECT_THAT(
      warmup_queue->Schedule(&task3),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("Warmup queue only supports one task")));

  // Allow the first task to complete.
  t1_continue.Notify();
}

TEST(SharedBatchSchedulerPriorityPolicyTest,
     GlobalSchedulerGrowsBatchAndWarmupThreadsToMax) {
  Scheduler::Options options_1;
  options_1.use_global_scheduler = true;
  options_1.num_batch_threads = 1;
  options_1.num_warmup_batch_threads = 0;
  std::shared_ptr<Scheduler> scheduler_1;
  TF_ASSERT_OK(Scheduler::Create(options_1, &scheduler_1));

  Scheduler::QueueOptions queue_options;
  queue_options.input_batch_size_limit = 1;
  queue_options.max_enqueued_batches = 10;

  std::atomic<int> active_regular_batches{0};
  absl::Notification two_regular_batches_running;
  absl::Notification warmup_batch_running;
  absl::Notification proceed;
  auto callback = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->task(0).is_warmup()) {
      warmup_batch_running.Notify();
      proceed.WaitForNotification();
    } else {
      if (active_regular_batches.fetch_add(1) + 1 == 2) {
        two_regular_batches_running.Notify();
      }
      proceed.WaitForNotification();
    }
  };

  std::unique_ptr<BatchScheduler<FakeTask>> queue;
  TF_ASSERT_OK(scheduler_1->AddQueue(queue_options, callback, &queue));

  Scheduler::Options options_2;
  options_2.use_global_scheduler = true;
  options_2.num_batch_threads = 2;
  options_2.num_warmup_batch_threads = 1;
  std::shared_ptr<Scheduler> scheduler_2;
  TF_ASSERT_OK(Scheduler::Create(options_2, &scheduler_2));
  EXPECT_EQ(scheduler_1, scheduler_2);

  Scheduler::Options options_3;
  options_3.use_global_scheduler = true;
  options_3.num_batch_threads = 1;
  options_3.num_warmup_batch_threads = 0;
  std::shared_ptr<Scheduler> scheduler_3;
  TF_ASSERT_OK(Scheduler::Create(options_3, &scheduler_3));
  EXPECT_EQ(scheduler_1, scheduler_3);

  auto regular_task_1 = std::make_unique<FakeTask>(1);
  auto regular_task_2 = std::make_unique<FakeTask>(1);
  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);

  TF_EXPECT_OK(queue->Schedule(&regular_task_1));
  TF_EXPECT_OK(queue->Schedule(&regular_task_2));
  TF_EXPECT_OK(queue->Schedule(&warmup_task));

  EXPECT_TRUE(two_regular_batches_running.WaitForNotificationWithTimeout(
      absl::Seconds(10)));
  EXPECT_TRUE(
      warmup_batch_running.WaitForNotificationWithTimeout(absl::Seconds(10)));

  proceed.Notify();
}

// Returns queue options that make every task of size 1 a schedulable batch.
QueueOptions CreateUnitBatchQueueOptions(
    bool enable_priority_aware_batch_scheduler = false) {
  QueueOptions queue_options;
  queue_options.input_batch_size_limit = 1;
  queue_options.max_execution_batch_size = 1;
  queue_options.max_enqueued_batches = 10;
  queue_options.enable_priority_aware_batch_scheduler =
      enable_priority_aware_batch_scheduler;
  return queue_options;
}

TEST(SharedBatchSchedulerKeyTest, SameKeyReturnsSameScheduler) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.shared_scheduler_key = "SameKeyReturnsSameScheduler";
  std::shared_ptr<Scheduler> scheduler1;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler1));
  std::shared_ptr<Scheduler> scheduler2;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler2));
  EXPECT_EQ(scheduler1.get(), scheduler2.get());

  options.shared_scheduler_key = "SameKeyReturnsSameScheduler_other";
  std::shared_ptr<Scheduler> scheduler3;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler3));
  EXPECT_NE(scheduler1.get(), scheduler3.get());
}

TEST(SharedBatchSchedulerKeyTest, SchedulerIsDestroyedWithItsLastUser) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.shared_scheduler_key = "SchedulerIsDestroyedWithItsLastUser";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));
  std::weak_ptr<Scheduler> weak_scheduler = scheduler;

  scheduler.reset();
  EXPECT_TRUE(weak_scheduler.expired());

  // A new scheduler is created for the same key.
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));
  EXPECT_NE(scheduler, nullptr);
}

TEST(SharedBatchSchedulerKeyTest, QueueKeepsSchedulerAlive) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.shared_scheduler_key = "QueueKeepsSchedulerAlive";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(scheduler->AddQueue(
      CreateUnitBatchQueueOptions(), [](std::unique_ptr<Batch<FakeTask>>) {},
      &queue));
  std::weak_ptr<Scheduler> weak_scheduler = scheduler;

  // The queue keeps the scheduler alive, and shared under its key.
  scheduler.reset();
  ASSERT_FALSE(weak_scheduler.expired());
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));
  EXPECT_EQ(scheduler, weak_scheduler.lock());

  queue.reset();
  scheduler.reset();
  EXPECT_TRUE(weak_scheduler.expired());
}

TEST(SharedBatchSchedulerKeyTest, ThreadsGrowToLargestRequest) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.shared_scheduler_key = "ThreadsGrowToLargestRequest";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  std::atomic<bool> first_claimed = false;
  absl::Notification first_started, second_started, finish;
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(scheduler->AddQueue(
      CreateUnitBatchQueueOptions(),
      [&](std::unique_ptr<Batch<FakeTask>>) {
        if (!first_claimed.exchange(true, std::memory_order_relaxed)) {
          first_started.Notify();
        } else {
          second_started.Notify();
        }
        finish.WaitForNotification();
      },
      &queue));
  // Unblocks the batches before `queue` is destroyed, even if the test fails.
  absl::Cleanup unblock_batches = [&finish] { finish.Notify(); };

  TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  ASSERT_TRUE(first_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
  // With one thread, the second batch waits for the first one.
  EXPECT_FALSE(
      second_started.WaitForNotificationWithTimeout(absl::Milliseconds(100)));

  options.num_batch_threads = 2;
  std::shared_ptr<Scheduler> same_scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &same_scheduler));
  EXPECT_EQ(same_scheduler.get(), scheduler.get());
  EXPECT_TRUE(second_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

TEST(SharedBatchSchedulerKeyTest, WarmupThreadsGrowToLargestRequest) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.num_warmup_batch_threads = 0;
  options.shared_scheduler_key = "WarmupThreadsGrowToLargestRequest";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  absl::Notification regular_running, finish_regular, warmup_processed;
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(scheduler->AddQueue(
      CreateUnitBatchQueueOptions(),
      [&](std::unique_ptr<Batch<FakeTask>> batch) {
        if (batch->task(0).is_warmup()) {
          warmup_processed.Notify();
        } else {
          regular_running.Notify();
          finish_regular.WaitForNotification();
        }
      },
      &queue));
  absl::Cleanup unblock_regular = [&finish_regular] {
    finish_regular.Notify();
  };

  // Occupy the sole batch thread with a regular batch.
  TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  ASSERT_TRUE(
      regular_running.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Growing warmup threads from 0 to 1 enables the warmup queue on existing
  // queues, so the warmup task runs even while the batch thread is blocked.
  options.num_warmup_batch_threads = 1;
  std::shared_ptr<Scheduler> same_scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &same_scheduler));
  EXPECT_EQ(same_scheduler.get(), scheduler.get());

  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);
  TF_ASSERT_OK(queue->Schedule(&warmup_task));
  EXPECT_TRUE(
      warmup_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

TEST(SharedBatchSchedulerKeyTest, RejectsKeyWithUseGlobalScheduler) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.use_global_scheduler = true;
  options.shared_scheduler_key = "RejectsKeyWithUseGlobalScheduler";
  std::shared_ptr<Scheduler> scheduler;
  EXPECT_THAT(Scheduler::Create(options, &scheduler),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("use_global_scheduler")));
  EXPECT_EQ(scheduler, nullptr);
}

// Tests that Create() fails, rather than returning the scheduler of a key, if
// `rank_queues` or `env` differs from the value that the scheduler was created
// with.
TEST(SharedBatchSchedulerKeyTest, RejectsMismatchedRankQueuesOrEnv) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.shared_scheduler_key = "RejectsMismatchedRankQueuesOrEnv";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  Scheduler::Options ranked_options = options;
  ranked_options.rank_queues = true;
  std::shared_ptr<Scheduler> ranked_scheduler;
  EXPECT_THAT(Scheduler::Create(ranked_options, &ranked_scheduler),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("rank_queues")));
  EXPECT_EQ(ranked_scheduler, nullptr);

  test_util::FakeClockEnv other_env(Env::Default());
  Scheduler::Options other_env_options = options;
  other_env_options.env = &other_env;
  std::shared_ptr<Scheduler> other_env_scheduler;
  EXPECT_THAT(Scheduler::Create(other_env_options, &other_env_scheduler),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("different env")));
  EXPECT_EQ(other_env_scheduler, nullptr);

  // The scheduler is still shared under its key.
  std::shared_ptr<Scheduler> same_scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &same_scheduler));
  EXPECT_EQ(same_scheduler.get(), scheduler.get());
}

TEST(SharedBatchSchedulerKeyTest,
     ConcurrentCreateSharesOneSchedulerWithLargestThreadCount) {
  constexpr int kNumCreators = 8;
  std::vector<std::shared_ptr<Scheduler>> schedulers(kNumCreators);
  {
    absl::Notification start;
    std::vector<std::unique_ptr<Thread>> creator_threads;
    for (int i = 0; i < kNumCreators; ++i) {
      creator_threads.emplace_back(Env::Default()->StartThread(
          {}, "CreatorThread", [i, &start, &schedulers] {
            Scheduler::Options options;
            // The creators request 1 to `kNumCreators` batch threads.
            options.num_batch_threads = i + 1;
            options.shared_scheduler_key =
                "ConcurrentCreateSharesOneSchedulerWithLargestThreadCount";
            start.WaitForNotification();
            TF_EXPECT_OK(Scheduler::Create(options, &schedulers[i]));
          }));
    }
    start.Notify();
    // Joins the threads.
  }

  ASSERT_NE(schedulers[0], nullptr);
  EXPECT_THAT(schedulers, Each(schedulers[0]));

  // The scheduler has the largest number of batch threads requested: it
  // processes that many batches at once.
  absl::Notification all_running, finish;
  std::atomic<int> num_running = 0;
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(schedulers[0]->AddQueue(
      CreateUnitBatchQueueOptions(),
      [&](std::unique_ptr<Batch<FakeTask>>) {
        if (num_running.fetch_add(1, std::memory_order_relaxed) + 1 ==
            kNumCreators) {
          all_running.Notify();
        }
        finish.WaitForNotification();
      },
      &queue));
  absl::Cleanup unblock_batches = [&finish] { finish.Notify(); };
  for (int i = 0; i < kNumCreators; ++i) {
    TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  }
  EXPECT_TRUE(all_running.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

// Tests that a queue that is added while Create() starts the first warmup
// threads of the scheduler has its warmup queue enabled.
TEST(SharedBatchSchedulerKeyTest,
     QueueAddedWhileWarmupThreadsStartProcessesWarmupTasks) {
  constexpr int kNumQueues = 8;
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.num_warmup_batch_threads = 0;
  options.shared_scheduler_key =
      "QueueAddedWhileWarmupThreadsStartProcessesWarmupTasks";
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  absl::Notification regular_running, finish_regular, all_warmups_processed;
  std::atomic<int> num_warmups_processed = 0;
  auto process_batch = [&](std::unique_ptr<Batch<FakeTask>> batch) {
    if (batch->task(0).is_warmup()) {
      if (num_warmups_processed.fetch_add(1, std::memory_order_relaxed) + 1 ==
          kNumQueues) {
        all_warmups_processed.Notify();
      }
    } else {
      regular_running.Notify();
      finish_regular.WaitForNotification();
    }
  };
  std::vector<std::unique_ptr<Queue>> queues(kNumQueues);
  absl::Cleanup unblock_regular = [&finish_regular] {
    finish_regular.Notify();
  };

  // Add the queues while the warmup threads grow from 0 to 1.
  {
    absl::Notification start;
    std::vector<std::unique_ptr<Thread>> threads;
    for (int i = 0; i < kNumQueues; ++i) {
      threads.emplace_back(
          Env::Default()->StartThread({}, "AddQueueThread", [&, i] {
            start.WaitForNotification();
            TF_EXPECT_OK(scheduler->AddQueue(CreateUnitBatchQueueOptions(),
                                             process_batch, &queues[i]));
          }));
    }
    threads.emplace_back(
        Env::Default()->StartThread({}, "GrowWarmupThreadsThread", [&] {
          Scheduler::Options grown_options = options;
          grown_options.num_warmup_batch_threads = 1;
          std::shared_ptr<Scheduler> same_scheduler;
          start.WaitForNotification();
          TF_EXPECT_OK(Scheduler::Create(grown_options, &same_scheduler));
        }));
    start.Notify();
    // Joins the threads.
  }
  ASSERT_THAT(queues, Each(NotNull()));

  // Occupy the sole batch thread, so that only a warmup thread can process the
  // warmup tasks.
  TF_ASSERT_OK(ScheduleTask(1, queues[0].get()));
  ASSERT_TRUE(
      regular_running.WaitForNotificationWithTimeout(absl::Seconds(10)));
  for (std::unique_ptr<Queue>& queue : queues) {
    auto warmup_task = std::make_unique<FakeTask>(1);
    warmup_task->set_is_warmup(true);
    TF_ASSERT_OK(queue->Schedule(&warmup_task));
  }

  EXPECT_TRUE(
      all_warmups_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

TEST(SharedBatchSchedulerInFlightLimitTest, LimitsBatchesBeingProcessed) {
  for (const bool rank_queues : {false, true}) {
    for (const bool enable_priority_aware_batch_scheduler : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rank_queues=" << rank_queues
                   << ", enable_priority_aware_batch_scheduler="
                   << enable_priority_aware_batch_scheduler);
      TF_ASSERT_OK_AND_ASSIGN(
          std::shared_ptr<Scheduler> scheduler,
          CreateSharedBatchScheduler(/*num_batch_threads=*/2, Env::Default(),
                                     rank_queues));
      std::atomic<bool> first_claimed = false;
      absl::Notification first_started, second_started, finish_first_batch;
      QueueOptions queue_options =
          CreateUnitBatchQueueOptions(enable_priority_aware_batch_scheduler);
      queue_options.max_in_flight_batches = 1;
      std::unique_ptr<Queue> queue;
      TF_ASSERT_OK(scheduler->AddQueue(
          queue_options,
          [&](std::unique_ptr<Batch<FakeTask>>) {
            if (!first_claimed.exchange(true, std::memory_order_relaxed)) {
              first_started.Notify();
              finish_first_batch.WaitForNotification();
            } else {
              second_started.Notify();
            }
          },
          &queue));
      absl::Cleanup unblock_first_batch = [&finish_first_batch] {
        if (!finish_first_batch.HasBeenNotified()) {
          finish_first_batch.Notify();
        }
      };

      TF_ASSERT_OK(ScheduleTask(1, queue.get()));
      ASSERT_TRUE(
          first_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
      TF_ASSERT_OK(ScheduleTask(1, queue.get()));
      // The second batch waits although a batch thread is idle.
      EXPECT_FALSE(second_started.WaitForNotificationWithTimeout(
          absl::Milliseconds(100)));

      finish_first_batch.Notify();
      EXPECT_TRUE(
          second_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
    }
  }
}

TEST(SharedBatchSchedulerInFlightLimitTest,
     InFlightLimitDoesNotStarveLowerPriorityQueue) {
  for (const bool enable_priority_aware_batch_scheduler : {false, true}) {
    SCOPED_TRACE(::testing::Message()
                 << "enable_priority_aware_batch_scheduler="
                 << enable_priority_aware_batch_scheduler);
    TF_ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Scheduler> scheduler,
        CreateSharedBatchScheduler(/*num_batch_threads=*/2, Env::Default(),
                                   /*rank_queues=*/true));

    std::atomic<bool> first_a_claimed = false;
    absl::Notification first_a_started, second_a_started, finish_first_a,
        b_processed;
    QueueOptions queue_a_options =
        CreateUnitBatchQueueOptions(enable_priority_aware_batch_scheduler);
    queue_a_options.max_in_flight_batches = 1;
    std::unique_ptr<Queue> queue_a;
    TF_ASSERT_OK(scheduler->AddQueue(
        queue_a_options,
        [&](std::unique_ptr<Batch<FakeTask>>) {
          if (!first_a_claimed.exchange(true, std::memory_order_relaxed)) {
            first_a_started.Notify();
            finish_first_a.WaitForNotification();
          } else {
            second_a_started.Notify();
          }
        },
        &queue_a));

    QueueOptions queue_b_options =
        CreateUnitBatchQueueOptions(enable_priority_aware_batch_scheduler);
    std::unique_ptr<Queue> queue_b;
    TF_ASSERT_OK(scheduler->AddQueue(
        queue_b_options,
        [&](std::unique_ptr<Batch<FakeTask>>) { b_processed.Notify(); },
        &queue_b));

    absl::Cleanup unblock_first_a = [&finish_first_a] {
      if (!finish_first_a.HasBeenNotified()) {
        finish_first_a.Notify();
      }
    };

    // Fill queue A's single in-flight slot and queue a second higher-priority
    // task ahead of queue B's lower-priority task.
    TF_ASSERT_OK(ScheduleTask(1, queue_a.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    ASSERT_TRUE(
        first_a_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
    TF_ASSERT_OK(ScheduleTask(1, queue_a.get(),
                              tsl::criticality::Criticality::kCriticalPlus));
    // Ensure queue A's queued batch has a strictly earlier start time than
    // queue B's batch so it also outranks queue B when priority-aware batching
    // is disabled.
    absl::SleepFor(absl::Milliseconds(1));
    TF_ASSERT_OK(ScheduleTask(1, queue_b.get(),
                              tsl::criticality::Criticality::kSheddable));

    // Queue B must run on the second batch thread even though queue A has a
    // higher-priority queued batch, because queue A is at its in-flight limit.
    EXPECT_TRUE(b_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
    EXPECT_FALSE(second_a_started.HasBeenNotified());

    finish_first_a.Notify();
    EXPECT_TRUE(
        second_a_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
  }
}

TEST(SharedBatchSchedulerInFlightLimitTest,
     WarmupBatchesDoNotCountTowardsLimit) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  options.num_warmup_batch_threads = 1;
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  absl::Notification warmup_running, finish_warmup, live_processed;
  QueueOptions queue_options = CreateUnitBatchQueueOptions();
  queue_options.max_in_flight_batches = 1;
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(scheduler->AddQueue(
      queue_options,
      [&](std::unique_ptr<Batch<FakeTask>> batch) {
        if (batch->task(0).is_warmup()) {
          warmup_running.Notify();
          finish_warmup.WaitForNotification();
        } else {
          live_processed.Notify();
        }
      },
      &queue));
  absl::Cleanup unblock_warmup = [&finish_warmup] { finish_warmup.Notify(); };

  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);
  TF_ASSERT_OK(queue->Schedule(&warmup_task));
  ASSERT_TRUE(warmup_running.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // The live batch is processed while the warmup batch is still running.
  TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  EXPECT_TRUE(live_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

TEST(SharedBatchSchedulerInFlightLimitTest,
     WarmupBatchesOnBatchThreadsCountTowardsLimit) {
  Scheduler::Options options;
  options.num_batch_threads = 2;
  options.num_warmup_batch_threads = 0;
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  absl::Notification warmup_running, finish_warmup, live_processed;
  QueueOptions queue_options = CreateUnitBatchQueueOptions();
  queue_options.max_in_flight_batches = 1;
  std::unique_ptr<Queue> queue;
  TF_ASSERT_OK(scheduler->AddQueue(
      queue_options,
      [&](std::unique_ptr<Batch<FakeTask>> batch) {
        if (batch->task(0).is_warmup()) {
          warmup_running.Notify();
          finish_warmup.WaitForNotification();
        } else {
          live_processed.Notify();
        }
      },
      &queue));
  absl::Cleanup unblock_warmup = [&finish_warmup] {
    if (!finish_warmup.HasBeenNotified()) {
      finish_warmup.Notify();
    }
  };

  auto warmup_task = std::make_unique<FakeTask>(1);
  warmup_task->set_is_warmup(true);
  TF_ASSERT_OK(queue->Schedule(&warmup_task));
  ASSERT_TRUE(warmup_running.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Without warmup threads, the warmup task runs on a batch thread and holds
  // the queue's single in-flight slot, so the live batch waits although a
  // second batch thread is idle.
  TF_ASSERT_OK(ScheduleTask(1, queue.get()));
  EXPECT_FALSE(
      live_processed.WaitForNotificationWithTimeout(absl::Milliseconds(100)));

  finish_warmup.Notify();
  EXPECT_TRUE(live_processed.WaitForNotificationWithTimeout(absl::Seconds(10)));
}

// Tests that a queue that is closed while it is at its in-flight limit is not
// dropped before the tasks that wait in it are processed.
TEST(SharedBatchSchedulerInFlightLimitTest, ClosedQueueAtLimitIsNotDropped) {
  for (const bool rank_queues : {false, true}) {
    for (const bool enable_priority_aware_batch_scheduler : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rank_queues=" << rank_queues
                   << ", enable_priority_aware_batch_scheduler="
                   << enable_priority_aware_batch_scheduler);
      TF_ASSERT_OK_AND_ASSIGN(
          std::shared_ptr<Scheduler> scheduler,
          CreateSharedBatchScheduler(/*num_batch_threads=*/2, Env::Default(),
                                     rank_queues));
      std::atomic<bool> first_claimed = false;
      std::atomic<int> num_processed_batches = 0;
      absl::Notification first_started, finish_first_batch, queue_destroyed;
      QueueOptions queue_options =
          CreateUnitBatchQueueOptions(enable_priority_aware_batch_scheduler);
      queue_options.max_in_flight_batches = 1;
      std::unique_ptr<Queue> queue;
      TF_ASSERT_OK(scheduler->AddQueue(
          queue_options,
          [&](std::unique_ptr<Batch<FakeTask>>) {
            if (!first_claimed.exchange(true, std::memory_order_relaxed)) {
              first_started.Notify();
              finish_first_batch.WaitForNotification();
            }
            num_processed_batches.fetch_add(1, std::memory_order_relaxed);
          },
          &queue));
      // Declared before `unblock_first_batch`, so that the first batch is
      // unblocked before the thread is joined, even if the test fails.
      std::unique_ptr<Thread> destroy_queue_thread;
      absl::Cleanup unblock_first_batch = [&finish_first_batch] {
        if (!finish_first_batch.HasBeenNotified()) {
          finish_first_batch.Notify();
        }
      };

      TF_ASSERT_OK(ScheduleTask(1, queue.get()));
      ASSERT_TRUE(
          first_started.WaitForNotificationWithTimeout(absl::Seconds(10)));
      TF_ASSERT_OK(ScheduleTask(1, queue.get()));
      TF_ASSERT_OK(ScheduleTask(1, queue.get()));

      // Destroying the queue closes it, and waits until it is empty.
      destroy_queue_thread.reset(
          Env::Default()->StartThread({}, "DestroyQueue", [&] {
            queue.reset();
            queue_destroyed.Notify();
          }));
      EXPECT_FALSE(queue_destroyed.WaitForNotificationWithTimeout(
          absl::Milliseconds(100)));
      EXPECT_EQ(num_processed_batches.load(std::memory_order_relaxed), 0);

      finish_first_batch.Notify();
      EXPECT_TRUE(
          queue_destroyed.WaitForNotificationWithTimeout(absl::Seconds(10)));
      EXPECT_EQ(num_processed_batches.load(std::memory_order_relaxed), 3);
    }
  }
}

TEST(SharedBatchSchedulerInFlightLimitTest, AllowsUpToMaxInFlightBatches) {
  for (bool priority_aware : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "priority_aware=" << priority_aware);
    QueueOptions queue_options = CreateUnitBatchQueueOptions(priority_aware);
    queue_options.max_in_flight_batches = 2;
    internal::Queue<FakeTask> queue(
        queue_options, Env::Default(), /*enable_warmup_queue=*/false,
        [](std::unique_ptr<Batch<FakeTask>>) {}, [] {}, [] {});
    for (int i = 0; i < 3; ++i) {
      auto task = std::make_unique<FakeTask>(1);
      TF_ASSERT_OK(queue.Schedule(&task));
    }

    std::unique_ptr<Batch<FakeTask>> batch_1 = queue.ScheduleBatch();
    ASSERT_NE(batch_1, nullptr);
    std::unique_ptr<Batch<FakeTask>> batch_2 = queue.ScheduleBatch();
    ASSERT_NE(batch_2, nullptr);
    // Two batches are being processed: the third one waits for one of them.
    EXPECT_EQ(queue.ScheduleBatch(), nullptr);

    queue.ProcessBatch(std::move(batch_1), /*padding_task=*/{});
    std::unique_ptr<Batch<FakeTask>> batch_3 = queue.ScheduleBatch();
    ASSERT_NE(batch_3, nullptr);
    queue.ProcessBatch(std::move(batch_2), /*padding_task=*/{});
    queue.ProcessBatch(std::move(batch_3), /*padding_task=*/{});
  }
}

TEST(SharedBatchSchedulerInFlightLimitTest, RejectsNegativeMaxInFlightBatches) {
  Scheduler::Options options;
  options.num_batch_threads = 1;
  std::shared_ptr<Scheduler> scheduler;
  TF_ASSERT_OK(Scheduler::Create(options, &scheduler));

  QueueOptions queue_options = CreateUnitBatchQueueOptions();
  queue_options.max_in_flight_batches = -1;
  std::unique_ptr<Queue> queue;
  EXPECT_THAT(
      scheduler->AddQueue(
          queue_options, [](std::unique_ptr<Batch<FakeTask>>) {}, &queue),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("max_in_flight_batches")));
}

TEST(SharedBatchSchedulerInFlightLimitTest,
     MaxInFlightBatchesNotifiesOnlyWhenSchedulable) {
  for (bool priority_aware : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "priority_aware=" << priority_aware);
    QueueOptions queue_options = CreateUnitBatchQueueOptions(priority_aware);
    queue_options.max_in_flight_batches = 1;
    int schedulable_notifications = 0;
    internal::Queue<FakeTask> queue(
        queue_options, Env::Default(), /*enable_warmup_queue=*/false,
        [](std::unique_ptr<Batch<FakeTask>>) {},
        [&schedulable_notifications] { ++schedulable_notifications; }, [] {});
    auto schedule_unit_task = [&queue] {
      auto task = std::make_unique<FakeTask>(1);
      return queue.Schedule(&task);
    };

    TF_ASSERT_OK(schedule_unit_task());
    EXPECT_EQ(schedulable_notifications, 1);

    std::unique_ptr<Batch<FakeTask>> batch_1 = queue.ScheduleBatch();
    ASSERT_NE(batch_1, nullptr);
    // Clear `schedulable_batch_` while at the in-flight limit so we verify
    // Schedule() suppresses notifications even when `schedulable_batch_` is
    // false.
    EXPECT_EQ(queue.ScheduleBatch(), nullptr);

    // At the in-flight limit, newly scheduled tasks (even across multiple
    // closed/open batches) do not fire a spurious notification, and both
    // PeekBatchPriority() and ScheduleBatch() decline to expose a batch.
    TF_ASSERT_OK(schedule_unit_task());
    TF_ASSERT_OK(schedule_unit_task());
    EXPECT_EQ(schedulable_notifications, 1);
    EXPECT_EQ(queue.PeekBatchPriority(), std::nullopt);
    EXPECT_EQ(queue.ScheduleBatch(), nullptr);

    // Completing batch_1 drops below the limit with queued batches waiting, so
    // ProcessBatch() notifies the scheduler.
    queue.ProcessBatch(std::move(batch_1), /*padding_task=*/{});
    EXPECT_EQ(schedulable_notifications, 2);

    std::unique_ptr<Batch<FakeTask>> batch_2 = queue.ScheduleBatch();
    ASSERT_NE(batch_2, nullptr);
    // Completing batch_2 drops below the limit with one queued batch still
    // waiting, so ProcessBatch() notifies again.
    queue.ProcessBatch(std::move(batch_2), /*padding_task=*/{});
    EXPECT_EQ(schedulable_notifications, 3);

    std::unique_ptr<Batch<FakeTask>> batch_3 = queue.ScheduleBatch();
    ASSERT_NE(batch_3, nullptr);
    // Completing batch_3 with an empty queue does not notify, and resets
    // schedulable state so the next Schedule() notifies immediately.
    queue.ProcessBatch(std::move(batch_3), /*padding_task=*/{});
    EXPECT_EQ(schedulable_notifications, 3);

    TF_ASSERT_OK(schedule_unit_task());
    EXPECT_EQ(schedulable_notifications, 4);
    std::unique_ptr<Batch<FakeTask>> batch_4 = queue.ScheduleBatch();
    ASSERT_NE(batch_4, nullptr);
    queue.ProcessBatch(std::move(batch_4), /*padding_task=*/{});
  }
}

}  // namespace
}  // namespace serving
}  // namespace tensorflow
