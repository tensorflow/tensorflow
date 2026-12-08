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

#include "xla/backends/cpu/runtime/thunk.h"

#include <utility>

#include <gmock/gmock.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/executable_run_options.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/service/cpu/cpu_executable_run_options.h"
#include "xla/service/device_assignment.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::FieldsAre;

TEST(ThunkTest, OkExecuteEvent) {
  auto event = Thunk::OkExecuteEvent();
  ASSERT_TRUE(event.IsConcrete());
}

TEST(ThunkTest, ExecuteSession) {
  Thunk::ExecuteSession session(/*max_workers=*/2, /*split_threshold=*/2);
  EXPECT_EQ(session.num_workers(), 0);

  {  // Test that destructor releases the lock.
    Thunk::ExecuteSession::Lock lock = session.Join();
    EXPECT_TRUE(lock);
    EXPECT_EQ(session.num_workers(), 1);
  }

  EXPECT_EQ(session.num_workers(), 0);

  // Test that we can join the session multiple times.
  Thunk::ExecuteSession::Lock lock0 = session.TryJoin();
  Thunk::ExecuteSession::Lock lock1 = session.TryJoin();

  EXPECT_TRUE(lock0);
  EXPECT_TRUE(lock1);

  EXPECT_EQ(session.num_workers(), 2);

  // At this point we have reached the maximum number of workers.
  Thunk::ExecuteSession::Lock lock2 = session.TryJoin();
  EXPECT_FALSE(lock2);

  EXPECT_EQ(session.num_workers(), 2);

  // Test that `Join` always returns a valid lock.
  Thunk::ExecuteSession::Lock lock3 = session.Join();
  EXPECT_TRUE(lock3);
  EXPECT_EQ(session.num_workers(), 3);

  // Test that we can move the lock and safely destroy it.
  auto sink = [](Thunk::ExecuteSession::Lock lock) {};
  sink(std::move(lock0));
  sink(std::move(lock1));
  sink(std::move(lock3));

  EXPECT_EQ(session.num_workers(), 0);

  // Test that lock is copyable.
  Thunk::ExecuteSession::Lock lock4 = session.Join();
  Thunk::ExecuteSession::Lock lock5 = lock4;

  EXPECT_TRUE(lock4);
  EXPECT_TRUE(lock5);

  EXPECT_EQ(session.num_workers(), 2);
}

TEST(ThunkTest, CollectiveExecuteParams) {
  ExecutableRunOptions run_options;
  run_options.set_device_ordinal(0);

  // Collectives interface initialized with a default implementation.
  TF_ASSERT_OK_AND_ASSIGN(auto params,
                          Thunk::CollectiveExecuteParams::Create(&run_options));
  EXPECT_NE(params.collectives, nullptr);
  EXPECT_FALSE(params.device_placement.has_value());

  // Test forwarding collectives interface from CpuExecutableRunOptions.
  CpuExecutableRunOptions cpu_run_options;
  cpu_run_options.set_collectives(
      reinterpret_cast<CpuCollectives*>(0x12345678));
  run_options.set_cpu_executable_run_options(&cpu_run_options);

  TF_ASSERT_OK_AND_ASSIGN(params,
                          Thunk::CollectiveExecuteParams::Create(&run_options));
  EXPECT_EQ(params.collectives, reinterpret_cast<CpuCollectives*>(0x12345678));
}

TEST(ThunkTest, LogicalDeviceIdUsesCurrentPlacement) {
  DeviceAssignment assignment(/*replica_count=*/2, /*computation_count=*/3);
  // A scan would reject the duplicate device ID.
  assignment.Fill(7);
  ExecutableRunOptions run_options;
  run_options.set_device_ordinal(7);
  run_options.set_device_assignment(&assignment, LogicalDeviceId{1, 2});
  ASSERT_OK_AND_ASSIGN(auto params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(1, 2, 2, 3)));

  assignment.SetValues({4, 5, 6, 8, 9, 7});
  run_options.set_device_assignment(&assignment);
  ASSERT_OK_AND_ASSIGN(params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  std::swap(assignment(0, 0), assignment(1, 2));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(0, 0, 2, 3)));

  std::swap(assignment(0, 0), assignment(1, 2));
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(0, 0, 2, 3)));

  ASSERT_OK_AND_ASSIGN(params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(1, 2, 2, 3)));

  run_options.set_device_assignment(&assignment, LogicalDeviceId{1, 2});
  run_options.set_device_ordinal(7);
  EXPECT_TRUE(run_options.logical_device_id().has_value());
  run_options.set_device_ordinal(4);
  ASSERT_OK_AND_ASSIGN(params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(0, 0, 2, 3)));
}

TEST(ThunkTest, OutOfBoundsLogicalDeviceIdFallsBackToAssignment) {
  DeviceAssignment assignment(/*replica_count=*/2, /*computation_count=*/3);
  assignment.FillIota(0);
  ExecutableRunOptions run_options;
  run_options.set_device_ordinal(5);
  constexpr LogicalDeviceId kInvalidHints[] = {
      {-1, 0}, {2, 0}, {0, -1}, {0, 3}};
  for (LogicalDeviceId hint : kInvalidHints) {
    run_options.set_device_assignment(&assignment, hint);
    ASSERT_OK_AND_ASSIGN(auto params,
                         Thunk::CollectiveExecuteParams::Create(&run_options));
    ASSERT_TRUE(params.device_placement.has_value());
    EXPECT_THAT(params.device_placement->GetCoordinates(),
                IsOkAndHolds(FieldsAre(1, 2, 2, 3)));
  }
}

TEST(ThunkTest, LogicalDeviceIdUsesStreamOrdinal) {
  stream_executor::MockStreamExecutor executor;
  stream_executor::MockStream stream;
  EXPECT_CALL(stream, parent()).WillOnce(::testing::Return(&executor));
  EXPECT_CALL(executor, device_ordinal()).WillOnce(::testing::Return(7));

  DeviceAssignment assignment(/*replica_count=*/1, /*computation_count=*/1);
  assignment(0, 0) = 7;
  ExecutableRunOptions run_options;
  run_options.set_stream(&stream);
  run_options.set_device_assignment(&assignment);
  ASSERT_OK_AND_ASSIGN(auto params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(0, 0, 1, 1)));
}

TEST(ThunkTest, LogicalDeviceIdErrorsDoNotPreventExecutionSetup) {
  ExecutableRunOptions run_options;
  run_options.set_device_ordinal(7);
  // The logical ID alone cannot supply the replica and partition counts.
  run_options.set_device_assignment(nullptr, LogicalDeviceId{0, 0});
  ASSERT_OK_AND_ASSIGN(auto params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  EXPECT_FALSE(params.device_placement.has_value());

  DeviceAssignment assignment(/*replica_count=*/1, /*computation_count=*/1);
  assignment(0, 0) = 8;
  run_options.set_device_assignment(&assignment);
  ASSERT_OK_AND_ASSIGN(params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(params.device_placement.has_value());
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              StatusIs(absl::StatusCode::kInternal));

  assignment(0, 0) = 7;
  EXPECT_THAT(params.device_placement->GetCoordinates(),
              StatusIs(absl::StatusCode::kInternal));
  auto moved_params = std::move(params);
  ASSERT_TRUE(moved_params.device_placement.has_value());
  EXPECT_THAT(moved_params.device_placement->GetCoordinates(),
              StatusIs(absl::StatusCode::kInternal));
  ASSERT_OK_AND_ASSIGN(moved_params,
                       Thunk::CollectiveExecuteParams::Create(&run_options));
  ASSERT_TRUE(moved_params.device_placement.has_value());
  EXPECT_THAT(moved_params.device_placement->GetCoordinates(),
              IsOkAndHolds(FieldsAre(0, 0, 1, 1)));
}

}  // namespace
}  // namespace xla::cpu
