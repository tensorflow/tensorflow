/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/tsl/util/tfevents_writer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/tsl/lib/io/record_reader.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/tfevent.pb.h"
#include "tsl/platform/path.h"
#include "tsl/platform/tstring.h"

namespace tsl {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::EndsWith;
using ::testing::FloatEq;
using ::testing::HasSubstr;
using ::testing::SizeIs;

std::string TestPrefix(absl::string_view name) {
  std::string dir = io::JoinPath(testing::TmpDir(), name);
  Env::Default()->RecursivelyCreateDir(dir).IgnoreError();
  return io::JoinPath(dir, "events");
}

absl::StatusOr<std::vector<TfEvent>> ReadEvents(absl::string_view file_path) {
  std::unique_ptr<RandomAccessFile> file;
  ABSL_RETURN_IF_ERROR(
      Env::Default()->NewRandomAccessFile(std::string(file_path), &file));
  io::RecordReader reader(file.get());
  uint64_t offset = 0;
  tstring record;
  std::vector<TfEvent> events;
  while (true) {
    absl::Status status = reader.ReadRecord(&offset, &record);
    if (absl::IsOutOfRange(status)) {
      break;
    }
    ABSL_RETURN_IF_ERROR(status);
    TfEvent event;
    if (!event.ParseFromString(record)) {
      return absl::DataLossError("Failed to parse TfEvent record.");
    }
    events.push_back(event);
  }
  return events;
}

TEST(TfEventsWriterTest, WritesHeaderAndTfEvents) {
  std::string prefix = TestPrefix("writes_header_and_scalars");
  std::string filename;
  {
    TfEventsWriter writer(prefix);
    EXPECT_TRUE(writer.FileName().empty());

    ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixMillis(100500),
                                 /*step=*/0, "perf/step_time_seconds", 0.25f));
    // Verify 0.0f preserves oneof presence (required by TensorBoard/event_utils
    // readers checking value_case() == kSimpleValue).
    ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(101),
                                 /*step=*/1, "perf/zero_metric", 0.0f));
    ASSERT_OK(writer.WriteScalar(
        /*wall_time=*/absl::FromUnixSeconds(102),
        /*step=*/-1, "/megascale/per_device/collective_e2e_latency", 12.5f));
    ASSERT_OK(writer.Flush());
    filename = std::string(writer.FileName());
    EXPECT_THAT(filename, HasSubstr(".out.tfevents."));
    ASSERT_OK(writer.Close());
    // Repeated Close() is a safe no-op.
    ASSERT_OK(writer.Close());
  }

  ASSERT_OK_AND_ASSIGN(std::vector<TfEvent> events, ReadEvents(filename));
  ASSERT_THAT(events, SizeIs(4));

  // Header event.
  EXPECT_EQ(events[0].what_case(), TfEvent::kFileVersion);
  EXPECT_EQ(events[0].file_version(), "brain.Event:2");
  EXPECT_EQ(events[0].source_metadata().writer(), "tsl.util.tfevents_writer");
  EXPECT_GT(events[0].wall_time(), 0.0);

  // Step 0 scalar.
  EXPECT_EQ(events[1].what_case(), TfEvent::kSummary);
  EXPECT_DOUBLE_EQ(events[1].wall_time(), 100.5);
  EXPECT_EQ(events[1].step(), 0);
  ASSERT_THAT(events[1].summary().value(), SizeIs(1));
  EXPECT_EQ(events[1].summary().value(0).tag(), "perf/step_time_seconds");
  EXPECT_EQ(events[1].summary().value(0).value_case(),
            TfEvent::Summary::Value::kSimpleValue);
  EXPECT_THAT(events[1].summary().value(0).simple_value(), FloatEq(0.25f));

  // Step 1 zero-valued scalar preserves kSimpleValue oneof presence.
  EXPECT_EQ(events[2].what_case(), TfEvent::kSummary);
  EXPECT_EQ(events[2].step(), 1);
  ASSERT_THAT(events[2].summary().value(), SizeIs(1));
  EXPECT_EQ(events[2].summary().value(0).tag(), "perf/zero_metric");
  EXPECT_EQ(events[2].summary().value(0).value_case(),
            TfEvent::Summary::Value::kSimpleValue);
  EXPECT_THAT(events[2].summary().value(0).simple_value(), FloatEq(0.0f));

  // Negative step scalar.
  EXPECT_EQ(events[3].step(), -1);
  ASSERT_THAT(events[3].summary().value(), SizeIs(1));
  EXPECT_EQ(events[3].summary().value(0).tag(),
            "/megascale/per_device/collective_e2e_latency");
  EXPECT_THAT(events[3].summary().value(0).simple_value(), FloatEq(12.5f));
}

TEST(TfEventsWriterTest, InitWithSuffixAndReopenOnDelete) {
  std::string prefix = TestPrefix("init_suffix_and_reopen");
  TfEventsWriter writer(prefix);

  ASSERT_OK(writer.Init(".custom_suffix"));
  std::string first_filename(writer.FileName());
  EXPECT_THAT(first_filename, HasSubstr(".out.tfevents."));
  EXPECT_THAT(first_filename, EndsWith(".custom_suffix"));

  // Calling Init again while the file exists is idempotent.
  ASSERT_OK(writer.Init(".custom_suffix"));
  EXPECT_EQ(writer.FileName(), first_filename);

  // If the file disappears, a subsequent Init() re-initializes to a distinct
  // filename.
  ASSERT_OK(Env::Default()->DeleteFile(first_filename));
  ASSERT_OK(writer.Init(".custom_suffix"));
  EXPECT_NE(writer.FileName(), first_filename);
  ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(200),
                               /*step=*/5, "metric", 3.5f));
  ASSERT_OK(writer.Close());

  ASSERT_OK_AND_ASSIGN(std::vector<TfEvent> events,
                       ReadEvents(writer.FileName()));
  ASSERT_THAT(events, SizeIs(2));
  EXPECT_EQ(events[0].file_version(), "brain.Event:2");
  EXPECT_EQ(events[1].step(), 5);
  ASSERT_THAT(events[1].summary().value(), SizeIs(1));
  EXPECT_THAT(events[1].summary().value(0).simple_value(), FloatEq(3.5f));
}

TEST(TfEventsWriterTest, WriteScalarDoesNotCallFileExistsAndInitHandlesErrors) {
  class StubEnv : public EnvWrapper {
   public:
    explicit StubEnv(Env* target) : EnvWrapper(target) {}

    absl::Status GetFileSystemForFile(absl::string_view fname,
                                      FileSystem** result) override {
      ++get_fs_calls_;
      if (!override_status_.ok()) {
        return override_status_;
      }
      return EnvWrapper::GetFileSystemForFile(fname, result);
    }

    int get_fs_calls() const { return get_fs_calls_; }
    void set_override_status(absl::Status status) {
      override_status_ = std::move(status);
    }

   private:
    int get_fs_calls_ = 0;
    absl::Status override_status_ = absl::OkStatus();
  };

  StubEnv env(Env::Default());
  std::string prefix = TestPrefix("no_file_exists_on_write");
  TfEventsWriter writer(prefix, &env);

  ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(10),
                               /*step=*/0, "tag", 1.0f));
  int calls_after_open = env.get_fs_calls();

  // Subsequent WriteScalar calls must not invoke FileExists (nor re-open/
  // overwrite the file even if FileExists would return NotFound).
  env.set_override_status(absl::NotFoundError("not visible until close"));
  ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(10),
                               /*step=*/1, "tag", 2.0f));
  EXPECT_EQ(env.get_fs_calls(), calls_after_open);

  // Explicit Init() propagates non-NotFound errors without resetting the file.
  env.set_override_status(absl::UnavailableError("transient rpc error"));
  EXPECT_THAT(writer.Init(), StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_EQ(env.get_fs_calls(), calls_after_open + 1);

  ASSERT_OK(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(10),
                               /*step=*/2, "tag", 3.0f));
  ASSERT_OK(writer.Close());

  ASSERT_OK_AND_ASSIGN(std::vector<TfEvent> events,
                       ReadEvents(writer.FileName()));
  ASSERT_THAT(events, SizeIs(4));
  EXPECT_EQ(events[1].step(), 0);
  EXPECT_EQ(events[2].step(), 1);
  EXPECT_EQ(events[3].step(), 2);
}

TEST(TfEventsWriterTest, FailsOnMissingDirectory) {
  std::string bad_prefix =
      io::JoinPath(testing::TmpDir(), "nonexistent_dir_12345", "events");
  TfEventsWriter writer(bad_prefix);
  EXPECT_THAT(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(1),
                                 /*step=*/0, "tag", 1.0f),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(writer.Flush(), IsOk());
  EXPECT_THAT(writer.Close(), IsOk());
}

}  // namespace
}  // namespace tsl
