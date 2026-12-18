/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/time/time.h"
#include "third_party/protobuf/descriptor.h"
#include "xla/tsl/util/tfevent.pb.h"
#include "xla/tsl/util/tfevents_writer.h"
#include "tensorflow/core/framework/summary.pb.h"
#include "tensorflow/core/lib/io/path.h"
#include "tensorflow/core/lib/io/record_reader.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/protobuf.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/util/event.pb.h"

namespace tensorflow {
namespace {

using ::absl_testing::IsOk;
using ::testing::FloatEq;
using ::testing::SizeIs;

void VerifyMessageWireCompatible(const protobuf::Descriptor* subset_desc,
                                 const protobuf::Descriptor* full_desc) {
  EXPECT_NE(subset_desc, nullptr);
  EXPECT_NE(full_desc, nullptr);
  if (subset_desc == nullptr || full_desc == nullptr) {
    return;
  }

  for (int i = 0; i < subset_desc->field_count(); ++i) {
    const protobuf::FieldDescriptor* subset_field = subset_desc->field(i);
    const protobuf::FieldDescriptor* full_field =
        full_desc->FindFieldByNumber(subset_field->number());
    EXPECT_NE(full_field, nullptr)
        << "Field " << subset_field->full_name() << " (number "
        << subset_field->number() << ") missing in " << full_desc->full_name();
    if (full_field == nullptr) {
      continue;
    }

    EXPECT_EQ(subset_field->name(), full_field->name())
        << "Field name mismatch for number " << subset_field->number() << " in "
        << subset_desc->full_name();
    EXPECT_EQ(subset_field->type(), full_field->type())
        << "Field type mismatch for " << subset_field->full_name();
    EXPECT_EQ(subset_field->is_repeated(), full_field->is_repeated())
        << "Field cardinality mismatch for " << subset_field->full_name();

    const protobuf::OneofDescriptor* subset_oneof =
        subset_field->real_containing_oneof();
    const protobuf::OneofDescriptor* full_oneof =
        full_field->real_containing_oneof();
    EXPECT_EQ(subset_oneof != nullptr, full_oneof != nullptr)
        << "Oneof presence mismatch for " << subset_field->full_name();
    if (subset_oneof != nullptr && full_oneof != nullptr) {
      EXPECT_EQ(subset_oneof->name(), full_oneof->name())
          << "Oneof name mismatch for " << subset_field->full_name();
    }

    if (subset_field->type() == protobuf::FieldDescriptor::TYPE_MESSAGE &&
        full_field->type() == protobuf::FieldDescriptor::TYPE_MESSAGE) {
      VerifyMessageWireCompatible(subset_field->message_type(),
                                  full_field->message_type());
    }
  }
}

TEST(TfEventsCompatTest, DescriptorMatchesTensorFlowEvent) {
  VerifyMessageWireCompatible(tsl::TfEvent::descriptor(), Event::descriptor());
}

TEST(TfEventsCompatTest, TslToTensorFlowProtoRoundTrip) {
  // Header event.
  tsl::TfEvent tsl_header;
  tsl_header.set_wall_time(1700000000.5);
  tsl_header.set_file_version("brain.Event:2");
  tsl_header.mutable_source_metadata()->set_writer("tsl.util.tfevents_writer");

  Event tf_header;
  ASSERT_TRUE(tf_header.ParseFromString(tsl_header.SerializeAsString()));
  EXPECT_DOUBLE_EQ(tf_header.wall_time(), 1700000000.5);
  EXPECT_EQ(tf_header.what_case(), Event::kFileVersion);
  EXPECT_EQ(tf_header.file_version(), "brain.Event:2");
  EXPECT_EQ(tf_header.source_metadata().writer(), "tsl.util.tfevents_writer");

  // Scalar summary event, including 0.0f oneof presence and negative step.
  tsl::TfEvent tsl_scalar;
  tsl_scalar.set_wall_time(1700000001.25);
  tsl_scalar.set_step(-1);
  auto* v0 = tsl_scalar.mutable_summary()->add_value();
  v0->set_tag("perf/step_time_seconds");
  v0->set_simple_value(0.25f);
  auto* v1 = tsl_scalar.mutable_summary()->add_value();
  v1->set_tag("perf/zero_metric");
  v1->set_simple_value(0.0f);

  Event tf_scalar;
  ASSERT_TRUE(tf_scalar.ParseFromString(tsl_scalar.SerializeAsString()));
  EXPECT_DOUBLE_EQ(tf_scalar.wall_time(), 1700000001.25);
  EXPECT_EQ(tf_scalar.step(), -1);
  EXPECT_EQ(tf_scalar.what_case(), Event::kSummary);
  ASSERT_THAT(tf_scalar.summary().value(), SizeIs(2));
  EXPECT_EQ(tf_scalar.summary().value(0).tag(), "perf/step_time_seconds");
  EXPECT_EQ(tf_scalar.summary().value(0).value_case(),
            Summary::Value::kSimpleValue);
  EXPECT_THAT(tf_scalar.summary().value(0).simple_value(), FloatEq(0.25f));
  EXPECT_EQ(tf_scalar.summary().value(1).tag(), "perf/zero_metric");
  EXPECT_EQ(tf_scalar.summary().value(1).value_case(),
            Summary::Value::kSimpleValue);
  EXPECT_THAT(tf_scalar.summary().value(1).simple_value(), FloatEq(0.0f));
}

TEST(TfEventsCompatTest, TensorFlowToTslProtoRoundTrip) {
  Event tf_event;
  tf_event.set_wall_time(42.5);
  tf_event.set_step(7);
  Summary::Value* val = tf_event.mutable_summary()->add_value();
  val->set_tag("loss");
  val->set_simple_value(1.5f);

  tsl::TfEvent tsl_event;
  ASSERT_TRUE(tsl_event.ParseFromString(tf_event.SerializeAsString()));
  EXPECT_DOUBLE_EQ(tsl_event.wall_time(), 42.5);
  EXPECT_EQ(tsl_event.step(), 7);
  EXPECT_EQ(tsl_event.what_case(), tsl::TfEvent::kSummary);
  ASSERT_THAT(tsl_event.summary().value(), SizeIs(1));
  EXPECT_EQ(tsl_event.summary().value(0).tag(), "loss");
  EXPECT_EQ(tsl_event.summary().value(0).value_case(),
            tsl::TfEvent::Summary::Value::kSimpleValue);
  EXPECT_THAT(tsl_event.summary().value(0).simple_value(), FloatEq(1.5f));
}

TEST(TfEventsCompatTest, TfEventsWriterReadableByTensorFlow) {
  std::string dir = io::JoinPath(testing::TmpDir(), "tfevents_compat_test");
  ASSERT_THAT(Env::Default()->RecursivelyCreateDir(dir), IsOk());
  std::string prefix = io::JoinPath(dir, "events");

  std::string filename;
  {
    tsl::TfEventsWriter writer(prefix);
    ASSERT_THAT(writer.WriteScalar(/*wall_time=*/absl::FromUnixMillis(100500),
                                   /*step=*/0, "perf/step_time_seconds", 0.25f),
                IsOk());
    ASSERT_THAT(writer.WriteScalar(/*wall_time=*/absl::FromUnixSeconds(101),
                                   /*step=*/1, "perf/zero_metric", 0.0f),
                IsOk());
    filename = std::string(writer.FileName());
    ASSERT_THAT(writer.Close(), IsOk());
  }

  std::unique_ptr<RandomAccessFile> file;
  ASSERT_THAT(Env::Default()->NewRandomAccessFile(filename, &file), IsOk());
  io::RecordReader reader(file.get());
  uint64_t offset = 0;
  tstring record;
  std::vector<Event> events;
  while (true) {
    absl::Status status = reader.ReadRecord(&offset, &record);
    if (absl::IsOutOfRange(status)) {
      break;
    }
    ASSERT_THAT(status, IsOk());
    Event event;
    ASSERT_TRUE(event.ParseFromString(record));
    events.push_back(event);
  }

  ASSERT_THAT(events, SizeIs(3));
  EXPECT_EQ(events[0].what_case(), Event::kFileVersion);
  EXPECT_EQ(events[0].file_version(), "brain.Event:2");
  EXPECT_EQ(events[0].source_metadata().writer(), "tsl.util.tfevents_writer");

  EXPECT_EQ(events[1].what_case(), Event::kSummary);
  EXPECT_DOUBLE_EQ(events[1].wall_time(), 100.5);
  EXPECT_EQ(events[1].step(), 0);
  ASSERT_THAT(events[1].summary().value(), SizeIs(1));
  EXPECT_EQ(events[1].summary().value(0).tag(), "perf/step_time_seconds");
  EXPECT_EQ(events[1].summary().value(0).value_case(),
            Summary::Value::kSimpleValue);
  EXPECT_THAT(events[1].summary().value(0).simple_value(), FloatEq(0.25f));

  EXPECT_EQ(events[2].what_case(), Event::kSummary);
  EXPECT_EQ(events[2].step(), 1);
  ASSERT_THAT(events[2].summary().value(), SizeIs(1));
  EXPECT_EQ(events[2].summary().value(0).tag(), "perf/zero_metric");
  EXPECT_EQ(events[2].summary().value(0).value_case(),
            Summary::Value::kSimpleValue);
  EXPECT_THAT(events[2].summary().value(0).simple_value(), FloatEq(0.0f));
}

}  // namespace
}  // namespace tensorflow
