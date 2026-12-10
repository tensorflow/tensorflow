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

#include "xla/tsl/profiler/utils/xchunk/xchunk_wire_scanner.h"

#include <cstddef>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl::profiler::xchunk {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::tensorflow::profiler::XEvent;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;
using ::testing::HasSubstr;
using ::testing::SizeIs;

TEST(XChunkWireScannerTest, ExtractsPlanesAndSplitsXLineEventBatches) {
  XSpace space;
  space.add_hostnames("test-host");

  XPlane* plane = space.add_planes();
  plane->set_id(7);
  plane->set_name("/host:CPU");
  (*plane->mutable_event_metadata())[1].set_id(1);
  (*plane->mutable_event_metadata())[1].set_name("ev1");
  (*plane->mutable_stat_metadata())[2].set_id(2);
  (*plane->mutable_stat_metadata())[2].set_name("st2");

  XLine* line = plane->add_lines();
  line->set_id(42);
  line->set_display_id(420);
  line->set_name("worker-thread");
  line->set_display_name("Worker Thread");
  line->set_timestamp_ns(123456);
  line->set_duration_ps(999999);
  for (int i = 0; i < 10; ++i) {
    XEvent* ev = line->add_events();
    ev->set_metadata_id(1);
    ev->set_offset_ps(i * 100);
    ev->set_duration_ps(50);
  }

  XPlane* empty_plane = space.add_planes();
  empty_plane->set_id(8);
  empty_plane->set_name("/host:metadata");

  const std::string space_wire = space.SerializeAsString();
  ASSERT_OK_AND_ASSIGN(std::vector<ScannedXPlaneWire> scanned_planes,
                       ScanXSpaceWirePlanes(space_wire, "unit-test"));
  ASSERT_THAT(scanned_planes, SizeIs(2));
  EXPECT_EQ(scanned_planes[0].name, "/host:CPU");
  ASSERT_THAT(scanned_planes[0].line_slices, SizeIs(1));
  EXPECT_EQ(scanned_planes[1].name, "/host:metadata");
  EXPECT_TRUE(scanned_planes[1].line_slices.empty());

  XPlane parsed_meta;
  ASSERT_TRUE(parsed_meta.ParseFromString(scanned_planes[0].metadata_wire));
  EXPECT_EQ(parsed_meta.id(), 7);
  EXPECT_EQ(parsed_meta.name(), "/host:CPU");
  EXPECT_EQ(parsed_meta.event_metadata_size(), 1);
  EXPECT_EQ(parsed_meta.stat_metadata_size(), 1);
  EXPECT_EQ(parsed_meta.lines_size(), 0);

  ASSERT_OK_AND_ASSIGN(
      ScannedXLineBatches line_batches,
      SplitXLineWireBatches(scanned_planes[0].line_slices[0],
                            /*first_batch_max_events=*/3,
                            /*max_events_per_batch=*/4, "unit-test"));
  // 10 events -> batches of size 3, 4, 3.
  ASSERT_THAT(line_batches.event_batch_wires, SizeIs(3));

  XLine header_only;
  ASSERT_TRUE(header_only.ParseFromString(line_batches.header_wire));
  EXPECT_EQ(header_only.id(), 42);
  EXPECT_EQ(header_only.display_id(), 420);
  EXPECT_EQ(header_only.name(), "worker-thread");
  EXPECT_EQ(header_only.display_name(), "Worker Thread");
  EXPECT_EQ(header_only.timestamp_ns(), 123456);
  EXPECT_EQ(header_only.duration_ps(), 999999);
  EXPECT_EQ(header_only.events_size(), 0);

  const std::vector<int> expected_counts = {3, 4, 3};
  int next_idx = 0;
  for (size_t b = 0; b < line_batches.event_batch_wires.size(); ++b) {
    XLine batch_line = header_only;
    ASSERT_TRUE(batch_line.MergeFromString(line_batches.event_batch_wires[b]));
    ASSERT_EQ(batch_line.events_size(), expected_counts[b]);
    for (int j = 0; j < batch_line.events_size(); ++j) {
      EXPECT_EQ(batch_line.events(j).offset_ps(), (next_idx + j) * 100);
    }
    next_idx += batch_line.events_size();
  }
}

TEST(XChunkWireScannerTest, RejectsMalformedAndTruncatedWirePayloads) {
  const std::string zero_tag("\x00", 1);
  EXPECT_THAT(ScanXSpaceWirePlanes(zero_tag),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(SplitXLineWireBatches(zero_tag, 10, 10),
              StatusIs(absl::StatusCode::kInternal));

  // Truncated length delimited XLine.events field (tag = (4 << 3) | 2 = 0x22,
  // length = 50, but only 2 bytes follow).
  constexpr absl::string_view truncated_event("\x22\x32\x01\x02", 4);
  EXPECT_THAT(SplitXLineWireBatches(truncated_event, 10, 10),
              StatusIs(absl::StatusCode::kInternal));

  // Truncated length delimited XSpace.planes field (tag = (1 << 3) | 2 = 0x0a,
  // length = 20, 1 byte follows).
  constexpr absl::string_view truncated_plane("\x0a\x14\x01", 3);
  EXPECT_THAT(ScanXSpaceWirePlanes(truncated_plane),
              StatusIs(absl::StatusCode::kInternal));

  // Empty XSpace is valid and returns zero planes.
  EXPECT_THAT(ScanXSpaceWirePlanes(""), IsOkAndHolds(SizeIs(0)));

  // Empty context_label omits trailing " in ", non-empty includes it.
  EXPECT_THAT(ScanXSpaceWirePlanes(zero_tag),
              StatusIs(absl::StatusCode::kInternal, "Invalid XSpace tag"));
  EXPECT_THAT(
      ScanXSpaceWirePlanes(zero_tag, "test_ctx"),
      StatusIs(absl::StatusCode::kInternal, "Invalid XSpace tag in test_ctx"));
}

TEST(XChunkWireScannerTest, SkipsFixedWidthAndGroupFieldsAndRejectsInvalid) {
  // Unknown fixed32 (field 10, wire type 5), fixed64 (field 11, wire type 1),
  // and nested group (field 12, wire type 3..4) preceding a valid XPlane.
  std::string wire;
  // field 10 fixed32: tag = (10 << 3) | 5 = 0x55, 4 bytes
  wire.push_back(0x55);
  wire.append(4, '\x01');
  // field 11 fixed64: tag = (11 << 3) | 1 = 0x59, 8 bytes
  wire.push_back(0x59);
  wire.append(8, '\x02');
  // field 12 start group: tag = (12 << 3) | 3 = 0x63
  wire.push_back(0x63);
  // inner varint field 1: tag = 0x08, value = 0x01
  wire.push_back(0x08);
  wire.push_back(0x01);
  // field 12 end group: tag = (12 << 3) | 4 = 0x64
  wire.push_back(0x64);

  XSpace space;
  space.add_planes()->set_name("after-unknown-fields");
  wire.append(space.SerializeAsString());

  ASSERT_OK_AND_ASSIGN(std::vector<ScannedXPlaneWire> planes,
                       ScanXSpaceWirePlanes(wire));
  ASSERT_EQ(planes.size(), 1);
  EXPECT_EQ(planes[0].name, "after-unknown-fields");

  // Invalid wire type 6 on field 10: tag = (10 << 3) | 6 = 0x56.
  const std::string invalid_wire_type("\x56\x00", 2);
  EXPECT_THAT(ScanXSpaceWirePlanes(invalid_wire_type),
              StatusIs(absl::StatusCode::kInternal));

  // Exactly 64 nested groups succeeds.
  constexpr int kMaxGroupDepth = 64;
  std::string ok_groups;
  for (int i = 0; i < kMaxGroupDepth; ++i) {
    ok_groups.push_back(0x63);  // field 12 start group
  }
  for (int i = 0; i < kMaxGroupDepth; ++i) {
    ok_groups.push_back(0x64);  // field 12 end group
  }
  EXPECT_THAT(ScanXSpaceWirePlanes(ok_groups), IsOk());

  // Exceeding 64 nested groups (65 nested groups) fails cleanly.
  std::string deep_groups;
  for (int i = 0; i < kMaxGroupDepth + 1; ++i) {
    deep_groups.push_back(0x63);  // field 12 start group
  }
  for (int i = 0; i < kMaxGroupDepth + 1; ++i) {
    deep_groups.push_back(0x64);  // field 12 end group
  }
  EXPECT_THAT(
      ScanXSpaceWirePlanes(deep_groups),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));
}

TEST(XChunkWireScannerTest, SplitXLineWireBatchesFlushesAt32MiBBoundary) {
  XLine line;
  line.set_id(1);
  XEvent* ev1 = line.add_events();
  ev1->set_offset_ps(10);
  // Each XEvent is ~17 MiB so ev1 + ev2 exceeds 32 MiB after ev2 is appended,
  // flushing batch 0 with {ev1, ev2} even though max_events_per_batch is 100.
  ev1->add_stats()->set_bytes_value(std::string(17 << 20, 'a'));
  XEvent* ev2 = line.add_events();
  ev2->set_offset_ps(20);
  ev2->add_stats()->set_bytes_value(std::string(17 << 20, 'b'));
  // A third event starts batch 1.
  XEvent* ev3 = line.add_events();
  ev3->set_offset_ps(30);

  const std::string line_wire = line.SerializeAsString();
  ASSERT_OK_AND_ASSIGN(
      ScannedXLineBatches batches,
      SplitXLineWireBatches(line_wire, /*first_batch_max_events=*/100,
                            /*max_events_per_batch=*/100));
  ASSERT_EQ(batches.event_batch_wires.size(), 2);

  XLine batch0;
  ASSERT_TRUE(batch0.ParseFromString(batches.event_batch_wires[0]));
  ASSERT_EQ(batch0.events_size(), 2);
  EXPECT_EQ(batch0.events(0).offset_ps(), 10);
  EXPECT_EQ(batch0.events(1).offset_ps(), 20);

  XLine batch1;
  ASSERT_TRUE(batch1.ParseFromString(batches.event_batch_wires[1]));
  ASSERT_EQ(batch1.events_size(), 1);
  EXPECT_EQ(batch1.events(0).offset_ps(), 30);
}

TEST(XChunkWireScannerTest,
     SplitXLineWireBatchesUsesZeroLimitDefaultsAndFlushesOnHeaderFields) {
  {
    XLine line;
    line.set_id(9);
    constexpr int kFirstBatchDefault = 65536;
    constexpr int kBatchDefault = 524288;
    constexpr int kTotalEvents = kFirstBatchDefault + kBatchDefault + 1;
    for (int i = 0; i < kTotalEvents; ++i) {
      line.add_events()->set_offset_ps(i);
    }
    const std::string line_wire = line.SerializeAsString();
    ASSERT_OK_AND_ASSIGN(
        ScannedXLineBatches batches,
        SplitXLineWireBatches(line_wire, /*first_batch_max_events=*/0,
                              /*max_events_per_batch=*/0));
    ASSERT_EQ(batches.event_batch_wires.size(), 3);

    const std::vector<int> expected_sizes = {kFirstBatchDefault, kBatchDefault,
                                             1};
    int next_offset = 0;
    for (size_t b = 0; b < batches.event_batch_wires.size(); ++b) {
      XLine parsed;
      ASSERT_TRUE(parsed.ParseFromString(batches.event_batch_wires[b]));
      ASSERT_EQ(parsed.events_size(), expected_sizes[b]);
      EXPECT_EQ(parsed.events(0).offset_ps(), next_offset);
      EXPECT_EQ(parsed.events(parsed.events_size() - 1).offset_ps(),
                next_offset + expected_sizes[b] - 1);
      next_offset += expected_sizes[b];
    }
  }

  {
    XLine seg1;
    seg1.set_id(42);
    seg1.add_events()->set_offset_ps(10);
    seg1.add_events()->set_offset_ps(20);

    XLine seg2;
    // Field number 2 (`name`) precedes field number 4 (`events`) on the wire,
    // so `seg2`'s non-event header field lands between `seg1` and `seg2`
    // events.
    seg2.set_name("worker");
    seg2.set_display_id(420);
    seg2.add_events()->set_offset_ps(30);
    seg2.add_events()->set_offset_ps(40);
    seg2.add_events()->set_offset_ps(50);

    std::string interleaved = seg1.SerializeAsString();
    interleaved.append(seg2.SerializeAsString());

    ASSERT_OK_AND_ASSIGN(
        ScannedXLineBatches batches,
        SplitXLineWireBatches(interleaved, /*first_batch_max_events=*/5,
                              /*max_events_per_batch=*/2));
    XLine header;
    ASSERT_TRUE(header.ParseFromString(batches.header_wire));
    EXPECT_EQ(header.id(), 42);
    EXPECT_EQ(header.name(), "worker");
    EXPECT_EQ(header.display_id(), 420);
    EXPECT_EQ(header.events_size(), 0);

    ASSERT_EQ(batches.event_batch_wires.size(), 3);
    const std::vector<std::vector<int>> expected_offsets = {
        {10, 20}, {30, 40}, {50}};
    for (size_t b = 0; b < batches.event_batch_wires.size(); ++b) {
      XLine parsed;
      ASSERT_TRUE(parsed.ParseFromString(batches.event_batch_wires[b]));
      ASSERT_EQ(parsed.events_size(), expected_offsets[b].size());
      for (int j = 0; j < parsed.events_size(); ++j) {
        EXPECT_EQ(parsed.events(j).offset_ps(), expected_offsets[b][j]);
      }
    }
  }
}

TEST(XChunkWireScannerTest, RejectsAllWireScannerErrorBranches) {
  // Invalid XSpace field (wire type 6 on field 10).
  EXPECT_THAT(
      ScanXSpaceWirePlanes(std::string("\x56\x00", 2)),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));

  // Invalid XPlane tag (0 inside XSpace.planes).
  EXPECT_THAT(
      ScanXSpaceWirePlanes(std::string("\x0a\x01\x00", 3)),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XPlane tag")));

  // Truncated XLine inside XPlane (XPlane.lines = field 3 wire type 2 = 0x1a).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x0a\x03\x1a\x14\x01"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Truncated XLine")));

  // Truncated XPlane.name (field 2 wire type 2 = 0x12).
  EXPECT_THAT(ScanXSpaceWirePlanes("\x0a\x03\x12\x14\x01"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Truncated XPlane.name")));

  // Invalid XPlane field (wire type 6 on field 10 inside XPlane).
  EXPECT_THAT(
      ScanXSpaceWirePlanes(std::string("\x0a\x02\x56\x00", 4)),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XPlane field")));

  // Invalid XLine field (wire type 6 on field 10).
  EXPECT_THAT(
      SplitXLineWireBatches(std::string("\x56\x00", 2), 10, 10),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XLine field")));

  // Truncated fixed32 (< 4 bytes).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x55\x01\x02"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));

  // Truncated fixed64 (< 8 bytes).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x59\x01\x02\x03"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));

  // Truncated length_delimited unknown field (field 10 wire type 2 = 0x52).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x52\x0a\x01\x02"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));

  // Unclosed StartGroup (EOF before EndGroup).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x63\x08\x01"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));
}

TEST(XChunkWireScannerTest,
     GroupNestingLimitAllowsNonEmptyDepth64AndRejects65) {
  constexpr int kMaxGroupDepth = 64;
  constexpr char kStartByte = 0x53;  // (10 << 3) | 3 (StartGroup)
  constexpr char kEndByte = 0x54;    // (10 << 3) | 4 (EndGroup)

  // 64 nested non-empty groups (1 outer tag + 63 inner start tags) succeed.
  std::string valid_nested(kMaxGroupDepth, kStartByte);
  valid_nested.append("\x08\x01");
  valid_nested.append(kMaxGroupDepth, kEndByte);
  EXPECT_THAT(ScanXSpaceWirePlanes(valid_nested), IsOk());

  // 65 nested groups exceed the nesting limit and are rejected.
  std::string too_deep(kMaxGroupDepth + 1, kStartByte);
  too_deep.append(kMaxGroupDepth + 1, kEndByte);
  EXPECT_THAT(
      ScanXSpaceWirePlanes(too_deep),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));
}

// Returns true if `view` lies entirely within `buffer`.
bool IsSubviewOf(absl::string_view view, absl::string_view buffer) {
  return view.data() >= buffer.data() &&
         view.data() + view.size() <= buffer.data() + buffer.size();
}

TEST(XChunkWireScannerTest, ResultViewsPointIntoInputBuffer) {
  XSpace space;
  XPlane* plane = space.add_planes();
  plane->set_name("host");
  XLine* line = plane->add_lines();
  line->set_id(1);
  line->add_events()->set_offset_ps(42);
  line->add_events()->set_offset_ps(43);
  const std::string space_wire = space.SerializeAsString();

  ASSERT_OK_AND_ASSIGN(std::vector<ScannedXPlaneWire> planes,
                       ScanXSpaceWirePlanes(space_wire));
  ASSERT_EQ(planes.size(), 1);
  EXPECT_EQ(planes[0].name, "host");
  EXPECT_TRUE(IsSubviewOf(planes[0].name, space_wire));
  ASSERT_EQ(planes[0].line_slices.size(), 1);
  const absl::string_view line_wire = planes[0].line_slices[0];
  EXPECT_TRUE(IsSubviewOf(line_wire, space_wire));

  ASSERT_OK_AND_ASSIGN(ScannedXLineBatches batches,
                       SplitXLineWireBatches(line_wire, 1, 1));
  ASSERT_EQ(batches.event_batch_wires.size(), 2);
  for (absl::string_view batch : batches.event_batch_wires) {
    EXPECT_TRUE(IsSubviewOf(batch, line_wire));
  }
  XLine parsed;
  ASSERT_TRUE(parsed.ParseFromString(batches.header_wire));
  ASSERT_TRUE(parsed.MergeFromString(batches.event_batch_wires[0]));
  ASSERT_TRUE(parsed.MergeFromString(batches.event_batch_wires[1]));
  EXPECT_EQ(parsed.id(), 1);
  ASSERT_EQ(parsed.events_size(), 2);
  EXPECT_EQ(parsed.events(0).offset_ps(), 42);
  EXPECT_EQ(parsed.events(1).offset_ps(), 43);
}

TEST(XChunkWireScannerTest, MetadataWireKeepsAllNonLineFields) {
  XPlane plane;
  plane.set_id(3);
  plane.set_name("host");
  plane.add_stats()->set_metadata_id(5);
  plane.add_lines()->set_id(1);
  XSpace space;
  *space.add_planes() = plane;
  const std::string space_wire = space.SerializeAsString();

  ASSERT_OK_AND_ASSIGN(std::vector<ScannedXPlaneWire> planes,
                       ScanXSpaceWirePlanes(space_wire));
  ASSERT_EQ(planes.size(), 1);
  XPlane parsed_meta;
  ASSERT_TRUE(parsed_meta.ParseFromString(planes[0].metadata_wire));
  EXPECT_EQ(parsed_meta.id(), 3);
  EXPECT_EQ(parsed_meta.name(), "host");
  ASSERT_EQ(parsed_meta.stats_size(), 1);
  EXPECT_EQ(parsed_meta.stats(0).metadata_id(), 5);
  EXPECT_EQ(parsed_meta.lines_size(), 0);
}

TEST(XChunkWireScannerTest, RejectsStrayAndMismatchedEndGroupTags) {
  // Stray EndGroup for field 12: tag = (12 << 3) | 4 = 0x64.
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x64"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));
  EXPECT_THAT(
      SplitXLineWireBatches("\x64", 10, 10),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XLine field")));
  EXPECT_THAT(ForEachWireField(
                  "\x64", [](const WireField&) { return absl::OkStatus(); }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Invalid wire field 12")));

  // StartGroup for field 12 (0x63) closed by EndGroup for field 13 (0x6c).
  EXPECT_THAT(
      ScanXSpaceWirePlanes("\x63\x6c"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Invalid XSpace field")));
}

TEST(XChunkWireScannerTest, SplitsEmptyAndHeaderOnlyXLines) {
  ASSERT_OK_AND_ASSIGN(ScannedXLineBatches empty,
                       SplitXLineWireBatches("", 10, 10));
  EXPECT_TRUE(empty.header_wire.empty());
  EXPECT_TRUE(empty.event_batch_wires.empty());

  XLine line;
  line.set_id(7);
  line.set_name("header-only");
  const std::string line_wire = line.SerializeAsString();
  ASSERT_OK_AND_ASSIGN(ScannedXLineBatches header_only,
                       SplitXLineWireBatches(line_wire, 10, 10));
  EXPECT_EQ(header_only.header_wire, line_wire);
  EXPECT_TRUE(header_only.event_batch_wires.empty());
}

TEST(XChunkWireScannerTest, SplitXLineWireBatchesFormatsContextLabel) {
  const std::string invalid_field("\x56\x00", 2);
  EXPECT_THAT(SplitXLineWireBatches(invalid_field, 10, 10),
              StatusIs(absl::StatusCode::kInternal, "Invalid XLine field"));
  EXPECT_THAT(
      SplitXLineWireBatches(invalid_field, 10, 10, "test_ctx"),
      StatusIs(absl::StatusCode::kInternal, "Invalid XLine field in test_ctx"));
}

TEST(XChunkWireScannerTest, ForEachWireFieldVisitsTopLevelFields) {
  XPlane plane;
  plane.set_id(3);               // field 1, varint
  plane.set_name("host");        // field 2, length-delimited
  plane.add_lines()->set_id(1);  // field 3, length-delimited
  std::string wire = plane.SerializeAsString();
  // Unknown fixed32 (field 10), fixed64 (field 11), and group (field 12).
  wire.append("\x55\x01\x02\x03\x04", 5);
  wire.append("\x59\x01\x02\x03\x04\x05\x06\x07\x08", 9);
  wire.append("\x63\x08\x01\x64", 4);

  std::vector<WireField> fields;
  ASSERT_THAT(ForEachWireField(wire,
                               [&](const WireField& field) {
                                 fields.push_back(field);
                                 return absl::OkStatus();
                               }),
              IsOk());
  ASSERT_THAT(fields, SizeIs(6));
  EXPECT_EQ(fields[0].field_number, XPlane::kIdFieldNumber);
  EXPECT_EQ(fields[0].wire_type, WireType::kVarint);
  EXPECT_TRUE(fields[0].payload.empty());
  EXPECT_EQ(fields[1].field_number, XPlane::kNameFieldNumber);
  EXPECT_EQ(fields[1].wire_type, WireType::kLengthDelimited);
  EXPECT_EQ(fields[1].payload, "host");
  EXPECT_TRUE(IsSubviewOf(fields[1].payload, wire));
  EXPECT_EQ(fields[2].field_number, XPlane::kLinesFieldNumber);
  XLine parsed_line;
  ASSERT_TRUE(parsed_line.ParseFromString(fields[2].payload));
  EXPECT_EQ(parsed_line.id(), 1);
  EXPECT_EQ(fields[3].wire_type, WireType::kFixed32);
  EXPECT_EQ(fields[3].raw.size(), 5);
  EXPECT_EQ(fields[4].wire_type, WireType::kFixed64);
  EXPECT_EQ(fields[4].raw.size(), 9);
  EXPECT_EQ(fields[5].field_number, 12);
  EXPECT_EQ(fields[5].wire_type, WireType::kStartGroup);
  EXPECT_EQ(fields[5].raw.size(), 4);

  // Concatenating every `raw` field reproduces the input.
  std::string reassembled;
  for (const WireField& field : fields) {
    reassembled.append(field.raw);
  }
  EXPECT_EQ(reassembled, wire);
}

TEST(XChunkWireScannerTest, ForEachWireFieldReportsErrors) {
  auto ok_fn = [](const WireField&) { return absl::OkStatus(); };
  EXPECT_THAT(ForEachWireField("", ok_fn), IsOk());
  EXPECT_THAT(ForEachWireField(std::string("\x00", 1), ok_fn),
              StatusIs(absl::StatusCode::kInternal, "Invalid wire tag"));
  EXPECT_THAT(
      ForEachWireField(std::string("\x00", 1), ok_fn, "test_ctx"),
      StatusIs(absl::StatusCode::kInternal, "Invalid wire tag in test_ctx"));
  // Truncated length-delimited field 1 (length 20, 1 byte follows).
  EXPECT_THAT(ForEachWireField("\x0a\x14\x01", ok_fn),
              StatusIs(absl::StatusCode::kInternal,
                       "Truncated length-delimited field 1"));
  // Truncated fixed64 on field 11.
  EXPECT_THAT(ForEachWireField("\x59\x01\x02", ok_fn),
              StatusIs(absl::StatusCode::kInternal, "Invalid wire field 11"));
  // 65 nested groups exceed the nesting limit; 64 succeed.
  std::string ok_groups(64, '\x63');
  ok_groups.append(64, '\x64');
  EXPECT_THAT(ForEachWireField(ok_groups, ok_fn), IsOk());
  std::string deep_groups(65, '\x63');
  deep_groups.append(65, '\x64');
  EXPECT_THAT(ForEachWireField(deep_groups, ok_fn),
              StatusIs(absl::StatusCode::kInternal, "Invalid wire field 12"));

  // A callback error stops iteration and is returned unchanged.
  int calls = 0;
  EXPECT_THAT(ForEachWireField("\x08\x01\x08\x02",
                               [&](const WireField&) {
                                 ++calls;
                                 return absl::CancelledError("stop");
                               }),
              StatusIs(absl::StatusCode::kCancelled, "stop"));
  EXPECT_EQ(calls, 1);
}

}  // namespace
}  // namespace tsl::profiler::xchunk
