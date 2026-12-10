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

#ifndef XLA_TSL_PROFILER_UTILS_XCHUNK_XCHUNK_WIRE_SCANNER_H_
#define XLA_TSL_PROFILER_UTILS_XCHUNK_XCHUNK_WIRE_SCANNER_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace tsl::profiler::xchunk {

// Wire-level scanners for serialized profiler protobufs that may exceed the
// 2 GiB (`INT_MAX`) buffer limit of protobuf's `CodedInputStream`.
//
// Lifetime: unless stated otherwise, `absl::string_view` results point into
// the caller's input buffer and are valid only while that buffer is alive and
// unmodified. Fields built by concatenating non-adjacent wire fields are owned
// `std::string`s.

// Protobuf wire types, per https://protobuf.dev/programming-guides/encoding/.
enum class WireType : uint8_t {
  kVarint = 0,
  kFixed64 = 1,
  kLengthDelimited = 2,
  kStartGroup = 3,
  kEndGroup = 4,
  kFixed32 = 5,
};

// One top-level field of a serialized protobuf message.
struct WireField {
  uint32_t field_number = 0;
  WireType wire_type = WireType::kVarint;
  // For `kLengthDelimited` fields, the payload bytes (without the tag and
  // length prefix). Empty for every other wire type.
  absl::string_view payload;
  // The complete encoded field, including its tag.
  absl::string_view raw;
};

// Calls `fn` for each top-level field of the serialized protobuf `message`, in
// wire order, without parsing submessages. Unknown fields, fixed-width fields,
// and (nested) groups are skipped as single fields. Returns `kInternal` on
// malformed or truncated input, or the first non-OK status returned by `fn`.
// `WireField` views point into `message`.
absl::Status ForEachWireField(
    absl::string_view message ABSL_ATTRIBUTE_LIFETIME_BOUND,
    absl::FunctionRef<absl::Status(const WireField&)> fn,
    absl::string_view context_label = "");

// Wire scan result for one `XPlane`.
struct ScannedXPlaneWire {
  // View of `XPlane.name` (the last occurrence on the wire).
  absl::string_view name;
  // Owned concatenation of every non-`lines` field of the `XPlane` (for
  // example `id`, `name`, `event_metadata`, `stat_metadata`, `stats`, and
  // unknown fields), in wire order. Parses as an `XPlane` without lines.
  std::string metadata_wire;
  // Views of each serialized `XLine` payload.
  std::vector<absl::string_view> line_slices;
};

// Wire scan result for one `XLine`.
struct ScannedXLineBatches {
  // Owned concatenation of every non-`events` field of the `XLine`, in wire
  // order. Parses as an `XLine` without events.
  std::string header_wire;
  // Views of contiguous runs of serialized `XLine.events` fields. Each batch
  // parses (or merges) as an `XLine` containing only those events.
  std::vector<absl::string_view> event_batch_wires;
};

// Scans a serialized `XSpace` message at the wire level, extracting the plane
// name, non-line metadata wire bytes, and `XLine` wire slices for each
// `XPlane`. Views in the result point into `space_bytes`.
absl::StatusOr<std::vector<ScannedXPlaneWire>> ScanXSpaceWirePlanes(
    absl::string_view space_bytes ABSL_ATTRIBUTE_LIFETIME_BOUND,
    absl::string_view context_label = "");

// Scans a serialized `XLine` message at the wire level, separating non event
// header fields (`header_wire`) from contiguous wire batches of `XEvent`
// submessages (`event_batch_wires`). The first batch flushes once it reaches
// `first_batch_max_events` events (defaulting to 65536 when 0 is passed), and
// subsequent batches flush once they reach `max_events_per_batch` events
// (defaulting to 524288 when 0 is passed). Any batch (including the first) also
// flushes immediately after appending an event if its wire byte length reaches
// 32 MiB. Views in the result point into `line_bytes`.
absl::StatusOr<ScannedXLineBatches> SplitXLineWireBatches(
    absl::string_view line_bytes ABSL_ATTRIBUTE_LIFETIME_BOUND,
    size_t first_batch_max_events, size_t max_events_per_batch,
    absl::string_view context_label = "");

}  // namespace tsl::profiler::xchunk

#endif  // XLA_TSL_PROFILER_UTILS_XCHUNK_XCHUNK_WIRE_SCANNER_H_
