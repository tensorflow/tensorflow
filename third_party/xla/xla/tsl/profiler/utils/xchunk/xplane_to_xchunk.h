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

#ifndef XLA_TSL_PROFILER_UTILS_XCHUNK_XPLANE_TO_XCHUNK_H_
#define XLA_TSL_PROFILER_UTILS_XCHUNK_XPLANE_TO_XCHUNK_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xchunk/xchunk.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl::profiler::xchunk {

struct XChunkOptions {
  // Maximum number of events per XChunkEvents message.
  size_t max_events_per_chunk = 32768;
  // Whether to emit generic XStat columns. The trace viewer first load does
  // not need them (only the special stats: flow, group id, async, step name
  // and counter values, which are always emitted).
  bool include_stats = false;
};

// Receives the XChunk messages of a stream, in order.
using XChunkSink = absl::FunctionRef<void(XChunk&&)>;

struct ChunkXPlaneStats {
  size_t num_lines = 0;
  size_t num_events = 0;  // non-internal events emitted
  size_t num_chunks = 0;
};

// Converts one XPlane into an XChunkPlane message followed by the XChunkEvents
// of every non-empty line, in line order. Within a line, events are emitted in
// (offset ascending, duration descending) order, which is the order the trace
// viewer consumes them in. Internal events (tsl::profiler::IsInternalEvent)
// are dropped.
// `plane_index` must be unique within the stream. `process_id` /
// `process_name` are the trace viewer process ("pid") the plane maps to (see
// TraceViewerProcessId).
ChunkXPlaneStats ChunkXPlane(const tensorflow::profiler::XPlane& plane,
                             uint32_t plane_index, uint32_t process_id,
                             absl::string_view process_name,
                             const XChunkOptions& options, XChunkSink sink);

// Stateful chunker for streaming an XPlane whose XLines (and XLine event
// slices) arrive incrementally across multiple Riegeli records without merging
// them into a monolithic XSpace/XPlane first.
class StreamingPlaneChunker {
 public:
  // The chunks of one line (or line slice) built by `ChunkLineDetached`.
  struct DetachedLine {
    int64_t line_id = 0;
    std::vector<XChunk> chunks;  // chunk indices relative to the line slice
    size_t num_events = 0;
    bool is_last_slice = true;
  };

  // Builds the metadata tables from `metadata_plane` (which contains
  // event_metadata and stat_metadata) and immediately emits the XChunkPlane
  // header to `sink`. If `host_id >= 0`, host correlation/producer/consumer
  // stats are converted into XFlow stats on the fly.
  StreamingPlaneChunker(const tensorflow::profiler::XPlane& metadata_plane,
                        uint32_t plane_index, uint32_t process_id,
                        absl::string_view process_name, int32_t host_id,
                        const XChunkOptions& options, XChunkSink sink);
  ~StreamingPlaneChunker();

  StreamingPlaneChunker(StreamingPlaneChunker&&) noexcept;
  StreamingPlaneChunker& operator=(StreamingPlaneChunker&&) noexcept;

  // Registers or updates the line header (id, display_id, name, display_name,
  // timestamp_ns normalized against `start_time_ns`, duration_ps) for a line
  // that may be split across multiple Riegeli records.
  void RegisterLineHeader(const tensorflow::profiler::XLine& line,
                          uint64_t start_time_ns);

  // Chunks and emits all non-internal events in `line` (using any previously
  // registered line header for `line.id()`), normalizing line timestamps by
  // `start_time_ns`. Set `is_last_slice` to false when `line` is a partial
  // slice of a line split across multiple records/batches and more slices for
  // `line.id()` will follow; only the final chunk of a slice with
  // `is_last_slice == true` sets `XChunkEvents::last_chunk() == true` (emitting
  // a 0-event closing chunk if a previously opened line receives an empty or
  // all-internal final slice).
  void ChunkLine(const tensorflow::profiler::XLine& line,
                 uint64_t start_time_ns, XChunkSink sink,
                 bool is_last_slice = true);

  // Concurrent chunking of many lines, producing the same stream as calling
  // `ChunkLine` (or `RegisterLineHeader` for lines without events) on each
  // line in order:
  //  1. In line order: `SnapshotLineHeader` (or `RegisterLineHeader` for lines
  //     without events).
  //  2. Concurrently: `ChunkLineDetached` with the snapshot header.
  //  3. In line order: `EmitDetachedLine`.
  //
  // Registers the header of `line` like `RegisterLineHeader` and returns a
  // copy of the line's resulting header.
  XChunkLine SnapshotLineHeader(const tensorflow::profiler::XLine& line,
                                uint64_t start_time_ns);

  // Chunks the events of `line` with `header` without emitting them.
  // Thread-safe: may run concurrently with other `ChunkLineDetached` calls.
  DetachedLine ChunkLineDetached(const tensorflow::profiler::XLine& line,
                                 const XChunkLine& header,
                                 bool is_last_slice = true) const;

  // Emits the chunks of `detached` to `sink`, numbering them after the chunks
  // already emitted for the line.
  void EmitDetachedLine(DetachedLine detached, XChunkSink sink);

  const ChunkXPlaneStats& stats() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Maps an XPlane to the trace viewer process id: device planes get
// host_id * kMaxDevicesPerHost + kFirstDeviceId + plane.id(), the main host
// plane gets host_id * kMaxDevicesPerHost + kHostThreadsDeviceId, subprocess
// host planes get host_id * kMaxDevicesPerHost + (702..998), Host CPUs gets
// host_id * kMaxDevicesPerHost + 999, /host:metadata gets
// host_id * kMaxDevicesPerHost, and custom planes get consecutive custom plane
// PIDs. Negative `host_id` and `plane.id()` values clamp to 0.
// `next_custom_plane_index` and `next_host_threads_plane_index` are incremented
// when non-null (defaulting to index 0 when null).
uint32_t TraceViewerProcessId(const tensorflow::profiler::XPlane& plane,
                              int host_id, int* next_custom_plane_index,
                              int* next_host_threads_plane_index = nullptr);

// Converts a pre-generated XSpace (e.g. an `.xplane.pb` profile or a
// fallback in-memory XSpace) into a complete XChunk stream: header, planes
// with their events, and end marker. Skips `/host:metadata` and empty planes,
// and assigns subprocess `/host:CPU` planes deterministic PIDs sorted by name.
// NOTE: The streaming trace viewer fast path does NOT materialize a full
// XSpace first; it decodes device traces (e.g., TPU device trace buffers)
// directly into XChunks and streams Riegeli host XLine wire slices
// incrementally via StreamingPlaneChunker.
void StreamXSpaceToXChunks(const tensorflow::profiler::XSpace& space,
                           absl::string_view hostname, int host_id,
                           const XChunkOptions& options, XChunkSink sink);

// Appends a single XChunk (either XChunkPlane or XChunkEvents) into
// `out_plane`. When `chunk.has_events()`, `current_plane` (if non-null)
// provides the dense `event_metadata_ids` and `stat_metadata_ids` tables for
// translating dense metadata indices back to XPlane metadata IDs.
//
// Single-event split-span contract: phase bits (`kDurationPhaseBeginBit`,
// `kDurationPhaseEndBit`) are stripped per event without cross-chunk
// stitching, and `kDurationPhaseCancel` tombstone events (along with their
// stats) are dropped individually without retroactively removing earlier
// `Begin` events. Callers requiring full split-span stitching/cancellation
// must track and reconcile split pieces externally.
void AppendXChunkToXPlane(
    const XChunk& chunk, const XChunkPlane* absl_nullable current_plane,
    tensorflow::profiler::XPlane* absl_nullable out_plane);

// Stateful helper that accumulates a stream of XChunks for a single plane into
// an `XPlane` proto. Follows the same single-event split-span drop contract as
// `AppendXChunkToXPlane` (phase bits are stripped per event and cancel
// tombstones are dropped individually without removing prior `Begin` events).
class XChunkToXPlaneConverter {
 public:
  explicit XChunkToXPlaneConverter(
      tensorflow::profiler::XPlane* absl_nullable out_plane);

  void Consume(const XChunk& chunk);
  void Consume(XChunk&& chunk);

  const XChunkPlane& current_plane() const { return current_plane_; }

 private:
  int64_t GetOrCreateSpecialStatId(absl::string_view stat_name);
  tensorflow::profiler::XLine* FindOrAddLine(int64_t line_id);
  void RegisterStatMetadata(int64_t id, absl::string_view name);
  void RegisterEventMetadataId(int64_t id);
  void AppendChunkInternal(const XChunk& chunk);

  tensorflow::profiler::XPlane* out_plane_;
  XChunkPlane current_plane_;
  absl::flat_hash_map<int64_t, tensorflow::profiler::XLine*> lines_by_id_;
  absl::flat_hash_map<std::string, int64_t> stat_ids_by_name_;
  int64_t next_stat_id_ = 1;
  int64_t next_event_id_ = 1;
};

}  // namespace tsl::profiler::xchunk

#endif  // XLA_TSL_PROFILER_UTILS_XCHUNK_XPLANE_TO_XCHUNK_H_
