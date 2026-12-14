# XChunk: Streaming Columnar Trace & Analysis Representation

`XChunk` (`namespace tsl::profiler::xchunk`) is a streaming, chunk-decoded,
columnar in-memory representation for XProf trace and analysis pipelines, with a
drop-in visitor API mirroring `tsl::profiler::XPlaneVisitor`.

## Motivation & Problem Statement

XProf traditionally represents device and host trace data using
`tensorflow::profiler::XSpace`—a deeply nested, row-oriented protobuf hierarchy
(`XSpace` -\> `XPlane` -\> `XLine` -\> `XEvent` -\> repeated `XStat`). On large
multi-chip TPU and GPU profiles (50M+ events, multi-gigabyte Riegeli captures),
`XSpace` introduces four compounding bottlenecks:

1.  **Full-Materialization Barrier (No Streaming)**: Because `XPlane` is a
    monolithic message per device or host plane, the backend must decode,
    symbolize, and materialize the entire `XSpace` in memory before any
    downstream analysis pass or UI consumer (such as Trace Viewer) can inspect
    or render the first event.
2.  **Protobuf Allocation & Pointer-Chasing Overhead**: Every event is a
    heap-allocated `XEvent` message containing a `RepeatedPtrField<XStat>`. A
    55M-event TPU profile constructs tens of millions of small protobuf objects,
    causing heavy allocator contention and poor CPU cache locality.
3.  **Redundant Per-Event Stat Scans (Row-Major AoS Layout)**: Even when an
    analysis pass only needs timestamps, durations, and one or two attributes
    (such as `group_id` or `flow`), it must iterate over each event's `XStat`
    list and match metadata IDs for every event.
4.  **Monolithic Post-Processing**: Converting `XSpace` into tool-specific
    responses (such as `TraceDataResponse`) requires materializing intermediate
    `TraceEvent` objects across all planes, sorting them globally per track, and
    compressing the full payload at the end of the request.

## Core Benefits of `XChunk`

```mermaid
flowchart TD
  subgraph Producers["Parallel & Streaming Producers"]
    Riegeli["Riegeli Trace Captures\n(Parallel Chunk Reader)"]
    DeviceTrace["TPU Device Trace Buffers\n(1 Fiber per Chip/Core)"]
    XSpace["Existing XSpace / Host XPlanes\n(ChunkXPlane & StreamingPlaneChunker)"]
  end

  subgraph Stream["XChunk Stream (XChunkSink)"]
    Header["1. XChunkStreamHeader"]
    Plane["2. XChunkPlane\n(Lines + Dense Metadata Tables)"]
    Events["3. XChunkEvents [0..N]\n(Dense + Sparse Columns)"]
    End["4. XChunkEnd"]
    Header --> Plane --> Events --> End
  end

  subgraph Consumers["Drop-In Analysis & UI Consumers"]
    Visitor["XChunkPlaneVisitor &\nForEachEvent(...)"]
    Builder["Streaming Trace Builder\n(Incremental Zstd 'XCHN' Frames)"]
  end

  Riegeli --> Stream
  DeviceTrace --> Stream
  XSpace --> Stream
  Stream --> Visitor
  Stream --> Builder
```

### 1\. Streaming & Progressive Emission

Instead of waiting for all chips and host planes to finish decoding, `XChunk`
models trace data as a push-based stream
(`using XChunkSink = absl::FunctionRef<void(XChunk&&)>`):

-   **`XChunkStreamHeader`**: Emitted once at the start of a stream (hostname,
    host ID, device family).
-   **`XChunkPlane`**: Emitted once per plane before its events (plane and
    process identity, line headers, and dense 0-based event/stat metadata
    tables).
-   **`XChunkEvents`**: Emitted one or more times per line in time order
    (`offset_ps` ascending, `duration_ps` descending).
-   **`XChunkPlaneEnd`** (optional): Emitted once per plane after its last
    events, so that consumers can release the state of the plane before the end
    of the stream (e.g. host threads held until all their lines are known).
-   **`XChunkEnd`**: Emitted once at the end of the stream (total planes and
    events).

Chunks from different planes (e.g., `device:TPU:0`, `device:TPU:1`, and host
threads decoded on parallel fibers) can be produced concurrently and interleaved
in the stream as soon as each buffer or slice is ready. Long-running spans that
cross chunk boundaries can be tagged with `kDurationPhaseBeginBit` and
`kDurationPhaseEndBit` in `duration_ps`, making every emitted `XChunkEvents`
slice immediately self-contained and renderable. A split span that never closes
is removed by a piece with both bits set (`kDurationPhaseCancel`), at the same
line, start and name as its Begin piece.

### 2\. Chunked & Parallel Decoding

Each `XChunkEvents` message holds at most `max_events_per_chunk` events (default
`32,768`). Each chunk occupies \~1–2 MB, fitting comfortably in L2/L3 cache and
bounding peak memory usage: once a consumer processes or flushes a chunk, its
buffers can be discarded or reused immediately.

### 3\. Columnar Data Layout (Dense SoA + Zero-Overhead Sparse Columns)

Within each `XChunkEvents` message, event fields are stored in
Structure-of-Arrays (SoA) columns indexed by `event_index` in `[0, num_events)`:

-   **Dense per-event columns** (`ColumnVector<T>`, size `== num_events()`):
    -   `offset_ps_deltas`: Delta-encoded picosecond start offsets
        (`offset_ps += offset_ps_deltas[i]`).
    -   `duration_ps`: Event durations in picoseconds.
    -   `event_metadata_index`: Dense 0-based index into
        `XChunkPlane::event_names()`.
-   **Sparse per-event columns** (`SparseColumn<T>`, storing parallel
    `event_indices` and `value_items` vectors):
    -   Dedicated typed sparse columns for high-frequency attributes: `flow`,
        `group_id`, `async_event_index`, `name_override`, `counter_uint64`, and
        `counter_double`.
    -   Events that do not carry a given attribute pay **0 bytes** and **0
        lookup branches**.
    -   Optional generic `XStatColumn` entries
        (`XChunkOptions::include_stats = true`) represent arbitrary additional
        `XStat` columns using the same sparse indexing.

### 4\. Drop-In Replacement for `XSpace` in Analysis

To make migrating existing XProf analysis passes and converters straightforward,
`xchunk_visitor.h` provides read-only visitors whose class and method names
mirror `tsl::profiler::XPlaneVisitor`, `XLineVisitor`, and `XEventVisitor`:

| `XSpace` / `XPlane` Visitor API | `XChunk` Visitor API (`tsl::profiler::xchunk`)  | Description                                                                                                                                                                       |
| :------------------------------ | :-------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tsl::profiler::XPlaneVisitor`  | `XChunkPlaneVisitor`                    | Same `Id()`, `Name()`, `NumLines()`, `ForEachLine(...)`, plus dense `EventName(idx)` and `StatName(idx)`                                                                          |
| `tsl::profiler::XLineVisitor`   | `XChunkLineVisitor`                     | Same `Id()`, `DisplayId()`, `Name()`, `DisplayName()`, `TimestampNs()`, `DurationPs()`, `NumEvents()`                                                                             |
| `tsl::profiler::XEventVisitor`  | `XChunkEventVisitor`                    | Same `Name()`, `DisplayName()`, `OffsetPs()`, `TimestampPs()`, `DurationPs()`, `EndTimestampPs()`, with `flow`, `group_id`, `is_async`, `name_override`, and counters pre-decoded |
| `line.ForEachEvent(...)`        | `ForEachEvent(plane, line, chunk, ...)` | Advances dense and sparse column cursors in lockstep in O(1) time per event                                                                                                       |

## Side-by-Side Usage Comparison

### Before: `XPlaneVisitor` (Requires Full `XPlane` Materialized in Memory)

```cpp
void AnalyzePlane(const tensorflow::profiler::XPlane& raw_plane) {
  tsl::profiler::XPlaneVisitor plane =
      tsl::profiler::CreateTfXPlaneVisitor(&raw_plane);

  plane.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
    line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
      absl::string_view name =
          event.HasDisplayName() ? event.DisplayName() : event.Name();
      int64_t start_ps = event.TimestampPs();
      int64_t duration_ps = event.DurationPs();

      // Linear scan over event's XStats:
      std::optional<int64_t> group_id;
      if (std::optional<tsl::profiler::XStatVisitor> stat =
              event.GetStat(tsl::profiler::StatType::kGroupId)) {
        group_id = stat->IntValue();
      }
      RecordEvent(line.Id(), name, start_ps, duration_ps, group_id);
    });
  });
}
```

### After: `XChunkPlaneVisitor` + `ForEachEvent` (Processes Chunks Incrementally)

```cpp
void OnXChunk(const tsl::profiler::xchunk::XChunk& chunk) {
  using ::tsl::profiler::xchunk::ForEachEvent;
  using ::tsl::profiler::xchunk::XChunk;
  using ::tsl::profiler::xchunk::XChunkEventVisitor;
  using ::tsl::profiler::xchunk::XChunkLineVisitor;
  using ::tsl::profiler::xchunk::XChunkPlaneVisitor;

  switch (chunk.kind_case()) {
    case XChunk::kPlane:
      planes_.emplace(chunk.plane().plane_index(),
                      XChunkPlaneVisitor(&chunk.plane()));
      break;
    case XChunk::kEvents: {
      const auto& ev_chunk = chunk.events();
      const XChunkPlaneVisitor& plane = planes_.at(ev_chunk.plane_index());
      std::optional<XChunkLineVisitor> line = plane.GetLine(ev_chunk.line_id());
      if (!line.has_value()) break;
      // Walks dense and sparse columns in lockstep in O(1) per event:
      ForEachEvent(plane, *line, ev_chunk, [&](const XChunkEventVisitor& event) {
        RecordEvent(line->Id(), event.TraceViewerName(), event.TimestampPs(),
                    event.DurationPs(), event.group_id);
      });
      break;
    }
    default:
      break;
  }
}
```

## Package Structure

-   `xchunk.h`: Core stream structs (`XChunkStreamHeader`, `XChunkLine`,
    `XChunkPlane`, `SparseColumn<T>`, `XStatColumn`, `XChunkEvents`,
    `XChunkPlaneEnd`, `XChunkEnd`, and the `XChunk` tagged union).
-   `xchunk_visitor.h`: Read-only visitors (`XChunkPlaneVisitor`,
    `XChunkLineVisitor`, `XChunkEventVisitor`) and `ForEachEvent(...)`.
-   `xplane_to_xchunk.h` / `xplane_to_xchunk.cc`: `XSpace` and `XPlane` adapters
    (`ChunkXPlane`, `StreamingPlaneChunker`, `StreamXSpaceToXChunks`,
    `TraceViewerProcessId`).
-   `xchunk_test.cc`: Unit tests verifying chunked streaming, sparse columns,
    incremental `StreamingPlaneChunker`, and event-by-event parity with
    `XPlaneVisitor`.

## End-to-End Prototype Benchmark Highlights

In the end-to-end Trace Viewer V2 streaming prototype (combining `XChunk` direct
TPU buffer / Riegeli streaming with incremental Zstd `"XCHN"` frame emission):

| Profile                | Scale                                                                      | Legacy `XSpace` Pipeline                              | `XChunk` Streaming Pipeline                                                               | Speedup                                                         |
| :--------------------- | :------------------------------------------------------------------------- | :---------------------------------------------------- | :---------------------------------------------------------------------------------------- | :-------------------------------------------------------------- |
| Medium TPU Profile     | 48 MB Riegeli, \~2.6M events (`resolution=0`)                              | 30.20 s fetch-to-render (30.01 s TTFB)                | 4.50 s fetch-to-render                                                                    | **6.7× faster** end-to-end                                      |
| Multi-Chip TPU Profile | 638 MB Riegeli (2.9 GB uncompressed), 24 XPlanes, 328 XLines, 55.1M events | 18.2 s time-to-first-event / 23.7 s total server time | 2.90 s server time-to-first-event (3.16 s browser first paint) / 9.82 s total stream time | **6.3× faster** time-to-first-event, **2.4× faster** total time |
| Track & Event Parity   | Small & Medium TPU profiles                                                | Baseline                                              | **0 device or host track mismatches**                                                     | Bit-accurate parity                                             |

