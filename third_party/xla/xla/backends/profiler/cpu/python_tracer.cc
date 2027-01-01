/* Copyright 2020 The OpenXLA Authors.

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
#include "xla/backends/profiler/cpu/python_tracer.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/python/profiler/internal/python_hooks.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/profiler/utils/time_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {
namespace {

// This profiler interface enables Python function call tracing.
class PythonTracer : public tsl::profiler::ProfilerInterface {
 public:
  explicit PythonTracer(const PythonHooksOptions& options)
      : options_(options) {}
  ~PythonTracer() override;

  absl::string_view name() const override { return "PythonTracer"; }

  absl::Status Start() override;  // TENSORFLOW_STATUS_OK

  absl::Status Stop() override;  // TENSORFLOW_STATUS_OK

  absl::Status CollectData(  // TENSORFLOW_STATUS_OK
      tensorflow::profiler::XSpace* space) override;

  absl::StatusOr<tsl::profiler::ConsumeResult> Consume() override;

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override;

 private:
  bool recording_ = false;
  const PythonHooksOptions options_;
  // Start timestamp (in nanoseconds) of the current recording/consume window.
  uint64_t start_timestamp_ns_ = 0;
  std::unique_ptr<PythonHookContext> context_;

  PythonTracer(const PythonTracer&) = delete;
  void operator=(const PythonTracer&) = delete;
};

PythonTracer::~PythonTracer() { Stop().IgnoreError(); }  // NOLINT

absl::Status PythonTracer::Start() {  // TENSORFLOW_STATUS_OK
  if (recording_) {
    return absl::InternalError("PythonTracer already started");
  }
  VLOG(1) << __FUNCTION__;
  recording_ = true;
  start_timestamp_ns_ = tsl::profiler::GetCurrentTimeNanos();
  PythonHooks::GetSingleton()->Start(options_);
  return absl::OkStatus();
}

absl::Status PythonTracer::Stop() {  // TENSORFLOW_STATUS_OK
  if (!recording_) {
    return absl::InternalError("PythonTracer not started");
  }
  VLOG(1) << __FUNCTION__;
  context_ = PythonHooks::GetSingleton()->Stop();
  recording_ = false;
  return absl::OkStatus();
}

absl::Status PythonTracer::CollectData(  // TENSORFLOW_STATUS_OK
    tensorflow::profiler::XSpace* space) {
  VLOG(2) << "Collecting data to XSpace from PythonTracer.";
  if (context_) {
    context_->Finalize(space);
    context_.reset();
  }
  return absl::OkStatus();
}

absl::StatusOr<tsl::profiler::ConsumeResult> PythonTracer::Consume() {
  VLOG(1) << "PythonTracer::Consume called, recording=" << recording_;
  PythonTracerChunk chunk;
  chunk.start_timestamp_ns =
      std::exchange(start_timestamp_ns_, tsl::profiler::GetCurrentTimeNanos());
  if (recording_) {
    chunk.consumed_data = PythonHooks::GetSingleton()->Consume();
  } else if (context_) {
    if (Py_IsInitialized()) {
      chunk.consumed_data = context_->Consume();
    }
  }

  size_t estimated_size = 0;
  size_t total_events = 0;
  for (const PerThreadConsumeData& thread_data : chunk.consumed_data) {
    estimated_size += sizeof(PerThreadConsumeData) +
                      thread_data.events.size() * sizeof(TraceEventInfo);
    total_events += thread_data.events.size();
  }
  VLOG(1) << "PythonTracer::Consume: consumed " << chunk.consumed_data.size()
          << " threads with " << total_events << " events, estimated size "
          << estimated_size << " bytes.";

  tsl::profiler::ConsumeResult result;
  result.data = std::make_any<PythonTracerChunk>(std::move(chunk));
  result.estimated_size_bytes = estimated_size;
  return result;
}

absl::Status PythonTracer::Serialize(std::any data,
                                     tensorflow::profiler::XSpace* space) {
  VLOG(1) << "PythonTracer::Serialize called";
  TF_RET_CHECK(space != nullptr) << "XSpace pointer cannot be null.";
  PythonTracerChunk* chunk = std::any_cast<PythonTracerChunk>(&data);
  TF_RET_CHECK(chunk != nullptr) << "Invalid data type passed to Serialize.";
  if (chunk->consumed_data.empty()) {
    VLOG(1) << "PythonTracer::Serialize: consumed_data is empty, doing nothing";
    return absl::OkStatus();
  }

  tensorflow::profiler::XPlane* raw_plane =
      tsl::profiler::FindOrAddMutablePlaneWithName(
          space, tsl::profiler::kPythonTracerPlaneName);
  tsl::profiler::XPlaneBuilder plane(raw_plane);

  for (const PerThreadConsumeData& thread_data : chunk->consumed_data) {
    // Skip threads with no recorded events.
    if (thread_data.events.empty()) {
      continue;
    }

    // Anchor the line to the chunk start timestamp, clamping down to the
    // earliest event start timestamp if any event started before the chunk
    // window (or if the chunk start timestamp was unset). This guarantees
    // non-negative event offsets and prevents int64_t picosecond overflow.
    uint64_t line_start_ns = chunk->start_timestamp_ns > 0
                                 ? chunk->start_timestamp_ns
                                 : thread_data.events.front().start_time_ns;
    for (const TraceEventInfo& event : thread_data.events) {
      line_start_ns = std::min(line_start_ns, event.start_time_ns);
    }

    tsl::profiler::XLineBuilder line =
        plane.GetOrCreateLine(thread_data.thread_id);
    if (line.NumEvents() == 0 && line.TimestampNs() == 0) {
      // Newly created lines have no events yet (since empty event chunks are
      // skipped above), so we can set the initial baseline timestamp directly.
      line.SetTimestampNs(line_start_ns);
    } else if (line_start_ns < static_cast<uint64_t>(line.TimestampNs())) {
      // If this is a subsequent chunk, with event timestamps earlier than the
      // existing line start timestamp, we adjust the line start timestamp and
      // event offsets.
      line.SetTimestampNsAndAdjustEventOffsets(line_start_ns);
    }
    for (const TraceEventInfo& event : thread_data.events) {
      tsl::profiler::XEventBuilder xevent =
          line.AddEvent(*plane.GetOrCreateEventMetadata(event.name));
      xevent.SetTimestampNs(event.start_time_ns);
      xevent.SetEndTimestampNs(event.end_time_ns);
    }
  }
  chunk->consumed_data.clear();
  return absl::OkStatus();
}

}  // namespace

std::unique_ptr<tsl::profiler::ProfilerInterface> CreatePythonTracer(
    const PythonTracerOptions& options) {
  if (!options.enable_trace_python_function && !options.enable_python_traceme) {
    return nullptr;
  }
  PythonHooksOptions pyhooks_options;
  pyhooks_options.enable_trace_python_function =
      options.enable_trace_python_function;
  pyhooks_options.enable_python_traceme = options.enable_python_traceme;
  pyhooks_options.end_to_end_mode = options.end_to_end_mode;
  return std::make_unique<PythonTracer>(pyhooks_options);
}

}  // namespace profiler
}  // namespace xla
