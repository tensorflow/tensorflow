/* Copyright 2025 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/backends/profiler/gpu/rocm_tracer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "rocm/include/hip/hip_runtime.h"
#include "rocm/include/rocprofiler-sdk-roctx/roctx.h"
#include "rocm/include/rocprofiler-sdk/buffer.h"
#include "rocm/include/rocprofiler-sdk/buffer_tracing.h"
#include "rocm/include/rocprofiler-sdk/callback_tracing.h"
#include "rocm/include/rocprofiler-sdk/context.h"
#include "rocm/include/rocprofiler-sdk/fwd.h"
#include "rocm/include/rocprofiler-sdk/hip/runtime_api_id.h"
#include "rocm/include/rocprofiler-sdk/marker.h"
#include "xla/backends/profiler/gpu/rocm_collector.h"
#include "xla/backends/profiler/gpu/rocm_tracer_utils.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/env_time.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using tsl::profiler::XSpace;

// Minimal mock collector implementation based on RocmTraceCollectorImpl.
class TestRocmTraceCollector : public RocmTraceCollectorImpl {
 public:
  TestRocmTraceCollector(const RocmTraceCollectorOptions& options,
                         uint64_t start_walltime_ns, uint64_t start_gputime_ns)
      : RocmTraceCollectorImpl(options, start_walltime_ns, start_gputime_ns) {}

  void Export(XSpace* space) override {
    exported_ = true;
    exported_space_ = space;
  }

  void OnEventsDropped(const std::string& reason,
                       uint64_t correlation_id) override {
    dropped_reason_ = reason;
    dropped_id_ = correlation_id;
  }

  bool exported() const { return exported_; }
  const std::string& dropped_reason() const { return dropped_reason_; }
  uint64_t dropped_id() const { return dropped_id_; }
  XSpace* exported_space() const { return exported_space_; }

 private:
  bool exported_ = false;
  std::string dropped_reason_;
  uint64_t dropped_id_ = 0;
  XSpace* exported_space_ = nullptr;
};

std::unique_ptr<TestRocmTraceCollector> CreateTestCollector(
    std::optional<uint64_t> max_annotation_strings) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 2 * 1024 * 1024;
  options.max_activity_api_events = 2 * 1024 * 1024;
  options.max_annotation_strings = max_annotation_strings;
  options.num_gpus = 1;

  uint64_t walltime_ns = RocmTracer::GetTimestamp();
  uint64_t gputime_ns = RocmTracer::GetTimestamp();

  return std::make_unique<TestRocmTraceCollector>(options, walltime_ns,
                                                  gputime_ns);
}

TEST(RocmTracerTest, SingletonInstance) {
  LOG(INFO) << "Before RocmTracer::GetRocmTracerSingleton()";
  RocmTracer& tracer1 = RocmTracer::GetRocmTracerSingleton();
  RocmTracer& tracer2 = RocmTracer::GetRocmTracerSingleton();
  LOG(INFO) << "Before RocmTracer::GetRocmTracerSingleton()";
  EXPECT_EQ(&tracer1, &tracer2) << "RocmTracer must be a singleton";
}

TEST(RocmTracerTest, GpuAgentDataMatchesHipDeviceProperties) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  // GpuTracer does this before it sizes its collector from NumGpus().
  ASSERT_OK(tracer.SortAgentsByHipDevice());
  int count = 0;
  ASSERT_EQ(hipGetDeviceCount(&count), hipSuccess);
  EXPECT_EQ(tracer.NumGpus(), static_cast<uint32_t>(count));
  const auto& agents = tracer.GpuAgents();
  ASSERT_GT(agents.size(), 0u);

  hipDeviceProp_t props;
  ASSERT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
  const auto& agent = agents[0];

  if (props.major >= 10) {
    // GPUs of GFX >= 10.0 may use workgroup mode, which makes HIP API report CU
    // count as half of a real count. Since HIP API doesn't have a runtime call
    // to determine whether we are in WGP mode or not, and since WGP mode is the
    // default one for Radeon GPUs, we want to match any of 2 possible values
    // here.
    EXPECT_THAT(
        agent.cu_count,
        ::testing::AnyOf(static_cast<uint32_t>(props.multiProcessorCount),
                         2 * static_cast<uint32_t>(props.multiProcessorCount)));
  } else {
    EXPECT_EQ(agent.cu_count, static_cast<uint32_t>(props.multiProcessorCount));
  }
  // Agent clocks are in MHz, hipDeviceProp_t clocks are in KHz.
  EXPECT_EQ(static_cast<uint64_t>(agent.max_engine_clk_fcompute) * 1000,
            static_cast<uint64_t>(props.clockRate));

  auto gfx_major = (agent.gfx_target_version / 10000) % 100;
  auto gfx_minor = (agent.gfx_target_version / 100) % 100;
  EXPECT_EQ(gfx_major, static_cast<uint32_t>(props.major));
  EXPECT_EQ(gfx_minor, static_cast<uint32_t>(props.minor));

  uint64_t vram_total = 0;
  uint32_t vram_clock_mhz = 0;
  uint32_t vram_bus_width = 0;
  for (uint32_t i = 0; i < agent.mem_banks_count; ++i) {
    if (agent.mem_banks[i].heap_type == HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC ||
        agent.mem_banks[i].heap_type == HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE) {
      vram_total += agent.mem_banks[i].size_in_bytes;
      if (vram_clock_mhz == 0) {
        vram_clock_mhz = agent.mem_banks[i].mem_clk_max;
        vram_bus_width = agent.mem_banks[i].width;
      }
    }
  }
  EXPECT_EQ(vram_total, props.totalGlobalMem);
  EXPECT_EQ(static_cast<uint64_t>(vram_clock_mhz) * 1000,
            static_cast<uint64_t>(props.memoryClockRate));
  EXPECT_EQ(vram_bus_width, static_cast<uint32_t>(props.memoryBusWidth));
}

TEST(RocmTracerTest, InitialStateIsAvailable) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  EXPECT_TRUE(tracer.IsAvailable())
      << "Tracer should be available before Enable()";
}

TEST(RocmTracerTest, EnableAndDisableLifecycle) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  auto collector = CreateTestCollector(/*max_annotation_strings=*/128);

  ASSERT_OK(tracer.Enable(collector.get()));

  EXPECT_FALSE(tracer.IsAvailable())
      << "Tracer should not be available after Enable()";
  EXPECT_EQ(tracer.collector(), collector.get())
      << "Collector should be set after Enable()";
  ASSERT_NE(tracer.annotation_map(), nullptr)
      << "Annotation map should be initialized";

  tracer.Disable();

  EXPECT_TRUE(tracer.IsAvailable())
      << "Tracer should be available after Disable()";
}

// Enable() must apply the configured annotation capacity to the tracer's map
// and drop the entries of the previous session.
TEST(RocmTracerTest, EnableAppliesAnnotationCapacityAndClearsMap) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto first_collector = CreateTestCollector(/*max_annotation_strings=*/1);
  ASSERT_OK(tracer.Enable(first_collector.get()));
  AnnotationMap* map = tracer.annotation_map();
  map->Add(1, "first");
  map->Add(2, "second");
  EXPECT_EQ(map->LookUp(1), "first");
  EXPECT_TRUE(map->LookUp(2).empty()) << "a capacity of 1 was not applied";
  tracer.Disable();

  auto second_collector = CreateTestCollector(/*max_annotation_strings=*/2);
  ASSERT_OK(tracer.Enable(second_collector.get()));
  EXPECT_TRUE(map->LookUp(1).empty())
      << "an entry from the previous session survived Enable()";
  map->Add(2, "second");
  map->Add(3, "third");
  EXPECT_EQ(map->LookUp(2), "second");
  EXPECT_EQ(map->LookUp(3), "third");
  tracer.Disable();
}

TEST(RocmTracerTest, EnableRejectsUnsetAnnotationCapacity) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto unset_collector = CreateTestCollector(std::nullopt);
  absl::Status unset = tracer.Enable(unset_collector.get());
  if (unset.ok()) {
    // Leave the singleton idle so a regression fails here and not in every
    // later test, and the tracer does not outlive `unset_collector`.
    tracer.Disable();
  }
  EXPECT_THAT(unset,
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // The rejected call left the tracer idle, and 0 is a valid capacity.
  auto collector = CreateTestCollector(/*max_annotation_strings=*/0);
  ASSERT_OK(tracer.Enable(collector.get()));
  AnnotationMap* map = tracer.annotation_map();
  map->Add(1, "first");
  EXPECT_TRUE(map->LookUp(1).empty());
  tracer.Disable();
}

// Simple collector that tracks received events for verification.
class EventCapturingCollector : public RocmTraceCollector {
 public:
  EventCapturingCollector() : RocmTraceCollector(MakeCollectorOptions()) {}

  void AddEvent(RocmTracerEvent&& event, bool is_auxiliary) override {
    event_count_++;
  }

  void OnEventsDropped(const std::string& reason,
                       uint64_t num_events) override {}
  void Flush() override {}
  void Export(tsl::profiler::XSpace* space) override {}

  int event_count() const { return event_count_; }

 private:
  static RocmTraceCollectorOptions MakeCollectorOptions() {
    RocmTraceCollectorOptions options;
    options.max_callback_api_events = 2 * 1024 * 1024;
    options.max_activity_api_events = 2 * 1024 * 1024;
    options.max_annotation_strings = 1024 * 1024;
    options.num_gpus = RocmTracer::GetRocmTracerSingleton().NumGpus();
    return options;
  }
  int event_count_ = 0;
};

std::unique_ptr<EventCapturingCollector> CreateEventCapturingCollector() {
  return std::make_unique<EventCapturingCollector>();
}

TEST(RocmTracerTest, CapturesHipEvents) {
#define HIP_ASSERT_OK(expr) ASSERT_EQ((expr), hipSuccess) << #expr " failed"

  int device_count = 0;
  HIP_ASSERT_OK(hipGetDeviceCount(&device_count));
  ASSERT_GT(device_count, 0) << "No HIP devices available";

  auto collector = CreateEventCapturingCollector();
  EventCapturingCollector* collector_ptr = collector.get();

  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_OK(tracer.Enable(collector.get()));

  constexpr size_t kNumFloats = 1024;
  constexpr size_t kSize = kNumFloats * sizeof(float);
  std::vector<float> host_data(kNumFloats, 1.0f);
  void* device_data = nullptr;

  HIP_ASSERT_OK(hipMalloc(&device_data, kSize));
  HIP_ASSERT_OK(
      hipMemcpy(device_data, host_data.data(), kSize, hipMemcpyHostToDevice));
  HIP_ASSERT_OK(
      hipMemcpy(host_data.data(), device_data, kSize, hipMemcpyDeviceToHost));
  HIP_ASSERT_OK(hipDeviceSynchronize());

  tracer.Disable();
  HIP_ASSERT_OK(hipFree(device_data));

#undef HIP_ASSERT_OK

  EXPECT_GT(collector_ptr->event_count(), 0)
      << "Expected to capture at least one trace event";
}

// Regression guards: Disable() must stop the rocprofiler context it started
// in Enable(). Otherwise the buffer keeps collecting events between sessions
// and the next Enable()'s collector receives stale events.

TEST(RocmTracerTest, DisableStopsRocprofilerContext) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = CreateTestCollector(/*max_annotation_strings=*/128);
  ASSERT_OK(tracer.Enable(collector.get()));

  int active = -1;
  ASSERT_EQ(rocprofiler_context_is_active(tracer.context_, &active),
            ROCPROFILER_STATUS_SUCCESS);
  EXPECT_NE(active, 0) << "Context should be active after Enable()";

  tracer.Disable();

  active = -1;
  ASSERT_EQ(rocprofiler_context_is_active(tracer.context_, &active),
            ROCPROFILER_STATUS_SUCCESS);
  EXPECT_EQ(active, 0)
      << "Disable() should call rocprofiler_stop_context(context_)";
}

TEST(RocmTracerTest, DisableIsolatesNextSession) {
  int device_count = 0;
  ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
  ASSERT_GT(device_count, 0) << "No HIP devices available";

  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  constexpr size_t kNumFloats = 1024;
  constexpr size_t kSize = kNumFloats * sizeof(float);
  std::vector<float> host_data(kNumFloats, 1.0f);
  void* device_data = nullptr;
  ASSERT_EQ(hipMalloc(&device_data, kSize), hipSuccess);

  // Session 1: minimal Enable -> Disable to put the rocprofiler context
  // into the post-Disable state. The 100 ms sleep before Disable lets the
  // async HIP_OPS activity record land in the buffer in time for the flush.
  auto collector1 = CreateEventCapturingCollector();
  ASSERT_OK(tracer.Enable(collector1.get()));
  ASSERT_EQ(
      hipMemcpy(device_data, host_data.data(), kSize, hipMemcpyHostToDevice),
      hipSuccess);
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
  absl::SleepFor(absl::Milliseconds(100));
  tracer.Disable();
  ASSERT_GT(collector1->event_count(), 0)
      << "Sanity: profiler should capture events during a normal session";

  // No profiler. If Disable() stopped the context correctly, these HIP calls
  // must not be recorded into the rocprofiler-owned buffer.
  constexpr int kLeakedPairs = 50;
  for (int i = 0; i < kLeakedPairs; ++i) {
    ASSERT_EQ(
        hipMemcpy(device_data, host_data.data(), kSize, hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(host_data.data(), device_data, kSize, hipMemcpyDeviceToHost),
        hipSuccess);
  }
  ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

  // Session 2: Enable -> Disable with no user HIP activity. With the fix
  // the buffer is empty here so collector2 receives zero events; with the
  // bug, leaked-window events drain into collector2.
  auto collector2 = CreateEventCapturingCollector();
  ASSERT_OK(tracer.Enable(collector2.get()));
  tracer.Disable();

  ASSERT_EQ(hipFree(device_data), hipSuccess);

  EXPECT_EQ(collector2->event_count(), 0)
      << "Session 2 captured " << collector2->event_count()
      << " events despite no HIP activity between its Enable() and Disable();"
      << " these must have leaked from the preceding no-profiler window of "
      << kLeakedPairs << " hipMemcpy pairs";
}

// MarkerCallback unit tests — exercise MarkerCallback() directly without
// requiring real ROCTX API calls, using a capturing collector.
// ============================================================================

// Collector variant that captures the full RocmTracerEvent for inspection.
class MarkerCapturingCollector : public RocmTraceCollector {
 public:
  MarkerCapturingCollector() : RocmTraceCollector(MakeCollectorOptions()) {}

  void AddEvent(RocmTracerEvent&& event, bool) override {
    // Only EmitMarkerEvent produces Generic events, and it runs synchronously
    // in MarkerCallback. Buffered HIP API/kernel/memcpy records from earlier
    // tests can still be delivered into this session (AIPROFSDK-1162);
    // ignore them.
    if (event.type != RocmTracerEventType::Generic) return;
    absl::MutexLock lock(&mu_);
    events_.push_back(std::move(event));
  }
  void OnEventsDropped(const std::string&, uint64_t) override {}
  void Flush() override {}
  void Export(tsl::profiler::XSpace*) override {}

  std::vector<RocmTracerEvent> TakeEvents() {
    absl::MutexLock lock(&mu_);
    return std::exchange(events_, {});
  }

 private:
  static RocmTraceCollectorOptions MakeCollectorOptions() {
    RocmTraceCollectorOptions o;
    o.max_callback_api_events = 1024;
    o.max_activity_api_events = 1024;
    o.max_annotation_strings = 1024;
    o.num_gpus = 1;
    return o;
  }
  absl::Mutex mu_;
  std::vector<RocmTracerEvent> events_ ABSL_GUARDED_BY(mu_);
};

// Build a minimal rocprofiler_callback_tracing_record_t for MARKER_CORE_API.
// `payload` must point to a live rocprofiler_callback_tracing_marker_api_data_t
// for the duration of the MarkerCallback call.
static rocprofiler_callback_tracing_record_t MakeMarkerRecord(
    rocprofiler_marker_core_api_id_t op, rocprofiler_callback_phase_t phase,
    uint64_t thread_id, void* payload) {
  rocprofiler_callback_tracing_record_t rec{};
  rec.kind = ROCPROFILER_CALLBACK_TRACING_MARKER_CORE_API;
  rec.operation = static_cast<rocprofiler_tracing_operation_t>(op);
  rec.phase = phase;
  rec.thread_id = thread_id;
  rec.correlation_id.internal = 99;
  rec.payload = payload;
  return rec;
}

TEST(RocmTracerTest, MarkerCallbackPushPopEmitsRoctxRange) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  MarkerCapturingCollector* cptr = collector.get();

  ASSERT_OK(tracer.Enable(cptr));

  const uint64_t tid = 12345;
  const char* label = "my_roctx_range";

  // Simulate roctxRangePushA ENTER
  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = label;
  auto push_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data);
  tracer.MarkerCallback(push_rec);

  // No event yet — PUSH doesn't emit
  EXPECT_TRUE(cptr->TakeEvents().empty())
      << "roctxRangePushA must not emit an event until the matching Pop";

  // Simulate roctxRangePop EXIT
  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  auto pop_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop_data);
  tracer.MarkerCallback(pop_rec);

  tracer.Disable();

  auto events = cptr->TakeEvents();
  ASSERT_EQ(events.size(), 1u)
      << "Expected exactly one range event from Push+Pop";

  const RocmTracerEvent& e = events[0];
  EXPECT_EQ(e.type, RocmTracerEventType::Generic);
  // ApiCallback is what makes PerDeviceCollector place this on a per-thread
  // line rather than a device stream line.
  EXPECT_EQ(e.source, RocmTracerEventSource::ApiCallback);
  // Markers own their label in `name`; `roctx_range` is reserved for
  // kernel/HIP-API events, where it views AnnotationMap's pool.
  EXPECT_EQ(e.name, label);
  EXPECT_TRUE(e.roctx_range.empty())
      << "marker events must not carry a roctx_range view";
  // The marking thread's TraceMe id, not the record's OS thread id.
  EXPECT_EQ(e.thread_id, tsl::Env::Default()->GetCurrentThreadId());
  // GE, not GT: both timestamps come from rocprofiler_get_timestamp and a
  // zero-length range is legal, so strict inequality is a flake tail.
  EXPECT_GE(e.end_time_ns, e.start_time_ns);
}

TEST(RocmTracerTest, MarkerCallbackMarkEmitsInstantaneousEvent) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  MarkerCapturingCollector* cptr = collector.get();

  ASSERT_OK(tracer.Enable(cptr));

  const uint64_t tid = 77777;
  const char* label = "checkpoint";

  rocprofiler_callback_tracing_marker_api_data_t mark_data{};
  mark_data.args.roctxMarkA.message = label;
  auto mark_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxMarkA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &mark_data);
  tracer.MarkerCallback(mark_rec);

  tracer.Disable();

  auto events = cptr->TakeEvents();
  ASSERT_EQ(events.size(), 1u) << "roctxMarkA must emit exactly one event";

  const RocmTracerEvent& e = events[0];
  EXPECT_EQ(e.type, RocmTracerEventType::Generic);
  EXPECT_EQ(e.name, label);
  EXPECT_TRUE(e.roctx_range.empty());
  EXPECT_EQ(e.thread_id, tsl::Env::Default()->GetCurrentThreadId());
  EXPECT_EQ(e.start_time_ns, e.end_time_ns)
      << "roctxMarkA produces an instantaneous event (start == end)";
}

TEST(RocmTracerTest, MarkerCallbackUnmatchedPopIsIgnored) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  MarkerCapturingCollector* cptr = collector.get();

  ASSERT_OK(tracer.Enable(cptr));

  // Pop without any preceding Push — must not crash, must not emit any event.
  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  auto pop_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, 1111, &pop_data);
  tracer.MarkerCallback(pop_rec);

  tracer.Disable();

  EXPECT_TRUE(cptr->TakeEvents().empty())
      << "An unmatched roctxRangePop must not emit an event";
}

TEST(RocmTracerTest, MarkerCallbackNullLabelRangeIsDroppedNotEmitted) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  MarkerCapturingCollector* cptr = collector.get();

  ASSERT_OK(tracer.Enable(cptr));

  const uint64_t tid = 2222;

  // Push with a null message — must not crash, and must still push so the
  // matching pop consumes THIS frame rather than an enclosing one.
  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = nullptr;
  auto push_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data);
  tracer.MarkerCallback(push_rec);

  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  auto pop_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop_data);
  tracer.MarkerCallback(pop_rec);

  tracer.Disable();

  // An unlabelled range carries no information and renders in the trace
  // viewer as an anonymous "Generic" band (CreateXEvent falls back to the
  // event-type name when `name` is empty). Drop it, matching how roctxMarkA
  // already treats a null/empty message.
  EXPECT_THAT(cptr->TakeEvents(), ::testing::IsEmpty())
      << "A range with no label must be dropped, not emitted as \"Generic\"";
}

// The counterpart to the above: dropping the unlabelled range must NOT
// desynchronise the thread's stack. If the null push were skipped entirely,
// this pop would consume "outer" and report it with the inner end time.
TEST(RocmTracerTest, MarkerCallbackNullLabelRangeKeepsStackBalanced) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  MarkerCapturingCollector* cptr = collector.get();

  ASSERT_OK(tracer.Enable(cptr));

  const uint64_t tid = 2223;

  rocprofiler_callback_tracing_marker_api_data_t outer{};
  outer.args.roctxRangePushA.message = "outer";
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &outer));

  rocprofiler_callback_tracing_marker_api_data_t inner{};
  inner.args.roctxRangePushA.message = nullptr;  // unlabelled inner range
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &inner));

  rocprofiler_callback_tracing_marker_api_data_t pop{};
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop));  // inner
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop));  // outer

  tracer.Disable();

  auto events = cptr->TakeEvents();
  ASSERT_EQ(events.size(), 1u) << "only the labelled range should be emitted";
  EXPECT_EQ(events[0].name, "outer")
      << "the surviving event must be the outer range, not a shifted frame";
}

// Integration test: verifies the full pipeline — MarkerCallback → AddEvent →
// PerDeviceCollector::Export — produces a Generic event in the XSpace host
// plane. Uses the unit-test collector path (real rocprofiler context is live
// because Enable() starts it; we inject the event via MarkerCallback directly
// rather than going through the real ROCTX library).
TEST(RocmTracerTest, MarkerEventAppearsInExportedXSpace) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  RocmTraceCollectorOptions col_opts;
  col_opts.max_callback_api_events = 1024;
  col_opts.max_activity_api_events = 1024;
  col_opts.max_annotation_strings = 1024;
  col_opts.num_gpus = tracer.NumGpus() > 0 ? tracer.NumGpus() : 1;

  uint64_t start_gpu = RocmTracer::GetTimestamp();
  uint64_t start_wall = tsl::EnvTime::NowNanos();
  auto collector =
      std::make_unique<RocmTraceCollectorImpl>(col_opts, start_wall, start_gpu);

  ASSERT_OK(tracer.Enable(collector.get()));
  collector->SetGpuAgents(tracer.GpuAgents());

  const uint64_t tid = 4242;
  const char* label = "integration_label";

  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = label;
  auto push_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data);
  tracer.MarkerCallback(push_rec);

  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  auto pop_rec =
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop_data);
  tracer.MarkerCallback(pop_rec);

  tracer.Disable();

  tsl::profiler::XSpace space;
  collector->Export(&space);

  // Assert on the LINE name, not the plane name. The marker plane is a
  // transient routing token that PostProcessSingleHostXSpace merges into
  // /host:CPU and deletes, so a plane-name assertion pins an implementation
  // detail that never reaches a user. The line name does survive, and the
  // "/ROCTX" suffix is applied only to lines on the marker plane -- so this
  // single check covers both halves of the routing contract: markers land on
  // the marker plane, and they do NOT land on the HIP-API host plane (whose
  // lines are named "Host Threads/<tid>" with no suffix).
  bool found_nvtx_stat = false;
  bool found_correct_label = false;
  bool found_on_non_marker_line = false;
  for (const auto& plane : space.planes()) {
    // Build a map from stat metadata ID -> stat name for this plane.
    absl::flat_hash_map<int64_t, std::string> stat_id_to_name;
    for (const auto& [id, stat_md] : plane.stat_metadata()) {
      stat_id_to_name[id] = stat_md.name();
    }

    // CreateXEvent writes the label via
    //   AddStatValue(md(kNVTXRange), *plane->GetOrCreateStatMetadata(label))
    // whose second argument is an XStatMetadata&, so the label arrives as a
    // ref_value naming another stat_metadata entry -- NOT as a str_value.
    // Reading str_value alone silently yields "" and the assertion can never
    // pass. Handle both encodings, as RealRoctxCallsProduceNvtxRangeInXSpace
    // below already does.
    auto label_of =
        [&](const tensorflow::profiler::XStat& stat) -> std::string {
      if (stat.value_case() == tensorflow::profiler::XStat::kRefValue) {
        auto it = plane.stat_metadata().find(stat.ref_value());
        return it != plane.stat_metadata().end() ? it->second.name() : "";
      }
      return stat.str_value();
    };

    for (const auto& line : plane.lines()) {
      const bool is_marker_line = absl::EndsWith(line.name(), "/ROCTX");
      for (const auto& event : line.events()) {
        for (const auto& stat : event.stats()) {
          auto name_it = stat_id_to_name.find(stat.metadata_id());
          if (name_it == stat_id_to_name.end() ||
              name_it->second != "nvtx_range") {
            continue;
          }
          found_nvtx_stat = true;
          if (!is_marker_line) {
            found_on_non_marker_line = true;
            continue;
          }
          if (label_of(stat) == label) found_correct_label = true;
        }
      }
    }
  }
  EXPECT_TRUE(found_nvtx_stat)
      << "XSpace should contain an nvtx_range stat after a ROCTX range";
  EXPECT_TRUE(found_correct_label)
      << "nvtx_range stat on a \"Host Threads/<tid>/ROCTX\" line must equal "
         "the pushed label: "
      << label;
  EXPECT_FALSE(found_on_non_marker_line)
      << "ROCTX markers must not be routed onto the HIP-API host plane";
}

// ============================================================================
// Integration test: real librocprofiler-sdk-roctx.so → MarkerCallback →
// kNVTXRange stat in exported XSpace.
//
// Linked directly against @local_config_rocm//rocm:rocprofiler_sdk_roctx,
// which stages the library and its librocprofiler-register.so dependency so
// rocprofiler-sdk intercepts the calls. libroctx64.so (old roctracer-era
// roctx) would NOT be intercepted, which is why this test requires the
// rocprofiler-sdk-integrated variant.
// ============================================================================

// Test: real roctxRangePushA/roctxRangePop → kNVTXRange stat in XSpace.
TEST(RocmTracerTest, RealRoctxCallsProduceNvtxRangeInXSpace) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  RocmTraceCollectorOptions col_opts;
  col_opts.max_callback_api_events = 1024;
  col_opts.max_activity_api_events = 1024;
  col_opts.max_annotation_strings = 1024;
  col_opts.num_gpus = tracer.NumGpus() > 0 ? tracer.NumGpus() : 1;

  uint64_t start_gpu = RocmTracer::GetTimestamp();
  uint64_t start_wall = tsl::EnvTime::NowNanos();
  auto collector =
      std::make_unique<RocmTraceCollectorImpl>(col_opts, start_wall, start_gpu);

  ASSERT_OK(tracer.Enable(collector.get()));
  collector->SetGpuAgents(tracer.GpuAgents());

  // Emit real ROCTX ranges — rocprofiler-sdk intercepts these and fires
  // MarkerCallback, which emits Generic RocmTracerEvents.
  EXPECT_GE(roctxRangePushA("unit_test_outer"), 0);
  EXPECT_GE(roctxRangePushA("unit_test_inner"), 0);
  roctxMarkA("unit_test_mark");
  roctxRangePop();  // end unit_test_inner
  roctxRangePop();  // end unit_test_outer

  tracer.Disable();

  // Export and verify kNVTXRange stat appears in XSpace.
  tsl::profiler::XSpace space;
  collector->Export(&space);

  bool found_nvtx_stat = false;
  bool found_on_marker_line = false;
  std::vector<std::string> found_labels;

  for (const auto& plane : space.planes()) {
    // Find the nvtx_range stat metadata id in this plane.
    int64_t nvtx_stat_id = -1;
    for (const auto& [sid, smd] : plane.stat_metadata()) {
      if (smd.name() == "nvtx_range") {
        nvtx_stat_id = sid;
        found_nvtx_stat = true;
        break;
      }
    }
    if (nvtx_stat_id < 0) continue;

    // Collect the label strings from event stats. Routing is asserted via the
    // line name ("Host Threads/<tid>/ROCTX"), which is what survives the merge
    // into /host:CPU -- the marker plane itself is deleted in post-processing.
    for (const auto& line : plane.lines()) {
      const bool is_marker_line = absl::EndsWith(line.name(), "/ROCTX");
      for (const auto& event : line.events()) {
        for (const auto& stat : event.stats()) {
          if (stat.metadata_id() != nvtx_stat_id) continue;
          if (is_marker_line) found_on_marker_line = true;
          if (stat.value_case() == tensorflow::profiler::XStat::kRefValue) {
            int64_t ref = stat.ref_value();
            auto it = plane.stat_metadata().find(ref);
            if (it != plane.stat_metadata().end()) {
              found_labels.push_back(it->second.name());
            }
          } else if (stat.value_case() ==
                     tensorflow::profiler::XStat::kStrValue) {
            found_labels.push_back(stat.str_value());
          }
        }
      }
    }
  }

  EXPECT_TRUE(found_nvtx_stat)
      << "XSpace should contain 'nvtx_range' stat metadata after real ROCTX "
         "calls via librocprofiler-sdk-roctx.so";
  EXPECT_TRUE(found_on_marker_line)
      << "ROCTX events must land on a \"Host Threads/<tid>/ROCTX\" line";

  if (found_nvtx_stat) {
    std::set<std::string> label_set(found_labels.begin(), found_labels.end());
    EXPECT_TRUE(label_set.count("unit_test_outer"))
        << "Expected 'unit_test_outer' in nvtx_range labels. Found: "
        << absl::StrJoin(found_labels, ", ");
    EXPECT_TRUE(label_set.count("unit_test_inner"))
        << "Expected 'unit_test_inner' in nvtx_range labels. Found: "
        << absl::StrJoin(found_labels, ", ");
    // roctxMarkA emits an instantaneous event — label is present
    EXPECT_TRUE(label_set.count("unit_test_mark"))
        << "Expected 'unit_test_mark' in nvtx_range labels. Found: "
        << absl::StrJoin(found_labels, ", ");
  }
}

// ============================================================================
// GetCurrentRoctxLabel tests
// ============================================================================

TEST(RocmTracerTest, GetCurrentRoctxLabelReturnsTopOfStack) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  ASSERT_OK(tracer.Enable(collector.get()));

  const uint64_t tid = 55555;

  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "");

  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = "outer";
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data));
  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "outer");

  push_data.args.roctxRangePushA.message = "inner";
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data));
  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "inner");

  tracer.Disable();
}

TEST(RocmTracerTest, GetCurrentRoctxLabelEmptyAfterPop) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  ASSERT_OK(tracer.Enable(collector.get()));

  const uint64_t tid = 55556;

  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = "only_range";
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data));
  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "only_range");

  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop_data));
  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "");

  tracer.Disable();
}

// GetCurrentRoctxLabel returns a view aliasing the thread_local frame. It is
// valid until this thread makes its next roctx call, which is the whole window
// the HIP API callback needs: that callback runs synchronously on the pushing
// thread, so no pop can interleave, and AnnotationMap::Add interns a copy
// before returning. This models that sequence -- read the view, materialise it
// the way Add does, then pop -- and confirms the materialised copy outlives the
// frame and that the stack reads empty afterwards.
TEST(RocmTracerTest, GetCurrentRoctxLabelViewIsValidUntilNextRoctxCall) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());

  auto collector = std::make_unique<MarkerCapturingCollector>();
  ASSERT_OK(tracer.Enable(collector.get()));

  const uint64_t tid = 66666;
  const char* label = "lifetime_check";

  // Push a range.
  rocprofiler_callback_tracing_marker_api_data_t push_data{};
  push_data.args.roctxRangePushA.message = label;
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePushA,
                       ROCPROFILER_CALLBACK_PHASE_ENTER, tid, &push_data));

  // Read the view while the frame is live, then intern it -- this is the
  // HIP API callback's sequence, all on the pushing thread.
  absl::string_view view = tracer.GetCurrentRoctxLabel();
  EXPECT_EQ(view, label);
  std::string interned(view);

  // Pop the range: this destroys the RoctxFrame::message inside roctx_stack_.
  // `view` dangles from here on and must not be read again.
  rocprofiler_callback_tracing_marker_api_data_t pop_data{};
  tracer.MarkerCallback(
      MakeMarkerRecord(ROCPROFILER_MARKER_CORE_API_ID_roctxRangePop,
                       ROCPROFILER_CALLBACK_PHASE_EXIT, tid, &pop_data));

  EXPECT_EQ(interned, label)
      << "Copy taken before the pop must outlive the source frame";
  EXPECT_EQ(tracer.GetCurrentRoctxLabel(), "")
      << "Stack must be empty after pop";

  tracer.Disable();
}

// Keeps the kernel and copy rows that start at or after `since_ns`. Rows of
// earlier sessions can still arrive (AIPROFSDK-1162), and
// MarkerCapturingCollector drops all rows that aren't markers.
class ActivityCapturingCollector : public RocmTraceCollector {
 public:
  explicit ActivityCapturingCollector(uint64_t since_ns)
      : RocmTraceCollector(MakeCollectorOptions()), since_ns_(since_ns) {}

  void AddEvent(RocmTracerEvent&& event, bool) override {
    if (event.source != RocmTracerEventSource::Activity ||
        event.start_time_ns < since_ns_) {
      return;
    }
    absl::MutexLock lock(mu_);
    events_.push_back(std::move(event));
  }
  void OnEventsDropped(const std::string&, uint64_t) override {}
  void Flush() override {}
  void Export(tsl::profiler::XSpace*) override {}

  std::vector<uint32_t> DeviceIds(RocmTracerEventType type) {
    absl::MutexLock lock(mu_);
    std::vector<uint32_t> ids;
    for (const RocmTracerEvent& event : events_) {
      if (event.type == type) {
        ids.push_back(event.device_id);
      }
    }
    return ids;
  }

 private:
  static RocmTraceCollectorOptions MakeCollectorOptions() {
    RocmTraceCollectorOptions o;
    o.max_callback_api_events = 1024;
    o.max_activity_api_events = 1024;
    o.max_annotation_strings = 1024;
    o.num_gpus = 1;
    return o;
  }
  const uint64_t since_ns_;
  absl::Mutex mu_;
  std::vector<RocmTracerEvent> events_ ABSL_GUARDED_BY(mu_);
};

// Flushes the SDK buffer until `collector` holds a row of `type`, for up to
// 10 s. A record that reaches the buffer after Disable() is lost.
void FlushUntilRow(RocmTracer& tracer, ActivityCapturingCollector& collector,
                   RocmTracerEventType type) {
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (collector.DeviceIds(type).empty() && absl::Now() < deadline) {
    rocprofiler_flush_buffer(tracer.buffer_);
  }
}

// Rows carry the HIP device number. A mask like HIP_VISIBLE_DEVICES=2,0 also
// checks the sort; CI pins one GPU per test.
TEST(RocmTracerTest, RowsAreNumberedByHipDevice) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  int device_count = 0;
  ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
  // Large enough that HIP copies with a DMA engine, which the SDK records.
  constexpr size_t kBytes = 8 << 20;
  void* host = nullptr;
  ASSERT_EQ(hipHostMalloc(&host, kBytes, hipHostMallocDefault), hipSuccess);

  for (int k = 0; k < device_count; ++k) {
    const uint32_t hip_device = k;
    ASSERT_EQ(hipSetDevice(k), hipSuccess);
    void* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, kBytes), hipSuccess);
    ActivityCapturingCollector collector(RocmTracer::GetTimestamp());
    ASSERT_OK(tracer.Enable(&collector));

    // EXPECT, not ASSERT, until Disable(): returning early would leave the
    // tracer enabled with a dangling collector.
    // HIP fills device memory with a kernel.
    EXPECT_EQ(hipMemsetAsync(buffer, 0, kBytes, /*stream=*/nullptr),
              hipSuccess);
    EXPECT_EQ(hipMemcpyAsync(host, buffer, kBytes, hipMemcpyDeviceToHost,
                             /*stream=*/nullptr),
              hipSuccess);
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
    FlushUntilRow(tracer, collector, RocmTracerEventType::Kernel);
    FlushUntilRow(tracer, collector, RocmTracerEventType::MemcpyD2H);
    tracer.Disable();
    ASSERT_EQ(hipFree(buffer), hipSuccess);

    EXPECT_THAT(collector.DeviceIds(RocmTracerEventType::Kernel),
                AllOf(Not(IsEmpty()), Each(hip_device)))
        << "memset on HIP device " << k;
    EXPECT_THAT(collector.DeviceIds(RocmTracerEventType::MemcpyD2H),
                AllOf(Not(IsEmpty()), Each(hip_device)))
        << "copy from HIP device " << k;
  }
  ASSERT_EQ(hipHostFree(host), hipSuccess);
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
}

// Keeps each HIP API event, keyed by correlation id.
class HipApiEventCollector : public EventCapturingCollector {
 public:
  void AddEvent(RocmTracerEvent&& event, bool) override {
    if (event.domain != RocmTracerEventDomain::HIP_API) {
      return;
    }
    absl::MutexLock lock(mu_);
    events_[event.correlation_id] = std::move(event);
  }

  absl::flat_hash_map<uint64_t, RocmTracerEvent> events() {
    absl::MutexLock lock(mu_);
    return events_;
  }

 private:
  absl::Mutex mu_;
  absl::flat_hash_map<uint64_t, RocmTracerEvent> events_ ABSL_GUARDED_BY(mu_);
};

// XProf groups a HIP launch into a step only when it shares a host line with
// the step's TraceMe, which is keyed by tsl::Env::GetCurrentThreadId().
// rocprofiler stamps records with the OS thread id, which differs where TSL
// hashes std::thread::id, so the test gives the record an OS id no thread has
// and checks that the event takes the external correlation id instead.
TEST(RocmTracerTest, HipApiEventTakesThreadIdFromExternalCorrelationId) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());
  constexpr uint64_t kOsTid = uint64_t{1} << 40;  // Above Linux's pid_max.
  constexpr uint64_t kTraceMeTid = kOsTid + 1;
  constexpr uint64_t kCallId = uint64_t{1} << 62;
  // A buffered HIP API record, as rocprofiler's callback thread delivers it.
  // Its external correlation id is what the tracer's request callback returned
  // on the calling thread.
  rocprofiler_buffer_tracing_hip_api_record_t record{};
  record.size = sizeof(record);
  record.kind = ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API;
  record.operation = ROCPROFILER_HIP_RUNTIME_API_ID_hipLaunchKernel;
  record.correlation_id.internal = kCallId;
  record.correlation_id.external.value = kTraceMeTid;
  record.thread_id = kOsTid;
  rocprofiler_record_header_t header{};
  header.category = ROCPROFILER_BUFFER_CATEGORY_TRACING;
  header.kind = ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API;
  header.payload = &record;
  rocprofiler_record_header_t* headers[] = {&header};

  HipApiEventCollector collector;
  ASSERT_OK(tracer.Enable(&collector));
  tracer.TracingCallback(tracer.context_, tracer.buffer_, headers, 1,
                         /*drop_count=*/0);
  tracer.Disable();

  EXPECT_THAT(
      collector.events(),
      Contains(Pair(kCallId, Field(&RocmTracerEvent::thread_id, kTraceMeTid))));
}

// rocprofiler stamps a real HIP call's record with what the tracer's external
// correlation callback returned on the calling thread. In this build TSL's id
// is the OS id, so this guards that HIP API calls are requested at all and get
// the thread id: otherwise the external id would be 0 or a stream.
TEST(RocmTracerTest, HipApiEventFromARealCallCarriesTheTraceMeId) {
  RocmTracer& tracer = RocmTracer::GetRocmTracerSingleton();
  ASSERT_TRUE(tracer.IsAvailable());
  HipApiEventCollector collector;
  ASSERT_OK(tracer.Enable(&collector));
  EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
  tracer.Disable();

  EXPECT_THAT(
      collector.events(),
      Contains(Pair(_, Field(&RocmTracerEvent::thread_id,
                             tsl::Env::Default()->GetCurrentThreadId()))));
}

}  // namespace
}  // namespace profiler
}  // namespace xla
