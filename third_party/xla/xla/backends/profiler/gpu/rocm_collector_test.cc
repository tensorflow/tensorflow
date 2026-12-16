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

#include "xla/backends/profiler/gpu/rocm_collector.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/profiler/gpu/rocm_tracer_utils.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {
namespace test {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using tsl::profiler::FindOrAddMutablePlaneWithName;
using tsl::profiler::XSpace;

TEST(RocmCollectorTest, ToXStatDecomposesDispatchGroupMemory) {
  KernelDetails kernel_info{};
  kernel_info.group_segment_size = 1536;
  kernel_info.static_group_segment_size = 1024;

  EXPECT_NE(ToXStat(kernel_info, /*occupancy_pct=*/0)
                .find("static_shared:1024 dynamic_shared:512"),
            std::string::npos);

  kernel_info.group_segment_size = 512;
  EXPECT_NE(ToXStat(kernel_info, /*occupancy_pct=*/0)
                .find("static_shared:1024 dynamic_shared:0"),
            std::string::npos);
}

TEST(RocmCollectorTest, TestAddKernelEventAndExport) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 100;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 2;

  constexpr uint64_t kStartWallTimeNs = 1000;
  constexpr uint64_t kStartGpuTimeNs = 2000;

  RocmTraceCollectorImpl collector(options, kStartWallTimeNs, kStartGpuTimeNs);

  // Above 2^32: correlation ids are 64-bit and must not be truncated.
  constexpr uint64_t kCorrelationId = (uint64_t{1} << 32) + 42;
  constexpr uint64_t kStartTimeNs = 3000;
  constexpr uint64_t kEndTimeNs = 4000;

  // === 1. Add API Callback Event ===
  RocmTracerEvent api_event;
  api_event.type = RocmTracerEventType::Kernel;
  api_event.source = RocmTracerEventSource::ApiCallback;
  api_event.domain = RocmTracerEventDomain::HIP_API;
  api_event.name = "test_rocm_kernel";
  api_event.correlation_id = kCorrelationId;
  api_event.thread_id = 999;
  api_event.kernel_info = KernelDetails{};

  collector.AddEvent(std::move(api_event), /*is_auxiliary=*/false);

  // === 2. Add Activity Event ===
  RocmTracerEvent activity_event;
  activity_event.type = RocmTracerEventType::Kernel;
  activity_event.source = RocmTracerEventSource::Activity;
  activity_event.domain = RocmTracerEventDomain::HIP_OPS;
  activity_event.name = "test_rocm_kernel";
  activity_event.correlation_id = kCorrelationId;
  activity_event.start_time_ns = kStartTimeNs;
  activity_event.end_time_ns = kEndTimeNs;
  // The only row is on HIP device 1, so it must export on GPU:1.
  activity_event.device_id = 1;
  activity_event.stream_id = 123;
  activity_event.kernel_info = KernelDetails{};

  collector.AddEvent(std::move(activity_event), /*is_auxiliary=*/false);

  // === 3. Finalize and Export ===
  collector.Flush();

  tensorflow::profiler::XSpace space;
  collector.Export(&space);

  // === 4. Check results ===
  ASSERT_GE(space.planes_size(), 1);
  const auto* gpu_plane =
      FindOrAddMutablePlaneWithName(&space, "/device:GPU:1");
  ASSERT_NE(gpu_plane, nullptr);

  ASSERT_GT(gpu_plane->lines_size(), 0);
  const auto& line = gpu_plane->lines(0);
  ASSERT_GT(line.events_size(), 0);

  const auto& event = line.events(0);
  EXPECT_EQ(event.offset_ps(), (kStartTimeNs - kStartGpuTimeNs) * 1000);
  EXPECT_EQ(event.duration_ps(), (kEndTimeNs - kStartTimeNs) * 1000);
  EXPECT_EQ(gpu_plane->event_metadata().at(event.metadata_id()).name(),
            "test_rocm_kernel");
}

// Regression test for the .front()-only iteration bug in
// ApiActivityInfoExchange. When N activity events share one
// correlation_id (the rocprofiler-sdk pattern for hipGraphLaunch-replayed
// kernels), all N must reach the exported XPlane, not just the first.
// Each must also keep its own kernel_details, not the first one's.
TEST(RocmCollectorTest, MultipleActivitiesPerCorrelationIdAllExported) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 100;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 1;

  constexpr uint64_t kStartWallTimeNs = 1000;
  constexpr uint64_t kStartGpuTimeNs = 2000;
  RocmTraceCollectorImpl collector(options, kStartWallTimeNs, kStartGpuTimeNs);

  // Single correlation_id shared by all events -- mirrors a hipGraphLaunch
  // that replays a captured graph: one API call, many kernel-dispatch
  // records emitted by rocprofiler-sdk under the same correlation_id.
  constexpr uint32_t kCorrelationId = 7;
  constexpr uint32_t kDeviceId = 0;
  constexpr uint64_t kStreamId = 123;

  RocmTracerEvent api_event;
  api_event.type = RocmTracerEventType::Kernel;
  api_event.source = RocmTracerEventSource::ApiCallback;
  api_event.domain = RocmTracerEventDomain::HIP_API;
  api_event.name = "hipGraphLaunch";
  api_event.correlation_id = kCorrelationId;
  api_event.thread_id = 999;
  api_event.kernel_info = KernelDetails{};
  collector.AddEvent(std::move(api_event), /*is_auxiliary=*/false);

  // Three GPU activity records, same correlation_id, same stream (so
  // they land on the same XLine), distinct names, timestamps and grids.
  struct ActivityShape {
    const char* name;
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t grid_x;  // Distinct per kernel, so a copied kernel_details shows.
    const char* expected_grid;
  };
  constexpr ActivityShape kActivities[] = {
      {"kernel_a", 3000, 3500, 1024, "grid:4,1,1"},
      {"kernel_b", 3500, 4000, 2048, "grid:8,1,1"},
      {"kernel_c", 4000, 4500, 4096, "grid:16,1,1"},
  };
  for (const auto& shape : kActivities) {
    RocmTracerEvent activity;
    activity.type = RocmTracerEventType::Kernel;
    activity.source = RocmTracerEventSource::Activity;
    activity.domain = RocmTracerEventDomain::HIP_OPS;
    activity.name = shape.name;
    activity.correlation_id = kCorrelationId;
    activity.start_time_ns = shape.start_ns;
    activity.end_time_ns = shape.end_ns;
    activity.device_id = kDeviceId;
    activity.stream_id = kStreamId;
    // ToXStat prints grid in workgroups (grid / workgroup), and 0 for any
    // dimension whose workgroup size is 0, so set all three.
    activity.kernel_info = KernelDetails{};
    activity.kernel_info.workgroup_x = 256;
    activity.kernel_info.workgroup_y = 1;
    activity.kernel_info.workgroup_z = 1;
    activity.kernel_info.grid_x = shape.grid_x;
    activity.kernel_info.grid_y = 1;
    activity.kernel_info.grid_z = 1;
    collector.AddEvent(std::move(activity), /*is_auxiliary=*/false);
  }

  collector.Flush();
  tensorflow::profiler::XSpace space;
  collector.Export(&space);

  const auto* gpu_plane =
      FindOrAddMutablePlaneWithName(&space, "/device:GPU:0");
  ASSERT_NE(gpu_plane, nullptr);

  // Pre-fix (.front()-only) would emit just one event here. The fix
  // iterates the entire vector, so all three activity records must
  // appear on the stream line. Dense stream remapping converts the raw
  // stream_id (123) to a sequential index (0), so we look for events on
  // any device line rather than matching a specific line ID.
  //
  // An event's kernel_details stat refers by id to the stat metadata whose
  // name is the ToXStat string. Empty if the event has no such stat.
  auto kernel_details_of = [&](const auto& ev) -> std::string {
    for (const auto& stat : ev.stats()) {
      if (gpu_plane->stat_metadata().at(stat.metadata_id()).name() ==
          "kernel_details") {
        return gpu_plane->stat_metadata().at(stat.ref_value()).name();
      }
    }
    return "";
  };
  size_t total_kernel_events = 0;
  absl::flat_hash_set<std::string> seen_names;
  for (const auto& line : gpu_plane->lines()) {
    total_kernel_events += line.events_size();
    for (const auto& ev : line.events()) {
      const std::string& name =
          gpu_plane->event_metadata().at(ev.metadata_id()).name();
      seen_names.insert(name);
      for (const auto& shape : kActivities) {
        if (name == shape.name) {
          const std::string details = kernel_details_of(ev);
          EXPECT_TRUE(absl::StrContains(details, shape.expected_grid))
              << name << " shows \"" << details
              << "\"; each graph kernel must keep its own kernel_details.";
        }
      }
    }
  }

  EXPECT_EQ(total_kernel_events, 3u)
      << "Expected all 3 activity records to be emitted under the same "
         "correlation_id; got "
      << total_kernel_events
      << " (this is the "
         "regression the .front()-only iteration introduced).";
  EXPECT_TRUE(seen_names.contains("kernel_a"));
  EXPECT_TRUE(seen_names.contains("kernel_b"));
  EXPECT_TRUE(seen_names.contains("kernel_c"));
}

// ---------------------------------------------------------------------------
// ROCTX marker (Generic event) handling.
//
// These live here rather than in rocm_tracer_test.cc deliberately: they drive
// RocmTraceCollectorImpl directly, with no rocprofiler context and no tracer
// singleton, so they exercise the collector contract on any host.
// ---------------------------------------------------------------------------

namespace {

RocmTracerEvent MakeMarkerEvent(absl::string_view label, uint64_t tid,
                                uint64_t start_ns, uint64_t end_ns) {
  RocmTracerEvent e;
  e.type = RocmTracerEventType::Generic;
  // ApiCallback is what routes this to a host line keyed on thread_id.
  e.source = RocmTracerEventSource::ApiCallback;
  e.domain = RocmTracerEventDomain::InvalidDomain;
  e.name = std::string(label);
  e.start_time_ns = start_ns;
  e.end_time_ns = end_ns;
  e.thread_id = tid;
  e.device_id = RocmTracerEvent::kInvalidDeviceId;
  e.correlation_id = RocmTracerEvent::kInvalidCorrelationId;
  e.stream_id = RocmTracerEvent::kInvalidStreamId;
  return e;
}

// A HIP API callback with no activity record, so Flush() drops it.
RocmTracerEvent MakeApiEvent(uint64_t correlation_id) {
  RocmTracerEvent e;
  e.type = RocmTracerEventType::Kernel;
  e.source = RocmTracerEventSource::ApiCallback;
  e.domain = RocmTracerEventDomain::HIP_API;
  e.name = "hipLaunchKernel";
  e.correlation_id = correlation_id;
  e.thread_id = 7;
  e.kernel_info = KernelDetails{};
  return e;
}

// Counts drops so the cap can be asserted on rather than inferred.
class DropCountingCollector : public RocmTraceCollectorImpl {
 public:
  using RocmTraceCollectorImpl::RocmTraceCollectorImpl;
  void OnEventsDropped(const std::string& reason, uint64_t id) override {
    ++drops_;
  }
  int drops() const { return drops_; }

 private:
  int drops_ = 0;
};

}  // namespace

// Marker events are routed to standalone_events_ by an early return that sits
// above the source-based branching, so they do not inherit the cap enforced
// there. Without an explicit guard an application emitting markers in a hot
// loop grows standalone_events_ without bound for the whole session -- the
// buffer is only drained at Flush(). This is the regression guard for that.
TEST(RocmCollectorTest, MarkerEventsRespectMaxCallbackApiEvents) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 8;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 1;

  DropCountingCollector collector(options, /*start_walltime_ns=*/1000,
                                  /*start_gputime_ns=*/2000);

  constexpr int kEmitted = 25;
  for (int i = 0; i < kEmitted; ++i) {
    collector.AddEvent(MakeMarkerEvent(absl::StrCat("marker_", i), /*tid=*/7,
                                       3000 + i, 3100 + i),
                       /*is_auxiliary=*/false);
  }

  EXPECT_EQ(collector.drops(), kEmitted - options.max_callback_api_events)
      << "every marker past the cap must be reported through OnEventsDropped, "
         "not silently retained";

  collector.Flush();
  XSpace space;
  collector.Export(&space);

  int marker_events = 0;
  for (const auto& plane : space.planes()) {
    for (const auto& line : plane.lines()) {
      if (absl::EndsWith(line.name(), "/ROCTX")) {
        marker_events += line.events_size();
      }
    }
  }
  EXPECT_EQ(marker_events, static_cast<int>(options.max_callback_api_events))
      << "the cap must bound what is retained, not just what is reported";
  EXPECT_THAT(space.warnings(),
              ElementsAre(HasSubstr(": 17 HIP API calls and ROCTX markers")));
}

// HIP API callbacks over the limit are counted and reported once, in Export().
// Auxiliary callbacks don't count toward the limit.
TEST(RocmCollectorTest, ApiCallbackDropsAreReportedOnce) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 3;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 1;
  RocmTraceCollectorImpl collector(options, /*start_walltime_ns=*/1000,
                                   /*start_gputime_ns=*/2000);

  for (uint64_t id = 1; id <= 10; ++id) {
    collector.AddEvent(MakeApiEvent(id), /*is_auxiliary=*/false);
  }
  collector.AddEvent(MakeApiEvent(11), /*is_auxiliary=*/true);
  collector.AddEvent(MakeApiEvent(12), /*is_auxiliary=*/true);
  collector.Flush();
  XSpace space;
  collector.Export(&space);

  EXPECT_THAT(
      space.warnings(),
      ElementsAre(AllOf(HasSubstr(": 7 HIP API calls and ROCTX markers"),
                        HasSubstr("limit of 3,"))));
}

// Reaching the limit exactly drops nothing, so there is no warning.
TEST(RocmCollectorTest, NoDropWarningWhenLimitIsReachedExactly) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 3;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 1;
  RocmTraceCollectorImpl collector(options, /*start_walltime_ns=*/1000,
                                   /*start_gputime_ns=*/2000);

  for (uint64_t id = 1; id <= 3; ++id) {
    collector.AddEvent(MakeApiEvent(id), /*is_auxiliary=*/false);
  }
  collector.Flush();
  XSpace space;
  collector.Export(&space);

  EXPECT_THAT(space.warnings(), IsEmpty());
}

// Flush() buckets standalone events into per_device_collector_[0], but
// Export() only iterates [0, num_gpus_). With no GPUs that slot is created and
// never exported, so the events would be silently lost; drop them explicitly
// instead, and do not crash.
TEST(RocmCollectorTest, MarkerEventsDroppedWhenNoGpusReported) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 100;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 0;

  RocmTraceCollectorImpl collector(options, /*start_walltime_ns=*/1000,
                                   /*start_gputime_ns=*/2000);
  collector.AddEvent(MakeMarkerEvent("orphan", /*tid=*/11, 3000, 3100),
                     /*is_auxiliary=*/false);
  collector.Flush();

  XSpace space;
  collector.Export(&space);  // must not crash

  for (const auto& plane : space.planes()) {
    for (const auto& line : plane.lines()) {
      EXPECT_FALSE(absl::EndsWith(line.name(), "/ROCTX"))
          << "no device plane exists to carry marker events";
    }
  }
}

// The routing contract, stated once without a tracer singleton: a marker and a
// kernel-launch API event on the SAME thread must land on different lines --
// "Host Threads/<tid>/ROCTX" and "Host Threads/<tid>" -- so marker bands sort
// directly beneath their owning thread after the merge into /host:CPU.
TEST(RocmCollectorTest, MarkerAndApiEventsOnSameThreadGetSeparateLines) {
  RocmTraceCollectorOptions options;
  options.max_callback_api_events = 100;
  options.max_activity_api_events = 100;
  options.max_annotation_strings = 100;
  options.num_gpus = 1;

  RocmTraceCollectorImpl collector(options, /*start_walltime_ns=*/1000,
                                   /*start_gputime_ns=*/2000);

  constexpr uint64_t kTid = 4242;
  collector.AddEvent(MakeMarkerEvent("my_range", kTid, 3000, 4000),
                     /*is_auxiliary=*/false);

  // The API event needs its Activity counterpart: ApiActivityInfoExchange
  // drops any ApiCallback event whose correlation_id has no activity record
  // (rocm_collector.cc, "could not find activity counterpart"). Markers are
  // exempt because they never enter that exchange -- which is the asymmetry
  // this test is here to pin down.
  constexpr uint32_t kCorrelationId = 55;

  RocmTracerEvent api_event;
  api_event.type = RocmTracerEventType::Kernel;
  api_event.source = RocmTracerEventSource::ApiCallback;
  api_event.domain = RocmTracerEventDomain::HIP_API;
  api_event.name = "some_kernel_launch";
  api_event.correlation_id = kCorrelationId;
  api_event.thread_id = kTid;
  api_event.device_id = 0;
  api_event.start_time_ns = 3100;
  api_event.end_time_ns = 3200;
  api_event.kernel_info = KernelDetails{};
  collector.AddEvent(std::move(api_event), /*is_auxiliary=*/false);

  RocmTracerEvent activity_event;
  activity_event.type = RocmTracerEventType::Kernel;
  activity_event.source = RocmTracerEventSource::Activity;
  activity_event.domain = RocmTracerEventDomain::HIP_OPS;
  activity_event.name = "some_kernel_launch";
  activity_event.correlation_id = kCorrelationId;
  activity_event.thread_id = kTid;
  activity_event.device_id = 0;
  activity_event.stream_id = 1;
  activity_event.start_time_ns = 3150;
  activity_event.end_time_ns = 3250;
  activity_event.kernel_info = KernelDetails{};
  collector.AddEvent(std::move(activity_event), /*is_auxiliary=*/false);

  collector.Flush();
  XSpace space;
  collector.Export(&space);

  bool found_marker_line = false;
  bool found_plain_host_line = false;
  for (const auto& plane : space.planes()) {
    for (const auto& line : plane.lines()) {
      if (line.name() == absl::StrCat("Host Threads/", kTid, "/ROCTX")) {
        found_marker_line = true;
        EXPECT_EQ(line.events_size(), 1);
      } else if (line.name() == absl::StrCat("Host Threads/", kTid)) {
        found_plain_host_line = true;
      }
    }
  }
  EXPECT_TRUE(found_marker_line) << "marker must get its own /ROCTX line";
  EXPECT_TRUE(found_plain_host_line)
      << "the API event must stay on the plain host-thread line";
}

}  // namespace test
}  // namespace profiler
}  // namespace xla
