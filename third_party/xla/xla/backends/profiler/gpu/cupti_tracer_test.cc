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

#include "xla/backends/profiler/gpu/cupti_tracer.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/time/time.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_activity.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_callbacks.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_driver_cbid.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_result.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/driver_types.h"
#include "xla/backends/profiler/gpu/cuda_test.h"
#include "xla/backends/profiler/gpu/cupti_buffer_events.h"
#include "xla/backends/profiler/gpu/cupti_collector.h"
#include "xla/backends/profiler/gpu/cupti_error_manager.h"
#include "xla/backends/profiler/gpu/cupti_interface.h"
#include "xla/backends/profiler/gpu/cupti_tracer_options_utils.h"
#include "xla/backends/profiler/gpu/cupti_wrapper.h"
#include "xla/backends/profiler/gpu/mock_cupti.h"
#include "xla/stream_executor/cuda/cuda_graph_annotation_registry.h"
#include "xla/tsl/profiler/utils/time_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/lib/scoped_annotation.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {
namespace test {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::stream_executor::gpu::CudaGraphAnnotationRegistry;
using ::testing::_;
using ::testing::AnyOfArray;
using ::testing::Contains;
using ::testing::DoAll;
using ::testing::HasSubstr;
using ::testing::Invoke;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Return;
using ::testing::SetArgPointee;
using ::testing::StrictMock;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

auto SetTimestampAndReturnSuccess(uint64_t timestamp) {
  return DoAll(SetArgPointee<1>(timestamp), Return(CUPTI_SUCCESS));
}

class TestableCuptiTracer : public CuptiTracer {
 public:
  explicit TestableCuptiTracer(CuptiInterface* cupti_interface)
      : CuptiTracer(cupti_interface) {}
};

class CuptiTracerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_GT(CuptiTracer::NumGpus(), 0) << "No devices found";
    auto mock_cupti = std::make_unique<StrictMock<MockCupti>>();
    mock_ = mock_cupti.get();
    cupti_error_manager_ =
        std::make_unique<CuptiErrorManager>(std::move(mock_cupti));
    cupti_tracer_ =
        std::make_unique<TestableCuptiTracer>(cupti_error_manager_.get());
    cupti_wrapper_ = std::make_unique<CuptiWrapper>();

    CuptiTracerCollectorOptions collector_options;
    collector_options.num_gpus = CuptiTracer::NumGpus();
    uint64_t start_gputime_ns = CuptiTracer::GetTimestamp();
    uint64_t start_walltime_ns = tsl::profiler::GetCurrentTimeNanos();
    cupti_collector_ = CreateCuptiCollector(
        collector_options, start_walltime_ns, start_gputime_ns);
  }

  void EnableProfiling(const CuptiTracerOptions& options) {
    cupti_tracer_->Enable(options, cupti_collector_.get()).IgnoreError();
  }

  void DisableProfiling() { cupti_tracer_->Disable(); }

  bool CuptiDisabled() const { return cupti_error_manager_->Disabled(); }

  CuptiTracerOptions KernelTraceOptions() {
    CuptiTracerOptions options;
    options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL};
    options.cbids_selected = {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel};
    return options;
  }

  void ExpectSuccessfulV1KernelTrace(CUpti_SubscriberHandle subscriber) {
    const int resource_cb_count = IsCudaNewEnoughForGraphTraceTest() ? 5 : 0;
    EXPECT_CALL(*mock_,
                EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
        .Times(resource_cb_count)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_,
                EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, SetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityUsePerThreadBuffer())
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityRegisterCallbacks(_, _))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_,
                EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
        .Times(resource_cb_count)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_,
                EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, Unsubscribe(subscriber))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
        .WillOnce(Return(CUPTI_SUCCESS));
  }

  void ExpectV2ResourceCallbacks(CUpti_SubscriberHandle subscriber,
                                 uint32_t enable) {
    const int count = IsCudaNewEnoughForGraphTraceTest() ? 5 : 0;
    if (count == 0) {
      return;
    }
    EXPECT_CALL(*mock_,
                EnableCallback(enable, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
        .Times(count)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
  }

  void ExpectV2KernelCallback(CUpti_SubscriberHandle subscriber,
                              uint32_t enable) {
    EXPECT_CALL(*mock_,
                EnableCallback(enable, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
        .WillOnce(Return(CUPTI_SUCCESS));
  }

  void ExpectV2KernelSession(CUpti_SubscriberHandle subscriber,
                             uint64_t preflight_timestamp,
                             uint64_t end_timestamp, uint64_t final_timestamp,
                             bool expect_preflight_timestamp = true) {
    if (expect_preflight_timestamp) {
      EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
          .WillOnce(SetTimestampAndReturnSuccess(preflight_timestamp));
    }
    ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
    ExpectV2KernelCallback(subscriber, /*enable=*/1);
    EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_,
                ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(end_timestamp));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(final_timestamp));
    ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
    ExpectV2KernelCallback(subscriber, /*enable=*/0);
    EXPECT_CALL(*mock_,
                ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
        .WillOnce(Return(CUPTI_SUCCESS));
    EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
        .WillOnce(Return(CUPTI_SUCCESS));
  }

  void RunCrossContextSubscribeDeadlockTest(
      CrossContextWorkloadMode workload_mode) {
    CuptiTracer* real_tracer = CuptiTracer::GetCuptiTracerSingleton();
    absl::Status last_session_status = absl::OkStatus();
    absl::Status workload_status =
        ExecuteCrossContextWorkloadDuringProfilerSubscribe(
            /*max_profiler_sessions=*/30, /*session_timeout=*/absl::Seconds(4),
            workload_mode, [&]() { cupti_wrapper_->Finalize(); },
            [&]() {
              CuptiTracerOptions options;
              options.cbids_selected = CuptiTracer::CreateDefaultCallbackIds();
              options.prefer_cupti_v2 = true;
              options.cupti_finalize = false;

              last_session_status =
                  real_tracer->PrepareForProfilerStart(options);
              if (!last_session_status.ok()) {
                return false;
              }
              last_session_status =
                  real_tracer->Enable(options, cupti_collector_.get());
              if (!last_session_status.ok()) {
                real_tracer->Disable();
                return false;
              }
              real_tracer->Disable();
              tensorflow::profiler::XSpace space;
              cupti_collector_->Export(&space, CuptiTracer::GetTimestamp());
              return true;
            });
    if (absl::IsCancelled(workload_status)) {
      GTEST_SKIP() << workload_status.message();
    }
    EXPECT_THAT(last_session_status, IsOk());
    EXPECT_THAT(workload_status, IsOk());
  }

  StrictMock<MockCupti>* mock_;
  std::unique_ptr<TestableCuptiTracer> cupti_tracer_;
  std::unique_ptr<CuptiErrorManager> cupti_error_manager_;
  std::unique_ptr<CuptiWrapper> cupti_wrapper_;
  std::unique_ptr<CuptiTraceCollector> cupti_collector_;
};

class CuptiV2SubscribeFallbackTest
    : public CuptiTracerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

class CuptiV2TimestampFallbackTest
    : public CuptiTracerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

TEST_P(CuptiV2SubscribeFallbackTest, FallsBackToV1) {
  EXPECT_FALSE(CuptiDisabled());

  // CuptiWrapper returns CUPTI_ERROR_NOT_SUPPORTED without calling
  // cuptiSubscribe_v2 when either cuptiSubscribe_v2 or cuptiGetTimestamp_v2 is
  // unavailable. CUPTI_ERROR_UNKNOWN from cuptiSubscribe_v2 is also safe to
  // fall back from because no V2 subscriber was successfully created.
  const CUptiResult result = GetParam();
  auto* const v1_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _)).WillOnce(Return(result));
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v1_subscriber), Return(CUPTI_SUCCESS)));
  ExpectSuccessfulV1KernelTrace(v1_subscriber);

  CuptiTracerOptions options = KernelTraceOptions();
  EnableProfiling(options);
  DisableProfiling();

  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalErrors, CuptiV2SubscribeFallbackTest,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE,
                                           CUPTI_ERROR_UNKNOWN));

TEST_P(CuptiV2TimestampFallbackTest, FallsBackToV1) {
  EXPECT_FALSE(CuptiDisabled());

  const CUptiResult result = GetParam();
  auto* const v2_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  auto* const v1_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{2});
  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v2_subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(v2_subscriber, _))
      .WillOnce(Return(result));
  EXPECT_CALL(*mock_, Unsubscribe(v2_subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v1_subscriber), Return(CUPTI_SUCCESS)));
  ExpectSuccessfulV1KernelTrace(v1_subscriber);

  CuptiTracerOptions options = KernelTraceOptions();
  EnableProfiling(options);
  DisableProfiling();

  EXPECT_FALSE(CuptiDisabled());
}

// NOT_SUPPORTED covers an unavailable V2 timestamp capability. NOT_COMPATIBLE
// covers a CUPTI state that is already bound to legacy V1 timestamps. UNKNOWN
// preserves fallback for an unclassified failure in the optional V2 path.
// All three are safe to fall back from because the tracer unsubscribes V2
// before retrying with V1.
INSTANTIATE_TEST_SUITE_P(NonfatalErrors, CuptiV2TimestampFallbackTest,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE,
                                           CUPTI_ERROR_UNKNOWN));

TEST_F(CuptiTracerTest,
       FatalTimestampV2FailureDoesNotUnsubscribeFreshSubscriberTwice) {
  EXPECT_FALSE(CuptiDisabled());

  auto* const v2_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v2_subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(v2_subscriber, _))
      .WillOnce(Return(CUPTI_ERROR_INVALID_PARAMETER));
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_INVALID_PARAMETER, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  // The error-manager undo stack owns this newly created subscriber and must
  // be the only code path that unsubscribes it.
  EXPECT_CALL(*mock_, Unsubscribe(v2_subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options;
  EnableProfiling(options);

  EXPECT_TRUE(CuptiDisabled());
}

TEST_F(CuptiTracerTest, PreparesFreshV2SubscriberForEachSession) {
  EXPECT_FALSE(CuptiDisabled());

  CuptiTracerOptions options = KernelTraceOptions();

  for (uintptr_t session = 1; session <= 2; ++session) {
    ::testing::InSequence in_sequence;
    auto* const subscriber = reinterpret_cast<CUpti_SubscriberHandle>(session);
    EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
        .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(session * 10));

    ASSERT_OK(cupti_tracer_->PrepareForProfilerStart(options));

    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(session * 10 + 1));
    ASSERT_OK_AND_ASSIGN(uint64_t prepare_timestamp,
                         cupti_tracer_->GetTimestampForSubscriber());
    EXPECT_EQ(prepare_timestamp, session * 10 + 1);

    ExpectV2KernelSession(subscriber, /*preflight_timestamp=*/0,
                          /*end_timestamp=*/session * 10 + 2,
                          /*final_timestamp=*/session * 10 + 3,
                          /*expect_preflight_timestamp=*/false);
    EXPECT_CALL(*mock_, Unsubscribe(subscriber))
        .WillOnce(Return(CUPTI_SUCCESS));

    EnableProfiling(options);
    DisableProfiling();
    ASSERT_OK_AND_ASSIGN(uint64_t tracing_end_time_ns,
                         cupti_collector_->GetTracingEndTimeNs());
    EXPECT_EQ(tracing_end_time_ns, session * 10 + 3);
  }

  EXPECT_FALSE(CuptiDisabled());
}

TEST_F(CuptiTracerTest, FinalTimestampFailurePreservesEndTime) {
  ::testing::InSequence in_sequence;
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  ExpectV2KernelCallback(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(2));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(Return(CUPTI_ERROR_INVALID_PARAMETER));
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_INVALID_PARAMETER, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  // A fatal timestamp failure is handled by CuptiErrorManager's undo stack.
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  // KernelTraceOptions registers CUDA graph resource callbacks before its
  // cuLaunchKernel callback. CuptiErrorManager undoes those registrations
  // last-in, first-out.
  ExpectV2KernelCallback(subscriber, /*enable=*/0);
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options = KernelTraceOptions();
  EnableProfiling(options);
  DisableProfiling();
  // If the final V2 timestamp query fails, retain the valid pre-teardown
  // timestamp as the trace end time.
  ASSERT_OK_AND_ASSIGN(uint64_t tracing_end_time_ns,
                       cupti_collector_->GetTracingEndTimeNs());
  EXPECT_EQ(tracing_end_time_ns, 2);
  EXPECT_TRUE(CuptiDisabled());
  // A stale handle would make this retry issue an unexpected second
  // Unsubscribe call through the disabled error manager.
  EnableProfiling(options);
}

TEST_F(CuptiTracerTest, DisableScopeRangeTracking) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});

  CuptiTracerOptions options = KernelTraceOptions();
  options.enable_scope_range_tracking = false;
  options.prefer_cupti_v2 = true;  // Use V2

  ::testing::InSequence in_sequence;

  // 1. Enable sequence
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));

  // 2. Call in PrepareSubscriberForSession (validation)
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(10));

  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  ExpectV2KernelCallback(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));

  // Now run the flow to enable.
  EnableProfiling(options);

  // 3. Simulate callback
  CUpti_CallbackData cbdata{};
  cbdata.callbackSite = CUPTI_API_EXIT;
  cbdata.context = reinterpret_cast<CUcontext>(uintptr_t{1});
  uint64_t correlationData = 100;
  cbdata.correlationData = &correlationData;
  cbdata.correlationId = 1;

  EXPECT_CALL(*mock_, GetDeviceId(cbdata.context, _))
      .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));

  // It will call GetTimestampV2 for end_tsc.
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(50));  // Callback timestamp

  {
    tsl::profiler::ScopedAnnotation annotation("test_annotation");

    EXPECT_OK(cupti_tracer_->HandleCallback(
        CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
        &cbdata));
  }

  // 4. Disable sequence
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(100));  // fallback_stop_timestamp
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(200));  // stop_timestamp

  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  ExpectV2KernelCallback(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));

  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));

  DisableProfiling();

  // Verify collector
  tensorflow::profiler::XSpace space;
  cupti_collector_->Export(&space, 200);  // Pass end_gpu_ns

  tensorflow::profiler::XPlane* tree_plane =
      tsl::profiler::FindMutablePlaneWithName(
          &space, tsl::profiler::kScopeRangeIdTreePlaneName);
  EXPECT_EQ(tree_plane, nullptr);
}

// A cuGraphAdd*Node API exit can reach the tracer without a preceding
// CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED callback on the same thread, e.g. when
// graph resource callbacks are unavailable (CUDA < 12.0) or tracing starts
// while the driver call is in flight. The per-thread graph node map is then
// empty, and the exit handler must still record the API event without
// dereferencing the map's begin() iterator.
TEST_F(CuptiTracerTest, GraphNodeApiExitWithoutNodeCreatedCallback) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL};
  options.cbids_selected = {CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode};

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_,
              EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EnableProfiling(options);

  // Deliver only the API exit; no resource callback has populated the graph
  // node map on this thread. Timestamps are offsets from the collector's start
  // time so that Export() keeps the event.
  const uint64_t start_ns = cupti_collector_->GetProfileStartTimeNs();
  uint64_t api_enter_timestamp = start_ns + 10;
  CUpti_CallbackData cbdata{};
  cbdata.callbackSite = CUPTI_API_EXIT;
  cbdata.context = reinterpret_cast<CUcontext>(uintptr_t{1});
  cbdata.functionName = "cuGraphAddKernelNode";
  cbdata.correlationData = &api_enter_timestamp;
  cbdata.correlationId = 1;

  // A preceding cuGraphLaunch on the same thread must not leak its executable
  // graph_id into the subsequent cuGraphAddKernelNode exit.
  cuGraphLaunch_params launch_params{
      reinterpret_cast<CUgraphExec>(uintptr_t{101}), nullptr};
  CUpti_CallbackData launch_cbdata = cbdata;
  launch_cbdata.functionName = "cuGraphLaunch";
  launch_cbdata.functionParams = &launch_params;
  EXPECT_CALL(*mock_, GetDeviceId(cbdata.context, _))
      .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 15));
  EXPECT_CALL(*mock_, GetGraphExecId(launch_params.hGraph, _))
      .WillOnce(DoAll(SetArgPointee<1>(8), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetStreamIdEx(cbdata.context, nullptr, 0, _))
      .WillOnce(DoAll(SetArgPointee<3>(42), Return(CUPTI_SUCCESS)));
  EXPECT_OK(cupti_tracer_->HandleCallback(CUPTI_CB_DOMAIN_DRIVER_API,
                                          CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
                                          &launch_cbdata));

  EXPECT_CALL(*mock_, GetDeviceId(cbdata.context, _))
      .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 20));
  EXPECT_OK(cupti_tracer_->HandleCallback(
      CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode,
      &cbdata));

  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 30));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 40));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_,
              EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  DisableProfiling();
  EXPECT_FALSE(CuptiDisabled());

  tensorflow::profiler::XSpace space;
  cupti_collector_->Export(&space, /*end_gpu_ns=*/start_ns + 40);
  const tensorflow::profiler::XPlane* host_plane =
      tsl::profiler::FindPlaneWithName(space,
                                       tsl::profiler::kCuptiDriverApiPlaneName);
  ASSERT_NE(host_plane, nullptr);
  int num_graph_node_events = 0;
  int num_graph_launch_events = 0;
  for (const tensorflow::profiler::XLine& line : host_plane->lines()) {
    for (const tensorflow::profiler::XEvent& event : line.events()) {
      auto metadata_it = host_plane->event_metadata().find(event.metadata_id());
      if (metadata_it == host_plane->event_metadata().end()) {
        continue;
      }
      if (metadata_it->second.name() == "cuGraphAddKernelNode") {
        ++num_graph_node_events;
      } else if (metadata_it->second.name() == "cuGraphLaunch (CudaGraph:8)") {
        ++num_graph_launch_events;
      }
    }
  }
  EXPECT_EQ(num_graph_node_events, 1);
  EXPECT_EQ(num_graph_launch_events, 1);
}

// Makes `mock` accept a CUPTI V2 session. The other calls it gets succeed by
// default.
void AcceptV2Session(::testing::NiceMock<MockCupti>& mock) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  ON_CALL(mock, SubscribeV2(_, _, _))
      .WillByDefault(
          DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  ON_CALL(mock, GetTimestampV2(subscriber, _))
      .WillByDefault(SetTimestampAndReturnSuccess(1));
}

int ActiveHarvestHolds() {
  return CudaGraphAnnotationRegistry::Default().GetStats().active_holds;
}

// The harvest hold tests talk to the mock directly because only the hold
// count matters here, not the CUPTI calls. The counts are relative to the
// start of each test, so they don't depend on other users of the process-wide
// registry.
TEST_F(CuptiTracerTest, EnableTakesHoldDisableReleases) {
  const int holds_before = ActiveHarvestHolds();
  ::testing::NiceMock<MockCupti> mock;
  AcceptV2Session(mock);
  TestableCuptiTracer tracer(&mock);

  ASSERT_OK(tracer.Enable(KernelTraceOptions(), cupti_collector_.get()));
  EXPECT_EQ(ActiveHarvestHolds(), holds_before + 1);

  tracer.Disable();
  EXPECT_EQ(ActiveHarvestHolds(), holds_before);
}

// Callers don't call Disable() after a failed Enable(), so Enable() must
// release the hold itself.
TEST_F(CuptiTracerTest, EnableFailureReleasesHold) {
  const int holds_before = ActiveHarvestHolds();
  ::testing::NiceMock<MockCupti> mock;
  AcceptV2Session(mock);
  ON_CALL(mock, EnableCallback(_, _, _, _))
      .WillByDefault(Return(CUPTI_ERROR_UNKNOWN));
  TestableCuptiTracer tracer(&mock);

  EXPECT_FALSE(
      tracer.Enable(KernelTraceOptions(), cupti_collector_.get()).ok());
  EXPECT_EQ(ActiveHarvestHolds(), holds_before);
}

// Enable() warns when a session selects graph-level tracing while command
// buffer telemetry has recorded node annotations, which such a session can't
// use. The warning is logged once per process, so no other test may trigger
// it.
TEST_F(CuptiTracerTest, WarnsWhenGraphTraceHidesNodeAnnotations) {
  CudaGraphAnnotationRegistry& registry =
      CudaGraphAnnotationRegistry::Default();
  registry.ClearForTesting();
  ::testing::NiceMock<MockCupti> mock;
  AcceptV2Session(mock);
  TestableCuptiTracer tracer(&mock);
  CuptiTracerOptions graph_trace_options = KernelTraceOptions();
  graph_trace_options.activities_selected.push_back(
      CUPTI_ACTIVITY_KIND_GRAPH_TRACE);

  int warnings = 0;
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       HasSubstr("--xla_gpu_enable_command_buffer_telemetry")))
      .WillRepeatedly([&warnings] { ++warnings; });
  log.StartCapturingLogs();

  // Graph-level tracing, but no recorded annotations.
  ASSERT_OK(tracer.Enable(graph_trace_options, cupti_collector_.get()));
  tracer.Disable();
  EXPECT_EQ(warnings, 0);

  // Recorded annotations, but node-level tracing.
  constexpr uint32_t kGraphId = 1;
  constexpr uint64_t kNodeId = 1001;
  ASSERT_TRUE(registry.TrackGraph(kGraphId));
  ASSERT_TRUE(registry.RegisterNodeAnnotation(
      kGraphId, kNodeId,
      "XlaModule:#hlo_module=test_mod#::fusion.1:#hlo_op=fusion.1#"));
  ASSERT_OK(tracer.Enable(KernelTraceOptions(), cupti_collector_.get()));
  tracer.Disable();
  EXPECT_EQ(warnings, 0);

  // Both.
  ASSERT_OK(tracer.Enable(graph_trace_options, cupti_collector_.get()));
  tracer.Disable();
  EXPECT_EQ(warnings, 1);

  // Both again, in a second session: the warning is logged only once.
  ASSERT_OK(tracer.Enable(graph_trace_options, cupti_collector_.get()));
  tracer.Disable();
  EXPECT_EQ(warnings, 1);

  registry.ClearForTesting();
}

TEST_F(CuptiTracerTest, CuGraphLaunchRecordsLaunchStreamId) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL};
  options.cbids_selected = {CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
                            CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz};

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                                     CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EnableProfiling(options);

  const uint64_t start_ns = cupti_collector_->GetProfileStartTimeNs();
  auto* const context = reinterpret_cast<CUcontext>(uintptr_t{1});

  auto handle_graph_launch = [&](CUpti_driver_api_trace_cbid cbid,
                                 const char* name, uint8_t per_thread_stream,
                                 uint32_t idx) {
    uint64_t enter_ts = start_ns + 10 + idx * 20;
    auto* const h_graph = reinterpret_cast<CUgraphExec>(uintptr_t{101 + idx});
    auto* const h_stream = reinterpret_cast<CUstream>(uintptr_t{201 + idx});
    cuGraphLaunch_params params{h_graph, h_stream};
    CUpti_CallbackData cbdata{};
    cbdata.callbackSite = CUPTI_API_EXIT;
    cbdata.context = context;
    cbdata.functionName = name;
    cbdata.functionParams = &params;
    cbdata.correlationData = &enter_ts;
    cbdata.correlationId = 10 + idx;

    EXPECT_CALL(*mock_, GetDeviceId(context, _))
        .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(enter_ts + 10));
    EXPECT_CALL(*mock_, GetGraphExecId(h_graph, _))
        .WillOnce(DoAll(SetArgPointee<1>(7 + idx), Return(CUPTI_SUCCESS)));
    EXPECT_CALL(*mock_, GetStreamIdEx(context, h_stream, per_thread_stream, _))
        .WillOnce(DoAll(SetArgPointee<3>(42), Return(CUPTI_SUCCESS)));
    EXPECT_OK(cupti_tracer_->HandleCallback(CUPTI_CB_DOMAIN_DRIVER_API, cbid,
                                            &cbdata));
  };

  handle_graph_launch(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, "cuGraphLaunch",
                      /*per_thread_stream=*/0, /*idx=*/0);
  handle_graph_launch(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
                      "cuGraphLaunch_ptsz", /*per_thread_stream=*/1, /*idx=*/1);

  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 50));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 60));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_, EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                                     CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  DisableProfiling();

  for (uint32_t idx = 0; idx < 2; ++idx) {
    CuptiTracerEvent event{};
    event.type = CuptiTracerEventType::Kernel;
    event.source = CuptiTracerEventSource::Activity;
    event.name = "graph_kernel";
    event.start_time_ns = start_ns + 15 + idx * 20;
    event.end_time_ns = start_ns + 25 + idx * 20;
    event.correlation_id = 10 + idx;
    event.stream_id = static_cast<int64_t>(99 + idx);
    event.graph_id = 7 + idx;
    cupti_collector_->AddEvent(std::move(event));
  }

  tensorflow::profiler::XSpace space;
  cupti_collector_->Export(&space, /*end_gpu_ns=*/start_ns + 60);
  const tensorflow::profiler::XPlane* gpu_plane =
      tsl::profiler::FindPlaneWithName(space, tsl::profiler::GpuPlaneName(0));
  ASSERT_NE(gpu_plane, nullptr);
  ASSERT_EQ(gpu_plane->lines_size(), 1);
  EXPECT_EQ(gpu_plane->lines(0).id(), 99);
  EXPECT_EQ(gpu_plane->lines(0).events_size(), 2);
}

// Host events of stream APIs carry the id of the stream they were called on.
// Failing to look up a stream id does not disable CUPTI.
TEST_F(CuptiTracerTest, StreamApis) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL};
  options.cbids_selected = {CUPTI_DRIVER_TRACE_CBID_cuEventRecord,
                            CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
                            CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent,
                            CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc};

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  for (CUpti_driver_api_trace_cbid cbid : options.cbids_selected) {
    EXPECT_CALL(*mock_,
                EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid))
        .WillOnce(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EnableProfiling(options);

  const uint64_t start_ns = cupti_collector_->GetProfileStartTimeNs();
  auto* const context = reinterpret_cast<CUcontext>(uintptr_t{1});
  auto* const stream = reinterpret_cast<CUstream>(uintptr_t{2});
  auto* const cuda_event = reinterpret_cast<CUevent>(uintptr_t{3});
  cuEventRecord_params record_params{cuda_event, stream};
  cuStreamSynchronize_params sync_params{stream};
  cuStreamWaitEvent_params wait_params{stream, cuda_event, /*Flags=*/0};
  cuLaunchHostFunc_params host_func_params{stream, /*fn=*/nullptr,
                                           /*userData=*/nullptr};

  auto handle_api_exit = [&](CUpti_driver_api_trace_cbid cbid, const char* name,
                             const void* params, uint32_t idx,
                             CUptiResult stream_id_result = CUPTI_SUCCESS) {
    uint64_t enter_ts = start_ns + 10 + idx * 20;
    CUpti_CallbackData cbdata{};
    cbdata.callbackSite = CUPTI_API_EXIT;
    cbdata.context = context;
    cbdata.functionName = name;
    cbdata.functionParams = params;
    cbdata.correlationData = &enter_ts;
    cbdata.correlationId = 10 + idx;

    EXPECT_CALL(*mock_, GetDeviceId(context, _))
        .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(enter_ts + 10));
    EXPECT_CALL(*mock_, GetStreamIdEx(nullptr, stream, 0, _))
        .WillOnce(DoAll(SetArgPointee<3>(42 + idx), Return(stream_id_result)));
    EXPECT_OK(cupti_tracer_->HandleCallback(CUPTI_CB_DOMAIN_DRIVER_API, cbid,
                                            &cbdata));
  };
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuEventRecord, "cuEventRecord",
                  &record_params, /*idx=*/0);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
                  "cuStreamSynchronize", &sync_params, /*idx=*/1);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent,
                  "cuStreamWaitEvent", &wait_params, /*idx=*/2);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc, "cuLaunchHostFunc",
                  &host_func_params, /*idx=*/3);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
                  "cuStreamSynchronize", &sync_params, /*idx=*/4,
                  CUPTI_ERROR_INVALID_STREAM);
  EXPECT_FALSE(CuptiDisabled());

  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 110));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 120));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  for (CUpti_driver_api_trace_cbid cbid : options.cbids_selected) {
    EXPECT_CALL(*mock_,
                EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid))
        .WillOnce(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  DisableProfiling();

  tensorflow::profiler::XSpace space;
  cupti_collector_->Export(&space, /*end_gpu_ns=*/start_ns + 120);
  const tensorflow::profiler::XPlane* host_plane =
      tsl::profiler::FindPlaneWithName(space,
                                       tsl::profiler::kCuptiDriverApiPlaneName);
  ASSERT_NE(host_plane, nullptr);
  std::vector<std::pair<std::string, int64_t>> event_streams;
  for (const tensorflow::profiler::XLine& line : host_plane->lines()) {
    for (const tensorflow::profiler::XEvent& event : line.events()) {
      for (const tensorflow::profiler::XStat& stat : event.stats()) {
        if (host_plane->stat_metadata().at(stat.metadata_id()).name() ==
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kStream)) {
          event_streams.emplace_back(
              host_plane->event_metadata().at(event.metadata_id()).name(),
              stat.int64_value());
        }
      }
    }
  }
  EXPECT_THAT(event_streams,
              UnorderedElementsAre(
                  Pair("cuEventRecord", 42), Pair("cuStreamSynchronize", 43),
                  Pair("cuStreamWaitEvent", 44), Pair("cuLaunchHostFunc", 45)));
}

// CUDA graph node updates are only traced with
// gpu_enable_cupti_graph_updates_trace.
TEST(CuptiCallbackIdsTest, GraphUpdates) {
  std::vector<CUpti_driver_api_trace_cbid_enum> defaults =
      CuptiTracer::CreateDefaultCallbackIds();
  std::vector<CUpti_driver_api_trace_cbid_enum> updates =
      CuptiTracer::CreateCudaGraphNodeUpdateCallbackIds();
  EXPECT_THAT(updates,
              Contains(CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetAttribute));
  EXPECT_THAT(defaults, Not(Contains(AnyOfArray(updates))));
  std::vector<CUpti_driver_api_trace_cbid_enum> defaults_and_updates = defaults;
  defaults_and_updates.insert(defaults_and_updates.end(), updates.begin(),
                              updates.end());

  for (bool enable : {false, true}) {
    SCOPED_TRACE(enable);
    tensorflow::ProfileOptions profile_options;
    (*profile_options.mutable_advanced_configuration())
        ["gpu_enable_cupti_graph_updates_trace"]
            .set_bool_value(enable);
    CuptiTracerCollectorOptions collector_options;

    CuptiTracerOptions tracer_options;
    tracer_options.cbids_selected = defaults;
    ASSERT_OK(UpdateCuptiTracerOptionsFromProfilerOptions(
        profile_options, tracer_options, collector_options));
    EXPECT_THAT(
        tracer_options.cbids_selected,
        UnorderedElementsAreArray(enable ? defaults_and_updates : defaults));

    // An empty list traces all driver API callbacks, so it stays empty.
    CuptiTracerOptions all_callbacks_options;
    ASSERT_OK(UpdateCuptiTracerOptionsFromProfilerOptions(
        profile_options, all_callbacks_options, collector_options));
    EXPECT_THAT(all_callbacks_options.cbids_selected, IsEmpty());
  }
}

// Only the call that created a graph is named with its id. Later calls on the
// same thread, like cuGraphDestroy, do not get the id of the last created
// graph.
TEST_F(CuptiTracerTest, GraphCallsAfterCreate) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL};
  options.cbids_selected = {
      CUPTI_DRIVER_TRACE_CBID_cuGraphCreate,
      CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetAttribute,
      CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy};

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  for (CUpti_driver_api_trace_cbid cbid : options.cbids_selected) {
    EXPECT_CALL(*mock_,
                EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid))
        .WillOnce(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EnableProfiling(options);

  const uint64_t start_ns = cupti_collector_->GetProfileStartTimeNs();
  auto* const context = reinterpret_cast<CUcontext>(uintptr_t{1});
  auto* const graph = reinterpret_cast<CUgraph>(uintptr_t{2});

  auto handle_api_exit = [&](CUpti_driver_api_trace_cbid cbid, const char* name,
                             uint32_t idx) {
    uint64_t enter_ts = start_ns + 10 + idx * 20;
    CUpti_CallbackData cbdata{};
    cbdata.callbackSite = CUPTI_API_EXIT;
    cbdata.context = context;
    cbdata.functionName = name;
    cbdata.correlationData = &enter_ts;
    cbdata.correlationId = 10 + idx;

    EXPECT_CALL(*mock_, GetDeviceId(context, _))
        .WillOnce(DoAll(SetArgPointee<1>(0), Return(CUPTI_SUCCESS)));
    EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
        .WillOnce(SetTimestampAndReturnSuccess(enter_ts + 10));
    EXPECT_OK(cupti_tracer_->HandleCallback(CUPTI_CB_DOMAIN_DRIVER_API, cbid,
                                            &cbdata));
  };

  // The driver creates the graph inside cuGraphCreate.
  CUpti_GraphData graph_data{};
  graph_data.graph = graph;
  CUpti_ResourceData resource_data{};
  resource_data.context = context;
  resource_data.resourceDescriptor = &graph_data;
  EXPECT_CALL(*mock_, GetGraphId(graph, _))
      .WillOnce(DoAll(SetArgPointee<1>(5), Return(CUPTI_SUCCESS)));
  EXPECT_OK(cupti_tracer_->HandleCallback(
      CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_GRAPH_CREATED,
      reinterpret_cast<const CUpti_CallbackData*>(&resource_data)));
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuGraphCreate, "cuGraphCreate",
                  /*idx=*/0);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetAttribute,
                  "cuGraphKernelNodeSetAttribute", /*idx=*/1);
  handle_api_exit(CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy, "cuGraphDestroy",
                  /*idx=*/2);

  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 70));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(start_ns + 80));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  for (CUpti_driver_api_trace_cbid cbid : options.cbids_selected) {
    EXPECT_CALL(*mock_,
                EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid))
        .WillOnce(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  DisableProfiling();

  tensorflow::profiler::XSpace space;
  cupti_collector_->Export(&space, /*end_gpu_ns=*/start_ns + 80);
  const tensorflow::profiler::XPlane* host_plane =
      tsl::profiler::FindPlaneWithName(space,
                                       tsl::profiler::kCuptiDriverApiPlaneName);
  ASSERT_NE(host_plane, nullptr);
  std::vector<std::string> event_names;
  for (const tensorflow::profiler::XLine& line : host_plane->lines()) {
    for (const tensorflow::profiler::XEvent& event : line.events()) {
      event_names.push_back(
          host_plane->event_metadata().at(event.metadata_id()).name());
    }
  }
  EXPECT_THAT(event_names, UnorderedElementsAre("cuGraphCreate (CudaGraph:5)",
                                                "cuGraphKernelNodeSetAttribute",
                                                "cuGraphDestroy"));
}

TEST_F(CuptiTracerTest,
       MultipleSubscribersNotSupportedBacksOffAndAllowsSubsequentSession) {
  EXPECT_FALSE(CuptiDisabled());
  EXPECT_TRUE(cupti_tracer_->IsAvailable());

  CuptiTracerOptions options = KernelTraceOptions();
  auto* const v1_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});

  ::testing::InSequence in_sequence;

  // First session: an external subscriber (such as Nsight Systems or Nsight
  // Compute) holds CUPTI, so Subscribe returns
  // CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED.
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(Return(CUPTI_ERROR_NOT_SUPPORTED));
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(Return(CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED));
  EXPECT_CALL(*mock_, GetResultString(
                          CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));

  EXPECT_THAT(cupti_tracer_->Enable(options, cupti_collector_.get()),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_FALSE(CuptiDisabled());

  // Calling Disable() after a backed-off Enable() must be a safe no-op.
  DisableProfiling();
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_FALSE(CuptiDisabled());

  // Second session: external subscriber detached, so Subscribe succeeds.
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(Return(CUPTI_ERROR_NOT_SUPPORTED));
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v1_subscriber), Return(CUPTI_SUCCESS)));
  ExpectSuccessfulV1KernelTrace(v1_subscriber);

  EXPECT_THAT(cupti_tracer_->Enable(options, cupti_collector_.get()), IsOk());
  EXPECT_FALSE(cupti_tracer_->IsAvailable());
  DisableProfiling();
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_FALSE(CuptiDisabled());
}

TEST_F(CuptiTracerTest,
       PrepareForProfilerStartBacksOffOnMultipleSubscribersNotSupported) {
  EXPECT_FALSE(CuptiDisabled());
  EXPECT_TRUE(cupti_tracer_->IsAvailable());

  CuptiTracerOptions options = KernelTraceOptions();
  options.prefer_cupti_v2 = false;
  auto* const v1_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});

  ::testing::InSequence in_sequence;

  // First session fails in PrepareForProfilerStart with error 39.
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(Return(CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED));
  EXPECT_CALL(*mock_, GetResultString(
                          CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));

  EXPECT_THAT(cupti_tracer_->PrepareForProfilerStart(options),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_FALSE(CuptiDisabled());

  // Second session succeeds.
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(v1_subscriber), Return(CUPTI_SUCCESS)));
  ExpectSuccessfulV1KernelTrace(v1_subscriber);

  EXPECT_THAT(cupti_tracer_->PrepareForProfilerStart(options), IsOk());
  EXPECT_THAT(cupti_tracer_->Enable(options, cupti_collector_.get()), IsOk());
  DisableProfiling();
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_FALSE(CuptiDisabled());
}

TEST_F(CuptiTracerTest,
       InsufficientPrivilegesInPrepareForProfilerStartSetsNeedRootAccess) {
  EXPECT_FALSE(CuptiDisabled());
  EXPECT_FALSE(cupti_tracer_->NeedRootAccess());

  CuptiTracerOptions options = KernelTraceOptions();
  options.prefer_cupti_v2 = false;

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(Return(CUPTI_ERROR_INSUFFICIENT_PRIVILEGES));
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_INSUFFICIENT_PRIVILEGES, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));

  EXPECT_THAT(cupti_tracer_->PrepareForProfilerStart(options),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_TRUE(cupti_tracer_->NeedRootAccess());
  EXPECT_TRUE(cupti_tracer_->IsAvailable());
  EXPECT_TRUE(CuptiDisabled());
}

// Reproduces the CUPTI bug where enabling CUPTI_ACTIVITY_KIND_GRAPH_TRACE and
// calling cuptiFinalize() at the end of a profiling session corrupts a
// pre-existing cudaGraphExec_t that was launched during the session, causing
// subsequent launches after cuptiFinalize() to fail with
// cudaErrorIllegalAddress (700).
// Disabled by default because it corrupts the CUDA context; run manually with
// --test_arg=--gunit_also_run_disabled_tests (or
// --test_arg=--gtest_also_run_disabled_tests in OSS).
TEST_F(CuptiTracerTest,
       DISABLED_GraphTraceWithCuptiFinalizeCrashesOnPostSessionGraphLaunch) {
  CuptiTracer* real_tracer = CuptiTracer::GetCuptiTracerSingleton();

  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                 CUPTI_ACTIVITY_KIND_GRAPH_TRACE};
  options.cbids_selected = CuptiTracer::CreateDefaultCallbackIds();
  options.prefer_cupti_v2 = false;
  options.cupti_finalize = true;

  cudaError_t err = ExecuteGraphBeforeDuringAndAfterProfiler(
      [&]() {
        EXPECT_THAT(real_tracer->Enable(options, cupti_collector_.get()),
                    IsOk());
      },
      [&]() { real_tracer->Disable(); });
  EXPECT_EQ(err, cudaSuccess)
      << "Post-session graph launch failed after cuptiFinalize() with error "
      << static_cast<int>(err);
}

// Reproduces the CUPTI bug where concurrent stream capture
// (cudaStreamBeginCaptureToGraph) + child graph node update
// (cudaGraphExecChildGraphNodeSetParams) + launch of a parent CUDA graph
// containing a conditional IF node while a profiler thread starts and stops
// CUPTI sessions with cuptiFinalize() (even without
// CUPTI_ACTIVITY_KIND_GRAPH_TRACE) triggers cudaErrorLaunchFailure (719) and
// CUPTI_ERROR_NOT_INITIALIZED (15) or deadlocks inside CUPTI / CUDA driver
// locks.
// Disabled by default because it crashes or hangs the CUDA context; run
// manually with --test_arg=--gunit_also_run_disabled_tests (or
// --test_arg=--gtest_also_run_disabled_tests in OSS).
TEST_F(CuptiTracerTest,
       DISABLED_ConcurrentConditionalGraphUpdateWithCuptiFinalizeFails) {
  CuptiTracer* real_tracer = CuptiTracer::GetCuptiTracerSingleton();

  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL};
  // Leave cbids_selected empty so CuptiTracer enables the full
  // CUPTI_CB_DOMAIN_DRIVER_API domain (including stream capture and child
  // graph node update callbacks).
  options.cbids_selected = {};
  options.prefer_cupti_v2 = false;
  options.cupti_finalize = true;

  absl::Status last_enable_status = absl::OkStatus();
  cudaError_t worker_err =
      ExecuteConcurrentConditionalGraphUpdateDuringProfiler(
          /*max_profiler_sessions=*/15, [&]() {
            last_enable_status =
                real_tracer->Enable(options, cupti_collector_.get());
            if (!last_enable_status.ok()) {
              return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            real_tracer->Disable();
            tensorflow::profiler::XSpace space;
            cupti_collector_->Export(&space, CuptiTracer::GetTimestamp());
            return true;
          });
  EXPECT_THAT(last_enable_status, IsOk());
  EXPECT_EQ(worker_err, cudaSuccess)
      << "Concurrent conditional graph update/launch failed during "
         "cuptiFinalize() with error "
      << static_cast<int>(worker_err);
}

// Reproduces the CUPTI AB-BA deadlock during PrepareForProfilerStart
// (cuptiSubscribe / cuptiSubscribe_v2) when another thread concurrently
// dispatches CUDA stream capture + graph launch on a peer CUcontext to satisfy
// an in-flight kernel on the first CUcontext: CUPTI's internal context
// initialization blocks on the first CUcontext while holding CUPTI's temporary
// process-wide CUPTI_API_ENTER condition-variable barrier across all
// CUcontexts, parking the peer thread before it can signal completion.
// Disabled by default because it deadlocks CUPTI; run manually with
// --test_arg=--gunit_also_run_disabled_tests (or
// --test_arg=--gtest_also_run_disabled_tests in OSS).
TEST_F(CuptiTracerTest,
       DISABLED_ConcurrentCrossContextStreamCaptureDuringSubscribeDeadlocks) {
  RunCrossContextSubscribeDeadlockTest(
      CrossContextWorkloadMode::kStreamCaptureAndGraphLaunch);
}

// Reproduces the same CUPTI cuptiSubscribe / cuptiSubscribe_v2 CUPTI_API_ENTER
// barrier deadlock when the worker thread only launches pre-instantiated CUDA
// graphs (cuCtxSetCurrent + cuGraphLaunch) with zero stream capture during
// steady-state execution (modeling
// --xla_enable_command_buffers_during_profiling=true).
// Disabled by default because it deadlocks CUPTI; run manually with
// --test_arg=--gunit_also_run_disabled_tests (or
// --test_arg=--gtest_also_run_disabled_tests in OSS).
TEST_F(CuptiTracerTest,
       DISABLED_ConcurrentCrossContextGraphLaunchDuringSubscribeDeadlocks) {
  RunCrossContextSubscribeDeadlockTest(
      CrossContextWorkloadMode::kPreinstantiatedGraphLaunchOnly);
}

TEST_F(CuptiTracerTest,
       V2GraphTraceSetsAndResetsMultiSubscriberGraphTraceAttr) {
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});

  CuptiTracerOptions options = KernelTraceOptions();
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  ExpectV2KernelCallback(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(
      *mock_,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 1);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_GRAPH_TRACE, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EnableProfiling(options);

  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(2));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(3));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  ExpectV2KernelCallback(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_GRAPH_TRACE, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(
      *mock_,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 0);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  DisableProfiling();

  EXPECT_FALSE(CuptiDisabled());
}

TEST_F(CuptiTracerTest,
       V2GraphTraceResetsAttrWhenDisableActivityFailsWithoutErrorManager) {
  auto raw_mock = std::make_unique<StrictMock<MockCupti>>();
  EXPECT_CALL(*raw_mock, Disabled()).WillRepeatedly(Return(false));
  TestableCuptiTracer raw_tracer(raw_mock.get());
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});

  CuptiTracerOptions options = KernelTraceOptions();
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);

  ::testing::InSequence in_sequence;
  EXPECT_CALL(*raw_mock, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*raw_mock, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  const int count = IsCudaNewEnoughForGraphTraceTest() ? 5 : 0;
  if (count > 0) {
    EXPECT_CALL(*raw_mock,
                EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
        .Times(count)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*raw_mock,
              EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(
      *raw_mock,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 1);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*raw_mock, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_GRAPH_TRACE, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  ASSERT_OK(raw_tracer.Enable(options, cupti_collector_.get()));

  EXPECT_CALL(*raw_mock, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(2));
  EXPECT_CALL(*raw_mock, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(3));
  if (count > 0) {
    EXPECT_CALL(*raw_mock,
                EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
        .Times(count)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*raw_mock,
              EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                             CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_ERROR_UNKNOWN));
  EXPECT_CALL(*raw_mock, GetResultString(CUPTI_ERROR_UNKNOWN, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  EXPECT_CALL(
      *raw_mock,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 0);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*raw_mock, Unsubscribe(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*raw_mock, CleanUp());
  raw_tracer.Disable();
}

class CuptiEnvironmentActivityErrorV2Test
    : public CuptiTracerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

TEST_P(CuptiEnvironmentActivityErrorV2Test, SkipsEnvironmentAndKeepsKernel) {
  EXPECT_FALSE(CuptiDisabled());

  const CUptiResult result = GetParam();
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  ExpectV2KernelCallback(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_ENVIRONMENT, _))
      .WillOnce(Return(result));
  EXPECT_CALL(*mock_, GetResultString(result, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(2));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(3));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  ExpectV2KernelCallback(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_ENVIRONMENT, _))
      .Times(0);
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options = KernelTraceOptions();
  options.activities_selected = {CUPTI_ACTIVITY_KIND_ENVIRONMENT,
                                 CUPTI_ACTIVITY_KIND_KERNEL};
  ASSERT_OK(cupti_tracer_->Enable(options, cupti_collector_.get()));
  DisableProfiling();

  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalEnvironmentErrorsV2,
                         CuptiEnvironmentActivityErrorV2Test,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE,
                                           CUPTI_ERROR_INVALID_KIND,
                                           CUPTI_ERROR_MIG_DEVICE_NOT_SUPPORTED,
                                           CUPTI_ERROR_UNKNOWN));

class CuptiEnvironmentActivityErrorV1Test
    : public CuptiTracerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

TEST_P(CuptiEnvironmentActivityErrorV1Test, SkipsEnvironmentAndKeepsKernel) {
  EXPECT_FALSE(CuptiDisabled());

  const CUptiResult result = GetParam();
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  const int resource_cb_count = IsCudaNewEnoughForGraphTraceTest() ? 5 : 0;
  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, Subscribe(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_,
              EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
      .Times(resource_cb_count)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, EnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                                     CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, SetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBuffer())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacks(_, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityEnable(CUPTI_ACTIVITY_KIND_ENVIRONMENT))
      .WillOnce(Return(result));
  EXPECT_CALL(*mock_, GetResultString(result, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  EXPECT_CALL(*mock_, ActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_RESOURCE, _))
      .Times(resource_cb_count)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, EnableCallback(0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                                     CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityDisable(CUPTI_ACTIVITY_KIND_ENVIRONMENT))
      .Times(0);
  EXPECT_CALL(*mock_, ActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED))
      .WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options = KernelTraceOptions();
  options.prefer_cupti_v2 = false;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_ENVIRONMENT,
                                 CUPTI_ACTIVITY_KIND_KERNEL};
  ASSERT_OK(cupti_tracer_->Enable(options, cupti_collector_.get()));
  DisableProfiling();

  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalEnvironmentErrorsV1,
                         CuptiEnvironmentActivityErrorV1Test,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE,
                                           CUPTI_ERROR_INVALID_KIND,
                                           CUPTI_ERROR_MIG_DEVICE_NOT_SUPPORTED,
                                           CUPTI_ERROR_UNKNOWN));

TEST_F(CuptiTracerTest,
       FatalKernelActivityErrorStillFailsAfterSkippedEnvironmentActivity) {
  EXPECT_FALSE(CuptiDisabled());

  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  ::testing::InSequence in_sequence;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .WillOnce(SetTimestampAndReturnSuccess(1));
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/1);
  ExpectV2KernelCallback(subscriber, /*enable=*/1);
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_ENVIRONMENT, _))
      .WillOnce(Return(CUPTI_ERROR_NOT_COMPATIBLE));
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_NOT_COMPATIBLE, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .WillOnce(Return(CUPTI_ERROR_INSUFFICIENT_PRIVILEGES));
  // CuptiErrorManager disables CUPTI and runs its undo stack in LIFO order
  // (callbacks then subscriber) before CheckActivityEnableResult maps the error
  // to PermissionDeniedError.
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_INSUFFICIENT_PRIVILEGES, _))
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  ExpectV2KernelCallback(subscriber, /*enable=*/0);
  ExpectV2ResourceCallbacks(subscriber, /*enable=*/0);
  EXPECT_CALL(*mock_, Unsubscribe(subscriber)).WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options = KernelTraceOptions();
  options.activities_selected = {CUPTI_ACTIVITY_KIND_ENVIRONMENT,
                                 CUPTI_ACTIVITY_KIND_KERNEL};
  EXPECT_THAT(cupti_tracer_->Enable(options, cupti_collector_.get()),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_TRUE(CuptiDisabled());
}
}  // namespace
}  // namespace test
}  // namespace profiler
}  // namespace xla
