/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/backends/profiler/gpu/cupti_error_manager.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_activity.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_callbacks.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_driver_cbid.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_result.h"
#include "xla/backends/profiler/gpu/cuda_test.h"
#include "xla/backends/profiler/gpu/cupti_collector.h"
#include "xla/backends/profiler/gpu/cupti_interface.h"
#include "xla/backends/profiler/gpu/cupti_tracer.h"
#include "xla/backends/profiler/gpu/cupti_wrapper.h"
#include "xla/backends/profiler/gpu/mock_cupti.h"
#include "xla/tsl/profiler/utils/time_utils.h"

namespace xla {
namespace profiler {
namespace test {

using xla::profiler::CuptiInterface;
using xla::profiler::CuptiTracer;
using xla::profiler::CuptiTracerCollectorOptions;
using xla::profiler::CuptiTracerOptions;
using xla::profiler::CuptiWrapper;

using ::testing::_;
using ::testing::DoAll;
using ::testing::Invoke;
using ::testing::Return;
using ::testing::Sequence;
using ::testing::SetArgPointee;
using ::testing::StrictMock;

auto SetTimestampAndReturnSuccess(uint64_t timestamp) {
  return DoAll(SetArgPointee<1>(timestamp), Return(CUPTI_SUCCESS));
}

// Needed to create different cupti tracer for each test cases.
class TestableCuptiTracer : public CuptiTracer {
 public:
  explicit TestableCuptiTracer(CuptiInterface* cupti_interface)
      : CuptiTracer(cupti_interface) {}
};

// CuptiErrorManagerTest verifies that an application is not killed due to an
// unexpected error in the underlying GPU hardware during tracing.
// MockCupti is used to simulate a CUPTI call failure.
class CuptiErrorManagerTest : public ::testing::Test {
 protected:
  CuptiErrorManagerTest() = default;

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

  void EnableProfiling(const CuptiTracerOptions& option) {
    cupti_tracer_->Enable(option, cupti_collector_.get()).IgnoreError();
  }

  void DisableProfiling() { cupti_tracer_->Disable(); }

  bool CuptiDisabled() const { return cupti_error_manager_->Disabled(); }

  void RunGpuApp() {
    MemCopyH2D();
    PrintfKernel(/*iters=*/10);
    Synchronize();
    MemCopyD2H();
  }

  // Pointer to MockCupti passed to CuptiBase constructor.
  // Used to inject failures to be handled by CuptiErrorManager.
  // Wrapped in StrictMock so unexpected calls cause a test failure.
  StrictMock<MockCupti>* mock_;

  // CuptiTracer instance that uses MockCupti instead of CuptiWrapper.
  std::unique_ptr<TestableCuptiTracer> cupti_tracer_ = nullptr;

  std::unique_ptr<CuptiInterface> cupti_error_manager_;

  // CuptiWrapper instance to which mock_ calls are delegated.
  std::unique_ptr<CuptiWrapper> cupti_wrapper_;

  std::unique_ptr<xla::profiler::CuptiTraceCollector> cupti_collector_;
};

class CuptiV2ActivityConfigurationErrorTest
    : public CuptiErrorManagerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

class CuptiV2ActivitySetAttributeErrorTest
    : public CuptiErrorManagerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

class CuptiV2ActivityRecordErrorTest
    : public CuptiErrorManagerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

class CuptiSubscribeConflictErrorTest
    : public CuptiErrorManagerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

class CuptiEnvironmentActivityErrorTest
    : public CuptiErrorManagerTest,
      public ::testing::WithParamInterface<CUptiResult> {};

// Verifies that failed EnableProfiling() does not kill an application.
TEST_F(CuptiErrorManagerTest, GpuTraceActivityEnableTest) {
  // Enforces the order of execution below.
  Sequence s1;
  // CuptiBase::EnableProfiling()
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .InSequence(s1)
      .WillOnce([](CUpti_SubscriberHandle* subscriber,
                   CUpti_CallbackFunc /*callback*/, void* /*userdata*/) {
        *subscriber = reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, GetTimestampV2(_, _))
      .InSequence(s1)
      .WillOnce(SetTimestampAndReturnSuccess(1));
  const int cb_enable_times = IsCudaNewEnoughForGraphTraceTest() ? 6 : 1;
  EXPECT_CALL(*mock_, EnableCallback(1, _, _, _))
      .Times(cb_enable_times)
      .InSequence(s1)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(_))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(_, _, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityEnableV2(_, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_ERROR_UNKNOWN));  // injected error
  // CuptiErrorManager::ResultString()
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_UNKNOWN, _))
      .InSequence(s1)
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  // CuptiErrorManager::UndoAndDisable()
  EXPECT_CALL(*mock_, EnableCallback(0, _, _, _))
      .Times(cb_enable_times)
      .InSequence(s1)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(_))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));

  EXPECT_FALSE(CuptiDisabled());
  CuptiTracerOptions options;
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_KERNEL);
  options.cbids_selected.push_back(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
  EnableProfiling(options);  // CUPTI call fails due to injected error
  EXPECT_TRUE(CuptiDisabled());
  // Rollback already unsubscribed the handle and disabled CUPTI. Verify that a
  // later profiling request makes no additional CUPTI calls, including a second
  // unsubscribe.
  EnableProfiling(options);

  RunGpuApp();  // Application code runs normally

  EXPECT_TRUE(CuptiDisabled());
  DisableProfiling();  // CUPTI calls are ignored
  EXPECT_TRUE(CuptiDisabled());
}

// Verifies that failed EnableProfiling() does not kill an application.
TEST_F(CuptiErrorManagerTest, GpuTraceAutoEnableTest) {
  EXPECT_FALSE(CuptiDisabled());
  // Enforces the order of execution below.
  Sequence s1;
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .InSequence(s1)
      .WillOnce([](CUpti_SubscriberHandle* subscriber,
                   CUpti_CallbackFunc /*callback*/, void* /*userdata*/) {
        *subscriber = reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, GetTimestampV2(_, _))
      .InSequence(s1)
      .WillOnce(SetTimestampAndReturnSuccess(1));
  const int cb_enable_times = IsCudaNewEnoughForGraphTraceTest() ? 5 : 0;
  if (cb_enable_times > 0) {
    EXPECT_CALL(*mock_, EnableCallback(1, _, _, _))
        .Times(cb_enable_times)
        .InSequence(s1)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_, EnableDomain(1, _, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(_))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(_, _, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityEnableV2(_, CUPTI_ACTIVITY_KIND_MEMCPY, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityEnableV2(_, CUPTI_ACTIVITY_KIND_MEMCPY2, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_ERROR_UNKNOWN));  // injected error
  // CuptiErrorManager::ResultString()
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_UNKNOWN, _))
      .InSequence(s1)
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  // CuptiErrorManager::UndoAndDisable()
  EXPECT_CALL(*mock_, ActivityDisableV2(_, CUPTI_ACTIVITY_KIND_MEMCPY, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, EnableDomain(0, _, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  if (cb_enable_times > 0) {
    EXPECT_CALL(*mock_, EnableCallback(0, _, _, _))
        .Times(cb_enable_times)
        .InSequence(s1)
        .WillRepeatedly(Return(CUPTI_SUCCESS));
  }
  EXPECT_CALL(*mock_, Unsubscribe(_))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));

  EXPECT_FALSE(CuptiDisabled());
  CuptiTracerOptions options;
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_MEMCPY);
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_MEMCPY2);
  options.activities_selected.push_back(CUPTI_ACTIVITY_KIND_KERNEL);
  // options.cbids_selected.push_back(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
  EnableProfiling(options);  // CUPTI call fails due to injected error
  EXPECT_TRUE(CuptiDisabled());

  RunGpuApp();  // Application code runs normally

  EXPECT_TRUE(CuptiDisabled());
  DisableProfiling();  // CUPTI calls are ignored
  EXPECT_TRUE(CuptiDisabled());
}

TEST_P(CuptiV2ActivityConfigurationErrorTest, DoesNotDisableCupti) {
  const CUptiResult result = GetParam();
  auto* const v2_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(v2_subscriber))
      .WillOnce(Return(result));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2()).WillOnce(Return(result));

  EXPECT_EQ(cupti_error_manager_->ActivityUseSystemThreadIdV2(v2_subscriber),
            result);
  EXPECT_EQ(cupti_error_manager_->ActivityUsePerThreadBufferV2(), result);
  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalErrors, CuptiV2ActivityConfigurationErrorTest,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE));

TEST_P(CuptiV2ActivitySetAttributeErrorTest, DoesNotDisableCupti) {
  const CUptiResult result = GetParam();
  uint8_t attr_value = 1;
  size_t attr_size = sizeof(attr_value);
  EXPECT_CALL(*mock_,
              ActivitySetAttributeV2(
                  nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace,
                  &attr_size, &attr_value))
      .WillOnce(Return(result));

  EXPECT_EQ(cupti_error_manager_->ActivitySetAttributeV2(
                nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace,
                &attr_size, &attr_value),
            result);
  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(
    NonfatalErrors, CuptiV2ActivitySetAttributeErrorTest,
    ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED, CUPTI_ERROR_NOT_COMPATIBLE,
                      CUPTI_ERROR_INVALID_OPERATION,
                      CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED));

TEST_F(CuptiErrorManagerTest,
       GraphTraceAttributeIsResetOnSubsequentEnableError) {
  Sequence s1;
  auto* const subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, SubscribeV2(_, _, _))
      .InSequence(s1)
      .WillOnce(DoAll(SetArgPointee<0>(subscriber), Return(CUPTI_SUCCESS)));
  EXPECT_CALL(*mock_, GetTimestampV2(subscriber, _))
      .InSequence(s1)
      .WillOnce(SetTimestampAndReturnSuccess(1));
  const int cb_enable_times = IsCudaNewEnoughForGraphTraceTest() ? 6 : 1;
  EXPECT_CALL(*mock_, EnableCallback(1, subscriber, _, _))
      .Times(cb_enable_times)
      .InSequence(s1)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUseSystemThreadIdV2(subscriber))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, ActivityUsePerThreadBufferV2())
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(
      *mock_,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .InSequence(s1)
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 1);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, ActivityRegisterCallbacksV2(subscriber, _, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_,
              ActivityEnableV2(subscriber, CUPTI_ACTIVITY_KIND_GRAPH_TRACE, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_ERROR_UNKNOWN));
  EXPECT_CALL(*mock_, GetResultString(CUPTI_ERROR_UNKNOWN, _))
      .InSequence(s1)
      .WillOnce(Invoke(cupti_wrapper_.get(), &CuptiWrapper::GetResultString));
  // Undo stack pops in LIFO order: first disable already-enabled activities,
  // then reset the global multi-subscriber graph trace attribute to 0 while
  // no activity kinds remain enabled.
  EXPECT_CALL(*mock_,
              ActivityDisableV2(subscriber, CUPTI_ACTIVITY_KIND_KERNEL, _))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));
  EXPECT_CALL(
      *mock_,
      ActivitySetAttributeV2(
          nullptr, kCuptiActivityAttrEnableMultiSubscriberGraphTrace, _, _))
      .InSequence(s1)
      .WillOnce([](CUpti_SubscriberHandle /*subscriber*/,
                   CUpti_ActivityAttribute /*attr*/, size_t* value_size,
                   void* value) {
        EXPECT_EQ(*value_size, sizeof(uint8_t));
        EXPECT_EQ(*static_cast<const uint8_t*>(value), 0);
        return CUPTI_SUCCESS;
      });
  EXPECT_CALL(*mock_, EnableCallback(0, subscriber, _, _))
      .Times(cb_enable_times)
      .InSequence(s1)
      .WillRepeatedly(Return(CUPTI_SUCCESS));
  EXPECT_CALL(*mock_, Unsubscribe(subscriber))
      .InSequence(s1)
      .WillOnce(Return(CUPTI_SUCCESS));

  CuptiTracerOptions options;
  options.activities_selected = {CUPTI_ACTIVITY_KIND_KERNEL,
                                 CUPTI_ACTIVITY_KIND_GRAPH_TRACE};
  options.cbids_selected = {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel};
  EnableProfiling(options);
  EXPECT_TRUE(CuptiDisabled());
}

TEST_P(CuptiV2ActivityRecordErrorTest, DoesNotDisableCuptiOrUseV1Parser) {
  const CUptiResult result = GetParam();
  uint8_t buffer[1] = {};
  CUpti_Activity* record = nullptr;
  EXPECT_CALL(*mock_, ActivityGetNextRecord(_, _, _)).Times(0);
  EXPECT_CALL(*mock_, ActivityGetNextRecordV2(_, buffer, sizeof(buffer), _))
      .WillOnce(Return(result));
  EXPECT_EQ(cupti_error_manager_->ActivityGetNextRecordV2(
                /*subscriber=*/nullptr, buffer, sizeof(buffer), &record),
            result);
  EXPECT_EQ(record, nullptr);
  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalErrors, CuptiV2ActivityRecordErrorTest,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_UNKNOWN));

TEST_P(CuptiSubscribeConflictErrorTest, DoesNotDisableCupti) {
  const CUptiResult result = GetParam();
  CUpti_SubscriberHandle subscriber = nullptr;
  EXPECT_CALL(*mock_, Subscribe(&subscriber, _, _)).WillOnce(Return(result));

  EXPECT_EQ(cupti_error_manager_->Subscribe(&subscriber, nullptr, nullptr),
            result);
  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(
    NonfatalSubscribeErrors, CuptiSubscribeConflictErrorTest,
    ::testing::Values(CUPTI_ERROR_MAX_LIMIT_REACHED,
                      CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED));

TEST_P(CuptiEnvironmentActivityErrorTest, DoesNotDisableCupti) {
  const CUptiResult result = GetParam();
  auto* const v2_subscriber =
      reinterpret_cast<CUpti_SubscriberHandle>(uintptr_t{1});
  EXPECT_CALL(*mock_, ActivityEnable(CUPTI_ACTIVITY_KIND_ENVIRONMENT))
      .WillOnce(Return(result));
  EXPECT_CALL(
      *mock_,
      ActivityEnableV2(v2_subscriber, CUPTI_ACTIVITY_KIND_ENVIRONMENT, nullptr))
      .WillOnce(Return(result));

  EXPECT_EQ(
      cupti_error_manager_->ActivityEnable(CUPTI_ACTIVITY_KIND_ENVIRONMENT),
      result);
  EXPECT_EQ(cupti_error_manager_->ActivityEnableV2(
                v2_subscriber, CUPTI_ACTIVITY_KIND_ENVIRONMENT, nullptr),
            result);
  EXPECT_FALSE(CuptiDisabled());
}

INSTANTIATE_TEST_SUITE_P(NonfatalEnvironmentActivityErrors,
                         CuptiEnvironmentActivityErrorTest,
                         ::testing::Values(CUPTI_ERROR_NOT_SUPPORTED,
                                           CUPTI_ERROR_NOT_COMPATIBLE,
                                           CUPTI_ERROR_INVALID_KIND,
                                           CUPTI_ERROR_MIG_DEVICE_NOT_SUPPORTED,
                                           CUPTI_ERROR_UNKNOWN));

}  // namespace test
}  // namespace profiler
}  // namespace xla
