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
#include "tsl/profiler/lib/profiler_controller.h"

#include <any>
#include <memory>

#include "absl/status/status.h"
#include "xla/tsl/platform/test.h"
#include "tsl/profiler/lib/fake_streaming_profiler.h"
#include "tsl/profiler/lib/profiler_interface.h"

namespace tsl {
namespace profiler {
namespace {

TEST(ProfilerControllerTest, ForwardsProfilerName) {
  ProfilerController controller(std::make_unique<FakeStreamingProfiler>(
      FakeStreamingProfiler::Options{.name = "host"}));
  EXPECT_EQ(controller.name(), "host");
}

TEST(ProfilerControllerTest, ConsumeSucceedsAfterFailedStop) {
  ProfilerController controller(
      std::make_unique<FakeStreamingProfiler>(FakeStreamingProfiler::Options{
          .on_stop = []() { return absl::InternalError("stop failed"); },
          .on_consume = []() { return ConsumeResult{.data = 7}; },
      }));

  ASSERT_OK(controller.Start());
  EXPECT_EQ(controller.Stop().code(), absl::StatusCode::kInternal);
  ASSERT_OK_AND_ASSIGN(ConsumeResult result, controller.Consume());
  ASSERT_TRUE(result.data.has_value());
  EXPECT_EQ(std::any_cast<int>(result.data), 7);
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
