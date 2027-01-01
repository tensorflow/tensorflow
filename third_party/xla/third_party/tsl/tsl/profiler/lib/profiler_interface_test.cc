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
#include "tsl/profiler/lib/profiler_interface.h"

#include <any>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/tsl/platform/test.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {
namespace {

struct TestStreamingProfiler : public ProfilerInterface {
  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override { return absl::OkStatus(); }

  absl::StatusOr<ConsumeResult> Consume() override {
    ++consume_calls;
    if (!consume_status.ok()) {
      return consume_status;
    }
    if (chunk.empty()) {
      return ConsumeResult{};
    }
    return ConsumeResult{std::exchange(chunk, ""), 0};
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    ++serialize_calls;
    auto* plane_name = std::any_cast<std::string>(&data);
    if (plane_name == nullptr) {
      return absl::InvalidArgumentError("Unexpected empty chunk");
    }
    space->add_planes()->set_name(std::move(*plane_name));
    return absl::OkStatus();
  }

  std::string chunk;
  absl::Status consume_status = absl::OkStatus();
  int consume_calls = 0;
  int serialize_calls = 0;
};

TEST(ProfilerInterfaceTest, DefaultCollectDataDelegatesToConsumeAndSerialize) {
  TestStreamingProfiler profiler;
  profiler.chunk = "streamed";
  tensorflow::profiler::XSpace space;
  ASSERT_OK(profiler.CollectData(&space));
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "streamed");

  // Second call sees an empty Consume() and leaves space unchanged.
  ASSERT_OK(profiler.CollectData(&space));
  EXPECT_EQ(space.planes_size(), 1);
}

TEST(ProfilerInterfaceTest, DefaultCollectDataPropagatesConsumeError) {
  TestStreamingProfiler profiler;
  profiler.consume_status = absl::InternalError("consume failed");
  tensorflow::profiler::XSpace space;
  absl::Status status = profiler.CollectData(&space);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_EQ(profiler.consume_calls, 1);
  EXPECT_EQ(profiler.serialize_calls, 0);
}

TEST(ProfilerInterfaceTest, DefaultCollectDataRejectsNullSpaceBeforeConsume) {
  TestStreamingProfiler profiler;
  profiler.chunk = "streamed";
  absl::Status status = profiler.CollectData(nullptr);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(profiler.consume_calls, 0);
  EXPECT_EQ(profiler.serialize_calls, 0);
}

struct TestReadAtStopProfiler : public ReadAtStop<ProfilerInterface> {
  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override {
    MarkReady();
    return absl::OkStatus();
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    space->add_planes()->set_name("stopped");
    return absl::OkStatus();
  }
};

TEST(ProfilerInterfaceTest, ReadAtStopEmitsDataOnceAfterStop) {
  TestReadAtStopProfiler profiler;
  tensorflow::profiler::XSpace space;
  ASSERT_OK(profiler.CollectData(&space));
  EXPECT_EQ(space.planes_size(), 0);

  ASSERT_OK(profiler.Stop());
  ASSERT_OK(profiler.CollectData(&space));
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "stopped");

  ASSERT_OK(profiler.CollectData(&space));
  EXPECT_EQ(space.planes_size(), 1);
}

TEST(ProfilerInterfaceTest, ReadAtStopNullCollectDataPreservesReadyState) {
  TestReadAtStopProfiler profiler;
  ASSERT_OK(profiler.Stop());
  absl::Status status = profiler.CollectData(nullptr);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);

  tensorflow::profiler::XSpace space;
  ASSERT_OK(profiler.CollectData(&space));
  ASSERT_EQ(space.planes_size(), 1);
  EXPECT_EQ(space.planes(0).name(), "stopped");
}
}  // namespace
}  // namespace profiler
}  // namespace tsl
