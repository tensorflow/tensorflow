/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/profiler/plugin/plugin_tracer_impl.h"

#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/profiler/plugin/plugin_tracer.h"
#include "xla/backends/profiler/plugin/profiler_c_api.h"
#include "xla/backends/profiler/plugin/profiler_error.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/profiler_lock.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {
using tensorflow::ProfileOptions;
using tsl::profiler::ProfilerInterface;
using tsl::profiler::XPlaneBuilder;

class PluginTracerImpl : public ProfilerInterface {
 public:
  explicit PluginTracerImpl(const ProfileOptions& options)
      : options_(options) {}

  // Starts profiling.
  absl::Status Start() override {
    LOG(INFO) << "Starting Tracer";
    return absl::OkStatus();
  }

  // Stops profiling.
  absl::Status Stop() override {
    LOG(INFO) << "Stopping Tracer";
    return absl::OkStatus();
  }

  // Saves collected profile data into XSpace.
  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    LOG(INFO) << "Collecting data";
    tensorflow::profiler::XPlane* plane = space->add_planes();
    XPlaneBuilder builder(plane);
    builder.SetName("GpuBackendTracer");
    tensorflow::profiler::XStatMetadata* metadata =
        builder.GetOrCreateStatMetadata((int64_t)0);
    metadata->set_name("ProfileOptions");

    builder.AddStatValue(*metadata, options_.SerializeAsString());
    space->add_errors("plugin error");
    space->add_warnings("plugin warning");
    return absl::OkStatus();
  }

  // The data is a placeholder; Serialize does not read it.
  absl::StatusOr<tsl::profiler::ConsumeResult> Consume() override {
    return tsl::profiler::ConsumeResult{std::any(true)};
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    space->add_errors("plugin error");
    space->add_warnings("plugin warning");
    return absl::OkStatus();
  }

 private:
  ProfileOptions options_;
};

std::unique_ptr<ProfilerInterface> CreatePluginTracer(
    const ProfileOptions& options) {
  return std::make_unique<PluginTracerImpl>(options);
}

static auto register_test_tracer = [] {
  RegisterProfilerFactory(&CreatePluginTracer);
  return 0;
}();

static PLUGIN_Profiler_Api CreateProfilerApi() {
  PLUGIN_Profiler_Api api{};
  api.create = &PLUGIN_Profiler_Create;
  api.start = &PLUGIN_Profiler_Start;
  api.stop = &PLUGIN_Profiler_Stop;
  api.collect_data = &PLUGIN_Profiler_CollectData;
  api.consume = &PLUGIN_Profiler_Consume;
  api.consume_result_destroy = &PLUGIN_Profiler_ConsumeResult_Destroy;
  api.serialize = &PLUGIN_Profiler_Serialize;
  api.destroy = &PLUGIN_Profiler_Destroy;
  api.error_destroy = &PLUGIN_Profiler_Error_Destroy;
  api.error_message = &PLUGIN_Profiler_Error_Message;
  api.error_get_code = &PLUGIN_Profiler_Error_GetCode;
  api.struct_size = PLUGIN_Profiler_Api_STRUCT_SIZE;
  return api;
}

TEST(PluginTracerTest, TestPluginWithPluginTracer) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();

  // The options would be emmited by the tracer in the XPlane Stat which can be
  // checked to see if they are the same. This ensures that the tracer is
  // correctly passing the options to the PluginTracer implementations.
  ProfileOptions options;
  options.set_repository_path("TestRepositoryPath");
  options.set_device_tracer_level(2);

  PluginTracer tracer(&api, options);

  tensorflow::profiler::XSpace xspace;
  xspace.add_errors("host error");
  xspace.add_warnings("host warning");
  EXPECT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tracer.Stop().ok());

  EXPECT_TRUE(tracer.CollectData(&xspace).ok());

  int num_expected_planes = 1;

  ASSERT_THAT(xspace.planes(), testing::SizeIs(num_expected_planes));

  const tensorflow::profiler::XPlane* plane =
      tsl::profiler::FindPlaneWithName(xspace, "GpuBackendTracer");
  ASSERT_NE(plane, nullptr);
  ASSERT_THAT(plane->stats(), testing::SizeIs(1));

  tsl::profiler::XPlaneVisitor visitor(plane);
  std::optional<tsl::profiler::XStatVisitor> stat =
      visitor.GetStat(0, *visitor.GetStatMetadata(0));

  ASSERT_TRUE(stat.has_value());
  EXPECT_EQ(stat->Name(), "ProfileOptions");
  EXPECT_EQ(stat->StrOrRefValue(), options.SerializeAsString());

  EXPECT_THAT(xspace.errors(),
              testing::ElementsAre("host error", "plugin error"));
  EXPECT_THAT(xspace.warnings(),
              testing::ElementsAre("host warning", "plugin warning"));
}

TEST(PluginTracerTest, SerializeKeepsPluginErrorsAndWarnings) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());
  ASSERT_OK(tracer.Start());

  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult result, tracer.Consume());
  tensorflow::profiler::XSpace xspace;
  xspace.add_errors("host error");
  xspace.add_warnings("host warning");
  ASSERT_OK(tracer.Serialize(std::move(result.data), &xspace));
  ASSERT_OK(tracer.Stop());

  EXPECT_THAT(xspace.errors(),
              testing::ElementsAre("host error", "plugin error"));
  EXPECT_THAT(xspace.warnings(),
              testing::ElementsAre("host warning", "plugin warning"));
}

TEST(PluginTracerTest, StartHoldsProfilerLockUntilStop) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());

  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Stop().ok());
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

TEST(PluginTracerTest, DestroyReleasesProfilerLock) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  {
    PluginTracer tracer(&api, ProfileOptions());
    ASSERT_TRUE(tracer.Start().ok());
    EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  }
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

TEST(PluginTracerTest, StartWorksWhileAnotherSessionHoldsTheLock) {
  absl::StatusOr<tsl::profiler::ProfilerLock> lock =
      tsl::profiler::ProfilerLock::Acquire();
  ASSERT_TRUE(lock.ok());
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());

  ASSERT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Stop().ok());
  // Stop must not release a lock the tracer does not own.
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());

  // A profiler cannot be restarted (ProfilerController), so use a new one.
  lock->ReleaseIfActive();
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
  PluginTracer second_tracer(&api, ProfileOptions());
  ASSERT_TRUE(second_tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(second_tracer.Stop().ok());
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

}  // namespace profiler
}  // namespace xla
