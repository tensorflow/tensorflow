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

// End-to-end tests for ProfileOptions.advanced_configuration in the ROCm
// GpuTracer. They need a ROCm GPU.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "rocm/include/hip/hip_runtime.h"
#include "xla/debug_options_flags.h"
#include "xla/stream_executor/rocm/rocm_status.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {

// Defined in device_tracer_rocm.cc.
std::unique_ptr<tsl::profiler::ProfilerInterface> CreateGpuTracer(
    const tensorflow::ProfileOptions& options);

namespace {

using ::tensorflow::ProfileOptions;
using ::tensorflow::profiler::XSpace;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

constexpr char kMisspelledKey[] = "gpu_max_callbac_api_events";
constexpr char kDropWarning[] = "GPU events dropped";

// These tests check only what is complete when Stop() returns: option errors,
// and the drop warning, which counts HIP API records that the SDK writes on the
// calling thread and Stop() flushes. GPU rows come later, from the SDK's own
// threads, so the tests don't count them; rocm_collector_test checks counts.
auto DropWarningWithLimit(int64_t limit) {
  return AllOf(HasSubstr(kDropWarning),
               HasSubstr(absl::StrCat("limit of ", limit, ",")));
}

// The version and device tracer level of ProfilerSession::DefaultOptions(), as
// a real session passes them. CreateGpuTracer() reads neither; ProfilerSession
// is what replaces version-0 options, dropping advanced_configuration.
ProfileOptions MakeGpuOptions() {
  ProfileOptions options;
  options.set_version(1);
  options.set_device_tracer_level(1);
  options.set_device_type(ProfileOptions::GPU);
  return options;
}

ProfileOptions::AdvancedConfigValue& Config(ProfileOptions& options,
                                            const std::string& key) {
  return (*options.mutable_advanced_configuration())[key];
}

// Issues 2 * `iterations` hipMemcpy calls.
absl::Status RunSomeHipWork(int iterations) {
  using ::stream_executor::gpu::ToStatus;
  constexpr size_t kNumFloats = 1024;
  constexpr size_t kSize = kNumFloats * sizeof(float);
  std::vector<float> host_data(kNumFloats, 1.0f);
  void* device_data = nullptr;
  ABSL_RETURN_IF_ERROR(ToStatus(hipMalloc(&device_data, kSize), "hipMalloc"));
  for (int i = 0; i < iterations; ++i) {
    ABSL_RETURN_IF_ERROR(ToStatus(
        hipMemcpy(device_data, host_data.data(), kSize, hipMemcpyHostToDevice),
        "hipMemcpy"));
    ABSL_RETURN_IF_ERROR(ToStatus(
        hipMemcpy(host_data.data(), device_data, kSize, hipMemcpyDeviceToHost),
        "hipMemcpy"));
  }
  ABSL_RETURN_IF_ERROR(ToStatus(hipDeviceSynchronize(), "hipDeviceSynchronize"));
  return ToStatus(hipFree(device_data), "hipFree");
}

// Runs a traced workload. The tracer is stopped even if the HIP work fails, so
// the RocmTracer singleton stays usable by later tests.
absl::StatusOr<XSpace> TraceHipWorkload(const ProfileOptions& options,
                                        int iterations) {
  std::unique_ptr<tsl::profiler::ProfilerInterface> tracer =
      CreateGpuTracer(options);
  if (tracer == nullptr) {
    return absl::UnavailableError("CreateGpuTracer() returned null");
  }
  ABSL_RETURN_IF_ERROR(tracer->Start());
  absl::Status work = RunSomeHipWork(iterations);
  ABSL_RETURN_IF_ERROR(tracer->Stop());
  ABSL_RETURN_IF_ERROR(work);
  XSpace space;
  ABSL_RETURN_IF_ERROR(tracer->CollectData(&space));
  return space;
}

TEST(DeviceTracerRocmTest, BadKeyStillProducesATraceAndReportsIt) {
  ProfileOptions options = MakeGpuOptions();
  Config(options, kMisspelledKey).set_int64_value(5000);
  // The drop warning shows the GPU trace ran and the valid key still applied.
  Config(options, "gpu_max_callback_api_events").set_int64_value(1);
  ASSERT_OK_AND_ASSIGN(XSpace space,
                       TraceHipWorkload(options, /*iterations=*/4));

  EXPECT_THAT(space.errors(), Contains(HasSubstr(kMisspelledKey)));
  EXPECT_THAT(space.warnings(), Contains(DropWarningWithLimit(1)));
}

TEST(DeviceTracerRocmTest, RaiseErrorOnStartFailureMakesABadKeyFatal) {
  ProfileOptions options = MakeGpuOptions();
  options.set_raise_error_on_start_failure(true);
  Config(options, kMisspelledKey).set_int64_value(5000);
  std::unique_ptr<tsl::profiler::ProfilerInterface> tracer =
      CreateGpuTracer(options);
  ASSERT_NE(tracer, nullptr);

  EXPECT_THAT(tracer->Start(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr(kMisspelledKey)));
  // If Start() wrongly succeeds, Stop() frees the singleton for the next test.
  EXPECT_OK(tracer->Stop());
}

TEST(DeviceTracerRocmTest, RaiseErrorOnStartFailureAllowsAKeyWarning) {
  ProfileOptions options = MakeGpuOptions();
  options.set_raise_error_on_start_failure(true);
  // A CUDA-only key: ROCm warns about it rather than failing.
  Config(options, "gpu_enable_nvtx_tracking").set_bool_value(true);
  std::unique_ptr<tsl::profiler::ProfilerInterface> tracer =
      CreateGpuTracer(options);
  ASSERT_NE(tracer, nullptr);

  EXPECT_OK(tracer->Start());
  EXPECT_OK(tracer->Stop());
  XSpace space;
  EXPECT_OK(tracer->CollectData(&space));
  EXPECT_THAT(space.warnings(),
              Contains(HasSubstr("gpu_enable_nvtx_tracking")));
}

TEST(DeviceTracerRocmTest, CallbackLimitKeyIsApplied) {
  constexpr int64_t kCallbackLimit = 3;
  constexpr int kIterations = 20;

  ProfileOptions limited_options = MakeGpuOptions();
  Config(limited_options, "gpu_max_callback_api_events")
      .set_int64_value(kCallbackLimit);
  ASSERT_OK_AND_ASSIGN(XSpace limited_space,
                       TraceHipWorkload(limited_options, kIterations));
  ASSERT_OK_AND_ASSIGN(XSpace unlimited_space,
                       TraceHipWorkload(MakeGpuOptions(), kIterations));

  EXPECT_THAT(limited_space.errors(), IsEmpty());
  EXPECT_THAT(limited_space.warnings(),
              Contains(DropWarningWithLimit(kCallbackLimit)));
  EXPECT_THAT(unlimited_space.warnings(),
              Not(Contains(HasSubstr(kDropWarning))));
}

// The flag still sets the callback limit when no key does, and a key
// overrides it.
TEST(DeviceTracerRocmTest, CallbackLimitKeyOverridesFlag) {
  constexpr int64_t kFlagLimit = 3;
  constexpr int64_t kKeyLimit = 4 * 1024 * 1024;
  constexpr int kIterations = 20;
  const int64_t saved_max_events =
      GetDebugOptionsFromFlags().xla_gpu_rocm_max_trace_events();
  std::vector<tsl::Flag> flags;
  AppendDebugOptionsFlags(&flags);
  auto set_max_events = [&](int64_t value) {
    std::vector<std::string> args = {
        absl::StrCat("--xla_gpu_rocm_max_trace_events=", value)};
    EXPECT_TRUE(tsl::Flags::Parse(args, flags));
    EXPECT_TRUE(args.empty());
  };
  absl::Cleanup restore_flag = [&] { set_max_events(saved_max_events); };
  set_max_events(kFlagLimit);

  ASSERT_OK_AND_ASSIGN(XSpace flag_space,
                       TraceHipWorkload(MakeGpuOptions(), kIterations));
  ProfileOptions key_options = MakeGpuOptions();
  Config(key_options, "gpu_max_callback_api_events").set_int64_value(kKeyLimit);
  ASSERT_OK_AND_ASSIGN(XSpace key_space,
                       TraceHipWorkload(key_options, kIterations));

  EXPECT_THAT(key_space.errors(), IsEmpty());
  EXPECT_THAT(flag_space.warnings(),
              Contains(DropWarningWithLimit(kFlagLimit)));
  EXPECT_THAT(key_space.warnings(), Not(Contains(HasSubstr(kDropWarning))));
}

}  // namespace
}  // namespace profiler
}  // namespace xla
