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

#include "tensorflow/lite/delegates/gpu/cl/api_internal.h"

#ifdef CL_DELEGATE_NO_GL
#define EGL_NO_PROTOTYPES
#endif

#include <EGL/egl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "tensorflow/lite/delegates/gpu/api.h"
#include "tensorflow/lite/delegates/gpu/cl/api.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_context.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_device.h"
#include "tensorflow/lite/delegates/gpu/cl/environment.h"
#include "tensorflow/lite/delegates/gpu/cl/opencl_wrapper.h"
#include "tensorflow/lite/delegates/gpu/common/data_type.h"
#include "tensorflow/lite/delegates/gpu/common/model.h"
#include "tensorflow/lite/delegates/gpu/common/operations.h"
#include "tensorflow/lite/delegates/gpu/common/shape.h"
#include "tensorflow/lite/delegates/gpu/spi.h"

namespace tflite {
namespace gpu {
namespace cl {
namespace {

testing::AssertionResult IsOkStatus(const absl::Status& status) {
  if (status.ok()) {
    return testing::AssertionSuccess();
  }
  return testing::AssertionFailure() << status;
}

EGLDisplay FakeEglDisplay() {
  return reinterpret_cast<EGLDisplay>(std::uintptr_t{1});
}

EGLContext FakeEglContext() {
  return reinterpret_cast<EGLContext>(std::uintptr_t{2});
}

InferenceOptions DefaultInferenceOptions() {
  InferenceOptions options;
  options.priority1 = InferencePriority::MAX_PRECISION;
  options.usage = InferenceUsage::FAST_SINGLE_ANSWER;
  return options;
}

ObjectDef MakeObjectDef(ObjectType type, bool user_provided) {
  ObjectDef def;
  def.data_type = DataType::FLOAT32;
  def.data_layout = DataLayout::BHWC;
  def.object_type = type;
  def.user_provided = user_provided;
  return def;
}

absl::Status MakeReluGraph(GraphFloat32* graph) {
  Value* input = graph->NewValue();
  input->tensor.shape = BHWC(1, 1, 1, 4);
  input->tensor.type = DataType::FLOAT32;
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::RELU);
  node->operation.attributes = ReLUAttributes{};
  if (absl::Status s = graph->AddConsumer(node->id, input->id); !s.ok()) {
    return s;
  }
  Value* output = graph->NewValue();
  output->tensor.shape = BHWC(1, 1, 1, 4);
  output->tensor.type = DataType::FLOAT32;
  return graph->SetProducer(node->id, output->id);
}

struct HookState {
  bool report_gl_sharing_prop = false;
  bool report_gl_to_cl_fast_sync = false;
  bool report_cl_to_gl_fast_sync = false;
  bool is_gl_sharing_supported = false;
  bool is_gl_buffer_copier_supported = false;

  int query_properties_calls = 0;
  int create_session_calls = 0;
  EGLDisplay last_session_display = EGL_NO_DISPLAY;
  int live_sessions = 0;
  int create_buffer_holder_calls = 0;
  int make_gl_buffer_copier_calls = 0;
  int copier_convert_calls = 0;
  bool saw_null_arg = false;
  std::vector<std::string> events;
};

class FakeTensorObjectConverter : public TensorObjectConverter {
 public:
  explicit FakeTensorObjectConverter(HookState* state) : state_(state) {}

  absl::Status Convert(const TensorObject& /*input*/,
                       const TensorObject& /*output*/) final {
    ++state_->copier_convert_calls;
    return absl::OkStatus();
  }

 private:
  HookState* state_;
};

class FakeGlBufferHolder : public TensorTie {
 public:
  FakeGlBufferHolder(const TensorTieDef& def, HookState* state,
                     std::unique_ptr<TensorTie> inner_tie)
      : TensorTie(def), state_(state), inner_tie_(std::move(inner_tie)) {}

  ~FakeGlBufferHolder() override {
    state_->events.push_back("holder_destroyed");
  }

  absl::Status SetExternalObject(TensorObject obj) final {
    external_obj_ = obj;
    return absl::OkStatus();
  }

  TensorObject GetExternalObject() final { return external_obj_; }

  absl::Status CopyFromExternalObject() final {
    state_->events.push_back("copy_from");
    return absl::OkStatus();
  }

  absl::Status CopyToExternalObject() final {
    state_->events.push_back("copy_to");
    return absl::OkStatus();
  }

 private:
  HookState* state_;
  std::unique_ptr<TensorTie> inner_tie_;
  TensorObject external_obj_;
};

class FakeGlInteropSession : public internal::GlInteropSession {
 public:
  explicit FakeGlInteropSession(HookState* state) : state_(state) {
    ++state_->live_sessions;
  }

  ~FakeGlInteropSession() override {
    --state_->live_sessions;
    state_->events.push_back("session_destroyed");
  }

  absl::Status Start() final {
    state_->events.push_back("start");
    return absl::OkStatus();
  }

  absl::Status Finish() final {
    state_->events.push_back("finish");
    return absl::OkStatus();
  }

  std::unique_ptr<TensorTie> CreateBufferHolder(
      const TensorTieDef& def, std::unique_ptr<TensorTie> inner_cl_tie) final {
    if (inner_cl_tie == nullptr) {
      state_->saw_null_arg = true;
    }
    ++state_->create_buffer_holder_calls;
    return std::make_unique<FakeGlBufferHolder>(def, state_,
                                                std::move(inner_cl_tie));
  }

 private:
  HookState* state_;
};

class FakeGlInteropHooks : public internal::GlInteropHooks {
 public:
  explicit FakeGlInteropHooks(HookState* state) : state_(state) {}

  void QueryProperties(const CLDevice& /*device*/,
                       InferenceEnvironmentProperties* properties) const final {
    ++state_->query_properties_calls;
    properties->is_gl_sharing_supported = state_->report_gl_sharing_prop;
    properties->is_gl_to_cl_fast_sync_supported =
        state_->report_gl_to_cl_fast_sync;
    properties->is_cl_to_gl_fast_sync_supported =
        state_->report_cl_to_gl_fast_sync;
  }

  bool IsGlSharingSupported(const CLDevice& /*device*/) const final {
    return state_->is_gl_sharing_supported;
  }

  std::unique_ptr<internal::GlInteropSession> CreateSession(
      EGLDisplay egl_display, Environment* env) const final {
    if (env == nullptr) {
      state_->saw_null_arg = true;
    }
    ++state_->create_session_calls;
    state_->last_session_display = egl_display;
    return std::make_unique<FakeGlInteropSession>(state_);
  }

  bool IsGlBufferCopierSupported(const ObjectDef& input,
                                 const ObjectDef& output) const final {
    return state_->is_gl_buffer_copier_supported &&
           (input.object_type == ObjectType::OPENGL_SSBO ||
            output.object_type == ObjectType::OPENGL_SSBO);
  }

  std::unique_ptr<TensorObjectConverter> MakeGlBufferCopier(
      const TensorObjectDef& /*input_def*/,
      const TensorObjectDef& /*output_def*/, Environment* env) const final {
    if (env == nullptr) {
      state_->saw_null_arg = true;
    }
    ++state_->make_gl_buffer_copier_calls;
    return std::make_unique<FakeTensorObjectConverter>(state_);
  }

 private:
  HookState* state_;
};

TEST(ApiInternalTest, QueryPropertiesPropagatedAndNoSessionWithoutEgl) {
  HookState state;
  state.report_gl_sharing_prop = true;
  state.report_gl_to_cl_fast_sync = false;
  state.report_cl_to_gl_fast_sync = true;
  state.is_gl_sharing_supported = true;
  FakeGlInteropHooks hooks(&state);

  std::unique_ptr<InferenceEnvironment> env;
  InferenceEnvironmentProperties properties;
  ASSERT_TRUE(IsOkStatus(internal::NewInferenceEnvironmentImpl(
      InferenceEnvironmentOptions{}, &env, &properties, &hooks)));
  EXPECT_EQ(state.query_properties_calls, 1);
  EXPECT_TRUE(properties.is_opencl_available);
  EXPECT_TRUE(properties.is_gl_sharing_supported);
  EXPECT_FALSE(properties.is_gl_to_cl_fast_sync_supported);
  EXPECT_TRUE(properties.is_cl_to_gl_fast_sync_supported);

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  EXPECT_EQ(state.create_session_calls, 0);
}

TEST(ApiInternalTest, ExplicitContextWithEglFailsAndPopulatesProperties) {
  ASSERT_TRUE(IsOkStatus(LoadOpenCL()));
  CLDevice device;
  ASSERT_TRUE(IsOkStatus(CreateDefaultGPUDevice(&device)));
  CLContext context;
  ASSERT_TRUE(IsOkStatus(CreateCLContext(device, &context)));

  HookState state;
  state.report_gl_sharing_prop = true;
  state.report_gl_to_cl_fast_sync = true;
  state.report_cl_to_gl_fast_sync = false;
  FakeGlInteropHooks hooks(&state);

  InferenceEnvironmentOptions options;
  options.device = device.id();
  options.context = context.context();
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();

  std::unique_ptr<InferenceEnvironment> env;
  InferenceEnvironmentProperties properties;
  absl::Status status =
      internal::NewInferenceEnvironmentImpl(options, &env, &properties, &hooks);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
  EXPECT_EQ(env, nullptr);
  EXPECT_TRUE(properties.is_opencl_available);
  EXPECT_TRUE(properties.is_gl_sharing_supported);
  EXPECT_TRUE(properties.is_gl_to_cl_fast_sync_supported);
  EXPECT_FALSE(properties.is_cl_to_gl_fast_sync_supported);
}

TEST(ApiInternalTest, NoSessionCreatedWhenGlSharingUnsupported) {
  HookState state;
  state.report_gl_sharing_prop = false;
  state.is_gl_sharing_supported = false;
  FakeGlInteropHooks hooks(&state);

  InferenceEnvironmentOptions options;
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(internal::NewInferenceEnvironmentImpl(
      options, &env, /*properties=*/nullptr, &hooks)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> graph_builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(
      DefaultInferenceOptions(), std::move(graph), &graph_builder)));
  GraphFloat32 graph_for_serialization;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph_for_serialization)));
  std::vector<uint8_t> serialized;
  ASSERT_TRUE(IsOkStatus(env->BuildSerializedModel(
      DefaultInferenceOptions(), std::move(graph_for_serialization),
      &serialized)));
  std::unique_ptr<InferenceBuilder> serialized_builder;
  ASSERT_TRUE(
      IsOkStatus(env->NewInferenceBuilder(serialized, &serialized_builder)));
  EXPECT_EQ(state.create_session_calls, 0);
}

TEST(ApiInternalTest, SessionCreatedAndDroppedWhenNoGlObjectsConfigured) {
  HookState state;
  // Leave report_gl_sharing_prop false so Init creates a plain OpenCL context
  // instead of calling CreateCLGLContext with fake EGL handles, while enabling
  // IsGlSharingSupported to exercise session creation in Initialize.
  state.report_gl_sharing_prop = false;
  state.is_gl_sharing_supported = true;
  FakeGlInteropHooks hooks(&state);

  InferenceEnvironmentOptions options;
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(internal::NewInferenceEnvironmentImpl(
      options, &env, /*properties=*/nullptr, &hooks)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> graph_builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(
      DefaultInferenceOptions(), std::move(graph), &graph_builder)));
  EXPECT_EQ(state.create_session_calls, 1);
  EXPECT_EQ(state.last_session_display, FakeEglDisplay());
  EXPECT_EQ(state.live_sessions, 1);

  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(graph_builder->Build(&runner)));
  EXPECT_EQ(state.live_sessions, 0);
  ASSERT_TRUE(IsOkStatus(runner->Run()));
  EXPECT_EQ(state.events, (std::vector<std::string>{"session_destroyed"}));

  GraphFloat32 graph_for_serialization;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph_for_serialization)));
  std::vector<uint8_t> serialized;
  ASSERT_TRUE(IsOkStatus(env->BuildSerializedModel(
      DefaultInferenceOptions(), std::move(graph_for_serialization),
      &serialized)));
  std::unique_ptr<InferenceBuilder> serialized_builder;
  ASSERT_TRUE(
      IsOkStatus(env->NewInferenceBuilder(serialized, &serialized_builder)));
  EXPECT_EQ(state.create_session_calls, 2);
  EXPECT_EQ(state.live_sessions, 1);

  std::unique_ptr<InferenceRunner> serialized_runner;
  ASSERT_TRUE(IsOkStatus(serialized_builder->Build(&serialized_runner)));
  EXPECT_EQ(state.live_sessions, 0);
  EXPECT_FALSE(state.saw_null_arg);
}

TEST(ApiInternalTest, SessionWrapsRunAndCreatesBufferHoldersForOpenGlSsbo) {
  HookState state;
  state.report_gl_sharing_prop = false;
  state.is_gl_sharing_supported = true;
  FakeGlInteropHooks hooks(&state);

  InferenceEnvironmentOptions options;
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(internal::NewInferenceEnvironmentImpl(
      options, &env, /*properties=*/nullptr, &hooks)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  ObjectDef ssbo_def =
      MakeObjectDef(ObjectType::OPENGL_SSBO, /*user_provided=*/true);
  ASSERT_TRUE(IsOkStatus(builder->SetInputObjectDef(0, ssbo_def)));
  ASSERT_TRUE(IsOkStatus(builder->SetOutputObjectDef(0, ssbo_def)));

  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(builder->Build(&runner)));
  EXPECT_EQ(state.live_sessions, 1);
  EXPECT_EQ(state.create_buffer_holder_calls, 2);

  ASSERT_TRUE(IsOkStatus(runner->Run()));
  runner.reset();
  EXPECT_EQ(state.live_sessions, 0);
  EXPECT_FALSE(state.saw_null_arg);
  EXPECT_EQ(state.events,
            (std::vector<std::string>{"start", "copy_from", "copy_to", "finish",
                                      "holder_destroyed", "holder_destroyed",
                                      "session_destroyed"}));
}

TEST(ApiInternalTest, GlBufferCopierHookUsedWhenSupported) {
  HookState state;
  state.is_gl_buffer_copier_supported = true;
  FakeGlInteropHooks hooks(&state);

  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(internal::NewInferenceEnvironmentImpl(
      InferenceEnvironmentOptions{}, &env, /*properties=*/nullptr, &hooks)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  absl::Status non_user_status = builder->SetInputObjectDef(
      0, MakeObjectDef(ObjectType::OPENGL_SSBO, /*user_provided=*/false));
  EXPECT_EQ(non_user_status.code(), absl::StatusCode::kInvalidArgument)
      << non_user_status;
  ObjectDef ssbo_def =
      MakeObjectDef(ObjectType::OPENGL_SSBO, /*user_provided=*/true);
  ASSERT_TRUE(IsOkStatus(builder->SetInputObjectDef(0, ssbo_def)));
  ASSERT_TRUE(IsOkStatus(builder->SetOutputObjectDef(0, ssbo_def)));

  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(builder->Build(&runner)));
  EXPECT_EQ(state.create_session_calls, 0);
  EXPECT_EQ(state.make_gl_buffer_copier_calls, 4);
  ASSERT_TRUE(IsOkStatus(runner->Run()));
  EXPECT_EQ(state.copier_convert_calls, 2);
  EXPECT_FALSE(state.saw_null_arg);
}

}  // namespace
}  // namespace cl
}  // namespace gpu
}  // namespace tflite
