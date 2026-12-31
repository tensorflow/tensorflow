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

#ifdef CL_DELEGATE_NO_GL
#define EGL_NO_PROTOTYPES
#endif

#include <EGL/egl.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "tensorflow/lite/delegates/gpu/api.h"
#include "tensorflow/lite/delegates/gpu/cl/api.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_context.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_device.h"
#include "tensorflow/lite/delegates/gpu/cl/opencl_wrapper.h"
#include "tensorflow/lite/delegates/gpu/common/data_type.h"
#include "tensorflow/lite/delegates/gpu/common/model.h"
#include "tensorflow/lite/delegates/gpu/common/operations.h"
#include "tensorflow/lite/delegates/gpu/common/shape.h"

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

InferenceEnvironmentProperties AllTrueGlProperties() {
  InferenceEnvironmentProperties properties;
  properties.is_gl_sharing_supported = true;
  properties.is_gl_to_cl_fast_sync_supported = true;
  properties.is_cl_to_gl_fast_sync_supported = true;
  return properties;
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

TEST(ApiNoGlTest, PropertiesReportNoGlSupport) {
  InferenceEnvironmentOptions options;
  std::unique_ptr<InferenceEnvironment> env;
  InferenceEnvironmentProperties properties = AllTrueGlProperties();
  ASSERT_TRUE(
      IsOkStatus(NewInferenceEnvironmentNoGl(options, &env, &properties)));
  ASSERT_NE(env, nullptr);
  EXPECT_TRUE(properties.is_opencl_available);
  EXPECT_FALSE(properties.is_gl_sharing_supported);
  EXPECT_FALSE(properties.is_gl_to_cl_fast_sync_supported);
  EXPECT_FALSE(properties.is_cl_to_gl_fast_sync_supported);
}

TEST(ApiNoGlTest, IgnoresEglOptions) {
  InferenceEnvironmentOptions options;
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();
  std::unique_ptr<InferenceEnvironment> env;
  InferenceEnvironmentProperties properties = AllTrueGlProperties();
  ASSERT_TRUE(
      IsOkStatus(NewInferenceEnvironmentNoGl(options, &env, &properties)));
  ASSERT_NE(env, nullptr);
  EXPECT_FALSE(properties.is_gl_sharing_supported);
  EXPECT_FALSE(properties.is_gl_to_cl_fast_sync_supported);
  EXPECT_FALSE(properties.is_cl_to_gl_fast_sync_supported);

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  ObjectDef ssbo_def =
      MakeObjectDef(ObjectType::OPENGL_SSBO, /*user_provided=*/true);
  absl::Status ssbo_status = builder->SetInputObjectDef(0, ssbo_def);
  EXPECT_EQ(ssbo_status.code(), absl::StatusCode::kInvalidArgument)
      << ssbo_status;
  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(builder->Build(&runner)));
  ASSERT_NE(runner, nullptr);
}

TEST(ApiNoGlTest, IgnoresEglOptionsWithExplicitContext) {
  ASSERT_TRUE(IsOkStatus(LoadOpenCL()));
  CLDevice device;
  ASSERT_TRUE(IsOkStatus(CreateDefaultGPUDevice(&device)));
  CLContext context;
  ASSERT_TRUE(IsOkStatus(CreateCLContext(device, &context)));

  InferenceEnvironmentOptions options;
  options.device = device.id();
  options.context = context.context();
  options.egl_display = FakeEglDisplay();
  options.egl_context = FakeEglContext();
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(
      NewInferenceEnvironmentNoGl(options, &env, /*properties=*/nullptr)));
  ASSERT_NE(env, nullptr);
}

TEST(ApiNoGlTest, RejectsOpenGlObjectDefs) {
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(NewInferenceEnvironmentNoGl(
      InferenceEnvironmentOptions{}, &env, /*properties=*/nullptr)));

  auto check_builder = [](const char* label, InferenceBuilder* builder) {
    for (ObjectType type :
         {ObjectType::OPENGL_SSBO, ObjectType::OPENGL_TEXTURE}) {
      SCOPED_TRACE(testing::Message()
                   << label << " object_type=" << static_cast<int>(type));
      ObjectDef gl_def = MakeObjectDef(type, /*user_provided=*/true);
      absl::Status in_status = builder->SetInputObjectDef(0, gl_def);
      EXPECT_EQ(in_status.code(), absl::StatusCode::kInvalidArgument)
          << in_status;
      absl::Status out_status = builder->SetOutputObjectDef(0, gl_def);
      EXPECT_EQ(out_status.code(), absl::StatusCode::kInvalidArgument)
          << out_status;
    }
  };

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> graph_builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(
      DefaultInferenceOptions(), std::move(graph), &graph_builder)));
  check_builder("graph", graph_builder.get());

  GraphFloat32 graph_for_serialization;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph_for_serialization)));
  std::vector<uint8_t> serialized;
  ASSERT_TRUE(IsOkStatus(env->BuildSerializedModel(
      DefaultInferenceOptions(), std::move(graph_for_serialization),
      &serialized)));
  std::unique_ptr<InferenceBuilder> serialized_builder;
  ASSERT_TRUE(
      IsOkStatus(env->NewInferenceBuilder(serialized, &serialized_builder)));
  check_builder("serialized", serialized_builder.get());
}

TEST(ApiNoGlTest, BuildsAndRunsWithOpenClBuffers) {
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(NewInferenceEnvironmentNoGl(
      InferenceEnvironmentOptions{}, &env, /*properties=*/nullptr)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  ObjectDef cl_def =
      MakeObjectDef(ObjectType::OPENCL_BUFFER, /*user_provided=*/false);
  ASSERT_TRUE(IsOkStatus(builder->SetInputObjectDef(0, cl_def)));
  ASSERT_TRUE(IsOkStatus(builder->SetOutputObjectDef(0, cl_def)));

  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(builder->Build(&runner)));
  TensorObject input_obj;
  ASSERT_TRUE(IsOkStatus(runner->GetInputObject(0, &input_obj)));
  ASSERT_TRUE(std::holds_alternative<OpenClBuffer>(input_obj));
  EXPECT_NE(std::get<OpenClBuffer>(input_obj).memobj, nullptr);
  TensorObject output_obj;
  ASSERT_TRUE(IsOkStatus(runner->GetOutputObject(0, &output_obj)));
  ASSERT_TRUE(std::holds_alternative<OpenClBuffer>(output_obj));
  EXPECT_NE(std::get<OpenClBuffer>(output_obj).memobj, nullptr);
  EXPECT_TRUE(IsOkStatus(runner->Run()));
}

TEST(ApiNoGlTest, BuildsAndRunsWithCpuMemory) {
  std::unique_ptr<InferenceEnvironment> env;
  ASSERT_TRUE(IsOkStatus(NewInferenceEnvironmentNoGl(
      InferenceEnvironmentOptions{}, &env, /*properties=*/nullptr)));

  GraphFloat32 graph;
  ASSERT_TRUE(IsOkStatus(MakeReluGraph(&graph)));
  std::unique_ptr<InferenceBuilder> builder;
  ASSERT_TRUE(IsOkStatus(env->NewInferenceBuilder(DefaultInferenceOptions(),
                                                  std::move(graph), &builder)));
  ObjectDef cpu_def =
      MakeObjectDef(ObjectType::CPU_MEMORY, /*user_provided=*/true);
  ASSERT_TRUE(IsOkStatus(builder->SetInputObjectDef(0, cpu_def)));
  ASSERT_TRUE(IsOkStatus(builder->SetOutputObjectDef(0, cpu_def)));

  std::unique_ptr<InferenceRunner> runner;
  ASSERT_TRUE(IsOkStatus(builder->Build(&runner)));
  std::vector<float> input = {-2.0f, 0.0f, 1.5f, 4.0f};
  std::vector<float> output(4, -1.0f);
  ASSERT_TRUE(IsOkStatus(runner->SetInputObject(
      0, CpuMemory(input.data(), input.size() * sizeof(float)))));
  ASSERT_TRUE(IsOkStatus(runner->SetOutputObject(
      0, CpuMemory(output.data(), output.size() * sizeof(float)))));
  ASSERT_TRUE(IsOkStatus(runner->Run()));
  EXPECT_EQ(output, (std::vector<float>{0.0f, 0.0f, 1.5f, 4.0f}));
}

}  // namespace
}  // namespace cl
}  // namespace gpu
}  // namespace tflite
