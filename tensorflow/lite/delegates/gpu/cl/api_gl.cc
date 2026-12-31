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

#include <memory>

#include "tensorflow/lite/delegates/gpu/cl/api.h"
#include "tensorflow/lite/delegates/gpu/common/status.h"

#ifndef CL_DELEGATE_NO_GL
#include <EGL/egl.h>

#include <utility>
#include <variant>

#include "tensorflow/lite/delegates/gpu/api.h"
#include "tensorflow/lite/delegates/gpu/cl/api_internal.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_device.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_memory.h"
#include "tensorflow/lite/delegates/gpu/cl/environment.h"
#include "tensorflow/lite/delegates/gpu/cl/gl_interop.h"
#include "tensorflow/lite/delegates/gpu/spi.h"
#endif

namespace tflite {
namespace gpu {
namespace cl {

#ifndef CL_DELEGATE_NO_GL
namespace {

// Captures GL object into CL context before performing a conversion.
class GlBufferHolder : public TensorTie {
 public:
  GlBufferHolder(const TensorTieDef& def, GlInteropFabric* gl_interop_fabric,
                 Environment* env, std::unique_ptr<TensorTie> tie)
      : TensorTie(def),
        gl_interop_fabric_(gl_interop_fabric),
        environment_(env),
        tie_(std::move(tie)) {}

  absl::Status SetExternalObject(TensorObject obj) final {
    auto ssbo = std::get_if<OpenGlBuffer>(&obj);
    if (!ssbo) {
      return absl::InvalidArgumentError("Missing OpenGL SSBO");
    }
    auto old_ssbo = std::get_if<OpenGlBuffer>(&external_obj_);
    if (old_ssbo && ssbo->id == old_ssbo->id) {
      return absl::OkStatus();
    }
    if (cl_object_.memory()) {
      gl_interop_fabric_->UnregisterMemory(cl_object_.memory());
    }
    RETURN_IF_ERROR(CreateClMemoryFromGlBuffer(
        ssbo->id, def().access_type, &environment_->context(), &cl_object_));
    external_obj_ = obj;
    RETURN_IF_ERROR(tie_->SetExternalObject(OpenClBuffer{cl_object_.memory()}));
    gl_interop_fabric_->RegisterMemory(cl_object_.memory());
    return absl::OkStatus();
  }

  TensorObject GetExternalObject() final { return external_obj_; }

  absl::Status CopyFromExternalObject() final {
    return tie_->CopyFromExternalObject();
  }

  absl::Status CopyToExternalObject() final {
    return tie_->CopyToExternalObject();
  }

 private:
  CLMemory cl_object_;
  GlInteropFabric* gl_interop_fabric_;
  Environment* environment_;
  std::unique_ptr<TensorTie> tie_;
  TensorObject external_obj_;
};

class GlInteropSessionImpl : public internal::GlInteropSession {
 public:
  GlInteropSessionImpl(EGLDisplay egl_display, Environment* env)
      : environment_(env), gl_interop_fabric_(egl_display, env) {}

  absl::Status Start() final { return gl_interop_fabric_.Start(); }

  absl::Status Finish() final { return gl_interop_fabric_.Finish(); }

  std::unique_ptr<TensorTie> CreateBufferHolder(
      const TensorTieDef& def, std::unique_ptr<TensorTie> inner_cl_tie) final {
    return std::make_unique<GlBufferHolder>(
        def, &gl_interop_fabric_, environment_, std::move(inner_cl_tie));
  }

 private:
  Environment* environment_;
  GlInteropFabric gl_interop_fabric_;
};

class GlInteropHooksImpl : public internal::GlInteropHooks {
 public:
  void QueryProperties(const CLDevice& device,
                       InferenceEnvironmentProperties* properties) const final {
    properties->is_gl_sharing_supported =
        tflite::gpu::cl::IsGlSharingSupported(device);
    properties->is_gl_to_cl_fast_sync_supported =
        IsClEventFromEglSyncSupported(device);
    properties->is_cl_to_gl_fast_sync_supported =
        IsEglSyncFromClEventSupported();
  }

  bool IsGlSharingSupported(const CLDevice& device) const final {
    return tflite::gpu::cl::IsGlSharingSupported(device);
  }

  std::unique_ptr<internal::GlInteropSession> CreateSession(
      EGLDisplay egl_display, Environment* env) const final {
    return std::make_unique<GlInteropSessionImpl>(egl_display, env);
  }

  bool IsGlBufferCopierSupported(const ObjectDef& input,
                                 const ObjectDef& output) const final {
    return GlClBufferCopier::IsSupported(input, output);
  }

  std::unique_ptr<TensorObjectConverter> MakeGlBufferCopier(
      const TensorObjectDef& input_def, const TensorObjectDef& output_def,
      Environment* env) const final {
    return std::make_unique<GlClBufferCopier>(input_def, output_def, env);
  }
};

const internal::GlInteropHooks* GetGlInteropHooks() {
  static const auto* kHooks = new GlInteropHooksImpl();
  return kHooks;
}

}  // namespace
#endif  // CL_DELEGATE_NO_GL

absl::Status NewInferenceEnvironment(
    const InferenceEnvironmentOptions& options,
    std::unique_ptr<InferenceEnvironment>* environment,
    InferenceEnvironmentProperties* properties) {
#ifdef CL_DELEGATE_NO_GL
  return NewInferenceEnvironmentNoGl(options, environment, properties);
#else
  return internal::NewInferenceEnvironmentImpl(options, environment, properties,
                                               GetGlInteropHooks());
#endif
}

}  // namespace cl
}  // namespace gpu
}  // namespace tflite
