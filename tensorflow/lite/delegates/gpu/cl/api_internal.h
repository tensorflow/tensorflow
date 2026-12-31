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

#ifndef TENSORFLOW_LITE_DELEGATES_GPU_CL_API_INTERNAL_H_
#define TENSORFLOW_LITE_DELEGATES_GPU_CL_API_INTERNAL_H_

#ifdef CL_DELEGATE_NO_GL
#define EGL_NO_PROTOTYPES
#endif

#include <EGL/egl.h>

#include <memory>

#include "tensorflow/lite/delegates/gpu/api.h"
#include "tensorflow/lite/delegates/gpu/cl/cl_device.h"
#include "tensorflow/lite/delegates/gpu/cl/environment.h"
#include "tensorflow/lite/delegates/gpu/common/status.h"
#include "tensorflow/lite/delegates/gpu/spi.h"

namespace tflite {
namespace gpu {
namespace cl {

// Forward-declared instead of including api.h to avoid a dependency cycle with
// api_no_gl, which owns api.h and depends on api_internal.
class InferenceEnvironment;
struct InferenceEnvironmentOptions;
struct InferenceEnvironmentProperties;

namespace internal {

// Per-runner OpenGL/OpenCL synchronization and GL buffer tie factory.
class GlInteropSession {
 public:
  virtual ~GlInteropSession() = default;

  // Acquires registered OpenGL objects and syncs GL->CL before inference runs.
  virtual absl::Status Start() = 0;

  // Releases registered OpenGL objects and syncs CL->GL after inference runs.
  virtual absl::Status Finish() = 0;

  // Wraps inner_cl_tie (which forwards copies to/from the OpenCL tensor) in a
  // tie backed by an external OpenGL SSBO. The returned tie borrows this
  // session and must be destroyed before it during teardown, with no subsequent
  // Start() calls after destroying a returned tie.
  virtual std::unique_ptr<TensorTie> CreateBufferHolder(
      const TensorTieDef& def, std::unique_ptr<TensorTie> inner_cl_tie) = 0;
};

// Optional OpenGL interop hooks injected by NewInferenceEnvironment (api_gl.cc)
// while keeping api.cc free of OpenGL/EGL interop link dependencies.
class GlInteropHooks {
 public:
  virtual ~GlInteropHooks() = default;

  virtual void QueryProperties(
      const CLDevice& device,
      InferenceEnvironmentProperties* properties) const = 0;

  virtual bool IsGlSharingSupported(const CLDevice& device) const = 0;

  virtual std::unique_ptr<GlInteropSession> CreateSession(
      EGLDisplay egl_display, Environment* env) const = 0;

  virtual bool IsGlBufferCopierSupported(const ObjectDef& input,
                                         const ObjectDef& output) const = 0;

  virtual std::unique_ptr<TensorObjectConverter> MakeGlBufferCopier(
      const TensorObjectDef& input_def, const TensorObjectDef& output_def,
      Environment* env) const = 0;
};

// Shared implementation for NewInferenceEnvironment and
// NewInferenceEnvironmentNoGl. gl_interop_hooks may be null to disable GL
// interop; when non-null, it is stored as a raw pointer and must outlive the
// returned environment and any builders or tie factories created from it.
// properties is optional and is populated even when initialization fails.
absl::Status NewInferenceEnvironmentImpl(
    const InferenceEnvironmentOptions& options,
    std::unique_ptr<InferenceEnvironment>* environment,
    InferenceEnvironmentProperties* properties,
    const GlInteropHooks* gl_interop_hooks);

}  // namespace internal
}  // namespace cl
}  // namespace gpu
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_GPU_CL_API_INTERNAL_H_
