/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/delegates/gpu/gl/android_sync.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tensorflow/lite/delegates/gpu/gl/egl_environment.h"
#include "tensorflow/lite/delegates/gpu/gl/portable_egl.h"

namespace tflite::gpu::gl {

// Make sure GPU fences can be waited on by the GPU
TEST(AsyncBufferTest, FenceTest) {
  // Check falseness first
  EXPECT_EQ(CreateFdGpu(), -1);
  EXPECT_FALSE(WaitFdGpu(1));  // False because EGL isn't set up

  {
    std::unique_ptr<EglEnvironment> env;
    ASSERT_OK(EglEnvironment::NewEglEnvironment(&env));
    EXPECT_NE(eglGetCurrentContext(), EGL_NO_CONTEXT);
    EXPECT_TRUE(env->gpu_info().IsApiOpenGl31OrAbove());
    int gpu_fd = CreateFdGpu();
    EXPECT_GE(gpu_fd, 0);
    EXPECT_TRUE(WaitFdGpu(gpu_fd));
  }

  // Check that the EGL context is unbound and display is torn down after
  // EglEnvironment has been destroyed.
  EXPECT_EQ(eglGetCurrentContext(), EGL_NO_CONTEXT);
  EXPECT_EQ(CreateFdGpu(), -1);
  EXPECT_FALSE(WaitFdGpu(1));  // False because EGL isn't set up

  // Verify that a subsequent EglEnvironment on the same thread initializes
  // cleanly after the previous one terminated the display.
  {
    std::unique_ptr<EglEnvironment> env;
    ASSERT_OK(EglEnvironment::NewEglEnvironment(&env));
    EXPECT_NE(eglGetCurrentContext(), EGL_NO_CONTEXT);
    EXPECT_TRUE(env->gpu_info().IsApiOpenGl31OrAbove());
    int gpu_fd = CreateFdGpu();
    EXPECT_GE(gpu_fd, 0);
    EXPECT_TRUE(WaitFdGpu(gpu_fd));
  }

  EXPECT_EQ(eglGetCurrentContext(), EGL_NO_CONTEXT);
  EXPECT_EQ(CreateFdGpu(), -1);
  EXPECT_FALSE(WaitFdGpu(1));  // False because EGL isn't set up
}

}  // namespace tflite::gpu::gl
