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

#ifndef TENSORFLOW_COMPILER_JIT_GPU_COMPUTE_STREAM_LOCK_H_
#define TENSORFLOW_COMPILER_JIT_GPU_COMPUTE_STREAM_LOCK_H_

#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"

namespace tensorflow {

// Returns the process-wide mutex that serializes host-side compute stream
// enqueueing for `(device_type, logical_device_id)`, or nullptr if
// `logical_device_id < 0`.
absl::Mutex* GetComputeStreamEnqueueMutex(absl::string_view device_type,
                                          int logical_device_id);

// Returns the mutex of the only compute stream that this process has requested
// a mutex for, or nullptr if there are none or several.
absl::Mutex* GetOnlyComputeStreamEnqueueMutex();

}  // namespace tensorflow

#endif  // TENSORFLOW_COMPILER_JIT_GPU_COMPUTE_STREAM_LOCK_H_
