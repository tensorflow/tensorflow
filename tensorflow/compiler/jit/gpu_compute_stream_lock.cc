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

#include "tensorflow/compiler/jit/gpu_compute_stream_lock.h"

#include <map>
#include <string>
#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"

namespace tensorflow {
namespace {

struct ComputeStreamMutexes {
  absl::Mutex mu;
  std::map<std::pair<std::string, int>, absl::Mutex> by_stream
      ABSL_GUARDED_BY(mu);
};

ComputeStreamMutexes& GetComputeStreamMutexes() {
  static absl::NoDestructor<ComputeStreamMutexes> mutexes;
  return *mutexes;
}

}  // namespace

absl::Mutex* GetComputeStreamEnqueueMutex(absl::string_view device_type,
                                          int logical_device_id) {
  if (logical_device_id < 0) {
    return nullptr;
  }
  ComputeStreamMutexes& mutexes = GetComputeStreamMutexes();
  absl::MutexLock lock(mutexes.mu);
  return &mutexes.by_stream[{std::string(device_type), logical_device_id}];
}

absl::Mutex* GetOnlyComputeStreamEnqueueMutex() {
  ComputeStreamMutexes& mutexes = GetComputeStreamMutexes();
  absl::MutexLock lock(mutexes.mu);
  return mutexes.by_stream.size() == 1 ? &mutexes.by_stream.begin()->second
                                       : nullptr;
}

}  // namespace tensorflow
