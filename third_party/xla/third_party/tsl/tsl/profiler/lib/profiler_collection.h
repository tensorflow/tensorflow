/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_TSL_PROFILER_LIB_PROFILER_COLLECTION_H_
#define TENSORFLOW_TSL_PROFILER_LIB_PROFILER_COLLECTION_H_

#include <any>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {

// ProfilerCollection multiplexes ProfilerInterface calls into a collection of
// profilers.
class ProfilerCollection : public ProfilerInterface {
 public:
  explicit ProfilerCollection(
      std::vector<std::unique_ptr<ProfilerInterface>> profilers);

  absl::Status Start() override;

  absl::Status Stop() override;

  absl::Status CollectData(tensorflow::profiler::XSpace* space) override;

  absl::StatusOr<ConsumeResult> Consume() override;
  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override;

 private:
  void RecordError(const ProfilerInterface& profiler,
                   const absl::Status& status);
  bool ClaimUnannouncedErrors();
  void FlushErrors(tensorflow::profiler::XSpace* space);

  std::vector<std::unique_ptr<ProfilerInterface>> profilers_;
  std::vector<bool> skip_collect_data_;
  bool stopped_ = false;

  absl::Mutex mutex_;
  std::vector<std::string> errors_ ABSL_GUARDED_BY(mutex_);
  size_t announced_errors_ ABSL_GUARDED_BY(mutex_) = 0;
  size_t flushed_ ABSL_GUARDED_BY(mutex_) = 0;
};

}  // namespace profiler
}  // namespace tsl

#endif  // TENSORFLOW_TSL_PROFILER_LIB_PROFILER_COLLECTION_H_
