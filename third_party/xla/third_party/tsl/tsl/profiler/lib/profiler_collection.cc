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
#include "tsl/profiler/lib/profiler_collection.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/platform/logging.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {

ProfilerCollection::ProfilerCollection(
    std::vector<std::unique_ptr<ProfilerInterface>> profilers)
    : profilers_(std::move(profilers)),
      skip_collect_data_(profilers_.size(), false) {}

void ProfilerCollection::RecordError(const ProfilerInterface& profiler,
                                     const absl::Status& status) {
  absl::string_view profiler_name = profiler.name();
  std::string entry = profiler_name.empty() ? status.ToString()
                                            : absl::StrCat(profiler_name, ": ",
                                                           status.ToString());
  absl::MutexLock lock(mutex_);
  if (std::find(errors_.begin(), errors_.end(), entry) == errors_.end()) {
    errors_.push_back(std::move(entry));
  }
}

bool ProfilerCollection::ClaimUnannouncedErrors() {
  absl::MutexLock lock(mutex_);
  if (announced_errors_ < errors_.size()) {
    announced_errors_ = errors_.size();
    return true;
  }
  return false;
}

void ProfilerCollection::FlushErrors(tensorflow::profiler::XSpace* space) {
  if (space == nullptr) {
    return;
  }
  absl::MutexLock lock(mutex_);
  while (flushed_ < errors_.size()) {
    space->add_errors(errors_[flushed_++]);
  }
  if (announced_errors_ < flushed_) {
    announced_errors_ = flushed_;
  }
}

absl::Status ProfilerCollection::Start() {
  absl::Status status;
  std::vector<std::unique_ptr<ProfilerInterface>> started;
  started.reserve(profilers_.size());
  for (auto& profiler : profilers_) {
    absl::Status child_status = profiler->Start();
    if (child_status.ok()) {
      started.push_back(std::move(profiler));
    } else {
      RecordError(*profiler, child_status);
      status.Update(child_status);
    }
  }
  profilers_ = std::move(started);
  skip_collect_data_.assign(profilers_.size(), false);
  stopped_ = false;
  return status;
}

absl::Status ProfilerCollection::Stop() {
  if (stopped_) {
    return absl::OkStatus();
  }
  stopped_ = true;
  absl::Status status;
  for (size_t i = 0; i < profilers_.size(); ++i) {
    absl::Status child_status = profilers_[i]->Stop();
    if (!child_status.ok()) {
      skip_collect_data_[i] = true;
      RecordError(*profilers_[i], child_status);
      status.Update(child_status);
    }
  }
  {
    absl::MutexLock lock(mutex_);
    announced_errors_ = flushed_;
  }
  return status;
}

absl::Status ProfilerCollection::CollectData(
    tensorflow::profiler::XSpace* space) {
  if (space == nullptr) {
    return absl::InvalidArgumentError("space cannot be null");
  }
  absl::Status status;
  for (size_t i = 0; i < profilers_.size(); ++i) {
    if (skip_collect_data_[i]) {
      continue;
    }
    absl::Status child_status = profilers_[i]->CollectData(space);
    if (!child_status.ok()) {
      RecordError(*profilers_[i], child_status);
      status.Update(child_status);
    }
  }
  FlushErrors(space);
  profilers_.clear();  // data has been collected
  skip_collect_data_.clear();
  stopped_ = false;
  return status;
}

absl::StatusOr<ConsumeResult> ProfilerCollection::Consume() {
  std::vector<std::any> data_vector;
  data_vector.reserve(profilers_.size());
  size_t total_estimated_size_bytes = 0;
  bool has_data = false;

  for (size_t i = 0; i < profilers_.size(); ++i) {
    absl::StatusOr<ConsumeResult> result = profilers_[i]->Consume();
    if (result.ok()) {
      if (result->data.has_value() || stopped_) {
        skip_collect_data_[i] = true;
      }
      if (result->data.has_value()) {
        has_data = true;
        total_estimated_size_bytes += result->estimated_size_bytes;
      }
      data_vector.push_back(std::move(result->data));
    } else if (absl::IsUnimplemented(result.status())) {
      VLOG(1) << "Profiler consume not implemented: " << result.status();
      data_vector.push_back(std::any());
    } else {
      skip_collect_data_[i] = true;
      LOG(ERROR) << "Profiler consume failed: " << result.status();
      RecordError(*profilers_[i], result.status());
      data_vector.push_back(std::any());
    }
  }

  const bool has_new_errors = ClaimUnannouncedErrors();
  if (!has_data && !has_new_errors) {
    return ConsumeResult{};
  }
  return ConsumeResult{std::any(std::move(data_vector)),
                       total_estimated_size_bytes};
}

absl::Status ProfilerCollection::Serialize(
    std::any data, tensorflow::profiler::XSpace* space) {
  if (space == nullptr) {
    return absl::InvalidArgumentError("space cannot be null");
  }
  auto* data_vector_ptr = std::any_cast<std::vector<std::any>>(&data);
  if (data_vector_ptr == nullptr) {
    return absl::InvalidArgumentError(
        "Invalid data type for ProfilerCollection::Serialize");
  }

  if (data_vector_ptr->size() != profilers_.size()) {
    return absl::InternalError(
        "Data vector size mismatch in ProfilerCollection::Serialize");
  }

  absl::Status status;
  for (size_t i = 0; i < profilers_.size(); ++i) {
    if ((*data_vector_ptr)[i].has_value()) {
      absl::Status child_status =
          profilers_[i]->Serialize(std::move((*data_vector_ptr)[i]), space);
      if (!child_status.ok()) {
        RecordError(*profilers_[i], child_status);
        status.Update(child_status);
      }
    }
  }
  FlushErrors(space);
  return status;
}

}  // namespace profiler
}  // namespace tsl
