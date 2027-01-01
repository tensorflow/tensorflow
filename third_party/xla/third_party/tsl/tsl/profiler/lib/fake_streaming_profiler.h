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
#ifndef TENSORFLOW_TSL_PROFILER_LIB_FAKE_STREAMING_PROFILER_H_
#define TENSORFLOW_TSL_PROFILER_LIB_FAKE_STREAMING_PROFILER_H_

#include <any>
#include <functional>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace tsl {
namespace profiler {

// Callback-driven ProfilerInterface for unit tests. Configure callbacks before
// transferring ownership. Unset CollectData, Consume, and Serialize callbacks
// delegate to ProfilerInterface defaults.
class FakeStreamingProfiler : public ProfilerInterface {
 public:
  struct Options {
    std::string name;
    std::function<absl::Status()> on_start;
    std::function<absl::Status()> on_stop;
    std::function<absl::Status(tensorflow::profiler::XSpace*)> on_collect_data;
    std::function<absl::StatusOr<ConsumeResult>()> on_consume;
    std::function<absl::Status(std::any, tensorflow::profiler::XSpace*)>
        on_serialize;
  };

  FakeStreamingProfiler() = default;
  explicit FakeStreamingProfiler(Options options)
      : options_(std::move(options)) {}

  absl::string_view name() const override { return options_.name; }

  absl::Status Start() override {
    return options_.on_start ? options_.on_start() : absl::OkStatus();
  }

  absl::Status Stop() override {
    return options_.on_stop ? options_.on_stop() : absl::OkStatus();
  }

  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    return options_.on_collect_data ? options_.on_collect_data(space)
                                    : ProfilerInterface::CollectData(space);
  }

  absl::StatusOr<ConsumeResult> Consume() override {
    return options_.on_consume ? options_.on_consume()
                               : ProfilerInterface::Consume();
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    return options_.on_serialize
               ? options_.on_serialize(std::move(data), space)
               : ProfilerInterface::Serialize(std::move(data), space);
  }

 private:
  Options options_;
};

}  // namespace profiler
}  // namespace tsl

#endif  // TENSORFLOW_TSL_PROFILER_LIB_FAKE_STREAMING_PROFILER_H_
