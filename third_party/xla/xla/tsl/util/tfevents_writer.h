/* Copyright 2026 The OpenXLA Authors.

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

#ifndef XLA_TSL_UTIL_TFEVENTS_WRITER_H_
#define XLA_TSL_UTIL_TFEVENTS_WRITER_H_

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/tsl/lib/io/record_writer.h"
#include "xla/tsl/platform/env.h"

namespace tsl {

// Writes scalar TensorBoard .tfevents files using TFRecord framing without
// depending on TensorFlow core. Produces files wire-compatible with
// `tensorflow::EventsWriter` (`brain.Event:2`).
class TfEventsWriter {
 public:
  // Creates a writer whose output file will be named:
  //   `<file_prefix>.out.tfevents.<timestamp>.<hostname><suffix>`
  // The file is opened lazily on the first call to `Init()` or `WriteScalar()`.
  explicit TfEventsWriter(absl::string_view file_prefix,
                          Env* env = Env::Default());
  ~TfEventsWriter();

  TfEventsWriter(const TfEventsWriter&) = delete;
  TfEventsWriter& operator=(const TfEventsWriter&) = delete;

  // Opens the output file with an optional filename suffix and writes the
  // initial `brain.Event:2` header record. Idempotent while the file exists.
  absl::Status Init(absl::string_view suffix = "");

  // Returns the path of the opened events file, or empty if not yet opened.
  absl::string_view FileName() const { return filename_; }

  // Appends a scalar summary event with the given wall time, step, tag, and
  // scalar value. Opens the file lazily if needed.
  absl::Status WriteScalar(absl::Time wall_time, int64_t step,
                           absl::string_view tag, float value);

  // Flushes buffered records to disk and syncs the underlying file.
  absl::Status Flush();

  // Flushes buffered records and closes the underlying file.
  absl::Status Close();

 private:
  absl::Status InitIfNeeded();
  absl::Status WriteRecord(absl::string_view serialized_event);

  Env* env_;
  const std::string file_prefix_;
  std::string file_suffix_;
  std::string filename_;
  std::unique_ptr<WritableFile> recordio_file_;
  std::unique_ptr<io::RecordWriter> recordio_writer_;
  int num_outstanding_events_ = 0;
};

}  // namespace tsl

#endif  // XLA_TSL_UTIL_TFEVENTS_WRITER_H_
