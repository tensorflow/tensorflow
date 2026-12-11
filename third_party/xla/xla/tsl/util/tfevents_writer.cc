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

#include "xla/tsl/util/tfevents_writer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/tsl/lib/io/record_writer.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/tfevent.pb.h"
#include "tsl/platform/host_info.h"

namespace tsl {
namespace {

constexpr absl::string_view kFileVersion = "brain.Event:2";
constexpr absl::string_view kWriterSourceMetadata = "tsl.util.tfevents_writer";

}  // namespace

TfEventsWriter::TfEventsWriter(absl::string_view file_prefix, Env* env)
    : env_(env), file_prefix_(file_prefix) {
  CHECK(env_ != nullptr);
}

TfEventsWriter::~TfEventsWriter() { Close().IgnoreError(); }

absl::Status TfEventsWriter::Init(absl::string_view suffix) {
  file_suffix_ = std::string(suffix);
  return InitIfNeeded();
}

absl::Status TfEventsWriter::InitIfNeeded() {
  if (recordio_writer_ != nullptr) {
    CHECK(!filename_.empty());
    absl::Status exists = env_->FileExists(filename_);
    if (exists.ok()) {
      return absl::OkStatus();
    }
    if (!absl::IsNotFound(exists)) {
      return exists;
    }
    if (num_outstanding_events_ > 0) {
      LOG(WARNING) << "Re-initialization, attempting to open a new file, "
                   << num_outstanding_events_ << " events will be lost.";
    }
  }

  absl::Time now = absl::FromUnixMicros(env_->NowMicros());
  int64_t time_in_seconds = absl::ToUnixSeconds(now);
  std::string new_filename = absl::StrFormat(
      "%s.out.tfevents.%010lld.%s%s", file_prefix_,
      static_cast<long long>(time_in_seconds), port::Hostname(), file_suffix_);
  if (new_filename == filename_) {
    // Avoid colliding with the previous file if re-opening in the same second.
    ++time_in_seconds;
    new_filename = absl::StrFormat("%s.out.tfevents.%010lld.%s%s", file_prefix_,
                                   static_cast<long long>(time_in_seconds),
                                   port::Hostname(), file_suffix_);
  }

  // Reset writer before file so its destructor can flush if needed.
  recordio_writer_.reset();
  recordio_file_.reset();
  num_outstanding_events_ = 0;
  filename_.clear();

  std::unique_ptr<WritableFile> new_file;
  ABSL_RETURN_IF_ERROR(env_->NewWritableFile(new_filename, &new_file));

  filename_ = std::move(new_filename);
  recordio_file_ = std::move(new_file);
  recordio_writer_ = std::make_unique<io::RecordWriter>(recordio_file_.get());
  VLOG(1) << "Successfully opened events file: " << filename_;

  TfEvent header;
  header.set_wall_time(static_cast<double>(time_in_seconds));
  header.set_file_version(kFileVersion);
  header.mutable_source_metadata()->set_writer(kWriterSourceMetadata);

  absl::Status status = WriteRecord(header.SerializeAsString());
  if (status.ok()) {
    status = Flush();
  }
  if (!status.ok()) {
    recordio_writer_.reset();
    recordio_file_.reset();
    num_outstanding_events_ = 0;
    filename_.clear();
  }
  return status;
}

absl::Status TfEventsWriter::WriteScalar(absl::Time wall_time, int64_t step,
                                         absl::string_view tag, float value) {
  if (recordio_writer_ == nullptr) {
    ABSL_RETURN_IF_ERROR(InitIfNeeded());
  }
  TfEvent event;
  event.set_wall_time(absl::ToDoubleSeconds(wall_time - absl::UnixEpoch()));
  event.set_step(step);
  TfEvent::Summary::Value* summary_value = event.mutable_summary()->add_value();
  summary_value->set_tag(tag);
  summary_value->set_simple_value(value);
  return WriteRecord(event.SerializeAsString());
}

absl::Status TfEventsWriter::WriteRecord(absl::string_view serialized_event) {
  ABSL_RETURN_IF_ERROR(recordio_writer_->WriteRecord(serialized_event));
  ++num_outstanding_events_;
  return absl::OkStatus();
}

absl::Status TfEventsWriter::Flush() {
  if (num_outstanding_events_ == 0) {
    return absl::OkStatus();
  }
  CHECK(recordio_writer_ != nullptr);
  CHECK(recordio_file_ != nullptr);
  ABSL_RETURN_IF_ERROR(recordio_writer_->Flush());
  ABSL_RETURN_IF_ERROR(recordio_file_->Sync());
  VLOG(1) << "Wrote " << num_outstanding_events_ << " events to disk.";
  num_outstanding_events_ = 0;
  return absl::OkStatus();
}

absl::Status TfEventsWriter::Close() {
  absl::Status status = Flush();
  if (recordio_writer_ != nullptr) {
    absl::Status writer_close_status = recordio_writer_->Close();
    if (status.ok()) {
      status = writer_close_status;
    }
    recordio_writer_.reset();
  }
  if (recordio_file_ != nullptr) {
    absl::Status file_close_status = recordio_file_->Close();
    if (status.ok()) {
      status = file_close_status;
    }
    recordio_file_.reset();
  }
  num_outstanding_events_ = 0;
  return status;
}

}  // namespace tsl
