/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/testlib/filecheck.h"

#include <algorithm>
#include <cstdlib>
#include <string>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/hlo/testlib/filecheck_html_report.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/resource_loader.h"
#include "xla/tsl/platform/subprocess.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace {

int FindNextTestOutputIndex(const ::testing::TestInfo* info) {
  if (info == nullptr || info->result() == nullptr) {
    return 1;
  }
  const ::testing::TestResult* result = info->result();
  int max_index = 0;
  for (int i = 0; i < result->test_property_count(); ++i) {
    absl::string_view key = result->GetTestProperty(i).key();
    int index = 0;
    if (absl::ConsumePrefix(&key, "test_output") &&
        absl::SimpleAtoi(key, &index)) {
      max_index = std::max(max_index, index);
    }
  }
  return max_index + 1;
}

void WriteFileCheckHtmlArtifact(tsl::Env* env, absl::string_view outputs_dir,
                                const std::string& pattern_file,
                                absl::string_view input,
                                absl::string_view stderr_output) {
  std::string pattern_contents;
  if (absl::Status status =
          tsl::ReadFileToString(env, pattern_file, &pattern_contents);
      !status.ok()) {
    LOG(WARNING) << "Failed to read FileCheck pattern file " << pattern_file
                 << " for HTML failure report: " << status;
    return;
  }

  const ::testing::TestInfo* info =
      ::testing::UnitTest::GetInstance()->current_test_info();
  std::string test_name = "filecheck";
  std::string file_stem = "filecheck_failure";
  if (info != nullptr) {
    test_name = absl::StrCat(info->test_suite_name(), ".", info->name());
    file_stem = absl::StrReplaceAll(
        absl::StrCat(info->test_suite_name(), "_", info->name(), "_filecheck"),
        {{"/", "_"}, {" ", "_"}});
  }

  std::string html = RenderFileCheckHtmlReport(test_name, pattern_contents,
                                               input, stderr_output);

  int output_index = FindNextTestOutputIndex(info);
  std::string rel_path = absl::StrCat(file_stem, "_", output_index, ".html");
  std::string full_path = tsl::io::JoinPath(outputs_dir, rel_path);
  if (absl::Status write_status = tsl::WriteStringToFile(env, full_path, html);
      write_status.ok()) {
    ::testing::Test::RecordProperty(absl::StrCat("test_output", output_index),
                                    rel_path);
    LOG(ERROR) << "Wrote FileCheck HTML failure report to " << full_path;
  } else {
    LOG(WARNING) << "Failed to write FileCheck HTML report: " << write_status;
  }
}

}  // namespace

absl::StatusOr<bool> RunFileCheck(
    const std::string& input, absl::string_view pattern,
    absl::Span<const absl::string_view> additional_check_prefixes) {
  // Generate an input file for the FileCheck pattern.
  std::string pattern_path;
  auto env = tsl::Env::Default();
  if (!env->LocalTempFilename(&pattern_path)) {
    return absl::InternalError("couldn't get a pattern file name");
  }
  ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(env, pattern_path, pattern));
  VLOG(3) << "input: " << input;
  return RunFileCheckWithPatternFile(input, pattern_path,
                                     additional_check_prefixes);
}

absl::StatusOr<bool> RunFileCheckWithPatternFile(
    const std::string& input, const std::string& pattern_file,
    absl::Span<const absl::string_view> additional_check_prefixes) {
  // Invoke FileCheck to check whether input matches `pattern`.
  std::string binary_name = "FileCheck";
  tsl::io::AppendDotExeIfWindows(binary_name);
  std::string file_check_path = tsl::GetDataDependencyFilepath(
      tsl::kIsOpenSource
          ? tsl::io::JoinPath("external", "llvm-project", "llvm", binary_name)
          : tsl::io::JoinPath("llvm", "llvm-project", "llvm", binary_name));

  std::string check_prefixes = "--check-prefixes=CHECK";
  for (const absl::string_view& prefix : additional_check_prefixes) {
    absl::StrAppend(&check_prefixes, ",", prefix);
  }

  tsl::SubProcess file_check_process;
  file_check_process.SetProgram(
      file_check_path,
      {file_check_path, "-v", "-dump-input=fail", "--dump-input-filter=all",
       check_prefixes, "--allow-unused-prefixes", pattern_file});
  file_check_process.SetChannelAction(tsl::CHAN_STDIN, tsl::ACTION_PIPE);
  file_check_process.SetChannelAction(tsl::CHAN_STDERR, tsl::ACTION_PIPE);
  if (!file_check_process.Start()) {
    return absl::InternalError("couldn't start FileCheck at " +
                               file_check_path);
  }

  std::string standard_error;
  int exit_status = file_check_process.Communicate(
      /*stdin_input=*/&input, /*stdout_output=*/nullptr,
      /*stderr_output=*/&standard_error);

  // FileCheck returns 0 when the inputs match. If matching failed, log
  // the error message generated by FileCheck and the inputs.
  bool succeeded = (exit_status == 0);
  auto env = tsl::Env::Default();
  if (!succeeded) {
    LOG(ERROR) << "Tried to execute FileCheck at " << file_check_path;
    if (!env->FileExists(file_check_path).ok()) {
      LOG(ERROR) << "NOTE: FileCheck binary does not exist!";
    }

    // Log at ERROR level so these show up even if you don't pass --logtostderr.
    LOG(ERROR) << "FileCheck input was:\n" << input;
    LOG(ERROR) << "FileCheck stderr:\n" << standard_error;

    if (absl::string_view outputs_dir = absl::NullSafeStringView(
            std::getenv("TEST_UNDECLARED_OUTPUTS_DIR"));
        !outputs_dir.empty()) {
      WriteFileCheckHtmlArtifact(env, outputs_dir, pattern_file, input,
                                 standard_error);
    }
  } else if (!standard_error.empty()) {
    LOG(INFO) << "FileCheck input was:\n" << input;
    LOG(INFO) << "FileCheck stderr:\n" << standard_error;
  }
  return succeeded;
}

}  // namespace xla
