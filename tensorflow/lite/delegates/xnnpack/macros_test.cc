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
#include "tensorflow/lite/delegates/xnnpack/macros.h"

#include <cstdlib>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace tflite::xnnpack {
namespace {

using testing::HasSubstr;
using testing::Not;

bool ReturnCheckWithMessage(bool ok, int value, int* line) {
  *line = __LINE__ + 1;
  XNNPACK_RETURN_CHECK(ok, "value %d is not %s", value, "accepted");
  return true;
}

bool ReturnCheckWithoutMessage(bool ok) {
  XNNPACK_RETURN_CHECK(ok);
  return true;
}

bool ReturnCheckWithPercentSigns(bool ok) {
  XNNPACK_RETURN_CHECK(ok, "%s is at 100%%", "%d");
  return true;
}

TEST(MacrosTest, ReturnCheckPassesWithoutLogging) {
  int line = 0;
  testing::internal::CaptureStderr();
  const bool result = ReturnCheckWithMessage(true, 7, &line);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_TRUE(result);
  EXPECT_THAT(log, Not(HasSubstr("macros_test.cc")));
}

TEST(MacrosTest, ReturnCheckLogsFileLineAndMessage) {
  int line = 0;
  testing::internal::CaptureStderr();
  const bool result = ReturnCheckWithMessage(false, 7, &line);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(result);
  EXPECT_THAT(log, HasSubstr("macros_test.cc:" + std::to_string(line) +
                             ": value 7 is not accepted"));
}

TEST(MacrosTest, ReturnCheckWithoutMessageDoesNotLog) {
  testing::internal::CaptureStderr();
  const bool result = ReturnCheckWithoutMessage(false);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(result);
  EXPECT_THAT(log, Not(HasSubstr("macros_test.cc")));
}

// The formatted message is logged as it is: a '%' in it does not start a
// conversion specification.
TEST(MacrosTest, ReturnCheckLogsPercentSignsLiterally) {
  testing::internal::CaptureStderr();
  const bool result = ReturnCheckWithPercentSigns(false);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(result);
  EXPECT_THAT(log, HasSubstr(": %d is at 100%"));
}

// A file name that fills the whole message buffer leaves no room for the
// message. The file name is logged truncated and the message is dropped.
TEST(MacrosTest, LogCheckFailureTruncatesOverlongFileName) {
  const std::string file(XNNPACK_LOG_LIMIT + 16, 'f');
  testing::internal::CaptureStderr();
  internal::LogCheckFailure(file.c_str(), 1, "dropped %d", 2);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_THAT(log, HasSubstr(std::string(XNNPACK_LOG_LIMIT - 1, 'f')));
  EXPECT_THAT(log, Not(HasSubstr("dropped")));
}

TEST(MacrosTest, AbortCheckPassesWhenTrue) {
  XNNPACK_ABORT_CHECK(true, "unused %d", 1);
}

#if GTEST_HAS_DEATH_TEST
TEST(MacrosDeathTest, AbortCheckLogsFileLineAndMessageThenAborts) {
  EXPECT_DEATH(XNNPACK_ABORT_CHECK(false, "fatal value %d", 3),
               "macros_test\\.cc:[0-9]+: fatal value 3");
}
#endif  // GTEST_HAS_DEATH_TEST

}  // namespace
}  // namespace tflite::xnnpack
