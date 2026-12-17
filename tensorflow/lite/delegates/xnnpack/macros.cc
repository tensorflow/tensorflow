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

#include <cstdarg>
#include <cstdio>

#include "tensorflow/lite/minimal_logging.h"

namespace tflite {
namespace xnnpack {
namespace internal {

void LogCheckFailure(const char* file, int line, const char* format, ...) {
  char msg[XNNPACK_LOG_LIMIT] = {0};
  const int bytes = snprintf(msg, XNNPACK_LOG_LIMIT, "%s:%d: ", file, line);
  // snprintf returns a negative value on an error, and XNNPACK_LOG_LIMIT or
  // more when the prefix alone fills the buffer. The message is only appended
  // when there is room for it.
  if (bytes >= 0 && bytes < XNNPACK_LOG_LIMIT) {
    va_list args;
    va_start(args, format);
    vsnprintf(msg + bytes, XNNPACK_LOG_LIMIT - bytes, format, args);
    va_end(args);
  }
  // msg is already formatted, so it must not be used as the format string.
  TFLITE_LOG_PROD(tflite::TFLITE_LOG_ERROR, "%s", msg);
}

}  // namespace internal
}  // namespace xnnpack
}  // namespace tflite
