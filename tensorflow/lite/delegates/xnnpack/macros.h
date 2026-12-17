/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_DELEGATES_XNNPACK_MACROS_H_
#define TENSORFLOW_LITE_DELEGATES_XNNPACK_MACROS_H_

#include <cstdlib>

#define XNNPACK_LOG_LIMIT 4048

namespace tflite {
namespace xnnpack {
namespace internal {

// Logs "<file>:<line>: <formatted message>" as an error. Shared by the check
// macros below so that the formatting is not expanded at every check.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
void LogCheckFailure(const char* file, int line, const char* format, ...);

}  // namespace internal
}  // namespace xnnpack
}  // namespace tflite

#define XNNPACK_ABORT_CHECK(TEST, ...)                                 \
  do {                                                                 \
    if (!(TEST)) {                                                     \
      ::tflite::xnnpack::internal::LogCheckFailure(__FILE__, __LINE__, \
                                                   "" __VA_ARGS__);    \
      std::abort();                                                    \
    }                                                                  \
  } while (0)

#define XNNPACK_VAR_ARG_HEAD(FIRST, ...) FIRST

#define XNNPACK_RETURN_CHECK(TEST, ...)                                  \
  do {                                                                   \
    if (!(TEST)) {                                                       \
      if (sizeof(XNNPACK_VAR_ARG_HEAD("" __VA_ARGS__)) > sizeof("")) {   \
        ::tflite::xnnpack::internal::LogCheckFailure(__FILE__, __LINE__, \
                                                     "" __VA_ARGS__);    \
      }                                                                  \
      return false;                                                      \
    }                                                                    \
  } while (0)

#endif  // TENSORFLOW_LITE_DELEGATES_XNNPACK_MACROS_H_
