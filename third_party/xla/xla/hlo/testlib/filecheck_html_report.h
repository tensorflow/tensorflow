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

#ifndef XLA_HLO_TESTLIB_FILECHECK_HTML_REPORT_H_
#define XLA_HLO_TESTLIB_FILECHECK_HTML_REPORT_H_

#include <string>

#include "absl/strings/string_view.h"

namespace xla {

// Renders a self-contained HTML FileCheck failure viewer populated with the
// given test name, CHECK pattern, input, and FileCheck stderr output.
std::string RenderFileCheckHtmlReport(absl::string_view test_name,
                                      absl::string_view pattern,
                                      absl::string_view input,
                                      absl::string_view stderr_output);

}  // namespace xla

#endif  // XLA_HLO_TESTLIB_FILECHECK_HTML_REPORT_H_
