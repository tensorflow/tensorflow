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

#include "xla/hlo/testlib/filecheck_html_report.h"

#include <string>

#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "json/json.h"
#include "xla/hlo/testlib/filecheck_viewer_html.h"
#include "xla/tsl/util/file_toc.h"

namespace xla {
namespace {

constexpr absl::string_view kTemplateDataMarker =
    "/*__FILECHECK_DATA__*/null/*__END_FILECHECK_DATA__*/";

}  // namespace

std::string RenderFileCheckHtmlReport(absl::string_view test_name,
                                      absl::string_view pattern,
                                      absl::string_view input,
                                      absl::string_view stderr_output) {
  const FileToc* toc = filecheck_viewer_html_create();
  absl::string_view html_template(toc[0].data, toc[0].size);

  Json::Value payload(Json::objectValue);
  payload["testName"] = std::string(test_name);
  payload["pattern"] = std::string(pattern);
  payload["input"] = std::string(input);
  payload["stderr"] = std::string(stderr_output);
  Json::StreamWriterBuilder writer_builder;
  writer_builder["indentation"] = "";
  // Escape "<" and ">" as JSON unicode escapes because this JSON is embedded
  // directly inside an inline <script> tag. This neutralizes "</script",
  // "<!--", and "<script" (which can otherwise break HTML5 script tokenization)
  // while remaining valid JSON and JavaScript.
  std::string json_payload =
      absl::StrReplaceAll(Json::writeString(writer_builder, payload),
                          {{"<", "\\u003c"}, {">", "\\u003e"}});
  return absl::StrReplaceAll(html_template,
                             {{kTemplateDataMarker, json_payload}});
}

}  // namespace xla
