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

#ifndef XLA_TESTS_AOT_COMPATIBILITY_CPU_CPU_AOT_TEST_LIB_H_
#define XLA_TESTS_AOT_COMPATIBILITY_CPU_CPU_AOT_TEST_LIB_H_

#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tsl/platform/test.h"

namespace xla::aot_compatibility {

// Parameterized CPU AOT compatibility test fixture that pins compilation to a
// 4-device x86_64 Haswell CPU topology so every x86_64 host produces identical
// target metadata and portable artifacts.
class CpuAotCompatibilityTest : public AotCompatibilityTest {
 public:
  explicit CpuAotCompatibilityTest(AotTestParam param);
};

// Test parameters for the two suites every CPU AOT test target instantiates.
// `target_base` is the target name without the "_cpu" suffix, e.g.
// "fft_aot_test".
std::vector<AotTestParam> CpuBackwardsCompatibilityParams(
    absl::string_view target_base);
std::vector<AotTestParam> CpuGoldenFileVerificationParams(
    absl::string_view target_base);

std::string AotTestParamName(
    const ::testing::TestParamInfo<AotTestParam>& info);

}  // namespace xla::aot_compatibility

#endif  // XLA_TESTS_AOT_COMPATIBILITY_CPU_CPU_AOT_TEST_LIB_H_
