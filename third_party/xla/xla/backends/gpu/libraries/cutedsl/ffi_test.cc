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

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/ffi/type_registry.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/path.h"

extern "C" {
__attribute__((weak)) XLA_FFI_Error* CuteDSLRT_NvJaxCutlassCallExecute_v3(
    XLA_FFI_CallFrame* call_frame);
}

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

class CuteDslCustomCallTest : public HloPjRtGpuTestBase {};

TEST(CuteDslFfiRegistrationTest, RegistersV3HandlersWhenRuntimeExportsThem) {
  if (CuteDSLRT_NvJaxCutlassCallExecute_v3 != nullptr) {
    EXPECT_THAT(
        ffi::TypeRegistry::GetTypeId("CuteDSLRT_NvJaxCutlassCallTypes_v3"),
        IsOk());
    EXPECT_THAT(ffi::FindHandler("CuteDSLRT_NvJaxCutlassCall_v3", "CUDA"),
                IsOk());
    EXPECT_THAT(
        ffi::FindHandler("CuteDSLRT_NvJaxCutlassCallNoCudaGraph_v3", "CUDA"),
        IsOk());
  } else {
    EXPECT_THAT(
        ffi::TypeRegistry::GetTypeId("CuteDSLRT_NvJaxCutlassCallTypes_v3"),
        StatusIs(absl::StatusCode::kInternal));
    EXPECT_THAT(ffi::FindHandler("CuteDSLRT_NvJaxCutlassCall_v3", "CUDA"),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_THAT(
        ffi::FindHandler("CuteDSLRT_NvJaxCutlassCallNoCudaGraph_v3", "CUDA"),
        StatusIs(absl::StatusCode::kNotFound));
  }
}

TEST_F(CuteDslCustomCallTest, RunVectorAdd) {
  std::string hlo_path =
      tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "backends", "gpu",
                        "libraries", "cutedsl", "vector_add.hlo");
  std::string hlo_text;
  ASSERT_OK(tsl::ReadFileToString(tsl::Env::Default(), hlo_path, &hlo_text));

  std::string reference_hlo_text = R"(
    HloModule reference, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}
    ENTRY main {
      a = f32[1024]{0} parameter(0)
      b = f32[1024]{0} parameter(1)
      ROOT add = f32[1024]{0} add(a, b)
    }
  )";

  EXPECT_TRUE(
      RunAndCompareTwoModules(hlo_text, reference_hlo_text, ErrorSpec{0.0}));
}

}  // namespace
}  // namespace xla::gpu
