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

#include "xla/backends/gpu/codegen/triton/triton_build_config.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/triton_version.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(TritonBuildConfigTest, VersionAndSupportMatchBuildFlag) {
  const se::GpuComputeCapability ampere(se::CudaComputeCapability::Ampere());
  if (IsTritonEnabledInBuild()) {
    EXPECT_THAT(GetTritonVersion(), Not(IsEmpty()));
    EXPECT_THAT(EnsureTritonSupportsComputeCapability(ampere), IsOk());
  } else {
    EXPECT_THAT(GetTritonVersion(), IsEmpty());
    EXPECT_THAT(EnsureTritonSupportsComputeCapability(ampere),
                StatusIs(absl::StatusCode::kFailedPrecondition));
    mlir::MLIRContext mlir_context;
    EXPECT_THAT(ParseTritonModule("", "fn", "kernel", mlir_context),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

}  // namespace
}  // namespace xla::gpu
