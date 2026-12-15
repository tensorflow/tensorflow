/* Copyright 2018 The OpenXLA Authors.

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
#include <utility>

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/substitute.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/debug_options_flags.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

class GpuUnrollingTest : public GpuPjRtCodegenTest {};

const char* const kAddModule = R"(
    HloModule test_module

    fused_computation {
      p0.param_0 = f32[20000,20000]{1,0} parameter(0)
      p1.param_1 = f32[20000,20000]{1,0} parameter(1)
      ROOT add = f32[20000,20000] add(p0.param_0, p1.param_1)
    }

    ENTRY BroadcastIntoAdd {
      p0 = f32[20000,20000]{1,0} parameter(0)
      p1 = f32[20000,20000]{1,0} parameter(1)
      ROOT fusion = f32[20000,20000]{1,0} fusion(p0, p1), kind=kLoop, calls=fused_computation
    })";

int GetExpectedUnrollFactor(
    const stream_executor::DeviceDescription& device_description) {
  // The default unrolling factor is 4 (128 bit vector loads and stores), but
  // CUDA 12.9+ supports 256 bit wide vector loads and stores on Blackwell and
  // newer hardware, therefore we expect an unrolling factor of 8.
  if (device_description.cuda_compute_capability().IsAtLeastBlackwell() &&
      device_description.compile_time_toolkit_version() >=
          stream_executor::SemanticVersion(12, 9, 0)) {
    return 8;
  }
  return 4;
}

TEST_F(GpuUnrollingTest, UnrollDefaultTimes) {
  HloModuleConfig config;
  auto debug_options = GetDebugOptionsFromFlags();
  config.set_debug_options(debug_options);
  auto hlo_module = ParseAndReturnVerifiedModule(kAddModule, config).value();

  EXPECT_OK(CompileAndVerifyIr(
      std::move(hlo_module),
      absl::Substitute(MakePlatformSpecificLlvm(R"(
; CHECK-LABEL: @wrapped_add
; CHECK-NOT: load float
; CHECK-NOT: store float
; CHECK: load <$0 x float>
; CHECK: load <4 x float>
; CHECK: STORE_v$0FLOAT
      )"),
                       GetExpectedUnrollFactor(device_description())),
      /*match_optimized_ir=*/true));
}

TEST_F(GpuUnrollingTest, UnrollUnfusedAdd) {
  HloModuleConfig config;
  auto debug_options = GpuPjRtCodegenTest::GetDebugOptionsForTest();
  config.set_debug_options(debug_options);

  const char* const kUnfusedAddModule = R"(
    HloModule test_module
    ENTRY AddFunc {
      p0 = f32[20000,20000]{1,0} parameter(0)
      p1 = f32[20000,20000]{1,0} parameter(1)
      ROOT add = f32[20000,20000]{1,0} add(p0, p1)
    })";
  auto hlo_module =
      ParseAndReturnVerifiedModule(kUnfusedAddModule, config).value();

  EXPECT_OK(CompileAndVerifyIr(
      std::move(hlo_module),
      absl::Substitute(MakePlatformSpecificLlvm(R"(
; CHECK-LABEL: @wrapped_add
; CHECK-NOT: load float
; CHECK-NOT: store float
; CHECK: load <$0 x float>
; CHECK: load <4 x float>
; CHECK: STORE_v$0FLOAT
  )"),
                       GetExpectedUnrollFactor(device_description())),
      /*match_optimized_ir=*/true));
}

TEST_F(GpuUnrollingTest, UnrollUnfusedSine) {
  HloModuleConfig config;
  auto debug_options = GpuPjRtCodegenTest::GetDebugOptionsForTest();
  config.set_debug_options(debug_options);

  const char* const kUnfusedAddModule = R"(
    HloModule test_module

    ENTRY SineFunc {
      p0 = f32[1600000]{0} parameter(0)
      ROOT s = f32[1600000]{0} sine(p0)
    })";
  auto hlo_module =
      ParseAndReturnVerifiedModule(kUnfusedAddModule, config).value();

  const int unroll = GetExpectedUnrollFactor(device_description());
  const std::string store_pattern =
      IsBuiltWithOneAPI()
          ? absl::Substitute("@llvm.spv.store.v$0f32.p1(<$0 x float>", unroll)
          : absl::Substitute("store <$0 x {{(float|i32)}}>", unroll);

  EXPECT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               absl::Substitute(R"(
; CHECK: load <$0 x float>
; CHECK-NOT: load <$0 x float>
; CHECK: $1
      )",
                                                unroll, store_pattern),
                               /*match_optimized_ir=*/true));
}

TEST_F(GpuUnrollingTest, UnrollMultiOutputFusion) {
  HloModuleConfig config;
  auto debug_options = GpuPjRtCodegenTest::GetDebugOptionsForTest();
  // Disable layout assignment for this test.  Layout assignment does not expect
  // fusions to be present, and so it does the wrong thing.
  debug_options.add_xla_disable_hlo_passes("layout-assignment");
  // Force the native loop emitter to verify its unrolling IR.
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  config.set_debug_options(debug_options);

  const char* const kMultiOutputFusionModule = R"(
    HloModule test_module

    fused_computation {
      p0.param_0 = f32[20000,20000]{1,0} parameter(0)
      p1.param_1 = f32[20000,20000]{1,0} parameter(1)
      add = f32[20000,20000]{1,0} add(p0.param_0, p1.param_1)
      mul = f32[20000,20000]{1,0} multiply(p0.param_0, p1.param_1)
      ROOT tuple = (f32[20000,20000]{1,0}, f32[20000,20000]{1,0}) tuple(add, mul)
    }

    ENTRY BroadcastIntoAdd {
      p0 = f32[20000,20000]{1,0} parameter(0)
      p1 = f32[20000,20000]{1,0} parameter(1)
      ROOT fusion = (f32[20000,20000]{1,0}, f32[20000,20000]{1,0}) fusion(p0, p1), kind=kLoop,
                                                   calls=fused_computation
    })";
  auto hlo_module =
      ParseAndReturnVerifiedModule(kMultiOutputFusionModule, config).value();

  EXPECT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               absl::Substitute(MakePlatformSpecificLlvm(R"(
; CHECK-LABEL: @{{[a-z_]*}}fusion
; CHECK-NOT: load float
; CHECK-NOT: store float
; CHECK: load <4 x float>
; CHECK: load <4 x float>
; CHECK: STORE_v$0FLOAT
; CHECK: STORE_v$0FLOAT
      )"),
                                                4),
                               /*match_optimized_ir=*/true));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
