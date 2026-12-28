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

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

class GpuKernelTilingTest
    : public HloInterpreterReferenceMixin<GpuPjRtCodegenTest> {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = GpuPjRtCodegenTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_autotune_level(0);
    return debug_options;
  }

 protected:
  // Most tests in this file want to skip layout assignment, but a few need it
  // enabled.
  HloModuleConfig ConfigWithLayoutAssignment() {
    HloModuleConfig config;
    config.set_debug_options(GetDebugOptionsForTest());
    return config;
  }

  HloModuleConfig ConfigWithoutLayoutAssignment() {
    HloModuleConfig config;
    auto debug_options = GetDebugOptionsForTest();
    // Disable layout_assignment to use the preassigned layouts.
    debug_options.add_xla_disable_hlo_passes("layout-assignment");
    config.set_debug_options(debug_options);
    return config;
  }

  HloModuleConfig ConfigDisableAutotuning() {
    HloModuleConfig config;
    config.set_debug_options(GetDebugOptionsForTest());
    return config;
  }
};

TEST_F(GpuKernelTilingTest, UnnestedTransposeWithProperDimensionsTiled) {
  const char* const kHloString = R"(
    HloModule unnested_transpose_1

    ENTRY unnested_transpose_1 {
      para0 = f16[48,64]{1,0} parameter(0)
      ROOT t = f16[64,48]{1,0} transpose(para0), dimensions={1,0}
    })";

  // Check that a call to llvm.nvvm.barrier0 is generated.
  //
  // We must enable layout assignment in order for this test to work correctly.
  // AlgebraicSimplifier removes 't'; it's added back by layout assignment,
  // which respects the module's entry computation layout.  But if we don't run
  // layout assignment...well, nobody else adds the transpose back.
  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithLayoutAssignment())
          .value();
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK: call BARRIER()
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK: call BARRIER()
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest,
       NonDefaultLayoutTransposeTiledWithoutLayoutNormalization) {
  const char* const kHloString = R"(
    HloModule non_default_layout_transpose

    ENTRY main {
      p0 = bf16[2,64,48]{1,2,0} parameter(0)
      a = bf16[2,64,48]{1,2,0} abs(p0)
      ROOT t = bf16[2,48,64]{1,2,0} transpose(a), dimensions={0,2,1}
    })";

  HloModuleConfig config = ConfigWithLayoutAssignment();
  config.mutable_debug_options().set_xla_gpu_disable_layout_normalization(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloString, config));

  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK: call BARRIER()
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK: call BARRIER()
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> exec_module,
                       ParseAndReturnVerifiedModule(kHloString, config));
  EXPECT_TRUE(RunAndCompare(std::move(exec_module), ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest, UnnestedTransposeWithSmallDimensionsNotTiled) {
  const char* const kHloString = R"(
    HloModule unnested_transpose_2

    ENTRY unnested_transpose_2 {
      para0 = f16[6,4]{1,0} parameter(0)
      ROOT t = f16[4,6]{1,0} transpose(para0), dimensions={1,0}
    })";

  // Check that a call to llvm.nvvm.barrier0 is not generated.  As in
  // UnnestedTransposeWithProperDimensionsTiled, we must run layout assignment
  // here.
  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithLayoutAssignment())
          .value();
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-NOT: call BARRIER()
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-NOT: call BARRIER()
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-NOT: call BARRIER_ARRIVE(-1)
; CHECK-NOT: call BARRIER_WAIT(-1)
)";
    }
  }
  EXPECT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));
}

TEST_F(GpuKernelTilingTest, UnnestedTransposeC128TypeRun) {
  const char* const kHloString = R"(
    HloModule unnested_transpose_3

    ENTRY unnested_transpose_3 {
      para0 = c128[65,65]{1,0} parameter(0)
      ROOT t = c128[65,65]{1,0} transpose(para0), dimensions={1,0}
    })";

  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithLayoutAssignment())
          .value();
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK: call BARRIER()
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK: call BARRIER()
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest, SimpleFusionWithTransposeTiled) {
  const char* const kHloString = R"(
    HloModule multiple_output_fusion_1
    fused_computation.1 {
      param0 = f32[4,30,56]{2,1,0} parameter(0)
      convert = f16[4,30,56]{2,1,0} convert(param0)
      ROOT t = f16[4,56,30]{2,1,0} transpose(convert), dimensions={0,2,1}
    }

    ENTRY copy_in_fusion_run_without_hlo_passes {
      para0 = f32[4,30,56]{2,1,0} parameter(0)
      ROOT fusion.1 = f16[4,56,30]{2,1,0} fusion(para0), kind=kLoop,
        calls=fused_computation.1
    })";

  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithoutLayoutAssignment())
          .value();

  // Check that a call to llvm.nvvm.barrier0 is generated.
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
; CHECK: }
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest, MultipleOutputFusionWithOnePossibleTransposeTiled) {
  const char* const kHloString = R"(
    HloModule multiple_output_fusion_1
    fused_computation.1 {
      param0 = f16[8,961,65]{2,1,0} parameter(0)
      param1 = f16[8,961,65]{2,1,0} parameter(1)
      t0 = f16[8,65,961]{2,1,0} transpose(param0),dimensions={0,2,1}
      t1 = f16[8,65,961]{2,1,0} transpose(param1), dimensions={0,2,1}
      ROOT tuple1 = (f16[8,65,961]{2,1,0}, f16[8,65,961]{2,1,0})
        tuple(t0, t1)
    }

    ENTRY multiple_output_fusion_1 {
      para0 = f16[8,961,65]{2,1,0} parameter(0)
      para1 = f16[8,961,65]{2,1,0} parameter(1)
      ROOT fusion.1 = (f16[8,65,961]{2,1,0}, f16[8,65,961]{2,1,0})
        fusion(para0,para1), kind=kInput, calls=fused_computation.1
    })";

  // Check that a call to llvm.nvvm.barrier0 is generated by the native
  // transpose emitter.
  HloModuleConfig config = ConfigWithoutLayoutAssignment();
  config.mutable_debug_options().clear_xla_config_assigner_backends();
  config.mutable_debug_options().add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloString, config));
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
; CHECK: }
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest, TransposedInputWithUserReverseNotTiled) {
  const char* const kHloString = R"(
    HloModule FusionTransposeWithReverseNotTiled
    fused_computation.1 {
      arg0 = f32[128,64]{1,0} parameter(0)
      t = f32[64,128]{1,0} transpose(arg0), dimensions={1,0}
      ROOT reverse0 = f32[64,128]{1,0} reverse(t), dimensions={0}
    }

    ENTRY reverse_break_assumption {
      param0 = f32[128,64]{1,0} parameter(0)
      ROOT fusion0 = f32[64,128]{1,0} fusion(param0), kind=kLoop,
        calls=fused_computation.1
    })";

  // Check that a call to llvm.nvvm.barrier0 is not generated.
  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithoutLayoutAssignment())
          .value();
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER()
; CHECK: }
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER()
; CHECK: }
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER_ARRIVE(-1)
; CHECK-NOT: call BARRIER_WAIT(-1)
; CHECK: }
)";
    }
  }
  EXPECT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));
}

TEST_F(GpuKernelTilingTest, TransposedInputWithUserBitcastNotTiled) {
  const char* const kHloString = R"(
    HloModule TransposedInputWithUserBitcast

    fused_computation {
      param_0 = f32[20,20]{1,0} parameter(0)
      ROOT bitcast = f32[20,20]{0,1} bitcast(param_0)
    }

    ENTRY kernel_entry {
      parameter.0 = f32[20,20]{1,0} parameter(0)
      ROOT fusion = f32[20,20]{0,1} fusion(parameter.0),
        kind=kLoop, calls=fused_computation
    })";

  // Check that a call to llvm.nvvm.barrier0 is not generated.
  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithoutLayoutAssignment())
          .value();
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER()
; CHECK: }
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER()
; CHECK: }
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK-NOT: call BARRIER_ARRIVE(-1)
; CHECK-NOT: call BARRIER_WAIT(-1)
; CHECK: }
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0}));
}

TEST_F(GpuKernelTilingTest, TransposedInputWithoutUnsafeUseTiled) {
  const char* const kHloString = R"(
    HloModule TwoTransposedInputs

    fused_computation {
      param_0 = f32[16,16]{1,0} parameter(0)
      param_1 = f32[16,16]{1,0} parameter(1)
      s = f32[16,16]{1,0} exponential(param_0)
      t = f32[16,16]{1,0} transpose(param_1), dimensions={1,0}
      ROOT tuple = (f32[16,16]{1,0}, f32[16,16]{1,0}) tuple(s, t)
    }

    ENTRY kernel_entry {
      parameter.0 = f32[16,16]{1,0} parameter(0)
      parameter.1 = f32[16,16]{1,0} parameter(1)
      ROOT fusion = (f32[16,16]{1,0}, f32[16,16]{1,0})
        fusion(parameter.0, parameter.1),
        kind=kInput, calls=fused_computation
    })";

  // Check that a call to llvm.nvvm.barrier0 is generated by the native
  // transpose emitter.
  HloModuleConfig config = ConfigWithoutLayoutAssignment();
  config.mutable_debug_options().clear_xla_config_assigner_backends();
  config.mutable_debug_options().add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloString, config));
  const auto* rcc =
      device_description().gpu_compute_capability().rocm_compute_capability();
  std::string expected_ir;
  if (rcc == nullptr) {
    expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
  } else {
    if (rcc->gfx9_mi100_or_later() || rcc->gfx10_rx69xx() || rcc->gfx11()) {
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER()
; CHECK: }
)";
    } else {
      // -1 stands for workgroup barrier.
      expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @{{[a-z_]*}}fusion
; CHECK: call BARRIER_ARRIVE(-1)
; CHECK: call BARRIER_WAIT(-1)
; CHECK: }
)";
    }
  }
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));
  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.0001}));
}

TEST_F(GpuKernelTilingTest, MofReduceDifferentType) {
  const char* const kHloString = R"(
HloModule module, entry_computation_layout={(f32[128,1024]{1,0})->(f16[128]{0}, f32[128]{0})}

scalar_add_computation_f16 {
  scalar_lhs.0 = f16[] parameter(0)
  scalar_rhs.0 = f16[] parameter(1)
  ROOT add.0 = f16[] add(scalar_lhs.0, scalar_rhs.0)
}

scalar_add_computation {
  scalar_lhs.1 = f32[] parameter(0)
  scalar_rhs.1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(scalar_lhs.1, scalar_rhs.1)
}

fused_computation {
  param_0.2 = f32[128,1024]{1,0} parameter(0)
  p16.1 = f16[128,1024]{1,0} convert(param_0.2)
  c16_1 = f16[] constant(0)
  r0.1 = f16[128]{0} reduce(p16.1, c16_1), dimensions={1}, to_apply=scalar_add_computation_f16
  c32_1 = f32[] constant(0)
  r1.1 = f32[128]{0} reduce(param_0.2, c32_1), dimensions={1}, to_apply=scalar_add_computation
  ROOT tuple = (f16[128]{0}, f32[128]{0}) tuple(r0.1, r1.1)
}

ENTRY entry {
  p = f32[128,1024]{1,0} parameter(0)
  ROOT fusion = (f16[128]{0}, f32[128]{0}) fusion(p), kind=kInput, calls=fused_computation
})";
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{1.0e-3, 1.0e-3}));
}

TEST_F(GpuKernelTilingTest, ColumnReductionWithLayoutChangeTiled) {
  const char* const kHloString = R"(
    HloModule reduce_with_layout_change
    reduction0 {
      x0 = f32[] parameter(0)
      y0 = f32[] parameter(1)
      ROOT add0 = f32[] add(x0, y0)
    }

    ENTRY kernel_entry {
      arg0 = f32[4,32,32,16,12,12,3,3]{2,3,5,4,0,7,6,1}  parameter(0)
      constant0 = f32[] constant(0)
      ROOT reduce0 = f32[4,32,16,12,12]{4,3,2,1,0} reduce(arg0, constant0),
        dimensions={1,6,7}, to_apply=reduction0
    })";

  // Check that the kernel is tiled by looking for llvm.nvvm.atomic.
  auto hlo_module =
      ParseAndReturnVerifiedModule(kHloString, ConfigWithoutLayoutAssignment())
          .value();
  const char* expected_ir = R"(
; CHECK-LABEL: define KERNEL_ANNOTATION @
; CHECK: store float %{{.*}}, ptr addrspace(1)
; CHECK: }
)";
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               MakePlatformSpecificLlvm(expected_ir),
                               /*match_optimized_ir=*/true));

  // Check that the kernel runs correctly.
  EXPECT_TRUE(RunAndCompare(kHloString, ErrorSpec{0.001}));
}

TEST_F(GpuKernelTilingTest, Hlo021CopyNoOobAccess) {
  const char* const kHloString = R"(
HloModule primitive_computation_svd.38

%fused_computation (param_0.7: f32[841,3], param_1.10: pred[3]) -> f32[3,841] {
  %param_1.10 = pred[3]{0} parameter(1)
  %broadcast.7 = pred[3,841]{1,0} broadcast(pred[3]{0} %param_1.10), dimensions={0}
  %param_0.7 = f32[841,3]{1,0} parameter(0)
  %transpose = f32[3,841]{1,0} transpose(f32[841,3]{1,0} %param_0.7), dimensions={1,0}
  %constant_1 = f32[] constant(nan)
  %broadcast.6 = f32[3,841]{1,0} broadcast(f32[] %constant_1), dimensions={}
  ROOT %select.0 = f32[3,841]{1,0} select(pred[3,841]{1,0} %broadcast.7, f32[3,841]{1,0} %transpose, f32[3,841]{1,0} %broadcast.6)
}

ENTRY %primitive_computation_svd.38 (constant_5: f32[841,3], fusion.3: pred[3]) -> f32[3,841] {
  %constant_5 = f32[841,3]{1,0} parameter(0)
  %fusion.3 = pred[3]{0} parameter(1)
  ROOT %fusion = f32[3,841]{1,0} fusion(f32[841,3]{1,0} %constant_5, pred[3]{0} %fusion.3), kind=kLoop, calls=%fused_computation
}
  )";

  // Test against the OOB read due to a ptxas bug.
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloString, ErrorSpec{0.001}));
}

TEST_F(GpuKernelTilingTest, LargeRowReduction) {
  const char* kHlo = R"(
HloModule Test
reduceOp {
  X = s32[] parameter(1)
  Y = s32[] parameter(0)
  ROOT Z = s32[] maximum(X, Y)
}
ENTRY RowLargeReduce {
  A = s32[262144]{0} parameter(0)
  B = s32[262144,262144]{1,0} broadcast(A), dimensions={0}
  I = s32[262144,262144]{1,0} iota(), iota_dimension=1
  Z = s32[262144,262144]{1,0} add(B, I)
  BB = s32[262144,512,512]{2,1,0} reshape(Z)
  CC = s32[] constant(0)
  ROOT R = s32[262144,512]{1,0} reduce(BB, CC), dimensions={2}, to_apply=reduceOp
})";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  EXPECT_TRUE(Run(std::move(hlo_module), /*run_hlo_passes*/ true));
}

TEST_F(GpuKernelTilingTest, LargeRowReductionNonMultipleOf2) {
  const char* kHlo = R"(
HloModule Test
reduceOp {
  X = s32[] parameter(1)
  Y = s32[] parameter(0)
  ROOT Z = s32[] maximum(X, Y)
}
ENTRY RowLargeReduce {
  A = s32[762145]{0} parameter(0)
  B = s32[762145,776223]{1,0} broadcast(A), dimensions={0}
  I = s32[762145,776223]{1,0} iota(), iota_dimension=1
  Z = s32[762145,776223]{1,0} add(B, I)
  BB = s32[762145,999,777]{2,1,0} reshape(B)
  CC = s32[] constant(0)
  R = s32[762145,999]{1,0} reduce(BB, CC), dimensions={2}, to_apply=reduceOp
  ROOT O = s16[762145,999] convert(R)
})";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  EXPECT_TRUE(Run(std::move(hlo_module), /*run_hlo_passes*/ true));
}

TEST_F(GpuKernelTilingTest, MultiRowLargeReduce) {
  const char* kHlo = R"(
HloModule Test
reduceOp {
  X = s32[] parameter(1)
  Y = s32[] parameter(0)
  ROOT Z = s32[] maximum(X, Y)
}
ENTRY MultiRowLargeReduce {
  A = s32[262144]{0} parameter(0)
  B = s32[262144,262144]{1,0} broadcast(A), dimensions={0}
  I = s32[262144,262144]{1,0} iota(), iota_dimension=1
  Z = s32[262144,262144]{1,0} add(B, I)
  BB = s32[262144,4096,64]{2,1,0} reshape(Z)
  CC = s32[] constant(0)
  R = s32[262144,4096]{1,0} reduce(BB, CC), dimensions={2}, to_apply=reduceOp
  ROOT O = s16[262144,4096]{1,0} convert(R)
})";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  EXPECT_TRUE(Run(std::move(hlo_module), /*run_hlo_passes*/ true));
}

TEST_F(GpuKernelTilingTest, MultiRowLargeReduceNonMultipleOf2) {
  const char* kHlo = R"(
HloModule Test
reduceOp {
  X = s32[] parameter(1)
  Y = s32[] parameter(0)
  ROOT Z = s32[] maximum(X, Y)
}
ENTRY MultiRowLargeReduce {
  A = s32[762145]{0} parameter(0)
  B = s32[762145,63936]{1,0} broadcast(A), dimensions={0}
  I = s32[762145,63936]{1,0} iota(), iota_dimension=1
  Z = s32[762145,63936]{1,0} add(B, I)
  BB = s32[762145,999,64]{2,1,0} reshape(B)
  CC = s32[] constant(0)
  ROOT R = s32[762145,999]{1,0} reduce(BB, CC), dimensions={2}, to_apply=reduceOp
})";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  EXPECT_OK(CompileToExecutable(std::move(hlo_module), true));
}

TEST_F(GpuKernelTilingTest, LargeLoopFusion) {
  const char* kHlo = R"(
HloModule Test
ENTRY LargeLoop {
  C = bf16[] constant(0)
  ROOT B = bf16[80,7,8192,8192]{3,2,1,0} broadcast(C), dimensions={}
})";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  EXPECT_OK(CompileToExecutable(std::move(hlo_module), true));
}

TEST_F(GpuKernelTilingTest, ReductionInputTooLarge) {
  const char* const kHlo = R"(
  HloModule RowReduce

  Sum {
    x.1 = f32[] parameter(0)
    y.1 = f32[] parameter(1)
    ROOT add.1 = f32[] add(x.1, y.1)
  }

  ENTRY reduce.1 {
    parameter = f32[1048576,1048576,1024,1024] parameter(0)
    init_value = f32[] constant(0)
    ROOT reduce = f32[1048576,1048576,1024] reduce(parameter, init_value), dimensions={3}, to_apply=Sum
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(
                                            kHlo, ConfigDisableAutotuning()));
  absl::Status status =
      CompileToExecutable(std::move(hlo_module), true).status();

  std::string platform_name =
      xla::PlatformUtil::CanonicalPlatformName("gpu").value();
  if (platform_name == "sycl") {
    EXPECT_OK(status);
  } else {
    EXPECT_THAT(
        status.message(),
        ::testing::ContainsRegex(
            "Kernel '.*' launch needs more blocks "
            "[(].*, 65535, [0-9]+[)] "
            "than allowed by hardware [(]2147483647, 65535, [0-9]+[)]"));
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
