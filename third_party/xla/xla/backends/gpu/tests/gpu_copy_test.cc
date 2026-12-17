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
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_copy.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

class GpuCopyTest : public HloInterpreterReferenceMixin<GpuPjRtCodegenTest> {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloInterpreterReferenceMixin<
        GpuPjRtCodegenTest>::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_dynamic_slice_table_offsets(
        true);
    return debug_options;
  }

  bool EmitsDynamicSliceCopyThunks() const {
    return SupportsDynamicSliceCopyThunks(device_description());
  }
};

// The GPU backend should not emit a copy kernel for the kCopy instruction in
// this test. Instead, it should generate a CopyThunk which invokes cuMemcpy at
// runtime.
TEST_F(GpuCopyTest, UseMemcpy) {
  HloComputation::Builder builder(TestName());

  Literal literal = LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}});
  HloInstruction* constant = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(literal)));
  builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kCopy, constant));

  std::unique_ptr<HloComputation> computation = builder.Build();

  auto hlo_module = CreateNewVerifiedModule();
  hlo_module->AddEntryComputation(std::move(computation));

  // There should not be any kernel prefixed "copy".
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               "; CHECK-NOT: define void @_copy",
                               /*match_optimized_ir=*/false));
}

TEST_F(GpuCopyTest, CopyTranspose) {
  const char* hlo_text = R"(
    HloModule Test

    ENTRY main {
      a = f32[100,200,300]{2,1,0} parameter(0)
      ROOT b = f32[100,200,300]{2,0,1} copy(a)
    })";
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(GpuCopyTest, FusedTransposeBitcast) {
  const char* hlo_text = R"(
    HloModule Test

    fused_computation {
      param_0 = f32[100,200,300]{2,1,0} parameter(0)
      t = f32[200,100,300]{2,1,0} transpose(param_0), dimensions={1,0,2}
      ROOT b.1 = f32[100,200,300]{2,0,1} bitcast(t)
    }

    ENTRY main {
      a = f32[100,200,300]{2,1,0} parameter(0)
      ROOT wrapped_b = f32[100,200,300]{2,0,1} fusion(a), kind=kLoop, calls=fused_computation
    })";
  // Use RunAndCompareNoHloPasses instead of RunAndCompare as the latter clears
  // layouts before layout assignment, but we need to keep the bitcast layout.
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(GpuCopyTest, UseMemcpyForTrivialStaticSliceFusion) {
  constexpr char hlo_text[] = R"(
    HloModule Test

    wrapped_slice_computation {
      param_0 = f32[8,16]{1,0} parameter(0)
      ROOT slice = f32[3,16]{1,0} slice(param_0),
          slice={[2:5], [0:16]}
    }

    ENTRY main {
      param_0 = f32[8,16]{1,0} parameter(0)
      ROOT wrapped_slice = f32[3,16]{1,0} fusion(param_0),
          kind=kLoop, calls=wrapped_slice_computation
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               "; CHECK-NOT: void @wrapped_slice",
                               /*match_optimized_ir=*/false,
                               /*run_optimization_passes=*/false));
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, ErrorSpec{1e-5, 1e-5}));
}

constexpr char kSliceMemcpyModule[] = R"(
    dynamic_slice {
      p0 = s32[4] parameter(0)
      c1 = s32[] constant(1)
      ROOT slice = s32[1] dynamic-slice(p0, c1), dynamic_slice_sizes={1},
          backend_config={"dynamic_slice_config":
              {"linear":{"byte_offset":"4","byte_stride":"0"}}}
    }

    ENTRY main {
      p0 = s32[4] parameter(0)
      ROOT slice = s32[1] fusion(p0), kind=kLoop, calls=dynamic_slice
    })";

TEST_F(GpuCopyTest, UseMemcpyForDynamicSlice) {
  // This verifies that dynamic slices can be implemented using memcpy in
  // certain conditions.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kSliceMemcpyModule));

  // There should not be a kernel for `dynamic_slice`, except on platforms that
  // emit DS/DUS copy fusions as regular kernels.
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               EmitsDynamicSliceCopyThunks()
                                   ? "; CHECK-NOT: void @slice"
                                   : "; CHECK: void @slice",
                               /*match_optimized_ir=*/false,
                               /*run_optimization_passes=*/false));
  EXPECT_TRUE(
      RunAndCompareNoHloPasses(kSliceMemcpyModule, ErrorSpec{1e-5, 1e-5}));
}

constexpr char kDynamicUpdateSliceModule[] = R"(
    dynamic_update_slice {
      p0 = s32[4] parameter(0)
      p1 = s32[1] parameter(1)
      c1 = s32[] constant(1)
      ROOT update-slice = s32[4] dynamic-update-slice(p0, p1, c1),
          backend_config={"dynamic_slice_config":
              {"linear":{"byte_offset":"4","byte_stride":"0"}}}
    }

    ENTRY main {
      p0 = s32[4] parameter(0)
      p1 = s32[1] parameter(1)
      ROOT updated = s32[4] fusion(p0, p1), kind=kLoop,
          calls=dynamic_update_slice
    })";

TEST_F(GpuCopyTest, UseMemcpyForDynamicUpdateSlice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kDynamicUpdateSliceModule));

  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                               EmitsDynamicSliceCopyThunks()
                                   ? "; CHECK-NOT: void @updated"
                                   : "; CHECK: void @updated",
                               /*match_optimized_ir=*/false,
                               /*run_optimization_passes=*/false));
  EXPECT_TRUE(
      RunAndCompareNoHloPasses(kDynamicUpdateSliceModule, ErrorSpec{0, 0}));
}

constexpr char kDynamicUpdateSliceWithBitcastModule[] = R"(
    dynamic_update_slice {
      p0 = s32[8,8] parameter(0)
      p1 = s32[1,4] parameter(1)
      p2 = s32[] parameter(2)
      bc0 = s32[64] bitcast(p0)
      bc1 = s32[4] bitcast(p1)
      update-slice = s32[64] dynamic-update-slice(bc0, bc1, p2),
          backend_config={"dynamic_slice_config":
              {"loop_index":"0","linear":{"byte_offset":"0","byte_stride":"4"}}}
      ROOT bc = s32[8,8] bitcast(update-slice)
    }

    add {
      p0 = s32[] parameter(0)
      c1 = s32[] constant(1)
      ROOT sum = s32[] add(p0, c1)
    }

    body {
      while_arg = (s32[], s32[8,8], s32[1,4]) parameter(0)
      ivar = s32[] get-tuple-element(while_arg), index=0
      input = s32[8,8] get-tuple-element(while_arg), index=1
      update = s32[1,4] get-tuple-element(while_arg), index=2
      input-copy = s32[8,8] copy(input)
      ivar-copy = s32[] copy(ivar)

      updated_bc = s32[8,8] fusion(input-copy, update, ivar-copy), kind=kLoop,
          calls=dynamic_update_slice
      next_ivar = s32[] fusion(ivar-copy), kind=kLoop, calls=add

      ROOT result = (s32[], s32[8,8], s32[1,4])
          tuple(next_ivar, updated_bc, update)
    }

    compare {
      p0 = s32[] parameter(0)
      c6 = s32[] constant(6)
      ROOT cmp = pred[] compare(p0, c6), direction=LT
    }

    condition {
      while_arg = (s32[], s32[8,8], s32[1,4]) parameter(0)
      ivar = s32[] get-tuple-element(while_arg), index=0
      ROOT cmp = pred[] fusion(ivar), kind=kLoop, calls=compare
    }

    input {
      iota = s32[64] iota(), iota_dimension=0
      ROOT bc = s32[8,8] bitcast(iota)
    }

    ENTRY main {
      input = s32[8,8] fusion(), kind=kLoop, calls=input
      init_acc = s32[1,4] constant({{3,2,1,0}})
      c0 = s32[] constant(0)
      tuple = (s32[], s32[8,8], s32[1,4]) tuple(c0, input, init_acc)
      ROOT while = (s32[], s32[8,8], s32[1,4]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"6"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    })";

TEST_F(GpuCopyTest, UseMemcpyForDynamicUpdateSliceWithBitcasts) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kDynamicUpdateSliceWithBitcastModule));

  if (EmitsDynamicSliceCopyThunks()) {
    ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module), R"(
      CHECK-NOT: define {{.*}}@
      CHECK: define {{.*}}@input
      CHECK-NOT: define {{.*}}@
      CHECK: define {{.*}}@cmp
      CHECK-NOT: define {{.*}}@
      CHECK: define {{.*}}@next_ivar
      CHECK-NOT: define {{.*}}@
    )",
                                 /*match_optimized_ir=*/false,
                                 /*run_optimization_passes=*/false));
  } else {
    ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                                 "; CHECK: define {{.*}}@updated_bc",
                                 /*match_optimized_ir=*/false,
                                 /*run_optimization_passes=*/false));
  }
  EXPECT_TRUE(RunAndCompareNoHloPasses(kDynamicUpdateSliceWithBitcastModule,
                                       ErrorSpec{0, 0}));
}

constexpr char kSliceMemcpyModuleUnfused[] = R"(
    body {
      p0 = (s32[], s32[4,8,1000000], s32[1,1,1000000]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = s32[4,8,1000000] get-tuple-element(p0), index=1

      ivar_copy = s32[] copy(ivar)
      c1 = s32[] constant(1)
      slice = s32[1,1,1000000] dynamic-slice(input, ivar_copy, c1, c1),
          dynamic_slice_sizes={1,1,1000000}

      next_ivar = s32[] add(ivar_copy, c1)
      ROOT result = (s32[], s32[4,8,1000000], s32[1,1,1000000])
          tuple(next_ivar, input, slice)
    }

    compare {
      p0 = s32[] parameter(0)
      c6 = s32[] constant(6)
      ROOT cmp = pred[] compare(p0, c6), direction=LT
    }

    condition {
      p0 = (s32[], s32[4,8,1000000], s32[1,1,1000000]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c6 = s32[] constant(6)
      ROOT cmp = pred[] compare(ivar, c6), direction=LT
    }

    ENTRY main {
      p0 = s32[4,8,1000000] parameter(0)
      p1 = s32[1,1,1000000] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], s32[4,8,1000000], s32[1,1,1000000]) tuple(c0, p0, p1)
      ROOT while = (s32[], s32[4,8,1000000], s32[1,1,1000000]) while(tuple),
          condition=condition, body=body
    })";

TEST_F(GpuCopyTest, UseDynamicMemcpyIntegrationTest) {
  if (!EmitsDynamicSliceCopyThunks()) {
    GTEST_SKIP()
        << "Test requires a platform that emits dynamic-slice copy thunks.";
  }

  // This is an integration test to verify that dynamic-slices that depend on
  // while loop iteration variables can be emitted as memcpy without a kernel.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kSliceMemcpyModuleUnfused));

  // Check that there are exactly two fusions:
  // 1. A `compare` fusion for the loop condition.
  // 2. An `add` fusion for the next ivar.
  // If the dynamic memcpy optimization does not trigger, there will be a third
  // kernel for the dynamic-slice fusion.
  ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module), R"(
                       CHECK-NOT: define {{.*}}@

                       CHECK: define {{.*}}@
                       CHECK: getelementptr
                       CHECK-NEXT: load
                       CHECK-NEXT: icmp
                       CHECK-NEXT: zext
                       CHECK-NEXT: getelementptr
                       CHECK-NEXT: store
                       CHECK-NEXT: ret

                       CHECK-NOT: define {{.*}}@
                       CHECK: define {{.*}}@
                       CHECK: getelementptr
                       CHECK-NEXT: load
                       CHECK-NEXT: add
                       CHECK-NEXT: store
                       CHECK-NEXT: ret

                       CHECK-NOT: define {{.*}}@)",
                               /*match_optimized_ir=*/false,
                               /*run_optimization_passes=*/true));
  EXPECT_TRUE(RunAndCompare(kSliceMemcpyModuleUnfused, ErrorSpec{0, 0}));
}

constexpr char kDUSOutOfBoundsConstantOffsetsModule[] = R"(
    ENTRY main {
      p0 = s32[3,1,33] parameter(0)
      p1 = s32[1,1,8] parameter(1)
      c1 = s32[] constant(1)
      c31 = s32[] constant(31)
      ROOT dus = s32[3,1,33] dynamic-update-slice(p0, p1, c1, c1, c31)
    })";

TEST_F(GpuCopyTest,
       UseMemcpyForDynamicUpdateSliceWithOutOfBoundsConstantOffsets) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kDUSOutOfBoundsConstantOffsetsModule));

  if (EmitsDynamicSliceCopyThunks()) {
    ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                                 "; CHECK-NOT: define {{.*}}@",
                                 /*match_optimized_ir=*/false,
                                 /*run_optimization_passes=*/true));
  } else {
    ASSERT_OK(CompileAndVerifyIr(std::move(hlo_module),
                                 "; CHECK: define {{.*}}@",
                                 /*match_optimized_ir=*/false,
                                 /*run_optimization_passes=*/true));
  }
  EXPECT_TRUE(
      RunAndCompare(kDUSOutOfBoundsConstantOffsetsModule, ErrorSpec{0, 0}));
}

TEST_F(GpuCopyTest, DynamicUpdateSliceOffsetTable) {
  const char* hlo = R"(
    body {
      p = (s32[], s32[3,5], s32[6,1,1]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      buf = s32[3,5] get-tuple-element(p), index=1
      updates = s32[6,1,1] get-tuple-element(p), index=2

      zero = s32[] constant(0)
      slice = s32[1,1,1] dynamic-slice(updates, i, zero, zero),
          dynamic_slice_sizes={1,1,1}
      update = s32[1,1] reshape(slice)
      dus = s32[3,5] dynamic-update-slice(buf, update, i, i)

      one = s32[] constant(1)
      next = s32[] add(i, one)
      ROOT result = (s32[], s32[3,5], s32[6,1,1]) tuple(next, dus, updates)
    }

    cond {
      p = (s32[], s32[3,5], s32[6,1,1]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      limit = s32[] constant(6)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      buf = s32[3,5] parameter(0)
      updates = s32[6,1,1] parameter(1)
      zero = s32[] constant(0)
      init = (s32[], s32[3,5], s32[6,1,1]) tuple(zero, buf, updates)
      loop = (s32[], s32[3,5], s32[6,1,1])
        while(init), condition=cond, body=body
      ROOT result = s32[3,5] get-tuple-element(loop), index=1
    })";

  if (EmitsDynamicSliceCopyThunks()) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    // Only the loop condition and increment need kernels. The copy uses a
    // linear source offset and destination offsets {0, 24, 48, 52, 56, 56}.
    ASSERT_OK(CompileAndVerifyIr(std::move(module), R"(
        CHECK-COUNT-2: define {{.*}}@
        CHECK-NOT: define {{.*}}@)",
                                 /*match_optimized_ir=*/false,
                                 /*run_optimization_passes=*/true));
  }
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{0, 0}));
}

}  // namespace
}  // namespace xla::gpu
