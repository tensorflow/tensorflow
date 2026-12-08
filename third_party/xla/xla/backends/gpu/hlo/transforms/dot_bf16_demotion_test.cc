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

#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"

namespace xla::gpu {
namespace {

namespace op = ::xla::testing::opcode_matchers;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::NotNull;

class DotBf16DemotionTest : public HloPjRtGpuTestBase {
 protected:
  bool SupportsBf16Dot() const {
    return DotOperandConverter::SupportsBf16Dot(
        device_description().gpu_compute_capability());
  }

  absl::StatusOr<std::unique_ptr<HloModule>> RunPass(
      absl::string_view hlo, bool expect_changed,
      se::GpuComputeCapability gpu_version =
          se::CudaComputeCapability::Ampere()) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(bool changed,
                     DotBf16Demotion(gpu_version).Run(module.get()));
    EXPECT_EQ(changed, expect_changed);
    return module;
  }

  absl::StatusOr<std::unique_ptr<HloModule>> GetOptimizedModuleNoTriton(
      absl::string_view hlo) {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions debug_options = config.debug_options();
    debug_options.set_xla_gpu_enable_triton_gemm(false);
    config.set_debug_options(debug_options);
    return GetOptimizedModule(hlo, config);
  }
};

TEST_F(DotBf16DemotionTest, DemotesUpcastS8AndBf16DotToBf16) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = s8[64,8,128] parameter(0)
          p1 = bf16[32,8,128] parameter(1)
          c0 = f32[64,8,128] convert(p0), metadata={op_name="upcast_s8"}
          rp = bf16[32,8,128] reduce-precision(p1), exponent_bits=8, mantissa_bits=7
          c1 = f32[32,8,128] convert(rp)
          ROOT dot = f32[8,64,32] dot(c0, c1), lhs_batch_dims={1},
              lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
        })",
                                            /*expect_changed=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              AllOf(op::Dot(AllOf(op::Convert(op::Parameter(0)),
                                  op::Shape("bf16[64,8,128]{2,1,0}")),
                            op::ReducePrecision(op::Parameter(1))),
                    op::Shape("f32[8,64,32]{2,1,0}")));
  EXPECT_EQ(module->entry_computation()
                ->root_instruction()
                ->operand(0)
                ->metadata()
                .op_name(),
            "upcast_s8");
}

TEST_F(DotBf16DemotionTest, DemotesUpcastBf16AndSmallIntDotsToBf16) {
  constexpr absl::string_view kTmpl = R"(
    HloModule module
    ENTRY main {
      p0 = bf16[2,3] parameter(0)
      p1 = $0[3,2] parameter(1)
      c0 = f32[2,3] convert(p0)
      c1 = f32[3,2] convert(p1)
      ROOT dot = $1[2,2] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";
  for (PrimitiveType int_type : {S4, U4, S8, U8}) {
    for (PrimitiveType out_type : {F32, BF16}) {
      const absl::string_view int_str =
          primitive_util::LowercasePrimitiveTypeName(int_type);
      const absl::string_view out_str =
          primitive_util::LowercasePrimitiveTypeName(out_type);
      SCOPED_TRACE(absl::StrCat("int=", int_str, ", out=", out_str));
      ASSERT_OK_AND_ASSIGN(auto module,
                           RunPass(absl::Substitute(kTmpl, int_str, out_str),
                                   /*expect_changed=*/true));
      EXPECT_THAT(
          module->entry_computation()->root_instruction(),
          AllOf(op::Dot(op::Parameter(0), AllOf(op::Convert(op::Parameter(1)),
                                                op::Shape("bf16[3,2]{1,0}"))),
                op::Shape(absl::Substitute("$0[2,2]{1,0}", out_str))));
    }
  }
}

TEST_F(DotBf16DemotionTest,
       DemotesF32ReducedToBf16PrecisionAndLooksThroughDataMovement) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = f32[3,2] parameter(0)
          p1 = s8[2,3] parameter(1)
          rp = f32[3,2] reduce-precision(p0), exponent_bits=8, mantissa_bits=7
          t0 = f32[2,3] transpose(rp), dimensions={1,0}
          c1 = f32[2,3] convert(p1)
          t1 = f32[3,2] transpose(c1), dimensions={1,0}
          ROOT dot = f32[2,2] dot(t0, t1), lhs_contracting_dims={1},
              rhs_contracting_dims={0}, operand_precision={HIGH, DEFAULT}
        })",
                                            /*expect_changed=*/true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Dot(AllOf(op::Transpose(AllOf(op::Convert(op::ReducePrecision()),
                                        op::Shape("bf16[3,2]{1,0}"))),
                    op::Shape("bf16[2,3]{1,0}")),
              AllOf(op::Transpose(AllOf(op::Convert(op::Parameter(1)),
                                        op::Shape("bf16[2,3]{1,0}"))),
                    op::Shape("bf16[3,2]{1,0}"))));
}

TEST_F(DotBf16DemotionTest, DemotesSharedNonFreeChainOnceAcrossTwoDots) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = bf16[4,8] parameter(0)
          p1 = bf16[4,8] parameter(1)
          mask = pred[8,4] parameter(2)
          c0 = f32[4,8] convert(p0)
          c1 = f32[4,8] convert(p1)
          c_mask = f32[8,4] convert(mask)
          t_mask = f32[4,8] transpose(c_mask), dimensions={1,0}
          d0 = f32[4,4] dot(c0, t_mask), lhs_contracting_dims={1}, rhs_contracting_dims={1}
          d1 = f32[4,4] dot(c1, t_mask), lhs_contracting_dims={1}, rhs_contracting_dims={1}
          ROOT out = (f32[4,4], f32[4,4]) tuple(d0, d1)
        })",
                                            /*expect_changed=*/true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* d0_rhs = root->operand(0)->operand(1);
  const HloInstruction* d1_rhs = root->operand(1)->operand(1);
  EXPECT_EQ(d0_rhs, d1_rhs);
  EXPECT_THAT(d0_rhs, AllOf(op::Transpose(AllOf(op::Convert(op::Parameter(2)),
                                                op::Shape("bf16[8,4]{1,0}"))),
                            op::Shape("bf16[4,8]{1,0}")));
  EXPECT_THAT(module->ToString(), Not(HasSubstr("f32[8,4]")));
}

TEST_F(DotBf16DemotionTest, PreservesDotOriginalValueAndRespectsControlDeps) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = s8[2,3] parameter(0)
          p1 = bf16[2,3] parameter(1)
          c0 = f32[2,3] convert(p0)
          t0 = f32[3,2] transpose(c0), dimensions={1,0}
          c1 = f32[2,3] convert(p1)
          ROOT dot = f32[3,3] dot(t0, c1), lhs_contracting_dims={1},
              rhs_contracting_dims={0}, origin={{"orig_dot"}}
        })",
                                            /*expect_changed=*/true));
  const HloInstruction* dot = module->entry_computation()->root_instruction();
  ASSERT_THAT(dot->original_value(), NotNull());
  EXPECT_EQ(dot->original_value()->ToString(), "{\"orig_dot\"}");

  // A control dependency on a non-free chain node or a BF16 upcast prevents
  // demotion and removal (instead of crashing in RemoveInstruction or bypassing
  // the control edge).
  for (absl::string_view control_pred : {"c0", "c1"}) {
    SCOPED_TRACE(control_pred);
    ASSERT_OK(RunPass(absl::Substitute(R"(
        HloModule module
        ENTRY main {
          p0 = s8[2,3] parameter(0)
          p1 = bf16[3,2] parameter(1)
          c0 = f32[2,3] convert(p0)
          c1 = f32[3,2] convert(p1)
          tok = token[] after-all(), control-predecessors={$0}
          dot = f32[2,2] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
          ROOT out = (f32[2,2], token[]) tuple(dot, tok)
        })",
                                       control_pred),
                      /*expect_changed=*/false));
  }
}

TEST_F(DotBf16DemotionTest, DoesNotDemoteDotWithNonBf16ExactOperand) {
  constexpr absl::string_view kTmpl = R"(
    HloModule module
    ENTRY main {
      p0 = s8[2,3] parameter(0)
      c0 = f32[2,3] convert(p0)
      $0
      ROOT dot = f32[2,2] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";
  for (absl::string_view rhs :
       {"p1 = f32[3,2] parameter(1)\n c1 = f32[3,2] negate(p1)",
        "p1 = s16[3,2] parameter(1)\n c1 = f32[3,2] convert(p1)",
        "p1 = f16[3,2] parameter(1)\n c1 = f32[3,2] convert(p1)",
        "p1 = f32[3,2] parameter(1)\n"
        " c1 = f32[3,2] reduce-precision(p1), exponent_bits=8, mantissa_bits=8",
        "p1 = f32[3,2] parameter(1)\n"
        " c1 = f32[3,2] reduce-precision(p1), exponent_bits=8, "
        "mantissa_bits=10",
        "p1 = s8[3,2,4] parameter(1)\n c1 = f32[3,2] bitcast(p1)"}) {
    SCOPED_TRACE(rhs);
    ASSERT_OK(RunPass(absl::Substitute(kTmpl, rhs), /*expect_changed=*/false));
  }
}

TEST_F(DotBf16DemotionTest, DoesNotDemoteDotWithoutTf32Precision) {
  constexpr absl::string_view kTmpl = R"(
    HloModule module
    ENTRY main {
      p0 = s8[2,3] parameter(0)
      p1 = bf16[3,2] parameter(1)
      c0 = f32[2,3] convert(p0)
      c1 = f32[3,2] convert(p1)
      ROOT dot = f32[2,2] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, $0
    })";
  for (absl::string_view precision :
       {"operand_precision={HIGHEST, DEFAULT}",
        "operand_precision={DEFAULT, HIGHEST}", "algorithm=dot_f32_f32_f32",
        "algorithm=dot_tf32_tf32_f32"}) {
    SCOPED_TRACE(precision);
    ASSERT_OK(RunPass(absl::Substitute(kTmpl, precision),
                      /*expect_changed=*/false));
  }
}

TEST_F(DotBf16DemotionTest,
       DoesNotDemoteWhenTensorFloat32DisabledOrBf16DotUnsupported) {
  constexpr absl::string_view kHlo = R"(
    HloModule module
    ENTRY main {
      p0 = s8[2,3] parameter(0)
      p1 = bf16[3,2] parameter(1)
      c0 = f32[2,3] convert(p0)
      c1 = f32[3,2] convert(p1)
      ROOT dot = f32[2,2] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";
  ASSERT_OK(RunPass(kHlo, /*expect_changed=*/false,
                    se::CudaComputeCapability::Volta()));
  const bool orig_tf32 = tsl::tensor_float_32_execution_enabled();
  tsl::enable_tensor_float_32_execution(false);
  absl::Cleanup restore_tf32 = [orig_tf32] {
    tsl::enable_tensor_float_32_execution(orig_tf32);
  };
  ASSERT_OK(RunPass(kHlo, /*expect_changed=*/false));
}

TEST_F(DotBf16DemotionTest, DoesNotDuplicateSharedMaterializedF32Operand) {
  // Covers: (1) mask shared with a non-demotable dot, (2) convert shared with
  // an F32 add, and (3) transitive constraint propagation across a 3-dot chain.
  for (absl::string_view hlo : {
           R"(
             HloModule module
             ENTRY main {
               ref = bf16[128,16] parameter(0)
               alt = f32[128,16] parameter(1)
               mask = pred[128,8,4] parameter(2)
               c_ref = f32[128,16] convert(ref)
               c_mask = f32[128,8,4] convert(mask)
               dot_ref = f32[16,8,4] dot(c_ref, c_mask), lhs_contracting_dims={0}, rhs_contracting_dims={0}
               dot_alt = f32[16,8,4] dot(alt, c_mask), lhs_contracting_dims={0}, rhs_contracting_dims={0}
               ROOT out = (f32[16,8,4], f32[16,8,4]) tuple(dot_ref, dot_alt)
             })",
           R"(
             HloModule module
             ENTRY main {
               p0 = s8[4,8] parameter(0)
               p1 = bf16[8,4] parameter(1)
               bias = f32[4,8] parameter(2)
               c0 = f32[4,8] convert(p0)
               c1 = f32[8,4] convert(p1)
               add = f32[4,8] add(c0, bias)
               dot = f32[4,4] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
               ROOT out = (f32[4,8], f32[4,4]) tuple(add, dot)
             })",
           R"(
             HloModule module
             ENTRY main {
               p_x = s8[4,4] parameter(0)
               p_y = s8[4,4] parameter(1)
               p_z = s8[4,4] parameter(2)
               p_f32 = f32[4,4] parameter(3)
               x = f32[4,4] convert(p_x)
               y = f32[4,4] convert(p_y)
               z = f32[4,4] convert(p_z)
               d1 = f32[4,4] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
               d2 = f32[4,4] dot(y, z), lhs_contracting_dims={1}, rhs_contracting_dims={0}
               d3 = f32[4,4] dot(z, p_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
               ROOT out = (f32[4,4], f32[4,4], f32[4,4]) tuple(d1, d2, d3)
             })",
       }) {
    SCOPED_TRACE(hlo);
    ASSERT_OK(RunPass(hlo, /*expect_changed=*/false));
  }
}

TEST_F(DotBf16DemotionTest, BypassesSharedFreeBf16SourceWhenAlsoUsedByF32Op) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = s8[4,8] parameter(0)
          p1 = bf16[8,4] parameter(1)
          bias = f32[8,4] parameter(2)
          c0 = f32[4,8] convert(p0)
          c1 = f32[8,4] convert(p1)
          add = f32[8,4] add(c1, bias)
          dot = f32[4,4] dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
          ROOT out = (f32[8,4], f32[4,4]) tuple(add, dot)
        })",
                                            /*expect_changed=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Add(AllOf(op::Convert(op::Parameter(1)),
                                      op::Shape("f32[8,4]{1,0}")),
                                op::Parameter(2)),
                        op::Dot(AllOf(op::Convert(op::Parameter(0)),
                                      op::Shape("bf16[4,8]{1,0}")),
                                op::Parameter(1))));
}

TEST_F(DotBf16DemotionTest,
       DemotesDataMovementOnSharedFreeBf16SourceWhenAlsoUsedByF32Op) {
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = s8[4,8] parameter(0)
          p1 = bf16[4,8] parameter(1)
          bias = f32[4,8] parameter(2)
          c0 = f32[4,8] convert(p0)
          c1 = f32[4,8] convert(p1)
          t1 = f32[8,4] transpose(c1), dimensions={1,0}
          add = f32[4,8] add(c1, bias)
          dot = f32[4,4] dot(c0, t1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
          ROOT out = (f32[4,8], f32[4,4]) tuple(add, dot)
        })",
                                            /*expect_changed=*/true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Add(AllOf(op::Convert(op::Parameter(1)),
                                      op::Shape("f32[4,8]{1,0}")),
                                op::Parameter(2)),
                        op::Dot(AllOf(op::Convert(op::Parameter(0)),
                                      op::Shape("bf16[4,8]{1,0}")),
                                AllOf(op::Transpose(op::Parameter(1)),
                                      op::Shape("bf16[8,4]{1,0}")))));
  EXPECT_THAT(module->ToString(), Not(HasSubstr("f32[8,4]")));
}

TEST_F(DotBf16DemotionTest,
       PrunesTransitiveChainPrefixWhenDownstreamDataMovementHasF32Consumer) {
  ASSERT_OK(RunPass(R"(
        HloModule module
        ENTRY main {
          p0 = s8[4,8] parameter(0)
          p1 = bf16[4,8] parameter(1)
          p2 = bf16[8,4] parameter(2)
          bias = f32[8,4] parameter(3)
          c0 = f32[4,8] convert(p0)
          t0 = f32[8,4] transpose(c0), dimensions={1,0}
          c1 = f32[4,8] convert(p1)
          c2 = f32[8,4] convert(p2)
          add = f32[8,4] add(t0, bias)
          d1 = f32[4,4] dot(t0, c1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
          d2 = f32[4,4] dot(c0, c2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
          ROOT out = (f32[8,4], f32[4,4], f32[4,4]) tuple(add, d1, d2)
        })",
                    /*expect_changed=*/false));
}

constexpr absl::string_view kUpcastS8Bf16DotTemplate = R"(
  HloModule module
  ENTRY main {
    p0 = s8[512,4,1024] parameter(0)
    p1 = bf16[32,4,1024] parameter(1)
    c0 = f32[512,4,1024] convert(p0)
    c1 = f32[32,4,1024] convert(p1)
    ROOT dot = f32[4,512,32] dot(c0, c1), lhs_batch_dims={1},
        lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}$0
  })";

TEST_F(DotBf16DemotionTest, CompilerDemotesUpcastS8AndBf16DotToBf16) {
  if (!SupportsBf16Dot()) {
    GTEST_SKIP() << "Requires BF16 dot support.";
  }
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(absl::Substitute(
                                        kUpcastS8Bf16DotTemplate, "")));
  const std::string optimized = module->ToString();
  EXPECT_THAT(optimized, HasSubstr("bf16[512,4,"));
  EXPECT_THAT(optimized, Not(HasSubstr("f32[512,4,")));
  EXPECT_THAT(optimized, Not(HasSubstr("f32[32,4,")));
}

TEST_F(DotBf16DemotionTest, CompilerDemotesUpcastThroughDataMovementToBf16) {
  if (!SupportsBf16Dot()) {
    GTEST_SKIP() << "Requires BF16 dot support.";
  }
  ASSERT_OK_AND_ASSIGN(auto module, GetOptimizedModule(R"(
        HloModule module
        ENTRY main {
          p0 = s8[4,1024,512] parameter(0)
          p1 = bf16[32,1024] parameter(1)
          c0 = f32[4,1024,512] convert(p0)
          t0 = f32[512,4,1024] transpose(c0), dimensions={2,0,1}
          c1 = f32[32,1024] convert(p1)
          b1 = f32[32,4,1024] broadcast(c1), dimensions={0,2}
          ROOT dot = f32[4,512,32] dot(t0, b1), lhs_batch_dims={1},
              lhs_contracting_dims={2}, rhs_batch_dims={1}, rhs_contracting_dims={2}
        })"));
  const std::string optimized = module->ToString();
  EXPECT_THAT(optimized, Not(HasSubstr("f32[4,1024,512]")));
  EXPECT_THAT(optimized, Not(HasSubstr("f32[512,4,")));
  EXPECT_THAT(optimized, Not(HasSubstr("f32[32,1024]")));
  EXPECT_THAT(optimized, Not(HasSubstr("f32[32,4,")));
}

TEST_F(DotBf16DemotionTest, DemotedDotMatchesIeeeF32Dot) {
  if (!SupportsBf16Dot()) {
    GTEST_SKIP() << "Requires BF16 dot support.";
  }
  EXPECT_TRUE(RunAndCompareTwoModules(
      absl::Substitute(kUpcastS8Bf16DotTemplate, ""),
      absl::Substitute(kUpcastS8Bf16DotTemplate,
                       ", operand_precision={HIGHEST, HIGHEST}"),
      ErrorSpec{1e-3, 1e-5}));
}

TEST_F(DotBf16DemotionTest,
       CompilerAvoidsMaskDuplicationForConditionalTupleAlignNoTriton) {
  if (!SupportsBf16Dot()) {
    GTEST_SKIP() << "Requires BF16 dot support.";
  }
  // Models `alt, mask = cond(is_indel, align_fn, lambda: (alt, mask))` followed
  // by two einsums sharing `mask` with Triton GEMM disabled: `align_branch`
  // computes reduce-max + select on `alt`, so after HloCSE merges the two
  // `convert(mask)` ops, both dots stay F32 with no duplicate BF16 `mask`.
  ASSERT_OK_AND_ASSIGN(auto optimized, GetOptimizedModuleNoTriton(R"(
        HloModule module
        max_f32 {
          lhs = f32[] parameter(0)
          rhs = f32[] parameter(1)
          ROOT out = f32[] maximum(lhs, rhs)
        }
        align_branch {
          arg = (f32[1024,32], pred[1024,8,16], pred[1024]) parameter(0)
          alt_in = f32[1024,32] get-tuple-element(arg), index=0
          mask_in = pred[1024,8,16] get-tuple-element(arg), index=1
          align_mask = pred[1024] get-tuple-element(arg), index=2
          neg_inf = f32[] constant(-inf)
          alt_max = f32[32] reduce(alt_in, neg_inf), dimensions={0}, to_apply=max_f32
          alt_max_bcast = f32[1024,32] broadcast(alt_max), dimensions={1}
          align_alt_bcast = pred[1024,32] broadcast(align_mask), dimensions={0}
          aligned_alt = f32[1024,32] select(align_alt_bcast, alt_max_bcast, alt_in)
          align_mask_bcast = pred[1024,8,16] broadcast(align_mask), dimensions={0}
          aligned_mask = pred[1024,8,16] and(mask_in, align_mask_bcast)
          ROOT res = (f32[1024,32], pred[1024,8,16]) tuple(aligned_alt, aligned_mask)
        }
        identity_branch {
          arg = (f32[1024,32], pred[1024,8,16]) parameter(0)
          ROOT res = (f32[1024,32], pred[1024,8,16]) copy(arg)
        }
        ENTRY main {
          is_indel = pred[] parameter(0)
          ref = bf16[1024,32] parameter(1)
          alt = bf16[1024,32] parameter(2)
          mask = pred[1024,8,16] parameter(3)
          align_mask = pred[1024] parameter(4)
          c_ref = f32[1024,32] convert(ref)
          c_alt = f32[1024,32] convert(alt)
          true_arg = (f32[1024,32], pred[1024,8,16], pred[1024]) tuple(c_alt, mask, align_mask)
          false_arg = (f32[1024,32], pred[1024,8,16]) tuple(c_alt, mask)
          cond = (f32[1024,32], pred[1024,8,16]) conditional(is_indel, true_arg, false_arg),
              true_computation=align_branch, false_computation=identity_branch
          alt_aligned = f32[1024,32] get-tuple-element(cond), index=0
          mask_aligned = pred[1024,8,16] get-tuple-element(cond), index=1
          c_mask_ref = f32[1024,8,16] convert(mask_aligned)
          c_mask_alt = f32[1024,8,16] convert(mask_aligned)
          dot_ref = f32[32,8,16] dot(c_ref, c_mask_ref), lhs_contracting_dims={0}, rhs_contracting_dims={0}
          dot_alt = f32[32,8,16] dot(alt_aligned, c_mask_alt), lhs_contracting_dims={0}, rhs_contracting_dims={0}
          ROOT out = (f32[32,8,16], f32[32,8,16]) tuple(dot_ref, dot_alt)
        })"));
  const std::string hlo = optimized->ToString();
  EXPECT_THAT(hlo, HasSubstr("__cublas$"));
  EXPECT_THAT(hlo, Not(HasSubstr("bf16[1024,8,16]")));
  EXPECT_THAT(hlo, Not(HasSubstr("bf16[1024,128]")));
  EXPECT_THAT(hlo, HasSubstr("f32[1024,"));
}

}  // namespace
}  // namespace xla::gpu
