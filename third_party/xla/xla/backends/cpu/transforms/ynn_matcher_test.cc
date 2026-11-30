/* Copyright 2025 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/error_spec.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

class YnnE2eTest : public HloTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_CONVOLUTION);
    debug_options.clear_xla_cpu_experimental_ynn_fusion_type();
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnE2eTest, DoNotDegroupConvolutionFeatures) {
  const char* matmul_module_str = R"(
  HloModule convolution

  ENTRY %main {
    %lhs = f32[1,7,8,9] parameter(0)
    %rhs = f32[1,5,3,9] parameter(1)
    ROOT %conv = f32[1,4,8,9] convolution(%lhs, %rhs),
        window={size=1x5 stride=2x1 pad=0_0x2_2}, dim_labels=b01f_01io->b01f,
        feature_group_count=3
  })";

  // If the convolution feature group is de-grouped, the shape will change to:
  //   f32[1,4,8,3,3]{4,3,2,1,0}
  // This convolution is supported by YNNPACK, so the shape should not change.
  MatchOptimizedHlo(matmul_module_str,
                    "CHECK: f32[1,4,8,9]{3,2,1,0} convolution");
}

TEST_F(YnnE2eTest, DisabledYnnKeepsLargeM1DotUnfused) {
  constexpr absl::string_view kHloText = R"hlo(
  HloModule large_dot_m1_ynn_disabled

  ENTRY main {
    %lhs = f32[1,1024] parameter(0)
    %rhs = f32[1024,1024] parameter(1)
    %rhs_t = f32[1024,1024] transpose(%rhs), dimensions={1,0}
    ROOT %out = f32[1,1024] dot(%lhs, %rhs_t), lhs_contracting_dims={1},
                                               rhs_contracting_dims={0}
  }
  )hlo";
  // When YNNPACK is disabled, large M=1 dots are not fused by YNNPACK (and
  // fold the RHS transpose into the dot contracting dimension), though
  // FusionWrapper wraps the tiled GEMV dot into a kLoop fusion.
  MatchOptimizedHlo(kHloText, R"(
    CHECK-NOT: __ynn_fusion
    CHECK-NOT: transpose(
    CHECK: %[[DOT_COMP:.+]] ({{.+}}, [[RHS_PARAM:[^:]+]]: f32[1024,1024]) -> f32[1,1024] {
    CHECK: f32[1,1024]{1,0} dot({{.*}}, %[[RHS_PARAM]]), lhs_contracting_dims={0}, rhs_contracting_dims={1}
    CHECK: ENTRY
    CHECK: fusion({{.*}}, %rhs), kind=kLoop, calls=%[[DOT_COMP]]
  )");
}

class YnnReduceTest : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_REDUCE);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnReduceTest, ReduceWindowFollowedByReduce) {
  const char* hlo_text = R"(
  HloModule reduce_window_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    rw = f32[256,256] reduce-window(input, init), window={size=2x2 stride=2x2}, to_apply=add
    ROOT result = f32[] reduce(rw, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reduce-window
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReduceWindowWithBaseDilationIsNotFused) {
  // Base dilation on a size-1, stride-1 window dimension inserts init values
  // between the input elements; the YNNPACK lowering does not implement it.
  const char* hlo_text = R"(
  HloModule reduce_window_base_dilation

  max {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT max = f32[] maximum(lhs, rhs)
  }

  ENTRY main {
    input = f32[64,128] parameter(0)
    init = f32[] constant(-inf)
    ROOT rw = f32[32,255] reduce-window(input, init), window={size=2x1 stride=2x1 lhs_dilate=1x2}, to_apply=max
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK-NOT: __ynn_fusion
  )");
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{/*aabs=*/0, /*arel=*/0}));
}

TEST_F(YnnReduceTest, ReduceReshape) {
  const char* hlo_text = R"(
  HloModule reduce_reshape

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[512] reduce(input, init), dimensions={1}, to_apply=add
    ROOT result = f32[1,512] reshape(reduced)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reduce
    CHECK: reshape
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReshapeReduce) {
  const char* hlo_text = R"(
  HloModule reshape_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reshaped = f32[262144] reshape(input)
    ROOT result = f32[] reduce(reshaped, init), dimensions={0}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reshape
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReduceConvert) {
  const char* hlo_text = R"(
  HloModule reduce_convert

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[4096,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[4096] reduce(input, init), dimensions={1}, to_apply=add
    ROOT result = bf16[4096] convert(reduced)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: %[[reduce:.+]] = {{.+}} reduce({{.+}})
    CHECK: ROOT {{.+}} = {{.+}} convert(%[[reduce]])
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ConvertReduce) {
  const char* hlo_text = R"(
  HloModule convert_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = bf16[512,512] parameter(0)
    init = f32[] constant(0)
    converted = f32[512,512] convert(input)
    ROOT result = f32[] reduce(converted, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: %[[convert:.+]] = {{.+}} convert({{.+}})
    CHECK: ROOT {{.+}} = {{.+}} reduce(%[[convert]], {{.+}})
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, CopyDegenerateLayout) {
  const char* hlo_text = R"(
  HloModule copy_degenerate_layout

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[128,64,1]{1,0,2} parameter(0)
    copied = f32[128,64,1]{2,1,0} copy(input)
    init = f32[] constant(0)
    ROOT result = f32[128] reduce(copied, init), dimensions={1,2}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: copy
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

struct DotTestConfig {
  absl::string_view lhs_dtype;
  absl::string_view rhs_dtype;
  absl::string_view out_dtype;
};

class YnnDotTest : public HloTestBase,
                   public ::testing::WithParamInterface<DotTestConfig> {
 public:
  static std::string Name(const ::testing::TestParamInfo<DotTestConfig>& info) {
    return absl::StrCat(info.param.lhs_dtype, "_", info.param.rhs_dtype, "_",
                        info.param.out_dtype);
  }

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_P(YnnDotTest, SingleDot) {
  const char* hlo_template = R"(
  HloModule single_dot

  ENTRY main {
    %lhs = $lhs_dtype[256,128] parameter(0)
    %rhs = $rhs_dtype[128,512] parameter(1)
    ROOT %out = $out_dtype[256,512] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                     rhs_contracting_dims={0}
  }
  )";
  DotTestConfig config = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(hlo_template, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: dot
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_P(YnnDotTest, SingleDotM1) {
  constexpr absl::string_view kHloTemplate = R"hlo(
  HloModule single_dot_m1

  ENTRY main {
    %lhs = $lhs_dtype[1,1024] parameter(0)
    %rhs = $rhs_dtype[1024,1024] parameter(1)
    ROOT %out = $out_dtype[1,1024] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                    rhs_contracting_dims={0}
  }
  )hlo";
  DotTestConfig config = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: dot
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_P(YnnDotTest, SmallUniformDotM1NotFused) {
  DotTestConfig config = GetParam();
  if (config.lhs_dtype != config.out_dtype) {
    GTEST_SKIP() << "Mixed-precision dots do not use kTiledLlvmIrGemv.";
  }
  constexpr absl::string_view kHloTemplate = R"hlo(
  HloModule small_dot_m1

  ENTRY main {
    %lhs = $lhs_dtype[1,64] parameter(0)
    %rhs = $rhs_dtype[64,64] parameter(1)
    ROOT %out = $out_dtype[1,64] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                  rhs_contracting_dims={0}
  }
  )hlo";
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, "CHECK-NOT: __ynn_fusion");
}

TEST_F(YnnReduceTest, ReduceSquared) {
  const char* hlo_text = R"(
  HloModule reduce_squared

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    squared = f32[512,512] multiply(input, input)
    ROOT result = f32[] reduce(squared, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: multiply
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

struct Int8EltwiseTestCase {
  absl::string_view dtype;
  PrimitiveType type;
  absl::string_view reducer;
  absl::string_view op;
  int init;
  int a;
  int b;
  int expected;
};

class YnnReduceInt8EltwiseTest
    : public YnnReduceTest,
      public ::testing::WithParamInterface<Int8EltwiseTestCase> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<Int8EltwiseTestCase>& info) {
    return absl::StrCat(info.param.dtype, "_", info.param.reducer, "_",
                        info.param.op);
  }
};

// YNNPACK's 8-bit integer arithmetic saturates and its integer division rounds,
// while XLA's integer arithmetic wraps and its division truncates, so these ops
// must not be fused into YNNPACK.
// https://github.com/openxla/xla/issues/51826
TEST_P(YnnReduceInt8EltwiseTest, EltwiseAfterReduceWraps) {
  constexpr absl::string_view kHloTemplate = R"(
  HloModule int8_eltwise_after_reduce

  reducer {
    lhs = $dtype[] parameter(0)
    rhs = $dtype[] parameter(1)
    ROOT result = $dtype[] $reducer(lhs, rhs)
  }

  ENTRY main {
    a = $dtype[1024,17] parameter(0)
    b = $dtype[1024,17] parameter(1)
    init = $dtype[] constant($init)
    reduced = $dtype[17] reduce(a, init), dimensions={0}, to_apply=reducer
    broadcast = $dtype[1024,17] broadcast(reduced), dimensions={1}
    ROOT result = $dtype[1024,17] $op(broadcast, b)
  }
  )";

  const Int8EltwiseTestCase& c = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$dtype", c.dtype},
                                         {"$reducer", c.reducer},
                                         {"$op", c.op},
                                         {"$init", absl::StrCat(c.init)}});

  // Only the reduce is offloaded to YNNPACK; the 8-bit op runs in a regular
  // XLA:CPU loop fusion.
  MatchOptimizedHlo(hlo_text, absl::StrReplaceAll(R"(
    CHECK: ENTRY
    CHECK-DAG: = $dtype[17]{0} fusion(%a), kind=kCustom, {{.+}}__ynn_fusion
    CHECK-DAG: = $dtype[1024,17]{1,0} fusion({{.+}}), kind=kLoop
  )",
                                                  {{"$dtype", c.dtype}}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      Literal a,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.a).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal b,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.b).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.expected).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&a, &b}));
  EXPECT_TRUE(result == expected) << result.GetAsString({0, 0});
}

INSTANTIATE_TEST_SUITE_P(
    YnnReduceInt8EltwiseTestSuite, YnnReduceInt8EltwiseTest,
    ::testing::ValuesIn({
        Int8EltwiseTestCase{"u8", U8, "maximum", "add", 0, 255, 103, 102},
        Int8EltwiseTestCase{"s8", S8, "maximum", "add", -128, 127, 1, -128},
        Int8EltwiseTestCase{"u8", U8, "minimum", "subtract", 255, 0, 1, 255},
        Int8EltwiseTestCase{"s8", S8, "maximum", "multiply", -128, 100, 2, -56},
        Int8EltwiseTestCase{"s8", S8, "maximum", "divide", -128, 7, 2, 3},
        Int8EltwiseTestCase{"s8", S8, "maximum", "power", -128, 2, 7, -128},
    }),
    YnnReduceInt8EltwiseTest::Name);

struct Int8UnaryTestCase {
  absl::string_view dtype;
  PrimitiveType type;
  absl::string_view op;
  int init;
  int a;
  int expected;
};

class YnnReduceInt8UnaryTest
    : public YnnReduceTest,
      public ::testing::WithParamInterface<Int8UnaryTestCase> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<Int8UnaryTestCase>& info) {
    return absl::StrCat(info.param.dtype, "_", info.param.op);
  }
};

// YNNPACK computes 8-bit integer unary ops in fp32 and saturates the result,
// while XLA wraps, so these ops must not be fused into YNNPACK.
TEST_P(YnnReduceInt8UnaryTest, UnaryBeforeReduceWraps) {
  constexpr absl::string_view kHloTemplate = R"(
  HloModule int8_unary_before_reduce

  max {
    lhs = $dtype[] parameter(0)
    rhs = $dtype[] parameter(1)
    ROOT max = $dtype[] maximum(lhs, rhs)
  }

  ENTRY main {
    a = $dtype[1024,17] parameter(0)
    unary = $dtype[1024,17] $op(a)
    init = $dtype[] constant($init)
    ROOT reduced = $dtype[17] reduce(unary, init), dimensions={0}, to_apply=max
  }
  )";

  const Int8UnaryTestCase& c = GetParam();
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$dtype", c.dtype}, {"$op", c.op}, {"$init", absl::StrCat(c.init)}});

  // Only the reduce is offloaded to YNNPACK; the 8-bit op runs in a regular
  // XLA:CPU loop fusion.
  MatchOptimizedHlo(hlo_text, absl::StrReplaceAll(R"(
    CHECK: ENTRY
    CHECK: = $dtype[1024,17]{1,0} fusion(%a), kind=kLoop
    CHECK: = $dtype[17]{0} fusion({{.+}}), kind=kCustom, {{.+}}__ynn_fusion
  )",
                                                  {{"$dtype", c.dtype}}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      Literal a,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.a).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      LiteralUtil::CreateFull<int32_t>({17}, c.expected).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&a}));
  EXPECT_TRUE(result == expected) << result.GetAsString({0});
}

INSTANTIATE_TEST_SUITE_P(
    YnnReduceInt8UnaryTestSuite, YnnReduceInt8UnaryTest,
    ::testing::ValuesIn({
        Int8UnaryTestCase{"u8", U8, "negate", 0, 1, 255},
        Int8UnaryTestCase{"s8", S8, "negate", -128, -128, -128},
        Int8UnaryTestCase{"s8", S8, "abs", -128, -128, -128},
    }),
    YnnReduceInt8UnaryTest::Name);

// Integer max/min are exact in YNNPACK, so they are still fused.
TEST_F(YnnReduceTest, Int8MaximumAfterReduceIsFused) {
  const char* hlo_text = R"(
  HloModule int8_maximum_after_reduce

  max {
    lhs = s8[] parameter(0)
    rhs = s8[] parameter(1)
    ROOT max = s8[] maximum(lhs, rhs)
  }

  ENTRY main {
    a = s8[1024,17] parameter(0)
    b = s8[1024,17] parameter(1)
    init = s8[] constant(-128)
    reduced = s8[17] reduce(a, init), dimensions={0}, to_apply=max
    broadcast = s8[1024,17] broadcast(reduced), dimensions={1}
    ROOT result = s8[1024,17] maximum(broadcast, b)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: s8[17]{0} reduce(
    CHECK: s8[1024,17]{1,0} maximum(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{/*aabs=*/0, /*arel=*/0}));
}

class YnnReduceEltwiseTest : public HloTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_REDUCE);
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_ELTWISE);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnReduceEltwiseTest, FuseReduceMultiplyXY) {
  const char* hlo_text = R"(
  HloModule reduce_multiply_xy

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    input2 = f32[512,512] parameter(1)
    init = f32[] constant(0)
    multiplied = f32[512,512] multiply(input, input2)
    ROOT result = f32[] reduce(multiplied, init), dimensions={0,1}, to_apply=add
  }
  )";

  // Expect fusion for multiply(x, y) when both reduce and eltwise are enabled.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: multiply
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseReduceBroadcast) {
  const char* hlo_text = R"(
  HloModule reduce_broadcast

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[512] reduce(input, init), dimensions={1}, to_apply=add
    broadcasted = f32[512,512] broadcast(reduced), dimensions={0}
    ROOT result = f32[512,512] add(input, broadcasted)
  }
  )";

  // Expect a single fusion for the whole graph.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: fused_computation
    CHECK: f32[512,512]{1,0} broadcast({{.*}})
    CHECK-LABEL: ENTRY
    CHECK: %[[INPUT:.*]] = f32[512,512]{{.*}} parameter(0)
    CHECK: %[[FUSION:.*]] = {{.*}} fusion(%[[INPUT]]),
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseIota) {
  const char* hlo_text = R"(
  HloModule iota_test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    iota = f32[512,512] iota(), iota_dimension=1
    init = f32[] constant(0)
    ROOT result = f32[512] reduce(iota, init), dimensions={1}, to_apply=add
  }
  )";

  // Expect fusion for iota and reduce.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: iota
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FusePad) {
  const char* hlo_text = R"(
  HloModule pad_test

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    padded = f32[514,514] pad(input, init), padding=1_1_0x1_1_0
    ROOT result = f32[514,514] add(padded, padded)
  }
  )";

  // Expect fusion for pad and add.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: pad
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseRmsNorm) {
  const char* hlo_text = R"(
  HloModule rms_norm

  add {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }

  ENTRY main {
    input = bf16[128,32,512] parameter(0)
    input_f32 = f32[128,32,512] convert(input)
    input_squared = f32[128,32,512] multiply(input_f32, input_f32)
    zero = f32[] constant(0)
    sum_squared = f32[128,32] reduce(input_squared, zero), dimensions={2},
        to_apply=add

    count = f32[] constant(512)
    count_br = f32[128,32] broadcast(count), dimensions={}
    mean_squared = f32[128,32] divide(sum_squared, count_br)

    eps = f32[] constant(1e-6)
    eps_br = f32[128,32] broadcast(eps), dimensions={}
    mean_squared_eps = f32[128,32] add(mean_squared, eps_br)
    rsqrt = f32[128,32] rsqrt(mean_squared_eps)

    rsqrt_br = f32[128,32,512] broadcast(rsqrt), dimensions={0,1}
    output_f32 = f32[128,32,512] multiply(input_f32, rsqrt_br)
    ROOT result = bf16[128,32,512] convert(output_f32)
  }
  )";

  // Expect a single fusion for the whole graph, with only one operand (the
  // input). Constants should be fused inside.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: fused_computation
    CHECK: f32[] constant({{.*}})
    CHECK: f32[] constant({{.*}})
    CHECK-LABEL: ENTRY
    CHECK: %[[INPUT:.*]] = bf16[128,32,512]{{.*}} parameter(0)
    CHECK: %[[FUSION:.*]] = {{.*}} fusion(%[[INPUT]]),
    CHECK: "kind":"__ynn_fusion"
  )");
}

INSTANTIATE_TEST_SUITE_P(
    YnnDotTestSuite, YnnDotTest,
    ::testing::ValuesIn({DotTestConfig{"f32", "f32", "f32"},
                         DotTestConfig{"bf16", "bf16", "bf16"},
                         DotTestConfig{"bf16", "bf16", "f32"}}),
    YnnDotTest::Name);

class YnnIndividualDotExecutionTest
    : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.clear_xla_cpu_experimental_ynn_fusion_type();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnIndividualDotExecutionTest, ConstantRhsOperandIsMarkedConstant) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule dot_constant_rhs

    ENTRY main {
      lhs = f32[8,4] parameter(0)
      rhs = f32[4,2] constant({{1, 2}, {3, 4}, {5, 6}, {7, 8}})
      ROOT out = f32[8,2] dot(lhs, rhs), lhs_contracting_dims={1},
                                         rhs_contracting_dims={0}
    }
  )hlo";

  MatchOptimizedHlo(kHloText, R"(
    CHECK-LABEL: ENTRY
    CHECK: %[[RHS:.*]] = f32[4,2]{1,0} constant({{.*}})
    CHECK-SAME: frontend_attributes={is_constant="true"}
    CHECK: fusion({{.*}}, %[[RHS]]), kind=kCustom
    CHECK-SAME: "__ynn_fusion"
  )");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-5, /*arel=*/1e-5}));
}

TEST_F(YnnIndividualDotExecutionTest,
       BitcastOfConstantParameterOperandIsMarkedConstant) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule dot_bitcast_constant_param

    ENTRY main {
      lhs = f32[8,4] parameter(0)
      rhs_flat = f32[8] parameter(1), frontend_attributes={is_constant="true"}
      rhs = f32[4,2] reshape(rhs_flat)
      ROOT out = f32[8,2] dot(lhs, rhs), lhs_contracting_dims={1},
                                         rhs_contracting_dims={0}
    }
  )hlo";

  MatchOptimizedHlo(kHloText, R"(
    CHECK-LABEL: ENTRY
    CHECK: %[[BITCAST:.*]] = f32[4,2]{1,0} bitcast({{.*}})
    CHECK-SAME: frontend_attributes={is_constant="true"}
    CHECK: fusion({{.*}}, %[[BITCAST]]), kind=kCustom
    CHECK-SAME: "__ynn_fusion"
  )");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-5, /*arel=*/1e-5}));
}

}  // namespace
}  // namespace xla::cpu
