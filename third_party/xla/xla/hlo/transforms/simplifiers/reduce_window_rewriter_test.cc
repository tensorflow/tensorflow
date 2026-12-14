/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/reduce_window_rewriter.h"

#include <optional>
#include <string>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

class ReduceWindowRewriterTest : public HloHardwareIndependentTestBase {
 public:
  void CheckReduceWindowRewrite(absl::string_view hlo,
                                std::optional<absl::string_view> expected) {
    RunAndFilecheckHloRewrite(hlo, ReduceWindowRewriter{128}, expected);
  }
  void CheckScanRewrite(absl::string_view hlo,
                        std::optional<absl::string_view> expected) {
    RunAndFilecheckHloRewrite(hlo, AssociativeScanRewriter{128}, expected);
  }
};

TEST_F(ReduceWindowRewriterTest, EliminateR1) {
  const char* hlo = R"(
%binary_add {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %a, f32[] %b)
}

ENTRY %EliminateR1 (input: f32[10]) -> f32[10] {
  %input = f32[10]{0} parameter(0)
  %constant = f32[] constant(0)
  ROOT %reduce-window = f32[10]{0} reduce-window(f32[10]{0} %input, f32[] %constant), window={size=5 pad=2_2}, to_apply=%binary_add
}
)";

  CheckReduceWindowRewrite(hlo, R"(
// CHECK: [[reduce_window_1_0:%[^ ]+]] = f32[10,1]{0,1} reduce-window([[reshape_1:%[^ ]+]], [[constant_2:%[^ ]+]]), window={size=5x1 pad=2_2x0_0}, to_apply=[[binary_add_3:%[^ ]+]]
// CHECK-NEXT: ROOT [[reshape_1_4:%[^ ]+]] = f32[10]{0} reshape([[reduce_window_1_0]])
)");
}

TEST_F(ReduceWindowRewriterTest, EliminateR1Variadic) {
  const char* hlo = R"(
HloModule reduce-window

add_float {
  lhs.0 = f32[] parameter(0)
  lhs.1 = f32[] parameter(1)
  rhs.0 = f32[] parameter(2)
  rhs.1 = f32[] parameter(3)
  sum.0 = f32[] add(lhs.0, rhs.0)
  sum.1 = f32[] add(lhs.1, rhs.1)
  ROOT root = (f32[], f32[]) tuple(sum.0, sum.1)
}

ENTRY entry (arg: f32[10]) -> (f32[10], f32[10]) {
  arg = f32[10]{0} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = (f32[10]{0}, f32[10]{0}) reduce-window(f32[10]{0} %arg, f32[10]{0} %arg, f32[] %constant, f32[] %constant), window={size=5 pad=2_2}, to_apply=%add_float
})";

  CheckReduceWindowRewrite(hlo, R"(
// CHECK: ENTRY %entry (arg: f32[10]) -> (f32[10], f32[10]) {
// CHECK-NEXT:  [[arg_0:%[^ ]+]] = f32[10]{0} parameter(0)
// CHECK-NEXT:  [[reshape_1:%[^ ]+]] = f32[10,1]{0,1} reshape([[arg_0]])
// CHECK-NEXT:  [[reshape_1_2:%[^ ]+]] = f32[10,1]{0,1} reshape([[arg_0]])
// CHECK-NEXT:  [[constant_3:%[^ ]+]] = f32[] constant(0)
// CHECK-NEXT:  [[reduce_window_1_4:%[^ ]+]] = (f32[10,1]{0,1}, f32[10,1]{0,1}) reduce-window([[reshape_1]], [[reshape_1_2]], [[constant_3]], [[constant_3]]), window={size=5x1 pad=2_2x0_0}, to_apply=[[add_float_5:%[^ ]+]]
// CHECK-NEXT:  [[get_tuple_element_6:%[^ ]+]] = f32[10,1]{0,1} get-tuple-element([[reduce_window_1_4]]), index=0
// CHECK-NEXT:  [[reshape_2_7:%[^ ]+]] = f32[10]{0} reshape([[get_tuple_element_6]])
// CHECK-NEXT:  [[get_tuple_element_1_8:%[^ ]+]] = f32[10,1]{0,1} get-tuple-element([[reduce_window_1_4]]), index=1
// CHECK-NEXT:  [[reshape_3_9:%[^ ]+]] = f32[10]{0} reshape([[get_tuple_element_1_8]])
// CHECK-NEXT:  ROOT [[tuple_10:%[^ ]+]] = (f32[10]{0}, f32[10]{0}) tuple([[reshape_2_7]], [[reshape_3_9]])
// CHECK-NEXT:}
)");
}

TEST_F(ReduceWindowRewriterTest, OptimizeR1InclusiveScan) {
  const char* hlo = R"(
HloModule reduce-window

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT mul = f32[] multiply(lhs, rhs)
}

ENTRY entry (arg: f32[46592]) -> f32[46592] {
  arg = f32[46592]{0} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[46592]{0} reduce-window(f32[46592]{0} %arg, f32[] %constant), window={size=46592 pad=46591_0}, to_apply=%add_float
})";

  CheckReduceWindowRewrite(hlo, R"(
// CHECK: ENTRY %entry (arg: f32[46592]) -> f32[46592] {
// CHECK-NEXT:  [[arg_0:%[^ ]+]] = f32[46592]{0} parameter(0)
// CHECK-NEXT:  [[reshape_1:%[^ ]+]] = f32[364,128]{1,0} reshape([[arg_0]])
// CHECK-NEXT:  [[constant_2:%[^ ]+]] = f32[] constant(0)
// CHECK-NEXT:  [[reduce_window_1_3:%[^ ]+]] = f32[364,128]{1,0} reduce-window([[reshape_1]], [[constant_2]]), window={size=1x128 pad=0_0x127_0}, to_apply=[[add_float_4:%[^ ]+]]
// CHECK-NEXT:  [[slice_5:%[^ ]+]] = f32[364,1]{1,0} slice([[reduce_window_1_3]]), slice={[0:364], [127:128]}
// CHECK-NEXT:  [[reshape_1_6:%[^ ]+]] = f32[364]{0} reshape([[slice_5]])
// CHECK-NEXT:  [[reduce_window_2_7:%[^ ]+]] = f32[365]{0} reduce-window([[reshape_1_6]], [[constant_2]]), window={size=364 pad=364_0}, to_apply=[[add_float_4]]
// CHECK-NEXT:  [[slice_1_8:%[^ ]+]] = f32[364]{0} slice([[reduce_window_2_7]]), slice={[0:364]}
// CHECK-NEXT:  [[broadcast_9:%[^ ]+]] = f32[364,128]{1,0} broadcast([[slice_1_8]]), dimensions={0}
// CHECK-NEXT:  [[map_10:%[^ ]+]] = f32[364,128]{1,0} map([[reduce_window_1_3]], [[broadcast_9]]), dimensions={0,1}, to_apply=[[add_float_4]]
// CHECK-NEXT:  ROOT [[reshape_2_11:%[^ ]+]] = f32[46592]{0} reshape([[map_10]])
// CHECK-NEXT:}
)");
}

TEST_F(ReduceWindowRewriterTest, OptimizeR1InclusiveScanVariadic) {
  const std::string hlo_string = R"(
HloModule reduce-window

MaxMin {
  l.max = f32[] parameter(0)
  l.min = f32[] parameter(1)
  r.max = f32[] parameter(2)
  r.min = f32[] parameter(3)
  max = f32[] maximum(l.max, r.max)
  min = f32[] minimum(l.min, r.min)
  ROOT root = (f32[], f32[]) tuple(max, min)
}

ENTRY entry (arg_0: f32[46592], arg_1: f32[46592]) -> (f32[46592], f32[46592]) {
  arg.0 = f32[46592]{0} parameter(0)
  arg.1 = f32[46592]{0} parameter(1)
  init_ninf = f32[] constant(-inf)
  init_inf = f32[] constant(inf)
  ROOT reduce-window = (f32[46592]{0}, f32[46592]{0}) reduce-window(f32[46592]{0} %arg.0, f32[46592]{0} %arg.1, f32[] %init_ninf, f32[] %init_inf), window={size=46592 pad=46591_0}, to_apply=%MaxMin
}
)";

  CheckReduceWindowRewrite(hlo_string, R"(
// CHECK: ENTRY %entry (arg.0: f32[46592], arg.1: f32[46592]) -> (f32[46592], f32[46592]) {
// CHECK-NEXT:   [[arg_0_0:%[^ ]+]] = f32[46592]{0} parameter(0)
// CHECK-NEXT:   [[reshape_1:%[^ ]+]] = f32[364,128]{1,0} reshape([[arg_0_0]])
// CHECK-NEXT:   [[arg_1_2:%[^ ]+]] = f32[46592]{0} parameter(1)
// CHECK-NEXT:   [[reshape_1_3:%[^ ]+]] = f32[364,128]{1,0} reshape([[arg_1_2]])
// CHECK-NEXT:   [[init_ninf_4:%[^ ]+]] = f32[] constant(-inf)
// CHECK-NEXT:   [[init_inf_5:%[^ ]+]] = f32[] constant(inf)
// CHECK-NEXT:   [[reduce_window_1_6:%[^ ]+]] = (f32[364,128]{1,0}, f32[364,128]{1,0}) reduce-window([[reshape_1]], [[reshape_1_3]], [[init_ninf_4]], [[init_inf_5]]), window={size=1x128 pad=0_0x127_0}, to_apply=[[MaxMin_7:%[^ ]+]]
// CHECK-NEXT:   [[get_tuple_element_4_8:%[^ ]+]] = f32[364,128]{1,0} get-tuple-element([[reduce_window_1_6]]), index=0
// CHECK-NEXT:   [[get_tuple_element_5_9:%[^ ]+]] = f32[364,128]{1,0} get-tuple-element([[reduce_window_1_6]]), index=1
// CHECK-NEXT:   [[get_tuple_element_10:%[^ ]+]] = f32[364,128]{1,0} get-tuple-element([[reduce_window_1_6]]), index=0
// CHECK-NEXT:   [[slice_11:%[^ ]+]] = f32[364,1]{1,0} slice([[get_tuple_element_10]]), slice={[0:364], [127:128]}
// CHECK-NEXT:   [[reshape_2_12:%[^ ]+]] = f32[364]{0} reshape([[slice_11]])
// CHECK-NEXT:   [[get_tuple_element_1_13:%[^ ]+]] = f32[364,128]{1,0} get-tuple-element([[reduce_window_1_6]]), index=1
// CHECK-NEXT:   [[slice_1_14:%[^ ]+]] = f32[364,1]{1,0} slice([[get_tuple_element_1_13]]), slice={[0:364], [127:128]}
// CHECK-NEXT:   [[reshape_3_15:%[^ ]+]] = f32[364]{0} reshape([[slice_1_14]])
// CHECK-NEXT:   [[reduce_window_2_16:%[^ ]+]] = (f32[365]{0}, f32[365]{0}) reduce-window([[reshape_2_12]], [[reshape_3_15]], [[init_ninf_4]], [[init_inf_5]]), window={size=364 pad=364_0}, to_apply=[[MaxMin_7]]
// CHECK-NEXT:   [[get_tuple_element_2_17:%[^ ]+]] = f32[365]{0} get-tuple-element([[reduce_window_2_16]]), index=0
// CHECK-NEXT:   [[slice_2_18:%[^ ]+]] = f32[364]{0} slice([[get_tuple_element_2_17]]), slice={[0:364]}
// CHECK-NEXT:   [[broadcast_19:%[^ ]+]] = f32[364,128]{1,0} broadcast([[slice_2_18]]), dimensions={0}
// CHECK-NEXT:   [[get_tuple_element_3_20:%[^ ]+]] = f32[365]{0} get-tuple-element([[reduce_window_2_16]]), index=1
// CHECK-NEXT:   [[slice_3_21:%[^ ]+]] = f32[364]{0} slice([[get_tuple_element_3_20]]), slice={[0:364]}
// CHECK-NEXT:   [[broadcast_1_22:%[^ ]+]] = f32[364,128]{1,0} broadcast([[slice_3_21]]), dimensions={0}
// CHECK-NEXT:   [[map_23:%[^ ]+]] = f32[364,128]{1,0} map([[get_tuple_element_4_8]], [[get_tuple_element_5_9]], [[broadcast_19]], [[broadcast_1_22]]), dimensions={0,1}, to_apply=[[MaxMin_7]].clone
// CHECK-NEXT:   [[reshape_4_24:%[^ ]+]] = f32[46592]{0} reshape([[map_23]])
// CHECK-NEXT:   [[map_1_25:%[^ ]+]] = f32[364,128]{1,0} map([[get_tuple_element_4_8]], [[get_tuple_element_5_9]], [[broadcast_19]], [[broadcast_1_22]]), dimensions={0,1}, to_apply=[[MaxMin_7]].clone.1
// CHECK-NEXT:   [[reshape_5_26:%[^ ]+]] = f32[46592]{0} reshape([[map_1_25]])
// CHECK-NEXT:   ROOT [[tuple_27:%[^ ]+]] = (f32[46592]{0}, f32[46592]{0}) tuple([[reshape_4_24]], [[reshape_5_26]])
// CHECK-NEXT: }
  )");
}

TEST_F(ReduceWindowRewriterTest, OptimizeAssociativeScan) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[46592]) -> f32[46592] {
  arg = f32[46592]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[46592]{0}, f32[]) scan(f32[46592]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[46592]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK: %add_float_rw_wrapper (carry_0: f32[], input_0: f32[]) -> f32[] {
// CHECK-NEXT:   %input_0 = f32[] parameter(1)
// CHECK-NEXT:   %carry_0 = f32[] parameter(0)
// CHECK-NEXT:   %call = (f32[], f32[]) call(%input_0, %carry_0), to_apply=%add_float
// CHECK-NEXT:   ROOT %get-tuple-element = f32[] get-tuple-element(%call), index=1
// CHECK-NEXT: }
// CHECK: ENTRY %entry (arg: f32[46592]) -> f32[46592] {
// CHECK-NEXT:   %arg = f32[46592]{0} parameter(0)
// CHECK-NEXT:   %reshape = f32[364,128]{1,0} reshape(%arg)
// CHECK-NEXT:   %constant = f32[] constant(0)
// CHECK-NEXT:   %reduce-window = f32[364,128]{1,0} reduce-window(%reshape, %constant), window={size=1x128 pad=0_0x127_0}, to_apply=%add_float_rw_wrapper
// CHECK-NEXT:   %slice = f32[364,1]{1,0} slice(%reduce-window), slice={[0:364], [127:128]}
// CHECK-NEXT:   %reshape.1 = f32[364]{0} reshape(%slice)
// CHECK-NEXT:   %reduce-window.1 = f32[365]{0} reduce-window(%reshape.1, %constant), window={size=364 pad=364_0}, to_apply=%add_float_rw_wrapper
// CHECK-NEXT:   %slice.1 = f32[364]{0} slice(%reduce-window.1), slice={[0:364]}
// CHECK-NEXT:   %broadcast = f32[364,128]{1,0} broadcast(%slice.1), dimensions={0}
// CHECK-NEXT:   %map = f32[364,128]{1,0} map(%reduce-window, %broadcast), dimensions={0,1}, to_apply=%add_float_rw_wrapper
// CHECK-NEXT:   %reshape.2 = f32[46592]{0} reshape(%map)
// CHECK-NEXT:   %tuple.1 = (f32[46592]{0}, f32[]) tuple(%reshape.2, %constant)
// CHECK-NEXT:   ROOT %result = f32[46592]{0} get-tuple-element(%tuple.1), index=0
// CHECK-NEXT: }
  )");
}

TEST_F(ReduceWindowRewriterTest, OptimizeAssociativeScan2D) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[128] parameter(0)
  rhs = f32[128] parameter(1)
  add = f32[128] add(lhs, rhs)
  ROOT tuple = (f32[128], f32[128]) tuple(add, add)
}

ENTRY entry (arg: f32[46592, 128]) -> f32[46592, 128] {
  arg = f32[46592, 128]{1,0} parameter(0)
  constant = f32[] constant(0)
  init = f32[128]{0} broadcast(constant), dimensions={}
  scan = (f32[46592, 128]{1,0}, f32[128]{0}) scan(f32[46592, 128]{1,0} %arg, f32[128]{0} %init), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[46592, 128]{1,0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK: %add_float_scalarized_rw_wrapper (carry_0: f32[], input_0: f32[]) -> f32[] {
// CHECK-NEXT:   %input_0 = f32[] parameter(1)
// CHECK-NEXT:   %carry_0 = f32[] parameter(0)
// CHECK-NEXT:   %call = (f32[], f32[]) call(%input_0, %carry_0), to_apply=%add_float_scalarized
// CHECK-NEXT:   ROOT %get-tuple-element = f32[] get-tuple-element(%call), index=1
// CHECK-NEXT: }
// CHECK: ENTRY %entry (arg: f32[46592,128]) -> f32[46592,128] {
// CHECK-NEXT:   [[arg:%[^ ]+]] = f32[46592,128]{1,0} parameter(0)
// CHECK-NEXT:   [[transpose:%[^ ]+]] = f32[128,46592]{0,1} transpose([[arg]]), dimensions={1,0}
// CHECK-NEXT:   [[reshape:%[^ ]+]] = f32[128,364,128]{0,2,1} reshape([[transpose]])
// CHECK-NEXT:   [[constant:%[^ ]+]] = f32[] constant(0)
// CHECK-NEXT:   [[reduce_window:%[^ ]+]] = f32[128,364,128]{0,2,1} reduce-window([[reshape]], [[constant]]), window={size=1x1x128 pad=0_0x0_0x127_0}, to_apply=%add_float_scalarized_rw_wrapper
// CHECK-NEXT:   [[slice:%[^ ]+]] = f32[128,364,1]{0,2,1} slice([[reduce_window]]), slice={[0:128], [0:364], [127:128]}
// CHECK-NEXT:   [[reshape_1:%[^ ]+]] = f32[128,364]{0,1} reshape([[slice]])
// CHECK-NEXT:   [[reduce_window_1:%[^ ]+]] = f32[128,365]{0,1} reduce-window([[reshape_1]], [[constant]]), window={size=1x364 pad=0_0x364_0}, to_apply=%add_float_scalarized_rw_wrapper
// CHECK-NEXT:   [[slice_1:%[^ ]+]] = f32[128,364]{0,1} slice([[reduce_window_1]]), slice={[0:128], [0:364]}
// CHECK-NEXT:   [[broadcast:%[^ ]+]] = f32[128,364,128]{0,2,1} broadcast([[slice_1]]), dimensions={0,1}
// CHECK-NEXT:   [[map:%[^ ]+]] = f32[128,364,128]{0,2,1} map([[reduce_window]], [[broadcast]]), dimensions={0,1,2}, to_apply=%add_float_scalarized_rw_wrapper
// CHECK-NEXT:   [[reshape_2:%[^ ]+]] = f32[128,46592]{0,1} reshape([[map]])
// CHECK-NEXT:   [[transpose_1:%[^ ]+]] = f32[46592,128]{1,0} transpose([[reshape_2]]), dimensions={1,0}
// CHECK-NEXT:   [[init:%[^ ]+]] = f32[128]{0} broadcast([[constant]]), dimensions={}
// CHECK-NEXT:   [[tuple_2:%[^ ]+]] = (f32[46592,128]{1,0}, f32[128]{0}) tuple([[transpose_1]], [[init]])
// CHECK-NEXT:   ROOT [[result:%[^ ]+]] = f32[46592,128]{1,0} get-tuple-element([[tuple_2]]), index=0
// CHECK-NEXT: }
  )");
}

TEST_F(ReduceWindowRewriterTest, OptimizeReverseAssociativeScan) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[46592]) -> f32[46592] {
  arg = f32[46592]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[46592]{0}, f32[]) scan(f32[46592]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_reverse=true, is_associative=true
  ROOT result = f32[46592]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithUsedCarry) {
  // The reduce-window rewrite drops the final carry, so a scan whose carry
  // is read must keep its other lowerings.
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[46592]) -> (f32[46592], f32[]) {
  arg = f32[46592]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[46592]{0}, f32[]) scan(f32[46592]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  out = f32[46592]{0} get-tuple-element(scan), index=0
  carry = f32[] get-tuple-element(scan), index=1
  ROOT result = (f32[46592]{0}, f32[]) tuple(out, carry)
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, OptimizeVariadicAssociativeScan) {
  const char* hlo = R"(
HloModule scan

MaxMin {
  l.max = f32[] parameter(0)
  l.min = f32[] parameter(1)
  r.max = f32[] parameter(2)
  r.min = f32[] parameter(3)
  max = f32[] maximum(l.max, r.max)
  min = f32[] minimum(l.min, r.min)
  ROOT root = (f32[], f32[], f32[], f32[]) tuple(max, min, max, min)
}

ENTRY entry (arg_0: f32[46592], arg_1: f32[46592]) -> (f32[46592], f32[46592]) {
  arg.0 = f32[46592]{0} parameter(0)
  arg.1 = f32[46592]{0} parameter(1)
  init_ninf = f32[] constant(-inf)
  init_inf = f32[] constant(inf)
  scan = (f32[46592]{0}, f32[46592]{0}, f32[], f32[]) scan(f32[46592]{0} %arg.0, f32[46592]{0} %arg.1, f32[] %init_ninf, f32[] %init_inf), dimensions={0}, num_carries=2, to_apply=%MaxMin, is_associative=true
  out_0 = f32[46592]{0} get-tuple-element(scan), index=0
  out_1 = f32[46592]{0} get-tuple-element(scan), index=1
  ROOT result = (f32[46592]{0}, f32[46592]{0}) tuple(out_0, out_1)
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeNonAssociativeScan) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[46592]) -> f32[46592] {
  arg = f32[46592]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[46592]{0}, f32[]) scan(f32[46592]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=false
  ROOT result = f32[46592]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithVectorInit) {
  // A scan seeded with a vector carry (for example the per shard seeds the
  // SPMD partitioner builds for scans sharded on the scan dimension) cannot
  // be expressed as a reduce-window cumsum: reduce-window inits are scalars.
  // The rewriter must skip it, not fail compilation.
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[64] parameter(0)
  rhs = f32[64] parameter(1)
  add = f32[64] add(lhs, rhs)
  ROOT tuple = (f32[64], f32[64]) tuple(add, add)
}

ENTRY entry (arg: f32[64,512], init: f32[64]) -> f32[64,512] {
  arg = f32[64,512]{1,0} parameter(0)
  init = f32[64]{0} parameter(1)
  scan = (f32[64,512]{1,0}, f32[64]{0}) scan(f32[64,512]{1,0} %arg, f32[64]{0} %init), dimensions={1}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[64,512]{1,0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithNonElementwiseBody) {
  // The scalar reduce-window wrapper only exists for elementwise bodies; a
  // body with a reverse must be skipped, not fail compilation.
  const char* hlo = R"(
HloModule scan

combiner {
  lhs = f32[128] parameter(0)
  rhs = f32[128] parameter(1)
  rev = f32[128] reverse(lhs), dimensions={0}
  add = f32[128] add(rev, rhs)
  ROOT tuple = (f32[128], f32[128]) tuple(add, add)
}

ENTRY entry (arg: f32[128,512]) -> f32[128,512] {
  arg = f32[128,512]{1,0} parameter(0)
  zero = f32[] constant(0)
  init = f32[128]{0} broadcast(zero), dimensions={}
  scan = (f32[128,512]{1,0}, f32[128]{0}) scan(f32[128,512]{1,0} %arg, f32[128]{0} %init), dimensions={1}, num_carries=1, to_apply=%combiner, is_associative=true
  ROOT result = f32[128,512]{1,0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeLongScanWithNonConstantInit) {
  // The tree rewrite folds the init into both tree levels, which is wrong
  // for anything but an identity/idempotent/absorbing init. A non-constant
  // scalar seed (such as the per shard carry seed the SPMD partitioner
  // builds) past base_length must be skipped, not tree rewritten.
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[256], init: f32[]) -> f32[256] {
  arg = f32[256]{0} parameter(0)
  init = f32[] parameter(1)
  scan = (f32[256]{0}, f32[]) scan(f32[256]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[256]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeLongScanWithNonIdentityInit) {
  // A constant but non-identity init is equally unsafe for the tree rewrite.
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[256]) -> f32[256] {
  arg = f32[256]{0} parameter(0)
  init = f32[] constant(7)
  scan = (f32[256]{0}, f32[]) scan(f32[256]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[256]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, OptimizeLongMinScanWithArbitraryInit) {
  // Min is idempotent in the init, so the tree rewrite stays safe for any
  // seed, including a non-constant one.
  const char* hlo = R"(
HloModule scan

min_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  min = f32[] minimum(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(min, min)
}

ENTRY entry (arg: f32[256], init: f32[]) -> f32[256] {
  arg = f32[256]{0} parameter(0)
  init = f32[] parameter(1)
  scan = (f32[256]{0}, f32[]) scan(f32[256]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%min_float, is_associative=true
  ROOT result = f32[256]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK-NOT: = {{.*}} scan(
// CHECK: reduce-window
  )");
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeShortScanWithNonConstantInit) {
  // Even a single reduce-window pads with the init value, so non-identity
  // inits cannot be lowered safely for non-idempotent combiners.
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[64], init: f32[]) -> f32[64] {
  arg = f32[64]{0} parameter(0)
  init = f32[] parameter(1)
  scan = (f32[64]{0}, f32[]) scan(f32[64]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[64]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeShortScanWithNonIdentityInit) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[64]) -> f32[64] {
  arg = f32[64]{0} parameter(0)
  init = f32[] constant(7)
  scan = (f32[64]{0}, f32[]) scan(f32[64]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[64]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, OptimizeShortMinScanWithArbitraryInit) {
  // Min is idempotent in the init and parameter order does not matter.
  const char* hlo = R"(
HloModule scan

min_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  min = f32[] minimum(rhs, lhs)
  ROOT tuple = (f32[], f32[]) tuple(min, min)
}

ENTRY entry (arg: f32[64], init: f32[]) -> f32[64] {
  arg = f32[64]{0} parameter(0)
  init = f32[] parameter(1)
  scan = (f32[64]{0}, f32[]) scan(f32[64]{0} %arg, f32[] %init), dimensions={0}, num_carries=1, to_apply=%min_float, is_associative=true
  ROOT result = f32[64]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK: [[arg:%[^ ]+]] = f32[64]{0} parameter(0)
// CHECK: [[init:%[^ ]+]] = f32[] parameter(1)
// CHECK: reduce-window([[arg]], [[init]]), window={size=64 pad=63_0}
  )");
}

TEST_F(ReduceWindowRewriterTest,
       NoOptimizeScanUniformConstInitNonElementwiseBody) {
  // The non-elementwise body is rejected after the init gates; no scalar
  // constant may be materialized on this rejected path (the pass must not
  // modify the module when it reports no change).
  const char* hlo = R"(
HloModule scan

combiner {
  lhs = f32[2] parameter(0)
  rhs = f32[2] parameter(1)
  rev = f32[2] reverse(lhs), dimensions={0}
  add = f32[2] add(rev, rhs)
  ROOT tuple = (f32[2], f32[2]) tuple(add, add)
}

ENTRY entry (arg: f32[2,512]) -> f32[2,512] {
  arg = f32[2,512]{1,0} parameter(0)
  init = f32[2]{0} constant({0, 0})
  scan = (f32[2,512]{1,0}, f32[2]{0}) scan(f32[2,512]{1,0} %arg, f32[2]{0} %init), dimensions={1}, num_carries=1, to_apply=%combiner, is_associative=true
  ROOT result = f32[2,512]{1,0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, OptimizeShortScan) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[128]) -> f32[128] {
  arg = f32[128]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[128]{0}, f32[]) scan(f32[128]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[128]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK: %add_float_rw_wrapper (carry_0: f32[], input_0: f32[]) -> f32[] {
// CHECK-NEXT:   %input_0 = f32[] parameter(1)
// CHECK-NEXT:   %carry_0 = f32[] parameter(0)
// CHECK-NEXT:   %call = (f32[], f32[]) call(%input_0, %carry_0), to_apply=%add_float
// CHECK-NEXT:   ROOT %get-tuple-element = f32[] get-tuple-element(%call), index=1
// CHECK-NEXT: }
// CHECK: ENTRY %entry (arg: f32[128]) -> f32[128] {
// CHECK-NEXT:   [[arg:%[^ ]+]] = f32[128]{0} parameter(0)
// CHECK-NEXT:   [[constant:%[^ ]+]] = f32[] constant(0)
// CHECK-NEXT:   [[reduce_window:%[^ ]+]] = f32[128]{0} reduce-window([[arg]], [[constant]]), window={size=128 pad=127_0}, to_apply=%add_float_rw_wrapper
// CHECK-NEXT:   [[tuple_1:%[^ ]+]] = (f32[128]{0}, f32[]) tuple([[reduce_window]], [[constant]])
// CHECK-NEXT:   ROOT [[result:%[^ ]+]] = f32[128]{0} get-tuple-element([[tuple_1]]), index=0
// CHECK-NEXT: }
  )");
}

TEST_F(ReduceWindowRewriterTest, BaseLengthOneDoesNotRewrite) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry (arg: f32[128]) -> f32[128] {
  arg = f32[128]{0} parameter(0)
  constant = f32[] constant(0)
  ROOT reduce-window = f32[128]{0} reduce-window(f32[128]{0} %arg, f32[] %constant), window={size=128 pad=127_0}, to_apply=%add_float
})";

  RunAndFilecheckHloRewrite(hlo, ReduceWindowRewriter{1}, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, AssociativeScanBaseLengthOneDoesNotRewrite) {
  const char* hlo = R"(
HloModule scan

add_float {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  add = f32[] add(lhs, rhs)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

ENTRY entry (arg: f32[128]) -> f32[128] {
  arg = f32[128]{0} parameter(0)
  constant = f32[] constant(0)
  scan = (f32[128]{0}, f32[]) scan(f32[128]{0} %arg, f32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_float, is_associative=true
  ROOT result = f32[128]{0} get-tuple-element(scan), index=0
})";

  RunAndFilecheckHloRewrite(hlo, AssociativeScanRewriter{1}, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanOnDynamicDimension) {
  // Regression test for https://github.com/openxla/xla/issues/44944: scans
  // over a dynamic dimension must not be tiled.
  const char* hlo = R"(
HloModule reduce-window

mul_s64 {
  lhs = s64[] parameter(0)
  rhs = s64[] parameter(1)
  ROOT mul = s64[] multiply(lhs, rhs)
}

ENTRY entry (arg: s64[3,<=256]) -> s64[3,<=256] {
  arg = s64[3,<=256]{1,0} parameter(0)
  constant = s64[] constant(1)
  ROOT reduce-window = s64[3,<=256]{1,0} reduce-window(s64[3,<=256]{1,0} %arg, s64[] %constant), window={size=1x256 pad=0_0x255_0}, to_apply=%mul_s64
})";

  CheckReduceWindowRewrite(hlo, std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, DynamicAssociativeScanUsesSingleReduceWindow) {
  // A scan instruction over a dynamic dimension must use the single
  // reduce-window lowering, never the tree rewrite.
  const char* hlo = R"(
HloModule scan

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  add = s32[] add(lhs, rhs)
  ROOT tuple = (s32[], s32[]) tuple(add, add)
}

ENTRY entry (arg: s32[<=256]) -> s32[<=256] {
  arg = s32[<=256]{0} parameter(0)
  constant = s32[] constant(0)
  scan = (s32[<=256]{0}, s32[]) scan(s32[<=256]{0} %arg, s32[] %constant), dimensions={0}, num_carries=1, to_apply=%add_s32, is_associative=true
  ROOT result = s32[<=256]{0} get-tuple-element(scan), index=0
})";

  CheckScanRewrite(hlo, R"(
// CHECK-NOT: map(
// CHECK: reduce-window({{.*}}), window={size=256 pad=255_0}
// CHECK-NOT: map(
)");
}

TEST_F(ReduceWindowRewriterTest, DynamicScanR1NotTiled) {
  // R1 scans on a dynamic dimension may get the unit-dimension wrap but must
  // not be tiled.
  const char* hlo = R"(
HloModule reduce-window

mul_s64 {
  lhs = s64[] parameter(0)
  rhs = s64[] parameter(1)
  ROOT mul = s64[] multiply(lhs, rhs)
}

ENTRY entry (arg: s64[<=256]) -> s64[<=256] {
  arg = s64[<=256]{0} parameter(0)
  constant = s64[] constant(1)
  ROOT reduce-window = s64[<=256]{0} reduce-window(s64[<=256]{0} %arg, s64[] %constant), window={size=256 pad=255_0}, to_apply=%mul_s64
})";

  CheckReduceWindowRewrite(hlo, R"(
// CHECK-NOT: map(
// CHECK: reduce-window({{.*}}), window={size=256x1 pad=255_0x0_0}
// CHECK-NOT: map(
)");
}

TEST_F(ReduceWindowRewriterTest, MultipleScansAreSupported) {
  CheckScanRewrite(R"(
add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  add = s32[] add(lhs, rhs)
  t = (s32[], s32[]) tuple(add, add)
}

scan_a {
  arg = s32[256] parameter(0)
  zero = s32[] constant(0)
  scan = (s32[256], s32[]) scan(arg, zero), dimensions={0},
    num_carries=1, to_apply=add_s32, is_associative=true
  r = s32[256] get-tuple-element(scan), index=0
}

scan_b {
  arg = s32[256] parameter(0)
  zero = s32[] constant(0)
  scan = (s32[256], s32[]) scan(arg, zero), dimensions={0},
    num_carries=1, to_apply=add_s32, is_associative=true
  r = s32[256] get-tuple-element(scan), index=0
}

entry {
  arg = s32[256] parameter(0)
  a = s32[256] call(arg), to_apply=scan_a
  b = s32[256] call(arg), to_apply=scan_b
  r = (s32[256], s32[256]) tuple(a, b)
})",
                   R"(
// CHECK-NOT: scan(
)");
}

TEST_F(ReduceWindowRewriterTest, MultipleVariadicCumSumsAreSupported) {
  CheckReduceWindowRewrite(R"hlo(
add_pair {
  l0 = s32[] parameter(0)
  l1 = s32[] parameter(1)
  r0 = s32[] parameter(2)
  r1 = s32[] parameter(3)
  sum0 = s32[] add(l0, r0)
  sum1 = s32[] add(l1, r1)
  ROOT t = (s32[], s32[]) tuple(sum0, sum1)
}

cumsum_a {
  p = s32[256] parameter(0)
  z = s32[] constant(0)
  ROOT rw = (s32[256], s32[256]) reduce-window(p, p, z, z),
      window={size=256 pad=255_0}, to_apply=add_pair
}

cumsum_b {
  p = s32[256] parameter(0)
  z = s32[] constant(0)
  ROOT rw = (s32[256], s32[256]) reduce-window(p, p, z, z),
      window={size=256 pad=255_0}, to_apply=add_pair
}

ENTRY entry {
  p = s32[256] parameter(0)
  a = (s32[256], s32[256]) call(p), to_apply=cumsum_a
  b = (s32[256], s32[256]) call(p), to_apply=cumsum_b
  ROOT r = ((s32[256], s32[256]), (s32[256], s32[256])) tuple(a, b)
})hlo",
                           R"(
// CHECK-LABEL: %cumsum_a
// CHECK: window={size=1x128 pad=0_0x127_0}
// CHECK-LABEL: %cumsum_b
// CHECK: window={size=1x128 pad=0_0x127_0}
)");
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithCompoundAddBody) {
  // (a + b) + 1 is associative with identity -1, not 0; the root add does not
  // directly combine the two parameters.
  CheckScanRewrite(R"hlo(
HloModule shifted_add

shifted_add {
  inp = s32[] parameter(0)
  car = s32[] parameter(1)
  one = s32[] constant(1)
  sum0 = s32[] add(car, inp)
  sum1 = s32[] add(sum0, one)
  ROOT out = (s32[], s32[]) tuple(sum1, sum1)
}

ENTRY entry {
  p0 = s32[256]{0} parameter(0)
  z = s32[] constant(0)
  s = (s32[256]{0}, s32[]) scan(p0, z), dimensions={0}, num_carries=1,
      to_apply=shifted_add, is_associative=true
  ROOT r = s32[256]{0} get-tuple-element(s), index=0
})hlo",
                   std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithCompoundMinBody) {
  // min(a + b, 100) ends in minimum, but is not idempotent in arbitrary inits.
  CheckScanRewrite(R"hlo(
HloModule clamped_add

clamped_add {
  inp = s32[] parameter(0)
  car = s32[] parameter(1)
  cap = s32[] constant(100)
  sum = s32[] add(car, inp)
  clamped = s32[] minimum(sum, cap)
  ROOT out = (s32[], s32[]) tuple(clamped, clamped)
}

ENTRY entry {
  p0 = s32[256]{0} parameter(0)
  init = s32[] constant(5)
  s = (s32[256]{0}, s32[]) scan(p0, init), dimensions={0}, num_carries=1,
      to_apply=clamped_add, is_associative=true
  ROOT r = s32[256]{0} get-tuple-element(s), index=0
})hlo",
                   std::nullopt);
}

TEST_F(ReduceWindowRewriterTest, NoOptimizeScanWithDuplicateParamCombiner) {
  CheckScanRewrite(R"hlo(
HloModule dup_param

dup_add {
  inp = s32[] parameter(0)
  car = s32[] parameter(1)
  doubled = s32[] add(inp, inp)
  ROOT out = (s32[], s32[]) tuple(doubled, doubled)
}

ENTRY entry {
  p0 = s32[256]{0} parameter(0)
  z = s32[] constant(0)
  s = (s32[256]{0}, s32[]) scan(p0, z), dimensions={0}, num_carries=1,
      to_apply=dup_add, is_associative=true
  ROOT r = s32[256]{0} get-tuple-element(s), index=0
})hlo",
                   std::nullopt);
}

}  // namespace
}  // namespace xla
