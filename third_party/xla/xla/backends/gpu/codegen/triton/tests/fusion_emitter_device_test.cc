/* Copyright 2023 The OpenXLA Authors.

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

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/test_utils.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/codegen/triton/xtile_test_base.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/transforms/composite_rewriter.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::xla::xtile::BlockLevelFusionConfig;
using ::xla::xtile::BlockLevelParameters;

const HloFusionInstruction& GetFusionInstruction(
    const HloModule& hlo_module, absl::string_view fusion_name) {
  return *Cast<HloFusionInstruction>(
      hlo_module.GetComputationWithName(fusion_name)->FusionInstruction());
}

constexpr ErrorSpec kExactMatch{/*aabs=*/0, /*arel=*/0};

class TritonEmitterTest
    : public HloInterpreterReferenceMixin<GpuPjRtCodegenTest>,
      public XTileTestBase {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloInterpreterReferenceMixin<
        GpuPjRtCodegenTest>::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_disable_binary_libraries(true);
    return debug_options;
  }

  const stream_executor::GpuComputeCapability& GpuComputeCapability() {
    return device_description().gpu_compute_capability();
  }
  stream_executor::CudaComputeCapability GetCudaComputeCapability() {
    return device_description().cuda_compute_capability();
  }
  absl::StatusOr<
      std::pair<mlir::OwningOpRef<mlir::ModuleOp>, std::unique_ptr<HloModule>>>
  CreateXTileIrAndFileCheck(absl::string_view hlo_text,
                            absl::string_view triton_fusion_name,
                            absl::string_view filecheck_pattern) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    return XTileTestBase::CreateXTileIrAndFileCheck(
        std::move(module), triton_fusion_name, filecheck_pattern);
  }
  absl::Status CreateTritonIrFromHloTextAndFileCheck(
      absl::string_view hlo_text, absl::string_view triton_fusion_name,
      absl::string_view filecheck_pattern) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    return CreateTritonIrAndFileCheck(module.get(), triton_fusion_name,
                                      filecheck_pattern);
  }
  absl::Status CreateTritonIrFromHloTextAndFileCheckForDot(
      absl::string_view hlo_text, absl::string_view triton_fusion_name,
      absl::string_view filecheck_pattern) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    return CreateTritonIrAndFileCheckForDot(module.get(), triton_fusion_name,
                                            filecheck_pattern);
  }
};

class TmaParameterizedTritonEmitterTest
    : public TritonEmitterTest,
      public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(TmaParameterizedTritonEmitterTestSuite,
                         TmaParameterizedTritonEmitterTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "tma_allowed" : "tma_disabled";
                         });

class WarpSpecializationTritonEmitterTest : public TritonEmitterTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TritonEmitterTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_triton_warp_specialization(
        true);
    return debug_options;
  }
};

TEST_F(TritonEmitterTest, BitcastReduceWithStride4Tiling) {
  constexpr absl::string_view kHloText = R"(
HloModule m

region {
  param_0.1 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add = f32[] add(param_0.1, param_1)
}

fused_computation {
  param_0.2 = f32[64] parameter(0)
  abs = f32[64] abs(param_0.2)
  bitcast = f32[4,4,4] bitcast(abs)
  constant = f32[] constant(0)
  reduce = f32[4,4] reduce(bitcast, constant), dimensions={1}, to_apply=region
  ROOT tuple = (f32[4,4], f32[64]) tuple(reduce, abs)
}

ENTRY entry_computation {
  param_0.3 = f32[64] parameter(0)
  ROOT fusion = (f32[4,4], f32[64]) fusion(param_0.3), kind=kCustom,
    calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["1", "1"]},{"sizes":["4"]}],
          "num_warps":"2",
          "num_ctas":"1",
          "num_stages":"1"}}}

})";
  auto status =
      CreateTritonIrFromHloTextAndFileCheck(kHloText, "fused_computation", "");
  EXPECT_THAT(
      status,
      StatusIs(
          tsl::error::UNIMPLEMENTED,
          HasSubstr(
              "TilingSpace does not support fusions with multiple roots.")));
}

class TritonEmitterTestWithOffsetParam
    : public TritonEmitterTest,
      public ::testing::WithParamInterface<int32_t> {};

using EmitDynamicSliceTest = TritonEmitterTestWithOffsetParam;

INSTANTIATE_TEST_SUITE_P(DynamicSliceSuite, EmitDynamicSliceTest,
                         ::testing::Values(-100, 0, 1, 10, 100),
                         [](const ::testing::TestParamInfo<int32_t>& info) {
                           return absl::StrCat("offset_",
                                               info.param < 0 ? "neg_" : "",
                                               std::abs(info.param));
                         });

TEST_P(EmitDynamicSliceTest, LowerDynamicSliceWithSingleDimension) {
  int32_t offset = GetParam();
  constexpr absl::string_view kHloText = R"(
f {
  p0 = f32[64] parameter(0)
  c0 = s32[] parameter(1)
  ROOT r = f32[10] dynamic-slice(p0, c0), dynamic_slice_sizes={10}
}

ENTRY entry_computation {
  p0 = f32[64] parameter(0)
  p1 = s32[] parameter(1)
  ROOT fusion = f32[10] fusion(p0, p1), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["32"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  parameters[1].Set<int32_t>({}, offset);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

// The offset of `ds` must dominate both concatenate branches.
TEST_P(EmitDynamicSliceTest, LowerDynamicSliceUsedByAllConcatenateOperands) {
  int32_t offset = GetParam();
  constexpr absl::string_view kHloText = R"hlo(
f {
  p0 = f32[64] parameter(0)
  c0 = s32[] parameter(1)
  ds = f32[16] dynamic-slice(p0, c0), dynamic_slice_sizes={16}
  ROOT concat = f32[32] concatenate(ds, ds), dimensions={0}
}

ENTRY entry_computation {
  p0 = f32[64] parameter(0)
  p1 = s32[] parameter(1)
  ROOT fusion = f32[32] fusion(p0, p1), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["16"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  parameters[1].Set<int32_t>({}, offset);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

TEST_P(EmitDynamicSliceTest, LowerDynamicSliceOfWithDimensions) {
  constexpr absl::string_view kHloText = R"(
HloModule m

f {
  p0 = s32[64, 32] parameter(0)
  off0 = s32[] parameter(1)
  off1 = s32[] parameter(2)
  ROOT r = s32[10, 5] dynamic-slice(p0, off0, off1), dynamic_slice_sizes={10, 5}
}

ENTRY entry_computation {
  p0 = s32[64, 32] parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = s32[10, 5] fusion(p0, p1, p2), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["32", "8"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  int32_t offset = GetParam();
  parameters[1].Set<int32_t>({}, offset);
  parameters[2].Set<int32_t>({}, offset);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

TEST_P(EmitDynamicSliceTest, LowerDynamicSliceCoveringWholeInput) {
  constexpr absl::string_view kHloText = R"(
f {
  p0 = s32[64, 32] parameter(0)
  c0 = s32[] parameter(1)
  c1 = s32[] parameter(2)
  ROOT r = s32[10, 32] dynamic-slice(p0, c0, c1), dynamic_slice_sizes={10, 32}
}

ENTRY entry_computation {
  p0 = s32[64, 32] parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = s32[10, 32] fusion(p0, p1, p2), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["32", "8"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  int32_t offset = GetParam();
  parameters[1].Set<int32_t>({}, offset);
  parameters[2].Set<int32_t>({}, offset);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

TEST_P(EmitDynamicSliceTest, LowerDynamicSliceWithConstantOffset) {
  int32_t offset = GetParam();
  std::string kHloText =
      absl::StrReplaceAll(R"(
f {
  p0 = s32[64, 32, 16] parameter(0)
  c50 = s32[] constant(50)
  p1 = s32[] parameter(1)
  c0 = s32[] constant(_offset_)
  ROOT r = s32[10, 10, 8] dynamic-slice(p0, c50, p1, c0), dynamic_slice_sizes={10, 10, 8}
}

ENTRY entry_computation {
  p0 = s32[64, 32, 16] parameter(0)
  p1 = s32[] parameter(1)
  ROOT fusion = s32[10, 10, 8] fusion(p0, p1), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["32", "8", "8"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})",
                          {{"_offset_", absl::StrCat(offset)}});
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

TEST_P(EmitDynamicSliceTest, LowerDynamicSliceOfDot) {
  const std::string kHloText = R"(
fdot {
  p0 = f32[64,32] parameter(0)
  p1 = f32[64,512] parameter(1)
  p2 = s32[] parameter(2)
  gemm = f32[32,512] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[32]}
  c0 = s32[] constant(0)
  ROOT d = f32[8,16] dynamic-slice(gemm, c0, p2), dynamic_slice_sizes={8,16}
}

ENTRY entry {
  p0 = pred[64,32] parameter(0)
  p1 = pred[64,512] parameter(1)
  p2 = s32[] parameter(2)
  p0_f32 = f32[64,32] convert(p0)
  p1_f32 = f32[64,512] convert(p1)
  ROOT fusion = f32[8,16] fusion(p0_f32, p1_f32, p2),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16", "64"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  int32_t offset = GetParam();
  parameters[2].Set<int32_t>({}, offset);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

TEST_P(EmitDynamicSliceTest, LowerDotOfDynamicSlice) {
  constexpr absl::string_view kHloText = R"(
fdot {
  p0 = f32[40,80] parameter(0)
  p1 = f32[64,32] parameter(1)
  off0 = s32[] parameter(2)
  off1 = s32[] parameter(3)
  ds = f32[32,64] dynamic-slice(p0, off0, off1), dynamic_slice_sizes={32,64}
  ROOT dot = f32[32,32] dot(ds, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[32]}
}

ENTRY entry {
  p0 = f32[40,80] parameter(0)
  p1 = f32[64,32] parameter(1)
  off0 = s32[] parameter(2)
  off1 = s32[] parameter(3)
  ROOT fusion = f32[32,32] fusion(p0, p1, off0, off1),
    kind=kCustom, calls=fdot,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["16", "16"]}],
        "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  int32_t offset = GetParam();
  parameters[2].Set<int32_t>({}, offset);
  parameters[3].Set<int32_t>({}, offset + 3);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters),
      ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-6}));
}

TEST_P(EmitDynamicSliceTest, LowerBatchedDotOfDynamicSlice) {
  constexpr absl::string_view kHloText = R"(
fdot {
  p0 = f32[40,7,80] parameter(0)
  p1 = f32[4,64,32] parameter(1)
  off0 = s32[] parameter(2)
  off1 = s32[] parameter(3)
  off2 = s32[] parameter(4)
  ds = f32[32,4,64] dynamic-slice(p0, off0, off1, off2),
    dynamic_slice_sizes={32,4,64}
  ROOT dot = f32[4,32,32] dot(ds, p1),
    lhs_batch_dims={1}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[32]}
}

ENTRY entry {
  p0 = f32[40,7,80] parameter(0)
  p1 = f32[4,64,32] parameter(1)
  off0 = s32[] parameter(2)
  off1 = s32[] parameter(3)
  off2 = s32[] parameter(4)
  ROOT fusion = f32[4,32,32] fusion(p0, p1, off0, off1, off2),
    kind=kCustom, calls=fdot,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1", "16", "16"]}],
        "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  int32_t offset = GetParam();
  parameters[2].Set<int32_t>({}, offset);
  parameters[3].Set<int32_t>({}, offset + 1);
  parameters[4].Set<int32_t>({}, offset + 2);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters),
      ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-6}));
}

TEST_F(TritonEmitterTest, CodegenDynamicSliceWithCorrectOffsets) {
  constexpr absl::string_view kHloText = R"(
fdot {
  lhs = f32[64,16] parameter(0)
  rhs = f32[4,40,80] parameter(1)
  off0 = s32[] parameter(2)
  off1 = s32[] parameter(3)
  off2 = s32[] parameter(4)
  ds = f32[1,32,64] dynamic-slice(rhs, off0, off1, off2),
    dynamic_slice_sizes={1,32,64}
  bitcast = f32[32,64] bitcast(ds)
  ROOT dot = f32[16,32] dot(lhs, bitcast),
    lhs_contracting_dims={0}, rhs_contracting_dims={1},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[32]}
}

ENTRY entry {
  p0 = f32[64,16] parameter(0)
  p1 = f32[4,40,80] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  p4 = s32[] parameter(4)
  ROOT fusion = f32[16,32] fusion(p0, p1, p2, p3, p4),
    kind=kCustom, calls=fdot,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["16", "16"]}],
        "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
})";
  EXPECT_THAT(CreateTritonIrFromHloTextAndFileCheck(kHloText, "fdot", R"(
    CHECK-DAG: #[[MAP1:.*]] = #xla.indexing_map<"(pid, d1) -> (pid * 16 + d1), domain: pid in [0, 1], d1 in [0, 8]">
    CHECK-DAG: #[[MAP2:.*]] = #xla.indexing_map<"(d0, d1) -> (d0 * 32 + d1), domain: d0 in [0, 1], d1 in [0, 16]">
    CHECK: xtile.entry_func @triton_fn({{.*}}%[[RHS:[A-Za-z0-9]+]]: memref<4x40x80xf32>{{.*}}%[[PID:[A-Za-z0-9]+]]: index
    CHECK: %[[OFF0:.*]] = arith.index_cast
    CHECK: scf.for %[[IV:[A-Za-z0-9]+]] =
    CHECK: %[[OFF1:.*]] = xla.apply_indexing #[[MAP1]](%[[PID]], %{{.*}})
    CHECK: %[[OFF2:.*]] = xla.apply_indexing #[[MAP2]](%[[IV]], %{{.*}})
    CHECK: xtile.extract %[[RHS]][%[[OFF0]], %[[OFF1]], %[[OFF2]]] [1, 16, 32] [1, 1, 1]
    CHECK: tt.dot
  )"),
              IsOk());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  parameters[2].Set<int32_t>({}, 2);
  parameters[3].Set<int32_t>({}, 5);
  parameters[4].Set<int32_t>({}, 11);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters),
      ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-6}));
}

TEST_F(TritonEmitterTest, LowerDynamicSliceOfAdd) {
  constexpr absl::string_view kHloText = R"(
HloModule m

f {
  p0 = s32[64] parameter(0)
  p1 = s32[] parameter(1)
  c7 = s32[] constant(7)
  add = s32[] add(c7, p1)
  ROOT r = s32[10] dynamic-slice(p0, add), dynamic_slice_sizes={10}
}

ENTRY entry_computation {
  p0 = s32[64] parameter(0)
  p1 = s32[] parameter(1)
  ROOT fusion = s32[10] fusion(p0, p1), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["32"]}],
        "num_warps":1,"num_ctas":1,"num_stages":1}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> parameters,
                       MakeFakeArguments(module.get()));
  parameters[1].Set<int32_t>({}, 13);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      std::move(module), LiteralUtil::MakePointers(parameters), kExactMatch));
}

class TritonDevicelessTest : public HloHardwareIndependentTestBase,
                             public XTileTestBase {};

// TODO(b/353484968): Tests that don't run RunAndCompareNoHloPasses should be
// moved to deviceless test file.
TEST_F(TritonDevicelessTest, TestGenericEmitterWithSoftMaxSingleParameter) {
  constexpr absl::string_view kHloText = R"(
HloModule t
add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  parameter_0 = f32[125,127]{1,0} parameter(0)
  multiply_0 = f32[125,127]{1,0} multiply(parameter_0, parameter_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[125]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  broadcast_4 = f32[125,127]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[125,127]{1,0} multiply(multiply_0, broadcast_4)
}

ENTRY main {
  param_0 = f32[125,127]{1,0} parameter(0)
  ROOT triton_softmax = f32[125,127]{1,0} fusion(param_0),
    kind=kCustom, calls=triton_softmax_computation, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1", "128"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(std::move(module), "triton_softmax_computation",
                                R"(
CHECK:        xtile.entry_func @xtile_dialect_fn(%[[P0:.*]]: {{.*}}, %[[P1:.*]]: {{.*}}, %[[PID:[^:]*]]: index{{( \{xla.range = \[0 : index, 124 : index\]\})?}})
CHECK-DAG:        %[[C_0:.*]] = arith.constant 0 : index
CHECK:       xtile.extract %[[P0]]
CHECK-SAME:       [%[[PID]], %{{.*}}] [1, 128] [1, 1]
CHECK:            stablehlo.reduce{{.*}} applies stablehlo.add
CHECK:            stablehlo.multiply
CHECK-SAME:       tensor<1x128xf32>
CHECK:            xtile.insert {{.*}}[%[[PID]], %{{.*}}] [1, 128] [1, 1]
CHECK:            return
CHECK:        }
)"));

  EXPECT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:        xtile.entry_func @xtile_dialect_fn(%[[P0:.*]]: {{.*}}, %[[P1:.*]]: {{.*}}, %[[PID:[^:]*]]: index{{( \{xla.range = \[0 : index, 124 : index\]\})?}})
CHECK-DAG:        %[[C_0:.*]] = arith.constant 0 : index
CHECK:       xtile.extract %[[P0]]
CHECK-SAME:       [%[[PID]], %{{.*}}] [1, 128] [1, 1]
CHECK:            tt.reduce
CHECK-NEXT:       ^bb0(%[[ARG2:[^:]*]]: f32, %[[ARG3:[^:]*]]: f32):
CHECK-NEXT:           %[[ADD:.*]] = arith.addf %[[ARG2]], %[[ARG3]] : f32
CHECK-NEXT:           tt.reduce.return %[[ADD]] : f32
CHECK-NEXT:       }) : (tensor<1x128xf32>) -> tensor<1xf32>
CHECK:            arith.mulf
CHECK-SAME:       tensor<1x128xf32>
CHECK:            xtile.insert {{.*}}[%[[PID]], %{{.*}}] [1, 128] [1, 1]
CHECK:            return
CHECK:        }
)",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_softmax_computation")));
}

// TODO(b/353484968): Tests that don't run RunAndCompareNoHloPasses should be
// moved to deviceless test file.
TEST_F(TritonDevicelessTest, TestGenericEmitterWithMultipleParameters) {
  constexpr absl::string_view kHloText = R"(
HloModule t

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f32[125,127]{1,0} parameter(0)
  param_1 = f32[127]{0} parameter(1)
  broadcast_0 = f32[125,127]{1,0} broadcast(param_1), dimensions={1}
  multiply_0 = f32[125,127]{1,0} multiply(param_0, broadcast_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[125]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  broadcast_4 = f32[125,127]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[125,127]{1,0} multiply(multiply_0, broadcast_4)
}

ENTRY main {
  param_0 = f32[125,127]{1,0} parameter(0)
  param_1 = f32[127]{0} parameter(1)
  ROOT triton_softmax = f32[125,127]{1,0} fusion(param_0, param_1),
    kind=kCustom, calls=triton_softmax_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1", "128"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(std::move(module), "triton_softmax_computation",
                                R"(
CHECK:         xtile.entry_func @xtile_dialect_fn(
CHECK-SAME:                      %[[P0:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                      %[[P1:[A-Za-z0-9_]*]]: memref<127xf32>
CHECK-SAME:                      %[[P2:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                      %[[TID:[A-Za-z0-9_]*]]: index{{( \{xla.range = \[0 : index, 124 : index\]\})?}})
CHECK:            xtile.extract %[[P0]][%[[TID]], %{{.*}}] [1, 128] [1, 1] : {{.*}} -> tensor<1x128xf32>
CHECK:            %{{.*}} = arith.constant 0 : index
CHECK:            xtile.extract %[[P1]][%{{.*}}] [128] [1] : {{.*}} -> tensor<128xf32>
CHECK:            stablehlo.reduce{{.*}} applies stablehlo.add
CHECK:            stablehlo.multiply
CHECK-DAG:        xtile.insert {{.*}} into %[[P2]]
CHECK-SAME:       [%[[TID]], %{{.*}}] [1, 128] [1, 1] : tensor<1x128xf32>
)"));

  EXPECT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:         xtile.entry_func @xtile_dialect_fn(
CHECK-SAME:                      %[[P0:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                      %[[P1:[A-Za-z0-9_]*]]: memref<127xf32>
CHECK-SAME:                      %[[P2:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                      %[[TID:[A-Za-z0-9_]*]]: index{{( \{xla.range = \[0 : index, 124 : index\]\})?}})
CHECK:            xtile.extract %[[P0]][%[[TID]], %{{.*}}] [1, 128] [1, 1] : {{.*}} -> tensor<1x128xf32>
CHECK:            xtile.extract %[[P1]][%{{.*}}] [128] [1] : {{.*}} -> tensor<128xf32>
CHECK:            tt.reduce
CHECK-NEXT:       ^bb0(%[[ARG3:[^:]*]]: f32, %[[ARG4:[^:]*]]: f32):
CHECK-NEXT:           %[[ADD:.*]] = arith.addf %[[ARG3]], %[[ARG4]] : f32
CHECK-NEXT:           tt.reduce.return %[[ADD]] : f32
CHECK-NEXT:       }) : (tensor<1x128xf32>) -> tensor<1xf32>
CHECK:            arith.mulf
CHECK-DAG:        xtile.insert {{.*}} into %[[P2]]
CHECK-SAME:       [%[[TID]], %{{.*}}] [1, 128] [1, 1] : tensor<1x128xf32>
)",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_softmax_computation")));
}

// TODO(b/353484968): Tests that don't run RunAndCompareNoHloPasses should be
// moved to deviceless test file.
TEST_F(TritonDevicelessTest, EmitterFailsIfComputeCapabilityIsBelowAmpere) {
  constexpr absl::string_view kHloText = R"(
triton_computation {
  p0 = f32[10,10] parameter(0)
  p1 = f32[10,10] parameter(1)
  ROOT add = f32[10,10] add(p0, p1)
}

ENTRY entry {
  p0 = f32[10,10] parameter(0)
  p1 = f32[10,10] parameter(1)
  ROOT r = f32[10,10] fusion(p0, p1),
    kind=kCustom, calls=triton_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","1"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo(se::CudaComputeCapability(7, 0));
  mlir::MLIRContext mlir_context;
  llvm::Triple target_triple(nvptx::TargetTriple());
  std::string data_layout(nvptx::DataLayout());

  EXPECT_THAT(
      TritonWrapper("test_fn", *triton_fusion,
                    se::CudaComputeCapability{se::CudaComputeCapability::kVolta,
                                              /*minor=*/0},
                    dev_info, BlockLevelParameters(), target_triple,
                    data_layout, mlir_context),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("Triton support is only enabled for Ampere GPUs "
                         "(compute capability 8.0) and up, but got")));
}

TEST_F(TritonDevicelessTest, RejectsPackedFp4OddMinorOffset) {
  constexpr absl::string_view kHloText = R"(
HloModule m

triton_dot {
  lhs_param = f4e2m1fn[128,258]{1,0:E(4)} parameter(0)
  lhs = f4e2m1fn[128,256]{1,0:E(4)} slice(lhs_param), slice={[0:128], [1:257]}
  rhs = f4e2m1fn[256,128]{1,0:E(4)} parameter(1)
  lhs_scale = f8e8m0fnu[128,8]{1,0} parameter(2)
  rhs_scale = f8e8m0fnu[8,128]{1,0} parameter(3)
  ROOT _ = bf16[128,128]{1,0} scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[128]}
}

ENTRY e {
  lhs = f4e2m1fn[128,258]{1,0:E(4)} parameter(0)
  rhs = f4e2m1fn[256,128]{1,0:E(4)} parameter(1)
  lhs_scale = f8e8m0fnu[128,8]{1,0} parameter(2)
  rhs_scale = f8e8m0fnu[8,128]{1,0} parameter(3)
  ROOT fusion = bf16[128,128]{1,0} fusion(lhs, rhs, lhs_scale, rhs_scale),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config":{"kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["128","128"]}],
        "num_warps":"4","num_ctas":"1","num_stages":"1"}}}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(
      CreateXTileIrAndFileCheck(std::move(module), "triton_dot", ""),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr("Packed storage requires offset in dimension 1 "
                               "to be divisible by 2")));
}

TEST_F(TritonDevicelessTest, EmitsPackedFp4StorageForEvenMinorOffset) {
  constexpr absl::string_view kHloText = R"(
HloModule m

triton_dot {
  lhs_param = f4e2m1fn[128,260]{1,0:E(4)} parameter(0)
  lhs = f4e2m1fn[128,256]{1,0:E(4)} slice(lhs_param), slice={[0:128], [2:258]}
  rhs = f4e2m1fn[256,128]{1,0:E(4)} parameter(1)
  lhs_scale = f8e8m0fnu[128,8]{1,0} parameter(2)
  rhs_scale = f8e8m0fnu[8,128]{1,0} parameter(3)
  ROOT _ = bf16[128,128]{1,0} scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[128]}
}

ENTRY e {
  lhs = f4e2m1fn[128,260]{1,0:E(4)} parameter(0)
  rhs = f4e2m1fn[256,128]{1,0:E(4)} parameter(1)
  lhs_scale = f8e8m0fnu[128,8]{1,0} parameter(2)
  rhs_scale = f8e8m0fnu[8,128]{1,0} parameter(3)
  ROOT fusion = bf16[128,128]{1,0} fusion(lhs, rhs, lhs_scale, rhs_scale),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config":{"kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["128","128"]}],
        "num_warps":"4","num_ctas":"1","num_stages":"1"}}}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(CreateXTileIrAndFileCheck(std::move(module), "triton_dot", R"(
CHECK: #[[$LHS_OFFSET_MAP:.*]] = #xla.indexing_map<{{.*[+] 2.*}}>
CHECK: xtile.entry_func @xtile_dialect_fn(%[[LHS_ARG:[A-Za-z0-9_]*]]: memref<128x130xi8>
CHECK-SAME: %[[RHS_ARG:[A-Za-z0-9_]*]]: memref<256x64xi8>
CHECK: %[[LHS_LOGICAL_OFFSET:.*]] = xla.apply_indexing #[[$LHS_OFFSET_MAP]](%{{.*}})
CHECK: %[[C2:.*]] = arith.constant 2 : index
CHECK: %[[LHS_STORAGE_OFFSET:.*]] = arith.divsi %[[LHS_LOGICAL_OFFSET]], %[[C2]] : index
CHECK: %[[LHS:.*]] = xtile.extract %[[LHS_ARG]][%{{.*}}, %[[LHS_STORAGE_OFFSET]]] [128, 64] [1, 1] : memref<128x130xi8> -> tensor<128x64xi8>
CHECK: %[[RHS:.*]] = xtile.extract %[[RHS_ARG]][%{{.*}}, %{{.*}}] [128, 64] [1, 1] : memref<256x64xi8> -> tensor<128x64xi8>
CHECK: xtile.dot_scaled %[[LHS]]
CHECK-SAME: %[[RHS]]
CHECK-SAME: lhs_elem_type = f4E2M1FN, rhs_elem_type = f4E2M1FN
)"),
              absl_testing::IsOk());
}

// TODO(b/353484968): Tests that don't run RunAndCompareNoHloPasses should be
// moved to deviceless test file.
TEST_F(TritonDevicelessTest,
       EmitterFailsIfFusionBackendConfigDoesNotSatisfyConstraints) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

max_computation {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(param_0, param_1)
}

fused_computation {
  param_0 = f32[8192,50304] parameter(0)
  constant = f32[] constant(-inf)
  reduce = f32[8192] reduce(param_0, constant), dimensions={1}, to_apply=max_computation
  broadcast = f32[8192,50304] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8192,50304] subtract(param_0, broadcast)
}

ENTRY entry_computation {
  param_0 = f32[8192,50304] parameter(0)
  ROOT fusion = f32[8192,50304] fusion(param_0),
    kind=kCustom, calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1024","1"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})"));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  auto compute_capability = se::CudaComputeCapability{
      se::CudaComputeCapability::kHopper, /*minor=*/0};
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo(compute_capability);
  mlir::MLIRContext mlir_context;
  llvm::Triple target_triple(nvptx::TargetTriple());
  std::string data_layout(nvptx::DataLayout());

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{1024, 1}};
  block_level_parameters.num_warps = 1;

  // Because of reduce, we need to load full rows from param_0 and the load tile
  // will be 1024 * 65536 = 67108864 elements, that is larger than the limit of
  // 1048576.
  EXPECT_THAT(
      TritonWrapper("test_fn", *triton_fusion, compute_capability, dev_info,
                    block_level_parameters, target_triple, data_layout,
                    mlir_context),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("constraints")));
}

// TODO(b/353484968): Tests that don't run RunAndCompareNoHloPasses should b
// moved to deviceless test file.
TEST_F(TritonDevicelessTest, TestGenericEmitterReductionFusion) {
  constexpr absl::string_view kHloText = R"(
HloModule t
add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_reduction_computation {
  parameter_0 = f32[125,127]{1,0} parameter(0)
  parameter_1 = f32[125]{0} parameter(1)
  multiply_0 = f32[125,127]{1,0} multiply(parameter_0, parameter_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[125]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  ROOT multiply = f32[125]{0} multiply(parameter_1, reduce_0)
}

ENTRY main {
  param_0 = f32[125,127]{1,0} parameter(0)
  param_1 = f32[125]{0} parameter(1)
  ROOT triton_reduction = f32[125]{0} fusion(param_0, param_1),
    kind=kCustom, calls=triton_reduction_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1"]}],
        "num_warps":"1",
        "num_ctas":"1",
          "num_stages":"1"}}}
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto xtile_module_and_hlo_module,
                       CreateXTileIrAndFileCheck(std::move(module),
                                                 "triton_reduction_computation",
                                                 R"(
CHECK:        xtile.entry_func @xtile_dialect_fn(%[[P0:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                               %[[P1:[A-Za-z0-9_]*]]: memref<125xf32>
CHECK-SAME:                               %[[P2:[A-Za-z0-9_]*]]: memref<125xf32>
CHECK-DAG:        xtile.extract {{.*}} -> tensor<1xf32>
CHECK-DAG:        xtile.extract {{.*}} -> tensor<1x128xf32>
CHECK: %[[REDUCE:.*]] = stablehlo.reduce(%[[REDUCE_ARG:.*]] init: %{{.*}}) applies stablehlo.add across dimensions = [1] : (tensor<1x128xf32>,    tensor<f32>) -> tensor<1xf32>
CHECK:            stablehlo.multiply {{.*}} tensor<1xf32>
CHECK:            xtile.insert {{.*}} : tensor<1xf32>
)"));

  EXPECT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:        xtile.entry_func @xtile_dialect_fn(%[[P0:[A-Za-z0-9_]*]]: memref<125x127xf32>
CHECK-SAME:                               %[[P1:[A-Za-z0-9_]*]]: memref<125xf32>
CHECK-SAME:                               %[[P2:[A-Za-z0-9_]*]]: memref<125xf32>
CHECK-DAG:        xtile.extract {{.*}} -> tensor<1xf32>
CHECK-DAG:        xtile.extract {{.*}} -> tensor<1x128xf32>
CHECK:            tt.reduce
CHECK:              (tensor<1x128xf32>) -> tensor<1xf32>
CHECK:            arith.mulf {{.*}} tensor<1xf32>
CHECK:            xtile.insert {{.*}} : tensor<1xf32>
)",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_reduction_computation")));
}

TEST_F(TritonEmitterTest,
       TestGenericEmitterWithReductionAndMultidimensionalTile) {
  constexpr absl::string_view kHloText = R"(
HloModule t
max {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT max = f32[] maximum(Arg_0, Arg_1)
}

triton_reduction_computation {
  parameter_0 = f32[4,12,125,127]{3,2,1,0} parameter(0)
  constant_0 = f32[] constant(-inf)
  ROOT reduce = f32[4,12,125]{2,1,0} reduce(parameter_0, constant_0), dimensions={3}, to_apply=max
}

ENTRY main {
  param_0 = f32[4,12,125,127]{3,2,1,0} parameter(0)
  ROOT triton_reduce = f32[4,12,125]{2,1,0} fusion(param_0),
    kind=kCustom, calls=triton_reduction_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["2","8","16"]}],
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})";

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

// Dimension 2 (151) is padded to a tile of 256. Padding lanes load as 0, so
// the add makes them 1; they must be masked for every reduced dimension.
TEST_F(TritonEmitterTest, MultiDimReductionMasksAllPaddedDimensions) {
  constexpr absl::string_view kHloText = R"(
HloModule m

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT r = f32[] add(x, y)
}

triton_computation {
  p = f32[2,64,151] parameter(0)
  one = f32[] constant(1)
  ones = f32[2,64,151] broadcast(one), dimensions={}
  a = f32[2,64,151] add(p, ones)
  zero = f32[] constant(0)
  ROOT r = f32[64] reduce(a, zero), dimensions={0,2}, to_apply=add
}

ENTRY main {
  p = f32[2,64,151] parameter(0)
  ROOT fusion = f32[64] fusion(p), kind=kCustom, calls=triton_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["16"]}],
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})";

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_F(TritonEmitterTest, TestSoftMaxWithTileElementsNotAllContiguous) {
  constexpr absl::string_view kHloText = R"(
HloModule m

region {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(param_0, param_1)
}

triton_softmax_computation {
  constant.1 = f32[] constant(0)
  broadcast.2 = f32[4,4,8] broadcast(constant.1), dimensions={}
  param_0.1 = f32[4,4,8] parameter(0)
  constant = f32[] constant(0)
  reduce = f32[4,4] reduce(param_0.1, constant), dimensions={2}, to_apply=region
  broadcast = f32[4,4,8] broadcast(reduce), dimensions={0,1}
  multiply = f32[4,4,8] multiply(broadcast.2, broadcast)
  ROOT add.2 = f32[4,4,8] add(multiply, broadcast)
}

ENTRY entry_computation {
  param_0.2 = f32[4,4,8] parameter(0)
  ROOT fusion = f32[4,4,8] fusion(param_0.2), kind=kCustom,
    calls=triton_softmax_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["2","2","8"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}

})";
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{/*aabs=*/1e-6,
                                                           /*arel=*/1e-6}));
}

// Parameterized to make sure that slices are also handled correctly when TMA is
// enabled.
TEST_P(TmaParameterizedTritonEmitterTest, TestSliceWithTileThatNeedsMasking) {
  constexpr absl::string_view kHloTextTemplate = R"(
HloModule m

fused_computation {
  p = f32[128,32] parameter(0)
  ROOT slice = f32[12,5] slice(p), slice={[116:128], [20:25]}
}

ENTRY entry_computation {
  p = f32[128,32] parameter(0)
  ROOT fusion = f32[12,5] fusion(p), kind=kCustom, calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["8","4"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1",
        "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized to make sure that tile strides are handled correctly when TMA
// is enabled.
TEST_P(TmaParameterizedTritonEmitterTest, TestSliceWithNonMinorDimStrides) {
  constexpr absl::string_view kHloTextTemplate = R"(
HloModule m

fused_computation {
  p = f32[128,64,32] parameter(0)
  ROOT slice = f32[12,16,16] slice(p), slice={[102:126:2], [6:38:2], [16:32]}
}

ENTRY entry_computation {
  p = f32[128,64,32] parameter(0)
  ROOT fusion = f32[12,16,16] fusion(p), kind=kCustom, calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["4","2","4"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1",
        "is_tma_allowed":"$0"}}}
})";
  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

TEST_F(TritonEmitterTest, TestSliceWithTileElementsNotAllContiguous) {
  constexpr absl::string_view kHloText = R"(
HloModule m

fused_computation {
  param_0 = f32[16,16,32] parameter(0)
  slice = f32[4,4,8] slice(param_0), slice={[2:10:2], [2:6], [3:11]}
  slice.1 = f32[4,4,8] slice(param_0), slice={[4:8], [8:16:2], [13:21]}
  ROOT add = f32[4,4,8] add(slice, slice.1)
}

ENTRY entry_computation {
  param_0 = f32[16,16,32] parameter(0)
  ROOT fusion = f32[4,4,8] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["2","2","8"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})";
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

TEST_P(TmaParameterizedTritonEmitterTest,
       TestSlice2DWithTileElementsNotAllContiguous) {
  constexpr absl::string_view kHloTextTemplate = R"(
HloModule m

fused_computation {
  param_0 = f32[16,32] parameter(0)
  slice = f32[4,16] slice(param_0), slice={[2:6], [3:19]}
  slice.1 = f32[4,16] slice(param_0), slice={[4:8], [13:29]}
  ROOT add = f32[4,16] add(slice, slice.1)
}

ENTRY entry_computation {
  param_0 = f32[16,32] parameter(0)
  ROOT fusion = f32[4,16] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["2","8"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1",
        "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

TEST_F(TritonEmitterTest, TestSliceWithTileElementsNotAllContiguousUnaligned) {
  constexpr absl::string_view kHloText = R"(
HloModule m

fused_computation {
  p = f32[7,7,75] parameter(0)
  ROOT slice = f32[3,2,14] slice(p), slice={[1:6:2], [2:6:3], [35:75:3]}
}

ENTRY entry_computation {
  p = f32[7,7,75] parameter(0)
  ROOT fusion = f32[3,2,14] fusion(p),
    kind=kCustom, calls=fused_computation, backend_config={
      "fusion_backend_config": {
        "kind":"__triton",
        "block_level_fusion_config": {
          "output_tiles":[{"sizes":["2","2","8"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

// Parameterized to make sure that when TMA flag is enabled, this test would
// correctly fall back to normal loads. This is due to the fact that the most
// minor dimension is not contiguous.
// TODO(b/419025213): To FileCheck here, we need to create a test wrapper that
// also invokes TritonXlaExtractInsertPass to check TTIR.
TEST_P(TmaParameterizedTritonEmitterTest,
       TestSlice2DWithTileElementsNotAllContiguousUnaligned) {
  constexpr absl::string_view kHloTextTemplate = R"(
HloModule m

fused_computation {
  p = f32[7,80] parameter(0)
  ROOT slice = f32[2,14] slice(p), slice={[2:6:3], [35:75:3]}
}

ENTRY entry_computation {
  p = f32[7,80] parameter(0)
  ROOT fusion = f32[2,14] fusion(p),
    kind=kCustom, calls=fused_computation, backend_config={
      "fusion_backend_config": {
        "kind":"__triton",
        "block_level_fusion_config": {
          "output_tiles":[{"sizes":["2","8"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized to test TMA with various dimensionalities for loads/stores.
TEST_P(TmaParameterizedTritonEmitterTest,
       ReshapeIntoBroadcastIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
  param_0 = f32[128,256]{1,0} parameter(0)
  reshape = f32[64,2,256]{2,1,0} reshape(param_0)
  ROOT broadcast = f32[64,2,256,16]{3,2,1,0} broadcast(reshape), dimensions={0,1,2}
}

ENTRY main {
  param_0 = f32[128,256]{1,0} parameter(0)
  ROOT triton_fusion = f32[64,2,256,16]{3,2,1,0} fusion(param_0), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["2","2","4","4"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);

  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(hlo_text, "triton_computation", R"(
CHECK: stablehlo.reshape
)"));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK: tt.reshape
)",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_computation")));

  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

TEST_F(TritonEmitterTest, BitcastIntoBroadcastIsLoweredCorrectly) {
  constexpr absl::string_view kHloText = R"(
triton_computation {
  param_0 = f32[128,256]{1,0} parameter(0)
  bitcast = f32[64,2,256]{2,1,0} bitcast(param_0)
  ROOT broadcast = f32[64,2,256,2]{3,2,1,0} broadcast(bitcast), dimensions={0,1,2}
}

ENTRY main {
  param_0 = f32[128,256]{1,0} parameter(0)
  ROOT triton_fusion = f32[64,2,256,2]{3,2,1,0} fusion(param_0), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["4","2","8","2"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(kHloText, "triton_computation", R"(
CHECK: stablehlo.reshape
)"));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK: tt.reshape
)",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_computation")));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

TEST_P(TmaParameterizedTritonEmitterTest,
       SimpleBitcastNormalizedLayoutIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
  p = s16[16,32,64]{2,1,0} parameter(0)
  ROOT bitcast = s16[16,32,64] bitcast(p)
}

ENTRY entry_computation {
  p = s16[16,32,64]{2,1,0} parameter(0)
  ROOT fusion = s16[16,32,64] fusion(p), kind=kCustom, calls=triton_computation,
    backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
      "output_tiles":[{"sizes":["16","16","32"]}],
      "num_warps":"1",
      "num_ctas":"1",
      "num_stages":"1",
      "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized the test to make sure that non-canonical layouts are handled
// correctly when TMA is enabled.
TEST_P(TmaParameterizedTritonEmitterTest,
       SimpleBitcastNonNormalizedInputLayoutIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
  p = s32[64,32,16]{0,1,2} parameter(0)
  ROOT bitcast = s32[16,32,64] bitcast(p)
}

ENTRY entry_computation {
  p = s32[64,32,16]{0,1,2} parameter(0)
  ROOT fusion = s32[16,32,64] fusion(p), kind=kCustom, calls=triton_computation,
    backend_config={
    "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["16","16","32"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1",
        "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized the test to make sure that non-canonical layouts are handled
// correctly when TMA is enabled.
TEST_P(TmaParameterizedTritonEmitterTest,
       SimpleBitcastNonNormalizedOutputLayoutIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
p = s32[64,16] parameter(0)
ROOT bitcast = s32[16,64]{0,1} bitcast(p)
}

ENTRY entry_computation {
p = s32[64,16] parameter(0)
ROOT fusion = s32[16,64]{0,1} fusion(p), kind=kCustom, calls=triton_computation,
backend_config={
"fusion_backend_config":{
 "kind":"__triton",
 "block_level_fusion_config":{
   "output_tiles":[{"sizes":["16","32"]}],
   "num_warps":"1",
   "num_ctas":"1",
   "num_stages":"1",
   "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized the test to make sure that non-canonical layouts are handled
// correctly when TMA is enabled.
TEST_P(
    TmaParameterizedTritonEmitterTest,
    SimpleBitcastNonNormalizedOutputLayoutAndBitcastConvertIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
p = f32[64,15] parameter(0)
bitcast = s32[15,64]{0,1} bitcast(p)
ROOT negate = s32[15,64]{0,1} negate(bitcast)
}

ENTRY entry_computation {
p = f32[64,15] parameter(0)
ROOT fusion = s32[15,64]{0,1} fusion(p), kind=kCustom, calls=triton_computation,
backend_config={
"fusion_backend_config":{
 "kind":"__triton",
 "block_level_fusion_config":{
   "output_tiles":[{"sizes":["15","32"]}],
   "num_warps":"1",
   "num_ctas":"1",
   "num_stages":"1",
   "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// When TMA is enabled, it is important to test this in an end-to-end fashion.
// This test covers the logic that adjusts box_dims based on the swizzle mode.
// See tensorflow/compiler/xla/backends/gpu/codegen/triton/tma_utils.cc.
TEST_P(TmaParameterizedTritonEmitterTest,
       ContiguousDimensionExceedsSwizzleLimitIsLoweredCorrectly) {
  constexpr absl::string_view kHloTextTemplate = R"(
triton_computation {
p = s32[16,128] parameter(0)
ROOT bitcast = s32[16,128] bitcast(p)
}

ENTRY entry_computation {
p = s32[16,128] parameter(0)
ROOT fusion = s32[16,128] fusion(p), kind=kCustom, calls=triton_computation,
backend_config={
"fusion_backend_config":{
 "kind":"__triton",
 "block_level_fusion_config":{
 "output_tiles":[{"sizes":["16","64"]}],
 "num_warps":"1",
 "num_ctas":"1",
 "num_stages":"1",
 "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// TODO(b/390559452): Capture the iteration order from the propagated tiling.
// When computing the tiling separately we need to use the same iteration order.
TEST_F(TritonEmitterTest, DISABLED_Transpose3DWithExtraOutput) {
  constexpr absl::string_view kHloText = R"(
HloModule m

fused_computation {
  param_0.1 = f32[15,7,3] parameter(0)
  abs = f32[15,7,3] abs(param_0.1)
  transpose = f32[3,15,7] transpose(abs), dimensions={2,0,1}
  ROOT tuple = (f32[3,15,7], f32[15,7,3]) tuple(transpose, abs)
}

ENTRY entry_computation {
  param_0.2 = f32[15,7,3] parameter(0)
  ROOT fusion = (f32[3,15,7], f32[15,7,3]) fusion(param_0.2), kind=kCustom,
    calls=fused_computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["1","8","4"]},{"sizes":["4","8","1"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";

  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(kHloText, "fused_computation", R"(
CHECK:         %[[TILE:.*]] = xtile.extract {{.*}} -> tensor<15x7x3xf32> to tensor<8x4x1xf32>
CHECK-NOT:     xtile.extract
CHECK:         %[[ABS:.*]] = math.absf %[[TILE]]
CHECK:         stablehlo.transpose %[[ABS]], dims = [2, 0, 1] : (tensor<8x4x1xf32>) -> tensor<1x8x4xf32>
CHECK-COUNT-2: xtile.insert
          )"));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:         %[[TILE:.*]] = xtile.extract {{.*}} -> tensor<15x7x3xf32> to tensor<8x4x1xf32>
CHECK-NOT:     xtile.extract
CHECK:         %[[ABS:.*]] = math.absf %[[TILE]]
CHECK:         tt.trans %[[ABS]] {order = array<i32: 2, 0, 1>} : tensor<8x4x1xf32> -> tensor<1x8x4xf32>
CHECK-COUNT-2: xtile.insert
  )",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "fused_computation")));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

class IotaEmitterParametrizedTest
    : public TritonEmitterTest,
      public ::testing::WithParamInterface<PrimitiveType> {};

TEST_P(IotaEmitterParametrizedTest, Iota4DIsCodegeneratedCorrectly) {
  auto data_type = GetParam();
  const std::string kHloText =
      absl::Substitute(R"(
triton_computation {
  ROOT iota = $0[3,4,1000,5] iota(), iota_dimension=2
}

ENTRY main {
  ROOT triton_fusion = $0[3,4,1000,5] fusion(),
    kind=kCustom, calls=triton_computation, backend_config={
      "fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["1","2","64","8"]}],
        "num_warps":"1",
        "num_ctas":"1",
        "num_stages":"1"}}}
})",
                       primitive_util::LowercasePrimitiveTypeName(data_type));

  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(kHloText, "triton_computation", R"(
CHECK:      %[[RANGE:.*]] = stablehlo.iota dim = 0 : tensor<64xi32>
CHECK:      %[[MUL:.*]] = arith.muli %[[RANGE]], {{.*}} : tensor<64xi32>
CHECK:      arith.addi{{.*}} %[[MUL]]
            // Omit the data type below, since it depends on a test parameter
            // and is not abbreviated the same as in HLO.
CHECK:      stablehlo.broadcast_in_dim {{.*}}, dims = [2] : {{.*}}
          )"));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:      %[[RANGE:.*]] = tt.make_range {{.*}} : tensor<64xi32>
CHECK:      arith.addi{{.*}} %[[RANGE]]
            // Omit the data type below, since it depends on a test parameter
            // and is not abbreviated the same as in HLO.
CHECK:      tt.broadcast {{.*}} -> tensor<1x2x64x8x
  )",
      GetFusionInstruction(*xtile_module_and_hlo_module.second,
                           "triton_computation")));

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

std::string TypeTestParamToString(
    const ::testing::TestParamInfo<PrimitiveType>& data) {
  return std::string(primitive_util::LowercasePrimitiveTypeName(data.param));
}

INSTANTIATE_TEST_SUITE_P(IotaEmitterParametrizedTestSuite,
                         IotaEmitterParametrizedTest,
                         ::testing::ValuesIn({S8, S16, S32, S64, BF16, F16, F32,
                                              F64}),
                         TypeTestParamToString);

// Reproducer from b/384110192.
TEST_F(TritonEmitterTest,
       FusionWithOutputContainingMoreThanInt32MaxElementsExecutesCorrectly) {
  if (GpuComputeCapability().IsRocm()) {
    GTEST_SKIP() << "Requires more than 4GB GPU memory, exceeds ROCm RBE "
                    "worker limits";
  }
  // The point here is to check the output of the Triton fusion. The `slice` op
  // at the end is inserted to allow the comparison of output to run in a
  // reasonable amount of time, and has been proven to still correctly capture
  // the indexing overflow behaviour of the Triton fusion that we're checking
  // for.
  constexpr absl::string_view kTritonHloText = R"(
computation {
  p0 = s8[256]{0} parameter(0)
  ROOT broadcast = s8[16777217,256]{1,0} broadcast(p0), dimensions={1}
}

ENTRY entry_computation {
  p0 = s8[256]{0} parameter(0)
  fusion = s8[16777217,256]{1,0} fusion(p0), kind=kCustom,
    calls=computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["2","256"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
  ROOT slice = s8[1000,256]{1,0} slice(fusion), slice={[16776217:16777217], [0:256]}
})";

  constexpr absl::string_view kEmittersHloText = R"(
computation {
  p0 = s8[256]{0} parameter(0)
  ROOT broadcast = s8[16777217,256]{1,0} broadcast(p0), dimensions={1}
}

ENTRY entry_computation {
  p0 = s8[256]{0} parameter(0)
  fusion = s8[16777217,256]{1,0} fusion(p0), kind=kCustom,
    calls=computation
  ROOT slice = s8[1000,256]{1,0} slice(fusion), slice={[16776217:16777217], [0:256]}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> triton_module,
                       ParseAndReturnVerifiedModule(kTritonHloText));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> emitters_module,
                       ParseAndReturnVerifiedModule(kEmittersHloText));

  const Shape& triton_fusion_shape = triton_module->entry_computation()
                                         ->root_instruction()
                                         ->operand(0)
                                         ->shape();

  ASSERT_GT(Product(triton_fusion_shape.dimensions()), 1l << 32);
  EXPECT_TRUE(RunAndCompareTwoModules(std::move(emitters_module),
                                      std::move(triton_module), kExactMatch,
                                      /*run_hlo_passes=*/false));
}

TEST_F(TritonEmitterTest, ConvertF16ToF8E5M2Exhaustive) {
  if (GpuComputeCapability().IsRocm()) {
    GTEST_SKIP() << "Triton's F16 to F8E5M2 conversion doesn't preserve "
                    "infinities on ROCm";
  }

  constexpr absl::string_view kHloTextTemplate = R"(
computation {
  p0 = f16[65536]{0} parameter(0)
  ROOT convert = f8e5m2[65536]{0} convert(p0)
}

ENTRY entry_computation {
  p0 = f16[65536]{0} constant({$0})
  ROOT fusion = f8e5m2[65536]{0} fusion(p0), kind=kCustom,
    calls=computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["256"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";

  std::vector<Eigen::half> all_f16_values;
  for (int i = 0; i < 65536; i++) {
    Eigen::half v =
        Eigen::numext::bit_cast<Eigen::half>(static_cast<uint16_t>(i));
    // TODO(b/396595945): Triton's F16 to F8E5M2 conversion uses satfinite
    // semantics and saturates values that overflow to infinity.
    if (Eigen::numext::isinf(static_cast<tsl::float8_e5m2>(v))) {
      v = Eigen::half(0.0f);
    }
    all_f16_values.push_back(v);
  }

  std::string hlo_text =
      absl::Substitute(kHloTextTemplate, absl::StrJoin(all_f16_values, ", "));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));

  EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(module), kExactMatch));
}

TEST_F(TritonEmitterTest, ConvertS4ToS8Exhaustive) {
  constexpr absl::string_view kHloText = R"(
computation {
  p0 = s4[16]{0:E(4)} parameter(0)
  ROOT convert = s8[16]{0} convert(p0)
}

ENTRY entry_computation {
  p0 = s4[16]{0:E(4)} parameter(0)
  ROOT fusion = s8[16]{0} fusion(p0), kind=kCustom,
    calls=computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));

  auto values = {s4(-8), s4(-7), s4(-6), s4(-5), s4(-4), s4(-3), s4(-2), s4(-1),
                 s4(0),  s4(1),  s4(2),  s4(3),  s4(4),  s4(5),  s4(6),  s4(7)};
  Literal literal = LiteralUtil::CreateR1<s4>(values);
  EXPECT_TRUE(
      RunAndCompareNoHloPasses(std::move(module), {&literal}, kExactMatch));
}

TEST_P(TmaParameterizedTritonEmitterTest, ConvertS4ToS8For2D) {
  constexpr absl::string_view kHloTextTemplate = R"(
computation {
  p0 = s4[64,64]{1,0:E(4)} parameter(0)
  ROOT convert = s8[64,64]{1,0} convert(p0)
}

ENTRY entry_computation {
  p0 = s4[64,64]{1,0:E(4)} parameter(0)
  ROOT fusion = s8[64,64]{1,0} fusion(p0), kind=kCustom,
    calls=computation,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["32", "32"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  std::string hlo_text = absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(hlo_text, kExactMatch));
}

// Parameterized as a sanity check to make sure dots work with TMA.
TEST_P(TmaParameterizedTritonEmitterTest, DotIsEmittedCorrectly) {
  const std::string kHloTextTemplate = R"(
fdot {
  fdot.p0 = f32[32,123] parameter(0)
  fdot.p1 = f32[123,512] parameter(1)
  lhs.root = f32[32,123] negate(fdot.p0)
  frhs.root = f32[123,512] abs(fdot.p1)
  ROOT fdot.root = f32[32,512]{1,0} dot(lhs.root, frhs.root),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[32]}
}

ENTRY entry {
  entry.p0 = f32[32,123] parameter(0)
  entry.p1 = f32[123,512] parameter(1)
  ROOT fusion = f32[32,512] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16", "64"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"$0"}}}
})";

  const bool is_tma_allowed = GetParam();
  std::string hlo_text = absl::Substitute(kHloTextTemplate, is_tma_allowed);

  ASSERT_OK_AND_ASSIGN(auto xtile_module_and_hlo_module,
                       CreateXTileIrAndFileCheck(hlo_text, "fdot",
                                                 R"(
CHECK:      xtile.entry_func @xtile_dialect_fn(%[[ARG0:[A-Za-z0-9_]*]]: memref<32x123xf32>
CHECK-SAME:                             %[[ARG1:[A-Za-z0-9_]*]]: memref<123x512xf32>
CHECK-SAME:                             %[[ARG2:[A-Za-z0-9_]*]]: memref<32x512xf32>
CHECK-DAG:  %[[C0:.*]] = arith.constant 0 : index
CHECK-DAG:  %[[C4:.*]] = arith.constant 4 : index
CHECK-DAG:  %[[C1:.*]] = arith.constant 1 : index
CHECK:      {{.*}} = scf.for %{{.*}} = %[[C0]] to %[[C4]] step %[[C1]]
CHECK-SAME: iter_args({{.*}}) -> (tensor<16x64xf32>) {
CHECK-DAG:  xtile.extract %[[ARG0]]
CHECK-DAG:  xtile.extract %[[ARG1]]
CHECK-DAG:  stablehlo.negate {{.*}} : tensor<16x32xf32>
CHECK-DAG:  stablehlo.abs {{.*}} : tensor<32x64xf32>
CHECK:      stablehlo.dot_general {{.*}} (tensor<16x32xf32>, tensor<32x64xf32>) -> tensor<16x64xf32>
CHECK:      arith.addf {{.*}}
CHECK:      scf.yield {{.*}} : tensor<16x64xf32>
CHECK-COUNT-1: xtile.insert

          )"));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(), R"(
CHECK:      xtile.entry_func @xtile_dialect_fn(%[[ARG0:[A-Za-z0-9_]*]]: memref<32x123xf32>
CHECK-SAME:                             %[[ARG1:[A-Za-z0-9_]*]]: memref<123x512xf32>
CHECK-SAME:                             %[[ARG2:[A-Za-z0-9_]*]]: memref<32x512xf32>
CHECK-DAG:  %[[C0:.*]] = arith.constant 0 : index
CHECK-DAG:  %[[C4:.*]] = arith.constant 4 : index
CHECK-DAG:  %[[C1:.*]] = arith.constant 1 : index
CHECK:      {{.*}} = scf.for %{{.*}} = %[[C0]] to %[[C4]] step %[[C1]]
CHECK-SAME: iter_args({{.*}}) -> (tensor<16x64xf32>) {
CHECK-DAG:  xtile.extract %[[ARG0]]
CHECK-DAG:  xtile.extract %[[ARG1]]
CHECK-DAG:  arith.negf {{.*}} : tensor<16x32xf32>
CHECK-DAG:  math.absf {{.*}} : tensor<32x64xf32>
CHECK:      tt.dot {{.*}} tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
CHECK:      scf.yield {{.*}} : tensor<16x64xf32>
CHECK-COUNT-1: xtile.insert
  )",
      GetFusionInstruction(*xtile_module_and_hlo_module.second, "fdot")));

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      hlo_text, ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-6}));
}

TEST_F(WarpSpecializationTritonEmitterTest,
       DotAccumulationLoopUsesWarpSpecialization) {
  if (auto cc = GpuComputeCapability().cuda_compute_capability();
      cc && !cc->IsAtLeastBlackwell()) {
    GTEST_SKIP() << "Currently only supported on Blackwell and newer.";
  }

  const std::string hlo_text = R"(
fdot {
  fdot.p0 = f16[256,256] parameter(0)
  fdot.p1 = f16[256,256] parameter(1)
  ROOT fdot.root = f16[256,256]{1,0} dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f16_f16_f32, backend_config={sizes:[64]}
}

ENTRY entry {
  entry.p0 = f16[256,256] parameter(0)
  entry.p1 = f16[256,256] parameter(1)
  ROOT fusion = f16[256,256] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["128", "128"]}],
          "num_warps":"8",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"1",
          "is_warp_specialization_allowed":"1"}}}
})";

  // Check that the IR attribute is set correctly.
  EXPECT_OK(CreateTritonIrFromHloTextAndFileCheck(hlo_text, "fdot", R"(
  // CHECK:       scf.for
  // CHECK:       scf.yield
  // CHECK-NEXT:  tt.warp_specialize
  // )"));

  // Make sure it runs correctly.
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      hlo_text, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_P(TmaParameterizedTritonEmitterTest, DotFromBroadcastIsEmittedCorrectly) {
  // TODO(b/393299275): add a deviceless test to run the whole pipeline as
  // other passes might change the module but we are starting from a fixed
  // state.
  const std::string kHloTextTemplate = R"(
HloModule module

triton_dot (p0: f32[256], p1: f32[128,32]) -> f32[256,32] {
  p0 = f32[256]{0} parameter(0)
  p1 = f32[128,32]{1,0} parameter(1)
  bcast = f32[256,128]{1,0} broadcast(p0), dimensions={0}
  ROOT result = f32[256,32]{1,0} dot(bcast, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f32_f32_f32, backend_config={sizes:[16]}
}

ENTRY e (p0.1: f32[11,1,24,1], p1.1: f32[128,32]) -> f32[256,32] {
  p0.1 = f32[11,1,24,1]{3,2,1,0} parameter(0)
  bitcast = f32[256]{0} bitcast(p0.1)
  p1.1 = f32[128,32]{1,0} parameter(1)
  ROOT result.1 = f32[256,32]{1,0} fusion(bitcast, p1.1), kind=kCustom,
    calls=triton_dot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["32","16"]}],
          "num_warps":"1",
          "num_stages":"1",
          "num_ctas":"1",
          "is_tma_allowed":"$0"}}}
}
)";

  const bool is_tma_allowed = GetParam();
  const std::string hlo_text =
      absl::Substitute(kHloTextTemplate, is_tma_allowed);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      hlo_text, ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-6}));
}

// The template is parametrized by the type of the lhs/rhs, the type of the
// dot output, and the algorithm.
constexpr absl::string_view kHloForDotAlgorithmTestTemplate = R"(
dot {
  p0 = $0[512,512] parameter(0)
  p1 = $0[512,512] parameter(1)
  ROOT dot = $1[512,512] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=$2,
    backend_config={sizes:[32]}
}

ENTRY entry {
  p0 = $0[512,512] parameter(0)
  p1 = $0[512,512] parameter(1)
  ROOT fusion = $1[512,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion", "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16","64"]}],
          "num_warps":"1", "num_ctas":"1", "num_stages":"1"
    }}}
})";

std::string GetDotAlgorithmHlo(PrimitiveType in_ty, PrimitiveType out_ty,
                               PrecisionConfig::Algorithm algorithm) {
  constexpr absl::string_view kAlgorithmPrefix = "ALG_";
  std::string in_ty_str = primitive_util::LowercasePrimitiveTypeName(in_ty);
  std::string out_ty_str = primitive_util::LowercasePrimitiveTypeName(out_ty);
  std::string algorithm_str = PrecisionConfig::Algorithm_Name(algorithm).substr(
      kAlgorithmPrefix.size());
  return absl::Substitute(kHloForDotAlgorithmTestTemplate, in_ty_str,
                          out_ty_str, algorithm_str);
}

// TODO(b/407744579): narrow down the error specs for the various dot
// algorithms.
//
// The non-default values are either taken from the pre-existing
// `dot_algorithms_test` as of 2025-04-01, or approximated. It's not clear
// whether even the pre-existing values were derived to adhere precisely to the
// numerical expectations of the corresponding algorithms. We should narrow this
// down in the future.
ErrorSpec ErrorSpecForDotAlgorithm(PrecisionConfig::Algorithm algorithm) {
  // A default error spec, not particularly tuned to any algorithm.
  ErrorSpec default_error_spec{/*aabs=*/1e-4, /*arel=*/1e-6};
  switch (algorithm) {
    case PrecisionConfig::ALG_UNSET:
      // Give a loose tolerance to ALG_UNSET, as the expected behaviour is
      // not deducible from the algorithm name alone.
      return ErrorSpec{/*aabs=*/1e-2, /*arel=*/1e-2};
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/1e-2, /*arel=*/1e-3};
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
      return default_error_spec;
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/2e-6, /*arel=*/2e-6};
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
      return default_error_spec;
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      // Taken from `dot_algorithms_test`.
      return ErrorSpec{/*aabs=*/0, /*arel=*/6e-5};
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
      // Taken from `dot_algorithms_test`.
      return ErrorSpec{/*aabs=*/0, /*arel=*/7e-6};
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/2e-6, /*arel=*/2e-6};
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3};
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/2e-6, /*arel=*/3e-6};
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      // Computed to make the tests pass (and it seems reasonable on the face of
      // it), and not derived from first principles.
      return ErrorSpec{/*aabs=*/2e-6, /*arel=*/2e-6};
    case PrecisionConfig::ALG_DOT_BF16_BF16_BF16:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
      return kExactMatch;
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4:
      return default_error_spec;
    // Keep in order to make the switch exhaustive.
    case PrecisionConfig_Algorithm_PrecisionConfig_Algorithm_INT_MIN_SENTINEL_DO_NOT_USE_:  // NOLINT(whitespace/line_length)
    case PrecisionConfig_Algorithm_PrecisionConfig_Algorithm_INT_MAX_SENTINEL_DO_NOT_USE_:  // NOLINT(whitespace/line_length)
      LOG(FATAL) << "Unsupported algorithm: " << algorithm;
  }
}

class TritonEmitterTestWithAlgorithmParam
    : public TritonEmitterTest,
      public ::testing::WithParamInterface<PrecisionConfig::Algorithm> {};

// Regroups tests for dot algorithms that have no ambiguous type parameters as
// per `algorithm_util::GetAllowedOperandsTypeForAlgorithm` and
// `algorithm_util::GetDotAccumulatorType`, and do not decompose each tiled step
// into multiple `dot` operations. We call these algorithms "basic" algorithms
// here.
using BasicDotAlgorithmEmitterTest = TritonEmitterTestWithAlgorithmParam;

constexpr std::array kBasicAlgorithms = {
    PrecisionConfig::ALG_DOT_F16_F16_F16,
    PrecisionConfig::ALG_DOT_F32_F32_F32,
    PrecisionConfig::ALG_DOT_F64_F64_F64,
    PrecisionConfig::ALG_DOT_F16_F16_F32,
    PrecisionConfig::ALG_DOT_BF16_BF16_F32,
    PrecisionConfig::ALG_DOT_TF32_TF32_F32,
};

TEST_P(BasicDotAlgorithmEmitterTest, BasicAlgorithmIsEmittedCorrectly) {
  auto algorithm = GetParam();
  ASSERT_OK_AND_ASSIGN(
      std::vector<PrimitiveType> allowed_types,
      algorithm_util::GetAllowedOperandsTypeForAlgorithm(algorithm));
  ASSERT_EQ(allowed_types.size(), 1);
  PrimitiveType in_ty = allowed_types.front();
  ASSERT_OK_AND_ASSIGN(PrimitiveType out_ty,
                       algorithm_util::GetDotAccumulatorType(algorithm));
  const std::string kHloText = GetDotAlgorithmHlo(in_ty, out_ty, algorithm);

  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(
          kHloText, "dot",
          absl::Substitute(
              R"(
  CHECK:  stablehlo.dot_general{{.*}} : (tensor<16x32x$0>, tensor<32x64x$0>) -> tensor<16x64x$1>
  CHECK:  arith.addf
  )",
              primitive_util::LowercasePrimitiveTypeName(in_ty),
              primitive_util::LowercasePrimitiveTypeName(out_ty))));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(),
      absl::Substitute(R"(
  CHECK:  tt.dot{{.*}} : tensor<16x32x$0> * tensor<32x64x$0> -> tensor<16x64x$1>
  )",
                       primitive_util::LowercasePrimitiveTypeName(in_ty),
                       primitive_util::LowercasePrimitiveTypeName(out_ty)),
      GetFusionInstruction(*xtile_module_and_hlo_module.second, "dot")));

  EXPECT_TRUE(
      RunAndCompareNoHloPasses(kHloText, ErrorSpecForDotAlgorithm(algorithm)));
}

std::string DotAlgorithmTestToString(
    const ::testing::TestParamInfo<PrecisionConfig::Algorithm>& data) {
  return PrecisionConfig::Algorithm_Name(data.param);
}

INSTANTIATE_TEST_SUITE_P(BasicDotAlgorithmEmitterTestSuite,
                         BasicDotAlgorithmEmitterTest,
                         ::testing::ValuesIn(kBasicAlgorithms),
                         DotAlgorithmTestToString);

// Regroups tests for dot algorithms that issue several dot instructions.
using MultiDotAlgorithmEmitterTest = TritonEmitterTestWithAlgorithmParam;

constexpr std::array kMultiDotAlgorithms = {
    PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3,
    PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6,
    PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3,
    PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9,
};

TEST_P(MultiDotAlgorithmEmitterTest, MultiDotAlgorithmIsEmittedCorrectly) {
  auto algorithm = GetParam();
  ASSERT_OK_AND_ASSIGN(PrimitiveType out_ty,
                       algorithm_util::GetDotAccumulatorType(algorithm));
  PrimitiveType in_ty =
      algorithm == PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3 ? F32 : BF16;
  // Dummy value to ensure that the dot count is explicitly set.
  int dot_count_for_algorithm = 0x1337;
  int stablehlo_dot_count_for_algorithm = 0x1337;
  std::string input_precision_string = "";
  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
      dot_count_for_algorithm = 3;
      stablehlo_dot_count_for_algorithm = 3;
      break;
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
      dot_count_for_algorithm = 6;
      stablehlo_dot_count_for_algorithm = 6;
      break;
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      dot_count_for_algorithm = 9;
      stablehlo_dot_count_for_algorithm = 9;
      break;
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      // Triton implements TF32x3 as a specific precision mode.
      input_precision_string = "tf32x3";
      dot_count_for_algorithm = 1;
      stablehlo_dot_count_for_algorithm = 3;
      break;
    default:
      // Unreachable.
      ASSERT_TRUE(false);
  }

  const std::string kHloText = GetDotAlgorithmHlo(in_ty, out_ty, algorithm);

  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(kHloText, "dot",
                                absl::Substitute(
                                    R"(
  CHECK:  stablehlo.dot_general{{.*}} num_primitive_operations = $0, {{.*}}
  )",
                                    stablehlo_dot_count_for_algorithm)));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(),
      absl::Substitute(R"(
  CHECK-COUNT-$2:  tt.dot{{.*}}$3{{.*}} : tensor<16x32x$0> * tensor<32x64x$0> -> tensor<16x64x$1>
  )",
                       primitive_util::LowercasePrimitiveTypeName(in_ty),
                       primitive_util::LowercasePrimitiveTypeName(out_ty),
                       dot_count_for_algorithm, input_precision_string),
      GetFusionInstruction(*xtile_module_and_hlo_module.second, "dot")));

  EXPECT_TRUE(
      RunAndCompareNoHloPasses(kHloText, ErrorSpecForDotAlgorithm(algorithm)));
}

INSTANTIATE_TEST_SUITE_P(MultiDotAlgorithmEmitterTestSuite,
                         MultiDotAlgorithmEmitterTest,
                         ::testing::ValuesIn(kMultiDotAlgorithms),
                         DotAlgorithmTestToString);

// Regroups tests that use TF32 precision by definition.
using TF32DotAlgorithmEmitterTest = TritonEmitterTestWithAlgorithmParam;

constexpr std::array kTF32DotAlgorithms = {
    PrecisionConfig::ALG_DOT_TF32_TF32_F32,
    PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3};

TEST_P(TF32DotAlgorithmEmitterTest, TF32AlgorithmsUseTF32InputPrecision) {
  auto algorithm = GetParam();
  ASSERT_OK_AND_ASSIGN(
      std::vector<PrimitiveType> allowed_types,
      algorithm_util::GetAllowedOperandsTypeForAlgorithm(algorithm));
  ASSERT_EQ(allowed_types.size(), 1);
  PrimitiveType in_ty = allowed_types.front();
  ASSERT_OK_AND_ASSIGN(PrimitiveType out_ty,
                       algorithm_util::GetDotAccumulatorType(algorithm));
  const std::string kHloText = GetDotAlgorithmHlo(in_ty, out_ty, algorithm);

  std::string input_precision_string =
      algorithm == PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3 ? "tf32x3"
                                                             : "tf32";

  std::string num_primitive_operations_string =
      algorithm == PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3 ? "3" : "1";

  // TODO(basioli): maybe algorithm string?
  ASSERT_OK_AND_ASSIGN(
      auto xtile_module_and_hlo_module,
      CreateXTileIrAndFileCheck(
          kHloText, "dot",
          absl::Substitute(
              R"(
  CHECK:  stablehlo.dot_general{{.*}}, contracting_dims = [1] x [0], {{.*}} algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = $2, allow_imprecise_accumulation = false> : (tensor<16x32x$0>, tensor<32x64x$0>) -> tensor<16x64x$1>
  )",
              primitive_util::LowercasePrimitiveTypeName(in_ty),
              primitive_util::LowercasePrimitiveTypeName(out_ty),
              num_primitive_operations_string)));

  ASSERT_OK(LowerXTileIrToTritonAndFileCheck(
      xtile_module_and_hlo_module.first.get(),
      absl::Substitute(R"(
  CHECK:  tt.dot{{.*}} inputPrecision = $2 : tensor<16x32x$0> * tensor<32x64x$0> -> tensor<16x64x$1>
  )",
                       primitive_util::LowercasePrimitiveTypeName(in_ty),
                       primitive_util::LowercasePrimitiveTypeName(out_ty),
                       input_precision_string),
      GetFusionInstruction(*xtile_module_and_hlo_module.second, "dot")));

  // No need to `RunAndCompare` here, these algorithms are already covered by
  // other tests.
}

INSTANTIATE_TEST_SUITE_P(TF32DotAlgorithmEmitterTestSuite,
                         TF32DotAlgorithmEmitterTest,
                         ::testing::ValuesIn(kTF32DotAlgorithms),
                         DotAlgorithmTestToString);

class DotUnsetAlgorithmEmitterTest
    : public TritonEmitterTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType>> {
 public:
  static std::string ParamToString(
      const ::testing::TestParamInfo<DotUnsetAlgorithmEmitterTest::ParamType>&
          data) {
    auto [result_type, input_type] = data.param;
    return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(result_type),
                        "_",
                        primitive_util::LowercasePrimitiveTypeName(input_type));
  };
};

TEST_P(DotUnsetAlgorithmEmitterTest, UnsetAlgorithmIsEmittedCorrectly) {
  auto [result_type, input_type] = GetParam();
  const std::string kHloText =
      GetDotAlgorithmHlo(input_type, result_type, PrecisionConfig::ALG_UNSET);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  if (!IsTritonSupportedComputation(*module->entry_computation(),
                                    GpuComputeCapability())) {
    GTEST_SKIP() << "Not supported on this platform.";
  }

  ErrorSpec error_spec = ErrorSpecForDotAlgorithm(PrecisionConfig::ALG_UNSET);
  // For 8-bit floating point types, we need to allow large errors.
  if (primitive_util::IsFloatingPointType(result_type) &&
      primitive_util::BitWidth(result_type) == 8) {
    error_spec = ErrorSpec{/*aabs=*/1e0, /*arel=*/1e-1};
  }
  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, error_spec));
}

INSTANTIATE_TEST_SUITE_P(
    DotUnsetAlgorithmEmitterTestSuite, DotUnsetAlgorithmEmitterTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllXlaDataTypes())),
    DotUnsetAlgorithmEmitterTest::ParamToString);

TEST_F(TritonEmitterTest, ScaledDotIsSupportedByReferencePlatform) {
  constexpr absl::string_view kHloText = R"(
    HloModule ScaledDotIsSupportedByReferencePlatform

    ENTRY entry {
     lhs = bf16[16,128] parameter(0)
     rhs = bf16[128,16] parameter(1)
     lhs_scale = bf16[1,4] parameter(2)
     rhs_scale = bf16[4,1] parameter(3)
     ROOT dot = bf16[16,16] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
         lhs_contracting_dims={1},
         rhs_contracting_dims={0}
    }
  )";

  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_F(TritonEmitterTest, RocmWarpSizeIsSetCorrectly) {
  if (GpuComputeCapability().IsCuda()) {
    GTEST_SKIP() << "Warp size is always 32 on CUDA";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> verified_module,
                       ParseAndReturnVerifiedModule(GetDotAlgorithmHlo(
                           F16, F16, PrecisionConfig::ALG_UNSET)));

  std::string output_directory;
  if (!tsl::io::GetTestUndeclaredOutputsDir(&output_directory)) {
    output_directory = tsl::testing::TmpDir();
  }
  DebugOptions debug_options = verified_module->config().debug_options();
  debug_options.set_xla_dump_to(output_directory);
  debug_options.set_xla_dump_emitter_re("triton-to-llvm");
  verified_module->mutable_config().set_debug_options(debug_options);

  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      verified_module->entry_computation()->root_instruction());

  mlir::MLIRContext mlir_context;
  llvm::Triple target_triple(nvptx::TargetTriple());
  std::string data_layout(nvptx::DataLayout());
  std::vector<std::string> paths;
  std::string triton_passes_log;

  // https://github.com/openxla/xla/commit/e00d5aa8029d228b148bf0ac463bdc5d1b70ea16
  // adds bounds checks in Triton fusion emitter.
  // Consequently valid, non-empty, tile parameters/sizes must be provided.
  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{16, 64}};
  block_level_parameters.num_warps = 1;

  // For MI210 warp_size should be 64
  se::DeviceDescription dev_info = TestGpuDeviceInfo::AMDMI210DeviceInfo();
  // Now, we pass valud tiles, we also need to set non-zero
  // `shared_memory_per_block_optin` to pass this check
  // https://github.com/openxla/xla/blob/c8b710f1b70f890c9ee4b8756bc53f3a599a0ed5/xla/backends/gpu/codegen/triton/fusion_emitter.cc#L1863-L1867
  dev_info.set_shared_memory_per_block_optin(64 * 1024);
  ASSERT_OK(TritonWrapper(
      "test_fn", *triton_fusion,
      se::GpuComputeCapability{se::RocmComputeCapability("gfx942")}, dev_info,
      block_level_parameters, target_triple, data_layout, mlir_context));
  EXPECT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(output_directory, "*.triton-to-llvm.txt"), &paths));
  EXPECT_EQ(paths.size(), 1);
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), paths[0], &triton_passes_log));
  constexpr absl::string_view kPattern = R"(
      // CHECK: "ttg.threads-per-warp" = 64
    )";
  EXPECT_THAT(RunFileCheck(triton_passes_log, kPattern), true);

  // For RX7900 warp_size should be 32
  se::DeviceDescription dev_info_n = TestGpuDeviceInfo::AMDRX7900DeviceInfo();
  // Now, we pass valud tiles, we also need to set non-zero
  // `shared_memory_per_block_optin` to pass this check
  // https://github.com/openxla/xla/blob/c8b710f1b70f890c9ee4b8756bc53f3a599a0ed5/xla/backends/gpu/codegen/triton/fusion_emitter.cc#L1863-L1867
  dev_info_n.set_shared_memory_per_block_optin(64 * 1024);
  ASSERT_OK(TritonWrapper(
      "test_fn", *triton_fusion,
      se::GpuComputeCapability{se::RocmComputeCapability("gfx1100")},
      dev_info_n, block_level_parameters, target_triple, data_layout,
      mlir_context));
  EXPECT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(output_directory, "*.triton-to-llvm.txt"), &paths));
  EXPECT_EQ(paths.size(), 1);
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), paths[0], &triton_passes_log));
  constexpr absl::string_view kPattern_n = R"(
      // CHECK: "ttg.threads-per-warp" = 32
    )";
  EXPECT_THAT(RunFileCheck(triton_passes_log, kPattern_n), true);
}

TEST_F(TritonEmitterTest, RocmWavesPerEuAttributeIsSet) {
  if (GpuComputeCapability().IsCuda()) {
    GTEST_SKIP() << "waves_per_eu is ROCm-specific";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> verified_module,
                       ParseAndReturnVerifiedModule(GetDotAlgorithmHlo(
                           F16, F16, PrecisionConfig::ALG_UNSET)));

  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      verified_module->entry_computation()->root_instruction());

  mlir::MLIRContext mlir_context;
  llvm::Triple target_triple(amdgpu::TargetTriple());
  std::string data_layout(amdgpu::DataLayout());

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{16, 64}};
  block_level_parameters.num_warps = 1;
  block_level_parameters.waves_per_eu = 4;

  se::DeviceDescription dev_info = TestGpuDeviceInfo::AMDMI210DeviceInfo();

  ASSERT_OK_AND_ASSIGN(TritonWrapperResult result,
                       TritonWrapper("test_fn", *triton_fusion,
                                     se::GpuComputeCapability{
                                         se::RocmComputeCapability("gfx90a")},
                                     dev_info, block_level_parameters,
                                     target_triple, data_layout, mlir_context));

  auto llvm_module = std::move(result.kernel_source).thread_safe_module();
  ASSERT_NE(llvm_module.getModuleUnlocked(), nullptr);
  auto* fn = llvm_module.getModuleUnlocked()->getFunction("test_fn");
  ASSERT_NE(fn, nullptr)
      << "Kernel function 'test_fn' not found in LLVM module";
  auto attr = fn->getFnAttribute("amdgpu-waves-per-eu");
  ASSERT_TRUE(attr.isStringAttribute());
  EXPECT_EQ(attr.getValueAsString().str(), "4, 4");
}

TEST_F(TritonEmitterTest, RocmWavesPerEuZeroOmitsAttribute) {
  if (GpuComputeCapability().IsCuda()) {
    GTEST_SKIP() << "waves_per_eu is ROCm-specific";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> verified_module,
                       ParseAndReturnVerifiedModule(GetDotAlgorithmHlo(
                           F16, F16, PrecisionConfig::ALG_UNSET)));

  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      verified_module->entry_computation()->root_instruction());

  mlir::MLIRContext mlir_context;
  llvm::Triple target_triple(amdgpu::TargetTriple());
  std::string data_layout(amdgpu::DataLayout());

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{16, 64}};
  block_level_parameters.num_warps = 1;
  block_level_parameters.waves_per_eu = 0;

  se::DeviceDescription dev_info = TestGpuDeviceInfo::AMDMI210DeviceInfo();

  ASSERT_OK_AND_ASSIGN(TritonWrapperResult result,
                       TritonWrapper("test_fn", *triton_fusion,
                                     se::GpuComputeCapability{
                                         se::RocmComputeCapability("gfx90a")},
                                     dev_info, block_level_parameters,
                                     target_triple, data_layout, mlir_context));

  auto llvm_module = std::move(result.kernel_source).thread_safe_module();
  ASSERT_NE(llvm_module.getModuleUnlocked(), nullptr);
  auto* fn = llvm_module.getModuleUnlocked()->getFunction("test_fn");
  ASSERT_NE(fn, nullptr)
      << "Kernel function 'test_fn' not found in LLVM module";
  EXPECT_FALSE(fn->hasFnAttribute("amdgpu-waves-per-eu"))
      << "waves_per_eu=0 should not set amdgpu-waves-per-eu attribute";
}

class ScanTritonEmitterTest : public TritonEmitterTest {
 protected:
  // Returns arguments for the entry computation of `module` filled with small
  // integers. All intermediate scan results are then exactly representable in
  // the parameter type, so that the results match the interpreter reference
  // bit-exactly, independently of the order in which the scan combines the
  // elements.
  absl::StatusOr<std::vector<Literal>> MakeSmallIntegerArguments(
      const HloModule& module) {
    std::vector<Literal> arguments;
    for (const HloInstruction* parameter :
         module.entry_computation()->parameter_instructions()) {
      Literal literal(ShapeUtil::ChangeElementType(parameter->shape(), F32));
      ABSL_RETURN_IF_ERROR(
          literal.Populate<float>([](absl::Span<const int64_t> indices) {
            int64_t value = 0;
            for (int64_t index : indices) {
              value += index;
            }
            return static_cast<float>(value % 7 - 3);
          }));
      ABSL_ASSIGN_OR_RETURN(Literal converted,
                       literal.Convert(parameter->shape().element_type()));
      arguments.push_back(std::move(converted));
    }
    return arguments;
  }

  void RunAndCompareScan(absl::string_view hlo_text,
                         const ErrorSpec& error_spec = kExactMatch) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo_text));
    ASSERT_OK_AND_ASSIGN(std::vector<Literal> arguments,
                         MakeSmallIntegerArguments(*module));
    EXPECT_TRUE(RunAndCompareNoHloPasses(
        std::move(module), LiteralUtil::MakePointers(arguments), error_spec));
  }

  // Compiles `hlo_text` with the HLO passes, expects its scan to be emitted as
  // a Triton fusion, and compares the result with the reference.
  void RunAndCompareTritonScanWithHloPasses(absl::string_view hlo_text) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                         GetOptimizedModule(hlo_text));
    bool has_triton_scan = false;
    for (const HloInstruction* instr :
         optimized_module->entry_computation()->instructions()) {
      if (instr->opcode() == HloOpcode::kFusion &&
          instr->fusion_kind() == HloInstruction::FusionKind::kCustom &&
          hlo_query::ContainsInstrWithOpcode(
              instr->fused_instructions_computation(), {HloOpcode::kScan})) {
        ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                             instr->backend_config<GpuBackendConfig>());
        if (gpu_config.fusion_backend_config().kind() == "__triton") {
          has_triton_scan = true;
          break;
        }
      }
    }
    EXPECT_TRUE(has_triton_scan) << optimized_module->ToString();

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo_text));
    ASSERT_OK_AND_ASSIGN(std::vector<Literal> arguments,
                         MakeSmallIntegerArguments(*module));
    EXPECT_TRUE(RunAndCompare(
        std::move(module), LiteralUtil::MakePointers(arguments), kExactMatch));
  }
};

TEST_F(ScanTritonEmitterTest, SingleTileScan) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024], f32[]) scan(p0, p1), dimensions={0}, num_carries=1,
    is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[1024] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1024] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

TEST_F(ScanTritonEmitterTest, TiledScan) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024], f32[]) scan(p0, p1), dimensions={0}, num_carries=1,
    is_associative=true, to_apply=add_computation, backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[1024] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1024] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

// On pre-Hopper GPUs, FloatNormalization wraps the bf16 add of the combiner in
// converts.
TEST_F(ScanTritonEmitterTest, TiledFloatNormalizedBf16Scan) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = bf16[] parameter(0)
  p1 = bf16[] parameter(1)
  c0 = f32[] convert(p0)
  c1 = f32[] convert(p1)
  add = f32[] add(c0, c1)
  convert = bf16[] convert(add)
  ROOT tuple = (bf16[], bf16[]) tuple(convert, convert)
}

scan_fusion {
  p0 = bf16[1000] parameter(0)
  p1 = bf16[] parameter(1)
  scan = (bf16[1000], bf16[]) scan(p0, p1), dimensions={0}, num_carries=1,
    is_associative=true, to_apply=add_computation, backend_config={sizes:[256]}
  ROOT get-tuple-element = bf16[1000] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = bf16[1000] parameter(0)
  p1 = bf16[] parameter(1)
  ROOT fusion = bf16[1000] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

// The scan dimension is not divisible by the tile size, so the input tile of
// the last loop iteration extends past the dimension bound and must be masked
// before it is fed to the scan.
TEST_F(ScanTritonEmitterTest, TiledScanWithPartialTile) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1000] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1000], f32[]) scan(p0, p1), dimensions={0}, num_carries=1,
    is_associative=true, to_apply=add_computation, backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[1000] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1000] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1000] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

TEST_F(ScanTritonEmitterTest, TiledScanOfMinorDimension) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  add = f32[16] add(p0, p1)
  ROOT tuple = (f32[16], f32[16]) tuple(add, add)
}

scan_fusion {
  p0 = f32[16,1024] parameter(0)
  p1 = f32[16] parameter(1)
  scan = (f32[16,1024], f32[16]) scan(p0, p1), dimensions={1}, num_carries=1,
    is_associative=true, to_apply=add_computation, backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[16,1024] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[16,1024] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT fusion = f32[16,1024] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[16]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

// Scanning the major dimension distributes the scan dimension across warps
// differently than the minor one, which changes how the carry reduction is
// lowered.
TEST_F(ScanTritonEmitterTest, TiledScanOfMajorDimension) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  add = f32[16] add(p0, p1)
  ROOT tuple = (f32[16], f32[16]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1024,16] parameter(0)
  p1 = f32[16] parameter(1)
  scan = (f32[1024,16], f32[16]) scan(p0, p1), dimensions={0}, num_carries=1,
    is_associative=true, to_apply=add_computation, backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[1024,16] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1024,16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT fusion = f32[1024,16] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[16]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

TEST_F(ScanTritonEmitterTest, SingleTileReverseScan) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024], f32[]) scan(p0, p1), dimensions={0}, is_reverse=true,
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[1024] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1024] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

TEST_F(ScanTritonEmitterTest, TiledReverseScan) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024], f32[]) scan(p0, p1), dimensions={0}, is_reverse=true,
    num_carries=1, is_associative=true, to_apply=add_computation,
    backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[1024] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1024] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1024] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

TEST_F(ScanTritonEmitterTest, TiledReverseScanWithPartialTile) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  add = f32[] add(p0, p1)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

scan_fusion {
  p0 = f32[1000] parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1000], f32[]) scan(p0, p1), dimensions={0}, is_reverse=true,
    num_carries=1, is_associative=true, to_apply=add_computation,
    backend_config={sizes:[256]}
  ROOT get-tuple-element = f32[1000] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[1000] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[1000] fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":[]}],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText);
}

// The scan dimension size 30001 is not a multiple of the tile size, so the last
// tile is partial. The reverse scan visits it first.
TEST_F(ScanTritonEmitterTest, ReverseScanOverLastDimensionWithPartialTile) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  add = f32[8] add(p0, p1)
  ROOT tuple = (f32[8], f32[8]) tuple(add, add)
}

ENTRY entry_computation {
  p0 = f32[8,30001] parameter(0)
  p1 = f32[8] parameter(1)
  scan = (f32[8,30001], f32[8]) scan(p0, p1), dimensions={1}, is_reverse=true,
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[8,30001] get-tuple-element(scan), index=0
})";
  RunAndCompareTritonScanWithHloPasses(kHloText);
}

// A scan dimension of at most `kMaxRowLocalScanDimSize` elements is covered by
// a single tile, padded to 128 elements here.
TEST_F(ScanTritonEmitterTest, ReverseScanOverLastDimensionWithSingleTile) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  add = f32[8] add(p0, p1)
  ROOT tuple = (f32[8], f32[8]) tuple(add, add)
}

ENTRY entry_computation {
  p0 = f32[8,100] parameter(0)
  p1 = f32[8] parameter(1)
  scan = (f32[8,100], f32[8]) scan(p0, p1), dimensions={1}, is_reverse=true,
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[8,100] get-tuple-element(scan), index=0
})";
  RunAndCompareTritonScanWithHloPasses(kHloText);
}

TEST_F(ScanTritonEmitterTest, TopPMaskEndToEnd8x128) {
  constexpr absl::string_view kHloText = R"(
HloModule top_p_mask_8x128

max_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

scan_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

ENTRY main {
  logits = f32[8,128]{1,0} parameter(0)
  p = f32[] parameter(1)

  c_neg_inf = f32[] constant(-inf)
  reduce_max = f32[8]{0} reduce(logits, c_neg_inf), dimensions={1}, to_apply=max_computation
  bcast_max = f32[8,128]{1,0} broadcast(reduce_max), dimensions={0}
  sub = f32[8,128]{1,0} subtract(logits, bcast_max)
  exp = f32[8,128]{1,0} exponential(sub)
  c_zero = f32[] constant(0)
  reduce_sum = f32[8]{0} reduce(exp, c_zero), dimensions={1}, to_apply=add_computation
  bcast_sum = f32[8,128]{1,0} broadcast(reduce_sum), dimensions={0}
  probs = f32[8,128]{1,0} divide(exp, bcast_sum)

  init = f32[8]{0} broadcast(c_zero), dimensions={}
  scan = (f32[8,128]{1,0}, f32[8]{0}) scan(probs, init), dimensions={1}, num_carries=1,
    to_apply=scan_computation, is_associative=true
  cumsum = f32[8,128]{1,0} get-tuple-element(scan), index=0

  prev = f32[8,128]{1,0} subtract(cumsum, probs)
  bcast_p = f32[8,128]{1,0} broadcast(p), dimensions={}
  prev_le_p = pred[8,128]{1,0} compare(prev, bcast_p), direction=LE

  iota = s32[8,128]{1,0} iota(), iota_dimension=1
  c_zero_s32 = s32[] constant(0)
  bcast_zero_s32 = s32[8,128]{1,0} broadcast(c_zero_s32), dimensions={}
  iota_eq_0 = pred[8,128]{1,0} compare(iota, bcast_zero_s32), direction=EQ

  p_gt_0 = pred[] compare(p, c_zero), direction=GT
  bcast_p_gt_0 = pred[8,128]{1,0} broadcast(p_gt_0), dimensions={}

  keep = pred[8,128]{1,0} select(iota_eq_0, bcast_p_gt_0, prev_le_p)

  c_replace = f32[] constant(-1e12)
  bcast_replace = f32[8,128]{1,0} broadcast(c_replace), dimensions={}
  ROOT out = f32[8,128]{1,0} select(keep, logits, bcast_replace)
}
)";

  ASSERT_OK_AND_ASSIGN(auto optimized_module, GetOptimizedModule(kHloText));
  std::vector<const HloInstruction*> fusions;
  for (const HloInstruction* instr :
       optimized_module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kFusion) {
      fusions.push_back(instr);
    }
  }
  ASSERT_THAT(fusions, ::testing::SizeIs(1));
  const HloComputation* fused_comp =
      fusions[0]->fused_instructions_computation();
  EXPECT_TRUE(
      hlo_query::ContainsInstrWithOpcode(fused_comp, {HloOpcode::kReduce}));
  EXPECT_TRUE(
      hlo_query::ContainsInstrWithOpcode(fused_comp, {HloOpcode::kScan}));
  EXPECT_TRUE(
      hlo_query::ContainsInstrWithOpcode(fused_comp, {HloOpcode::kSelect}));

  ASSERT_OK_AND_ASSIGN(Literal logits_literal,
                       Literal::Make(ShapeUtil::MakeShape(F32, {8, 128})));
  ASSERT_OK(
      logits_literal.Populate<float>([](absl::Span<const int64_t> indices) {
        return static_cast<float>(indices[1] % 7 - 3) * 0.1f;
      }));
  Literal p_literal = LiteralUtil::CreateR0<float>(0.8f);

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  EXPECT_TRUE(RunAndCompare(std::move(module), {&logits_literal, &p_literal},
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_F(ScanTritonEmitterTest, SoftmaxScan128ForcedTile64) {
  constexpr absl::string_view kHloText = R"(
max_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT max = f32[] maximum(p0, p1)
}

add_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

scan_computation {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  add = f32[8]{0} add(p0, p1)
  ROOT tuple = (f32[8]{0}, f32[8]{0}) tuple(add, add)
}

scan_fusion {
  logits = f32[8,128]{1,0} parameter(0)
  c_neg_inf = f32[] constant(-inf)
  reduce_max = f32[8]{0} reduce(logits, c_neg_inf), dimensions={1}, to_apply=max_computation
  bcast_max = f32[8,128]{1,0} broadcast(reduce_max), dimensions={0}
  sub = f32[8,128]{1,0} subtract(logits, bcast_max)
  exp = f32[8,128]{1,0} exponential(sub)
  c_zero = f32[] constant(0)
  reduce_sum = f32[8]{0} reduce(exp, c_zero), dimensions={1}, to_apply=add_computation
  bcast_sum = f32[8,128]{1,0} broadcast(reduce_sum), dimensions={0}
  probs = f32[8,128]{1,0} divide(exp, bcast_sum)

  init = f32[8]{0} parameter(1)
  scan = (f32[8,128]{1,0}, f32[8]{0}) scan(probs, init), dimensions={1}, num_carries=1,
    is_associative=true, to_apply=scan_computation
  ROOT cumsum = f32[8,128]{1,0} get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[8,128]{1,0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  ROOT fusion = f32[8,128]{1,0} fusion(p0, p1), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1"]}],
        "sequential_tile_sizes":["64","64","64"],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3});
}

TEST_F(ScanTritonEmitterTest, ScanOverLastDimensionOfRank3Input) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[4,8] parameter(0)
  p1 = f32[4,8] parameter(1)
  add = f32[4,8] add(p0, p1)
  ROOT tuple = (f32[4,8], f32[4,8]) tuple(add, add)
}

ENTRY entry_computation {
  p0 = f32[4,8,1024] parameter(0)
  p1 = f32[4,8] parameter(1)
  scan = (f32[4,8,1024], f32[4,8]) scan(p0, p1), dimensions={2},
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[4,8,1024] get-tuple-element(scan), index=0
})";

  ASSERT_OK_AND_ASSIGN(auto optimized_module, GetOptimizedModule(kHloText));
  bool has_triton_scan = false;
  for (const HloInstruction* instr :
       optimized_module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kFusion &&
        instr->fusion_kind() == HloInstruction::FusionKind::kCustom &&
        hlo_query::ContainsInstrWithOpcode(
            instr->fused_instructions_computation(), {HloOpcode::kScan})) {
      ASSERT_OK_AND_ASSIGN(auto gpu_config,
                           instr->backend_config<GpuBackendConfig>());
      if (gpu_config.fusion_backend_config().kind() == "__triton") {
        has_triton_scan = true;
        break;
      }
    }
  }
  EXPECT_TRUE(has_triton_scan);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> arguments,
                       MakeSmallIntegerArguments(*module));
  EXPECT_TRUE(RunAndCompare(std::move(module),
                            LiteralUtil::MakePointers(arguments),
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

// Scans over the minor-most dimension are emitted with Triton even if it is not
// the last dimension. The scan dimension size 30001 is not a multiple of the
// tile size, so the last tile is partial. Because 30001 is below
// `kMinLongScanDimSize`, `ScanRewriterTriton` rewrites the scan even with only
// 32 rows.
TEST_F(ScanTritonEmitterTest, ScanOverMinorMiddleDimensionOfRank3Input) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[4,8] parameter(0)
  p1 = f32[4,8] parameter(1)
  add = f32[4,8] add(p0, p1)
  ROOT tuple = (f32[4,8], f32[4,8]) tuple(add, add)
}

ENTRY entry_computation {
  p0 = f32[4,30001,8]{1,2,0} parameter(0)
  p1 = f32[4,8] parameter(1)
  scan = (f32[4,30001,8]{1,2,0}, f32[4,8]) scan(p0, p1), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[4,30001,8]{1,2,0} get-tuple-element(scan),
    index=0
})";
  RunAndCompareTritonScanWithHloPasses(kHloText);
}

TEST_F(ScanTritonEmitterTest, ScanOverMajorDimensionIsNotTritonFused) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  add = f32[16] add(p0, p1)
  ROOT tuple = (f32[16], f32[16]) tuple(add, add)
}

ENTRY entry_computation {
  p0 = f32[1024,16] parameter(0)
  p1 = f32[16] parameter(1)
  scan = (f32[1024,16], f32[16]) scan(p0, p1), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[1024,16] get-tuple-element(scan), index=0
})";

  ASSERT_OK_AND_ASSIGN(auto optimized_module, GetOptimizedModule(kHloText));
  for (const HloInstruction* instr :
       optimized_module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kFusion) {
      EXPECT_FALSE(hlo_query::ContainsInstrWithOpcode(
          instr->fused_instructions_computation(), {HloOpcode::kScan}));
    }
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> arguments,
                       MakeSmallIntegerArguments(*module));
  EXPECT_TRUE(RunAndCompare(std::move(module),
                            LiteralUtil::MakePointers(arguments),
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_F(TritonEmitterTest,
       FoldedTransposeWithNonDefaultLayoutEmitsVectorizedLoads) {
  constexpr absl::string_view kHloText = R"(
HloModule input_transpose_fusion_module

fused_transpose (param_0: bf16[1,2,128,128,2]) -> bf16[1,2,2,128,128] {
  param_0 = bf16[1,2,128,128,2]{4,3,2,1,0} parameter(0)
  ROOT transpose.0 = bf16[1,2,2,128,128]{4,3,2,1,0} transpose(param_0), dimensions={0,1,4,3,2}
}

ENTRY main {
  p0 = bf16[1,2,128,128,2]{4,3,2,1,0} parameter(0)
  ROOT input_transpose_fusion = bf16[1,2,2,128,128]{4,3,2,1,0} fusion(p0),
    kind=kCustom, calls=fused_transpose,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "num_warps":"8",
        "output_tiles":[{"sizes":["1","2","2","64","64"]}],
        "num_ctas":1,
        "num_stages":1,
        "is_tma_allowed":false}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> verified_module,
                       ParseAndReturnVerifiedModule(kHloText));
  CompileAndOptionallyVerifyPtx(std::move(verified_module),
                                R"(
CHECK-NOT: ld.global{{(\.nc)?(\.v2)?}}.b{{(16|32)}}
CHECK:     ld.global{{(\.nc)?}}.v4.b32
CHECK-NOT: ld.global{{(\.nc)?(\.v2)?}}.b{{(16|32)}}
)",
                                /*run_optimization_passes=*/false);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/1e-2, /*arel=*/1e-2}));
}

TEST_F(ScanTritonEmitterTest, LoopedScanWithEpilogueScalarBroadcastAndIota) {
  constexpr absl::string_view kHloText = R"(
add_computation {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  add = f32[4]{0} add(p0, p1)
  ROOT tuple = (f32[4]{0}, f32[4]{0}) tuple(add, add)
}

scan_fusion {
  data = f32[4,8192]{1,0} parameter(0)
  init = f32[4]{0} parameter(1)
  scan = (f32[4,8192]{1,0}, f32[4]{0}) scan(data, init), dimensions={1}, num_carries=1,
    is_associative=true, to_apply=add_computation
  cumsum = f32[4,8192]{1,0} get-tuple-element(scan), index=0

  threshold = f32[] parameter(2)
  bcast_threshold = f32[4,8192]{1,0} broadcast(threshold), dimensions={}
  cmp = pred[4,8192]{1,0} compare(cumsum, bcast_threshold), direction=LE

  iota = s32[4,8192]{1,0} iota(), iota_dimension=1
  c_zero_s32 = s32[] constant(0)
  bcast_zero_s32 = s32[4,8192]{1,0} broadcast(c_zero_s32), dimensions={}
  iota_eq_0 = pred[4,8192]{1,0} compare(iota, bcast_zero_s32), direction=EQ

  mask = pred[4,8192]{1,0} or(cmp, iota_eq_0)
  c_zero = f32[] constant(0)
  bcast_zero = f32[4,8192]{1,0} broadcast(c_zero), dimensions={}
  ROOT result = f32[4,8192]{1,0} select(mask, cumsum, bcast_zero)
}

ENTRY entry_computation {
  p0 = f32[4,8192]{1,0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  p2 = f32[] parameter(2)
  ROOT fusion = f32[4,8192]{1,0} fusion(p0, p1, p2), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1"]}],
        "sequential_tile_sizes":["1024"],
        "num_warps":4,"num_ctas":1,"num_stages":1}}}
})";
  RunAndCompareScan(kHloText, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3});
}

TEST_F(TritonEmitterTest, PadHandlesLarge64BitInputDimension) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule m

triton_computation {
  p0 = f32[] parameter(0)
  bcast = f32[2147483650]{0} broadcast(p0), dimensions={}
  c_pad = f32[] constant(-1)
  pad = f32[2147483680]{0} pad(bcast, c_pad), padding=0_30
  ROOT slice = f32[16]{0} slice(pad), slice={[0:16]}
}

ENTRY main {
  p0 = f32[] parameter(0)
  ROOT triton_fusion = f32[16]{0} fusion(p0), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})hlo";

  EXPECT_OK(
      CreateTritonIrFromHloTextAndFileCheck(kHloText, "triton_computation", R"(
CHECK: arith.constant dense<2147483650> : tensor<16xi64>
CHECK: arith.cmpi slt, {{.*}} : tensor<16xi64>
)"));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  Literal arg = LiteralUtil::CreateR0<float>(7.0f);
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&arg},
                                               /*run_hlo_passes=*/false));
  EXPECT_EQ(result, LiteralUtil::CreateR1<float>(std::vector<float>(16, 7.0f)));
}

TEST_F(TritonEmitterTest, PadHandlesLarge64BitTileOffset) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule m

triton_computation {
  p0 = f32[] parameter(0)
  bcast = f32[10]{0} broadcast(p0), dimensions={}
  c_pad = f32[] constant(-1)
  pad = f32[4294967328]{0} pad(bcast, c_pad), padding=0_4294967318
  ROOT slice = f32[16]{0} slice(pad), slice={[4294967296:4294967312]}
}

ENTRY main {
  p0 = f32[] parameter(0)
  ROOT triton_fusion = f32[16]{0} fusion(p0), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  Literal arg = LiteralUtil::CreateR0<float>(7.0f);
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&arg},
                                               /*run_hlo_passes=*/false));
  EXPECT_EQ(result,
            LiteralUtil::CreateR1<float>(std::vector<float>(16, -1.0f)));
}
TEST_F(TritonEmitterTest, ShiftOperationsOutOfBoundsSemantics) {
  constexpr absl::string_view kHloTemplate = R"hlo(
HloModule m

triton_computation {
  p0 = $0[8]{0} parameter(0)
  p1 = $0[8]{0} parameter(1)
  ROOT res = $0[8]{0} $1(p0, p1)
}

ENTRY main {
  p0 = $0[8]{0} parameter(0)
  p1 = $0[8]{0} parameter(1)
  ROOT triton_fusion = $0[8]{0} fusion(p0, p1), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["8"]}],
          "num_warps":"1",
          "num_ctas":"1",
          "num_stages":"1"}}}
})hlo";

  auto run_all_shifts = [&](absl::string_view type, const Literal& lhs,
                            const Literal& rhs) {
    for (absl::string_view op :
         {"shift-left", "shift-right-logical", "shift-right-arithmetic"}) {
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                           ParseAndReturnVerifiedModule(
                               absl::Substitute(kHloTemplate, type, op)));
      EXPECT_TRUE(RunAndCompareNoHloPasses(std::move(module), {&lhs, &rhs},
                                           ErrorSpec{0, 0}));
    }
  };

  // U8: covers narrow 8-bit shifts at and above bitwidth 8.
  run_all_shifts(
      "u8",
      LiteralUtil::CreateR1<uint8_t>(
          {0x81u, 0x7Fu, 0x80u, 1u, 0x81u, 0x7Fu, 0xFFu, 0x0Fu}),
      LiteralUtil::CreateR1<uint8_t>({0u, 1u, 7u, 7u, 8u, 8u, 9u, 255u}));

  // U64: covers 64-bit shifts at and above bitwidth 64.
  run_all_shifts(
      "u64",
      LiteralUtil::CreateR1<uint64_t>(
          {0x8000000000000001ull, 0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull,
           1ull, 0x8000000000000001ull, 0x7FFFFFFFFFFFFFFFull,
           0x8000000000000001ull, 0xFFFFFFFFFFFFFFFFull}),
      LiteralUtil::CreateR1<uint64_t>({0ull, 1ull, 63ull, 63ull, 64ull, 64ull,
                                       128ull, 0xFFFFFFFFFFFFFFFFull}));
}

TEST_F(TritonEmitterTest, ShiftRightLogicalFusedWithRowReduction) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule m

add_u32 {
  lhs = u32[] parameter(0)
  rhs = u32[] parameter(1)
  ROOT add = u32[] add(lhs, rhs)
}

triton_computation {
  a = u32[64,256]{1,0} parameter(0)
  bits = u32[64,256]{1,0} parameter(1)
  shifted = u32[64,256]{1,0} shift-right-logical(a, bits)
  zero = u32[] constant(0)
  ROOT row_sum = u32[64]{0} reduce(shifted, zero), dimensions={1}, to_apply=add_u32
}

ENTRY main {
  a = u32[64,256]{1,0} parameter(0)
  bits = u32[64,256]{1,0} parameter(1)
  ROOT triton_fusion = u32[64]{0} fusion(a, bits), kind=kCustom,
    calls=triton_computation, backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["1"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1"}}}
})hlo";

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, ErrorSpec{0, 0}));
}

// `s8` weights converted to `bf16` (W8A16) in a 256x64 cluster tile split
// along M into two 128x64 CTA tiles. The 2e-2 tolerance allows for bf16
// rounding of the output (about 5 ulp at bf16's 2^-8 relative precision).
TEST_F(TritonEmitterTest, TwoCtaClusterGemmExecutesCorrectly) {
  if (auto cc = GpuComputeCapability().cuda_compute_capability();
      !cc || !cc->IsAtLeastHopper()) {
    GTEST_SKIP() << "CTA clusters require Hopper or newer CUDA GPUs.";
  }

  constexpr absl::string_view kHloText = R"hlo(
HloModule m

fdot {
  w = s8[512,256]{1,0} parameter(0)
  w_bf16 = bf16[512,256]{1,0} convert(w)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT dot = bf16[512,64]{1,0} dot(w_bf16, x),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    backend_config={sizes:[128]}
}

ENTRY main {
  w = s8[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT fusion = bf16[512,64]{1,0} fusion(w, x),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["256","64"]}],
          "num_warps":"4",
          "num_ctas":2,
          "num_stages":3,
          "is_tma_allowed":true}}}
})hlo";

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/2e-2, /*arel=*/2e-2}));
}

// 256x64 cluster tiles are split along M into two 128x64 CTA tiles. With both
// operands loaded straight from TMA descriptors, Triton can lower the dot to a
// 2-CTA `tcgen05.mma.cta_group::2` on Blackwell.
TEST_F(TritonEmitterTest, TwoCtaClusterBf16GemmSplitAlongMExecutesCorrectly) {
  if (auto cc = GpuComputeCapability().cuda_compute_capability();
      !cc || !cc->IsAtLeastHopper()) {
    GTEST_SKIP() << "CTA clusters require Hopper or newer CUDA GPUs.";
  }

  constexpr absl::string_view kHloText = R"hlo(
HloModule m

fdot {
  w = bf16[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT dot = bf16[512,64]{1,0} dot(w, x),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    backend_config={sizes:[128]}
}

ENTRY main {
  w = bf16[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT fusion = bf16[512,64]{1,0} fusion(w, x),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["256","64"]}],
          "num_warps":"4",
          "num_ctas":2,
          "num_stages":4,
          "is_tma_allowed":true}}}
})hlo";

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/2e-2, /*arel=*/2e-2}));
}

// 64x256 cluster tiles are split along N into two 64x128 CTA tiles, so the
// LHS tile is shared (multicast) by both CTAs.
TEST_F(TritonEmitterTest, TwoCtaClusterBf16GemmSplitAlongNExecutesCorrectly) {
  if (auto cc = GpuComputeCapability().cuda_compute_capability();
      !cc || !cc->IsAtLeastHopper()) {
    GTEST_SKIP() << "CTA clusters require Hopper or newer CUDA GPUs.";
  }

  constexpr absl::string_view kHloText = R"hlo(
HloModule m

fdot {
  w = bf16[128,256]{1,0} parameter(0)
  x = bf16[512,256]{1,0} parameter(1)
  ROOT dot = bf16[128,512]{1,0} dot(w, x),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    backend_config={sizes:[128]}
}

ENTRY main {
  w = bf16[128,256]{1,0} parameter(0)
  x = bf16[512,256]{1,0} parameter(1)
  ROOT fusion = bf16[128,512]{1,0} fusion(w, x),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64","256"]}],
          "num_warps":"4",
          "num_ctas":2,
          "num_stages":4,
          "is_tma_allowed":true}}}
})hlo";

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/2e-2, /*arel=*/2e-2}));
}

// Two fusions with identical computations and argument shapes but different
// `num_ctas` must not collide in `KernelReuseCache`.
TEST_F(TritonEmitterTest,
       IdenticalComputationsWithDifferentNumCtasDoNotCollideInCache) {
  if (auto cc = GpuComputeCapability().cuda_compute_capability();
      !cc || !cc->IsAtLeastHopper()) {
    GTEST_SKIP() << "CTA clusters require Hopper or newer CUDA GPUs.";
  }

  constexpr absl::string_view kHloText = R"hlo(
HloModule m

fdot_1cta {
  w = bf16[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT dot = bf16[512,64]{1,0} dot(w, x),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}

fdot_2cta {
  w = bf16[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  ROOT dot = bf16[512,64]{1,0} dot(w, x),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}

ENTRY main {
  w = bf16[512,256]{1,0} parameter(0)
  x = bf16[64,256]{1,0} parameter(1)
  f1 = bf16[512,64]{1,0} fusion(w, x),
    kind=kCustom, calls=fdot_1cta, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["256","64"]}],
          "num_warps":"4",
          "num_ctas":1,
          "num_stages":3,
          "is_tma_allowed":true}}}
  f2 = bf16[512,64]{1,0} fusion(w, x),
    kind=kCustom, calls=fdot_2cta, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["256","64"]}],
          "num_warps":"4",
          "num_ctas":2,
          "num_stages":3,
          "is_tma_allowed":true}}}
  ROOT out = (bf16[512,64]{1,0}, bf16[512,64]{1,0}) tuple(f1, f2)
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> verified_module,
                       ParseAndReturnVerifiedModule(kHloText));
  CompileAndOptionallyVerifyPtx(std::move(verified_module),
                                R"(
CHECK-DAG: .visible .entry f1
CHECK-DAG: .visible .entry f2
)",
                                /*run_optimization_passes=*/false);
  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/2e-2, /*arel=*/2e-2}));
}

// Verifies that `TritonFusion::EmitKernel` applies Triton-extracted
// `thread_dims` when `is_warp_specialization_allowed` is set on the fusion
// config even if `xla_gpu_experimental_enable_triton_warp_specialization` is
// false.
TEST_F(TritonEmitterTest,
       WarpSpecializationConfigAppliesThreadDimsWithoutDebugFlag) {
  auto cc = GpuComputeCapability().cuda_compute_capability();
  if (!cc || !cc->IsAtLeastBlackwell()) {
    GTEST_SKIP() << "Warp specialization requires Blackwell or newer GPUs.";
  }

  constexpr absl::string_view kHloText = R"hlo(
HloModule m

fdot {
  fdot.p0 = f16[256,256] parameter(0)
  fdot.p1 = f16[256,256] parameter(1)
  ROOT fdot.root = f16[256,256]{1,0} dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f16_f16_f32, backend_config={sizes:[64]}
}

ENTRY entry {
  entry.p0 = f16[256,256] parameter(0)
  entry.p1 = f16[256,256] parameter(1)
  ROOT fusion = f16[256,256] fusion(entry.p0, entry.p1),
    kind=kCustom, calls=fdot, backend_config={
      "fusion_backend_config":{
        "kind":"__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["128", "128"]}],
          "num_warps":"8",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":"1",
          "is_warp_specialization_allowed":"1"}}}
})hlo";

  EXPECT_TRUE(RunAndCompareNoHloPasses(
      kHloText, ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-3}));
}

TEST_F(TritonEmitterTest, LoopTransposeFusionSpmdGenerated) {
  const std::string kHloText = R"(
HloModule loop_transpose_fusion_module

fused_computation {
  param_0.1 = f32[160,4,128]{2,0,1} parameter(0)
  bitcast.3.1 = f32[4,160,128]{2,1,0} bitcast(param_0.1)
  ROOT transpose.1.1 = f32[160,4,128]{2,1,0} transpose(bitcast.3.1), dimensions={1,0,2}, frontend_attributes={is_spmd_generated="true"}
}

ENTRY entry_computation {
  param_0.2 = f32[160,4,128]{2,0,1} parameter(0)
  ROOT fusion = f32[160,4,128]{2,1,0} fusion(param_0.2), kind=kLoop, calls=fused_computation, frontend_attributes={is_spmd_generated="true"}
})";

  EXPECT_TRUE(RunAndCompareNoHloPasses(kHloText, kExactMatch));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
