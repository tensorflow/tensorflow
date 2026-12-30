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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/primitive_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::testing::HasSubstr;
using TritonEmitterDevicelessTest = HloHardwareIndependentTestBase;
using ::xla::xtile::BlockLevelParameters;

class WarpSpecializationTritonEmitterTest : public TritonEmitterDevicelessTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        TritonEmitterDevicelessTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_triton_warp_specialization(
        true);
    return debug_options;
  }
};

class ExperimentalTilingTritonEmitterTest : public TritonEmitterDevicelessTest {
 protected:
  // Emits and compiles the Triton fusion that is the root of `hlo_text` and
  // returns the Triton IR before the conversion to the TritonGPU dialect.
  absl::StatusOr<std::string> EmitAndCompileTritonFusion(
      absl::string_view hlo_text) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> hlo_module,
                     ParseAndReturnVerifiedModule(hlo_text));
    const HloFusionInstruction& fusion = *Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig backend_config,
                     fusion.backend_config<GpuBackendConfig>());
    BlockLevelParameters block_level_parameters =
        BlockLevelParameters::FromBlockLevelFusionConfig(
            backend_config.fusion_backend_config().block_level_fusion_config());
    const se::DeviceDescription dev_info =
        TestGpuDeviceInfo::RTXA6000DeviceInfo();
    mlir::MLIRContext mlir_context;
    RegisterSymbolicExprStorage(&mlir_context);

    ABSL_ASSIGN_OR_RETURN(TritonKernelSource triton_source,
                     CreateTritonModule("test_fn", fusion, dev_info,
                                        block_level_parameters, mlir_context));
    absl::Status status =
        TritonWrapper("test_fn", fusion, dev_info.gpu_compute_capability(),
                      dev_info, block_level_parameters,
                      llvm::Triple(nvptx::TargetTriple()), nvptx::DataLayout(),
                      mlir_context)
            .status();
    if (!status.ok()) {
      return status;
    }
    return triton_source.ToString();
  }
};

TEST_F(TritonEmitterDevicelessTest, FailsGracefullyIfNumWarpsIsMissing) {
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
    backend_config={"fusion_backend_config": {
      "kind":"__triton",
      "block_level_fusion_config": {"output_tiles":[{"sizes": ["1","1"]}]}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  llvm::LLVMContext llvm_ctx;
  llvm::Triple triple(nvptx::TargetTriple());
  std::string data_layout = nvptx::DataLayout();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{1, 1}};
  block_level_parameters.num_warps = 0;

  EXPECT_THAT(
      TritonWrapper(
          "test_fn", *triton_fusion,
          se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
          dev_info, block_level_parameters, triple, data_layout, mlir_context),
      absl_testing::StatusIs(
          absl::StatusCode::kFailedPrecondition,
          ::testing::HasSubstr(
              "(num_warps, num_ctas, num_stages) must be positive")));
}

TEST_F(TritonEmitterDevicelessTest, FailsGracefullyForInvalidNumCtas) {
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
    backend_config={"fusion_backend_config": {
      "kind":"__triton",
      "block_level_fusion_config": {"output_tiles":[{"sizes": ["1","1"]}]}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  llvm::Triple triple(nvptx::TargetTriple());
  std::string data_layout = nvptx::DataLayout();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{1, 1}};
  block_level_parameters.num_warps = 4;
  block_level_parameters.num_stages = 1;

  // CTA clusters require Hopper or newer CUDA GPUs.
  block_level_parameters.num_ctas = 2;
  EXPECT_THAT(
      TritonWrapper(
          "test_fn", *triton_fusion,
          se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
          dev_info, block_level_parameters, triple, data_layout, mlir_context),
      absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                             HasSubstr("require Hopper or newer")));

  // Non-power-of-two and >8 (non-portable) cluster sizes are rejected.
  const se::DeviceDescription h100_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  for (int invalid_num_ctas : {3, 16}) {
    SCOPED_TRACE(invalid_num_ctas);
    block_level_parameters.num_ctas = invalid_num_ctas;
    EXPECT_THAT(TritonWrapper("test_fn", *triton_fusion,
                              h100_info.gpu_compute_capability(), h100_info,
                              block_level_parameters, triple, data_layout,
                              mlir_context),
                absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                                       HasSubstr("power of two <= 8")));
  }
}

TEST_F(TritonEmitterDevicelessTest,
       BitcastReshapeDifferentTotalSizeRegressionTest) {
  // This is a regression test for a bug where indexing analysis would fail to
  // correctly preserve trivial dimensions, causing symbolic tile analysis to
  // produce an incorrect reshape.
  const std::string kHloText = R"(
fusion {
  p0 = bf16[1,5,4] parameter(0)
  p1 = f32[5,20]{0,1} parameter(1)
  convert = f32[1,5,4] convert(p0)
  slice = f32[1,5,2] slice(convert), slice={[0:1], [0:5], [2:4]}
  bitcast = f32[5,2] bitcast(slice)
  ROOT dot = f32[2,20] dot(bitcast, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0},
    backend_config={sizes:[16]}
}

ENTRY entry {
  p0 = bf16[1,5,4] parameter(0)
  p1 = f32[5,20]{0,1} parameter(1)
  ROOT root = f32[2,20] fusion(p0, p1), kind=kCustom, calls=fusion,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "num_warps":"2",
        "output_tiles":[{"sizes":["16","16"]}],
        "num_ctas":1,
        "num_stages":1,
        "is_tma_allowed":false}}}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  EXPECT_OK(
      CreateTritonModule("test_fn", *triton_fusion, dev_info,
                         BlockLevelParameters::FromBlockLevelFusionConfig(
                             triton_fusion->backend_config<GpuBackendConfig>()
                                 ->fusion_backend_config()
                                 .block_level_fusion_config()),
                         mlir_context));
}

TEST_F(TritonEmitterDevicelessTest, RejectsGenericFp4FusionOutput) {
  constexpr absl::string_view kHloText = R"(
fusion {
  p0 = f4e2m1fn[128,256]{1,0:E(4)} parameter(0)
  ROOT copy = f4e2m1fn[128,256]{1,0:E(4)} copy(p0)
}

ENTRY entry {
  p0 = f4e2m1fn[128,256]{1,0:E(4)} parameter(0)
  ROOT triton_fusion = f4e2m1fn[128,256]{1,0:E(4)} fusion(p0),
    kind=kCustom, calls=fusion,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "num_warps":"1",
        "output_tiles":[{"sizes":["1","1"]}],
        "num_ctas":"1",
        "num_stages":"1"}}}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info = TestGpuDeviceInfo::B200SXMDeviceInfo();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  EXPECT_THAT(
      CreateTritonModule("test_fn", *triton_fusion, dev_info,
                         BlockLevelParameters::FromBlockLevelFusionConfig(
                             triton_fusion->backend_config<GpuBackendConfig>()
                                 ->fusion_backend_config()
                                 .block_level_fusion_config()),
                         mlir_context),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr(
              "f4e2m1fn storage value must feed scaled-dot operand 0 or 1")));
}

TEST_F(WarpSpecializationTritonEmitterTest,
       ExtraWarpsAreRequestedForWarpSpecialization) {
  const std::string hlo_text = R"(
fdot {
  fdot.p0 = f16[256,256] parameter(0)
  fdot.p1 = f16[256,256] parameter(1)
  ROOT fdot.root = f16[256,256]{1,0} dot(fdot.p0, fdot.p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_f16_f16_f32,
    backend_config={sizes:[64]}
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

  // Check that we extract the launch configuration correctly when warp
  // specialization is used.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info = TestGpuDeviceInfo::B200SXMDeviceInfo();
  llvm::LLVMContext llvm_ctx;
  llvm::Triple triple(nvptx::TargetTriple());
  std::string data_layout = nvptx::DataLayout();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  ASSERT_OK_AND_ASSIGN(
      TritonWrapperResult result,
      TritonWrapper("test_fn", *fusion, se::CudaComputeCapability::Blackwell(),
                    dev_info,
                    BlockLevelParameters::FromBlockLevelFusionConfig(
                        fusion->backend_config<GpuBackendConfig>()
                            ->fusion_backend_config()
                            .block_level_fusion_config()),
                    triple, data_layout, mlir_context));

  // Warp specialization influences the total number of threads we end up
  // using. Usually we would expect num_warps * warp_size threads per block, but
  // Triton allocates extra "worker warps" when WS is used.
  //
  // NOTE: The value used here is based on inspecting the value in the IR.
  // Hopefully this is stable across different Triton versions. If it starts
  // failing, we could modify the value here to match and try to understand why
  // it changed.
  EXPECT_EQ(result.thread_dims.x, 384);
  EXPECT_EQ(result.thread_dims.y, 1);
  EXPECT_EQ(result.thread_dims.z, 1);
}

TEST_F(ExperimentalTilingTritonEmitterTest, ScanEmitOk) {
  constexpr absl::string_view kHloText = R"(
scan_computation {
  p_carry = f32[] parameter(0)
  p_input = f32[] parameter(1)
  add = f32[] add(p_carry, p_input)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

fusion_computation {
  p0 = f32[1024]{0} parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024]{0}, f32[]) scan(p0, p1), dimensions={0}, num_carries=1, is_associative=true, to_apply=scan_computation
  ROOT gte = f32[1024]{0} get-tuple-element(scan), index=0
}

ENTRY main {
  param0 = f32[1024]{0} parameter(0)
  param1 = f32[] parameter(1)
  ROOT triton_fusion = f32[1024]{0} fusion(param0, param1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": []}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)";

  ASSERT_OK_AND_ASSIGN(std::string triton_ir,
                       EmitAndCompileTritonFusion(kHloText));

  // The scan fits into a single tile, so there is no loop and no carry. The
  // unit-dimension init is broadcast to the tile shape, which folds into the
  // splat of the scalar init value.
  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK:         %[[INPUT:.*]] = xtile.extract %arg0[%c0] [1024] [1] : memref<1024xf32> -> tensor<1024xf32>
// CHECK:         %[[INIT:.*]] = xtile.extract %arg1[] [] [] : memref<f32> -> tensor<f32>
// CHECK:         %[[INIT_SCALAR:.*]] = tensor.extract %[[INIT]][] : tensor<f32>
// CHECK:         %[[SCAN:.*]] = "tt.scan"(%[[INPUT]]) <{axis = 0 : i32, reverse = false}> ({
// CHECK:         ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32):
// CHECK:           %[[ADD:.*]] = arith.addf %[[LHS]], %[[RHS]] : f32
// CHECK:           tt.scan.return %[[ADD]] : f32
// CHECK:         }) : (tensor<1024xf32>) -> tensor<1024xf32>
// CHECK:         %[[BCAST_INIT:.*]] = tt.splat %[[INIT_SCALAR]] : f32 -> tensor<1024xf32>
// CHECK:         %[[OUTPUT:.*]] = arith.addf %[[BCAST_INIT]], %[[SCAN]] : tensor<1024xf32>
// CHECK-NOT:     tt.reshape
// CHECK:         xtile.insert %[[OUTPUT]] into %arg2[%c0] [1024] [1] : tensor<1024xf32> -> memref<1024xf32>
)";

  EXPECT_THAT(RunFileCheck(triton_ir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_ir;
}

TEST_F(ExperimentalTilingTritonEmitterTest, Scan1DTiledEmitOk) {
  constexpr absl::string_view kHloText = R"(
scan_computation {
  p_carry = f32[] parameter(0)
  p_input = f32[] parameter(1)
  add = f32[] add(p_carry, p_input)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

fusion_computation {
  p0 = f32[1024]{0} parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024]{0}, f32[]) scan(p0, p1), dimensions={0}, num_carries=1, is_associative=true, to_apply=scan_computation, backend_config={"sizes": [256]}
  ROOT gte = f32[1024]{0} get-tuple-element(scan), index=0
}

ENTRY main {
  param0 = f32[1024]{0} parameter(0)
  param1 = f32[] parameter(1)
  ROOT triton_fusion = f32[1024]{0} fusion(param0, param1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": []}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)";

  ASSERT_OK_AND_ASSIGN(std::string triton_ir,
                       EmitAndCompileTritonFusion(kHloText));

  // The carry of a tiled 1D scan is a rank-1 tensor, not a rank-zero tensor,
  // which TritonGPU does not support. It is the last element of the scan
  // output, selected with a masked reduction.
  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK:         %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}}) -> (tensor<1xf32>)
// CHECK:           %[[BCAST_CARRY:.*]] = tt.broadcast %[[CARRY]] : tensor<1xf32> -> tensor<256xf32>
// CHECK:           %[[OUTPUT:.*]] = arith.addf %[[BCAST_CARRY]], %{{.*}} : tensor<256xf32>
// CHECK:           %[[MASKED:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<256xi1>, tensor<256xi32>
// CHECK:           %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 0 : i32}> ({
// CHECK:             arith.ori
// CHECK:           }) : (tensor<256xi32>) -> i32
// CHECK:           %[[SPLAT:.*]] = tt.splat %[[REDUCE]] : i32 -> tensor<1xi32>
// CHECK:           %[[NEXT_CARRY:.*]] = tt.bitcast %[[SPLAT]] : tensor<1xi32> -> tensor<1xf32>
// CHECK-NOT:       tt.gather
// CHECK:           scf.yield %[[NEXT_CARRY]] : tensor<1xf32>
)";

  EXPECT_THAT(RunFileCheck(triton_ir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_ir;
}

TEST_F(ExperimentalTilingTritonEmitterTest, Scan1DReverseTiledEmitOk) {
  constexpr absl::string_view kHloText = R"(
scan_computation {
  p_carry = f32[] parameter(0)
  p_input = f32[] parameter(1)
  add = f32[] add(p_carry, p_input)
  ROOT tuple = (f32[], f32[]) tuple(add, add)
}

fusion_computation {
  p0 = f32[1024]{0} parameter(0)
  p1 = f32[] parameter(1)
  scan = (f32[1024]{0}, f32[]) scan(p0, p1), dimensions={0}, is_reverse=true, num_carries=1, is_associative=true, to_apply=scan_computation, backend_config={"sizes": [256]}
  ROOT gte = f32[1024]{0} get-tuple-element(scan), index=0
}

ENTRY main {
  param0 = f32[1024]{0} parameter(0)
  param1 = f32[] parameter(1)
  ROOT triton_fusion = f32[1024]{0} fusion(param0, param1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": []}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)";

  ASSERT_OK_AND_ASSIGN(std::string triton_ir,
                       EmitAndCompileTritonFusion(kHloText));

  // In a reverse tiled scan, the carry is element 0 of the scan output.
  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK:         %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}}) -> (tensor<1xf32>)
// CHECK:           %[[BCAST_CARRY:.*]] = tt.broadcast %[[CARRY]] : tensor<1xf32> -> tensor<256xf32>
// CHECK:           %[[OUTPUT:.*]] = arith.addf %[[BCAST_CARRY]], %{{.*}} : tensor<256xf32>
// CHECK:           %[[MASKED:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<256xi1>, tensor<256xi32>
// CHECK:           %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 0 : i32}> ({
// CHECK:             arith.ori
// CHECK:           }) : (tensor<256xi32>) -> i32
// CHECK:           %[[SPLAT:.*]] = tt.splat %[[REDUCE]] : i32 -> tensor<1xi32>
// CHECK:           %[[NEXT_CARRY:.*]] = tt.bitcast %[[SPLAT]] : tensor<1xi32> -> tensor<1xf32>
// CHECK-NOT:       tt.gather
// CHECK:           scf.yield %[[NEXT_CARRY]] : tensor<1xf32>
)";

  EXPECT_THAT(RunFileCheck(triton_ir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_ir;
}

// The carry is extracted by bitcasting the scan output to an integer of the
// same width, which is i16 for bf16. Compiling the fusion covers lowering the
// `or` reduction over i16, which cannot use the 32-bit `redux.sync` fast path.
TEST_F(ExperimentalTilingTritonEmitterTest, ScanBf16TiledEmitOk) {
  constexpr absl::string_view kHloText = R"(
scan_computation {
  p_carry = bf16[] parameter(0)
  p_input = bf16[] parameter(1)
  add = bf16[] add(p_carry, p_input)
  ROOT tuple = (bf16[], bf16[]) tuple(add, add)
}

fusion_computation {
  p0 = bf16[1024]{0} parameter(0)
  p1 = bf16[] parameter(1)
  scan = (bf16[1024]{0}, bf16[]) scan(p0, p1), dimensions={0}, num_carries=1, is_associative=true, to_apply=scan_computation, backend_config={"sizes": [256]}
  ROOT gte = bf16[1024]{0} get-tuple-element(scan), index=0
}

ENTRY main {
  param0 = bf16[1024]{0} parameter(0)
  param1 = bf16[] parameter(1)
  ROOT triton_fusion = bf16[1024]{0} fusion(param0, param1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": []}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)";

  ASSERT_OK_AND_ASSIGN(std::string triton_ir,
                       EmitAndCompileTritonFusion(kHloText));

  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK:         %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}}) -> (tensor<1xbf16>)
// CHECK:           %[[MASKED:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<256xi1>, tensor<256xi16>
// CHECK:           %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 0 : i32}> ({
// CHECK:             arith.ori
// CHECK:           }) : (tensor<256xi16>) -> i16
// CHECK:           %[[SPLAT:.*]] = tt.splat %[[REDUCE]] : i16 -> tensor<1xi16>
// CHECK:           %[[NEXT_CARRY:.*]] = tt.bitcast %[[SPLAT]] : tensor<1xi16> -> tensor<1xbf16>
// CHECK-NOT:       tt.gather
// CHECK:           scf.yield %[[NEXT_CARRY]] : tensor<1xbf16>
)";

  EXPECT_THAT(RunFileCheck(triton_ir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_ir;
}

TEST_F(ExperimentalTilingTritonEmitterTest, Scan2DTiledEmitOk) {
  constexpr absl::string_view kHloText = R"(
scan_computation {
  p_carry = f32[16]{0} parameter(0)
  p_input = f32[16]{0} parameter(1)
  add = f32[16]{0} add(p_carry, p_input)
  ROOT tuple = (f32[16]{0}, f32[16]{0}) tuple(add, add)
}

fusion_computation {
  p0 = f32[16,1024]{1,0} parameter(0)
  p1 = f32[16]{0} parameter(1)
  scan = (f32[16,1024]{1,0}, f32[16]{0}) scan(p0, p1), dimensions={1}, num_carries=1, is_associative=true, to_apply=scan_computation, backend_config={"sizes": [256]}
  ROOT gte = f32[16,1024]{1,0} get-tuple-element(scan), index=0
}

ENTRY main {
  param0 = f32[16,1024]{1,0} parameter(0)
  param1 = f32[16]{0} parameter(1)
  ROOT triton_fusion = f32[16,1024]{1,0} fusion(param0, param1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": [16]}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)";

  ASSERT_OK_AND_ASSIGN(std::string triton_ir,
                       EmitAndCompileTritonFusion(kHloText));

  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK:         %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = %{{.*}}) -> (tensor<16x1xf32>)
// CHECK:           %[[BCAST_CARRY:.*]] = tt.broadcast %[[CARRY]] : tensor<16x1xf32> -> tensor<16x256xf32>
// CHECK:           %[[OUTPUT:.*]] = arith.addf %[[BCAST_CARRY]], %{{.*}} : tensor<16x256xf32>
// CHECK:           %[[MASKED:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : tensor<16x256xi1>, tensor<16x256xi32>
// CHECK:           %[[REDUCE:.*]] = "tt.reduce"(%[[MASKED]]) <{axis = 1 : i32}> ({
// CHECK:             arith.ori
// CHECK:           }) : (tensor<16x256xi32>) -> tensor<16xi32>
// CHECK:           %[[EXPAND:.*]] = tt.expand_dims %[[REDUCE]] {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
// CHECK:           %[[NEXT_CARRY:.*]] = tt.bitcast %[[EXPAND]] : tensor<16x1xi32> -> tensor<16x1xf32>
// CHECK-NOT:       tt.gather
// CHECK:           scf.yield %[[NEXT_CARRY]] : tensor<16x1xf32>
)";

  EXPECT_THAT(RunFileCheck(triton_ir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_ir;
}

class UnsignedIntegerOpsTest
    : public TritonEmitterDevicelessTest,
      public ::testing::WithParamInterface<PrimitiveType> {};

TEST_P(UnsignedIntegerOpsTest, UnsignedIntegerOpsEmittedCorrectly) {
  const PrimitiveType data_type = GetParam();
  const std::string type_str =
      primitive_util::LowercasePrimitiveTypeName(data_type);

  const std::string kHloText = absl::Substitute(R"(
fusion_computation {
  p0 = $0[1024]{0} parameter(0)
  p1 = $0[1024]{0} parameter(1)
  add = $0[1024]{0} add(p0, p1)
  mul = $0[1024]{0} multiply(add, p1)
  div = $0[1024]{0} divide(mul, p0)
  rem = $0[1024]{0} remainder(div, p1)
  max = $0[1024]{0} maximum(rem, p0)
  min = $0[1024]{0} minimum(max, p1)
  and = $0[1024]{0} and(min, p0)
  or  = $0[1024]{0} or(and, p1)
  ROOT xor = $0[1024]{0} xor(or, p0)
}

ENTRY main {
  p0 = $0[1024]{0} parameter(0)
  p1 = $0[1024]{0} parameter(1)
  ROOT triton_fusion = $0[1024]{0} fusion(p0, p1), kind=kCustom, calls=fusion_computation, backend_config={
    "fusion_backend_config": {
      "kind": "__triton_nested_gemm_fusion",
      "block_level_fusion_config": {
        "output_tiles": [{"sizes": ["1024"]}],
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1
      }
    }
  }
}
)",
                                                type_str);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));
  const HloFusionInstruction* triton_fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  const se::DeviceDescription dev_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       triton_fusion->backend_config<GpuBackendConfig>());

  ASSERT_OK_AND_ASSIGN(
      TritonKernelSource triton_source,
      CreateTritonModule("test_fn", *triton_fusion, dev_info,
                         BlockLevelParameters::FromBlockLevelFusionConfig(
                             backend_config.fusion_backend_config()
                                 .block_level_fusion_config()),
                         mlir_context));

  std::string triton_mlir = triton_source.ToString();

  constexpr absl::string_view kPattern = R"(
// CHECK-LABEL: @test_fn
// CHECK: arith.addi
// CHECK: arith.muli
// CHECK: arith.divui
// CHECK: arith.remui
// CHECK: arith.maxui
// CHECK: arith.minui
// CHECK: arith.andi
// CHECK: arith.ori
// CHECK: arith.xori
)";

  EXPECT_THAT(RunFileCheck(triton_mlir, kPattern),
              absl_testing::IsOkAndHolds(true))
      << triton_mlir;
}

INSTANTIATE_TEST_SUITE_P(
    UnsignedIntegerOpsTests, UnsignedIntegerOpsTest,
    ::testing::Values(U8, U16, U32, U64),
    [](const ::testing::TestParamInfo<PrimitiveType>& info) {
      return std::string(
          primitive_util::LowercasePrimitiveTypeName(info.param));
    });

// Regression test for b/545031850: verifies that multi-stage pipelined fusions
// with unaligned broadcast operands compile cleanly on Blackwell without
// crashing in Triton's loop pipeliner.
TEST_F(TritonEmitterDevicelessTest,
       Sub128ByteTileBroadcastCompilesWithoutPipelinerCrash) {
  constexpr absl::string_view kHloText = R"(
gemm_fusion_dot_computation {
  parameter_0 = f16[4,512]{1,0} parameter(0)
  broadcast_0 = f16[546,4,512]{2,1,0} broadcast(parameter_0), dimensions={1,2}
  parameter_1 = f16[4,512,512]{2,1,0} parameter(1)
  ROOT dot = f32[4,546,512]{2,1,0} dot(broadcast_0, parameter_1),
    lhs_batch_dims={1}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1},
    backend_config={"sizes":["32"]}
}

ENTRY entry {
  p0 = f16[4,512]{1,0} parameter(0)
  p1 = f16[4,512,512]{2,1,0} parameter(1)
  ROOT fusion = f32[4,546,512]{2,1,0} fusion(p0, p1), kind=kCustom,
    calls=gemm_fusion_dot_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton_nested_gemm_fusion","block_level_fusion_config":{"num_warps":"4","output_tiles":[{"sizes":["1","64","32"]}],"num_ctas":1,"num_stages":2,"is_tma_allowed":true,"is_warp_specialization_allowed":false,"waves_per_eu":0,"num_tiles_per_pid":0}}}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  const auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  ASSERT_NE(fusion, nullptr);
  const se::DeviceDescription dev_info = TestGpuDeviceInfo::B200SXMDeviceInfo();
  const llvm::Triple triple(nvptx::TargetTriple());
  const std::string data_layout = nvptx::DataLayout();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  ASSERT_OK_AND_ASSIGN(const auto gpu_backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_OK(TritonWrapper("test_fn", *fusion,
                          se::CudaComputeCapability::Blackwell(), dev_info,
                          BlockLevelParameters::FromBlockLevelFusionConfig(
                              gpu_backend_config.fusion_backend_config()
                                  .block_level_fusion_config()),
                          triple, data_layout, mlir_context));
}

TEST_F(TritonEmitterDevicelessTest, AllGatherFusionUsesTiledHloComputation) {
  constexpr absl::string_view kHloText = R"(
f {
  param0 = f32[128,128]{1,0} parameter(0)
  ROOT result = f32[256,128]{1,0} all-gather(param0),
    replica_groups={{0,1}}, dimensions={0}
}

ENTRY entry {
  p0 = f32[128,128]{1,0} parameter(0)
  ROOT fusion = f32[256,128]{1,0} fusion(p0),
    kind=kCustom, calls=f,
    backend_config={
      "fusion_backend_config": {
        "kind": "__triton_collective",
        "block_level_fusion_config": {
          "num_warps": "4",
          "output_tiles": [{sizes: [16,16]}],
          "num_ctas": 1,
          "num_stages": 1,
          "is_tma_allowed": false,
          "is_warp_specialization_allowed": false
        }
      }
    }
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHloText));

  const auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  ASSERT_NE(fusion, nullptr);

  const se::DeviceDescription dev_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  ASSERT_OK_AND_ASSIGN(const auto gpu_backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_OK(CreateTritonModule("test_fn", *fusion, dev_info,
                               BlockLevelParameters::FromBlockLevelFusionConfig(
                                   gpu_backend_config.fusion_backend_config()
                                       .block_level_fusion_config()),
                               mlir_context));
}

TEST_F(TritonEmitterDevicelessTest, RocmAllocatesSharedMemoryStatically) {
  constexpr absl::string_view kHloText = R"(
gemm_fusion_dot_computation {
  p0 = f16[256,256]{1,0} parameter(0)
  p1 = f16[256,256]{1,0} parameter(1)
  ROOT dot = f32[256,256]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={"sizes":["32"]}
}

ENTRY entry {
  p0 = f16[256,256]{1,0} parameter(0)
  p1 = f16[256,256]{1,0} parameter(1)
  ROOT fusion = f32[256,256]{1,0} fusion(p0, p1), kind=kCustom,
    calls=gemm_fusion_dot_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_nested_gemm_fusion",
      "block_level_fusion_config":{
        "num_warps":"4",
        "output_tiles":[{"sizes":["64","64"]}],
        "num_ctas":1,
        "num_stages":2,
        "is_tma_allowed":false,
        "is_warp_specialization_allowed":false}}}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  const auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  ASSERT_NE(fusion, nullptr);
  ASSERT_OK_AND_ASSIGN(const auto gpu_backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  const BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          gpu_backend_config.fusion_backend_config()
              .block_level_fusion_config());

  se::DeviceDescription dev_info = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  const llvm::Triple triple(amdgpu::TargetTriple());
  const std::string data_layout = amdgpu::DataLayout();
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  ASSERT_OK_AND_ASSIGN(
      TritonWrapperResult result,
      TritonWrapper("test_fn", *fusion, dev_info.gpu_compute_capability(),
                    dev_info, block_level_parameters, triple, data_layout,
                    mlir_context));

  // Triton allocates LDS statically in `global_smem`, so dynamic shared memory
  // requested at launch must be 0 to avoid double-allocating LDS.
  EXPECT_EQ(result.shmem_bytes, 0);
  auto llvm_module = std::move(result.kernel_source).thread_safe_module();
  ASSERT_NE(llvm_module.getModuleUnlocked(), nullptr);
  llvm::GlobalVariable* global_smem =
      llvm_module.getModuleUnlocked()->getNamedGlobal("global_smem");
  ASSERT_NE(global_smem, nullptr);
  EXPECT_TRUE(global_smem->hasInternalLinkage());
  EXPECT_EQ(global_smem->getAddressSpace(), 3);
  ASSERT_TRUE(global_smem->getValueType()->isArrayTy());
  EXPECT_GT(global_smem->getValueType()->getArrayNumElements(), 0);

  // LowerTritonToLlvmDialect must still enforce the device LDS limit against
  // the static `ttg.shared` allocation.
  dev_info.set_shared_memory_per_block_optin(1);
  EXPECT_THAT(
      TritonWrapper("test_fn", *fusion, dev_info.gpu_compute_capability(),
                    dev_info, block_level_parameters, triple, data_layout,
                    mlir_context),
      absl_testing::StatusIs(
          absl::StatusCode::kResourceExhausted,
          ::testing::HasSubstr("Shared memory size limit exceeded")));
}

TEST_F(TritonEmitterDevicelessTest, CreateTritonModuleReturnsScheduleNumPids) {
  constexpr absl::string_view kHloText = R"(
triton_computation {
  param_0 = bf16[100] parameter(0)
  ROOT abs = bf16[100] abs(param_0)
}

ENTRY entry_computation {
  param_0 = bf16[100] parameter(0)
  ROOT fusion = bf16[100] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["3"]}],
                                   "num_warps":"4",
                                   "num_ctas":"1",
                                   "num_stages":"1",
                                   "num_tiles_per_pid":"3"}}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  const auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(const auto gpu_backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  const BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          gpu_backend_config.fusion_backend_config()
              .block_level_fusion_config());

  se::DeviceDescription dev_info = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  // Tile size 3 pads to 4: ceil(100 / 4) = 25 tiles, ceil(25 / 3) = 9 PIDs.
  // Verify that the device grid X limit is checked against the scheduled PID
  // count (9), not the ungrouped tile count (25).
  dev_info.set_block_dim_limit_x(9);
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);

  int64_t num_pids = 0;
  ASSERT_OK(CreateTritonModule("test_fn", *fusion, dev_info,
                               block_level_parameters, mlir_context, &num_pids)
                .status());
  EXPECT_EQ(num_pids, 9);

  dev_info.set_block_dim_limit_x(8);
  EXPECT_THAT(
      CreateTritonModule("test_fn", *fusion, dev_info, block_level_parameters,
                         mlir_context, &num_pids),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("exceeds the device grid X limit")));
}

class TilingConfigParityTest : public TritonEmitterDevicelessTest {
 protected:
  struct EmittedIr {
    std::string mlir;
    std::string llvm;
  };

  absl::StatusOr<EmittedIr> EmitTritonMlirAndLlvm(absl::string_view hlo_text,
                                                  bool enable_new_config) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> hlo_module,
                     ParseAndReturnVerifiedModule(hlo_text));
    hlo_module->mutable_config()
        .mutable_debug_options()
        .clear_xla_experimental_tiling_options();
    if (enable_new_config) {
      hlo_module->mutable_config()
          .mutable_debug_options()
          .add_xla_experimental_tiling_options(
              DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
    }
    const auto& fusion = *Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig backend_config,
                     fusion.backend_config<GpuBackendConfig>());
    ABSL_ASSIGN_OR_RETURN(BlockLevelParameters block_level_parameters,
                     xtile::ParseAndVerifyBlockLevelParameters(
                         *fusion.fused_instructions_computation(),
                         backend_config.fusion_backend_config()
                             .block_level_fusion_config()));

    const se::DeviceDescription dev_info =
        TestGpuDeviceInfo::RTXA6000DeviceInfo();
    const llvm::Triple triple(nvptx::TargetTriple());
    const std::string data_layout = nvptx::DataLayout();

    mlir::MLIRContext mlir_context;
    RegisterSymbolicExprStorage(&mlir_context);
    ABSL_ASSIGN_OR_RETURN(TritonKernelSource triton_source,
                     CreateTritonModule("test_fn", fusion, dev_info,
                                        block_level_parameters, mlir_context));

    mlir::MLIRContext wrapper_mlir_context;
    RegisterSymbolicExprStorage(&wrapper_mlir_context);
    ABSL_ASSIGN_OR_RETURN(
        TritonWrapperResult wrapper_result,
        TritonWrapper("test_fn", fusion, dev_info.gpu_compute_capability(),
                      dev_info, block_level_parameters, triple, data_layout,
                      wrapper_mlir_context));
    return EmittedIr{triton_source.ToString(),
                     wrapper_result.kernel_source.ToString()};
  }

  // Substitutes `legacy_config` and `tiling_config` into `$0` of
  // `hlo_template`, emits MLIR and LLVM IR for legacy (with `new_config` off
  // and on) and explicit `tiling`, verifies they match, and returns the
  // emitted IR for the new `tiling` config.
  absl::StatusOr<EmittedIr> EmitAndVerifyParityWithLegacy(
      absl::string_view hlo_template, absl::string_view legacy_config,
      absl::string_view tiling_config) {
    const std::string legacy_hlo =
        absl::Substitute(hlo_template, legacy_config);
    ABSL_ASSIGN_OR_RETURN(
        EmittedIr legacy,
        EmitTritonMlirAndLlvm(legacy_hlo, /*enable_new_config=*/false));
    ABSL_ASSIGN_OR_RETURN(
        EmittedIr legacy_via_new_config,
        EmitTritonMlirAndLlvm(legacy_hlo, /*enable_new_config=*/true));
    EXPECT_EQ(legacy_via_new_config.mlir, legacy.mlir);
    EXPECT_EQ(legacy_via_new_config.llvm, legacy.llvm);
    ABSL_ASSIGN_OR_RETURN(
        EmittedIr tiling,
        EmitTritonMlirAndLlvm(absl::Substitute(hlo_template, tiling_config),
                              /*enable_new_config=*/true));
    EXPECT_EQ(tiling.mlir, legacy.mlir);
    EXPECT_EQ(tiling.llvm, legacy.llvm);
    return tiling;
  }
};

TEST_F(TilingConfigParityTest, RootAnchoredMatchesLegacyMlirAndLlvmIr) {
  constexpr absl::string_view kHloTemplate = R"hlo(
fusion_body {
  p0 = f16[64,128] parameter(0)
  p1 = f16[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f16[64,128] parameter(0)
  p1 = f16[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(p0, p1), kind=kCustom, calls=fusion_body,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        $0,
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
}
)hlo";

  constexpr absl::string_view kLegacyConfig = R"json(
    "output_tiles":[{"sizes":["32","64"]}],
    "sequential_tile_sizes":["32"])json";
  constexpr absl::string_view kTilingConfig = R"json(
    "tiling":{
      "anchors":[{
        "instruction":"root",
        "output":["32","64"],
        "extra":["32"]}]})json";

  EXPECT_OK(EmitAndVerifyParityWithLegacy(kHloTemplate, kLegacyConfig,
                                          kTilingConfig));
}

TEST_F(TilingConfigParityTest, NumTilesPerPidMatchesLegacyMlirAndLlvmIr) {
  constexpr absl::string_view kHloTemplate = R"hlo(
fusion_body {
  p0 = f32[128,64] parameter(0)
  ROOT abs = f32[128,64] abs(p0)
}

ENTRY entry {
  p0 = f32[128,64] parameter(0)
  ROOT fusion = f32[128,64] fusion(p0), kind=kCustom, calls=fusion_body,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        $0,
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
}
)hlo";

  constexpr absl::string_view kLegacyConfig = R"json(
    "output_tiles":[{"sizes":["16","64"]}],
    "num_tiles_per_pid":"2")json";
  constexpr absl::string_view kTilingConfig = R"json(
    "tiling":{
      "anchors":[{"instruction":"root","output":["16","64"]}],
      "num_tiles_per_pid":"2"})json";

  ASSERT_OK_AND_ASSIGN(EmittedIr tiling,
                       EmitAndVerifyParityWithLegacy(
                           kHloTemplate, kLegacyConfig, kTilingConfig));
  EXPECT_THAT(tiling.mlir, HasSubstr("scf.for"));
}

TEST_F(TilingConfigParityTest, GroupSizeMatchesLegacyMlirAndLlvmIr) {
  constexpr absl::string_view kHloTemplate = R"hlo(
fusion_body {
  lhs = f32[480,256] parameter(0)
  rhs = f32[4,256,96] parameter(1)
  gs = s32[4] parameter(2)
  ROOT rd = f32[480,96] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}

ENTRY entry {
  p0 = f32[480,256] parameter(0)
  p1 = f32[4,256,96] parameter(1)
  p2 = s32[4] parameter(2)
  ROOT fusion = f32[480,96] fusion(p0, p1, p2), kind=kCustom, calls=fusion_body,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        $0,
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
}
)hlo";

  constexpr absl::string_view kLegacyConfig = R"json(
    "output_tiles":[{"sizes":["32","32"]}],
    "sequential_tile_sizes":["1","32"],
    "group_size":2)json";
  constexpr absl::string_view kTilingConfigTemplate = R"json(
    "tiling":{
      "anchors":[{
        "instruction":"root",
        "output":["32","32"],
        "extra":["1","32"]}],
      "group_size":$0})json";

  ASSERT_OK_AND_ASSIGN(EmittedIr tiling,
                       EmitAndVerifyParityWithLegacy(
                           kHloTemplate, kLegacyConfig,
                           absl::Substitute(kTilingConfigTemplate, 2)));
  ASSERT_OK_AND_ASSIGN(
      EmittedIr group_size_1,
      EmitTritonMlirAndLlvm(
          absl::Substitute(kHloTemplate,
                           absl::Substitute(kTilingConfigTemplate, 1)),
          /*enable_new_config=*/true));
  EXPECT_NE(tiling.mlir, group_size_1.mlir);
}

TEST_F(TilingConfigParityTest, SoftmaxMatchesLegacyMlirAndLlvmIr) {
  constexpr absl::string_view kHloTemplate = R"hlo(
max_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT res = f32[] maximum(lhs, rhs)
}
add_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT res = f32[] add(lhs, rhs)
}
fusion_body {
  p0 = f32[8,64] parameter(0)
  neg_inf = f32[] constant(-inf)
  zero = f32[] constant(0)
  r0 = f32[8] reduce(p0, neg_inf), dimensions={1}, to_apply=max_fn
  b0 = f32[8,64] broadcast(r0), dimensions={0}
  sub = f32[8,64] subtract(p0, b0)
  exp = f32[8,64] exponential(sub)
  r1 = f32[8] reduce(exp, zero), dimensions={1}, to_apply=add_fn
  b1 = f32[8,64] broadcast(r1), dimensions={0}
  ROOT div = f32[8,64] divide(exp, b1)
}
ENTRY entry {
  p0 = f32[8,64] parameter(0)
  ROOT fusion = f32[8,64] fusion(p0), kind=kCustom, calls=fusion_body,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{$0,
        "num_warps":"2","num_ctas":"1","num_stages":"1"}}}
})hlo";
  constexpr absl::string_view kLegacyConfig =
      R"json("output_tiles":[{"sizes":["1","32"]}],
        "sequential_tile_sizes":["16","8"])json";
  constexpr absl::string_view kTilingConfig =
      R"json("tiling":{"anchors":[
        {"instruction":"root","output":["1","32"]},
        {"instruction":"reduce.0","extra":["8"]},
        {"instruction":"reduce.1","extra":["16"]}]})json";
  EXPECT_OK(EmitAndVerifyParityWithLegacy(kHloTemplate, kLegacyConfig,
                                          kTilingConfig));
}

TEST_F(TritonEmitterDevicelessTest, PoisonOobLoadsConfiguresTmaMetadata) {
  constexpr absl::string_view kHloText = R"(
fusion {
  p0 = f32[13,128] parameter(0)
  p1 = s8[13,128] parameter(1)
  c1 = f32[13,128] convert(p1)
  ROOT add = f32[13,128] add(p0, c1)
}

ENTRY entry {
  p0 = f32[13,128] parameter(0)
  p1 = s8[13,128] parameter(1)
  ROOT root = f32[13,128] fusion(p0, p1), kind=kCustom, calls=fusion,
    backend_config={
      "fusion_backend_config":{
        "kind":"__triton",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["16","32"]}],
          "num_warps":"4",
          "num_ctas":"1",
          "num_stages":"1",
          "is_tma_allowed":true}}}
})";
  using ::stream_executor::gpu::TmaDescriptor;
  using TmaFloatOobFill = TmaDescriptor::TmaFloatOobFill;
  using ::testing::AllOf;
  using ::testing::Contains;
  using ::testing::Key;
  using ::testing::Not;
  using ::testing::Pair;
  using ::testing::Property;

  auto compile =
      [&](bool poison_oob_loads) -> absl::StatusOr<TritonWrapperResult> {
    auto config = GetModuleConfigForTest();
    config.mutable_debug_options()
        .set_xla_gpu_unsupported_triton_poison_oob_loads(poison_oob_loads);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(kHloText, config));
    const auto* fusion = Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    ABSL_ASSIGN_OR_RETURN(auto backend_config,
                     fusion->backend_config<GpuBackendConfig>());
    const se::DeviceDescription h100_info =
        TestGpuDeviceInfo::H100SXMDeviceInfo();
    mlir::MLIRContext mlir_context;
    RegisterSymbolicExprStorage(&mlir_context);
    return TritonWrapper(
        "test_fn", *fusion, h100_info.gpu_compute_capability(), h100_info,
        BlockLevelParameters::FromBlockLevelFusionConfig(
            backend_config.fusion_backend_config().block_level_fusion_config()),
        llvm::Triple(nvptx::TargetTriple()), nvptx::DataLayout(), mlir_context);
  };

  ASSERT_OK_AND_ASSIGN(TritonWrapperResult default_result,
                       compile(/*poison_oob_loads=*/false));
  EXPECT_THAT(default_result.tma_metadata.arg_index_to_tma_info,
              AllOf(Contains(Pair(0, Property("float_oob_fill",
                                              &TmaDescriptor::float_oob_fill,
                                              TmaFloatOobFill::kNone))),
                    Contains(Pair(1, Property("float_oob_fill",
                                              &TmaDescriptor::float_oob_fill,
                                              TmaFloatOobFill::kNone)))));

  ASSERT_OK_AND_ASSIGN(TritonWrapperResult poisoned_result,
                       compile(/*poison_oob_loads=*/true));
  // 1-byte loads must not use TMA when poisoning OOB loads.
  EXPECT_THAT(
      poisoned_result.tma_metadata.arg_index_to_tma_info,
      AllOf(Contains(Pair(
                0, Property("float_oob_fill", &TmaDescriptor::float_oob_fill,
                            TmaFloatOobFill::kNanRequestZeroFma))),
            Not(Contains(Key(1)))));
}
}  // namespace
}  // namespace xla::gpu
