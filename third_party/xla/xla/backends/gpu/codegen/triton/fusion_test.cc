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
#include "xla/backends/gpu/codegen/triton/fusion.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/codegen/fusions.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Optional;

class TritonFusionTest : public HloHardwareIndependentTestBase {};

TEST_F(TritonFusionTest,
       TritonFusionWithBlockLevelFusionConfig_LaunchConfigIsCorrect) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion.1 = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4","127"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion, nullptr);
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(125 / 4)=*/32);
  EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(),
            /*32 * num_warps=*/128);
  EXPECT_EQ(launch_config->block_level_parameters.output_tile_sizes.size(), 1);
  EXPECT_THAT(launch_config->block_level_parameters.output_tile_sizes[0],
              ElementsAre(4, 127));
}

TEST_F(TritonFusionTest, LaunchConfigAccountsForTilesPerProgram) {
  for (const auto& [tiles_per_program, expected_blocks] :
       {std::pair{1, 32}, std::pair{4, 8}, std::pair{3, 11}}) {
    SCOPED_TRACE(tiles_per_program);
    const std::string hlo = R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4","127"]}],
                                   "num_warps":"4",
                                   "num_tiles_per_pid":")" +
                            std::to_string(tiles_per_program) + R"("}}}
})";
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

    stream_executor::DeviceDescription device_info =
        TestGpuDeviceInfo::RTXA6000DeviceInfo();
    auto* root = module->entry_computation()->root_instruction();
    HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

    ASSERT_OK_AND_ASSIGN(
        std::optional<TritonFusion::LaunchConfig> launch_config,
        TritonFusion::GetLaunchConfig(&analysis));
    ASSERT_NE(launch_config, std::nullopt);
    // The output has ceil(125 / 4) * ceil(127 / 127) = 32 tiles.
    EXPECT_EQ(launch_config->launch_dimensions.num_blocks(), expected_blocks);
    EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(), 128);
  }
}

// A variadic reduce root has one `output_tiles` entry: its outputs have equal
// tiles, so the launch grid is that of one output.
TEST_F(TritonFusionTest, VariadicReduceRootLaunchConfigUsesOneOutput) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
argmax {
  acc_v = f32[] parameter(0)
  acc_i = s32[] parameter(1)
  v = f32[] parameter(2)
  i = s32[] parameter(3)
  ge = pred[] compare(acc_v, v), direction=GE
  best_v = f32[] select(ge, acc_v, v)
  best_i = s32[] select(ge, acc_i, i)
  ROOT result = (f32[], s32[]) tuple(best_v, best_i)
}

triton_computation {
  p = f32[10,24] parameter(0)
  idx = s32[10,24] iota(), iota_dimension=1
  lowest = f32[] constant(-inf)
  zero = s32[] constant(0)
  ROOT reduce = (f32[10], s32[10]) reduce(p, idx, lowest, zero), dimensions={1}, to_apply=argmax
}

ENTRY entry_computation {
  p = f32[10,24] parameter(0)
  ROOT fusion = (f32[10], s32[10]) fusion(p), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4"]}],
                                   "num_warps":"1"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(10 / 4)=*/3);
}

// Each block of a scan fusion processes the whole scan dimension, so its output
// tile sizes cover only the other dimensions.
TEST_F(TritonFusionTest, ScanFusionLaunchConfigExcludesScanDimension) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
add_computation {
  p0 = f32[8,6] parameter(0)
  p1 = f32[8,6] parameter(1)
  add = f32[8,6] add(p0, p1)
  ROOT tuple = (f32[8,6], f32[8,6]) tuple(add, add)
}

triton_computation {
  param_0 = f32[8,1000,6] parameter(0)
  param_1 = f32[8,6] parameter(1)
  scan = (f32[8,1000,6], f32[8,6]) scan(param_0, param_1), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add_computation
  ROOT get-tuple-element = f32[8,1000,6] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  param_0 = f32[8,1000,6] parameter(0)
  param_1 = f32[8,6] parameter(1)
  ROOT fusion = f32[8,1000,6] fusion(param_0, param_1), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["2","4"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(8 / 2) * ceil(6 / 4)=*/8);
}

TEST_F(TritonFusionTest, ScanFusionLaunchConfigExcludesAllScanDimensions) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
add_12x6 {
  p0 = f32[12,6] parameter(0)
  p1 = f32[12,6] parameter(1)
  add = f32[12,6] add(p0, p1)
  ROOT tuple = (f32[12,6], f32[12,6]) tuple(add, add)
}

add_20x6 {
  p0 = f32[20,6] parameter(0)
  p1 = f32[20,6] parameter(1)
  add = f32[20,6] add(p0, p1)
  ROOT tuple = (f32[20,6], f32[20,6]) tuple(add, add)
}

triton_computation {
  param_0 = f32[12,20,6] parameter(0)
  param_1 = f32[20,6] parameter(1)
  param_2 = f32[12,6] parameter(2)
  scan_0 = (f32[12,20,6], f32[20,6]) scan(param_0, param_1), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add_20x6
  scan_1 = (f32[12,20,6], f32[12,6]) scan(param_0, param_2), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add_12x6
  get-tuple-element.0 = f32[12,20,6] get-tuple-element(scan_0), index=0
  get-tuple-element.1 = f32[12,20,6] get-tuple-element(scan_1), index=0
  ROOT add = f32[12,20,6] add(get-tuple-element.0, get-tuple-element.1)
}

ENTRY entry_computation {
  param_0 = f32[12,20,6] parameter(0)
  param_1 = f32[20,6] parameter(1)
  param_2 = f32[12,6] parameter(2)
  ROOT fusion = f32[12,20,6] fusion(param_0, param_1, param_2), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(6 / 4)=*/2);
}

// The roots of a same-shape multi-output fusion share their tiling, including
// the scan dimension.
TEST_F(TritonFusionTest,
       MultiOutputScanFusionLaunchConfigExcludesScanDimension) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
add_computation {
  p0 = f32[6] parameter(0)
  p1 = f32[6] parameter(1)
  add = f32[6] add(p0, p1)
  ROOT tuple = (f32[6], f32[6]) tuple(add, add)
}

triton_computation {
  param_0 = f32[100,6] parameter(0)
  param_1 = f32[6] parameter(1)
  scan = (f32[100,6], f32[6]) scan(param_0, param_1), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add_computation
  get-tuple-element = f32[100,6] get-tuple-element(scan), index=0
  negate = f32[100,6] negate(param_0)
  ROOT tuple = (f32[100,6], f32[100,6]) tuple(get-tuple-element, negate)
}

ENTRY entry_computation {
  param_0 = f32[100,6] parameter(0)
  param_1 = f32[6] parameter(1)
  ROOT fusion = (f32[100,6], f32[100,6]) fusion(param_0, param_1),
    kind=kCustom, calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4"]},
                                                   {"sizes":["4"]}],
                                   "num_warps":"4"}}}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(6 / 4)=*/2);
}

TEST_F(TritonFusionTest,
       TritonFusionWithoutBlockLevelFusionConfig_LaunchConfigIsNullopt) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  MlirContextPool mlir_context_pool([]() { return CreateMlirContext(); });
  ASSERT_OK_AND_ASSIGN(BorrowedMlirContext borrowed_context,
                       mlir_context_pool.GetOrCreate());

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion_emitter = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion_emitter, nullptr);
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  EXPECT_EQ(launch_config, std::nullopt);

  // Ensure that the emitter fails gracefully when the launch config is not set.
  llvm::LLVMContext llvm_ctx;
  llvm::Triple triple(nvptx::TargetTriple());
  std::string data_layout = nvptx::DataLayout();
  EXPECT_THAT(triton_fusion_emitter
                  ->GenerateTritonKernelAndWrapper(
                      *::xla::Cast<HloFusionInstruction>(root), "random_name",
                      device_info, triple, data_layout,
                      std::move(borrowed_context), nullptr)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(
    TritonFusionTest,
    TritonFusionWithBlockLevelFusionConfig_LaunchConfigOverrideWorksCorrectly) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion.1 = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["4","127"]}],
                                   "num_warps":"4"}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();

  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());

  ASSERT_NE(triton_fusion, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::optional<TritonFusion::LaunchConfig> launch_config,
      TritonFusion::GetLaunchConfig(&analysis, se::ThreadDim(32, 2, 1)));
  ASSERT_NE(launch_config, std::nullopt);
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(),
            /*ceil(125 / 4)=*/32);
  EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(),
            /*32 * 2 * 1=*/64);
  EXPECT_THAT(launch_config->launch_dimensions.cluster_dims(),
              Eq(std::nullopt));
}

TEST_F(TritonFusionTest, LaunchConfigScalesBlocksAndSetsClusterDimForMultiCta) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
triton_computation {
  param_0 = bf16[512,64] parameter(0)
  ROOT abs = bf16[512,64] abs(param_0)
}

ENTRY entry_computation {
  param_0 = bf16[512,64] parameter(0)
  ROOT fusion = bf16[512,64] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["256","64"]}],
                                   "num_warps":"4",
                                   "num_ctas":2,
                                   "num_stages":4,
                                   "is_tma_allowed":true}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  // 2 logical cluster tiles * 2 CTAs per cluster = 4 physical CTAs.
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(), 4);
  EXPECT_EQ(launch_config->launch_dimensions.num_threads_per_block(), 128);
  EXPECT_THAT(launch_config->launch_dimensions.cluster_dims(),
              Optional(Eq(se::ClusterDim(2, 1, 1))));
}

TEST_F(TritonFusionTest, CollectiveFusionRejectsMultiCtaClusterLaunch) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
f {
  param_0 = f32[128,128]{1,0} parameter(0)
  ROOT result = f32[256,128]{1,0} all-gather(param_0),
    replica_groups={{0,1}}, dimensions={0}
}

ENTRY entry_computation {
  param_0 = f32[128,128]{1,0} parameter(0)
  ROOT fusion = f32[256,128]{1,0} fusion(param_0), kind=kCustom, calls=f,
    backend_config={"fusion_backend_config":{
      "kind":"__triton_collective",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["16","16"]}],
                                   "num_warps":"4",
                                   "num_ctas":2,
                                   "num_stages":1}}}
})"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion, nullptr);

  se::GpuTargetConfigProto target_config_proto;
  *target_config_proto.mutable_gpu_device_info() = device_info.ToProto();
  ASSERT_OK_AND_ASSIGN(GpuTargetConfig target_config,
                       GpuTargetConfig::FromProto(target_config_proto));
  const GpuTopology gpu_topology(
      /*platform_version=*/"", /*num_partitions=*/1,
      /*num_hosts_per_partition=*/1, /*num_devices_per_host=*/1,
      std::move(target_config));
  KernelReuseCache kernel_cache;
  ThunkEmitterContext thunk_emitter_context(
      module.get(), /*buffer_assignment=*/nullptr,
      /*execution_stream_assignment=*/nullptr, /*platform_name=*/"CUDA",
      gpu_topology, /*mlir_context=*/nullptr,
      llvm::Triple(nvptx::TargetTriple()), nvptx::DataLayout(),
      /*compiler=*/nullptr, xla::cpu::TargetMachineOptions{},
      /*pool=*/nullptr, KernelCacheView(&kernel_cache));

  EXPECT_THAT(
      triton_fusion
          ->Emit(thunk_emitter_context,
                 *::xla::Cast<HloFusionInstruction>(root))
          .Await(),
      absl_testing::StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr("Cluster launch is not supported for collective Triton "
                    "fusions.")));
}

TEST_F(TritonFusionTest, LaunchConfigUsesPaddedTileSizes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    triton_computation {
      param_0 = f32[125,127] parameter(0)
      ROOT abs = f32[125,127] abs(param_0)
    }

    ENTRY entry_computation {
      param_0 = f32[125,127] parameter(0)
      ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
        calls=triton_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__triton",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["5","127"]}],
                                       "num_warps":"4",
                                       "num_ctas":"1",
                                       "num_stages":"1"}}}
    })"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  // Tile sizes [5, 127] pad to [8, 128]: ceil(125 / 8) * ceil(127 / 128) = 16
  // (whereas unpadded ceil(125 / 5) would be 25).
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(), 16);
  EXPECT_THAT(launch_config->block_level_parameters.output_tile_sizes,
              ElementsAre(ElementsAre(5, 127)));
}

TEST_F(TritonFusionTest, LaunchConfigCombinesPaddingTilesPerPidAndMultiCta) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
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
                                       "num_ctas":"2",
                                       "num_stages":"1",
                                       "num_tiles_per_pid":"3"}}}
    })"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  // Tile size 3 pads to 4: ceil(100 / 4) = 25 tiles, ceil(25 / 3) = 9 PIDs,
  // 9 * 2 CTAs per cluster = 18 physical blocks.
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(), 18);
  EXPECT_EQ(launch_config->launch_dimensions.cluster_dims(),
            se::ClusterDim(2, 1, 1));
}

TEST_F(TritonFusionTest,
       LaunchConfigForVariadicCollectiveWithDifferingTileCounts) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    f {
      param_0 = f32[4,4096] parameter(0)
      param_1 = pred[2] parameter(1)
      ag = (f32[8,4096], pred[4]) all-gather(param_0, param_1),
        dimensions={0}, replica_groups={{0,1}}
      gte0 = f32[8,4096] get-tuple-element(ag), index=0
      gte1 = pred[4] get-tuple-element(ag), index=1
      ROOT tuple = (f32[8,4096], pred[4]) tuple(gte0, gte1)
    }

    ENTRY entry_computation {
      param_0 = f32[4,4096] parameter(0)
      param_1 = pred[2] parameter(1)
      ROOT fusion = (f32[8,4096], pred[4]) fusion(param_0, param_1),
        kind=kCustom, calls=f,
        backend_config={"fusion_backend_config":{
          "kind":"__triton_collective",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["1","2048"]},
                                                       {"sizes":["1"]}],
                                       "num_warps":"4",
                                       "num_ctas":"1",
                                       "num_stages":"1",
                                       "num_tiles_per_pid":"3"}}}
    })"));

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> launch_config,
                       TritonFusion::GetLaunchConfig(&analysis));
  ASSERT_NE(launch_config, std::nullopt);
  // Output 0 has 8 tiles per peer (16 total), output 1 has 2 per peer (4
  // total). The schedule produces 2 * max(8, 2) = 16 tiles -> ceil(16 / 3) = 6.
  EXPECT_EQ(launch_config->launch_dimensions.num_blocks(), 6);
}

TEST_F(TritonFusionTest,
       LaunchConfigReturnsErrorForUnsupportedHeterogeneousMultiRoot) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    triton_computation {
      p0 = f32[16,16] parameter(0)
      p1 = f32[32,32] parameter(1)
      a0 = f32[16,16] abs(p0)
      a1 = f32[32,32] abs(p1)
      ROOT tuple = (f32[16,16], f32[32,32]) tuple(a0, a1)
    }

    ENTRY entry_computation {
      p0 = f32[16,16] parameter(0)
      p1 = f32[32,32] parameter(1)
      ROOT fusion = (f32[16,16], f32[32,32]) fusion(p0, p1), kind=kCustom,
        calls=triton_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__triton",
          "block_level_fusion_config":{"output_tiles":[{"sizes":["16","16"]},
                                                       {"sizes":["16","16"]}],
                                       "num_warps":"4",
                                       "num_ctas":"1",
                                       "num_stages":"1"}}}
    })"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  auto* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  EXPECT_THAT(TritonFusion::GetLaunchConfig(&analysis),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     HasSubstr("multiple roots")));
}

TEST_F(TritonFusionTest, LaunchConfigWithTilingConfigMatchesLegacy) {
  constexpr absl::string_view kHloTemplate = R"hlo(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        $0,
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})hlo";

  for (const auto& [tiles_per_pid, expected_blocks] :
       {std::pair{1, 32}, std::pair{4, 8}, std::pair{-1, 32}}) {
    SCOPED_TRACE(tiles_per_pid);
    const std::string legacy_config =
        absl::Substitute(R"("output_tiles":[{"sizes":["4","127"]}],)"
                         R"("num_tiles_per_pid":"$0")",
                         tiles_per_pid);
    const std::string tiling_config = absl::Substitute(
        R"("tiling":{)"
        R"("anchors":[{"instruction":"root","output":["4","127"]}],)"
        R"("num_tiles_per_pid":"$0"})",
        tiles_per_pid);

    ASSERT_OK_AND_ASSIGN(auto legacy_module,
                         ParseAndReturnVerifiedModule(
                             absl::Substitute(kHloTemplate, legacy_config)));
    legacy_module->mutable_config()
        .mutable_debug_options()
        .clear_xla_experimental_tiling_options();
    ASSERT_OK_AND_ASSIGN(auto tiling_module,
                         ParseAndReturnVerifiedModule(
                             absl::Substitute(kHloTemplate, tiling_config)));
    tiling_module->mutable_config()
        .mutable_debug_options()
        .add_xla_experimental_tiling_options(
            DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

    stream_executor::DeviceDescription device_info =
        TestGpuDeviceInfo::RTXA6000DeviceInfo();
    HloFusionAnalysis legacy_analysis = HloFusionAnalysis::Create(
        *legacy_module->entry_computation()->root_instruction(), device_info);
    HloFusionAnalysis tiling_analysis = HloFusionAnalysis::Create(
        *tiling_module->entry_computation()->root_instruction(), device_info);

    ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> legacy_cfg,
                         TritonFusion::GetLaunchConfig(&legacy_analysis));
    ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> tiling_cfg,
                         TritonFusion::GetLaunchConfig(&tiling_analysis));
    ASSERT_NE(legacy_cfg, std::nullopt);
    ASSERT_NE(tiling_cfg, std::nullopt);
    EXPECT_EQ(tiling_cfg->launch_dimensions.num_blocks(), expected_blocks);
    EXPECT_EQ(tiling_cfg->launch_dimensions.block_counts(),
              legacy_cfg->launch_dimensions.block_counts());
    EXPECT_EQ(tiling_cfg->launch_dimensions.thread_counts_per_block(),
              legacy_cfg->launch_dimensions.thread_counts_per_block());
    EXPECT_EQ(tiling_cfg->launch_dimensions.cluster_dims(),
              legacy_cfg->launch_dimensions.cluster_dims());
  }
}

TEST_F(TritonFusionTest, RejectsMixedLegacyAndTilingConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "output_tiles":[{"sizes":["4","127"]}],
        "tiling":{"anchors":[{"instruction":"root","output":["4","127"]}]},
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  EXPECT_THAT(TritonFusion::GetLaunchConfig(&analysis),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("Cannot combine tiling")));

  std::unique_ptr<FusionInterface> emitter =
      GetFusionEmitter(PreBufferAssignmentFusionInfo{analysis});
  auto* triton_fusion = dynamic_cast<TritonFusion*>(emitter.get());
  ASSERT_NE(triton_fusion, nullptr);
  MlirContextPool mlir_context_pool([]() { return CreateMlirContext(); });
  ASSERT_OK_AND_ASSIGN(BorrowedMlirContext borrowed_context,
                       mlir_context_pool.GetOrCreate());
  EXPECT_THAT(triton_fusion
                  ->GenerateTritonKernelAndWrapper(
                      *::xla::Cast<HloFusionInstruction>(root), "test_fn",
                      device_info, llvm::Triple(nvptx::TargetTriple()),
                      nvptx::DataLayout(), std::move(borrowed_context),
                      /*compiler=*/nullptr)
                  .Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("Cannot combine tiling")));
}

TEST_F(TritonFusionTest, RejectsTilingConfigWhenNewConfigFlagDisabled) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
triton_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT abs = f32[125,127] abs(param_0)
}

ENTRY entry_computation {
  param_0 = f32[125,127] parameter(0)
  ROOT fusion = f32[125,127] fusion(param_0), kind=kCustom,
    calls=triton_computation,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        "tiling":{"anchors":[{"instruction":"root","output":["4","127"]}]},
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})hlo"));

  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*root, device_info);

  EXPECT_THAT(TritonFusion::GetLaunchConfig(&analysis),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("xla_experimental_tiling_options=new_config")));
}

TEST_F(TritonFusionTest, ProducerConsumerLaunchConfigRejectsTilingConfigOnly) {
  constexpr absl::string_view kHloTemplate = R"hlo(
producer_comp {
  p0 = f32[128] parameter(0)
  ROOT add = f32[128] add(p0, p0)
}

consumer_comp {
  p0 = f32[128] parameter(0)
  ROOT abs = f32[128] abs(p0)
}

ENTRY entry_computation {
  p0 = f32[128] parameter(0)
  producer = f32[128] fusion(p0), kind=kCustom, calls=producer_comp
  ROOT consumer = f32[128] fusion(producer), kind=kCustom, calls=consumer_comp,
    backend_config={"fusion_backend_config":{
      "kind":"__triton",
      "block_level_fusion_config":{
        $0,
        "num_warps":"4",
        "num_ctas":"1",
        "num_stages":"1"}}}
})hlo";

  ASSERT_OK_AND_ASSIGN(
      auto tiling_module,
      ParseAndReturnVerifiedModule(absl::Substitute(
          kHloTemplate, R"("tiling":{"anchors":[)"
                        R"({"instruction":"root","output":["32"]}]})")));
  tiling_module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  const HloInstruction* tiling_consumer =
      tiling_module->entry_computation()->root_instruction();
  HloFusionAnalysis tiling_analysis = HloFusionAnalysis::Create(
      *tiling_consumer->operand(0), *tiling_consumer, device_info);
  EXPECT_THAT(TritonFusion::GetLaunchConfig(&tiling_analysis),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     HasSubstr("single fusion computations")));

  ASSERT_OK_AND_ASSIGN(
      auto legacy_module,
      ParseAndReturnVerifiedModule(absl::Substitute(
          kHloTemplate, R"("output_tiles":[{"sizes":["32"]}])")));
  const HloInstruction* legacy_consumer =
      legacy_module->entry_computation()->root_instruction();
  HloFusionAnalysis legacy_analysis = HloFusionAnalysis::Create(
      *legacy_consumer->operand(0), *legacy_consumer, device_info);
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> legacy_cfg,
                       TritonFusion::GetLaunchConfig(&legacy_analysis));
  ASSERT_NE(legacy_cfg, std::nullopt);
  EXPECT_EQ(legacy_cfg->launch_dimensions.num_blocks(), 4);
}

TEST_F(TritonFusionTest, GetLaunchConfigSupportsScanTilingConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
add {
  a = f32[64] parameter(0)
  b = f32[64] parameter(1)
  s = f32[64] add(a, b)
  ROOT t = (f32[64], f32[64]) tuple(s, s)
}
scan_legacy {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}
scan_tiling {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}
ENTRY main {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  legacy = f32[64,1024] fusion(p0, init), kind=kCustom, calls=scan_legacy,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "output_tiles":[{"sizes":["4"]}],"sequential_tile_sizes":["128"],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  tiling = f32[64,1024] fusion(p0, init), kind=kCustom, calls=scan_tiling,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "tiling":{"anchors":[{"instruction":"root","output":["4","128"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  ROOT out = (f32[64,1024], f32[64,1024]) tuple(legacy, tiling)
})hlo"));
  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  const HloInstruction* out = module->entry_computation()->root_instruction();
  HloFusionAnalysis legacy_analysis =
      HloFusionAnalysis::Create(*out->operand(0), device_info);
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> legacy_off,
                       TritonFusion::GetLaunchConfig(&legacy_analysis));

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> legacy_on,
                       TritonFusion::GetLaunchConfig(&legacy_analysis));
  HloFusionAnalysis tiling_analysis =
      HloFusionAnalysis::Create(*out->operand(1), device_info);
  ASSERT_OK_AND_ASSIGN(std::optional<TritonFusion::LaunchConfig> tiling_on,
                       TritonFusion::GetLaunchConfig(&tiling_analysis));
  ASSERT_NE(legacy_off, std::nullopt);
  ASSERT_NE(legacy_on, std::nullopt);
  ASSERT_NE(tiling_on, std::nullopt);
  EXPECT_EQ(legacy_off->launch_dimensions.num_blocks(), 16);
  EXPECT_EQ(legacy_on->launch_dimensions, legacy_off->launch_dimensions);
  EXPECT_EQ(tiling_on->launch_dimensions, legacy_off->launch_dimensions);
  EXPECT_THAT(legacy_on->block_level_parameters.sequential_tile_sizes,
              ElementsAre(128));
  ASSERT_TRUE(tiling_on->block_level_parameters.tiling.has_value());
  ASSERT_EQ(tiling_on->block_level_parameters.tiling->anchors_size(), 1);
  EXPECT_THAT(tiling_on->block_level_parameters.tiling->anchors(0).output(),
              ElementsAre(4, 128));
}

TEST_F(TritonFusionTest, GetLaunchConfigRejectsInvalidDotTilingConfig) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
dot_invalid {
  p0 = f32[64,64] parameter(0)
  p1 = f32[64,64] parameter(1)
  ROOT dot = f32[64,64] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={"sizes":["16"]}
}
ENTRY main {
  d0 = f32[64,64] parameter(0)
  d1 = f32[64,64] parameter(1)
  ROOT invalid = f32[64,64] fusion(d0, d1), kind=kCustom, calls=dot_invalid,
    backend_config={"fusion_backend_config":{"kind":"__triton_nested_gemm_fusion","block_level_fusion_config":{
      "tiling":{"anchors":[{"instruction":"root","output":["16","16"],"extra":["16"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
})hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  stream_executor::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
  const HloInstruction* invalid =
      module->entry_computation()->root_instruction();
  HloFusionAnalysis invalid_analysis =
      HloFusionAnalysis::Create(*invalid, device_info);
  EXPECT_THAT(TritonFusion::GetLaunchConfig(&invalid_analysis),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("backend config")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
