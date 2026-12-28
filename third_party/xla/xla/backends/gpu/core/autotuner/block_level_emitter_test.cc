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

#include "xla/backends/gpu/core/autotuner/block_level_emitter.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/triton/triton_version.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/nvptx_compiler.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::IsEmpty;
using ::testing::Lt;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Pointee;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::xla::xtile::BlockLevelFusionConfig;

// Checks if any config has is_tma_allowed set to true.
bool AnyTmaAllowed(const std::vector<std::unique_ptr<BackendConfig>>& configs) {
  return std::any_of(configs.begin(), configs.end(), [](const auto& config) {
    if (!config->has_block_level()) {
      return false;
    }
    return config->block_level().is_tma_allowed();
  });
}

// Returns the first device executor of the default platform.
se::StreamExecutor* GetDefaultStreamExecutor() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      (*platform)->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

// Test fixture for the TritonBlockLevelFusionEmitterBackend.
//
// Inherits from HloHardwareIndependentTestBase to use XLA utilities like
// module parsing and verification. Sets up the backend with a mock compiler
// and default platform executor.
class TritonBlockLevelFusionEmitterBackendTest
    : public HloHardwareIndependentTestBase {
 protected:
  TritonBlockLevelFusionEmitterBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        stream_executor_(GetDefaultStreamExecutor()),
        target_config_(stream_executor_),
        backend_(&debug_options_, &compiler_,
                 compiler_.ShapeSizeBytesFunction(), &target_config_) {}

  DebugOptions debug_options_;
  NVPTXCompiler compiler_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  BlockLevelEmitterBackend backend_;
};

// Verifies that GetDefaultConfig correctly parses and returns the
// BlockLevelFusionConfig embedded in the backend_config of a fusion
// instruction.
TEST_F(TritonBlockLevelFusionEmitterBackendTest, GetDefaultConfig_FromHlo) {
  // Parse an HLO module containing a kCustom Triton fusion with a backend
  // config that includes block-level tiling parameters.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,64]{1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,16]{1,0} transpose(%param_0), dimensions={1,0}
}

ENTRY %main {
  %p0 = f32[16,64]{1,0} parameter(0), metadata={op_name="a"}
  ROOT %wrapped_transpose = f32[64,16]{1,0} fusion(%p0), kind=kCustom,
  calls=%wrapped_transpose_computation,
  metadata={op_name="a"},
  backend_config={
  "fusion_backend_config": {
    "kind": "__triton",
    "block_level_fusion_config": {
      "output_tiles": [
        {"sizes": ["4","16"]}
      ],
      "num_warps": "2",
      "num_ctas": 1,
      "num_stages": 1
    }
  }}
}
)"));

  // Call GetDefaultConfig on the root instruction (the fusion op).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(
                           *(module->entry_computation()->root_instruction())));
  // Verify that the returned config is indeed a BlockLevelFusionConfig.
  ASSERT_TRUE(config->has_block_level());
  BlockLevelFusionConfig block_level_fusion_config = config->block_level();
  // Check that the config matches the proto embedded in the instruction.
  EXPECT_THAT(block_level_fusion_config, EqualsProto(R"pb(
                output_tiles { sizes: 4 sizes: 16 }
                num_warps: 2
                num_ctas: 1
                num_stages: 1
              )pb"));
}

// Tests that GetDefaultConfig falls back to generating a default
// BlockLevelFusionConfig when the backend config does not specify
// a block_level_fusion_config.
//
// We do not test the exact contents of the config here as this is a call to the
// cost model, which has its own tests.
TEST_F(TritonBlockLevelFusionEmitterBackendTest, GetDefaultConfig_Fallback) {
  // Parse an HLO module with a fusion instruction lacking any backend config.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,1,64]{2,1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,1,16]{2,1,0} transpose(%param_0), dimensions={2,1,0}
}

ENTRY %main {
  %p0 = f32[16,1,64]{2,1,0} parameter(0), metadata={op_name="a"}
  ROOT %wrapped_transpose = f32[64,1,16]{2,1,0} fusion(%p0), kind=kInput,
  calls=%wrapped_transpose_computation
}
)"));

  // Call GetDefaultConfig on the root instruction (the fusion op).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(
                           *(module->entry_computation()->root_instruction())));
  // Verify that the returned config is indeed a BlockLevelFusionConfig.
  ASSERT_TRUE(config->has_block_level());
  BlockLevelFusionConfig block_level_fusion_config = config->block_level();
  // Verify the config is reasonable.
  EXPECT_GE(block_level_fusion_config.output_tiles_size(), 1);
  EXPECT_GE(block_level_fusion_config.num_warps(), 1);
  EXPECT_GE(block_level_fusion_config.num_ctas(), 1);
  EXPECT_GE(block_level_fusion_config.num_stages(), 1);
}

// Tests that `ApplyConfig` correctly attaches a generated default
// BlockLevelFusionConfig to a fusion instruction.
TEST_F(TritonBlockLevelFusionEmitterBackendTest, ApplyConfig) {
  // Build and verify a simple HLO module containing a 2D transpose fusion.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,64]{1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,16]{1,0} transpose(%param_0), dimensions={1,0}
}

ENTRY %main {
  %p0 = f32[16,64]{1,0} parameter(0), metadata={op_name="a"}
  ROOT %wrapped_transpose = f32[64,16]{1,0} fusion(%p0), kind=kInput,
  calls=%wrapped_transpose_computation
}
)"));

  HloInstruction* instr = module->entry_computation()->root_instruction();
  // Ask the backend to generate a default block-level fusion configuration
  // for this fusion operation.
  // Call GetDefaultConfig on the root instruction (the fusion op).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(
                           *(module->entry_computation()->root_instruction())));
  // Verify that the returned config is indeed a BlockLevelFusionConfig.
  ASSERT_TRUE(config->has_block_level());
  BlockLevelFusionConfig block_level_fusion_config = config->block_level();

  // Apply the generated config to the fusion instruction.
  EXPECT_THAT(backend_.ApplyConfig(*instr, *config), absl_testing::IsOk());
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_backend_config,
                       instr->backend_config<GpuBackendConfig>());
  // Ensure that the backend config on the instruction matches what was applied.
  EXPECT_THAT(
      gpu_backend_config.fusion_backend_config().block_level_fusion_config(),
      EqualsProto(block_level_fusion_config));
  EXPECT_EQ(gpu_backend_config.fusion_backend_config().kind(),
            kTritonFusionKind);
  EXPECT_EQ(instr->fusion_kind(), HloInstruction::FusionKind::kCustom);
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest, Compile) {
  // Parse an HLO module containing a kCustom Triton fusion with a backend
  // config that includes block-level tiling parameters.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,64]{1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,16]{1,0} transpose(%param_0), dimensions={1,0}
}

ENTRY %main {
  %p0 = f32[16,64]{1,0} parameter(0), metadata={op_name="a"}
  ROOT %wrapped_transpose = f32[64,16]{1,0} fusion(%p0), kind=kCustom,
  calls=%wrapped_transpose_computation,
  metadata={op_name="a"},
  backend_config={
  "fusion_backend_config": {
    "kind": "__triton",
    "block_level_fusion_config": {
      "output_tiles": [
        {"sizes": ["4","16"]}
      ],
      "num_warps": "2",
      "num_ctas": 1,
      "num_stages": 1
    }
  }}
}
)"));
  // Call GetDefaultConfig on the root instruction (the fusion op).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(
                           *(module->entry_computation()->root_instruction())));
  // Attempt to compile the root instruction using the retrieved backend config.
  absl::StatusOr<std::unique_ptr<Executable>> executable = backend_.Compile(
      *(module->entry_computation()->root_instruction()), *config);
  // Verify that compilation succeeded and returned a valid executable.
  EXPECT_THAT(executable, absl_testing::IsOk());
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       CompileThroughCostModelConfig) {
  // Parse an HLO module without any assigned backend config.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,64]{1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,16]{1,0} transpose(%param_0), dimensions={1,0}
}

ENTRY %main {
  %p0 = f32[16,64]{1,0} parameter(0)
  ROOT %wrapped_transpose = f32[64,16]{1,0} fusion(%p0), kind=kCustom,
  calls=%wrapped_transpose_computation
}
)"));
  // Call GetDefaultConfig on the root instruction (the fusion op).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(
                           *(module->entry_computation()->root_instruction())));
  // Attempt to compile the root instruction using the retrieved backend config.
  absl::StatusOr<std::unique_ptr<Executable>> executable = backend_.Compile(
      *(module->entry_computation()->root_instruction()), *config);
  // Verify that compilation succeeded and returned a valid executable.
  EXPECT_THAT(executable, absl_testing::IsOk());
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       GeneratesSameConfigsWithParallelTilingSearch) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_transpose_computation {
  %param_0 = f32[16,1,64]{2,1,0} parameter(0)
  ROOT %transpose.3.1 = f32[64,1,16]{2,1,0} transpose(%param_0), dimensions={2,1,0}
}

ENTRY %main {
  %p0 = f32[16,1,64]{2,1,0} parameter(0)
  ROOT %wrapped_transpose = f32[64,1,16]{2,1,0} fusion(%p0), kind=kInput,
  calls=%wrapped_transpose_computation
}
)"));
  const HloInstruction& instr =
      *module->entry_computation()->root_instruction();

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test_pool", 4);
  // Same contexts as GpuCompiler pools. They are single-threaded, so the cost
  // model must give each candidate its own context.
  MlirContextPool mlir_context_pool(CreateMlirContext, /*preallocate=*/4);
  BlockLevelEmitterBackend parallel_backend(
      &debug_options_, &compiler_, compiler_.ShapeSizeBytesFunction(),
      &target_config_, &thread_pool, &mlir_context_pool);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> parallel_config,
                       parallel_backend.GetDefaultConfig(instr));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> sequential_config,
                       backend_.GetDefaultConfig(instr));
  EXPECT_THAT(*parallel_config, EqualsProto(*sequential_config));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> parallel_configs,
      parallel_backend.GetSupportedConfigs(instr));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> sequential_configs,
      backend_.GetSupportedConfigs(instr));
  ASSERT_FALSE(parallel_configs.empty());
  ASSERT_EQ(parallel_configs.size(), sequential_configs.size());
  for (int i = 0; i < parallel_configs.size(); ++i) {
    EXPECT_THAT(*parallel_configs[i], EqualsProto(*sequential_configs[i]));
  }
}

// A Triton softmax fusion with a block-level config.
constexpr absl::string_view kTritonSoftmaxWithConfigHlo = R"(
HloModule m
max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT m = f32[] maximum(a, b)
}
triton_softmax {
  p = f32[128,256] parameter(0)
  c = f32[] constant(-inf)
  r = f32[128] reduce(p, c), dimensions={1}, to_apply=max
  b = f32[128,256] broadcast(r), dimensions={0}
  ROOT s = f32[128,256] subtract(p, b)
}
ENTRY main {
  p = f32[128,256] parameter(0)
  ROOT fusion = f32[128,256] fusion(p), kind=kCustom, calls=triton_softmax,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["1","256"]}]}}}
})";

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       GetSupportedConfigsWithTopK1ReturnsOnlyPreExistingConfig) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kTritonSoftmaxWithConfigHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto pre_existing, backend_.GetDefaultConfig(fusion));
  ASSERT_OK_AND_ASSIGN(auto configs, backend_.GetSupportedConfigs(fusion));
  EXPECT_THAT(configs, ElementsAre(Pointee(EqualsProto(*pre_existing))));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       GetSupportedConfigsWithTopKAboveOneReturnsCostModelTopK) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_fusion_autotune_top_k_configs(4);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kTritonSoftmaxWithConfigHlo, config));
  ASSERT_OK_AND_ASSIGN(auto configs,
                       backend_.GetSupportedConfigs(
                           *module->entry_computation()->root_instruction()));
  EXPECT_EQ(configs.size(), 4);
  EXPECT_FALSE(AnyTmaAllowed(configs));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       IsSupportedHonorsSameShapeMultiOutputFusionFlag) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
f {
  p0 = f32[16,16]{1,0} parameter(0)
  p1 = f32[16,16]{1,0} parameter(1)
  add = f32[16,16]{1,0} add(p0, p1)
  sub = f32[16,16]{1,0} subtract(p0, p1)
  ROOT t = (f32[16,16]{1,0}, f32[16,16]{1,0}) tuple(add, sub)
}

ENTRY main {
  p0 = f32[16,16]{1,0} parameter(0)
  p1 = f32[16,16]{1,0} parameter(1)
  ROOT fusion = (f32[16,16]{1,0}, f32[16,16]{1,0}) fusion(p0, p1),
    kind=kLoop, calls=f
})"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(false);
  EXPECT_FALSE(backend_.IsSupported(fusion));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  EXPECT_TRUE(backend_.IsSupported(fusion));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest, Version) {
  DebugOptions disabled_options = debug_options_;
  disabled_options
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(false);
  BlockLevelEmitterBackend disabled_backend(&disabled_options, &compiler_,
                                            compiler_.ShapeSizeBytesFunction(),
                                            &target_config_);

  DebugOptions enabled_options = debug_options_;
  enabled_options
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  BlockLevelEmitterBackend enabled_backend(&enabled_options, &compiler_,
                                           compiler_.ShapeSizeBytesFunction(),
                                           &target_config_);

  EXPECT_NE(disabled_backend.version(), "");
  EXPECT_NE(enabled_backend.version(), "");
  EXPECT_NE(disabled_backend.version(), enabled_backend.version());
  EXPECT_NE(disabled_backend.version(), GetTritonVersion());
  EXPECT_NE(enabled_backend.version(), GetTritonVersion());
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest, IsSupportedConcatenate) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_concat_computation {
  %p0 = f32[16,24]{1,0} parameter(0)
  %p1 = f32[16,40]{1,0} parameter(1)
  ROOT %concat = f32[16,64]{1,0} concatenate(%p0, %p1), dimensions={1}
}

ENTRY %main {
  %p0 = f32[16,24]{1,0} parameter(0)
  %p1 = f32[16,40]{1,0} parameter(1)
  ROOT %wrapped_concat = f32[16,64]{1,0} fusion(%p0, %p1), kind=kInput,
  calls=%wrapped_concat_computation
}
)"));
  const HloInstruction* instr = module->entry_computation()->root_instruction();
  EXPECT_TRUE(backend_.IsSupported(*instr));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       GetSupportedConfigsKeepsTilesWithinConcatenateOperands) {
  // The operands have odd sizes (7 and 9) along the concatenate dimension (1),
  // so only a tile size of 1 along it keeps every tile inside one operand.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_concat_computation {
  %p0 = f32[16,7]{1,0} parameter(0)
  %p1 = f32[16,9]{1,0} parameter(1)
  ROOT %concat = f32[16,16]{1,0} concatenate(%p0, %p1), dimensions={1}
}

ENTRY %main {
  %p0 = f32[16,7]{1,0} parameter(0)
  %p1 = f32[16,9]{1,0} parameter(1)
  ROOT %wrapped_concat = f32[16,16]{1,0} fusion(%p0, %p1), kind=kInput,
  calls=%wrapped_concat_computation
}
)"));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *module->entry_computation()->root_instruction()));
  ASSERT_FALSE(configs.empty());
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    EXPECT_EQ(config->block_level().output_tiles(0).sizes(1), 1);
  }
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       IsSupportedElementwiseRejectedWithoutAllFusionsWithTriton) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%wrapped_add_computation {
  %p0 = f32[16,64]{1,0} parameter(0)
  %p1 = f32[16,64]{1,0} parameter(1)
  ROOT %add = f32[16,64]{1,0} add(%p0, %p1)
}

ENTRY %main {
  %p0 = f32[16,64]{1,0} parameter(0)
  %p1 = f32[16,64]{1,0} parameter(1)
  ROOT %wrapped_add = f32[16,64]{1,0} fusion(%p0, %p1), kind=kLoop,
  calls=%wrapped_add_computation
}
)"));
  const HloInstruction* instr = module->entry_computation()->root_instruction();
  EXPECT_FALSE(backend_.IsSupported(*instr));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest, IsSupportedRaggedDotRejected) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
%ragged_dot_computation {
  %p0 = bf16[128,32]{1,0} parameter(0)
  %p1 = bf16[4,32,16]{2,1,0} parameter(1)
  %p2 = s32[4]{0} parameter(2)
  ROOT %rd = bf16[128,16]{1,0} ragged-dot(%p0, %p1, %p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}

ENTRY %main {
  %p0 = bf16[128,32]{1,0} parameter(0)
  %p1 = bf16[4,32,16]{2,1,0} parameter(1)
  %p2 = s32[4]{0} parameter(2)
  ROOT %fusion = bf16[128,16]{1,0} fusion(%p0, %p1, %p2), kind=kCustom,
    calls=%ragged_dot_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["32","16"]}],
      "num_warps":"4","num_ctas":1,"num_stages":1}}}
}
)"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  EXPECT_FALSE(backend_.IsSupported(fusion));

  // Ragged-dot fusions are tuned by TritonBackend, so this backend must not
  // claim them either when every fusion may go through Triton.
  DebugOptions all_fusions_options = debug_options_;
  all_fusions_options.set_xla_gpu_experimental_all_fusions_with_triton(true);
  BlockLevelEmitterBackend all_fusions_backend(
      &all_fusions_options, &compiler_, compiler_.ShapeSizeBytesFunction(),
      &target_config_);
  EXPECT_FALSE(all_fusions_backend.IsSupported(fusion));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       IsSupportedReductionWithShiftOps) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add_u32 {
  lhs = u32[] parameter(0)
  rhs = u32[] parameter(1)
  ROOT add = u32[] add(lhs, rhs)
}

%reduce_shift_computation {
  %p0 = u32[64,256]{1,0} parameter(0)
  %p1 = u32[64,256]{1,0} parameter(1)
  %shifted = u32[64,256]{1,0} shift-right-logical(%p0, %p1)
  %zero = u32[] constant(0)
  ROOT %reduce = u32[64]{0} reduce(%shifted, %zero), dimensions={1}, to_apply=add_u32
}

ENTRY %main {
  %p0 = u32[64,256]{1,0} parameter(0)
  %p1 = u32[64,256]{1,0} parameter(1)
  ROOT %fusion = u32[64]{0} fusion(%p0, %p1), kind=kInput,
    calls=%reduce_shift_computation
}
)"));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  EXPECT_TRUE(backend_.IsSupported(fusion));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> config,
                       backend_.GetDefaultConfig(fusion));
  EXPECT_TRUE(config->has_block_level());
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       EstimateConfigsReturnsRunTimeForSupportedConfigs) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_fusion_autotune_top_k_configs(4);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kTritonSoftmaxWithConfigHlo, config));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> supported,
                       backend_.GetSupportedConfigs(fusion));
  ASSERT_THAT(supported, Not(IsEmpty()));

  std::vector<const BackendConfig*> config_ptrs;
  config_ptrs.reserve(supported.size());
  for (const std::unique_ptr<BackendConfig>& cfg : supported) {
    config_ptrs.push_back(cfg.get());
  }

  ASSERT_OK_AND_ASSIGN(std::vector<std::optional<absl::Duration>> estimates,
                       backend_.EstimateConfigs(fusion, config_ptrs));
  ASSERT_EQ(estimates.size(), supported.size());
  for (const std::optional<absl::Duration>& estimate : estimates) {
    EXPECT_THAT(estimate, Optional(AllOf(Gt(absl::ZeroDuration()),
                                         Lt(absl::InfiniteDuration()))));
  }
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       EstimateConfigsReturnsNulloptForInvalidTilingsAndErrorsOtherwise) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_fusion_autotune_top_k_configs(2);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kTritonSoftmaxWithConfigHlo, config));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> supported,
                       backend_.GetSupportedConfigs(fusion));
  ASSERT_THAT(supported, Not(IsEmpty()));

  BackendConfig missing_warps = *supported[0];
  missing_warps.mutable_block_level()->set_num_warps(0);

  BackendConfig empty_tiles = *supported[0];
  empty_tiles.mutable_block_level()->clear_output_tiles();

  BackendConfig wrong_rank = *supported[0];
  wrong_rank.mutable_block_level()->mutable_output_tiles(0)->add_sizes(16);

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::optional<absl::Duration>> estimates,
      backend_.EstimateConfigs(fusion, {supported[0].get(), &missing_warps,
                                        &empty_tiles, &wrong_rank}));
  EXPECT_THAT(estimates, ElementsAre(Optional(Gt(absl::ZeroDuration())),
                                     std::nullopt, std::nullopt, std::nullopt));

  BackendConfig empty_config;
  EXPECT_THAT(
      backend_.EstimateConfigs(fusion, {supported[0].get(), &empty_config}),
      StatusIs(absl::StatusCode::kInvalidArgument));

  const HloInstruction* unsupported_instr =
      fusion.called_computations()[0]->root_instruction();
  EXPECT_THAT(backend_.EstimateConfigs(*unsupported_instr,
                                       {supported[0].get(), &empty_config}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TritonBlockLevelFusionEmitterBackendTest,
       EstimateConfigsSupportsTilingConfig) {
  HloModuleConfig config = GetModuleConfigForTest();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kTritonSoftmaxWithConfigHlo, config));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  const BackendConfig legacy_config = ParseTextProtoOrDie(R"pb(
    block_level {
      output_tiles { sizes: 1 sizes: 256 }
      num_warps: 4
      num_ctas: 1
      num_stages: 1
    }
  )pb");
  const BackendConfig tiling_config = ParseTextProtoOrDie(R"pb(
    block_level {
      tiling { anchors { instruction: "root" output: 1 output: 256 } }
      num_warps: 4
      num_ctas: 1
      num_stages: 1
    }
  )pb");
  BackendConfig mixed_config = tiling_config;
  *mixed_config.mutable_block_level()->add_output_tiles() =
      legacy_config.block_level().output_tiles(0);

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::optional<absl::Duration>> flag_off_estimates,
      backend_.EstimateConfigs(fusion, {&legacy_config, &tiling_config}));
  ASSERT_EQ(flag_off_estimates.size(), 2);
  EXPECT_THAT(
      flag_off_estimates[0],
      Optional(AllOf(Gt(absl::ZeroDuration()), Lt(absl::InfiniteDuration()))));
  EXPECT_EQ(flag_off_estimates[1], std::nullopt);

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::optional<absl::Duration>> estimates,
      backend_.EstimateConfigs(
          fusion, {&legacy_config, &tiling_config, &mixed_config}));
  ASSERT_EQ(estimates.size(), 3);
  EXPECT_THAT(estimates[0], Optional(AllOf(Gt(absl::ZeroDuration()),
                                           Lt(absl::InfiniteDuration()))));
  EXPECT_EQ(estimates[0], flag_off_estimates[0]);
  EXPECT_EQ(estimates[1], estimates[0]);
  EXPECT_EQ(estimates[2], std::nullopt);
}

}  // namespace gpu
}  // namespace xla
