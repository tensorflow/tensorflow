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

#include "xla/backends/gpu/core/autotuner/triton.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "google/protobuf/text_format.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using TritonBackendConfig = AutotuneResult::TritonGemmKey;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Gt;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;

// Returns the default platform.
se::Platform* GetDefaultPlatform() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  return *platform;
}

// Returns the compiler registered for `platform`.
std::unique_ptr<Compiler> GetCompilerForPlatform(se::Platform* platform) {
  absl::StatusOr<std::unique_ptr<Compiler>> compiler =
      Compiler::GetForPlatform(platform->id());
  CHECK_OK(compiler.status());
  return *std::move(compiler);
}

// Returns the first device executor of `platform`.
se::StreamExecutor* GetStreamExecutor(se::Platform* platform) {
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      platform->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

const char kHlo[] = R"(
  HloModule module

  computation {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    convert0 = f32[1024,1024]{1,0} convert(p0)
    p1 = bf16[1024,1024]{1,0} parameter(1)
    convert1 = f32[1024,1024]{1,0} convert(p1)
    ROOT dot = f32[1024,1024]{1,0} dot(convert0, convert1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY main {
    p0 = bf16[1024,1024]{1,0} parameter(0)
    p1 = bf16[1024,1024]{1,0} parameter(1)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

const char kSimpleGemmFusionHlo[] = R"(
  HloModule module

  computation {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    ROOT dot = f32[1024,1024]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY main {
    p0 = f32[1024,1024]{1,0} parameter(0)
    p1 = f32[1024,1024]{1,0} parameter(1)
    ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

const char kScaledDotHlo[] = R"hlo(
HloModule ScaledDotIsFused, entry_computation_layout={(f8e5m2[4,32]{1,0}, f8e5m2[4,32]{1,0}, f8e8m0fnu[4,1]{1,0}, f8e8m0fnu[4,1]{1,0})->bf16[4,4]{1,0}}

%fusion_dot (parameter_0: f8e5m2[4,32], parameter_1: f8e5m2[4,32], parameter_2: f8e8m0fnu[4,1], parameter_3: f8e8m0fnu[4,1]) -> bf16[4,4] {
  %parameter_0 = f8e5m2[4,32]{1,0} parameter(0)
  %parameter_1 = f8e5m2[4,32]{1,0} parameter(1)
  %parameter_2 = f8e8m0fnu[4,1]{1,0} parameter(2)
  %parameter_3 = f8e8m0fnu[4,1]{1,0} parameter(3)
  ROOT %dot.1 = bf16[4,4]{1,0} scaled-dot(%parameter_0, %parameter_1, %parameter_2, %parameter_3), lhs_contracting_dims={1}, rhs_contracting_dims={1}, metadata={op_name="foo"}
}

ENTRY %entry (lhs: f8e5m2[4,32], rhs: f8e5m2[4,32], lhs_scale: f8e8m0fnu[4,1], rhs_scale: f8e8m0fnu[4,1]) -> bf16[4,4] {
  %lhs = f8e5m2[4,32]{1,0} parameter(0)
  %rhs = f8e5m2[4,32]{1,0} parameter(1)
  %lhs_scale = f8e8m0fnu[4,1]{1,0} parameter(2)
  %rhs_scale = f8e8m0fnu[4,1]{1,0} parameter(3)
  ROOT %fusion = bf16[4,4]{1,0} fusion(%lhs, %rhs, %lhs_scale, %rhs_scale), kind=kCustom, calls=%fusion_dot, metadata={op_name="foo"}, backend_config={"operation_queue_id":"0","fusion_backend_config":{"kind":"__triton_gemm"},"force_earliest_schedule":false,"reification_cost":[],"device_type":"DEVICE_TYPE_INVALID"}
})hlo";

// Ragged-dot fusions as emitted by GemmRewriter::HandleRaggedDot for the XTile
// backend: a kCustom fusion carrying the generic "__triton" fusion kind.
// kRaggedNonContracting: the ragged dim is the LHS non-contracting dim (M),
// so M=1024, K=512, N=256 over G=16 groups.
const char kRaggedDotNonContractingHlo[] = R"hlo(
  fusion1 {
    p0 = bf16[1024,512] parameter(0)
    p1 = bf16[16,512,256] parameter(1)
    p2 = s32[16] parameter(2)
    ROOT rd = bf16[1024,256] ragged-dot(p0, p1, p2),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  }

  ENTRY e {
    p0 = bf16[1024,512] parameter(0)
    p1 = bf16[16,512,256] parameter(1)
    p2 = s32[16] parameter(2)
    ROOT fusion = bf16[1024,256] fusion(p0, p1, p2), kind=kCustom,
      calls=fusion1,
      backend_config={"fusion_backend_config": {kind: "__triton"}}
  })hlo";

// kRaggedContracting (wgrad): the ragged dim is the LHS contracting dim, so
// the reduction runs over M=1024 split into G=2 groups of q_min=512 rows.
const char kRaggedDotContractingHlo[] = R"hlo(
  fusion1 {
    p0 = bf16[1024,512] parameter(0)
    p1 = bf16[1024,256] parameter(1)
    p2 = s32[2] parameter(2)
    ROOT rd = bf16[2,512,256] ragged-dot(p0, p1, p2),
      lhs_contracting_dims={0}, rhs_contracting_dims={0},
      lhs_ragged_dims={0}
  }

  ENTRY e {
    p0 = bf16[1024,512] parameter(0)
    p1 = bf16[1024,256] parameter(1)
    p2 = s32[2] parameter(2)
    ROOT fusion = bf16[2,512,256] fusion(p0, p1, p2), kind=kCustom,
      calls=fusion1,
      backend_config={"fusion_backend_config": {kind: "__triton"}}
  })hlo";

// kRaggedBatch: the ragged dim is the (leading) LHS batch dim, so M is a
// separate dim: B=4, M=128, K=512, N=256.
const char kRaggedDotBatchHlo[] = R"hlo(
  fusion1 {
    p0 = bf16[4,128,512] parameter(0)
    p1 = bf16[4,512,256] parameter(1)
    p2 = s32[4] parameter(2)
    ROOT rd = bf16[4,128,256] ragged-dot(p0, p1, p2),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={2}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}
  }

  ENTRY e {
    p0 = bf16[4,128,512] parameter(0)
    p1 = bf16[4,512,256] parameter(1)
    p2 = s32[4] parameter(2)
    ROOT fusion = bf16[4,128,256] fusion(p0, p1, p2), kind=kCustom,
      calls=fusion1,
      backend_config={"fusion_backend_config": {kind: "__triton"}}
  })hlo";

// Returns a Triton config whose block sizes are all distinct, so that the
// tiles each ragged-dot mode derives from it are unambiguous.
TritonBackendConfig RaggedDotTritonConfig() {
  TritonBackendConfig config;
  config.set_block_m(64);
  config.set_block_n(128);
  config.set_block_k(32);
  config.set_num_stages(2);
  config.set_num_warps(8);
  config.set_num_ctas(1);
  config.set_group_size(4);
  return config;
}

class TritonBackendTest : public HloHardwareIndependentTestBase {
 protected:
  TritonBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        platform_(GetDefaultPlatform()),
        stream_executor_(GetStreamExecutor(platform_)),
        target_config_(stream_executor_),
        alias_info_(stream_executor_->GetDeviceDescription()),
        compiler_(GetCompilerForPlatform(platform_)),
        backend_(&debug_options_, compiler_.get(), &target_config_,
                 &alias_info_, &mlir_context_pool_,
                 &symbolic_expr_context_pool_) {}

  // Returns the values of `field` in the Triton configs for `hlo` on `device`
  // instead of the local GPU, so the result is the same on every CI machine.
  absl::StatusOr<absl::btree_set<int>> GetConfigValues(
      absl::string_view hlo, const se::DeviceDescription& device,
      absl::FunctionRef<int(const TritonBackendConfig&)> field) {
    target_config_.device_description = device;
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<BackendConfig>> configs,
                     backend_.GetSupportedConfigs(
                         *module->entry_computation()->root_instruction()));
    absl::btree_set<int> values;
    for (const std::unique_ptr<BackendConfig>& config : configs) {
      if (config->has_triton()) {
        values.insert(field(config->triton()));
      }
    }
    return values;
  }

  // Returns the Triton configs generated for the ragged-dot fusion in `hlo`.
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
  GetConfigsForRaggedDotFusion(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    return backend_.GetSupportedConfigs(
        *module->entry_computation()->root_instruction());
  }

  // The two configs ApplyConfig writes for a ragged-dot fusion: the one on the
  // fusion itself and the sequential tile on the fused ragged dot.
  struct AppliedRaggedDotConfig {
    FusionBackendConfig fusion_config;
    xtile::Tile inner_tile;
  };

  // Applies `triton_config` to the ragged-dot fusion in `hlo`.
  absl::StatusOr<AppliedRaggedDotConfig> ApplyConfigToRaggedDotFusion(
      absl::string_view hlo, const TritonBackendConfig& triton_config) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    HloInstruction* fusion = module->entry_computation()->root_instruction();
    BackendConfig config;
    *config.mutable_triton() = triton_config;
    ABSL_RETURN_IF_ERROR(backend_.ApplyConfig(*fusion, config));

    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                     fusion->backend_config<GpuBackendConfig>());
    ABSL_ASSIGN_OR_RETURN(
        xtile::Tile inner_tile,
        fusion->fused_expression_root()->backend_config<xtile::Tile>());
    return AppliedRaggedDotConfig{gpu_config.fusion_backend_config(),
                                  inner_tile};
  }

  absl::StatusOr<absl::btree_set<int>> GetMfmaSizes(
      absl::string_view hlo, const se::DeviceDescription& device) {
    return GetConfigValues(hlo, device, [](const TritonBackendConfig& c) {
      return static_cast<int>(c.mfma_size());
    });
  }

  absl::StatusOr<absl::btree_set<int>> GetKpacks(
      absl::string_view hlo, const se::DeviceDescription& device) {
    return GetConfigValues(hlo, device, [](const TritonBackendConfig& c) {
      // An unset kpack (0) means 1.
      return std::max(1, static_cast<int>(c.kpack()));
    });
  }

  DebugOptions debug_options_;
  se::Platform* platform_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  GpuAliasInfo alias_info_;
  std::unique_ptr<Compiler> compiler_;
  MlirContextPool mlir_context_pool_{CreateMlirContext};
  SymbolicExprContextPool symbolic_expr_context_pool_ =
      CreateSymbolicExprContextPool();
  TritonBackend backend_;
};

TEST_F(TritonBackendTest, GetSupportedConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_GT(configs.value().size(), 0);

  if (backend_.target_config()
          .device_description.cuda_compute_capability()
          .IsAtLeastHopper()) {
    // Check that TMA configurations are generated.
    EXPECT_TRUE(std::any_of(configs.value().begin(), configs.value().end(),
                            [](const auto& config) {
                              if (!config->has_triton()) {
                                return false;
                              }
                              return config->triton().is_tma_allowed();
                            }));
  }
}

TEST_F(TritonBackendTest, EstimateConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, Not(IsEmpty()));
  std::vector<const BackendConfig*> config_ptrs;
  config_ptrs.reserve(configs.size());
  for (const auto& config : configs) {
    config_ptrs.push_back(config.get());
  }

  EXPECT_THAT(backend_.EstimateConfigs(fusion, config_ptrs),
              IsOkAndHolds(AllOf(SizeIs(configs.size()),
                                 Each(Optional(Gt(absl::ZeroDuration()))))));
}

TEST_F(TritonBackendTest, GetSupportedConfigsForScaledDot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(*fusion_instr);
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_GT(configs.value().size(), 0);
}

TEST_F(TritonBackendTest, MfmaSizeDependsOnArchAndSearchMode) {
  const se::DeviceDescription mi300 = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  const se::DeviceDescription mi350 = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  const se::DeviceDescription mi210 = TestGpuDeviceInfo::AMDMI210DeviceInfo();
  const se::DeviceDescription rx7900 = TestGpuDeviceInfo::AMDRX7900DeviceInfo();

  // Regular dots are gated by the hint tables and scaled dots by an explicit
  // predicate, and both must agree.
  for (absl::string_view hlo : {kHlo, kScaledDotHlo}) {
    SCOPED_TRACE(hlo);
    debug_options_.set_xla_gpu_exhaustive_tiling_search(false);
    EXPECT_THAT(GetMfmaSizes(hlo, mi300), IsOkAndHolds(ElementsAre(0, 16)));
    EXPECT_THAT(GetMfmaSizes(hlo, mi350), IsOkAndHolds(ElementsAre(0)));
    EXPECT_THAT(GetMfmaSizes(hlo, mi210), IsOkAndHolds(ElementsAre(0)));
    EXPECT_THAT(GetMfmaSizes(hlo, rx7900), IsOkAndHolds(ElementsAre(0)));

    debug_options_.set_xla_gpu_exhaustive_tiling_search(true);
    EXPECT_THAT(GetMfmaSizes(hlo, mi300), IsOkAndHolds(ElementsAre(0, 16)));
    EXPECT_THAT(GetMfmaSizes(hlo, mi350), IsOkAndHolds(ElementsAre(0, 16)));
    EXPECT_THAT(GetMfmaSizes(hlo, mi210), IsOkAndHolds(ElementsAre(0, 16)));
    EXPECT_THAT(GetMfmaSizes(hlo, rx7900), IsOkAndHolds(ElementsAre(0)));
  }
}

TEST_F(TritonBackendTest, KpackDependsOnArchAndSearchMode) {
  const se::DeviceDescription mi300 = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  const se::DeviceDescription mi350 = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  const se::DeviceDescription mi210 = TestGpuDeviceInfo::AMDMI210DeviceInfo();
  const se::DeviceDescription rx7900 = TestGpuDeviceInfo::AMDRX7900DeviceInfo();

  // Only mi300.txtpb lists kpack variants, and gfx950 never gets them.
  debug_options_.set_xla_gpu_exhaustive_tiling_search(false);
  EXPECT_THAT(GetKpacks(kHlo, mi300), IsOkAndHolds(ElementsAre(1, 2)));
  EXPECT_THAT(GetKpacks(kHlo, mi350), IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(GetKpacks(kHlo, mi210), IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(GetKpacks(kHlo, rx7900), IsOkAndHolds(ElementsAre(1)));

  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);
  EXPECT_THAT(GetKpacks(kHlo, mi300), IsOkAndHolds(ElementsAre(1, 2)));
  EXPECT_THAT(GetKpacks(kHlo, mi350), IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(GetKpacks(kHlo, mi210), IsOkAndHolds(ElementsAre(1, 2)));
  EXPECT_THAT(GetKpacks(kHlo, rx7900), IsOkAndHolds(ElementsAre(1)));

  // Scaled dots never try kpack.
  EXPECT_THAT(GetKpacks(kScaledDotHlo, mi300), IsOkAndHolds(ElementsAre(1)));
}

TEST_F(TritonBackendTest, GetAndApplyConfigForScaledDot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(*fusion_instr));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(backend_.ApplyConfig(*fusion_instr, *configs[0]), IsOk());
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDot) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> configs,
      GetConfigsForRaggedDotFusion(kRaggedDotNonContractingHlo));
  ASSERT_THAT(configs, Not(IsEmpty()));
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    ASSERT_TRUE(config->has_triton());
    const TritonBackendConfig& triton_config = config->triton();
    // The search space is pruned by the problem dimensions, here M=1024 and
    // N=256.
    EXPECT_LE(triton_config.block_m(), 1024);
    EXPECT_LE(triton_config.block_n(), 256);
    EXPECT_GT(triton_config.num_warps(), 0);
    EXPECT_GT(triton_config.num_stages(), 0);
    EXPECT_GE(triton_config.group_size(), 1);
  }
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDotContracting) {
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       GetConfigsForRaggedDotFusion(kRaggedDotContractingHlo));
  ASSERT_THAT(configs, Not(IsEmpty()));
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    ASSERT_TRUE(config->has_triton());
    const TritonBackendConfig& triton_config = config->triton();
    // group_size groups the G=2 slices, so it can never exceed G, and the
    // pipeline must not preload past the smallest group (M/G = 512 rows).
    EXPECT_LE(triton_config.group_size(), 2);
    EXPECT_LT(triton_config.block_m() * triton_config.num_stages(), 512);
  }
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDotBatchIsPrunedByM) {
  // The ragged dimension of a kRaggedBatch dot is the batch dimension, which
  // ApplyConfig tiles with 1; block_m tiles M, so M=128 is what bounds it.
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       GetConfigsForRaggedDotFusion(kRaggedDotBatchHlo));
  ASSERT_THAT(configs, Not(IsEmpty()));
  bool has_block_m_above_batch_size = false;
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    ASSERT_TRUE(config->has_triton());
    EXPECT_LE(config->triton().block_m(), 128);
    has_block_m_above_batch_size |= config->triton().block_m() > 4;
  }
  EXPECT_TRUE(has_block_m_above_batch_size);
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDotFallsBackWhenPruned) {
  // M=8 and N=8 are below the smallest tile in the default table, so every
  // config is pruned and only the fallback is left.
  constexpr absl::string_view kTinyRaggedDotHlo = R"hlo(
    fusion1 {
      p0 = bf16[8,32] parameter(0)
      p1 = bf16[2,32,8] parameter(1)
      p2 = s32[2] parameter(2)
      ROOT rd = bf16[8,8] ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
    }

    ENTRY e {
      p0 = bf16[8,32] parameter(0)
      p1 = bf16[2,32,8] parameter(1)
      p2 = s32[2] parameter(2)
      ROOT fusion = bf16[8,8] fusion(p0, p1, p2), kind=kCustom, calls=fusion1,
        backend_config={"fusion_backend_config": {kind: "__triton"}}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       GetConfigsForRaggedDotFusion(kTinyRaggedDotHlo));
  ASSERT_THAT(configs, SizeIs(1));
  ASSERT_TRUE(configs[0]->has_triton());
  EXPECT_THAT(configs[0]->triton(), EqualsProto(R"pb(
                block_m: 32
                block_n: 32
                block_k: 32
                num_stages: 1
                num_warps: 4
                num_ctas: 1
                group_size: 1
              )pb"));
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDotRestrictedSearch) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> default_configs,
      GetConfigsForRaggedDotFusion(kRaggedDotNonContractingHlo));
  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> exhaustive_configs,
      GetConfigsForRaggedDotFusion(kRaggedDotNonContractingHlo));
  EXPECT_GT(exhaustive_configs.size(), default_configs.size());
}

TEST_F(TritonBackendTest, GetSupportedConfigsForRaggedDotDeterministicOps) {
  debug_options_.set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> configs,
      GetConfigsForRaggedDotFusion(kRaggedDotNonContractingHlo));
  ASSERT_THAT(configs, SizeIs(1));
  ASSERT_TRUE(configs[0]->has_triton());
  EXPECT_THAT(configs[0]->triton(), EqualsProto(R"pb(
                block_m: 32
                block_n: 32
                block_k: 32
                num_stages: 1
                num_warps: 4
                num_ctas: 1
                group_size: 1
              )pb"));
}

TEST_F(TritonBackendTest, ApplyConfigForRaggedDotNonContracting) {
  ASSERT_OK_AND_ASSIGN(AppliedRaggedDotConfig applied,
                       ApplyConfigToRaggedDotFusion(kRaggedDotNonContractingHlo,
                                                    RaggedDotTritonConfig()));
  // The fusion keeps the generic Triton kind; only its tiling is rewritten.
  EXPECT_EQ(applied.fusion_config.kind(), kTritonFusionKind);
  // Parallel output dims are [M, N].
  EXPECT_THAT(applied.fusion_config.block_level_fusion_config(),
              EqualsProto(R"pb(
                output_tiles { sizes: 64 sizes: 128 }
                num_warps: 8
                num_ctas: 1
                num_stages: 2
                group_size: 4
              )pb"));
  // Sequential dims are [G, K], with one group per program.
  EXPECT_THAT(applied.inner_tile, EqualsProto(R"pb(sizes: 1 sizes: 32)pb"));
}

TEST_F(TritonBackendTest, ApplyConfigForRaggedDotContracting) {
  ASSERT_OK_AND_ASSIGN(AppliedRaggedDotConfig applied,
                       ApplyConfigToRaggedDotFusion(kRaggedDotContractingHlo,
                                                    RaggedDotTritonConfig()));
  EXPECT_EQ(applied.fusion_config.kind(), kTritonFusionKind);
  // The grid is G x K_tiles x N_tiles, so the output tile is [G, K, N] ...
  EXPECT_THAT(applied.fusion_config.block_level_fusion_config(),
              EqualsProto(R"pb(
                output_tiles { sizes: 1 sizes: 32 sizes: 128 }
                num_warps: 8
                num_ctas: 1
                num_stages: 2
                group_size: 4
              )pb"));
  // ... and M is the sequential (reduction) dimension.
  EXPECT_THAT(applied.inner_tile, EqualsProto(R"pb(sizes: 64)pb"));
}

TEST_F(TritonBackendTest, ApplyConfigForRaggedDotBatch) {
  ASSERT_OK_AND_ASSIGN(AppliedRaggedDotConfig applied,
                       ApplyConfigToRaggedDotFusion(kRaggedDotBatchHlo,
                                                    RaggedDotTritonConfig()));
  EXPECT_EQ(applied.fusion_config.kind(), kTritonFusionKind);
  // Parallel output dims are [B, M, N], one batch element per program.
  EXPECT_THAT(applied.fusion_config.block_level_fusion_config(),
              EqualsProto(R"pb(
                output_tiles { sizes: 1 sizes: 64 sizes: 128 }
                num_warps: 8
                num_ctas: 1
                num_stages: 2
                group_size: 4
              )pb"));
  // K is the only sequential dimension.
  EXPECT_THAT(applied.inner_tile, EqualsProto(R"pb(sizes: 32)pb"));
}

TEST_F(TritonBackendTest, CudnnScaledDotFusionIsUnsupported) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  GpuBackendConfig gpu_config;
  gpu_config.mutable_fusion_backend_config()->set_kind(kCuDnnFusionKind);
  ASSERT_OK(fusion->set_backend_config(gpu_config));
  EXPECT_THAT(backend_.GetSupportedConfigs(*fusion), IsOkAndHolds(IsEmpty()));
}

TEST_F(TritonBackendTest, ScaledDotIsUnsupportedWhenScaledDotWithTritonOff) {
  debug_options_.set_xla_gpu_experimental_scaled_dot_with_triton(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));
  EXPECT_THAT(backend_.GetSupportedConfigs(
                  *module->entry_computation()->root_instruction()),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(TritonBackendTest, ScaledDotUnsupportedByTritonIsUnsupported) {
  // Triton drops the scales of BF16 operands, so they must be all ones.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    c {
      lhs = bf16[4,32] parameter(0)
      rhs = bf16[4,32] parameter(1)
      lhs_scale = bf16[4,1] parameter(2)
      rhs_scale = bf16[4,1] parameter(3)
      ROOT dot = bf16[4,4] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }

    ENTRY e {
      lhs = bf16[4,32] parameter(0)
      rhs = bf16[4,32] parameter(1)
      lhs_scale = bf16[4,1] parameter(2)
      rhs_scale = bf16[4,1] parameter(3)
      ROOT fusion = bf16[4,4] fusion(lhs, rhs, lhs_scale, rhs_scale),
          kind=kCustom, calls=c,
          backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
    })hlo"));
  EXPECT_THAT(backend_.GetSupportedConfigs(
                  *module->entry_computation()->root_instruction()),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(TritonBackendTest, GetSupportedConfigsRestrictedDefaultSearch) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> default_configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
      exhaustive_configs = backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  EXPECT_THAT(default_configs, IsOk());
  EXPECT_THAT(exhaustive_configs, IsOk());
  EXPECT_GE(exhaustive_configs.value().size(), default_configs.value().size());
}

TEST_F(TritonBackendTest, GetSupportedConfigsForUnsupportedInstruction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* unsupported_instr = module->entry_computation()
                                          ->root_instruction()
                                          ->called_computations()[0]
                                          ->root_instruction();
  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(*unsupported_instr);
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_THAT(configs.value(), testing::IsEmpty());
}

TEST_F(TritonBackendTest, GetDefaultConfigReturnsUnimplementedError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(backend_.GetDefaultConfig(
                  *module->entry_computation()->root_instruction()),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(TritonBackendTest, Compile) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *(module->entry_computation()->root_instruction())));
  ASSERT_THAT(configs, Not(IsEmpty()));
  absl::StatusOr<std::unique_ptr<Executable>> executable = backend_.Compile(
      *(module->entry_computation()->root_instruction()), *configs[0]);
  EXPECT_THAT(executable, absl_testing::IsOk());
}

TEST_F(TritonBackendTest, AmpereUsesMoreThanTwoStages) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  se::CudaComputeCapability ampere_cap{se::CudaComputeCapability::kAmpere,
                                       /*minor=*/0};
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{ampere_cap});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_GT(configs.value().size(), 0);

  EXPECT_TRUE(std::any_of(configs.value().begin(), configs.value().end(),
                          [](const std::unique_ptr<BackendConfig>& config) {
                            if (!config->has_triton()) {
                              return false;
                            }
                            return config->triton().num_stages() > 2;
                          }));
}

TEST_F(TritonBackendTest, VerifyHopperConfigsAreDifferentFromBlackwell) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  auto get_configs = [&](se::CudaComputeCapability cap)
      -> absl::StatusOr<std::vector<TritonBackendConfig>> {
    target_config_.device_description.set_gpu_compute_capability(
        se::GpuComputeCapability{cap});

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));
    ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<BackendConfig>> configs,
                     backend_.GetSupportedConfigs(
                         *(module->entry_computation()->root_instruction())));

    std::vector<TritonBackendConfig> result;
    for (auto& config : configs) {
      if (config->has_triton()) {
        result.push_back(config->triton());
      }
    }
    return result;
  };

  auto hopper_configs_status = get_configs(
      se::CudaComputeCapability{se::CudaComputeCapability::kHopper, 0});
  ASSERT_THAT(hopper_configs_status, absl_testing::IsOk());
  auto hopper_configs = std::move(hopper_configs_status).value();

  auto blackwell_configs_status = get_configs(
      se::CudaComputeCapability{se::CudaComputeCapability::kBlackwell, 0});
  ASSERT_THAT(blackwell_configs_status, absl_testing::IsOk());
  auto blackwell_configs = std::move(blackwell_configs_status).value();

  auto to_set = [](const std::vector<TritonBackendConfig>& configs) {
    std::set<std::string> s;
    for (const auto& c : configs) {
      s.insert(c.ShortDebugString());
    }
    return s;
  };

  EXPECT_GT(hopper_configs.size(), 0);
  EXPECT_GT(blackwell_configs.size(), 0);
  EXPECT_NE(to_set(hopper_configs), to_set(blackwell_configs));
}

TEST_F(TritonBackendTest, ScaledDotConfigsAreGenerated) {
  se::CudaComputeCapability blackwell_cap{se::CudaComputeCapability::kBlackwell,
                                          /*minor=*/0};
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{blackwell_cap});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_GT(configs.value().size(), 0);

  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BackendConfig>> exhaustive_configs,
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction())));
  EXPECT_GT(exhaustive_configs.size(), configs.value().size());
}

TEST_F(TritonBackendTest, TmaRunCorrectlyForDotsOfBroadcasts) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  se::CudaComputeCapability hopper_cap{se::CudaComputeCapability::kHopper, 0};
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{hopper_cap});

  const char kBroadcastDotHlo[] = R"(
  HloModule module

  computation {
    p0 = f32[64]{0} parameter(0)
    p0b = f32[64,64]{1,0} broadcast(p0), dimensions={0}
    p1 = f32[64,64]{1,0} parameter(1)
    ROOT dot = f32[64,64]{1,0} dot(p0b, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY main {
    p0 = f32[64]{0} parameter(0)
    p1 = f32[64,64]{1,0} parameter(1)
    ROOT fusion = f32[64,64]{1,0} fusion(p0, p1),
      kind=kCustom, calls=computation,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kBroadcastDotHlo));

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *(module->entry_computation()->root_instruction())));
  ASSERT_THAT(configs, Not(IsEmpty()));
  absl::StatusOr<std::unique_ptr<Executable>> executable = backend_.Compile(
      *(module->entry_computation()->root_instruction()), *configs[0]);
  EXPECT_THAT(executable, absl_testing::IsOk());
}

TEST_F(TritonBackendTest, TmaConfigsAreGeneratedOnlyForHopperAndWorkCorrectly) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));

  auto has_tma =
      [](const std::vector<std::unique_ptr<BackendConfig>>& configs) {
        return std::any_of(configs.begin(), configs.end(),
                           [](const std::unique_ptr<BackendConfig>& config) {
                             if (!config->has_triton()) {
                               return false;
                             }
                             return config->triton().is_tma_allowed();
                           });
      };

  // Ampere
  {
    se::CudaComputeCapability ampere_cap{se::CudaComputeCapability::kAmpere, 0};
    target_config_.device_description.set_gpu_compute_capability(
        se::GpuComputeCapability{ampere_cap});
    ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                         backend_.GetSupportedConfigs(*(
                             module->entry_computation()->root_instruction())));
    EXPECT_FALSE(has_tma(configs));
  }

  // Hopper
  {
    ASSERT_OK_AND_ASSIGN(auto target_config_proto,
                         GetGpuTargetConfig(GpuModel::H100_SXM));
    ASSERT_OK_AND_ASSIGN(auto hopper_config,
                         GpuTargetConfig::FromProto(target_config_proto));
    target_config_ = hopper_config;
    ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                         backend_.GetSupportedConfigs(*(
                             module->entry_computation()->root_instruction())));
    EXPECT_TRUE(has_tma(configs));
    std::unique_ptr<BackendConfig> tma_config;
    for (auto& c : configs) {
      if (c->has_triton() && c->triton().is_tma_allowed()) {
        tma_config = std::move(c);
        break;
      }
    }
    ASSERT_NE(tma_config, nullptr);
    EXPECT_THAT(
        backend_.Compile(*(module->entry_computation()->root_instruction()),
                         *tma_config),
        absl_testing::IsOk());
  }
}

TEST_F(TritonBackendTest, GetOverriddenConfigs) {
  AutotuneResult::TritonGemmKey gemm_config;
  gemm_config.set_num_ctas(1);
  gemm_config.set_num_warps(4);
  gemm_config.set_block_m(16);
  gemm_config.set_block_n(16);
  gemm_config.set_block_k(16);
  gemm_config.set_num_stages(2);
  gemm_config.set_is_tma_allowed(true);
  gemm_config.set_is_warp_specialization_allowed(true);
  gemm_config.set_group_size(1);
  std::string gemm_config_str;
  ASSERT_TRUE(
      tsl::protobuf::TextFormat::PrintToString(gemm_config, &gemm_config_str));

  debug_options_.set_xla_gpu_override_triton_config(gemm_config_str);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *(module->entry_computation()->root_instruction())));

  EXPECT_THAT(configs, SizeIs(1));
  ASSERT_TRUE(configs[0]->has_triton());
  TritonBackendConfig triton_config = configs[0]->triton();
  EXPECT_THAT(triton_config, EqualsProto(gemm_config));
}

TEST_F(TritonBackendTest, GetOverriddenConfigsFromFile) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string file_path =
      tsl::io::JoinPath(temp_dir.path(), "triton_override.txt");
  TritonGemmConfigsProto gemm_configs;
  AutotuneResult::TritonGemmKey* gemm_config = gemm_configs.add_config();
  gemm_config->set_num_ctas(1);
  gemm_config->set_num_warps(4);
  gemm_config->set_block_m(16);
  gemm_config->set_block_n(16);
  gemm_config->set_block_k(16);
  gemm_config->set_num_stages(2);
  gemm_config->set_is_tma_allowed(true);
  gemm_config->set_is_warp_specialization_allowed(true);
  gemm_config->set_group_size(1);
  std::string gemm_configs_str;
  ASSERT_TRUE(tsl::protobuf::TextFormat::PrintToString(gemm_configs,
                                                       &gemm_configs_str));
  EXPECT_OK(
      tsl::WriteStringToFile(tsl::Env::Default(), file_path, gemm_configs_str));

  debug_options_.set_xla_gpu_override_triton_configs_file(file_path);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *(module->entry_computation()->root_instruction())));

  EXPECT_THAT(configs, SizeIs(1));
  ASSERT_TRUE(configs[0]->has_triton());
  TritonBackendConfig triton_config = configs[0]->triton();
  EXPECT_THAT(triton_config, EqualsProto(*gemm_config));
}

TEST_F(TritonBackendTest, WarpSpecializationConfigsAreGenerated) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  se::CudaComputeCapability blackwell_cap{se::CudaComputeCapability::kBlackwell,
                                          0};
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{blackwell_cap});

  debug_options_.set_xla_gpu_experimental_enable_triton_warp_specialization(
      true);
  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  EXPECT_THAT(configs, absl_testing::IsOk());
  EXPECT_GT(configs.value().size(), 0);

  EXPECT_TRUE(
      std::any_of(configs.value().begin(), configs.value().end(),
                  [](const std::unique_ptr<BackendConfig>& config) {
                    if (!config->has_triton()) {
                      return false;
                    }
                    return config->triton().is_warp_specialization_allowed();
                  }));
}

// b/456723426: num_stages = 2 is filtered out due to a
// CUDA_ERROR_MISALIGNED_ADDRESS error that occurs when the kernel also has a
// broadcast of an input parameter. This is potentially related to b/421858850
// where TMA-enabled parameters that have a broadcast consumer with num_stages >
// 2 also run into address misalignment issues. It might be more precise to also
// check for a broadcast consumer, but that would complicate the implementation
// in dot_search_space.cc.
TEST_F(TritonBackendTest, WarpSpecializationConfigsDoNotHaveNumStagesTwo) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }

  se::CudaComputeCapability blackwell_cap{se::CudaComputeCapability::kBlackwell,
                                          0};
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{blackwell_cap});

  debug_options_.set_xla_gpu_experimental_enable_triton_warp_specialization(
      true);
  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleGemmFusionHlo));

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(
                           *(module->entry_computation()->root_instruction())));
  EXPECT_GT(configs.size(), 0);

  bool found_warp_spec_config = false;
  for (const auto& config : configs) {
    if (config->has_triton() &&
        config->triton().is_warp_specialization_allowed()) {
      TritonBackendConfig triton_config = config->triton();
      found_warp_spec_config = true;
      EXPECT_NE(triton_config.num_stages(), 2)
          << "Found config with num_stages = 2 and warp specialization "
             "enabled: "
          << triton_config.ShortDebugString();
    }
  }
  EXPECT_TRUE(found_warp_spec_config)
      << "No warp specialization configs found!";
}

TEST_F(TritonBackendTest, Int8FusedGemmCompiles) {
  const char kInt8GemmHlo[] = R"(
HloModule module

fused_computation {
  p0 = s8[128,64]{1,0} parameter(0)
  c = f16[128,64]{1,0} convert(p0)
  p1 = f16[64,6144]{1,0} parameter(1)
  ROOT out = f16[128,6144]{1,0} dot(c, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY e {
  x = s8[128,64]{1,0} parameter(0)
  y = f16[64,6144]{1,0} parameter(1)
  ROOT fusion = f16[128,6144]{1,0} fusion(x, y), kind=kCustom, calls=fused_computation, backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kInt8GemmHlo));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(*root));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(backend_.Compile(*root, *configs[0]), IsOk());
}

TEST_F(TritonBackendTest, Int8FusedGemm256Compiles) {
  const char kInt8Gemm256Hlo[] = R"(
HloModule module

fused_computation {
  p0 = s8[128,256]{1,0} parameter(0)
  c = f16[128,256]{1,0} convert(p0)
  p1 = f16[256,6144]{1,0} parameter(1)
  ROOT out = f16[128,6144]{1,0} dot(c, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY e {
  x = s8[128,256]{1,0} parameter(0)
  y = f16[256,6144]{1,0} parameter(1)
  ROOT fusion = f16[128,6144]{1,0} fusion(x, y), kind=kCustom, calls=fused_computation, backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kInt8Gemm256Hlo));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(*root));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(backend_.Compile(*root, *configs[0]), IsOk());
}

TEST_F(TritonBackendTest, FindsValidConfigForSlicedContractingDimension) {
  const char kHlo[] = R"(
HloModule module
fused_computation {
  p0 = f16[32,16400]{1,0} parameter(0)
  s0 = f16[32,16384]{1,0} slice(p0), slice={[0:32], [11:16395]}
  p1 = f16[16384,32]{1,0} parameter(1)
  ROOT dot = f16[32,32]{1,0} dot(s0, p1),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
ENTRY e {
  p0 = f16[32,16400]{1,0} parameter(0)
  p1 = f16[16384,32]{1,0} parameter(1)
  ROOT fusion = f16[32,32]{1,0} fusion(p0, p1), kind=kCustom, calls=fused_computation, backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(*root));
  ASSERT_THAT(configs, Not(IsEmpty()));
  EXPECT_THAT(backend_.Compile(*root, *configs[0]), IsOk());
}

TEST_F(TritonBackendTest, WarpSpecializationWithBitcastWorksCorrectly) {
  if (target_config_.device_description.gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Not supported on ROCm.";
  }
  if (!target_config_.device_description.cuda_compute_capability()
           .IsAtLeastBlackwell()) {
    GTEST_SKIP() << "Not supported on pre-Blackwell GPUs.";
  }

  se::CudaComputeCapability blackwell_cap =
      se::CudaComputeCapability::B200Accelerated();
  target_config_.device_description.set_gpu_compute_capability(
      se::GpuComputeCapability{blackwell_cap});
  debug_options_.set_xla_gpu_experimental_enable_triton_warp_specialization(
      true);
  debug_options_.set_xla_gpu_exhaustive_tiling_search(true);

  const char kHlo[] =
      R"(
HloModule module

gemm_fusion_dot_computation {
  p1 = bf16[64,448,128]{2,1,0} parameter(1)
  p0 = bf16[32,64,448]{2,1,0} parameter(0)
  dot0 = f32[64,128,32]{1,2,0} dot(p1, p0), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={1}, rhs_contracting_dims={2}
  ROOT bitcast0 = f32[64,32,128]{2,1,0} bitcast(dot0)
}

ENTRY entry_computation {
  p0 = bf16[32,64,448]{2,1,0} parameter(0)
  p1 = bf16[64,448,128]{2,1,0} parameter(1)
  ROOT micro_kernel = f32[64,32,128]{2,1,0} fusion(p0, p1), kind=kCustom, calls=gemm_fusion_dot_computation, backend_config={"operation_queue_id":"0","fusion_backend_config":{"kind":"__triton_gemm"},"force_earliest_schedule":false,"reification_cost":[],"device_type":"DEVICE_TYPE_INVALID"}
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_.GetSupportedConfigs(*root));
  for (const auto& config : configs) {
    if (config->has_triton() &&
        config->triton().is_warp_specialization_allowed()) {
      EXPECT_THAT(backend_.Compile(*root, *config), IsOk());
    }
  }
}

TEST_F(TritonBackendTest, CostModelOptions_Top) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())["top"] =
      "2";

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));

  ASSERT_THAT(configs, IsOk());
  EXPECT_THAT(configs.value(), SizeIs(2));
}

TEST_F(TritonBackendTest, CostModelOptions_TopFromDefault) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())["top"] =
      "2";
  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())
      ["top_from_default"] = "1";

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));

  ASSERT_THAT(configs, IsOk());
  EXPECT_THAT(configs.value(), SizeIs(2));
}

TEST_F(TritonBackendTest, CostModelOptions_Mixin) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> default_configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  ASSERT_THAT(default_configs, IsOk());
  size_t default_size = default_configs.value().size();

  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())
      ["mixin"] = "2";

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));

  ASSERT_THAT(configs, IsOk());
  EXPECT_THAT(configs.value(), SizeIs(default_size + 2));
}

TEST_F(TritonBackendTest, CostModelOptions_Filter) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> default_configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));
  ASSERT_THAT(default_configs, IsOk());

  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())
      ["filter"] = "0.0";

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));

  ASSERT_THAT(configs, IsOk());
  EXPECT_LT(configs.value().size(), default_configs.value().size());
}

TEST_F(TritonBackendTest, CostModelOptions_Combination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())["top"] =
      "2";
  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())
      ["top_from_default"] = "1";
  (*debug_options_
        .mutable_xla_gpu_experimental_cost_model_gemm_tiling_options())
      ["mixin"] = "5";

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>> configs =
      backend_.GetSupportedConfigs(
          *(module->entry_computation()->root_instruction()));

  ASSERT_THAT(configs, IsOk());
  EXPECT_THAT(configs.value(), SizeIs(7));
}

TEST_F(TritonBackendTest, EstimateConfigsReturnsNulloptForUnestimableConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> supported,
                       backend_.GetSupportedConfigs(fusion));
  ASSERT_THAT(supported, Not(IsEmpty()));

  BackendConfig unestimable_triton = *supported[0];
  unestimable_triton.mutable_triton()->set_block_m(4096);
  unestimable_triton.mutable_triton()->set_block_n(4096);

  EXPECT_THAT(backend_.EstimateConfigs(
                  fusion, {&unestimable_triton, supported[0].get()}),
              IsOkAndHolds(ElementsAre(std::nullopt,
                                       Optional(Gt(absl::ZeroDuration())))));
}

TEST_F(TritonBackendTest, EstimateConfigsReturnsErrorForUnsupportedInputs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();

  BackendConfig wrong_kind;
  wrong_kind.mutable_gemm()->set_algorithm(0);
  EXPECT_THAT(backend_.EstimateConfigs(fusion, {&wrong_kind}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  BackendConfig triton_config;
  triton_config.mutable_triton()->set_block_m(64);
  // Fusions without a kDot (e.g. only kScaledDot) return UnimplementedError.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> scaled_dot_module,
                       ParseAndReturnVerifiedModule(kScaledDotHlo));
  EXPECT_THAT(backend_.EstimateConfigs(
                  *scaled_dot_module->entry_computation()->root_instruction(),
                  {&triton_config}),
              StatusIs(absl::StatusCode::kUnimplemented));

  const HloInstruction* unsupported_instr = module->entry_computation()
                                                ->root_instruction()
                                                ->called_computations()[0]
                                                ->root_instruction();
  EXPECT_THAT(backend_.EstimateConfigs(*unsupported_instr, {&triton_config}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(TritonBackendTest, Version) { EXPECT_NE(backend_.version(), ""); }

}  // namespace
}  // namespace gpu
}  // namespace xla
