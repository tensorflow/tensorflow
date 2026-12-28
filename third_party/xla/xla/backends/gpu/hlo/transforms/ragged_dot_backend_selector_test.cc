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

#include "xla/backends/gpu/hlo/transforms/ragged_dot_backend_selector.h"

#include <functional>
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

// A bf16 ragged-non-contracting dot: claimable by cuDNN on CUDA, by hipBLASLt
// on gfx942 and by Triton everywhere.
constexpr absl::string_view kNonContractingHlo = R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[2,9,8]{2,1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={1}, rhs_contracting_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";

// The weight-gradient flavor: the lhs ragged dimension is also contracting.
constexpr absl::string_view kWgradHlo = R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[64,8]{1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[2,9,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={0}, rhs_contracting_dims={0},
                      lhs_ragged_dims={0}
  })";

class RaggedDotBackendSelectorTest : public HloHardwareIndependentTestBase {
 protected:
  se::GpuComputeCapability Ampere() {
    return se::CudaComputeCapability{se::CudaComputeCapability::kAmpere, 0};
  }

  se::GpuComputeCapability Gfx942() {
    return se::GpuComputeCapability(se::RocmComputeCapability{"gfx942"});
  }

  // Parses `hlo` with every ragged-dot backend enabled.  The gpuBLASLt path
  // also needs xla_gpu_enable_cublaslt, which is on by default.
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseWithAllBackends(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    DebugOptions& debug_options =
        module->mutable_config().mutable_debug_options();
    debug_options.set_xla_gpu_experimental_triton_ragged_dot(true);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_fusion(true);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_grouped_gemm(true);
    return module;
  }

  RaggedDotBackend BackendOfRoot(const HloModule& module) {
    return GetRaggedDotBackend(*module.entry_computation()->root_instruction());
  }

  // Always-allowing cuDNN probe, counting its calls.
  std::function<Decision(const HloInstruction*)> AllowCuDnn(int* calls) {
    return [calls](const HloInstruction*) {
      ++*calls;
      return Decision::Allow();
    };
  }
};

TEST_F(RaggedDotBackendSelectorTest, CuDnnOutranksTritonOnCuda) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  int calls = 0;
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RaggedDotBackendSelector(
                           se::CudaComputeCapability::Hopper(),
                           kMinCudnnVersionForRaggedDotFusion,
                           se::SemanticVersion{12, 8, 0}, AllowCuDnn(&calls))
                           .Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_CUDNN);
}

TEST_F(RaggedDotBackendSelectorTest, CuDnnRefusalFallsBackToTriton) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RaggedDotBackendSelector(
          se::CudaComputeCapability::Hopper(),
          kMinCudnnVersionForRaggedDotFusion, se::SemanticVersion{12, 8, 0},
          [](const HloInstruction*) { return Decision::Forbid("no plan"); })
          .Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_TRITON);
}

TEST_F(RaggedDotBackendSelectorTest, NoCuDnnProbeFallsBackToTriton) {
  // Without a support callback nothing vouches for cuDNN.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  ASSERT_OK(RaggedDotBackendSelector(se::CudaComputeCapability::Hopper(),
                                     kMinCudnnVersionForRaggedDotFusion)
                .Run(module.get())
                .status());
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_TRITON);
}

TEST_F(RaggedDotBackendSelectorTest, PreAmpereIsNotClaimedByCuDnn) {
  // Volta is pre-Ampere, so even with a recent cuDNN and a probe that allows
  // everything the cuDNN gate fails before the probe is consulted.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(
                se::CudaComputeCapability{se::CudaComputeCapability::kVolta, 0},
                kMinCudnnVersionForRaggedDotFusion,
                se::SemanticVersion{12, 8, 0}, AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_EXPAND);
}

TEST_F(RaggedDotBackendSelectorTest, CuDnnVersionTooOldIsNotClaimedByCuDnn) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(Ampere(), se::dnn::VersionInfo{9, 21},
                                     se::SemanticVersion{12, 8, 0},
                                     AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_TRITON);
}

TEST_F(RaggedDotBackendSelectorTest, BinaryLibrariesDisabledRulesOutCuDnn) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_disable_binary_libraries(true);
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(
                Ampere(), kMinCudnnVersionForRaggedDotFusion,
                se::SemanticVersion{12, 8, 0}, AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_TRITON);
}

TEST_F(RaggedDotBackendSelectorTest, CuDnnRefusalWithNoFallbackExpands) {
  // With Triton off (the default), cuDNN is the only candidate on CUDA, so a
  // refusal leaves nothing and the ragged-dot is expanded.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNonContractingHlo));
  ASSERT_OK(RaggedDotBackendSelector(
                se::CudaComputeCapability::Hopper(),
                kMinCudnnVersionForRaggedDotFusion,
                se::SemanticVersion{12, 8, 0},
                [](const HloInstruction*) { return Decision::Forbid("no"); })
                .Run(module.get())
                .status());
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_EXPAND);
}

TEST_F(RaggedDotBackendSelectorTest, DefaultFlagsOnCuda) {
  // Default flags: cuDNN if the probe allows it, otherwise expand.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNonContractingHlo));
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(se::CudaComputeCapability::Hopper(),
                                     kMinCudnnVersionForRaggedDotFusion,
                                     se::SemanticVersion{12, 8, 0},
                                     AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_CUDNN);
}

TEST_F(RaggedDotBackendSelectorTest, DefaultFlagsOnGfx942) {
  // Default flags: hipBLASLt for the dtypes it handles, otherwise expand since
  // Triton is off.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNonContractingHlo));
  ASSERT_OK(RaggedDotBackendSelector(Gfx942()).Run(module.get()).status());
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_GPUBLASLT);

  ASSERT_OK_AND_ASSIGN(module, ParseAndReturnVerifiedModule(R"(
      HloModule m

      ENTRY main {
        p0 = f32[64,9]{1,0} parameter(0)
        p1 = f32[2,9,8]{2,1,0} parameter(1)
        p2 = s64[2]{0} parameter(2)
        ROOT rd = f32[64,8]{1,0} ragged-dot(p0, p1, p2),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      })"));
  ASSERT_OK(RaggedDotBackendSelector(Gfx942()).Run(module.get()).status());
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_EXPAND);
}

TEST_F(RaggedDotBackendSelectorTest, EachFlagGatesItsBackend) {
  struct TestCase {
    void (DebugOptions::*disable)(bool);
    se::GpuComputeCapability cc;
    RaggedDotBackend expected;
  };
  const TestCase cases[] = {
      {&DebugOptions::set_xla_gpu_experimental_use_ragged_dot_fusion,
       se::CudaComputeCapability::Hopper(), RAGGED_DOT_BACKEND_TRITON},
      {&DebugOptions::set_xla_gpu_experimental_use_ragged_dot_grouped_gemm,
       Gfx942(), RAGGED_DOT_BACKEND_TRITON},
      // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
      {&DebugOptions::set_xla_gpu_enable_cublaslt, Gfx942(),
       RAGGED_DOT_BACKEND_TRITON},
      {&DebugOptions::set_xla_gpu_experimental_triton_ragged_dot, Gfx942(),
       RAGGED_DOT_BACKEND_GPUBLASLT},
  };
  for (const TestCase& tc : cases) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseWithAllBackends(kNonContractingHlo));
    (module->mutable_config().mutable_debug_options().*tc.disable)(false);
    int calls = 0;
    ASSERT_OK(RaggedDotBackendSelector(
                  tc.cc, kMinCudnnVersionForRaggedDotFusion,
                  se::SemanticVersion{12, 8, 0}, AllowCuDnn(&calls))
                  .Run(module.get())
                  .status());
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(BackendOfRoot(*module), tc.expected);
  }
}

TEST_F(RaggedDotBackendSelectorTest, GpuBlasLtOutranksTritonOnGfx942) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  // cuDNN is not a candidate on ROCm, so the probe is never consulted.
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(
                Gfx942(), kMinCudnnVersionForRaggedDotFusion,
                se::SemanticVersion{12, 8, 0}, AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_GPUBLASLT);
}

TEST_F(RaggedDotBackendSelectorTest, Gfx950Bf16FallsThroughToTriton) {
  // hipBLASLt grouped matmul only handles f16 on gfx950, so bf16 falls through
  // to Triton.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  ASSERT_OK(RaggedDotBackendSelector(
                se::GpuComputeCapability(se::RocmComputeCapability("gfx950")))
                .Run(module.get())
                .status());
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_TRITON);
}

TEST_F(RaggedDotBackendSelectorTest, NoBackendClaimsUnsupportedElementType) {
  // s8 reaches neither cuDNN (f16/bf16 only), hipBLASLt nor the XTile emitter.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(R"(
      HloModule m

      ENTRY entry {
        lhs = s8[64,9] parameter(0)
        rhs = s8[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = s8[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  int calls = 0;
  ASSERT_OK(RaggedDotBackendSelector(se::CudaComputeCapability::Hopper(),
                                     kMinCudnnVersionForRaggedDotFusion,
                                     se::SemanticVersion{12, 8, 0},
                                     AllowCuDnn(&calls))
                .Run(module.get())
                .status());
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_EXPAND);
}

TEST_F(RaggedDotBackendSelectorTest, WgradCuDnnGate) {
  // The wgrad flavor needs a newer cuDNN, CUDA 13.3 and SM90..SM119; when the
  // gate fails, the probe is not consulted and Triton takes over.
  struct TestCase {
    se::GpuComputeCapability cc;
    se::dnn::VersionInfo cudnn;
    se::SemanticVersion toolkit;
    bool cudnn_claims;
  };
  const TestCase cases[] = {
      {se::CudaComputeCapability::Hopper(),
       kMinCudnnVersionForRaggedDotWgradFusion,
       kMinCudaToolkitVersionForRaggedDotWgradFusion, true},
      {se::CudaComputeCapability::Blackwell(),
       se::dnn::VersionInfo{9, 25, 1},
       {13, 3, 0},
       true},
      {se::CudaComputeCapability::Hopper(),
       se::dnn::VersionInfo{9, 25, 1},
       {13, 2, 0},
       false},
      {se::CudaComputeCapability::Hopper(),
       se::dnn::VersionInfo{9, 23, 0},
       {13, 3, 0},
       false},
      {se::CudaComputeCapability::Ampere(),
       se::dnn::VersionInfo{9, 25, 1},
       {13, 3, 0},
       false},
      {se::CudaComputeCapability{se::CudaComputeCapability::kBlackwell_12, 0},
       se::dnn::VersionInfo{9, 25, 1},
       {13, 3, 0},
       false},
  };
  for (const TestCase& tc : cases) {
    EXPECT_EQ(SupportsCudnnRaggedDotWgrad(tc.cc, tc.cudnn, tc.toolkit),
              tc.cudnn_claims);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseWithAllBackends(kWgradHlo));
    int calls = 0;
    ASSERT_OK(RaggedDotBackendSelector(tc.cc, tc.cudnn, tc.toolkit,
                                       AllowCuDnn(&calls))
                  .Run(module.get())
                  .status());
    EXPECT_EQ(calls, tc.cudnn_claims ? 1 : 0);
    EXPECT_EQ(BackendOfRoot(*module), tc.cudnn_claims
                                          ? RAGGED_DOT_BACKEND_CUDNN
                                          : RAGGED_DOT_BACKEND_TRITON);
  }
  EXPECT_FALSE(SupportsCudnnRaggedDotWgrad(
      Gfx942(), se::dnn::VersionInfo{9, 25, 1}, {13, 3, 0}));
}

TEST_F(RaggedDotBackendSelectorTest, RerunIsANoOp) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  RaggedDotBackendSelector selector(Gfx942());
  ASSERT_OK_AND_ASSIGN(bool changed, selector.Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK_AND_ASSIGN(changed, selector.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(RaggedDotBackendSelectorTest, NoRaggedDotIsANoOp) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
      HloModule m

      ENTRY main {
        p0 = bf16[64,9]{1,0} parameter(0)
        p1 = bf16[9,8]{1,0} parameter(1)
        ROOT dot = bf16[64,8]{1,0} dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
      })"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RaggedDotBackendSelector(Gfx942()).Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(RaggedDotBackendSelectorTest, StaleAnnotationIsOverwritten) {
  // E.g. HLO loaded from a dump made under a different configuration.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  ASSERT_OK(SetRaggedDotBackend(module->entry_computation()->root_instruction(),
                                RAGGED_DOT_BACKEND_TRITON));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RaggedDotBackendSelector(Gfx942()).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(BackendOfRoot(*module), RAGGED_DOT_BACKEND_GPUBLASLT);
}

TEST_F(RaggedDotBackendSelectorTest, AnnotatesEveryRaggedDot) {
  // Each ragged-dot gets its own decision, in nested computations too.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(R"(
      HloModule m

      callee {
        a = bf16[64,9]{1,0} parameter(0)
        b = bf16[2,9,8]{2,1,0} parameter(1)
        g = s64[2]{0} parameter(2)
        ROOT nested = bf16[64,8]{1,0} ragged-dot(a, b, g),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }

      ENTRY main {
        p0 = bf16[64,9]{1,0} parameter(0)
        p1 = bf16[2,9,8]{2,1,0} parameter(1)
        p2 = s64[2]{0} parameter(2)
        q0 = s8[64,9]{1,0} parameter(3)
        q1 = s8[2,9,8]{2,1,0} parameter(4)
        claimed = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
        unclaimed = s8[64,8]{1,0} ragged-dot(q0, q1, p2),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
        called = bf16[64,8]{1,0} call(p0, p1, p2), to_apply=callee
        ROOT t = (bf16[64,8]{1,0}, s8[64,8]{1,0}, bf16[64,8]{1,0})
            tuple(claimed, unclaimed, called)
      })"));
  ASSERT_OK(RaggedDotBackendSelector(Gfx942()).Run(module.get()).status());
  EXPECT_EQ(GetRaggedDotBackend(*FindInstruction(module.get(), "claimed")),
            RAGGED_DOT_BACKEND_GPUBLASLT);
  EXPECT_EQ(GetRaggedDotBackend(*FindInstruction(module.get(), "unclaimed")),
            RAGGED_DOT_BACKEND_EXPAND);
  EXPECT_EQ(GetRaggedDotBackend(*FindInstruction(module.get(), "nested")),
            RAGGED_DOT_BACKEND_GPUBLASLT);
}

TEST_F(RaggedDotBackendSelectorTest, AnnotationSurvivesCloning) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(kNonContractingHlo));
  ASSERT_OK(RaggedDotBackendSelector(Gfx942()).Run(module.get()).status());
  HloInstruction* root = module->entry_computation()->root_instruction();
  std::unique_ptr<HloInstruction> clone =
      root->CloneWithNewOperands(root->shape(), root->operands());
  EXPECT_EQ(GetRaggedDotBackend(*clone), RAGGED_DOT_BACKEND_GPUBLASLT);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
