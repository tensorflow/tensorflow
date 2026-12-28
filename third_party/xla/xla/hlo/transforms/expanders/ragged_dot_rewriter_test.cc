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

#include "xla/hlo/transforms/expanders/ragged_dot_rewriter.h"

#include <memory>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;

constexpr absl::string_view kRaggedNonContractingModule = R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[2,9,8]{2,1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={1}, rhs_contracting_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";

class RaggedDotRewriterTest : public HloHardwareIndependentTestBase {
 protected:
  // Runs the rewriter; if `expected` is present, checks it with FileCheck on
  // the output, otherwise checks that the module has not changed.
  void CheckRaggedDotRewrite(absl::string_view hlo,
                             std::optional<absl::string_view> expected) {
    RunAndFilecheckHloRewrite(hlo, RaggedDotRewriter(), expected);
  }

  // Records `backend` on every ragged-dot, as RaggedDotBackendSelector does.
  absl::Status Annotate(HloModule& module, gpu::RaggedDotBackend backend) {
    for (HloInstruction* instr :
         module.entry_computation()->MakeInstructionPostOrder()) {
      if (instr->opcode() == HloOpcode::kRaggedDot) {
        ABSL_RETURN_IF_ERROR(gpu::SetRaggedDotBackend(instr, backend));
      }
    }
    return absl::OkStatus();
  }

  // Runs the rewriter on `kRaggedNonContractingModule` annotated with
  // `backend`, and returns whether it expanded the ragged-dot.
  absl::StatusOr<bool> RunWithBackend(gpu::RaggedDotBackend backend) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(kRaggedNonContractingModule));
    ABSL_RETURN_IF_ERROR(Annotate(*module, backend));
    return RaggedDotRewriter().Run(module.get());
  }
};

TEST_F(RaggedDotRewriterTest, ExpandsOnlyWhatNoBackendClaims) {
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_CUDNN),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_GPUBLASLT),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_TRITON),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_EXPAND),
              IsOkAndHolds(true));
}

TEST_F(RaggedDotRewriterTest, ExpandsUnannotatedRaggedDot) {
  // No annotation means RaggedDotBackendSelector did not run; expanding is the
  // lowering that always works.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kRaggedNonContractingModule));
  ASSERT_OK_AND_ASSIGN(bool changed, RaggedDotRewriter().Run(module.get()));
  EXPECT_TRUE(changed);
}

TEST_F(RaggedDotRewriterTest, DontDoAnythingIfNoRaggedDot) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4]{1,0} parameter(0)
    p1 = f32[64,4]{1,0} parameter(1)
    ROOT dot = f32[64]{0} dot(p0, p1), lhs_batch_dims={0},
                                       lhs_contracting_dims={1},
                                       rhs_batch_dims={0},
                                       rhs_contracting_dims={1}
  })",
                        std::nullopt);
}

TEST_F(RaggedDotRewriterTest, RaggedNonContracting) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[2,9,8]{2,1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={1}, rhs_contracting_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[64,8]{1,0}
  // CHECK-SAME: lhs_contracting_dims={0,2}, rhs_contracting_dims={0,1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithBatchDimensions) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[3,64,9]{2,1,0} parameter(0)
    p1 = bf16[3,2,9,8]{3,2,1,0} parameter(1)
    p2 = s64[3,2]{1,0} parameter(2)
    ROOT ragged-dot = bf16[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={1}, rhs_group_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[3,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithNonLeadingBatchDim) {
  // The batch dimension is not the leading one, so the group dimension the
  // expansion inserts shifts it.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,2,16]{2,1,0} parameter(0)
    p1 = f32[3,2,16,8]{3,2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[2,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={1}, rhs_batch_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: s32[64,3,2,16]{3,2,1,0} broadcast({{.*}}), dimensions={2,1}
  // CHECK: f32[64,3,2,16]{3,2,1,0} broadcast({{.*}}), dimensions={0,2,3}
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[2,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={2}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={1}, rhs_contracting_dims={0,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithFlatGroupSizes) {
  // group_sizes is a flat [G] shared by every batch element, rather than
  // carrying one row per batch element.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[3,64,16]{2,1,0} parameter(0)
    p1 = f32[3,2,16,8]{3,2,1,0} parameter(1)
    p2 = s32[2]{0} parameter(2)
    ROOT ragged-dot = f32[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={1}, rhs_group_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithExtraLhsDim) {
  // group_sizes ranges over the lhs non-contracting dimension outer to the
  // ragged one, not over a batch dimension.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,6,4]{2,1,0} parameter(0)
    p1 = f32[3,4,5]{2,1,0} parameter(1)
    p2 = s64[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[2,6,5]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={1},
                      lhs_ragged_dims={1}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[2,6,5]{2,1,0}
  // CHECK-SAME: lhs_contracting_dims={1,3}, rhs_contracting_dims={0,1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithExtraContractingDim) {
  // group_sizes ranges over the contracting dimension outer to the ragged
  // one, which the group dimension the expansion inserts shifts.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,3,5]{3,2,1,0} parameter(0)
    p1 = f32[2,7,3,5]{3,2,1,0} parameter(1)
    p2 = s64[2,3,4]{2,1,0} parameter(2)
    ROOT ragged-dot = f32[4,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2,3}, rhs_contracting_dims={2,3},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[4,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3,4},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={3,4}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContracting) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[11,5]{1,0} parameter(0)
    p1 = f32[5,7]{1,0} parameter(1)
    p2 = s32[3]{0} parameter(2)
    ROOT ragged-dot = f32[3,11,7]{2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={1},
                                      rhs_contracting_dims={0},
                                      lhs_ragged_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,11,7]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={2},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithBatchDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,5]{2,1,0} parameter(0)
    p1 = f32[2,5,7]{2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[3,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2},
                                      rhs_contracting_dims={1},
                                      lhs_batch_dims={0},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={2}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithBatchDimsAtDifferentPos) {
  // The lhs and the rhs hold the batch dimension group_sizes ranges over at
  // different positions.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[5,2,6]{2,1,0} parameter(0)
    p1 = f32[2,6,7]{2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[3,2,5,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2},
                                      rhs_contracting_dims={1},
                                      lhs_batch_dims={1},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={2}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,2,5,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,2}, lhs_contracting_dims={3},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithMultipleBatchDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,4,11,5]{3,2,1,0} parameter(0)
    p1 = f32[2,4,5,7]{3,2,1,0} parameter(1)
    p2 = s32[2,4,6]{2,1,0} parameter(2)
    ROOT ragged-dot = f32[6,2,4,11,7]{4,3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={3},
                                      rhs_contracting_dims={2},
                                      lhs_batch_dims={0,1},
                                      rhs_batch_dims={0,1},
                                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: f32[6,2,4,11,5]{4,3,2,1,0} transpose({{.*}}), dimensions={2,0,1,3,4}
  // CHECK: f32[6,2,4,5,7]{4,3,2,1,0} transpose({{.*}}), dimensions={2,0,1,3,4}
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[6,2,4,11,7]{4,3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1,2}, lhs_contracting_dims={4},
  // CHECK-SAME: rhs_batch_dims={0,1,2}, rhs_contracting_dims={3}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithMultipleContractingDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,3,5]{3,2,1,0} parameter(0)
    p1 = f32[2,7,3,5]{3,2,1,0} parameter(1)
    p2 = s32[6]{0} parameter(2)
    ROOT ragged-dot = f32[6,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2,3},
                                      rhs_contracting_dims={2,3},
                                      lhs_batch_dims={0},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[6,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3,4},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={3,4}
  )");
}

TEST_F(RaggedDotRewriterTest, BatchContracting) {
  // A ragged batch dimension needs no masking: the ragged-dot becomes a plain
  // dot on the original operands.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[3,64,9]{2,1,0} parameter(0)
    p1 = bf16[3,9,8]{2,1,0} parameter(1)
    p2 = s64[3]{0} parameter(2)
    ROOT ragged-dot = bf16[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={1},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={0}
  })",
                        R"(
  // CHECK-NOT: select
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[3,64,8]{2,1,0} dot(
  // CHECK-SAME: p0,
  // CHECK-SAME: p1)
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={2},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1}
  )");
}

}  // namespace
}  // namespace xla
