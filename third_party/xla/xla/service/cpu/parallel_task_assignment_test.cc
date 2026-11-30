/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/service/cpu/parallel_task_assignment.h"

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/service/cpu/backend_config.pb.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/cpu_options.h"
#include "xla/service/cpu/target_machine_features_stub.h"
#include "xla/service/hlo_cost_analysis.h"

namespace xla {
namespace {

class ParallelTaskAssignmentTest : public HloHardwareIndependentTestBase {
 protected:
  // Use any value larger than 2 since we only test whether a module is
  // parallelized or not
  const int max_parallelism_ = 10;

  cpu::TargetMachineFeaturesStub target_machine_features_;

  ParallelTaskAssignmentTest()
      : target_machine_features_([](int64_t shape_size) {
          return cpu::TargetMachineFeatures::kEigenExpectedTensorAlignment;
        }) {}

  absl::StatusOr<bool> RunParallelTaskAssigner(HloModule* module) {
    return cpu::ParallelTaskAssigner(max_parallelism_, shape_size_func_,
                                     &target_machine_features_)
        .Run(module);
  }

  const HloCostAnalysis::ShapeSizeFunction shape_size_func_ =
      cpu::CpuExecutable::ShapeSizeBytes;
};

TEST_F(ParallelTaskAssignmentTest, ReduceWindowParallelized) {
  constexpr char hlo_string[] = R"(
  HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY e {
      p0 = f32[512,256] parameter(0)
      p1 = f32[] parameter(1)
      ROOT reduce-window = f32[16,256] reduce-window(p0, p1),
          window={size=32x1 stride=32x1}, to_apply=add
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);

  auto* reduce_window = FindInstruction(m.get(), HloOpcode::kReduceWindow);
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       reduce_window->backend_config<cpu::BackendConfig>());
  EXPECT_EQ(backend_config.outer_dimension_partitions_size(), 1);
  EXPECT_EQ(backend_config.outer_dimension_partitions(0), 2);
}

TEST_F(ParallelTaskAssignmentTest, DotOperationNotParallelized) {
  const std::string hlo_string = R"(
    HloModule TestTaskParallel_Dot
    ENTRY Dot {
      dot_lhs = f32[196614,2]{1,0} parameter(0)
      dot_rhs = f32[2,1]{1,0} parameter(1)
      ROOT dot = f32[196614,1]{1,0} dot(dot_lhs, dot_rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest,
       FusedComputationWithDotOperationNotParallelized) {
  const std::string hlo_string = R"(
    HloModule TestTaskParallel_DotNestedInFusedComp
    fused_computation.0 {
      parameter.0 = f32[196614,2]{1,0} parameter(0)
      parameter.0.1 = f32[2,1]{1,0} parameter(1)
      parameter.0.2 = f32[196614,1]{1,0} parameter(2)
      dot.0 = f32[196614,1]{1,0} dot(parameter.0, parameter.0.1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT add.0 = f32[196614,1]{1,0} add(dot.0, parameter.0.2)

    }
    ENTRY DotNestedInFusedComp {
      parameter = f32[196614,2]{1,0} parameter(0)
      parameter.1 = f32[2,1]{1,0} parameter(1)
      parameter.2 = f32[196614,1]{1,0} parameter(2)
      ROOT fusion = f32[196614,1]{1,0} fusion(parameter, parameter.1,
        parameter.2), kind=kOutput, calls=fused_computation.0
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, RngOperationNotParallelized) {
  const std::string hlo_string = R"(
    HloModule TestTaskParallel_rng
    ENTRY Rng {
      src0 = f32[] parameter(0)
      src1 = f32[] parameter(1)
      ROOT rng0 = f32[1234567,2]{1,0} rng(f32[] src0, f32[] src1),
      distribution=rng_uniform
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, InfeedOutfeedOperationNotParallelized) {
  const std::string hlo_string = R"(
    HloModule TestTaskParallel_infeed_outfeed
    ENTRY InfeedOutfeed {
      token0 = token[] after-all()
      infeed0 = (u32[12345678,2]{1,0}, token[]) infeed(token0)
      infeed0.data = u32[12345678,2]{1,0} get-tuple-element((u32[12345678,2]{1,0}, token[]) infeed0), index=0
      ROOT outfeed0 = token[] outfeed(infeed0.data, token0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, InPlaceDynamicUpdateSliceNotParallelized) {
  // A dynamic-update-slice within a while loop.  This construction is an easy
  // way to make a DUS which can be run "in-place" (i.e. the input and output
  // are the same buffer, and running the DUS only writes to the updated
  // elements).
  const std::string hlo_string = R"(
  HloModule test

  body {
    zero = s32[] constant(0)
    one = s32[] constant(1)
    ten = s32[] constant(10)
    loop_carry = (s32[], u32[1,100], u32[10000,100]) parameter(0)
    i = s32[] get-tuple-element(loop_carry), index=0
    i_plus_ten = s32[] add(i, ten)
    update = u32[1,100] get-tuple-element(loop_carry), index=1
    data = u32[10000,100] get-tuple-element(loop_carry), index=2
    new_data = u32[10000,100] dynamic-update-slice(data, update, i_plus_ten, zero)
    new_i = s32[] add(i, one)
    ROOT tuple = (s32[], u32[1,100], u32[10000,100]) tuple(new_i, update, new_data)
  }

  cond {
    loop_carry = (s32[], u32[1,100], u32[10000,100]) parameter(0)
    two = s32[] constant(2)
    i = s32[] get-tuple-element(loop_carry), index=0
    ROOT less-than = pred[] compare(i, two), direction=LT
  }

  ENTRY test {
    zero = s32[] constant(0)
    initial_i = s32[] parameter(0)
    update = u32[1,100] parameter(1)
    data = u32[10000,100] parameter(2)
    tuple = (s32[], u32[1,100], u32[10000,100]) tuple(initial_i, update, data)
    ROOT while = (s32[], u32[1,100], u32[10000,100]) while(tuple), condition=cond, body=body
  }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, AllReduceNotParallelized) {
  constexpr char hlo_string[] = R"(
  HloModule TestTaskParallel_allreduce
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY CRS {
      input = f32[1234567] parameter(0)
      ROOT crs = f32[1234567] all-reduce(input), replica_groups={}, to_apply=add
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, ConstantNotParallelized) {
  constexpr char hlo_string[] = R"(
  HloModule TestTaskParallel_constant
    ENTRY const {
      ROOT constant = f32[1234567] constant({...})
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, CustomFusionUnchanged) {
  constexpr absl::string_view hlo_string = R"(
HloModule jit_ynn_bin_ops

fused_computation (matrix_a: f32[1000,1000], matrix_b: f32[1000,1000]) -> f32[1000,1000] {
  matrix_a = f32[1000,1000] parameter(0)
  matrix_b = f32[1000,1000] parameter(1)
  add_result = f32[1000,1000] add(matrix_a, matrix_b)
  subtract_result = f32[1000,1000] subtract(matrix_a, matrix_b)
  ROOT multiply_result = f32[1000,1000] multiply(add_result, subtract_result)
}

ENTRY main (input_x: f32[1000,1000], input_y: f32[1000,1000]) -> f32[1000,1000] {
  input_x = f32[1000,1000] parameter(0)
  input_y = f32[1000,1000] parameter(1)
  ROOT fused_result = f32[1000,1000] fusion(input_x, input_y), kind=kCustom, calls=fused_computation, backend_config={"outer_dimension_partitions":[],"fusion_config":{"kind":"__ynn_fusion"}}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, NestedTupleParallelized) {
  constexpr absl::string_view hlo_string = R"(
HloModule nested_tuple

fused_computation (lhs: f32[1000,1000], rhs: f32[1000,1000]) -> ((f32[1000,1000], f32[1000,1000])) {
  lhs = f32[1000,1000] parameter(0)
  rhs = f32[1000,1000] parameter(1)
  add_result = f32[1000,1000] add(lhs, rhs)
  subtract_result = f32[1000,1000] subtract(lhs, rhs)
  tuple_0 = (f32[1000,1000], f32[1000,1000]) tuple(add_result, subtract_result)
  ROOT tuple_result = ((f32[1000,1000], f32[1000,1000])) tuple(tuple_0)
}

ENTRY main (lhs: f32[1000,1000], rhs: f32[1000,1000]) -> ((f32[1000,1000], f32[1000,1000])) {
  lhs = f32[1000,1000] parameter(0)
  rhs = f32[1000,1000] parameter(1)
  ROOT fused_result = ((f32[1000,1000], f32[1000,1000])) fusion(lhs, rhs), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
}

TEST_F(ParallelTaskAssignmentTest, SkipsScatterLoopFusion) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule scatter_fusion
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    scatter_comp {
      operand = f32[1048576]{0} parameter(0)
      indices = s32[262144,1]{1,0} parameter(1)
      updates = f32[262144,1]{1,0} parameter(2)
      ROOT res = f32[1048576]{0} scatter(operand, indices, updates),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add
    }
    ENTRY main {
      p0 = f32[1048576]{0} parameter(0)
      p1 = s32[262144,1]{1,0} parameter(1)
      p2 = f32[262144,1]{1,0} parameter(2)
      ROOT wrapped_scatter = f32[1048576]{0} fusion(p0, p1, p2),
        kind=kLoop, calls=scatter_comp
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, WrappedSmallGemmFusionsNotParallelized) {
  static constexpr absl::string_view kSmallGemmCases[] = {
      R"hlo(
      HloModule m
      wrapped_dot {
        lhs = f32[32,128] parameter(0)
        rhs = f32[128,128] parameter(1)
        ROOT dot = f32[32,128] dot(lhs, rhs),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
      }
      ENTRY main {
        p0 = f32[32,128] parameter(0)
        p1 = f32[128,128] parameter(1)
        ROOT fusion = f32[32,128] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
      }
      )hlo",
      R"hlo(
      HloModule m
      wrapped_dot {
        lhs = f32[4,32,32] parameter(0)
        rhs = f32[4,32,32] parameter(1)
        ROOT dot = f32[4,32,32] dot(lhs, rhs),
          lhs_batch_dims={0}, rhs_batch_dims={0},
          lhs_contracting_dims={2}, rhs_contracting_dims={1}
      }
      ENTRY main {
        p0 = f32[4,32,32] parameter(0)
        p1 = f32[4,32,32] parameter(1)
        ROOT fusion = f32[4,32,32] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
      }
      )hlo",
  };
  for (absl::string_view hlo_string : kSmallGemmCases) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                         ParseAndReturnVerifiedModule(hlo_string));
    ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
    EXPECT_FALSE(changed) << hlo_string;
  }
}

TEST_F(ParallelTaskAssignmentTest,
       WrappedLargeBatchedGemmFusionParallelizedAcrossBatch) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[4,256,256] parameter(0)
      rhs = f32[4,256,256] parameter(1)
      ROOT dot = f32[4,256,256] dot(lhs, rhs),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f32[4,256,256] parameter(0)
      p1 = f32[4,256,256] parameter(1)
      ROOT fusion = f32[4,256,256] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* fusion = m->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<cpu::BackendConfig>());
  ASSERT_EQ(backend_config.outer_dimension_partitions_size(), 1);
  EXPECT_EQ(backend_config.outer_dimension_partitions(0), 4);
}

TEST_F(ParallelTaskAssignmentTest, WrappedSmallGemvFusionNotParallelized) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[64,32] parameter(0)
      rhs = f32[32] parameter(1)
      ROOT dot = f32[64] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[64,32] parameter(0)
      p1 = f32[32] parameter(1)
      ROOT fusion = f32[64] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ParallelTaskAssignmentTest, WrappedLargeGemvFusionCappedAtEightTasks) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[1,64] parameter(0)
      rhs = f32[64,262144] parameter(1)
      ROOT dot = f32[1,262144] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[1,64] parameter(0)
      p1 = f32[64,262144] parameter(1)
      ROOT fusion = f32[1,262144] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* fusion = m->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<cpu::BackendConfig>());
  ASSERT_EQ(backend_config.outer_dimension_partitions_size(), 2);
  EXPECT_EQ(backend_config.outer_dimension_partitions(0), 1);
  EXPECT_EQ(backend_config.outer_dimension_partitions(1), 8);
}

TEST_F(ParallelTaskAssignmentTest, WrappedMediumGemvFusionParallelized) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[3616,192] parameter(0)
      rhs = f32[192,1] parameter(1)
      ROOT dot = f32[3616,1] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[3616,192] parameter(0)
      p1 = f32[192,1] parameter(1)
      ROOT fusion = f32[3616,1] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* fusion = m->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<cpu::BackendConfig>());
  ASSERT_EQ(backend_config.outer_dimension_partitions_size(), 1);
  EXPECT_GE(backend_config.outer_dimension_partitions(0), 6);
  EXPECT_LE(backend_config.outer_dimension_partitions(0), 8);
}

TEST_F(ParallelTaskAssignmentTest,
       WrappedBatchedLargeGemvParallelizedAcrossBatchAndInner) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[2,262144,64] parameter(0)
      rhs = f32[2,64] parameter(1)
      ROOT dot = f32[2,262144] dot(lhs, rhs),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f32[2,262144,64] parameter(0)
      p1 = f32[2,64] parameter(1)
      ROOT fusion = f32[2,262144] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* fusion = m->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<cpu::BackendConfig>());
  ASSERT_EQ(backend_config.outer_dimension_partitions_size(), 2);
  EXPECT_EQ(backend_config.outer_dimension_partitions(0) *
                backend_config.outer_dimension_partitions(1),
            max_parallelism_);
}

TEST_F(ParallelTaskAssignmentTest, WrappedLargeNonTiledGemmStillUsesCostModel) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = s8[512,512] parameter(0)
      rhs = s8[512,512] parameter(1)
      ROOT dot = s8[512,512] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = s8[512,512] parameter(0)
      p1 = s8[512,512] parameter(1)
      ROOT fusion = s8[512,512] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
}

TEST_F(ParallelTaskAssignmentTest,
       WrappedDotUsesCostModelWhenTiledEmitterDisabled) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[32,128] parameter(0)
      rhs = f32[128,128] parameter(1)
      ROOT dot = f32[32,128] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[32,128] parameter(0)
      p1 = f32[128,128] parameter(1)
      ROOT fusion = f32[32,128] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  m->mutable_config()
      .mutable_debug_options()
      .mutable_xla_backend_extra_options()
      ->emplace(std::string(cpu::options::kDisableTiledEmitter), "");
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
}

TEST_F(ParallelTaskAssignmentTest,
       WrappedDotWithNonDefaultPrecisionUsesCostModel) {
  constexpr absl::string_view hlo_string = R"hlo(
    HloModule m
    wrapped_dot {
      lhs = f32[32,128] parameter(0)
      rhs = f32[128,128] parameter(1)
      ROOT dot = f32[32,128] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        operand_precision={high,high}
    }
    ENTRY main {
      p0 = f32[32,128] parameter(0)
      p1 = f32[128,128] parameter(1)
      ROOT fusion = f32[32,128] fusion(p0, p1), kind=kLoop, calls=wrapped_dot
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, RunParallelTaskAssigner(m.get()));
  EXPECT_TRUE(changed);
}

}  // namespace
}  // namespace xla
