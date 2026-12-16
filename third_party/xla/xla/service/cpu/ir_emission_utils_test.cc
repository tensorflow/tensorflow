/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/service/cpu/ir_emission_utils.h"

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/cpu/codegen/device_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/service/cpu/target_machine_features_stub.h"

namespace xla {
namespace {

constexpr cpu::DeviceSpec kFullAtomics = {
    /*max_atomic_store_bit_width=*/128,
    /*max_atomic_rmw_bit_width=*/128,
};

int64_t EvalEffectiveWorkGroups(const HloModule& module,
                                const cpu::DeviceSpec& spec = kFullAtomics) {
  const auto* fusion = Cast<HloFusionInstruction>(
      module.entry_computation()->root_instruction());
  return cpu::GetCpuScatterEffectiveWorkGroups(*fusion, spec);
}

std::string Make1DScatterHlo(absl::string_view elem_type, int64_t num_updates,
                             absl::string_view backend_config,
                             absl::string_view reducer_body, bool unique) {
  return absl::Substitute(
      R"hlo(
    HloModule scatter
    reducer {
      lhs = $0[] parameter(0)
      rhs = $0[] parameter(1)
      $3
    }
    scatter_comp {
      op = $0[32]{0} parameter(0)
      idx = s32[$1,1]{1,0} parameter(1)
      upd = $0[$1,1]{1,0} parameter(2)
      ROOT res = $0[32]{0} scatter(op, idx, upd),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        to_apply=reducer$4
    }
    ENTRY main {
      p0 = $0[32]{0} parameter(0)
      c0 = $0[32]{0} copy(p0)
      p1 = s32[$1,1]{1,0} parameter(1)
      p2 = $0[$1,1]{1,0} parameter(2)
      ROOT f = $0[32]{0} fusion(c0, p1, p2), kind=kLoop, calls=scatter_comp$2
    }
  )hlo",
      elem_type, num_updates, backend_config, reducer_body,
      unique ? ", unique_indices=true" : "");
}

using IrEmitterTest = HloHardwareIndependentTestBase;

TEST_F(IrEmitterTest, ConvWithZeroSizedKernelNotImplementedAsEigen) {
  const char* const hlo_string = R"(
HloModule ModuleWithConv

ENTRY Conv {
  input = f32[32,50,28,28]{3,2,1,0} parameter(0)
  kernel = f32[50,0,5,5]{3,2,1,0} parameter(1)
  ROOT convolution = f32[32,0,24,24]{3,2,1,0} convolution(input, kernel),
    window={size=5x5},
    dim_labels=bf01_io01->bf01
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloComputation* entry_computation = module->entry_computation();

  HloInstruction* conv_instr = entry_computation->root_instruction();
  cpu::TargetMachineFeaturesStub target_machine_features(
      [](int64_t shape_size) {
        return cpu::TargetMachineFeatures::kEigenExpectedTensorAlignment;
      });
  EXPECT_FALSE(cpu::PotentiallyImplementedAsEigenConvolution(
      *conv_instr, target_machine_features));
}

TEST_F(IrEmitterTest, ScatterWorkGroupClampingAndShapeGuards) {
  auto effective = [&](int64_t num_updates,
                       absl::string_view config) -> absl::StatusOr<int64_t> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(Make1DScatterHlo(
                         "s32", num_updates, config,
                         "ROOT r = s32[] add(lhs, rhs)", /*unique=*/false)));
    return EvalEffectiveWorkGroups(*module);
  };

  EXPECT_THAT(effective(16, ""), absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      effective(0, R"(, backend_config={"outer_dimension_partitions":["4"]})"),
      absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(
      effective(1, R"(, backend_config={"outer_dimension_partitions":["4"]})"),
      absl_testing::IsOkAndHolds(1));
  // 5 updates across 4 requested -> chunk 2 -> 3 active workgroups.
  EXPECT_THAT(
      effective(5, R"(, backend_config={"outer_dimension_partitions":["4"]})"),
      absl_testing::IsOkAndHolds(3));
  EXPECT_THAT(
      effective(16,
                R"(, backend_config={"outer_dimension_partitions":["2","3"]})"),
      absl_testing::IsOkAndHolds(6));
  // Non positive partitions clamp to 1, including after product overflow.
  EXPECT_THAT(
      effective(16,
                R"(, backend_config={"outer_dimension_partitions":["4","0"]})"),
      absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(effective(7, R"(, backend_config={"outer_dimension_partitions":)"
                           R"(["4294967296","4294967296"]})"),
              absl_testing::IsOkAndHolds(7));
  EXPECT_THAT(effective(7, R"(, backend_config={"outer_dimension_partitions":)"
                           R"(["4294967296","4294967296","0"]})"),
              absl_testing::IsOkAndHolds(1));

  // Variadic requires unique_indices; non simplified layout clamps to 1.
  for (bool unique : {false, true}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                         ParseAndReturnVerifiedModule(absl::Substitute(
                             R"hlo(
      HloModule variadic
      red {
        a0 = f32[] parameter(0)
        a1 = c128[] parameter(1)
        b0 = f32[] parameter(2)
        b1 = c128[] parameter(3)
        ROOT t = (f32[], c128[]) tuple(b0, b1)
      }
      sc {
        op0 = f32[16]{0} parameter(0)
        op1 = c128[16]{0} parameter(1)
        idx = s32[8,1]{1,0} parameter(2)
        upd0 = f32[8,1]{1,0} parameter(3)
        upd1 = c128[8,1]{1,0} parameter(4)
        ROOT r = (f32[16]{0}, c128[16]{0}) scatter(op0, op1, idx, upd0, upd1),
          update_window_dims={1}, inserted_window_dims={},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1,
          unique_indices=$0, to_apply=red
      }
      ENTRY main {
        p0 = f32[16]{0} parameter(0)
        p1 = c128[16]{0} parameter(1)
        c0 = f32[16]{0} copy(p0)
        c1 = c128[16]{0} copy(p1)
        p2 = s32[8,1]{1,0} parameter(2)
        p3 = f32[8,1]{1,0} parameter(3)
        p4 = c128[8,1]{1,0} parameter(4)
        ROOT f = (f32[16]{0}, c128[16]{0}) fusion(c0, c1, p2, p3, p4),
          kind=kLoop, calls=sc,
          backend_config={"outer_dimension_partitions":["4"]}
      })hlo",
                             unique ? "true" : "false")));
    EXPECT_EQ(EvalEffectiveWorkGroups(*mod, cpu::DeviceSpec{}), unique ? 4 : 1);
  }
}

TEST_F(IrEmitterTest, ScatterAtomicBitWidthGating) {
  constexpr absl::string_view kPart4 =
      R"(, backend_config={"outer_dimension_partitions":["4"]})";
  auto eval = [&](absl::string_view ty, absl::string_view op, bool unique,
                  cpu::DeviceSpec spec) -> absl::StatusOr<int64_t> {
    const std::string body =
        op == "overwrite"
            ? absl::Substitute("ROOT r = $0[] copy(rhs)", ty)
            : (op == "identity"
                   ? absl::Substitute("ROOT r = $0[] copy(lhs)", ty)
                   : absl::Substitute("ROOT r = $0[] $1(lhs, rhs)", ty, op));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> mod,
                     ParseAndReturnVerifiedModule(
                         Make1DScatterHlo(ty, 16, kPart4, body, unique)));
    return EvalEffectiveWorkGroups(*mod, spec);
  };

  // Packed sub byte operands clamp to 1 even with unique_indices.
  for (absl::string_view sub : {"s2", "u2", "s4", "u4", "f4e2m1fn"}) {
    EXPECT_THAT(eval(sub, "overwrite", /*unique=*/true, kFullAtomics),
                absl_testing::IsOkAndHolds(1))
        << sub;
  }

  // Default disabled spec allows unique scatters and clamps non unique ones.
  EXPECT_THAT(eval("c128", "add", /*unique=*/true, cpu::DeviceSpec{}),
              absl_testing::IsOkAndHolds(4));
  EXPECT_THAT(eval("s32", "add", /*unique=*/false, cpu::DeviceSpec{}),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("f32", "overwrite", /*unique=*/false, cpu::DeviceSpec{}),
              absl_testing::IsOkAndHolds(1));

  // Store only specs allow direct overwrites up to max_atomic_store_bit_width
  // and reject RMW, identity reducers, and CAS backed 6 bit float overwrites.
  constexpr cpu::DeviceSpec kStore64{64, 0};
  constexpr cpu::DeviceSpec kStore128{128, 0};
  for (absl::string_view ty : {"pred", "f8e5m2", "bf16", "f32", "f64", "c64"}) {
    EXPECT_THAT(eval(ty, "overwrite", false, kStore64),
                absl_testing::IsOkAndHolds(4))
        << ty;
  }
  EXPECT_THAT(eval("c128", "overwrite", false, kStore64),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("c128", "overwrite", false, kStore128),
              absl_testing::IsOkAndHolds(4));
  EXPECT_THAT(eval("s32", "add", false, kStore128),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("f32", "identity", false, kStore128),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("f6e2m3fn", "overwrite", false, kStore128),
              absl_testing::IsOkAndHolds(1));

  // RMW bit widths: {64, 128} allows c128 RMW without allowing c128 overwrite
  // (no cmpxchg fallback for overwrite); {32, 32} allows 32 bit and rejects 64.
  constexpr cpu::DeviceSpec kStore64Rmw128{64, 128};
  EXPECT_THAT(eval("c128", "add", false, kStore64Rmw128),
              absl_testing::IsOkAndHolds(4));
  EXPECT_THAT(eval("c128", "overwrite", false, kStore64Rmw128),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("c128", "add", false, cpu::DeviceSpec{64, 64}),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(eval("s32", "add", false, cpu::DeviceSpec{32, 32}),
              absl_testing::IsOkAndHolds(4));
  EXPECT_THAT(eval("s64", "add", false, cpu::DeviceSpec{32, 32}),
              absl_testing::IsOkAndHolds(1));
}

}  // namespace
}  // namespace xla
