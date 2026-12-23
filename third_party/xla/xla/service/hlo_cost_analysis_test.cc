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

#include "xla/service/hlo_cost_analysis.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"
#include "xla/array4d.h"
#include "xla/client/client.h"
#include "xla/client/client_library.h"
#include "xla/client/local_client.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/builder/padding.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/literal_util.h"
#include "xla/service/service.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

// This test suite tests the HLO cost analysis by first building a computation
// using the client computation builder and running the HloCostAnalysis that
// returns the number of floating point and transcendental operations in the
// graph. We test both individual HLO operations as well as a mixed graph.
class HloCostAnalysisTest : public ::testing::Test {
 protected:
  HloCostAnalysisTest()
      : client_(ClientLibrary::LocalClientOrDie()),
        // Accessing service instance is required for the unit tests to enable
        // whitebox accesses to the user computation built from the client,
        // as shown in the BuildHloGraph functions below.
        service_(static_cast<Service*>(ClientLibrary::GetXlaService(
            static_cast<LocalClient*>(client_)->platform()))) {
    // Create a computation for a unary user function: x => exp(x + 0.5)
    {
      XlaBuilder builder("add_and_exp");
      auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x");
      auto half = ConstantR0<float>(&builder, 0.5);
      Exp(Add(x, half));
      auto computation_status = builder.Build();
      CHECK_OK(computation_status.status());
      add_and_exp_ = std::move(computation_status).value();
    }

    // Create a computation for a binary user function: (x, y) => x + y
    {
      XlaBuilder builder("add");
      auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x");
      auto y = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {}), "y");
      Add(x, y);
      auto computation_status = builder.Build();
      CHECK_OK(computation_status.status());
      add_ = std::move(computation_status).value();
    }

    // Create a computation for a sigmoid function: x => 1 / (1 + exp(-x))
    {
      XlaBuilder builder("sigmoid");
      auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x");
      auto one = ConstantR0<float>(&builder, 1.0);
      Div(one, Add(one, Exp(Neg(x))));
      auto computation_status = builder.Build();
      CHECK_OK(computation_status.status());
      sigmoid_ = std::move(computation_status).value();
    }

    // Create a computation for a binary max function: (x, y) => max (x, y)
    {
      XlaBuilder builder("max");
      auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x");
      auto y = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {}), "y");
      Max(x, y);
      auto computation_status = builder.Build();
      CHECK_OK(computation_status.status());
      max_ = std::move(computation_status).value();
    }

    // Create a computation for a binary GT function: (x, y) => x > y
    {
      XlaBuilder builder("gt");
      auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x");
      auto y = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {}), "y");
      Gt(x, y);
      auto computation_status = builder.Build();
      CHECK_OK(computation_status.status());
      gt_ = std::move(computation_status).value();
    }
  }

  // Build HLO graph from the given builder and return the HLO module.
  std::unique_ptr<HloModule> BuildHloGraph(XlaBuilder* builder) {
    auto computation_status = builder->Build();
    CHECK_OK(computation_status.status());
    auto computation = std::move(computation_status).value();
    auto config = HloModule::CreateModuleConfigFromProto(
                      computation.proto(), GetDebugOptionsFromFlags())
                      .value();
    return HloModule::CreateFromProto(computation.proto(), config).value();
  }

  Client* client_;
  Service* service_;

  // User computations used for higher order operations (e.g., Map, Reduce).
  XlaComputation add_;
  XlaComputation add_and_exp_;
  XlaComputation sigmoid_;
  XlaComputation max_;
  XlaComputation gt_;
};

TEST_F(HloCostAnalysisTest, MatrixMultiply) {
  XlaBuilder builder("matrix_multiply");
  auto lhs = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 5}), "lhs");
  auto rhs = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {5, 30}), "rhs");
  Dot(lhs, rhs);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Check the number of computations returned from the analysis (1500 FMAs).
  EXPECT_EQ(analysis.flop_count(), 2 * 10 * 30 * 5);

  EXPECT_EQ(analysis.transcendental_count(), 0);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 5 + 5 * 30 + 10 * 30));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 5);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 5 * 30);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10 * 30);
}

TEST_F(HloCostAnalysisTest, DotGeneral) {
  XlaBuilder builder("matrix_multiply");
  auto lhs =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 5, 5}), "lhs");
  auto rhs =
      Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {5, 5, 30}), "rhs");
  DotDimensionNumbers dnums;
  dnums.add_lhs_contracting_dimensions(1);
  dnums.add_lhs_contracting_dimensions(2);
  dnums.add_rhs_contracting_dimensions(0);
  dnums.add_rhs_contracting_dimensions(1);
  DotGeneral(lhs, rhs, dnums);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Check the number of computations returned from the analysis (1500 FMAs).
  EXPECT_EQ(analysis.flop_count(), 2 * 10 * 30 * 5 * 5);

  EXPECT_EQ(analysis.transcendental_count(), 0);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 5 * 5 + 5 * 5 * 30 + 10 * 30));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0),
            sizeof(float) * 10 * 5 * 5);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1),
            sizeof(float) * 5 * 5 * 30);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10 * 30);
}

TEST_F(HloCostAnalysisTest, DotGeneralOpcode) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
HloModule module
ENTRY entry {
  lhs = f8e4m3fn[10,64] parameter(0)
  rhs = f8e4m3fn[64,30] parameter(1)
  lhs_scale = f8e8m0fnu[10,2] parameter(2)
  ROOT dot = f32[10,30] dot-general(lhs, rhs, lhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    block_scaling_config={lhs={scale_idx=2}}
})"));
  HloCostAnalysis analysis;
  ASSERT_OK(module->entry_computation()->root_instruction()->Accept(&analysis));
  EXPECT_EQ(analysis.flop_count(), 2 * 10 * 30 * 64);
}

TEST_F(HloCostAnalysisTest, DotGeneral2) {
  XlaBuilder builder("matrix_multiply");
  auto lhs =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 5, 5}), "lhs");
  auto rhs =
      Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {5, 5, 30}), "rhs");
  DotDimensionNumbers dnums;
  dnums.add_lhs_contracting_dimensions(1);
  dnums.add_lhs_batch_dimensions(2);
  dnums.add_rhs_contracting_dimensions(0);
  dnums.add_rhs_batch_dimensions(1);
  DotGeneral(lhs, rhs, dnums);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Check the number of computations returned from the analysis (1500 FMAs).
  EXPECT_EQ(analysis.flop_count(), 2 * 10 * 30 * 5 * 5);

  EXPECT_EQ(analysis.transcendental_count(), 0);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 5 * 5 + 5 * 5 * 30 + 5 * 10 * 30));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0),
            sizeof(float) * 10 * 5 * 5);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1),
            sizeof(float) * 5 * 5 * 30);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 5 * 10 * 30);
}

TEST_F(HloCostAnalysisTest, DotGeneral3) {
  XlaBuilder builder("matrix_multiply");
  auto lhs = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 5}), "lhs");
  auto rhs = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {5, 30}), "rhs");
  DotDimensionNumbers dnums;
  DotGeneral(lhs, rhs, dnums);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Check the number of computations returned from the analysis (1500 FMAs).
  EXPECT_EQ(analysis.flop_count(), 2 * 10 * 30 * 5 * 5);

  EXPECT_EQ(analysis.transcendental_count(), 0);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 5 + 5 * 30 + 5 * 5 * 10 * 30));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 5);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 5 * 30);
  EXPECT_EQ(analysis.output_bytes_accessed(*root),
            sizeof(float) * 5 * 5 * 10 * 30);
}

TEST_F(HloCostAnalysisTest, Map) {
  XlaBuilder builder("map");
  auto input = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10}), "in");
  Map(&builder, {input}, add_and_exp_, {0});

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // add contributes to 10 flops and exp contributes to 10 transcendental ops.
  EXPECT_EQ(analysis.flop_count(), 10);
  EXPECT_EQ(analysis.transcendental_count(), 10);
  EXPECT_EQ(analysis.bytes_accessed(), 80);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10);
}

TEST_F(HloCostAnalysisTest, Convolution) {
  XlaBuilder builder("convolution");
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/10,
                                 /*x_dim=*/20}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/3,
                                 /*x_dim=*/3}),
      "kernel");
  Conv(input, kernel, {1, 1}, Padding::kValid);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Output shape is [1x1x8x18] and each output element requires (3x3)
  // FMAs and one FMA is 2 flops.
  EXPECT_EQ(analysis.flop_count(), 8 * 18 * 2 * 3 * 3);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 20 + 3 * 3 + 8 * 18));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 3 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 8 * 18);
}

TEST_F(HloCostAnalysisTest, ConvolutionSame) {
  XlaBuilder builder("convolution_same");
  const int iw = 3;
  const int ih = 3;
  const int kw = 3;
  const int kh = 3;
  const int ow = iw;
  const int oh = ih;
  const int sx = 1;
  const int sy = 1;
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/ih,
                                 /*x_dim=*/iw}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/kh,
                                 /*x_dim=*/kw}),
      "kernel");
  Conv(input, kernel, {sx, sy}, Padding::kSame);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Output shape is [1x1x3x3] with the following flops required for each
  // element:
  //    4 6 4
  //    6 9 6
  //    4 6 4
  // NOTE: This formula only works for the hard-coded dimensions for now.
  EXPECT_EQ(analysis.flop_count(), 2 * (4 + 6 + 4 + 6 + 9 + 6 + 4 + 6 + 4));

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (iw * ih + kw * kh + ow * oh));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * iw * ih);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * kw * kh);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * ow * oh);
}

TEST_F(HloCostAnalysisTest, ConvolutionExtreme) {
  XlaBuilder builder("convolution");
  constexpr int64_t kLarge = 512 * 1024;
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/kLarge}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/kLarge}),
      "kernel");
  ConvGeneralDilated(input, kernel, {kLarge - 1}, {{0, 0}}, {kLarge}, {1},
                     XlaBuilder::CreateDefaultConvDimensionNumbers(1));

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.flop_count(), 2 * kLarge);
}

TEST_F(HloCostAnalysisTest, ConvolutionExtreme2) {
  XlaBuilder builder("convolution");
  constexpr int64_t kLarge = 512 * 1024;
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/1}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/kLarge}),
      "kernel");
  ConvGeneralDilated(input, kernel, {1}, {{kLarge - 1, kLarge - 1}}, {1}, {1},
                     XlaBuilder::CreateDefaultConvDimensionNumbers(1));

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.flop_count(), 2 * kLarge);
}

TEST_F(HloCostAnalysisTest, ConvolutionWithFeatureGroup) {
  XlaBuilder builder("convolution");
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/120, /*y_dim=*/10,
                                 /*x_dim=*/20}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/120, /*z_dim=*/1, /*y_dim=*/3,
                                 /*x_dim=*/3}),
      "kernel");
  Conv(input, kernel, {1, 1}, Padding::kValid, /*feature_group_count=*/120);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Output shape is [1x120x8x18] and each output element requires (3x3)
  // FMAs and one FMA is 2 flops.
  EXPECT_EQ(analysis.flop_count(), 120 * 8 * 18 * 2 * 3 * 3);

  // Bytes accessed is sum of inputs and output.
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (120 * 10 * 20 + 120 * 3 * 3 + 120 * 8 * 18));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0),
            sizeof(float) * 120 * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1),
            sizeof(float) * 120 * 3 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*root),
            sizeof(float) * 120 * 8 * 18);
}

TEST_F(HloCostAnalysisTest, Reduce) {
  XlaBuilder builder("reduce");
  auto input =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 20}), "input");
  Reduce(input, ConstantR0<float>(&builder, 0.0f), add_, {1});

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Subtracting the output size from the input size gives the number of
  // reduction operations performed.
  EXPECT_EQ(analysis.flop_count(), 10 * 20 - 10);

  EXPECT_EQ(analysis.bytes_accessed(), sizeof(float) * (10 * 20 + 1 + 10));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10);
}

TEST_F(HloCostAnalysisTest, ReduceWindow) {
  XlaBuilder builder("reduce_window");
  auto input =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 20}), "input");
  ReduceWindow(input, ConstantR0<float>(&builder, 0), add_, {4, 5}, {4, 5},
               Padding::kValid);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Each of [2x4] output elements are generated from reducing [4x5] elements.
  EXPECT_EQ(analysis.flop_count(), 2 * 4 * (4 * 5 - 1));

  EXPECT_EQ(analysis.bytes_accessed(), sizeof(float) * (10 * 20 + 1 + 2 * 4));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 2 * 4);
}

TEST_F(HloCostAnalysisTest, ReduceWindowWithOverlaps) {
  XlaBuilder builder("reduce_window");
  auto input =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {8, 8}), "input");
  ReduceWindow(input, ConstantR0<float>(&builder, 0), add_, {4, 5}, {2, 1},
               Padding::kValid);

  auto hlo_module = BuildHloGraph(&builder);
  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  int n_output_elements = 3 * 4;

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(root->Accept(&analysis));

  // Each of the output elements are generated from reducing [4x5] elements.
  EXPECT_EQ(analysis.flop_count(), n_output_elements * (4 * 5 - 1));

  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (8 * 8 + 1 + n_output_elements));

  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 8 * 8);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root),
            sizeof(float) * n_output_elements);
}

TEST_F(HloCostAnalysisTest, ReduceWindowSingleDimReduceBroadcast) {
  absl::string_view hlo_text = R"(
 HloModule fusion.50

region_0.868 {
  Arg_1.870 = f32[] parameter(1)
  Arg_0.869 = f32[] parameter(0)
  ROOT maximum.871 = f32[] maximum(Arg_0.869, Arg_1.870)
}

ENTRY fusion.50 {
  constant.367 = f32[] constant(-inf)
  param0 = f32[2,3,1024,1024]{2,3,1,0} parameter(0)
  ROOT reduce-window.159 = f32[2,3,1024,1024]{2,3,1,0} reduce-window(param0, constant.367), window={size=1x1x1x2047 pad=0_0x0_0x0_0x1023_1023}, to_apply=region_0.868
}
)";
  auto hlo_module = ParseAndReturnUnverifiedModule(hlo_text).value();
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));
  EXPECT_EQ(analysis.flop_count(), (2 * 3 * 1024) + (1024 - 1));
  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0),
            sizeof(float) * 2 * 3 * 1024 * 1024);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root),
            sizeof(float) * 2 * 3 * 1024 * 1024);
}

TEST_F(HloCostAnalysisTest, ReduceWindowVariadic) {
  XlaBuilder builder("reduce_window_variadic");
  auto elem_shape = ShapeUtil::MakeShape(F32, {});
  auto p2 = Parameter(&builder, 0, elem_shape, "x0");
  auto p3 = Parameter(&builder, 1, elem_shape, "x1");
  auto p4 = Parameter(&builder, 2, elem_shape, "y0");
  auto p5 = Parameter(&builder, 3, elem_shape, "y1");
  absl::InlinedVector<XlaOp, 2> compute_vec = {Min(p2, p4), Min(p3, p5)};
  Tuple(&builder, compute_vec);
  ASSERT_OK_AND_ASSIGN(auto compute_tuple, builder.Build());
  auto input1 =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 20}), "input1");
  auto input2 =
      Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {10, 20}), "input2");
  auto init = ConstantR0<float>(&builder, 0);
  ReduceWindow({input1, input2}, {init, init}, compute_tuple, {4, 5}, {4, 5},
               Padding::kValid);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);

  /* The hlo text are below:
  HloModule reduce_window_variadic.21,
  entry_computation_layout={(f32[10,20]{1,0}, f32[10,20]{1,0})->(f32[2,4]{1,0},
  f32[2,4]{1,0})}

  reduce_window_variadic.12 {
    x0.13 = f32[] parameter(0)
    y0.15 = f32[] parameter(2)
    minimum.17 = f32[] minimum(x0.13, y0.15)
    x1.14 = f32[] parameter(1)
    y1.16 = f32[] parameter(3)
    minimum.18 = f32[] minimum(x1.14, y1.16)
    ROOT tuple.19 = (f32[], f32[]) tuple(minimum.17, minimum.18)
  }

  ENTRY reduce_window_variadic.21 {
    input1.9 = f32[10,20]{1,0} parameter(0)
    input2.10 = f32[10,20]{1,0} parameter(1)
    constant.11 = f32[] constant(0)
    ROOT reduce-window.20 = (f32[2,4]{1,0}, f32[2,4]{1,0})
  reduce-window(input1.9, input2.10, constant.11, constant.11), window={size=4x5
  stride=4x5}, to_apply=reduce_window_variadic.12
  }
  */

  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Each of [2x4] output elements are generated from reducing [4x5] elements.
  EXPECT_EQ(analysis.flop_count(), 2 * 4 * 2 * (4 * 5 - 1));

  // 2 array input + 2 scalar input + + 2 array output
  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 20 * 2 + 2 + 2 * 4 * 2));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 20);
}

TEST_F(HloCostAnalysisTest, SelectAndScatter) {
  XlaBuilder builder("select_and_scatter");
  auto operand =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 20}), "input");
  auto source =
      Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {2, 4}), "source");
  SelectAndScatter(operand, gt_, {4, 5}, {4, 5}, Padding::kValid, source,
                   ConstantR0<float>(&builder, 0), add_);

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // Each of [2x4] source elements computes its destination from reducing [4x5]
  // elements followed by the scatter computation.
  EXPECT_EQ(analysis.flop_count(), 2 * 4 * (4 * 5 - 1 + 1));

  EXPECT_EQ(analysis.bytes_accessed(),
            sizeof(float) * (10 * 20 + 2 * 4 + 1 + 10 * 20));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 20);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float) * 2 * 4);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 2), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10 * 20);
}

TEST_F(HloCostAnalysisTest, Broadcast) {
  XlaBuilder b("broadcast");
  Broadcast(ConstantR0<float>(&b, 42), {10, 7});
  auto hlo_module = BuildHloGraph(&b);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));
  EXPECT_EQ(analysis.flop_count(), 0);

  EXPECT_EQ(analysis.bytes_accessed(), sizeof(float) * (1 + 10 * 7));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 1);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10 * 7);
}

TEST_F(HloCostAnalysisTest, BroadcastCountMultipleInputAccesses) {
  XlaBuilder b("broadcast");
  Broadcast(ConstantR0<float>(&b, 42), {10, 7});
  auto hlo_module = BuildHloGraph(&b);
  HloCostAnalysis analysis(
      HloCostAnalysis::Options{.count_multiple_input_accesses = true});
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));
  EXPECT_EQ(analysis.flop_count(), 0);

  EXPECT_EQ(analysis.bytes_accessed(), sizeof(float) * (1 + 10 * 7));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 10 * 7);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 10 * 7);
}

// Calculates the computation cost of a graph with more than one HLO node.
TEST_F(HloCostAnalysisTest, FullyConnectedForward) {
  XlaBuilder builder("fully_connected_forward");
  auto input =
      Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {10, 5}), "input");
  auto weight =
      Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {5, 20}), "weight");
  auto bias = Parameter(&builder, 2, ShapeUtil::MakeShape(F32, {20}), "bias");
  // sigmoid(input * weight + bias)
  Map(&builder, {Add(Dot(input, weight), bias, {1})}, sigmoid_, {0, 1});

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  // 1000 FMAs from matrix multiplication, 200 flops from bias addition,
  // 600 flops from sigmoid, and 200 transcendental ops from sigmoid.
  EXPECT_EQ(analysis.flop_count(), 2 * 1000 + 200 + 3 * 200);
  EXPECT_EQ(analysis.transcendental_count(), 200);
}

TEST_F(HloCostAnalysisTest, MatmulAndConvolutionCanBeTheSameComputation) {
  HloCostAnalysis conv_analysis;
  {
    XlaBuilder builder("conv_looking_matmul");
    auto lhs = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {64, 64, 1, 1}),
                         "input");
    auto rhs = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {64, 64, 1, 1}),
                         "weights");
    Conv(lhs, rhs, {1, 1}, Padding::kSame);
    auto hlo_module = BuildHloGraph(&builder);
    ASSERT_IS_OK(hlo_module->entry_computation()->root_instruction()->Accept(
        &conv_analysis));
  }

  HloCostAnalysis matmul_analysis;
  {
    XlaBuilder builder("matmul");
    auto lhs =
        Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {64, 64}), "input");
    auto rhs =
        Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {64, 64}), "weights");
    Dot(lhs, rhs);
    auto hlo_module = BuildHloGraph(&builder);
    ASSERT_IS_OK(hlo_module->entry_computation()->root_instruction()->Accept(
        &matmul_analysis));
  }

  EXPECT_EQ(conv_analysis.flop_count(), matmul_analysis.flop_count());
}

// No instruction can finish faster than the clock cycle
TEST_F(HloCostAnalysisTest, LatencyBoundedOptimalTime) {
  absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  ENTRY Entry {
    param0 = f32[1,1] parameter(0)
    param1 = f32[1,1] parameter(1)
    ROOT add = f32[1,1] add(param0, param1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  const HloInstruction* add = module->entry_computation()->root_instruction();
  HloCostAnalysis::Options options;
  const float clock_cycle_seconds = 10.0f;
  options.set_flops_per_second(1024);
  options.set_bytes_per_second(1024);
  options.set_transcendentals_per_second(1024);
  options.set_flops_min_latency_second(clock_cycle_seconds);
  HloCostAnalysis cost_analysis(options);
  ASSERT_IS_OK(add->Accept(&cost_analysis));
  EXPECT_EQ(cost_analysis.optimal_seconds(), clock_cycle_seconds);
}

using FusionCostAnalysis = HloHardwareIndependentTestBase;

TEST_F(FusionCostAnalysis, LoopFusionDynUpdateSlice) {
  // Test for b/234935631.
  // DynamicUpdateSlice within a loop fusion needs to respect operand-output
  // aliasing.
  const char* hlo_fusion_module_str = R"(
  HloModule module

  _.1 {
    tmp_0 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(0)
    tmp_1 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(2)
    tmp_2 = s32[]{:T(128)} parameter(1)
    tmp_3 = s32[]{:T(128)} constant(0)
    tmp_4 = bf16[1,32,256,1152]{3,2,1,0:T(8,128)(2,1)S(3)} dynamic-slice(tmp_1, tmp_2, tmp_3, tmp_3, tmp_3), dynamic_slice_sizes={1,32,256,1152}
    tmp_11 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} dynamic-update-slice(tmp_0, tmp_4, tmp_2, tmp_3, tmp_3, tmp_3)
    ROOT tmp_20 = (bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)}) tuple(tmp_11)
  }

  ENTRY _ {
    _0 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(0)
    _1 = s32[]{:T(128)} parameter(1)
    _4 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(2)
    ROOT _ = (bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)}) fusion(_0, _1, _4), kind=kLoop, calls=_.1
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_fusion_module_str));
  HloCostAnalysis fusion_analysis;

  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

  const char* hlo_dus_module_str = R"(
  HloModule module

  ENTRY _ {
    _0 = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(0)
    _1 = s32[]{:T(128)} parameter(1)
    _2 = bf16[1,32,256,1152]{3,2,1,0:T(8,128)(2,1)} parameter(2)
    ROOT _ = bf16[50,32,256,1152]{3,2,1,0:T(8,128)(2,1)} dynamic-update-slice(_0, _2, _1, _1, _1, _1)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto dus_module,
                       ParseAndReturnVerifiedModule(hlo_dus_module_str));
  HloCostAnalysis dus_analysis;
  auto dus = dus_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(dus->Accept(&dus_analysis));
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0), 0);
  EXPECT_EQ(fusion_analysis.bytes_accessed(), dus_analysis.bytes_accessed());
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
            dus_analysis.operand_bytes_accessed(*dus, 0));
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 1),
            dus_analysis.operand_bytes_accessed(*dus, 2));
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 2),
            dus_analysis.operand_bytes_accessed(*dus, 1));
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
            dus_analysis.output_bytes_accessed(*dus));
}

TEST_F(FusionCostAnalysis, LoopFusion) {
  // Do this 4 times with different per-second rates to test the computation of
  // bottleneck time on fusion nodes.
  for (int i = 0; i < 4; ++i) {
    Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});

    // Fuse all instructions in complicated expression:
    //
    //   add = Add(C1, C2)
    //   clamp = Clamp(C2, add, add)
    //   exp = Exp(add)
    //   mul = Mul(exp, C3)
    //   sub = Sub(mul, clamp)
    //   tuple = Tuple({sub, sub, mul, C1})
    HloComputation::Builder builder(TestName());
    auto c1 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
            /*from=*/0.0f, /*to=*/1.0f, /*rows=*/2, /*cols=*/2)));
    auto c2 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
            /*from=*/1.0f, /*to=*/2.0f, /*rows=*/2, /*cols=*/2)));
    auto c3 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
            /*from=*/2.0f, /*to=*/3.0f, /*rows=*/2, /*cols=*/2)));
    auto add = builder.AddInstruction(
        HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, c1, c2));
    auto clamp = builder.AddInstruction(
        HloInstruction::CreateTernary(r2f32, HloOpcode::kClamp, c2, add, add));
    auto exp = builder.AddInstruction(
        HloInstruction::CreateUnary(r2f32, HloOpcode::kExp, add));
    auto mul = builder.AddInstruction(
        HloInstruction::CreateBinary(r2f32, HloOpcode::kMultiply, exp, c3));
    auto sub = builder.AddInstruction(
        HloInstruction::CreateBinary(r2f32, HloOpcode::kSubtract, mul, clamp));
    auto tuple = HloInstruction::CreateTuple({sub, sub, mul, c1});

    auto module = CreateNewVerifiedModule();
    auto* computation = module->AddEntryComputation(builder.Build());
    auto* fusion = computation->CreateFusionInstruction(
        {sub, mul, exp, clamp, add}, HloInstruction::FusionKind::kLoop);

    // The time given these rates at i == 0 is exactly even among the properties
    // at 1.0 seconds. For other values, one of the rates is slower so that it
    // becomes the bottleneck.
    HloCostAnalysis::Options options;
    options.set_flops_per_second(16 * (i == 1 ? 1 / 2.0 : 1.0));
    options.set_transcendentals_per_second(4 * (i == 2 ? 1 / 4.0 : 1.0));
    options.set_bytes_per_second(64 * (i == 3 ? 1 / 8.0 : 1.0));
    HloCostAnalysis fusion_analysis(options);
    ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

    EXPECT_EQ(fusion_analysis.flop_count(), 16);
    EXPECT_EQ(fusion_analysis.transcendental_count(), 4);
    constexpr int64_t bytes_accessed = sizeof(float) * 4 * 2 * 2;
    static_assert(bytes_accessed == 64, "");
    EXPECT_EQ(fusion_analysis.bytes_accessed(), bytes_accessed);

    EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
              sizeof(float) * 2 * 2);
    EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 1),
              sizeof(float) * 2 * 2);
    EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 2),
              sizeof(float) * 2 * 2);
    EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
              sizeof(float) * 2 * 2);

    EXPECT_EQ(fusion_analysis.optimal_seconds(), 1 << i);
  }
}

TEST_F(FusionCostAnalysis, NestedCopyFusion) {
  absl::string_view nested_fusion_text = R"(
HloModule temp, is_scheduled=true

copy_fusion.1291.clone {
  input.1291 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)S(1)} parameter(0)
  ROOT copy.74276 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} copy(input.1291)
}

fused_computation.4150.clone {
  param_0.185389 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)} parameter(0)
  fusion.103344 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_0.185389), kind=kLoop, calls=copy_fusion.1291.clone
  constant.230138 = s32[]{:T(128)} constant(0)
  param_1.219146 = s32[]{:T(128)S(6)} parameter(1)
  ROOT dynamic-slice.40526 = s8[2,384,2,256]{3,1,0,2:T(8,128)(4,1)} dynamic-slice(fusion.103344, constant.230138, param_1.219146, constant.230138, constant.230138), dynamic_slice_sizes={2,384,2,256}
}

ENTRY temp {
  param_2.123719 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)} parameter(0)
  param_3.66279 = s32[]{:T(128)S(6)} parameter(1)
  ROOT fusion.85943 = s8[2,384,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_2.123719, param_3.66279), kind=kLoop, calls=fused_computation.4150.clone
}
)";
  absl::string_view fusion_text = R"(
HloModule temp, is_scheduled=true

fused_computation.4150.clone {
  param_0.185389 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} parameter(0)
  constant.230138 = s32[]{:T(128)} constant(0)
  param_1.219146 = s32[]{:T(128)S(6)} parameter(1)
  ROOT dynamic-slice.40526 = s8[2,384,2,256]{3,1,0,2:T(8,128)(4,1)} dynamic-slice(param_0.185389, constant.230138, param_1.219146, constant.230138, constant.230138), dynamic_slice_sizes={2,384,2,256}
}

ENTRY temp {
  param_2.123719 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} parameter(0)
  param_3.66279 = s32[]{:T(128)S(6)} parameter(1)
  ROOT fusion.85943 = s8[2,384,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_2.123719, param_3.66279), kind=kLoop, calls=fused_computation.4150.clone
}
)";
  ASSERT_OK_AND_ASSIGN(auto nested_fusion_module,
                       ParseAndReturnVerifiedModule(nested_fusion_text));
  HloCostAnalysis nested_analysis;
  auto* nested_root =
      nested_fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(nested_root->Accept(&nested_analysis));
  ASSERT_OK_AND_ASSIGN(auto fusion_module,
                       ParseAndReturnVerifiedModule(fusion_text));
  HloCostAnalysis fusion_analysis;
  auto* fusion_root = fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(fusion_root->Accept(&fusion_analysis));
  // The nested fusion should only access the bytes size amount of the parameter
  // based on the size of the consuming dynamic slice.
  EXPECT_EQ(nested_analysis.bytes_accessed(*nested_root),
            fusion_analysis.bytes_accessed(*fusion_root));
}

TEST_F(FusionCostAnalysis, NestedCopyFusionDUS) {
  absl::string_view nested_fusion_text = R"(
HloModule temp, is_scheduled=true

copy_fusion.1291.clone {
  input.1291 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)} parameter(0)
  ROOT copy.74276 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} copy(input.1291)
}

fused_computation.4150.clone {
  param_0.185389 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)} parameter(0)
  fusion.103344 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_0.185389), kind=kLoop, calls=copy_fusion.1291.clone
  param_1.185389 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} parameter(2)
  constant.230138 = s32[]{:T(128)} constant(0)
  param_1.219146 = s32[]{:T(128)S(6)} parameter(1)
  param_3.229 = pred[]{:T(512)} constant(false)
  broadcast.11499 = pred[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} broadcast(param_3.229), dimensions={}
  dynamic-slice.11241 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} dynamic-slice(fusion.103344, constant.230138, constant.230138, param_1.219146, constant.230138), dynamic_slice_sizes={2,6144,1,256}
  select.9063 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} select(broadcast.11499, param_1.185389, dynamic-slice.11241)
  ROOT dynamic-update-slice.40526 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} dynamic-update-slice(fusion.103344, select.9063, constant.230138, constant.230138, param_1.219146, constant.230138)
}

ENTRY temp {
  param_2.123719 = s8[2,6144,2,256]{3,1,0,2:T(32,128)(4,1)} parameter(0)
  param_3.66279 = s32[]{:T(128)S(6)} parameter(1)
  param_1.123719 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} parameter(2)
  ROOT fusion.85943 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_2.123719, param_3.66279, param_1.123719), kind=kLoop, calls=fused_computation.4150.clone
}
)";
  absl::string_view fusion_text = R"(
HloModule temp, is_scheduled=true

fused_computation.4150.clone {
  param_0.185389 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} parameter(0)
  param_1.185389 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} parameter(2)
  constant.230138 = s32[]{:T(128)} constant(0)
  param_1.219146 = s32[]{:T(128)S(6)} parameter(1)
  param_3.229 = pred[]{:T(512)} constant(false)
  broadcast.11499 = pred[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} broadcast(param_3.229), dimensions={}
  dynamic-slice.11241 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} dynamic-slice(param_0.185389, constant.230138, constant.230138, param_1.219146, constant.230138), dynamic_slice_sizes={2,6144,1,256}
  select.9063 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} select(broadcast.11499, param_1.185389, dynamic-slice.11241)
  ROOT dynamic-update-slice.40526 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} dynamic-update-slice(param_0.185389, select.9063, constant.230138, constant.230138, param_1.219146, constant.230138)
}

ENTRY temp {
  param_2.123719 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} parameter(0)
  param_3.66279 = s32[]{:T(128)S(6)} parameter(1)
  param_1.123719 = s8[2,6144,1,256]{3,1,0,2:T(8,128)(4,1)} parameter(2)
  ROOT fusion.85943 = s8[2,6144,2,256]{3,1,0,2:T(8,128)(4,1)} fusion(param_2.123719, param_3.66279, param_1.123719), kind=kLoop, calls=fused_computation.4150.clone
}
)";
  ASSERT_OK_AND_ASSIGN(auto nested_fusion_module,
                       ParseAndReturnVerifiedModule(nested_fusion_text));
  HloCostAnalysis nested_analysis;
  auto* nested_root =
      nested_fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(nested_root->Accept(&nested_analysis));
  ASSERT_OK_AND_ASSIGN(auto fusion_module,
                       ParseAndReturnVerifiedModule(fusion_text));
  HloCostAnalysis fusion_analysis;
  auto* fusion_root = fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(fusion_root->Accept(&fusion_analysis));
  // The nested fusion should only access the bytes size amount of the parameter
  // based on the size of the consuming dynamic slice.
  EXPECT_EQ(nested_analysis.bytes_accessed(*nested_root),
            fusion_analysis.bytes_accessed(*fusion_root));
}

TEST_F(FusionCostAnalysis, NestedFusionFeedsMultipleUsers) {
  absl::string_view hlo_text = R"(
HloModule temp, is_scheduled=true

fused_computation.1 {
  tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  tmp_1 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} fusion(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0), kind=kLoop, calls=
  {
    tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
    ROOT tmp_4 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} add(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0, bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0)
  }
  tmp_2 = bf16[]{:T(256)} constant(0)
  tmp_3 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} reduce-window(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_1, bf16[]{:T(256)} tmp_2), window={size=1x1x1x1023 pad=0_0x0_0x0_0x511_511}, to_apply=
  {
    tmp_0 = bf16[]{:T(256)} parameter(0)
    tmp_1 = bf16[]{:T(256)} parameter(1)
    ROOT tmp_2 = bf16[]{:T(256)} add(bf16[]{:T(256)} tmp_0, bf16[]{:T(256)} tmp_1)
  }
  ROOT tmp_4 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} divide(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_1, bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_3)
}

ENTRY temp {
  tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  ROOT result = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} fusion(tmp_0), kind=kLoop, calls=fused_computation.1
}
)";
  ASSERT_OK_AND_ASSIGN(auto fusion_module,
                       ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis fusion_analysis;
  auto* fusion_root = fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(fusion_root->Accept(&fusion_analysis));
  EXPECT_EQ(1073741824, fusion_analysis.bytes_accessed(*fusion_root));
}

TEST_F(FusionCostAnalysis, ParamFeedsNestedFusionAndTrivialUser) {
  absl::string_view hlo_text = R"(
HloModule temp, is_scheduled=true

fused_computation.1 {
  tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  tmp_1 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} fusion(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0), kind=kLoop, calls=
  {
    tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
    ROOT tmp_4 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} add(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0, bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0)
  }
  tmp_2 = bf16[]{:T(256)} constant(0)
  tmp_3 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} reduce-window(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_1, bf16[]{:T(256)} tmp_2), window={size=1x1x1x1023 pad=0_0x0_0x0_0x511_511}, to_apply=
  {
    tmp_0 = bf16[]{:T(256)} parameter(0)
    tmp_1 = bf16[]{:T(256)} parameter(1)
    ROOT tmp_2 = bf16[]{:T(256)} add(bf16[]{:T(256)} tmp_0, bf16[]{:T(256)} tmp_1)
  }
  ROOT tmp_4 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} divide(bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_0, bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} tmp_3)
}

ENTRY temp {
  tmp_0 = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  ROOT result = bf16[64,16,512,512]{2,3,1,0:T(8,128)(2,1)} fusion(tmp_0), kind=kLoop, calls=fused_computation.1
}
)";
  ASSERT_OK_AND_ASSIGN(auto fusion_module,
                       ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis fusion_analysis;
  auto* fusion_root = fusion_module->entry_computation()->root_instruction();
  ASSERT_IS_OK(fusion_root->Accept(&fusion_analysis));
  EXPECT_EQ(1610612736, fusion_analysis.bytes_accessed(*fusion_root));
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceSingleLevelOverlap) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_single_level

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, c), padding=256_0x0_0
  ROOT sliced = bf16[288,256]{1,0} slice(padded), slice={[0:288], [0:256]}
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[288,256]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 32 * 256 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceDisjointOverlap) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_disjoint

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1312,256]{1,0} pad(p0, c), padding=288_0x0_0
  ROOT sliced = bf16[288,256]{1,0} slice(padded), slice={[0:288], [0:256]}
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[288,256]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 0);
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceNestedFusion) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_nested

nested_loop {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, c), padding=256_0x0_0
  ROOT sliced = bf16[288,256]{1,0} slice(padded), slice={[0:288], [0:256]}
}

outer_fusion {
  p0 = bf16[1024,256]{1,0} parameter(0)
  nested = bf16[288,256]{1,0} fusion(p0), kind=kLoop, calls=nested_loop
  ROOT res = bf16[288,256]{1,0} negate(nested)
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[288,256]{1,0} fusion(p0), kind=kOutput, calls=outer_fusion
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 32 * 256 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadThenSlice2DWindow) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_2d

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1034,276]{1,0} pad(p0, c), padding=10_0x20_0
  ROOT sliced = bf16[42,84]{1,0} slice(padded), slice={[0:42], [0:84]}
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[42,84]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 32 * 64 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceWithStride) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_strided

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1034,256]{1,0} pad(p0, c), padding=10_0x0_0
  ROOT sliced = bf16[37,64]{1,0} slice(padded), slice={[0:74:2], [0:256:4]}
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[37,64]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  // Dim 0 overlap [10, 74) has length 64 with stride 2 -> 32;
  // dim 1 overlap [0, 256) with stride 4 -> 64.
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 32 * 64 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceWithInteriorPadding) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_interior

fused {
  p0 = bf16[100,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[302,256]{1,0} pad(p0, c), padding=4_0_2x0_0_0
  ROOT sliced = bf16[34,256]{1,0} slice(padded), slice={[0:34], [0:256]}
}

ENTRY main {
  p0 = bf16[100,256]{1,0} parameter(0)
  ROOT result = bf16[34,256]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  // Dim 0 overlap [4, 34) has length 30 with interior padding 2 ->
  // CeilOfRatio(30, 3) = 10 input rows.
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 10 * 256 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadThenSliceWithNegativeEdgePadding) {
  absl::string_view hlo_text = R"(
HloModule pad_slice_negative_edge

fused {
  p0 = bf16[100,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[120,256]{1,0} pad(p0, c), padding=-10_30x0_0
  ROOT sliced = bf16[40,256]{1,0} slice(padded), slice={[80:120], [0:256]}
}

ENTRY main {
  p0 = bf16[100,256]{1,0} parameter(0)
  ROOT result = bf16[40,256]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  // Interior maps to [-10, 90); slice [80, 120) overlaps [80, 90) -> 10 rows.
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 10 * 256 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadMultipleSliceUsers) {
  absl::string_view hlo_text = R"(
HloModule pad_multiple_slices

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, c), padding=256_0x0_0
  slice0 = bf16[288,256]{1,0} slice(padded), slice={[0:288], [0:256]}
  slice1 = bf16[64,256]{1,0} slice(padded), slice={[288:352], [0:256]}
  ROOT out = (bf16[288,256]{1,0}, bf16[64,256]{1,0}) tuple(slice0, slice1)
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = (bf16[288,256]{1,0}, bf16[64,256]{1,0}) fusion(p0),
      kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), (32 + 64) * 256 * 2);
}

TEST_F(FusionCostAnalysis, FusionPadMixedSliceAndNonSliceUsers) {
  absl::string_view hlo_text = R"(
HloModule pad_mixed_users

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, c), padding=256_0x0_0
  s0 = bf16[288,256]{1,0} slice(padded), slice={[0:288], [0:256]}
  neg = bf16[1280,256]{1,0} negate(padded)
  ROOT out = (bf16[288,256]{1,0}, bf16[1280,256]{1,0}) tuple(s0, neg)
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = (bf16[288,256]{1,0}, bf16[1280,256]{1,0}) fusion(p0),
      kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 1024 * 256 * 2);
}

TEST_F(FusionCostAnalysis,
       FusionPadThenDynamicSliceFallsBackToFullInputAndCountsPaddingValue) {
  absl::string_view ds_hlo = R"(
HloModule pad_dynamic_slice

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  p1 = bf16[] parameter(1)
  idx = s32[] parameter(2)
  z = s32[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, p1), padding=256_0x0_0
  ROOT ds = bf16[64,256]{1,0} dynamic-slice(padded, idx, z),
      dynamic_slice_sizes={64,256}
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  p1 = bf16[] parameter(1)
  idx = s32[] parameter(2)
  ROOT result = bf16[64,256]{1,0} fusion(p0, p1, idx), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(ds_hlo));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 1024 * 256 * 2);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), 2);
}

TEST_F(FusionCostAnalysis, FusionPadNonSliceUserReadsFullInput) {
  absl::string_view full_hlo = R"(
HloModule pad_non_slice_user

fused {
  p0 = bf16[1024,256]{1,0} parameter(0)
  c = bf16[] constant(0)
  padded = bf16[1280,256]{1,0} pad(p0, c), padding=256_0x0_0
  ROOT out = bf16[1280,256]{1,0} negate(padded)
}

ENTRY main {
  p0 = bf16[1024,256]{1,0} parameter(0)
  ROOT result = bf16[1280,256]{1,0} fusion(p0), kind=kLoop, calls=fused
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(full_hlo));
  HloCostAnalysis analysis;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 1024 * 256 * 2);
}

TEST_F(FusionCostAnalysis, LoopFusionTupleOutput) {
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});

  // Same as above but the fusion outputs a tuple.
  HloComputation::Builder builder(TestName());
  auto c1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/0.0f, /*to=*/1.0f, /*rows=*/2, /*cols=*/2)));
  auto c2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/1.0f, /*to=*/2.0f, /*rows=*/2, /*cols=*/2)));
  auto c3 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/2.0f, /*to=*/3.0f, /*rows=*/2, /*cols=*/2)));
  auto tuple1 = builder.AddInstruction(HloInstruction::CreateTuple({c1, c2}));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, c1, c2));
  auto clamp = builder.AddInstruction(
      HloInstruction::CreateTernary(r2f32, HloOpcode::kClamp, c2, add, add));
  auto exp = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kExp, add));
  auto mul = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kMultiply, exp, c3));
  auto sub = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kSubtract, mul, clamp));
  auto tuple2 = builder.AddInstruction(
      HloInstruction::CreateTuple({sub, sub, mul, tuple1}));

  auto module = CreateNewVerifiedModule();
  auto* computation = module->AddEntryComputation(builder.Build());
  auto* fusion = computation->CreateFusionInstruction(
      {tuple2, sub, mul, exp, clamp, add}, HloInstruction::FusionKind::kLoop);

  HloCostAnalysis fusion_analysis;
  ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

  EXPECT_EQ(fusion_analysis.flop_count(), 16);
  EXPECT_EQ(fusion_analysis.transcendental_count(), 4);
  EXPECT_EQ(fusion_analysis.bytes_accessed(*fusion),
            sizeof(float) * (5 + 5) * 2 * 2);

  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
            sizeof(float) * 2 * 2 * 2);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 1),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 2),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 3),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
            sizeof(float) * 5 * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {0}),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {1}),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {2}),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {3}),
            sizeof(float) * 2 * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {3, 0}),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion, {3, 1}),
            sizeof(float) * 2 * 2);
}

TEST_F(FusionCostAnalysis, NoLayout) {
  Shape shape_with_layout = ShapeUtil::MakeShape(F32, {2, 3, 4, 5});
  // Instructions within a fused op may have no layout.
  Shape shape_without_layout = shape_with_layout;
  shape_without_layout.clear_layout();

  HloComputation::Builder builder(TestName());
  auto c1 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR4FromArray4D(Array4D<float>(2, 3, 4, 5))));
  auto c2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({1, 2, 3})));

  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(shape_without_layout, c2, {1}));
  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      shape_with_layout, HloOpcode::kAdd, c1, broadcast));

  auto module = CreateNewVerifiedModule();
  auto* computation = module->AddEntryComputation(builder.Build());
  auto* fusion = computation->CreateFusionInstruction(
      {add, broadcast}, HloInstruction::FusionKind::kLoop);

  HloCostAnalysis fusion_analysis;
  ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

  EXPECT_EQ(fusion_analysis.flop_count(), 120);
  EXPECT_EQ(fusion_analysis.transcendental_count(), 0);

  EXPECT_EQ(fusion_analysis.bytes_accessed(),
            sizeof(float) * (2 * 3 * 4 * 5 + 3 + 2 * 3 * 4 * 5));

  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
            sizeof(float) * 2 * 3 * 4 * 5);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 1),
            sizeof(float) * 3);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
            sizeof(float) * 2 * 3 * 4 * 5);
}

TEST_F(FusionCostAnalysis, NonTupleWithTupleParamBytesAccessed) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

fused_computation {
  param = (f32[3,2]{1,0}, f32[3,2]{1,0}) parameter(0)
  gte0 = f32[3,2]{1,0} get-tuple-element(param), index=0
  gte1 = f32[3,2]{1,0} get-tuple-element(param), index=1
  ROOT add = f32[3,2]{1,0} add(gte0, gte1)
}

ENTRY entry {
  param0 = f32[3,2]{1,0} parameter(0)
  param1 = f32[3,2]{1,0} parameter(1)
  tuple = (f32[3,2]{1,0}, f32[3,2]{1,0}) tuple(param0, param1)
  ROOT fusion = f32[3,2]{1,0} fusion(tuple), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* fusion = module->entry_computation()->root_instruction();

  HloCostAnalysis fusion_analysis;
  ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

  EXPECT_EQ(fusion_analysis.bytes_accessed(*fusion), sizeof(float) * 3 * 2 * 3);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
            sizeof(float) * 3 * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
            sizeof(float) * 3 * 2);
}

TEST_F(FusionCostAnalysis, TupleBytesAccessed) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

fused_computation {
  param = (f32[2,2]{1,0}, f32[2,2]{1,0}) parameter(0)
  gte0 = f32[2,2]{1,0} get-tuple-element(param), index=0
  gte1 = f32[2,2]{1,0} get-tuple-element(param), index=1
  add = f32[2,2]{1,0} add(gte0, gte1)
  mul = f32[2,2]{1,0} multiply(gte0, gte1)
  ROOT root = (f32[2,2]{1,0}, f32[2,2]{1,0}) tuple(add, mul)
}

ENTRY entry {
  param0 = f32[2,2]{1,0} parameter(0)
  param1 = f32[2,2]{1,0} parameter(1)
  tuple = (f32[2,2]{1,0}, f32[2,2]{1,0}) tuple(param0, param1)
  ROOT fusion = (f32[2,2]{1,0}, f32[2,2]{1,0}) fusion(tuple), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* fusion = module->entry_computation()->root_instruction();

  HloCostAnalysis fusion_analysis;
  ASSERT_IS_OK(fusion->Accept(&fusion_analysis));

  EXPECT_EQ(fusion_analysis.bytes_accessed(*fusion), sizeof(float) * 2 * 2 * 4);
  EXPECT_EQ(fusion_analysis.operand_bytes_accessed(*fusion, 0),
            sizeof(float) * 2 * 2 * 2);
  EXPECT_EQ(fusion_analysis.output_bytes_accessed(*fusion),
            sizeof(float) * 2 * 2 * 2);
}

TEST_F(FusionCostAnalysis, IgnoreUnusedParameterShape) {
  absl::string_view hlo_string = R"(
HloModule m

f {
  p0 = (s8[3], s8[100]) parameter(0)
  gte0 = s8[3] get-tuple-element(p0), index=0
  c1 = s8[3] constant(0)
  a1 = s8[3] add(gte0, c1)
  ROOT r1 = s8[3] add(a1, c1)
}

ENTRY e {
  param0 = (s8[3], s8[100]) parameter(0)
  ROOT r0 = s8[3] fusion(param0), kind=kInput, calls=f
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* root = module->entry_computation()->root_instruction();

  HloCostAnalysis analysis;
  ASSERT_IS_OK(root->Accept(&analysis));

  EXPECT_EQ(analysis.output_bytes_accessed(*root), 3);
  // 2-element tuple (pointers) + its 3-element shape #0
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0),
            2 * HloCostAnalysis::kDefaultPointerSize + 3);
  // Same as above + non-scalar constant c1 + output.
  EXPECT_EQ(analysis.bytes_accessed(*root),
            2 * HloCostAnalysis::kDefaultPointerSize + 3 + 3 + 3);
  EXPECT_EQ(analysis.bytes_accessed(),
            2 * HloCostAnalysis::kDefaultPointerSize + 3 + 3 + 3);
}

TEST_F(FusionCostAnalysis, InfeedOutfeed) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  after-all = token[] after-all()
  infeed = ((f32[2,3]{1,0}), token[]) infeed(after-all)
  gte0 = (f32[2,3]{1,0}) get-tuple-element(infeed), index=0
  gte1 = f32[2,3]{1,0} get-tuple-element(gte0), index=0
  add = f32[2,3]{1,0} add(gte1, gte1)
  tuple = (f32[2,3]{1,0}) tuple(add)
  tok = token[] get-tuple-element(infeed), index=1
  ROOT outfeed = token[] outfeed(tuple, tok)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* infeed =
      module->entry_computation()->GetInstructionWithName("infeed");
  HloInstruction* outfeed =
      module->entry_computation()->GetInstructionWithName("outfeed");

  HloCostAnalysis analysis;
  ASSERT_IS_OK(infeed->Accept(&analysis));
  ASSERT_IS_OK(outfeed->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(*infeed), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*infeed, 0), 0);
  EXPECT_EQ(analysis.output_bytes_accessed(*infeed), sizeof(float) * 2 * 3);

  EXPECT_EQ(analysis.bytes_accessed(*outfeed), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*outfeed, 0),
            sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*outfeed), 0);
}

TEST_F(FusionCostAnalysis, AllReduceTupleBytesAccessed) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

sum {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry {
  param0 = f32[2,2]{1,0} parameter(0)
  param1 = f32[2,2]{1,0} parameter(1)
  ROOT all-reduce = (f32[2,2]{1,0}, f32[2,2]{1,0}) all-reduce(param0, param1), replica_groups={{0,1}}, to_apply=sum
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* all_reduce = module->entry_computation()->root_instruction();

  HloCostAnalysis all_reduce_analysis;
  ASSERT_IS_OK(all_reduce->Accept(&all_reduce_analysis));

  EXPECT_EQ(all_reduce_analysis.bytes_accessed(*all_reduce),
            sizeof(float) * 2 * 2 * 4);
  EXPECT_EQ(all_reduce_analysis.operand_bytes_accessed(*all_reduce, 0),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(all_reduce_analysis.operand_bytes_accessed(*all_reduce, 1),
            sizeof(float) * 2 * 2);
  EXPECT_EQ(all_reduce_analysis.output_bytes_accessed(*all_reduce),
            sizeof(float) * 2 * 2 * 2);
}

TEST_F(HloCostAnalysisTest, TupleCost) {
  HloCostAnalysis analysis;

  XlaBuilder builder("tuple");
  auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {123}), "x");
  auto y = Parameter(&builder, 1, ShapeUtil::MakeShape(F32, {42}), "y");
  Tuple(&builder, {x, y});
  auto hlo_module = BuildHloGraph(&builder);

  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.flop_count(), 0);
  EXPECT_EQ(analysis.transcendental_count(), 0);
  EXPECT_EQ(analysis.bytes_accessed(),
            HloCostAnalysis::kDefaultPointerSize * 2);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 0);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), 0);
  EXPECT_EQ(analysis.output_bytes_accessed(*root),
            HloCostAnalysis::kDefaultPointerSize * 2);
}

TEST_F(HloCostAnalysisTest, BaseDilatedConvolution) {
  XlaBuilder builder("BaseDilatedConvolution");
  auto input = Parameter(
      &builder, 0,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/10,
                                 /*x_dim=*/20}),
      "input");
  auto kernel = Parameter(
      &builder, 1,
      ShapeUtil::MakeShape(F32, {/*p_dim=*/1, /*z_dim=*/1, /*y_dim=*/3,
                                 /*x_dim=*/3}),
      "kernel");

  ConvGeneralDilated(input, kernel, /*window_strides=*/{1, 1},
                     /*padding=*/{{1, 1}, {1, 1}},
                     /*lhs_dilation=*/{3, 5}, /*rhs_dilation=*/{7, 11},
                     XlaBuilder::CreateDefaultConvDimensionNumbers(2));

  // Run HLO cost analysis.
  auto hlo_module = BuildHloGraph(&builder);
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.flop_count(), 1472);
}

TEST_F(HloCostAnalysisTest, Slice) {
  // Test the analysis on a slice.
  XlaBuilder builder("slice");
  auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {2}), "x");
  Slice(x, {0}, {1}, {1});
  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 8);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float));
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float));
}

TEST_F(HloCostAnalysisTest, DynamicSlice) {
  // Test the analysis on a slice.
  XlaBuilder builder("dynamic-slice");
  auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {2}), "x");
  DynamicSlice(x, absl::Span<const XlaOp>({ConstantR0<int32_t>(&builder, 1)}),
               {1});
  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 8 + 4);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t));
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float));
}

TEST_F(HloCostAnalysisTest, DynamicUpdateSlice) {
  // Test the analysis on a slice.
  XlaBuilder builder("dynamic-update-slice");
  auto x = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {2}), "x");
  DynamicUpdateSlice(
      x, ConstantR1<float>(&builder, {1.0}),
      absl::Span<const XlaOp>({ConstantR0<int32_t>(&builder, 1)}));
  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 8 + 4);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();

  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 0);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(float));
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 2), sizeof(int32_t));
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float));
}

TEST_F(HloCostAnalysisTest, Gather) {
  // Test the analysis on a gather.
  XlaBuilder builder("gather");
  Shape operand_shape = ShapeUtil::MakeShape(S32, {3, 3});
  Shape indices_shape = ShapeUtil::MakeShape(S32, {2});

  auto operand = Parameter(&builder, 0, operand_shape, "operand");
  auto indices = Parameter(&builder, 1, indices_shape, "indices");
  GatherDimensionNumbers dim_numbers;
  dim_numbers.add_offset_dims(1);
  dim_numbers.add_collapsed_slice_dims(0);
  dim_numbers.add_start_index_map(0);
  dim_numbers.set_index_vector_dim(1);
  Gather(operand, indices, dim_numbers, {1, 3});

  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 56);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t) * 2);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 2 * 3);
}

TEST_F(HloCostAnalysisTest, GatherBatchingDims) {
  // Test the analysis on a gather.
  XlaBuilder builder("gather");
  Shape operand_shape = ShapeUtil::MakeShape(S32, {5, 3, 3});
  Shape indices_shape = ShapeUtil::MakeShape(S32, {5});

  auto operand = Parameter(&builder, 0, operand_shape, "operand");
  auto indices = Parameter(&builder, 1, indices_shape, "indices");
  GatherDimensionNumbers dim_numbers;
  dim_numbers.add_offset_dims(1);
  dim_numbers.add_collapsed_slice_dims(1);
  dim_numbers.add_operand_batching_dims(0);
  dim_numbers.add_start_indices_batching_dims(0);
  dim_numbers.add_start_index_map(1);
  dim_numbers.set_index_vector_dim(1);
  Gather(operand, indices, dim_numbers, {1, 1, 3});

  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 140);

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 5 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t) * 5);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 5 * 3);
}

TEST_F(HloCostAnalysisTest, Scatter) {
  // Test the analysis on a scatter.
  XlaBuilder builder("scatter");
  Shape operand_shape = ShapeUtil::MakeShape(F32, {3, 3});
  Shape indices_shape = ShapeUtil::MakeShape(S32, {2});
  Shape values_shape = ShapeUtil::MakeShape(F32, {2, 3});

  auto operand = Parameter(&builder, 0, operand_shape, "operand");
  auto indices = Parameter(&builder, 1, indices_shape, "indices");
  auto values = Parameter(&builder, 2, values_shape, "values");
  ScatterDimensionNumbers dim_numbers;
  dim_numbers.set_index_vector_dim(1);
  dim_numbers.add_update_window_dims(1);
  dim_numbers.add_inserted_window_dims(0);
  dim_numbers.add_scatter_dims_to_operand_dims(0);
  Scatter(operand, indices, values, add_, dim_numbers);

  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 4 * (2 + 3 * (2 * 3)));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t) * 2);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 2), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 2 * 3);
}

TEST_F(HloCostAnalysisTest, ScatterBatchingDims) {
  // Test the analysis on a scatter.
  XlaBuilder builder("scatter");
  Shape operand_shape = ShapeUtil::MakeShape(F32, {5, 3, 3});
  Shape indices_shape = ShapeUtil::MakeShape(S32, {5});
  Shape values_shape = ShapeUtil::MakeShape(F32, {5, 3});

  auto operand = Parameter(&builder, 0, operand_shape, "operand");
  auto indices = Parameter(&builder, 1, indices_shape, "indices");
  auto values = Parameter(&builder, 2, values_shape, "values");
  ScatterDimensionNumbers dim_numbers;
  dim_numbers.set_index_vector_dim(1);
  dim_numbers.add_update_window_dims(1);
  dim_numbers.add_inserted_window_dims(1);
  dim_numbers.add_input_batching_dims(0);
  dim_numbers.add_scatter_indices_batching_dims(0);
  dim_numbers.add_scatter_dims_to_operand_dims(1);
  Scatter(operand, indices, values, add_, dim_numbers);

  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 4 * (5 + 3 * (5 * 3)));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 5 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t) * 5);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 2), sizeof(float) * 5 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), sizeof(float) * 5 * 3);
}

TEST_F(HloCostAnalysisTest, MultioutputScatter) {
  // Test the analysis on a scatter.
  XlaBuilder builder("scatter");
  Shape operand0_shape = ShapeUtil::MakeShape(F32, {3, 3});
  Shape operand1_shape = ShapeUtil::MakeShape(S32, {3, 3});
  Shape indices_shape = ShapeUtil::MakeShape(S32, {2});
  Shape values0_shape = ShapeUtil::MakeShape(F32, {2, 3});
  Shape values1_shape = ShapeUtil::MakeShape(S32, {2, 3});

  auto operand0 = Parameter(&builder, 0, operand0_shape, "operand0");
  auto operand1 = Parameter(&builder, 1, operand1_shape, "operand1");
  auto indices = Parameter(&builder, 2, indices_shape, "indices");
  auto values0 = Parameter(&builder, 3, values0_shape, "values0");
  auto values1 = Parameter(&builder, 4, values1_shape, "values1");
  ScatterDimensionNumbers dim_numbers;
  dim_numbers.set_index_vector_dim(1);
  dim_numbers.add_update_window_dims(1);
  dim_numbers.add_inserted_window_dims(0);
  dim_numbers.add_scatter_dims_to_operand_dims(0);
  auto add = [] {
    XlaBuilder builder("add");
    auto x0 = Parameter(&builder, 0, ShapeUtil::MakeShape(F32, {}), "x0");
    auto x1 = Parameter(&builder, 1, ShapeUtil::MakeShape(S32, {}), "x1");
    auto y0 = Parameter(&builder, 2, ShapeUtil::MakeShape(F32, {}), "y0");
    auto y1 = Parameter(&builder, 3, ShapeUtil::MakeShape(S32, {}), "y1");
    Tuple(&builder, {Add(x0, y0), Add(x1, y1)});
    auto computation_status = builder.Build();
    CHECK_OK(computation_status.status());
    return std::move(computation_status).value();
  }();
  Scatter({operand0, operand1}, indices, {values0, values1}, add, dim_numbers);

  auto hlo_module = BuildHloGraph(&builder);

  // Run HLO cost analysis.
  HloCostAnalysis analysis;
  ASSERT_IS_OK(
      hlo_module->entry_computation()->root_instruction()->Accept(&analysis));

  EXPECT_EQ(analysis.bytes_accessed(), 4 * (2 + 2 * 3 * (2 * 3)));

  HloInstruction* root = hlo_module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 1), sizeof(int32_t) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 2), sizeof(int32_t) * 2);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 3), sizeof(float) * 2 * 3);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 4), sizeof(int32_t) * 2 * 3);
  EXPECT_EQ(analysis.output_bytes_accessed(*root), 2 * sizeof(float) * 2 * 3);
}

TEST_F(FusionCostAnalysis, Broadcast) {
  absl::string_view hlo_string = R"(
HloModule m

f {
  p0 = s8[] parameter(0)
  c1 = s8[] constant(0)
  a1 = s8[] add(p0, c1)
  b1 = s8[10000] broadcast(a1), dimensions={}
  b2 = s8[10000] broadcast(c1), dimensions={}
  ROOT r1 = s8[10000] add(b1, b2)
}

ENTRY e {
  param0 = s8[] parameter(0)
  ROOT r0 = s8[10000] fusion(param0), kind=kInput, calls=f
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* root = module->entry_computation()->root_instruction();

  HloCostAnalysis analysis;
  ASSERT_IS_OK(root->Accept(&analysis));

  EXPECT_EQ(analysis.output_bytes_accessed(*root), 10000);
  EXPECT_EQ(analysis.operand_bytes_accessed(*root, 0), 1);
  EXPECT_EQ(analysis.bytes_accessed(*root), 10000 + 1);
  EXPECT_EQ(analysis.bytes_accessed(), 10000 + 1);
}

TEST_F(FusionCostAnalysis, RevisitModifiedFusion) {
  Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 2});
  HloComputation::Builder builder(TestName());
  HloInstruction* c1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2F32Linspace(
          /*from=*/0.0f, /*to=*/1.0f, /*rows=*/2, /*cols=*/2)));
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, c1, c1));
  HloInstruction* mul = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kMultiply, add, add));
  HloInstruction* neg = builder.AddInstruction(
      HloInstruction::CreateUnary(r2f32, HloOpcode::kNegate, mul));

  auto module = CreateNewVerifiedModule();
  HloComputation* computation = module->AddEntryComputation(builder.Build());
  HloInstruction* fusion = computation->CreateFusionInstruction(
      {neg, mul, add}, HloInstruction::FusionKind::kLoop);

  HloCostAnalysis::Options options;
  HloCostAnalysis analysis(options);
  ASSERT_IS_OK(fusion->Accept(&analysis));

  constexpr int64_t bytes_accessed = sizeof(float) * 2 * 2 * 2;
  static_assert(bytes_accessed == 32, "");

  EXPECT_EQ(analysis.flop_count(), 4 * 3);
  EXPECT_EQ(analysis.transcendental_count(), 0);
  EXPECT_EQ(analysis.bytes_accessed(), bytes_accessed);
  EXPECT_EQ(analysis.operand_bytes_accessed(*fusion, 0), sizeof(float) * 2 * 2);
  EXPECT_EQ(analysis.output_bytes_accessed(*fusion), sizeof(float) * 2 * 2);

  // Revisit the root (fusion) instruction and expect no changes.

  ASSERT_IS_OK(analysis.RevisitInstruction(fusion));

  EXPECT_EQ(analysis.flop_count(), 4 * 3);
  EXPECT_EQ(analysis.transcendental_count(), 0);
  EXPECT_EQ(analysis.bytes_accessed(), bytes_accessed);
  EXPECT_EQ(analysis.operand_bytes_accessed(*fusion, 0), sizeof(float) * 2 * 2);
  EXPECT_EQ(analysis.output_bytes_accessed(*fusion), sizeof(float) * 2 * 2);

  // Now modify the fusion and verify that the partially updated analysis is
  // correct.

  HloComputation* fused_computation = fusion->fused_instructions_computation();
  HloInstruction* to_replace = fused_computation->root_instruction();

  // Replace negate(multiply(...)) with exp(multiply(...)) at the fusion root.
  HloInstruction* exp =
      fused_computation->AddInstruction(HloInstruction::CreateUnary(
          r2f32, HloOpcode::kExp, to_replace->mutable_operand(0)));
  ASSERT_IS_OK(fused_computation->ReplaceInstruction(to_replace, exp));
  ASSERT_IS_OK(module->Verify());

  ASSERT_IS_OK(analysis.RevisitInstruction(fusion));

  // One floating point instruction (kNegate) removed.
  EXPECT_EQ(analysis.flop_count(), 4 * 2);
  // One transcendental instruction (kExp) added.
  EXPECT_EQ(analysis.transcendental_count(), 4);
  // The rest remains unchanged.
  EXPECT_EQ(analysis.bytes_accessed(), bytes_accessed);
  EXPECT_EQ(analysis.operand_bytes_accessed(*fusion, 0), sizeof(float) * 2 * 2);
  EXPECT_EQ(analysis.output_bytes_accessed(*fusion), sizeof(float) * 2 * 2);
}

TEST_F(FusionCostAnalysis, RevisitAlteredFusion) {
  absl::string_view hlo_string = R"(
HloModule m

f {
  fp0 = s8[10] parameter(0)
  ROOT fr = s8[1] slice(fp0), slice={[0:1]}
}

ENTRY e {
  p0 = s8[10] parameter(0)
  ROOT r = s8[1] fusion(p0), kind=kLoop, calls=f
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* root = module->entry_computation()->root_instruction();

  HloCostAnalysis modified_analysis;
  ASSERT_IS_OK(root->Accept(&modified_analysis));
  HloInstruction* fusion_root =
      root->called_computations()[0]->root_instruction();
  EXPECT_FLOAT_EQ(modified_analysis.operand_utilization(*fusion_root, 0), 0.1);

  // Modify fusion root, revisit the fusion with the analysis and expect
  // updated values. Compare against a complete fresh analysis.
  fusion_root->mutable_slice_limits()->at(0) = 2;
  fusion_root->mutable_shape()->set_dimensions(0, 2);
  root->mutable_shape()->set_dimensions(0, 2);
  module->mutable_config().SetDefaultComputationLayout(
      module->entry_computation()->ComputeProgramShape());
  ASSERT_IS_OK(modified_analysis.RevisitInstruction(root));

  HloCostAnalysis unmodified_analysis;
  ASSERT_IS_OK(root->Accept(&unmodified_analysis));

  EXPECT_FLOAT_EQ(modified_analysis.operand_utilization(*fusion_root, 0), 0.2);
  EXPECT_FLOAT_EQ(modified_analysis.operand_utilization(*fusion_root, 0),
                  unmodified_analysis.operand_utilization(*fusion_root, 0));
}

TEST_F(FusionCostAnalysis, RevisitWithSharedComputation) {
  absl::string_view hlo_string = R"(
HloModule m

add_computation {
  arg_0.1 = f32[] parameter(0)
  arg_1.1 = f32[] parameter(1)
  ROOT r = f32[] add(arg_0.1, arg_1.1)
}

ENTRY e {
  p0 = f32[127,125] parameter(0)
  p1 = f32[127,125] parameter(1)
  constant_zero = f32[] constant(0)
  r0 = f32[127] reduce(p0, constant_zero), dimensions={1}, to_apply=add_computation
  r1 = f32[127] reduce(p0, constant_zero), dimensions={1}, to_apply=add_computation
  ROOT _ = f32[127] add(r0, r1)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* root = module->entry_computation()->root_instruction();
  HloCostAnalysis analysis;

  // add_computation is shared by two reductions - r0 and r1.
  // Removing/revisiting one of them should not affect the other one.
  HloInstruction* add_root =
      root->operand(1)->called_computations()[0]->root_instruction();
  ASSERT_IS_OK(root->Accept(&analysis));
  EXPECT_EQ(analysis.operand_utilization(*add_root, 0), 1);
  ASSERT_IS_OK(analysis.RemoveInstruction(root->mutable_operand(0)));
  EXPECT_EQ(analysis.operand_utilization(*add_root, 0), 1);
  ASSERT_IS_OK(analysis.RevisitInstruction(root->mutable_operand(0)));
  EXPECT_EQ(analysis.operand_utilization(*add_root, 0), 1);
}

using Properties = HloCostAnalysis::Properties;
constexpr auto kFlopsKey = HloCostAnalysis::kFlopsKey;
constexpr auto kTranscendentalsKey = HloCostAnalysis::kTranscendentalsKey;
constexpr auto kBytesAccessedKey = HloCostAnalysis::kBytesAccessedKey;
constexpr auto kOptimalSecondsKey = HloCostAnalysis::kOptimalSecondsKey;
constexpr auto kUtilizationKey = HloCostAnalysis::kUtilizationKey;
constexpr auto kReserved0Key = HloCostAnalysis::kReserved0Key;

TEST(HloCostAnalysisProperties, ZeroWhenInitialized) {
  Properties p;
  EXPECT_EQ(0, p[kFlopsKey]);
  EXPECT_EQ(0, p[kTranscendentalsKey]);
  EXPECT_EQ(0, p[kBytesAccessedKey]);
  EXPECT_EQ(0, p[kOptimalSecondsKey]);
  EXPECT_EQ(0, p[kUtilizationKey]);
  EXPECT_EQ(0, p[kReserved0Key]);

  EXPECT_EQ(0, p.operand_utilization(0, {}));
  EXPECT_EQ(0, p.operand_utilization(1, {}));
  EXPECT_EQ(0, p.operand_utilization(2, {}));
  EXPECT_EQ(0, p.operand_utilization(0, {0}));
  EXPECT_EQ(0, p.operand_utilization(2, {0}));
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandUtilizationKey(0, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandUtilizationKey(1, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandUtilizationKey(2, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandUtilizationKey(0, {0})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandUtilizationKey(2, {0})]);

  EXPECT_EQ(0, p.operand_bytes_accessed(0, {}));
  EXPECT_EQ(0, p.operand_bytes_accessed(1, {}));
  EXPECT_EQ(0, p.operand_bytes_accessed(2, {}));
  EXPECT_EQ(0, p.operand_bytes_accessed(0, {0}));
  EXPECT_EQ(0, p.operand_bytes_accessed(2, {0}));
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandBytesAccessedKey(0, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandBytesAccessedKey(1, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandBytesAccessedKey(2, {})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandBytesAccessedKey(0, {0})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOperandBytesAccessedKey(2, {0})]);

  EXPECT_EQ(0, p.output_bytes_accessed({}));
  EXPECT_EQ(0, p.output_bytes_accessed({0}));
  EXPECT_EQ(0, p[HloCostAnalysis::GetOutputBytesAccessedKey({})]);
  EXPECT_EQ(0, p[HloCostAnalysis::GetOutputBytesAccessedKey({0})]);

  EXPECT_EQ(0, p["foobar"]);

  std::vector<std::pair<std::string, float>> vals;
  Properties().ForEach([&](absl::string_view key, float val) {
    vals.push_back({std::string(key), val});
  });
  EXPECT_THAT(vals, ::testing::IsEmpty());
}

TEST(HloCostAnalysisProperties, SetValues) {
  Properties p;

  p[kFlopsKey] = 1;
  p[kTranscendentalsKey] = 2;
  p[kBytesAccessedKey] = 3;
  p[kOptimalSecondsKey] = 4;
  p[kUtilizationKey] = 5;
  p[kReserved0Key] = 6;
  EXPECT_EQ(1, p[kFlopsKey]);
  EXPECT_EQ(2, p[kTranscendentalsKey]);
  EXPECT_EQ(3, p[kBytesAccessedKey]);
  EXPECT_EQ(4, p[kOptimalSecondsKey]);
  EXPECT_EQ(5, p[kUtilizationKey]);
  EXPECT_EQ(6, p[kReserved0Key]);

  p.set_operand_utilization(0, {}, 10);
  p.set_operand_utilization(1, {}, 11);
  p.set_operand_utilization(2, {}, 12);
  p.set_operand_utilization(0, {0}, 13);
  p.set_operand_utilization(2, {0}, 14);
  EXPECT_EQ(10, p.operand_utilization(0, {}));
  EXPECT_EQ(11, p.operand_utilization(1, {}));
  EXPECT_EQ(12, p.operand_utilization(2, {}));
  EXPECT_EQ(13, p.operand_utilization(0, {0}));
  EXPECT_EQ(14, p.operand_utilization(2, {0}));
  EXPECT_EQ(10, p[HloCostAnalysis::GetOperandUtilizationKey(0, {})]);
  EXPECT_EQ(11, p[HloCostAnalysis::GetOperandUtilizationKey(1, {})]);
  EXPECT_EQ(12, p[HloCostAnalysis::GetOperandUtilizationKey(2, {})]);
  EXPECT_EQ(13, p[HloCostAnalysis::GetOperandUtilizationKey(0, {0})]);
  EXPECT_EQ(14, p[HloCostAnalysis::GetOperandUtilizationKey(2, {0})]);

  p.set_operand_bytes_accessed(0, {}, 20);
  p.set_operand_bytes_accessed(1, {}, 21);
  p.set_operand_bytes_accessed(2, {}, 22);
  p.set_operand_bytes_accessed(0, {0}, 23);
  p.set_operand_bytes_accessed(2, {0}, 24);
  EXPECT_EQ(20, p.operand_bytes_accessed(0, {}));
  EXPECT_EQ(21, p.operand_bytes_accessed(1, {}));
  EXPECT_EQ(22, p.operand_bytes_accessed(2, {}));
  EXPECT_EQ(23, p.operand_bytes_accessed(0, {0}));
  EXPECT_EQ(24, p.operand_bytes_accessed(2, {0}));
  EXPECT_EQ(20, p[HloCostAnalysis::GetOperandBytesAccessedKey(0, {})]);
  EXPECT_EQ(21, p[HloCostAnalysis::GetOperandBytesAccessedKey(1, {})]);
  EXPECT_EQ(22, p[HloCostAnalysis::GetOperandBytesAccessedKey(2, {})]);
  EXPECT_EQ(23, p[HloCostAnalysis::GetOperandBytesAccessedKey(0, {0})]);
  EXPECT_EQ(24, p[HloCostAnalysis::GetOperandBytesAccessedKey(2, {0})]);

  p.set_output_bytes_accessed({}, 30);
  p.set_output_bytes_accessed({0}, 31);
  EXPECT_EQ(30, p.output_bytes_accessed({}));
  EXPECT_EQ(31, p.output_bytes_accessed({0}));
  EXPECT_EQ(30, p[HloCostAnalysis::GetOutputBytesAccessedKey({})]);
  EXPECT_EQ(31, p[HloCostAnalysis::GetOutputBytesAccessedKey({0})]);

  p["foo"] = 100;
  EXPECT_EQ(100, p["foo"]);

  p["bar"] += 101;
  EXPECT_EQ(101, p["bar"]);
}

class CountingCostAnalysis : public HloCostAnalysis {
 public:
  using HloCostAnalysis::HloCostAnalysis;

  absl::Status Preprocess(const HloInstruction* hlo) override {
    ++preprocess_count_;
    return HloCostAnalysis::Preprocess(hlo);
  }

  int64_t preprocess_count() const { return preprocess_count_; }

 private:
  int64_t preprocess_count_ = 0;
};

using SubcomputationCachingCostAnalysisTest = HloHardwareIndependentTestBase;

TEST_F(SubcomputationCachingCostAnalysisTest,
       PostOrderAcceptCachesSubcomputationsWithoutRetraversal) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule post_order_cache

%add_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

%fused_op (x: f32[16,16]) -> f32[16,16] {
  %x = f32[16,16]{1,0} parameter(0)
  %sq = f32[16,16]{1,0} multiply(%x, %x)
  %ex = f32[16,16]{1,0} exponential(%sq)
  %pair = (f32[16,16]{1,0}, f32[16,16]{1,0}) tuple(%sq, %ex)
  ROOT %gte = f32[16,16]{1,0} get-tuple-element(%pair), index=1
}

%branch_true (x: f32[16,16]) -> f32[16,16] {
  %x = f32[16,16]{1,0} parameter(0)
  ROOT %fus = f32[16,16]{1,0} fusion(%x), kind=kLoop, calls=%fused_op
}

%branch_false (x: f32[16,16]) -> f32[16,16] {
  %x = f32[16,16]{1,0} parameter(0)
  %zero = f32[] constant(0)
  %red = f32[16]{0} reduce(%x, %zero), dimensions={1}, to_apply=%add_f32
  %bcast = f32[16,16]{1,0} broadcast(%red), dimensions={0}
  ROOT %out = f32[16,16]{1,0} add(%x, %bcast)
}

%while_cond (st: (s32[], f32[16,16])) -> pred[] {
  %st = (s32[], f32[16,16]{1,0}) parameter(0)
  %iter = s32[] get-tuple-element(%st), index=0
  %limit = s32[] constant(5)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body (st: (s32[], f32[16,16])) -> (s32[], f32[16,16]) {
  %st = (s32[], f32[16,16]{1,0}) parameter(0)
  %iter = s32[] get-tuple-element(%st), index=0
  %val = f32[16,16]{1,0} get-tuple-element(%st), index=1
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  %flag = pred[] compare(%iter, %one), direction=LT
  %next_val = f32[16,16]{1,0} conditional(%flag, %val, %val),
      true_computation=%branch_true, false_computation=%branch_false
  ROOT %res = (s32[], f32[16,16]{1,0}) tuple(%next_iter, %next_val)
}

ENTRY %main (p: f32[16,16]) -> f32[16,16] {
  %p = f32[16,16]{1,0} parameter(0)
  %zero_i = s32[] constant(0)
  %init = (s32[], f32[16,16]{1,0}) tuple(%zero_i, %p)
  %loop = (s32[], f32[16,16]{1,0}) while(%init), condition=%while_cond,
      body=%while_body
  ROOT %out = f32[16,16]{1,0} get-tuple-element(%loop), index=1
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloCostAnalysis::Properties rates;
  rates[kFlopsKey] = 1000.0f;
  rates[kTranscendentalsKey] = 100.0f;
  rates[kBytesAccessedKey] = 1000.0f;
  HloCostAnalysis::Options options{HloCostAnalysis::DefaultShapeSize, rates,
                                   /*min_latencies_seconds=*/{}};

  CountingCostAnalysis post_order_analysis(options);
  int64_t total_instructions = 0;
  for (HloComputation* computation : module->MakeComputationPostOrder()) {
    total_instructions += computation->instruction_count();
    ASSERT_OK(computation->Accept(&post_order_analysis));
  }
  EXPECT_EQ(post_order_analysis.preprocess_count(), total_instructions);

  CountingCostAnalysis entry_analysis(options);
  ASSERT_OK(module->entry_computation()->Accept(&entry_analysis));
  EXPECT_EQ(entry_analysis.preprocess_count(), total_instructions);

  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* inst : computation->instructions()) {
      SCOPED_TRACE(inst->name());
      EXPECT_EQ(post_order_analysis.flop_count(*inst),
                entry_analysis.flop_count(*inst));
      EXPECT_EQ(post_order_analysis.transcendental_count(*inst),
                entry_analysis.transcendental_count(*inst));
      EXPECT_EQ(post_order_analysis.bytes_accessed(*inst),
                entry_analysis.bytes_accessed(*inst));
      EXPECT_FLOAT_EQ(post_order_analysis.optimal_seconds(*inst),
                      entry_analysis.optimal_seconds(*inst));
    }
  }
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       SharedSubcomputationDagVisitedOnceFromEntry) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shared_dag_test

%fused_leaf (x: f32[32]) -> f32[32] {
  %x = f32[32]{0} parameter(0)
  %m = f32[32]{0} multiply(%x, %x)
  ROOT %a = f32[32]{0} add(%m, %x)
}

%shared_leaf (x: f32[32]) -> f32[32] {
  %x = f32[32]{0} parameter(0)
  ROOT %f = f32[32]{0} fusion(%x), kind=kLoop, calls=%fused_leaf
}

%shared_mid (x: f32[32]) -> f32[32] {
  %x = f32[32]{0} parameter(0)
  %c0 = f32[32]{0} call(%x), to_apply=%shared_leaf
  %c1 = f32[32]{0} call(%c0), to_apply=%shared_leaf
  ROOT %sum = f32[32]{0} add(%c0, %c1)
}

ENTRY %main (flag: pred[], x: f32[32]) -> f32[32] {
  %flag = pred[] parameter(0)
  %x = f32[32]{0} parameter(1)
  ROOT %cond = f32[32]{0} conditional(%flag, %x, %x),
      true_computation=%shared_mid, false_computation=%shared_mid
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  int64_t total_instructions = 0;
  for (const HloComputation* computation : module->computations()) {
    total_instructions += computation->instruction_count();
  }

  CountingCostAnalysis analysis;
  ASSERT_OK(module->entry_computation()->Accept(&analysis));
  EXPECT_EQ(analysis.preprocess_count(), total_instructions);
  // Each shared_leaf fusion has 64 flops, shared_mid calls it twice plus a
  // 32 element add for 160 flops, and conditional takes the max branch.
  EXPECT_EQ(analysis.flop_count(), 160);
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       RevisitInstructionInvalidatesNestedSubcomputationCache) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule revisit_nested

%reducer (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

%fused_reduce (x: f32[8,4]) -> f32[8] {
  %x = f32[8,4]{1,0} parameter(0)
  %zero = f32[] constant(0)
  ROOT %red = f32[8]{0} reduce(%x, %zero), dimensions={1}, to_apply=%reducer
}

ENTRY %main (x: f32[8,4]) -> f32[8] {
  %x = f32[8,4]{1,0} parameter(0)
  ROOT %fusion = f32[8]{0} fusion(%x), kind=kInput, calls=%fused_reduce
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloCostAnalysis incremental_analysis;
  for (HloComputation* computation : module->MakeComputationPostOrder()) {
    ASSERT_OK(computation->Accept(&incremental_analysis));
  }
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  EXPECT_EQ(incremental_analysis.transcendental_count(*fusion), 0);

  HloComputation* reducer =
      fusion->fused_instructions_computation()->root_instruction()->to_apply();
  HloInstruction* old_root = reducer->root_instruction();
  HloInstruction* prod = reducer->AddInstruction(HloInstruction::CreateBinary(
      old_root->shape(), HloOpcode::kMultiply, old_root->mutable_operand(0),
      old_root->mutable_operand(1)));
  HloInstruction* exp = reducer->AddInstruction(
      HloInstruction::CreateUnary(old_root->shape(), HloOpcode::kExp, prod));
  ASSERT_OK(reducer->ReplaceInstruction(old_root, exp));

  ASSERT_OK(incremental_analysis.RevisitInstruction(fusion));

  HloCostAnalysis fresh_analysis;
  ASSERT_OK(module->entry_computation()->Accept(&fresh_analysis));
  EXPECT_EQ(incremental_analysis.flop_count(*fusion),
            fresh_analysis.flop_count(*fusion));
  EXPECT_EQ(incremental_analysis.transcendental_count(*fusion),
            fresh_analysis.transcendental_count(*fusion));
  EXPECT_GT(incremental_analysis.transcendental_count(*fusion), 0);
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       PartialSubgraphAcceptDoesNotPoisonFullSubcomputationCache) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule partial_accept

%callee (x: f32[16]) -> f32[16] {
  %x = f32[16]{0} parameter(0)
  %branch_a = f32[16]{0} multiply(%x, %x)
  %branch_b = f32[16]{0} exponential(%x)
  ROOT %join = f32[16]{0} add(%branch_a, %branch_b)
}

ENTRY %main (x: f32[16]) -> f32[16] {
  %x = f32[16]{0} parameter(0)
  ROOT %call = f32[16]{0} call(%x), to_apply=%callee
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloComputation* callee =
      module->entry_computation()->root_instruction()->to_apply();
  HloInstruction* branch_a = callee->GetInstructionWithName("branch_a");
  ASSERT_NE(branch_a, nullptr);

  HloCostAnalysis analysis;
  // Visit only the branch_a subgraph of callee first.
  ASSERT_OK(branch_a->Accept(&analysis));

  // Subsequent ProcessSubcomputation(callee) from main must still account for
  // branch_b and join.
  ASSERT_OK(module->entry_computation()->Accept(&analysis));
  HloInstruction* call_inst = module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.flop_count(*call_inst), 32);
  EXPECT_EQ(analysis.transcendental_count(*call_inst), 16);
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       ReuseAcrossModulesDoesNotCollideVisitStates) {
  constexpr absl::string_view kModuleA = R"hlo(
HloModule mod_a

%callee_a (x: f32[8]) -> f32[8] {
  %x = f32[8]{0} parameter(0)
  ROOT %sq = f32[8]{0} multiply(%x, %x)
}

ENTRY %main_a (x: f32[8]) -> f32[8] {
  %x = f32[8]{0} parameter(0)
  ROOT %call = f32[8]{0} call(%x), to_apply=%callee_a
}
)hlo";
  constexpr absl::string_view kModuleB = R"hlo(
HloModule mod_b

%callee_b (x: f32[16]) -> f32[16] {
  %x = f32[16]{0} parameter(0)
  %sq = f32[16]{0} multiply(%x, %x)
  ROOT %sum = f32[16]{0} add(%sq, %x)
}

ENTRY %main_b (x: f32[16]) -> f32[16] {
  %x = f32[16]{0} parameter(0)
  ROOT %call = f32[16]{0} call(%x), to_apply=%callee_b
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod_a,
                       ParseAndReturnVerifiedModule(kModuleA));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod_b,
                       ParseAndReturnVerifiedModule(kModuleB));

  HloCostAnalysis shared_analysis;
  ASSERT_OK(mod_a->entry_computation()->Accept(&shared_analysis));
  shared_analysis.ResetVisitStates();
  ASSERT_OK(mod_b->entry_computation()->Accept(&shared_analysis));

  EXPECT_EQ(shared_analysis.flop_count(
                *mod_a->entry_computation()->root_instruction()),
            8);
  EXPECT_EQ(shared_analysis.flop_count(
                *mod_b->entry_computation()->root_instruction()),
            32);
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       RevisitSingleInstructionCalleeKeepsCostAndAllowsSubsequentCaching) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule single_inst_callee

%leaf () -> f32[1024] {
  ROOT %i = f32[1024]{0} iota(), iota_dimension=0
}

%other (y: f32[1024]) -> f32[1024] {
  %y = f32[1024]{0} parameter(0)
  ROOT %sq = f32[1024]{0} multiply(%y, %y)
}

%caller (x: f32[1024]) -> f32[1024] {
  %x = f32[1024]{0} parameter(0)
  ROOT %c2 = f32[1024]{0} call(%x), to_apply=%other
}

ENTRY %main (x: f32[1024]) -> f32[1024] {
  %x = f32[1024]{0} parameter(0)
  %c = f32[1024]{0} call(), to_apply=%leaf
  ROOT %sum = f32[1024]{0} add(%x, %c)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  CountingCostAnalysis analysis;
  HloComputation* leaf = module->GetComputationWithName("leaf");
  HloComputation* other = module->GetComputationWithName("other");
  HloComputation* caller = module->GetComputationWithName("caller");
  ASSERT_NE(leaf, nullptr);
  ASSERT_NE(other, nullptr);
  ASSERT_NE(caller, nullptr);

  ASSERT_OK(leaf->Accept(&analysis));
  ASSERT_OK(module->entry_computation()->Accept(&analysis));
  HloInstruction* call =
      module->entry_computation()->GetInstructionWithName("c");
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(analysis.bytes_accessed(*call), 4096);

  ASSERT_OK(analysis.RevisitInstruction(call));
  EXPECT_EQ(analysis.bytes_accessed(*call), 4096);

  // Confirm RevisitInstruction did not leave a stale tracker that prevents the
  // next full computation Accept from caching.
  const int64_t count_before_other = analysis.preprocess_count();
  ASSERT_OK(other->Accept(&analysis));
  const int64_t count_after_other = analysis.preprocess_count();
  EXPECT_EQ(count_after_other - count_before_other, other->instruction_count());

  ASSERT_OK(caller->Accept(&analysis));
  EXPECT_EQ(analysis.preprocess_count() - count_after_other,
            caller->instruction_count());
}

TEST_F(SubcomputationCachingCostAnalysisTest,
       SingleInstructionSubgraphAcceptOnModuleSwitchDoesNotPoisonCache) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule partial_iota_accept

%callee () -> f32[16] {
  %iota = f32[16]{0} iota(), iota_dimension=0
  ROOT %neg = f32[16]{0} negate(%iota)
}

ENTRY %main () -> f32[16] {
  ROOT %call = f32[16]{0} call(), to_apply=%callee
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloComputation* callee =
      module->entry_computation()->root_instruction()->to_apply();
  HloInstruction* iota = callee->GetInstructionWithName("iota");
  ASSERT_NE(iota, nullptr);

  HloCostAnalysis analysis;
  ASSERT_OK(iota->Accept(&analysis));
  ASSERT_OK(module->entry_computation()->Accept(&analysis));

  HloInstruction* call_inst = module->entry_computation()->root_instruction();
  EXPECT_EQ(analysis.bytes_accessed(*call_inst), 192);
}

std::string MakeNestedWhileConditionalHlo(int depth) {
  std::string hlo = "HloModule nested_while_cond\n\n";
  auto append_fusion = [&](absl::string_view name) {
    absl::StrAppend(&hlo, "%", name, " (x: f32[256,256]) -> f32[256,256] {\n",
                    "  %x = f32[256,256]{1,0} parameter(0)\n",
                    "  %m = f32[256,256]{1,0} multiply(%x, %x)\n",
                    "  %a = f32[256,256]{1,0} add(%m, %x)\n",
                    "  %e = f32[256,256]{1,0} exponential(%a)\n",
                    "  %t = f32[256,256]{1,0} tanh(%e)\n",
                    "  %n = f32[256,256]{1,0} negate(%t)\n",
                    "  %s = f32[256,256]{1,0} subtract(%n, %x)\n",
                    "  ROOT %r = f32[256,256]{1,0} add(%s, %m)\n}\n\n");
  };
  for (int d = depth - 1; d >= 0; --d) {
    for (int f = 0; f < 6; ++f) {
      append_fusion(absl::StrCat("fused_", d, "_", f));
    }
    absl::StrAppend(
        &hlo, "%cond_", d, " (st: (s32[], f32[256,256])) -> pred[] {\n",
        "  %st = (s32[], f32[256,256]{1,0}) parameter(0)\n",
        "  %i = s32[] get-tuple-element(%st), index=0\n",
        "  %lim = s32[] constant(4)\n",
        "  ROOT %cmp = pred[] compare(%i, %lim), direction=LT\n}\n\n");
    absl::StrAppend(
        &hlo, "%branch_false_", d, " (x: f32[256,256]) -> f32[256,256] {\n",
        "  %x = f32[256,256]{1,0} parameter(0)\n",
        "  %f0 = f32[256,256]{1,0} fusion(%x), kind=kLoop, calls=", "%fused_",
        d, "_4\n",
        "  ROOT %f1 = f32[256,256]{1,0} fusion(%f0), kind=kLoop, "
        "calls=%fused_",
        d, "_5\n}\n\n");
    if (d + 1 < depth) {
      absl::StrAppend(
          &hlo, "%branch_true_", d, " (x: f32[256,256]) -> f32[256,256] {\n",
          "  %x = f32[256,256]{1,0} parameter(0)\n",
          "  %z = s32[] constant(0)\n",
          "  %init = (s32[], f32[256,256]{1,0}) tuple(%z, %x)\n",
          "  %w = (s32[], f32[256,256]{1,0}) while(%init), condition=%cond_",
          d + 1, ", body=%body_", d + 1, "\n",
          "  ROOT %out = f32[256,256]{1,0} get-tuple-element(%w), index=1\n"
          "}\n\n");
    } else {
      append_fusion(absl::StrCat("leaf_fused_", d));
      absl::StrAppend(&hlo, "%branch_true_", d,
                      " (x: f32[256,256]) -> f32[256,256] {\n",
                      "  %x = f32[256,256]{1,0} parameter(0)\n",
                      "  ROOT %f = f32[256,256]{1,0} fusion(%x), kind=kLoop, "
                      "calls=%leaf_fused_",
                      d, "\n}\n\n");
    }
    absl::StrAppend(
        &hlo, "%body_", d,
        " (st: (s32[], f32[256,256])) -> (s32[], f32[256,256]) {\n",
        "  %st = (s32[], f32[256,256]{1,0}) parameter(0)\n",
        "  %i = s32[] get-tuple-element(%st), index=0\n",
        "  %v0 = f32[256,256]{1,0} get-tuple-element(%st), index=1\n",
        "  %v1 = f32[256,256]{1,0} fusion(%v0), kind=kLoop, calls=%fused_", d,
        "_0\n",
        "  %v2 = f32[256,256]{1,0} fusion(%v1), kind=kLoop, calls=%fused_", d,
        "_1\n",
        "  %v3 = f32[256,256]{1,0} fusion(%v2), kind=kLoop, calls=%fused_", d,
        "_2\n",
        "  %v4 = f32[256,256]{1,0} fusion(%v3), kind=kLoop, calls=%fused_", d,
        "_3\n", "  %one = s32[] constant(1)\n", "  %ni = s32[] add(%i, %one)\n",
        "  %cond_pred = pred[] compare(%i, %one), direction=LT\n",
        "  %cv = f32[256,256]{1,0} conditional(%cond_pred, %v4, %v4), "
        "true_computation=%branch_true_",
        d, ", false_computation=%branch_false_", d, "\n",
        "  ROOT %res = (s32[], f32[256,256]{1,0}) tuple(%ni, %cv)\n}\n\n");
  }
  absl::StrAppend(
      &hlo, "ENTRY %main (p: f32[256,256]) -> f32[256,256] {\n",
      "  %p = f32[256,256]{1,0} parameter(0)\n", "  %z = s32[] constant(0)\n",
      "  %init = (s32[], f32[256,256]{1,0}) tuple(%z, %p)\n",
      "  %w = (s32[], f32[256,256]{1,0}) while(%init), condition=%cond_0, "
      "body=%body_0\n",
      "  ROOT %out = f32[256,256]{1,0} get-tuple-element(%w), index=1\n}\n");
  return hlo;
}

// NOLINTBEGIN(misc-include-cleaner): benchmark/benchmark.h is the public
// umbrella header across internal and OSS Google Benchmark versions.
void BM_PostOrderNestedWhileConditional(benchmark::State& state) {
  const int depth = state.range(0);
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(MakeNestedWhileConditionalHlo(depth));
  CHECK_OK(module.status());
  const std::vector<HloComputation*> post_order =
      (*module)->MakeComputationPostOrder();
  for (auto s : state) {
    HloCostAnalysis analysis;
    for (HloComputation* computation : post_order) {
      CHECK_OK(computation->Accept(&analysis));
    }
    benchmark::DoNotOptimize(analysis.flop_count());
  }
}
BENCHMARK(BM_PostOrderNestedWhileConditional)
    ->Arg(4)
    ->Arg(16)
    ->Arg(32)
    ->Arg(64);

void BM_EntryAcceptSharedSubcomputations(benchmark::State& state) {
  const int stages = state.range(0);
  std::string hlo = "HloModule shared_dag\n\n";
  absl::StrAppend(&hlo, "%leaf_fused (x: f32[256,256]) -> f32[256,256] {\n",
                  "  %x = f32[256,256]{1,0} parameter(0)\n",
                  "  %m = f32[256,256]{1,0} multiply(%x, %x)\n",
                  "  ROOT %a = f32[256,256]{1,0} add(%m, %x)\n}\n\n", "%stage_",
                  stages, " (x: f32[256,256]) -> f32[256,256] {\n",
                  "  %x = f32[256,256]{1,0} parameter(0)\n",
                  "  ROOT %f = f32[256,256]{1,0} fusion(%x), kind=kLoop, "
                  "calls=%leaf_fused\n}\n\n");
  for (int i = stages - 1; i >= 0; --i) {
    absl::StrAppend(
        &hlo, "%stage_", i, " (x: f32[256,256]) -> f32[256,256] {\n",
        "  %x = f32[256,256]{1,0} parameter(0)\n",
        "  %c0 = f32[256,256]{1,0} call(%x), to_apply=%stage_", i + 1, "\n",
        "  %c1 = f32[256,256]{1,0} call(%c0), to_apply=%stage_", i + 1, "\n",
        "  ROOT %sum = f32[256,256]{1,0} add(%c0, %c1)\n}\n\n");
  }
  absl::StrAppend(&hlo, "ENTRY %main (p: f32[256,256]) -> f32[256,256] {\n",
                  "  %p = f32[256,256]{1,0} parameter(0)\n",
                  "  ROOT %r = f32[256,256]{1,0} call(%p), to_apply=%stage_0\n"
                  "}\n");
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(hlo);
  CHECK_OK(module.status());
  for (auto s : state) {
    HloCostAnalysis analysis;
    CHECK_OK((*module)->entry_computation()->Accept(&analysis));
    benchmark::DoNotOptimize(analysis.flop_count());
  }
}
BENCHMARK(BM_EntryAcceptSharedSubcomputations)->Arg(4)->Arg(8)->Arg(12);
// NOLINTEND(misc-include-cleaner)

}  // namespace
}  // namespace xla
