/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/service/gpu/matmul_utils.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/autotuning.pb.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {
namespace {

using CanFoldTransposeOperandIntoDotTest = HloHardwareIndependentTestBase;

TEST_F(CanFoldTransposeOperandIntoDotTest, ArgTransposeFoldGemm) {
  const char* hlo_text = R"(
HloModule ArgTransposeFoldGemm

ENTRY AddDotsFunc {
  x = f32[3,2] parameter(0)
  y = f32[3,4] parameter(1)
  x_transposed = f32[2,3] transpose(x), dimensions={1, 0}
  ROOT dot_a = f32[2,4] dot(x_transposed, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 0),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CanFoldTransposeOperandIntoDotTest, RhsTransposeFoldGemm) {
  const char* hlo_text = R"(
HloModule RhsTransposeFoldGemm

ENTRY AddDotsFunc {
  x = f32[2,3] parameter(0)
  y = f32[4,3] parameter(1)
  y_transposed = f32[3,4] transpose(y), dimensions={1, 0}
  ROOT dot_a = f32[2,4] dot(x, y_transposed), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 1),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CanFoldTransposeOperandIntoDotTest, BatchedArgRowColTransposeFoldGemm) {
  const char* hlo_text = R"(
HloModule BatchedArgRowColTransposeFoldGemm

ENTRY AddDotsFunc {
  x = f32[5,3,2] parameter(0)
  y = f32[5,3,4] parameter(1)
  x_transposed = f32[5,2,3] transpose(x), dimensions={0, 2, 1}
  ROOT dot_a = f32[5,2,4] dot(x_transposed, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 0),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CanFoldTransposeOperandIntoDotTest, BatchRowTransposeFoldGemm) {
  const char* hlo_text = R"(
HloModule BatchRowTransposeFoldCheck

ENTRY AddDotsFunc {
  x = f32[2,5,3] parameter(0)
  y = f32[5,3,4] parameter(1)
  x_transposed = f32[5,2,3] transpose(x), dimensions={1, 0, 2}
  ROOT dot_a = f32[5,2,4] dot(x_transposed, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 0),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CanFoldTransposeOperandIntoDotTest,
       BatchFromMinorDimTransposeDoesntFold) {
  const char* hlo_text = R"(
HloModule BatchFromMinorDimTransposeDoesntFold

ENTRY AddDotsFunc {
  x = f32[3,2,5] parameter(0)
  y = f32[5,3,4] parameter(1)
  x_transposed = f32[5,2,3] transpose(x), dimensions={2, 1, 0}
  ROOT dot_a = f32[5,2,4] dot(x_transposed, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 0),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CanFoldTransposeOperandIntoDotTest,
       TransposedNonContractingDimsDontFold) {
  const char* hlo_text = R"(
HloModule TransposedNonContractingDimsDontFold

ENTRY AddDotsFunc {
  x = f32[5,3,4]{2,1,0} parameter(1)
  y = f32[5,2,6,3]{3,1,2,0} parameter(0)
  y_transposed = f32[5,6,2,3]{3,2,1,0} transpose(y), dimensions={0, 2, 1, 3}
  ROOT dot_a = f32[5,4,6,2]{3,2,1,0} dot(x, y_transposed), lhs_contracting_dims={1}, rhs_contracting_dims={3}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(CanFoldTransposeOperandIntoDot(*dot, 1),
              absl_testing::IsOkAndHolds(false));
}

struct GetBatchRowColumnShapeTestParams {
  absl::string_view shape;
  std::vector<int64_t> batch_dims;
  std::vector<int64_t> row_dims;
  std::vector<int64_t> col_dims;
  absl::string_view expected_shape;
};

using GetBatchRowColumnShapeTest =
    ::testing::TestWithParam<GetBatchRowColumnShapeTestParams>;

TEST_P(GetBatchRowColumnShapeTest, ValidShape) {
  const GetBatchRowColumnShapeTestParams& params = GetParam();

  Shape shape = ParseShape(params.shape).value();
  EXPECT_THAT(
      GetBatchRowColumnShape(shape, params.batch_dims, params.row_dims,
                             params.col_dims),
      absl_testing::IsOkAndHolds(ParseShape(params.expected_shape).value()));
}

INSTANTIATE_TEST_SUITE_P(
    GetBatchRowColumnShapeTests, GetBatchRowColumnShapeTest,
    ::testing::ValuesIn<GetBatchRowColumnShapeTestParams>({
        {"f32[3,4]{1,0}", /*batch_dims=*/{}, /*row_dims=*/{0}, /*col_dims=*/{1},
         "f32[1,3,4]{2,1,0}"},
        {"f32[3,4]{0,1}", {}, {0}, {1}, "f32[1,3,4]{1,2,0}"},
        {"f32[3,4]{1,0}", {}, {1}, {0}, "f32[1,4,3]{1,2,0}"},
        {"f32[3,4,5]{2,1,0}", {0}, {1}, {2}, "f32[3,4,5]{2,1,0}"},
        {"f32[3,4,5]{2,1,0}", {2}, {1}, {0}, "f32[5,4,3]{0,1,2}"},
        {"f32[3,4,5,6,7,8]{5,2,4,1,3,0}",
         {0, 3},
         {1, 4},
         {2, 5},
         "f32[18,28,40]{2,1,0}"},
    }));

TEST(GetBatchRowColumnShapeTest, BatchRowsColsInterleaved) {
  Shape shape = ParseShape("f32[3,4,5,6,7,8]{5,4,3,2,1,0}").value();
  auto result =
      GetBatchRowColumnShape(shape, /*batch_dims=*/{0, 3},
                             /*row_dims=*/{1, 4}, /*col_dims=*/{2, 5});
  EXPECT_FALSE(result.ok());
}

TEST(GetBatchRowColumnShapeTest, WrongPhysicalOrder) {
  Shape shape = ParseShape("f32[3,4,5,6]{3,2,0,1}").value();
  auto result = GetBatchRowColumnShape(shape, /*batch_dims=*/{0, 1},
                                       /*row_dims=*/{2}, /*col_dims=*/{3});
  EXPECT_FALSE(result.ok());
}

TEST(GetBatchRowColumnShapeTest, LargeDimensionsExceedInt32) {
  ASSERT_OK_AND_ASSIGN(Shape shape, ParseShape("f32[2,2147483649,4]{2,1,0}"));
  ASSERT_OK_AND_ASSIGN(Shape expected,
                       ParseShape("f32[1,4294967298,4]{2,1,0}"));
  EXPECT_THAT(GetBatchRowColumnShape(shape, /*batch_dims=*/{},
                                     /*row_dims=*/{0, 1}, /*col_dims=*/{2}),
              absl_testing::IsOkAndHolds(expected));

  ASSERT_OK_AND_ASSIGN(Shape large_batch_shape,
                       ParseShape("f32[2147483648,3,4]{2,1,0}"));
  ASSERT_OK_AND_ASSIGN(
      MatrixLayout batch_layout,
      MatrixLayout::For(large_batch_shape, /*batch_dims=*/{0}, /*row_dims=*/{1},
                        /*col_dims=*/{2}));
  EXPECT_EQ(batch_layout.batch_size, 2147483648LL);
  EXPECT_EQ(batch_layout.num_rows, 3);
  EXPECT_EQ(batch_layout.num_cols, 4);

  ASSERT_OK_AND_ASSIGN(Shape large_col_shape,
                       ParseShape("f32[2,3,4294967299]{2,1,0}"));
  ASSERT_OK_AND_ASSIGN(
      MatrixLayout col_layout,
      MatrixLayout::For(large_col_shape, /*batch_dims=*/{0}, /*row_dims=*/{1},
                        /*col_dims=*/{2}));
  EXPECT_EQ(col_layout.batch_size, 2);
  EXPECT_EQ(col_layout.num_rows, 3);
  EXPECT_EQ(col_layout.num_cols, 4294967299LL);
  EXPECT_EQ(col_layout.leading_dim_stride, 4294967299LL);
  EXPECT_EQ(col_layout.batch_stride, 12884901897LL);
}

using Order = MatrixLayout::Order;

struct GetMatrixLayoutTestParams {
  absl::string_view shape;
  int64_t batch_size;
  int64_t num_rows;
  int64_t num_cols;
  Order order;
  int64_t leading_dim_stride;
  int64_t batch_stride;
};

using GetMatrixLayoutTest = ::testing::TestWithParam<GetMatrixLayoutTestParams>;

TEST_P(GetMatrixLayoutTest, ValidShape) {
  const GetMatrixLayoutTestParams& params = GetParam();

  Shape shape = ParseShape(params.shape).value();
  MatrixLayout result = MatrixLayout::For(shape).value();
  EXPECT_EQ(result.batch_size, params.batch_size);
  EXPECT_EQ(result.num_rows, params.num_rows);
  EXPECT_EQ(result.num_cols, params.num_cols);
  EXPECT_EQ(result.order, params.order);
  EXPECT_EQ(result.leading_dim_stride, params.leading_dim_stride);
  EXPECT_EQ(result.batch_stride, params.batch_stride);
}

INSTANTIATE_TEST_SUITE_P(
    GetMatrixLayoutTests, GetMatrixLayoutTest,
    ::testing::ValuesIn<GetMatrixLayoutTestParams>({
        {"f32[3,4,5]{2,1,0}", /*batch_size=*/3, /*num_rows=*/4, /*num_cols=*/5,
         /*order=*/Order::kRowMajor, /*leading_dim_stride=*/5,
         /*batch_stride=*/20},
        {"f32[3,4,5]{1,2,0}", 3, 4, 5, Order::kColumnMajor, 4, 20},
        {"f32[3,4,5]{2,0,1}", 3, 4, 5, Order::kRowMajor, 15, 5},
        {"f32[3,4,5]{1,0,2}", 3, 4, 5, Order::kColumnMajor, 12, 4},
    }));

TEST(GetMatrixLayoutTest, BatchInMostMinorPhysicalDimension) {
  Shape shape = ParseShape("f32[3,4,5]{0,2,1}").value();
  EXPECT_FALSE(MatrixLayout::For(shape).ok());
}

using GetMatrixSizeRewriteThresholdTest = HloHardwareIndependentTestBase;

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulTooSmallForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[100,30,3] parameter(0)
  y = f32[100,3,3] parameter(1)
  ROOT dot = f32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulSupportedByClassicalEmitters) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[100,30,3] parameter(0)
  y = f32[100,3,3] parameter(1)
  ROOT dot = f32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_TRUE(IsDotSupportedByClassicalEmitters(*dot));
}

TEST_F(GetMatrixSizeRewriteThresholdTest,
       MatMulUnsupportedByClassicalEmitters) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = s8[100,30,3] parameter(0)
  y = s8[100,3,3] parameter(1)
  ROOT dot = s32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsDotSupportedByClassicalEmitters(*dot));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulLeftLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[50,2] parameter(0)
  y = f32[2,2] parameter(1)
  ROOT dot = f32[50,2] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulRightLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[2,2] parameter(0)
  y = f32[2,50] parameter(1)
  ROOT dot = f32[2,50] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulTogetherLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[4,16] parameter(0)
  y = f32[16,4] parameter(1)
  ROOT dot = f32[4,4] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesWavesPerEu) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/4);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.waves_per_eu(), 4);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.block_m, 64);
  EXPECT_EQ(restored.block_n, 128);
  EXPECT_EQ(restored.block_k, 32);

  EXPECT_EQ(restored.num_stages, 2);
  EXPECT_EQ(restored.num_warps, 4);
  EXPECT_EQ(restored.num_ctas, 1);
  EXPECT_EQ(restored.is_tma_allowed, false);
  EXPECT_EQ(restored.is_warp_specialization_allowed, false);
  EXPECT_EQ(restored.waves_per_eu, 4);
}

TEST(TritonGemmConfigTest, ToStringIncludesWavesPerEu) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/4);
  std::string str = config.ToString();
  EXPECT_NE(str.find("waves_per_eu:4"), std::string::npos);
}

class DotRequiresMinorContractingDimsTest
    : public HloHardwareIndependentTestBase {
 protected:
  bool Requires(absl::string_view lhs, absl::string_view rhs,
                absl::string_view out, const se::CudaComputeCapability& cc) {
    absl::StatusOr<std::unique_ptr<HloModule>> module =
        ParseAndReturnVerifiedModule(absl::Substitute(R"(
      ENTRY e {
        x = $0[2,3] parameter(0)
        y = $1[3,4] parameter(1)
        ROOT dot = $2[2,4] dot(x, y), lhs_contracting_dims={1},
          rhs_contracting_dims={0}
      })",
                                                      lhs, rhs, out));
    CHECK_OK(module);
    return DotRequiresMinorContractingDims(
        *(*module)->entry_computation()->root_instruction(),
        se::GpuComputeCapability(cc));
  }
};

TEST_F(DotRequiresMinorContractingDimsTest, S8ToS32) {
  EXPECT_TRUE(Requires("s8", "s8", "s32", se::CudaComputeCapability::Hopper()));
  EXPECT_FALSE(
      Requires("s8", "s8", "f32", se::CudaComputeCapability::Hopper()));
}

TEST_F(DotRequiresMinorContractingDimsTest, Fp8BeforeBlackwell) {
  EXPECT_TRUE(Requires("f8e4m3fn", "f8e4m3fn", "f32",
                       se::CudaComputeCapability::Hopper()));
  EXPECT_FALSE(Requires("f8e4m3fn", "f8e4m3fn", "f32",
                        se::CudaComputeCapability::Blackwell()));
}

TEST_F(DotRequiresMinorContractingDimsTest, Float) {
  EXPECT_FALSE(
      Requires("f32", "f32", "f32", se::CudaComputeCapability::Hopper()));
}

TEST(AreContractingDimsMinorTest, Works) {
  EXPECT_TRUE(AreContractingDimsMinor(LayoutUtil::MakeLayout({2, 1, 0}), {2}));
  EXPECT_FALSE(AreContractingDimsMinor(LayoutUtil::MakeLayout({2, 1, 0}), {1}));
  EXPECT_TRUE(
      AreContractingDimsMinor(LayoutUtil::MakeLayout({1, 2, 0}), {2, 1}));
  EXPECT_FALSE(
      AreContractingDimsMinor(LayoutUtil::MakeLayout({1, 0, 2}), {2, 1}));
}

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesMfmaSize) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/16);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.mfma_size(), 16);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.mfma_size, 16);
}

TEST(TritonGemmConfigTest, FromProtoRejectsInvalidMfmaSize) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();

  key.set_mfma_size(16);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_mfma_size(32);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_mfma_size(7);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_mfma_size((int64_t{1} << 32) | 16);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());

  // A forced size wider than the tile.
  key.set_block_n(8);
  key.set_mfma_size(16);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
}

TEST(TritonGemmConfigTest, ToStringIncludesMfmaSize) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/16);
  std::string str = config.ToString();
  EXPECT_NE(str.find("mfma_size:16"), std::string::npos);
}

TEST(TritonGemmConfigTest, ProtoRoundTripPreservesKpack) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/0, /*kpack=*/2);

  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.kpack(), 2);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.kpack, 2);
  EXPECT_EQ(restored, config);
}

TEST(TritonGemmConfigTest, DefaultKpackIsNotSetInProto) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();
  EXPECT_EQ(key.kpack(), 0);

  ASSERT_OK_AND_ASSIGN(TritonGemmConfig restored,
                       TritonGemmConfig::FromProto(key));
  EXPECT_EQ(restored.kpack, 1);
  EXPECT_EQ(restored, config);
}

TEST(TritonGemmConfigTest, FromProtoRejectsInvalidKpack) {
  TritonGemmConfig config(/*block_m=*/32, /*block_n=*/32, /*block_k=*/32,
                          /*num_stages=*/1, /*num_warps=*/4);
  AutotuneResult::TritonGemmKey key = config.ToProto();

  key.set_kpack(1);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_kpack(2);
  EXPECT_OK(TritonGemmConfig::FromProto(key));
  key.set_kpack(3);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_kpack(4);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
  key.set_kpack(-1);
  EXPECT_FALSE(TritonGemmConfig::FromProto(key).ok());
}

TEST(TritonGemmConfigTest, ToStringIncludesKpack) {
  TritonGemmConfig config(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                          /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1, /*is_tma_allowed=*/false,
                          /*is_warp_specialization_allowed=*/false,
                          /*waves_per_eu=*/0, /*group_size=*/1,
                          /*mfma_size=*/0, /*kpack=*/2);
  std::string str = config.ToString();
  EXPECT_NE(str.find("kpack:2"), std::string::npos);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
