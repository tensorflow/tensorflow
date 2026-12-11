/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "xla/backends/gpu/hlo/transforms/sort_rewriter.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/bit_cast.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;

constexpr int kTestDataSize = 10000;

// Common base class to share configuration and helpers.
class CubSortTestBase
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 public:
  void SetUp() override {
    HloInterpreterReferenceMixin<HloPjRtGpuTestBase>::SetUp();
    SortRewriter::SetSortModeForTestingOnly(SortRewriter::Mode::kAlways);
  }

  absl::StatusOr<bool> IsRewrittenToUseCubSort(absl::string_view hlo_text) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized_module,
                     GetOptimizedModule(hlo_text));

    for (const auto& pass_metadata :
         optimized_module->metadata()->proto().pass_metadata()) {
      if (pass_metadata.pass_name() == "sort-rewriter") {
        return pass_metadata.module_changed();
      }
    }
    return false;
  }
};

// ----- Sort keys

class CubSortKeysTest : public CubSortTestBase {};

class CubSortKeysParameterizedTest : public CubSortKeysTest,
                                     public ::testing::WithParamInterface<
                                         std::tuple<PrimitiveType, bool, int>> {
};

TEST_F(CubSortKeysTest, AlwaysUsesCubSort) {
  EXPECT_EQ(SortRewriter::SortMode(), SortRewriter::Mode::kAlways);
}

TEST_P(CubSortKeysParameterizedTest, CompareToReference) {
  int batch_size = std::get<2>(GetParam());
  int segment_size = kTestDataSize / batch_size;

  const char* kHloTpl = R"(
HloModule TestSortKeys

compare {
  %lhs = $0[] parameter(0)
  %rhs = $0[] parameter(1)
  ROOT %comp = pred[] compare(%lhs, %rhs), direction=$1
}

ENTRY main {
  %input = $0[$2,$3] parameter(0)
  ROOT %sort = $0[$2,$3] sort(%input), dimensions={1}, to_apply=compare
})";
  std::string hlo_str = absl::Substitute(
      kHloTpl,
      primitive_util::LowercasePrimitiveTypeName(std::get<0>(GetParam())),
      std::get<1>(GetParam()) ? "LT" : "GT", batch_size, segment_size);

  ASSERT_OK_AND_ASSIGN(bool rewritten, IsRewrittenToUseCubSort(hlo_str));
  EXPECT_TRUE(rewritten);

  EXPECT_TRUE(RunAndCompare(hlo_str, ErrorSpec{0, 0}));
}

TEST_F(CubSortKeysTest, CompareToReferenceNumpyOrderGt) {
  constexpr char kHlo[] = R"(
numpy_order_comparator {
  lhs = bf16[] parameter(0)
  lhs_is_nan = pred[] compare(lhs, lhs), direction=NE
  c_nan = bf16[] constant(nan)
  c_zero = bf16[] constant(0)
  lhs_is_zero = pred[] compare(lhs, c_zero), direction=EQ
  lhs_no_neg_zero = bf16[] select(lhs_is_zero, c_zero, lhs)
  lhs_no_neg_zero_or_nan = bf16[] select(lhs_is_nan, c_nan, lhs_no_neg_zero)
  rhs = bf16[] parameter(1)
  rhs_is_nan = pred[] compare(rhs, rhs), direction=NE
  rhs_is_zero = pred[] compare(rhs, c_zero), direction=EQ
  rhs_no_neg_zero = bf16[] select(rhs_is_zero, c_zero, rhs)
  rhs_no_neg_zero_or_nan = bf16[] select(rhs_is_nan, c_nan, rhs_no_neg_zero)
  ROOT compare.20017 = pred[] compare(lhs_no_neg_zero_or_nan, rhs_no_neg_zero_or_nan), direction=GT, order=TOTAL
}

ENTRY main {
  p = bf16[8] parameter(0)
  nans_and_zeros = bf16[8] constant({nan, -nan, nan, -nan, 0.0, -0.0, 0.0, -0.0})
  values = bf16[16] concatenate(p, nans_and_zeros), dimensions={0}
  ROOT sort = bf16[16] sort(values), dimensions={0}, is_stable=true, to_apply=numpy_order_comparator
})";
  ASSERT_OK_AND_ASSIGN(bool rewritten, IsRewrittenToUseCubSort(kHlo));
  EXPECT_TRUE(rewritten);

  EXPECT_TRUE(RunAndCompare(kHlo, ErrorSpec{0, 0}));
}

template <typename FloatT>
constexpr UnsignedIntegerTypeForSizeType<sizeof(FloatT)> kFloatSignBit =
    UnsignedIntegerTypeForSizeType<sizeof(FloatT)>{1}
    << (sizeof(FloatT) * 8 - 1);

template <typename FloatT>
bool HasNegativeSignBit(FloatT value) {
  return (BitCast<UnsignedIntegerTypeForSizeType<sizeof(FloatT)>>(value) &
          kFloatSignBit<FloatT>) != 0;
}

std::string MakeTotalOrderKeysHlo(PrimitiveType type,
                                  absl::string_view direction) {
  constexpr absl::string_view kHloTpl = R"(
compare {
  lhs = $0[] parameter(0)
  rhs = $0[] parameter(1)
  ROOT comp = pred[] compare(lhs, rhs), direction=$1, order=TOTAL
}

ENTRY main {
  p = $0[8] parameter(0)
  nans_and_zeros = $0[8] constant({nan, -nan, nan, -nan, 0.0, -0.0, 0.0, -0.0})
  values = $0[16] concatenate(p, nans_and_zeros), dimensions={0}
  ROOT sort = $0[16] sort(values), dimensions={0}, is_stable=true, to_apply=compare
})";
  return absl::Substitute(
      kHloTpl, primitive_util::LowercasePrimitiveTypeName(type), direction);
}

template <typename FloatT>
Literal MakeTotalOrderDeterministicInput() {
  using UintT = UnsignedIntegerTypeForSizeType<sizeof(FloatT)>;
  const FloatT pos_inf = std::numeric_limits<FloatT>::infinity();
  const FloatT neg_inf = BitCast<FloatT>(
      static_cast<UintT>(BitCast<UintT>(pos_inf) | kFloatSignBit<FloatT>));
  const FloatT pos_zero = BitCast<FloatT>(UintT{0});
  const FloatT neg_zero = BitCast<FloatT>(kFloatSignBit<FloatT>);
  return LiteralUtil::CreateR1<FloatT>(
      {pos_inf, static_cast<FloatT>(1.0f), static_cast<FloatT>(-1.0f), neg_inf,
       pos_zero, neg_zero, static_cast<FloatT>(2.0f),
       static_cast<FloatT>(-2.0f)});
}

// Verify that CUB-rewritten sorts honor XLA's total order semantics:
// -NaN < -Inf < -Finite < -0 < +0 < +Finite < +Inf < +NaN
// https://openxla.org/xla/operation_semantics#element-wise_comparison_operations
//
// CUB Device Radix sort treats +0.0 and -0.0 equivalently (since CUB 1.12.0),
// so SortRewriter encodes total-order float keys as signed integers to keep
// -0.0 ordered before +0.0.
template <typename T>
class CubSortTotalOrderFloatKeysTest : public CubSortTestBase {
 protected:
  absl::StatusOr<Literal> ExecuteDeterministicTotalOrderSort(
      absl::string_view hlo) {
    const Literal input = MakeTotalOrderDeterministicInput<T>();
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    return Execute(std::move(module), {&input});
  }
};

using CubSortTotalOrderFloatTypes =
    ::testing::Types<half, bfloat16, float, double>;

struct FloatTypeNames {
  template <typename T>
  static std::string GetName(int) {
    return primitive_util::LowercasePrimitiveTypeName(
        primitive_util::NativeToPrimitiveType<T>());
  }
};

TYPED_TEST_SUITE(CubSortTotalOrderFloatKeysTest, CubSortTotalOrderFloatTypes,
                 FloatTypeNames);

TYPED_TEST(CubSortTotalOrderFloatKeysTest, CompareToReferenceTotalOrderLt) {
  using FloatT = TypeParam;
  using UintT = UnsignedIntegerTypeForSizeType<sizeof(FloatT)>;
  const std::string hlo = MakeTotalOrderKeysHlo(
      primitive_util::NativeToPrimitiveType<FloatT>(), "LT");

  ASSERT_OK_AND_ASSIGN(bool rewritten, this->IsRewrittenToUseCubSort(hlo));
  EXPECT_TRUE(rewritten);
  EXPECT_TRUE(this->RunAndCompare(hlo, ErrorSpec{0, 0}));

  // RunAndCompare with ErrorSpec{0, 0} treats +0.0 and -0.0 as equal, so also
  // execute with a deterministic input and verify the exact bit-level ordering
  // of -0.0 before +0.0 and signed NaNs/Infs.
  ASSERT_OK_AND_ASSIGN(Literal result,
                       this->ExecuteDeterministicTotalOrderSort(hlo));

  // Input concatenates MakeTotalOrderDeterministicInput (+-Inf, +-2, +-1, +-0)
  // with nans_and_zeros (2x +NaN, 2x -NaN, 2x +0.0, 2x -0.0): 16 elements,
  // yielding 2x -NaN, 12 non-NaNs (including 3x -0.0 then 3x +0.0), 2x +NaN.
  const absl::Span<const FloatT> sorted = result.data<FloatT>();
  ASSERT_EQ(sorted.size(), 16);
  EXPECT_TRUE(Eigen::numext::isnan(sorted[0]));
  EXPECT_TRUE(HasNegativeSignBit(sorted[0]));
  EXPECT_TRUE(Eigen::numext::isnan(sorted[1]));
  EXPECT_TRUE(HasNegativeSignBit(sorted[1]));

  const UintT pos_inf_bits =
      BitCast<UintT>(std::numeric_limits<FloatT>::infinity());
  const UintT neg_inf_bits =
      static_cast<UintT>(pos_inf_bits | kFloatSignBit<FloatT>);
  constexpr UintT kNegZeroBits = kFloatSignBit<FloatT>;
  constexpr UintT kPosZeroBits = 0;
  std::vector<UintT> non_nan_bits;
  non_nan_bits.reserve(12);
  for (int i = 2; i <= 13; ++i) {
    non_nan_bits.push_back(BitCast<UintT>(sorted[i]));
  }
  EXPECT_THAT(
      non_nan_bits,
      ElementsAre(neg_inf_bits, BitCast<UintT>(static_cast<FloatT>(-2.0f)),
                  BitCast<UintT>(static_cast<FloatT>(-1.0f)), kNegZeroBits,
                  kNegZeroBits, kNegZeroBits, kPosZeroBits, kPosZeroBits,
                  kPosZeroBits, BitCast<UintT>(static_cast<FloatT>(1.0f)),
                  BitCast<UintT>(static_cast<FloatT>(2.0f)), pos_inf_bits));

  EXPECT_TRUE(Eigen::numext::isnan(sorted[14]));
  EXPECT_FALSE(HasNegativeSignBit(sorted[14]));
  EXPECT_TRUE(Eigen::numext::isnan(sorted[15]));
  EXPECT_FALSE(HasNegativeSignBit(sorted[15]));
}

TYPED_TEST(CubSortTotalOrderFloatKeysTest, CompareToReferenceTotalOrderGt) {
  using FloatT = TypeParam;
  using UintT = UnsignedIntegerTypeForSizeType<sizeof(FloatT)>;
  const std::string hlo = MakeTotalOrderKeysHlo(
      primitive_util::NativeToPrimitiveType<FloatT>(), "GT");

  ASSERT_OK_AND_ASSIGN(bool rewritten, this->IsRewrittenToUseCubSort(hlo));
  EXPECT_TRUE(rewritten);
  EXPECT_TRUE(this->RunAndCompare(hlo, ErrorSpec{0, 0}));

  ASSERT_OK_AND_ASSIGN(Literal result,
                       this->ExecuteDeterministicTotalOrderSort(hlo));

  // Concatenating MakeTotalOrderDeterministicInput with nans_and_zeros yields
  // 16 elements in descending order: 2x +NaN, 12 non-NaNs (including 3x +0.0
  // then 3x -0.0), and 2x -NaN.
  const absl::Span<const FloatT> sorted = result.data<FloatT>();
  ASSERT_EQ(sorted.size(), 16);
  EXPECT_TRUE(Eigen::numext::isnan(sorted[0]));
  EXPECT_FALSE(HasNegativeSignBit(sorted[0]));
  EXPECT_TRUE(Eigen::numext::isnan(sorted[1]));
  EXPECT_FALSE(HasNegativeSignBit(sorted[1]));

  const UintT pos_inf_bits =
      BitCast<UintT>(std::numeric_limits<FloatT>::infinity());
  const UintT neg_inf_bits =
      static_cast<UintT>(pos_inf_bits | kFloatSignBit<FloatT>);
  constexpr UintT kNegZeroBits = kFloatSignBit<FloatT>;
  constexpr UintT kPosZeroBits = 0;
  std::vector<UintT> non_nan_bits;
  non_nan_bits.reserve(12);
  for (int i = 2; i <= 13; ++i) {
    non_nan_bits.push_back(BitCast<UintT>(sorted[i]));
  }
  EXPECT_THAT(
      non_nan_bits,
      ElementsAre(pos_inf_bits, BitCast<UintT>(static_cast<FloatT>(2.0f)),
                  BitCast<UintT>(static_cast<FloatT>(1.0f)), kPosZeroBits,
                  kPosZeroBits, kPosZeroBits, kNegZeroBits, kNegZeroBits,
                  kNegZeroBits, BitCast<UintT>(static_cast<FloatT>(-1.0f)),
                  BitCast<UintT>(static_cast<FloatT>(-2.0f)), neg_inf_bits));

  EXPECT_TRUE(Eigen::numext::isnan(sorted[14]));
  EXPECT_TRUE(HasNegativeSignBit(sorted[14]));
  EXPECT_TRUE(Eigen::numext::isnan(sorted[15]));
  EXPECT_TRUE(HasNegativeSignBit(sorted[15]));
}

// This test verifies an issue where sort was launched on the wrong stream,
// causing subtle timing bugs: b/347239322.
TEST_P(CubSortKeysParameterizedTest, SortWithSlice) {
  constexpr char kHloTpl[] = R"(
cmp {
    p0 = $0[] parameter(0)
    p1 = $0[] parameter(1)
    ROOT cmp = pred[] compare(p0, p1), direction=$1
}

ENTRY m {
    param = $0[$2,$3] parameter(0)
    sort = $0[$2,$3] sort(param), dimensions={1}, is_stable=false, to_apply=cmp
    add = $0[$2,$3] add(sort, sort)  // Avoid matching the topk pattern.
    ROOT slice = $0[$2,10] slice(add), slice={[0:$2],[0:10]}
})";

  int batch_size = std::get<2>(GetParam());
  int segment_size = kTestDataSize / batch_size;
  std::string hlo_str = absl::Substitute(
      kHloTpl,
      primitive_util::LowercasePrimitiveTypeName(std::get<0>(GetParam())),
      std::get<1>(GetParam()) ? "LT" : "GT", batch_size, segment_size);
  ASSERT_OK_AND_ASSIGN(bool rewritten, IsRewrittenToUseCubSort(hlo_str));
  EXPECT_TRUE(rewritten);

  EXPECT_TRUE(RunAndCompare(hlo_str, ErrorSpec{0, 0}));
}

INSTANTIATE_TEST_SUITE_P(
    CubSort, CubSortKeysParameterizedTest,
    ::testing::Combine(::testing::Values(F16, F32, F64, S8, S16, S32, S64, U8,
                                         U16, U32, U64),
                       ::testing::Bool(), ::testing::Values(1, 10)),
    [](const ::testing::TestParamInfo<CubSortKeysParameterizedTest::ParamType>&
           info) {
      return absl::StrCat(
          primitive_util::LowercasePrimitiveTypeName(std::get<0>(info.param)),
          std::get<1>(info.param) ? "_asc_" : "_desc_", "b",
          std::get<2>(info.param));
    });

// ----- Sort pairs

class CubSortPairsTest : public CubSortTestBase {};

class CubSortPairsParameterizedTest
    : public CubSortPairsTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, bool, int>> {};

TEST_F(CubSortPairsTest, AlwaysUsesCubSort) {
  EXPECT_EQ(SortRewriter::SortMode(), SortRewriter::Mode::kAlways);
}

TEST_P(CubSortPairsParameterizedTest, CompareToReference) {
  int batch_size = std::get<3>(GetParam());
  int segment_size = kTestDataSize / batch_size;

  const char* kHloTpl = R"(
HloModule TestSortPairs

compare {
  %lhs = $0[] parameter(0)
  %rhs = $0[] parameter(1)
  // Note that only the keys (first operand of `sort`) are sorted and the values
  // (second operand of `sort`) are ignored. For the case where this sort is
  // part of a TopK decomposition, this works fine, because CUB sort is stable
  // and `values` are actually the unique indices, produced by an iota.
  %v0 = $1[] parameter(2)
  %v1 = $1[] parameter(3)
  ROOT %comp = pred[] compare(%lhs, %rhs), direction=$2
}

ENTRY main {
  %keys = $0[$3,$4] parameter(0)
  %values = $1[$3,$4] parameter(1)
  ROOT %sort = ($0[$3,$4], $1[$3,$4]) sort(%keys, %values),
      dimensions={1}, to_apply=compare
})";
  std::string hlo_str = absl::Substitute(
      kHloTpl,
      primitive_util::LowercasePrimitiveTypeName(std::get<0>(GetParam())),
      primitive_util::LowercasePrimitiveTypeName(std::get<1>(GetParam())),
      std::get<2>(GetParam()) ? "LT" : "GT", batch_size, segment_size);

  ASSERT_OK_AND_ASSIGN(bool rewritten, IsRewrittenToUseCubSort(hlo_str));
  EXPECT_TRUE(rewritten);

  EXPECT_TRUE(RunAndCompare(hlo_str, ErrorSpec{0, 0}));
}

// This test verifies an issue where sort was launched on the wrong stream,
// causing subtle timing bugs: b/347239322.
TEST_P(CubSortPairsParameterizedTest, SortWithSlice) {
  constexpr char kHloTpl[] = R"(
compare {
  lhs = $0[] parameter(0)
  rhs = $0[] parameter(1)
  // Note that only the keys (first operand of `sort`) are sorted and the values
  // (second operand of `sort`) are ignored. For the case where this sort is
  // part of a TopK decomposition, this works fine, because CUB sort is stable
  // and `values` are actually the unique indices, produced by an iota.
  v0 = $1[] parameter(2)
  v1 = $1[] parameter(3)
  ROOT comp = pred[] compare(lhs, rhs), direction=$2
}

ENTRY m {
  keys = $0[$3,$4] parameter(0)
  values = $1[$3,$4] parameter(1)
  sort = ($0[$3,$4], $1[$3,$4]) sort(keys, values),
    dimensions={1}, to_apply=compare
  sorted_keys = $0[$3,$4] get-tuple-element(sort), index=0
  sorted_values = $1[$3,$4] get-tuple-element(sort), index=1

  // Avoid matching the topk pattern.
  added_keys = $0[$3,$4] add(sorted_keys, sorted_keys)
  added_values = $1[$3,$4] add(sorted_values, sorted_values)

  sliced_keys = $0[$3,10] slice(added_keys), slice={[0:$3],[0:10]}
  sliced_values = $1[$3,10] slice(added_values), slice={[0:$3],[0:10]}
  ROOT tuple = tuple(sliced_keys, sliced_values)
})";

  int batch_size = std::get<3>(GetParam());
  int segment_size = kTestDataSize / batch_size;
  std::string hlo_str = absl::Substitute(
      kHloTpl,
      primitive_util::LowercasePrimitiveTypeName(std::get<0>(GetParam())),
      primitive_util::LowercasePrimitiveTypeName(std::get<1>(GetParam())),
      std::get<2>(GetParam()) ? "LT" : "GT", batch_size, segment_size);
  ASSERT_OK_AND_ASSIGN(bool rewritten, IsRewrittenToUseCubSort(hlo_str));
  EXPECT_TRUE(rewritten);

  EXPECT_TRUE(RunAndCompare(hlo_str, ErrorSpec{0, 0}));
}

INSTANTIATE_TEST_SUITE_P(
    CubSort, CubSortPairsParameterizedTest,
    ::testing::Combine(::testing::Values(U8, U16, U32, U64, F32),
                       ::testing::Values(F16, F32, F64), ::testing::Bool(),
                       ::testing::Values(1, 10)),
    [](const ::testing::TestParamInfo<CubSortPairsParameterizedTest::ParamType>&
           info) {
      return absl::StrCat(
          primitive_util::LowercasePrimitiveTypeName(std::get<0>(info.param)),
          primitive_util::LowercasePrimitiveTypeName(std::get<1>(info.param)),
          std::get<2>(info.param) ? "_asc_" : "_desc_", "b",
          std::get<3>(info.param));
    });

}  // namespace
}  // namespace gpu
}  // namespace xla
