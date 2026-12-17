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

#include "xla/hlo/builder/lib/math.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "xla/tests/xla_test_backend_predicates.h"
#include <gtest/gtest.h>
#include "xla/array3d.h"
#include "xla/error_spec.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/testlib/test.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/client_library_test_runner_mixin.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

constexpr ErrorSpec kErrorSpec{0.0001};

using MathTest =
    ClientLibraryTestRunnerMixin<HloInterpreterReferenceMixin<HloTestBase>>;

// Write TYPED_TESTs within the class definition so that we don't have to litter
// "this->" everywhere.
template <typename T>
class MathTypedTest : public MathTest {
 public:
  void TestLogEdgeCases() {
    SetFastMathDisabled(true);

    XlaBuilder b(TestName());
    const Literal param0 = LiteralUtil::CreateR1<T>({T{0.0}, T{-0.0}});
    Log(Parameter(&b, 0, param0.shape(), ""));
    ComputeAndCompareR1<T>(&b,
                           {-std::numeric_limits<T>::infinity(),
                            -std::numeric_limits<T>::infinity()},
                           {&param0}, kErrorSpec);
  }

  void TestLog1pEdgeCases() {
    SetFastMathDisabled(true);

    XlaBuilder b(TestName());
    const Literal param0 = LiteralUtil::CreateR1<T>({T{0.0}, T{-0.0}, T{-1.0}});
    Log1p(Parameter(&b, 0, param0.shape(), ""));
    ComputeAndCompareR1<T>(
        &b, {T{0.0}, T{-0.0}, -std::numeric_limits<T>::infinity()}, {&param0},
        kErrorSpec);
  }

  void TestIsInfOrNan() {
    SetFastMathDisabled(true);

    XlaBuilder b(TestName());
    auto x =
        ConstantR1<T>(&b, {
                              T{0},
                              T{8},
                              T{-8},
                              T{std::numeric_limits<T>::max()},
                              T{std::numeric_limits<T>::lowest()},
                              T{std::numeric_limits<float>::infinity()},
                              T{-std::numeric_limits<float>::infinity()},
                              T{std::numeric_limits<float>::quiet_NaN()},
                              T{std::numeric_limits<float>::signaling_NaN()},
                          });
    Tuple(&b, {IsFinite(x), IsInf(x), IsPosInf(x), IsNegInf(x), IsNan(x)});

    bool has_inf = std::numeric_limits<T>::has_infinity;
    bool has_nan = std::numeric_limits<T>::has_quiet_NaN;
    bool has_finite = !has_inf && !has_nan;
    bool has_nan_only = !has_inf && has_nan;

    auto expected = LiteralUtil::MakeTupleOwned(
        LiteralUtil::CreateR1<bool>({true, true, true, true, true, has_finite,
                                     has_finite, has_finite, has_finite}),
        LiteralUtil::CreateR1<bool>({false, false, false, false, false, has_inf,
                                     has_inf, false, false}),
        LiteralUtil::CreateR1<bool>(
            {false, false, false, false, false, has_inf, false, false, false}),
        LiteralUtil::CreateR1<bool>(
            {false, false, false, false, false, false, has_inf, false, false}),
        LiteralUtil::CreateR1<bool>({false, false, false, false, false,
                                     has_nan_only, has_nan_only, has_nan,
                                     has_nan}));
    ComputeAndCompareLiteral(&b, expected, {});
  }

  void TestIsNegZero() {
    SetFastMathDisabled(true);
    XlaBuilder b(TestName());
    T inf(std::numeric_limits<float>::infinity());
    T nan(std::numeric_limits<float>::quiet_NaN());
    const Literal param0 =
        LiteralUtil::CreateR1<T>({T{-0.0}, T{0}, T{1}, T{-1}, inf, -inf, nan});
    IsNegZero(Parameter(&b, 0, param0.shape(), ""));

    bool is_mx = std::is_same_v<T, tsl::float4_e2m1fn>;
    ComputeAndCompareLiteral(
        &b,
        LiteralUtil::CreateR1<bool>(
            {has_negative_zero_v<T>, false, false, false, false, false, is_mx}),
        {&param0}, kErrorSpec);
  }

  // sqrt(x) == pow(x, 0.5) except that
  //
  //   pow(-inf, 0.5) == inf, while
  //   sqrt(-inf)     == nan.
  //
  // Check that none of our backends are incorrectly assuming that sqrt(x) ==
  // pow(x, 0.5) without checking this edge case.
  //
  // For good measure, we also check pow with an exponent other than 0.5.
  void TestSqrtPowInequivalence() {
    SetFastMathDisabled(true);
    if (std::is_same_v<T, tsl::float4_e2m1fn>) {
      GTEST_SKIP() << "Skipping due to low precision";
    }

    // Tests disable constant folding by default, but this test needs it
    // enabled, otherwise we don't tickle the bug we're trying to catch.
    // Specifically, without constant folding, the constants we pass to Pow
    // below are hidden behind a reshape that's never folded away!
    mutable_debug_options()->clear_xla_disable_hlo_passes();

    const T inf(std::numeric_limits<float>::infinity());
    const T nan(std::numeric_limits<float>::quiet_NaN());

    XlaBuilder b(TestName());
    const Literal param0 = LiteralUtil::CreateR1<T>({-inf});
    XlaOp x = Parameter(&b, 0, param0.shape(), "");
    ConcatInDim(
        &b, {Sqrt(x), Pow(x, ScalarLike(x, 0.5)), Pow(x, ScalarLike(x, 0.3))},
        0);
    std::vector<T> expected = {nan, inf, inf};
    ComputeAndCompareR1<T>(&b, expected, {&param0}, kErrorSpec);
  }

  void TestErfInvEdgeCases() {
    SetFastMathDisabled(true);

    XlaBuilder b(TestName());
    const Literal param0 = LiteralUtil::CreateR1<T>({T{-1}, T{1}, T{0}});
    XlaOp x = Parameter(&b, 0, param0.shape(), "");
    ErfInv(x);

    const T inf(std::numeric_limits<float>::infinity());
    std::vector<T> expected = {-inf, inf, T{0}};

    ComputeAndCompareR1<T>(&b, expected, {&param0}, kErrorSpec);
  }

  void TestErfEdgeCases() {
    SetFastMathDisabled(true);
    const T kErfInvOneMinusHalfULP = T(3.832506856900711);
    const T inf(std::numeric_limits<float>::infinity());
    const T nan(std::numeric_limits<float>::quiet_NaN());

    XlaBuilder b(TestName());
    const Literal param0 = LiteralUtil::CreateR1<T>(
        {T{-inf}, T{inf}, T{-0}, T{0}, T{-kErfInvOneMinusHalfULP},
         T{kErfInvOneMinusHalfULP}});
    XlaOp x = Parameter(&b, 0, param0.shape(), "");
    Erf(x);

    bool inf_as_nan = !std::numeric_limits<T>::has_infinity &&
                      std::numeric_limits<T>::has_quiet_NaN;
    std::vector<T> expected = {inf_as_nan ? nan : T(-1),
                               inf_as_nan ? nan : T(1),
                               T(-0),
                               T(0),
                               T(-1),
                               T(1)};

    ComputeAndCompareR1<T>(&b, expected, {&param0}, kErrorSpec);
  }

 protected:
  void SetUp() override {
    if (std::is_same_v<T, double> && !test::BackendSupportsFloat64()) {
      GTEST_SKIP();
    }
  }
};

using TestTypes =
    ::testing::Types<tsl::float8_e3m4, tsl::float8_e4m3, tsl::float8_e4m3fnuz,
                     tsl::float8_e4m3b11fnuz, tsl::float8_e5m2,
                     tsl::float8_e5m2fnuz, Eigen::half, Eigen::bfloat16, double,
                     tsl::float4_e2m1fn, float>;

TYPED_TEST_CASE(MathTypedTest, TestTypes);

TYPED_TEST(MathTypedTest, LogEdgeCases) { this->TestLogEdgeCases(); }
TYPED_TEST(MathTypedTest, Log1pEdgeCases) { this->TestLog1pEdgeCases(); }
TYPED_TEST(MathTypedTest, IsInfOrNan) { this->TestIsInfOrNan(); }
TYPED_TEST(MathTypedTest, IsNegZero) { this->TestIsNegZero(); }
TYPED_TEST(MathTypedTest, SqrtPowInequivalence) {
  if (test::DeviceTypeIs(test::kTpu)) {
    // Disabling on TPU since pow(-inf, 0.5) returns nan instead of +inf.
    GTEST_SKIP();
  }
  this->TestSqrtPowInequivalence();
}
TYPED_TEST(MathTypedTest, ErfInvEdgeCases) { this->TestErfInvEdgeCases(); }
TYPED_TEST(MathTypedTest, ErfEdgeCases) { this->TestErfEdgeCases(); }

// Check that certain ops only support real, floating-point inputs.
TEST_F(MathTest, RealFpOnlyOps) {
  for (int64_t i = PrimitiveType_MIN; i <= PrimitiveType_MAX; ++i) {
    auto ty = static_cast<PrimitiveType>(i);
    SCOPED_TRACE(PrimitiveType_Name(ty));
    Shape shape;
    if (ty == U4 || ty == S4) {
      continue;
    }
    if (primitive_util::IsArrayType(ty)) {
      shape = ShapeUtil::MakeShape(ty, {42});
    } else if (ty == PrimitiveType::TUPLE) {
      shape = ShapeUtil::MakeTupleShape({});
    } else if (ty == PrimitiveType::OPAQUE_TYPE) {
      shape = ShapeUtil::MakeOpaqueShape();
    } else if (ty == PrimitiveType::TOKEN) {
      shape = ShapeUtil::MakeTokenShape();
    } else {
      continue;
    }

    for (const auto& test :
         std::vector<std::pair<std::function<XlaOp(XlaOp)>, std::string>>({
             {IsFinite, "is_finite"},
             {IsInf, "is_inf"},
             {IsPosInf, "is_pos_inf"},
             {IsNegInf, "is_neg_inf"},
             {IsNan, "is_nan"},
             {[](XlaOp x) { return Erf(x); }, "erf"},
             {Erfc, "erfc"},
             {Lgamma, "lgamma"},
             {Digamma, "digamma"},
             {RoundToEven, "round_to_even"},
         })) {
      SCOPED_TRACE(test.second);
      XlaBuilder b(TestName());
      XlaOp p = Parameter(&b, 0, shape, "p0");
      test.first(p);

      if (primitive_util::IsFloatingPointType(ty)) {
        TF_EXPECT_OK(b.first_error());
      } else {
        EXPECT_FALSE(b.first_error().ok());
      }
    }
  }
}

TEST_F(MathTest, SqrtF32) {
  XlaBuilder builder(TestName());
  const Literal zero_literal = LiteralUtil::Zero(PrimitiveType::F32);
  XlaOp zero = Parameter(&builder, 0, zero_literal.shape(), "zero");
  Sqrt(zero);

  ComputeAndCompareR0<float>(&builder, 0.0f, {&zero_literal}, kErrorSpec);
}

TEST_F(MathTest, SqrtF64) {
  XlaBuilder builder(TestName());
  const Literal zero_literal = LiteralUtil::Zero(PrimitiveType::F64);

  XlaOp zero = Parameter(&builder, 0, zero_literal.shape(), "zero");
  Sqrt(zero);

  ComputeAndCompareR0<double>(&builder, 0.0f, {&zero_literal}, kErrorSpec);
}

TEST_F(MathTest, ErfInvF64) {
  if (!test::BackendSupportsFloat64()) {
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto x = ConstantR1<double>(
      &builder, {-0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1,
                 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9});
  ErfInv(x);

  std::vector<double> expected = {-1.163087153676674,   -0.9061938024368231,
                                  -0.732869077959217,   -0.5951160814499948,
                                  -0.4769362762044698,  -0.37080715859355795,
                                  -0.27246271472675443, -0.1791434546212916,
                                  -0.08885599049425767, 0.,
                                  0.08885599049425777,  0.1791434546212916,
                                  0.27246271472675443,  0.37080715859355784,
                                  0.4769362762044698,   0.5951160814499948,
                                  0.732869077959217,    0.9061938024368231,
                                  1.1630871536766736};
  ComputeAndCompareR1<double>(&builder, expected, {}, ErrorSpec{1e-15});
}

TEST_F(MathTest, SquareTenValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(
      &builder, {2.1, -2.6, 2.6, -4.0, 2.1, 2.3, -5.0, -0.9, -2.4, 1.6});
  Square(x);

  std::vector<float> expected = {4.41, 6.76, 6.76, 16.,  4.41,
                                 5.29, 25.,  0.81, 5.76, 2.56};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, ReciprocalTenValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(
      &builder, {2.1, -2.6, 2.6, -4.0, 2.1, 2.3, -5.0, -0.9, -2.4, 1.6});
  Reciprocal(x);

  std::vector<float> expected = {
      0.47619048, -0.38461538, 0.38461538,  -0.25,       0.47619048,
      0.43478261, -0.2,        -1.11111111, -0.41666667, 0.625};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, SqrtZeroes) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {0.0, -0.0});
  Sqrt(x);

  ComputeAndCompareR1<float>(&builder, {0, 0}, {}, kErrorSpec);
}

TEST_F(MathTest, SqrtSixValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {16.0, 1.0, 1024.0, 0.16, 0.2, 12345});
  Sqrt(x);

  std::vector<float> expected = {4, 1, 32, 0.4, 0.4472, 111.1080};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, CbrtSixF32Values) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {8.0, 1.0, 4096.0, -64.0, 1.728, 1331});
  Cbrt(x);

  std::vector<float> expected = {2, 1, 16, -4, 1.2, 11};
  ComputeAndCompareR1<float>(&builder, expected, {}, ErrorSpec(0.001));
}

TEST_F(MathTest, CbrtSixF64Values) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<double>(&builder, {8.0, 1.0, 4096.0, -64.0, 1.728, 1331});
  Cbrt(x);

  std::vector<double> expected = {2, 1, 16, -4, 1.2, 11};
  ComputeAndCompareR1<double>(&builder, expected, {}, ErrorSpec(0.001));
}

TEST_F(MathTest, SinhSmallValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {1e-3, 1e-5, 1e-7, 1e-9, 1e-11});
  Sinh(x);
  std::vector<float> expected = {1e-3, 1e-5, 1e-7, 1e-9, 1e-11};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, AsinhSmallValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {1e-3, 1e-5, 1e-7, 1e-9, 1e-11});
  Asinh(x);
  std::vector<float> expected = {1e-3, 1e-5, 1e-7, 1e-9, 1e-11};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, AtanhSmallValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {1e-8, 1e-9, 1e-10, 1e-11});
  Atanh(x);
  std::vector<float> expected = {1e-8, 1e-9, 1e-10, 1e-11};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

template <typename FloatType>
std::vector<FloatType> ChloRealAcoshInputs() {
  const FloatType inf = std::numeric_limits<FloatType>::infinity();
  const FloatType max = std::numeric_limits<FloatType>::max();
  const FloatType eps = std::numeric_limits<FloatType>::epsilon();
  const FloatType sqrt_max = std::sqrt(max);
  const FloatType nan = std::numeric_limits<FloatType>::quiet_NaN();
  return {
      -inf,
      -max,
      FloatType{-1.5},
      FloatType{-1.0},
      FloatType{-0.5},
      FloatType{0.0},
      FloatType{0.5},
      FloatType{1.0} - eps,
      FloatType{1.0},
      FloatType{1.0} + eps,
      FloatType{1.0} + FloatType{1e-6},
      FloatType{1.0} + FloatType{1e-4},
      FloatType{1.5},
      FloatType{2.0},
      FloatType{10.0},
      sqrt_max * FloatType{0.5},
      sqrt_max,
      sqrt_max * FloatType{2.0},
      max * FloatType{0.5},
      std::nextafter(max, FloatType{0.0}),
      max,
      inf,
      nan,
  };
}

// 13x13 complex grid covering interior, branch cuts, small normal floats
// (avoiding subnormals which FTZ/DAZ backends flush to zero), and moderate
// magnitudes where double-precision std::acosh/asin/atanh are exact.
template <typename FloatType>
std::vector<std::complex<FloatType>> ChloInteriorComplexGrid() {
  const FloatType min_normal = std::numeric_limits<FloatType>::min();
  const FloatType sqrt_min = std::sqrt(min_normal);
  const FloatType axis[] = {
      FloatType{-100.0}, FloatType{-1.5}, FloatType{-1.0}, FloatType{-0.5},
      -sqrt_min,         -min_normal,     FloatType{0.0},  min_normal,
      sqrt_min,          FloatType{0.5},  FloatType{1.0},  FloatType{1.5},
      FloatType{100.0},
  };
  std::vector<std::complex<FloatType>> grid;
  grid.reserve(169);
  for (FloatType re : axis) {
    for (FloatType im : axis) {
      grid.emplace_back(re, im);
    }
  }
  return grid;
}

TEST_F(MathTest, AcoshRealF32) {
  {
    XlaBuilder builder(TestName());
    auto inputs = ChloRealAcoshInputs<float>();
    Acosh(ConstantR1<float>(&builder, inputs));
    std::vector<float> expected;
    expected.reserve(inputs.size());
    for (float v : inputs) {
      expected.push_back(
          static_cast<float>(std::acosh(static_cast<double>(v))));
    }
    ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
  }
  {
    // Tighter bound near 1 to guard the log1p cancellation fix.
    XlaBuilder builder(TestName());
    const float eps = std::numeric_limits<float>::epsilon();
    std::vector<float> near_one = {1.0f + eps, 1.0f + 1e-6f, 1.0f + 1e-4f};
    Acosh(ConstantR1<float>(&builder, near_one));
    std::vector<float> expected;
    expected.reserve(near_one.size());
    for (float v : near_one) {
      expected.push_back(
          static_cast<float>(std::acosh(static_cast<double>(v))));
    }
    ComputeAndCompareR1<float>(&builder, expected, {}, ErrorSpec{1e-9, 1e-6});
  }
}

TEST_F(MathTest, AcoshRealF64) {
  if (!test::BackendSupportsFloat64()) {
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto inputs = ChloRealAcoshInputs<double>();
  Acosh(ConstantR1<double>(&builder, inputs));
  std::vector<double> expected;
  expected.reserve(inputs.size());
  for (double v : inputs) {
    expected.push_back(std::acosh(v));
  }
  ComputeAndCompareR1<double>(&builder, expected, {}, ErrorSpec{1e-12, 1e-12});
}

TEST_F(MathTest, AcoshComplex64) {
  {
    XlaBuilder builder(TestName());
    auto inputs = ChloInteriorComplexGrid<float>();
    inputs.emplace_back(-0.5f, 0.25f);
    inputs.emplace_back(0.0f, -1.0f);
    Acosh(ConstantR1<complex64>(&builder, inputs));
    std::vector<complex64> expected;
    expected.reserve(inputs.size());
    for (complex64 z : inputs) {
      expected.push_back(
          static_cast<complex64>(std::acosh(complex128(z.real(), z.imag()))));
    }
    ComputeAndCompareR1<complex64>(&builder, expected, {},
                                   ErrorSpec{1e-4, 1e-4});
  }
  {
    // Overflow & infinity cases from StableHLO acosh_complex64.mlir (where
    // std::acosh overflows to inf) plus -0.0j principal branch (+pi).
    XlaBuilder builder(TestName());
    const float max = std::numeric_limits<float>::max();
    const float inf = std::numeric_limits<float>::infinity();
    const float pi = static_cast<float>(std::numbers::pi);
    const float log_2max = static_cast<float>(std::log(2.0) + std::log(max));
    const float log_2sqrt2_max =
        static_cast<float>(std::log(2.0) + std::log(max) + 0.5 * std::log(2.0));
    auto z = ConstantR1<complex64>(
        &builder,
        {complex64(-2.0f, -0.0f), complex64(max, 0.0f), complex64(-max, 0.0f),
         complex64(0.0f, max), complex64(0.0f, -max), complex64(max, max),
         complex64(-max, -max), complex64(inf, 0.0f), complex64(-inf, 0.0f),
         complex64(inf, inf), complex64(-inf, -inf)});
    Acosh(z);
    std::vector<complex64> expected = {
        complex64(static_cast<float>(std::acosh(2.0)), pi),
        complex64(log_2max, 0.0f),
        complex64(log_2max, pi),
        complex64(log_2max, pi / 2.0f),
        complex64(log_2max, -pi / 2.0f),
        complex64(log_2sqrt2_max, pi / 4.0f),
        complex64(log_2sqrt2_max, -3.0f * pi / 4.0f),
        complex64(inf, 0.0f),
        complex64(inf, pi),
        complex64(inf, pi / 4.0f),
        complex64(inf, -3.0f * pi / 4.0f),
    };
    ComputeAndCompareR1<complex64>(&builder, expected, {},
                                   ErrorSpec{1e-4, 1e-4});
  }
  {
    // Verify NaN propagation across safe, large-finite, and infinity regions.
    XlaBuilder builder(TestName());
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    auto z = ConstantR1<complex64>(
        &builder,
        {complex64(nan, 0.0f), complex64(0.0f, nan), complex64(nan, 1e20f),
         complex64(1e20f, nan), complex64(nan, nan), complex64(inf, nan),
         complex64(nan, inf)});
    Acosh(z);
    ComputeAndCompareR1<complex64>(
        &builder,
        {complex64(nan, nan), complex64(nan, nan), complex64(nan, nan),
         complex64(nan, nan), complex64(nan, nan), complex64(inf, nan),
         complex64(inf, nan)},
        {}, kErrorSpec);
  }
}

TEST_F(MathTest, AcoshComplex128) {
  if (!test::BackendSupportsFloat64()) {
    GTEST_SKIP();
  }
  {
    XlaBuilder builder(TestName());
    auto inputs = ChloInteriorComplexGrid<double>();
    inputs.emplace_back(-0.5, 0.25);
    inputs.emplace_back(0.0, -1.0);
    Acosh(ConstantR1<complex128>(&builder, inputs));
    std::vector<complex128> expected;
    expected.reserve(inputs.size());
    for (complex128 z : inputs) {
      expected.push_back(std::acosh(z));
    }
    ComputeAndCompareR1<complex128>(&builder, expected, {},
                                    ErrorSpec{1e-12, 1e-12});
  }
  {
    XlaBuilder builder(TestName());
    const double max = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    const double pi = std::numbers::pi;
    const double log_2max = std::log(2.0) + std::log(max);
    const double log_2sqrt2_max =
        std::log(2.0) + std::log(max) + 0.5 * std::log(2.0);
    auto z = ConstantR1<complex128>(
        &builder,
        {complex128(max, 0.0), complex128(-max, 0.0), complex128(0.0, max),
         complex128(0.0, -max), complex128(max, max), complex128(-max, -max),
         complex128(inf, 0.0), complex128(-inf, 0.0)});
    Acosh(z);
    std::vector<complex128> expected = {
        complex128(log_2max, 0.0),
        complex128(log_2max, pi),
        complex128(log_2max, pi / 2.0),
        complex128(log_2max, -pi / 2.0),
        complex128(log_2sqrt2_max, pi / 4.0),
        complex128(log_2sqrt2_max, -3.0 * pi / 4.0),
        complex128(inf, 0.0),
        complex128(inf, pi),
    };
    ComputeAndCompareR1<complex128>(&builder, expected, {},
                                    ErrorSpec{1e-12, 1e-12});
  }
}

TEST_F(MathTest, AsinComplex64) {
  if (test::DeviceTypeIs(test::kInterpreter)) {
    // Interpreter evaluates kAsin via std::asin(complex<float>) rather than
    // math_impl::AsinComplex, which loses precision near (-100, sqrt(FLT_MIN)).
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto inputs = ChloInteriorComplexGrid<float>();
  inputs.emplace_back(-0.5f, 0.25f);
  inputs.emplace_back(0.0f, -1.0f);
  Asin(ConstantR1<complex64>(&builder, inputs));
  std::vector<complex64> expected;
  expected.reserve(inputs.size());
  for (complex64 z : inputs) {
    expected.push_back(
        static_cast<complex64>(std::asin(complex128(z.real(), z.imag()))));
  }
  ComputeAndCompareR1<complex64>(&builder, expected, {}, ErrorSpec{1e-4, 1e-4});
}

TEST_F(MathTest, AsinComplex128) {
  if (!test::BackendSupportsFloat64()) {
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto inputs = ChloInteriorComplexGrid<double>();
  inputs.emplace_back(-0.5, 0.25);
  inputs.emplace_back(0.0, -1.0);
  Asin(ConstantR1<complex128>(&builder, inputs));
  std::vector<complex128> expected;
  expected.reserve(inputs.size());
  for (complex128 z : inputs) {
    expected.push_back(std::asin(z));
  }
  ComputeAndCompareR1<complex128>(&builder, expected, {},
                                  ErrorSpec{1e-11, 1e-11});
}

TEST_F(MathTest, AtanhComplex64) {
  {
    XlaBuilder builder(TestName());
    auto inputs = ChloInteriorComplexGrid<float>();
    // Additional tricky points from StableHLO atanh_complex64.mlir.
    inputs.emplace_back(-0.99397588f, -0.00042062782f);
    inputs.emplace_back(0.99397588f, -0.00085302145f);
    inputs.emplace_back(-0.73795176f, 0.08772590f);
    Atanh(ConstantR1<complex64>(&builder, inputs));
    std::vector<complex64> expected;
    expected.reserve(inputs.size());
    for (complex64 z : inputs) {
      expected.push_back(
          static_cast<complex64>(std::atanh(complex128(z.real(), z.imag()))));
    }
    ComputeAndCompareR1<complex64>(&builder, expected, {},
                                   ErrorSpec{1e-4, 1e-4});
  }
  {
    // Overflow & infinity cases from StableHLO atanh_complex64.mlir (where
    // std::atanh returns inf/nan).
    XlaBuilder builder(TestName());
    const float max = std::numeric_limits<float>::max();
    const float inf = std::numeric_limits<float>::infinity();
    const float half_pi = static_cast<float>(std::numbers::pi / 2.0);
    auto z = ConstantR1<complex64>(
        &builder,
        {complex64(max, max), complex64(-max, -max), complex64(max, -1.5f),
         complex64(-1.5f, max), complex64(inf, 0.0f), complex64(-inf, -1.0f),
         complex64(0.0f, inf), complex64(0.0f, -inf),
         complex64(3.153876e14f, 3.688e13f)});
    Atanh(z);
    std::vector<complex64> expected = {
        complex64(0.0f, half_pi),         complex64(0.0f, -half_pi),
        complex64(0.0f, -half_pi),        complex64(0.0f, half_pi),
        complex64(0.0f, half_pi),         complex64(0.0f, -half_pi),
        complex64(0.0f, half_pi),         complex64(0.0f, -half_pi),
        complex64(3.12803e-15f, half_pi),
    };
    ComputeAndCompareR1<complex64>(&builder, expected, {},
                                   ErrorSpec{1e-4, 1e-4});
  }
  {
    // Verify large-magnitude real part (~5e-9) does not cancel to 0.0.
    XlaBuilder builder(TestName());
    auto z = ConstantR1<complex64>(&builder, {complex64(1e8f, 1e8f)});
    Real(Atanh(z));
    ComputeAndCompareR1<float>(&builder, {5e-9f}, {}, ErrorSpec{1e-12, 1e-3});
  }
  {
    // Verify near-pole (1, 2^-63) does not overflow to +inf.
    XlaBuilder builder(TestName());
    const float tiny_y = std::ldexp(1.0f, -63);
    auto z = ConstantR1<complex64>(&builder, {complex64(1.0f, tiny_y)});
    Real(Atanh(z));
    const float expected = std::atanh(std::complex<float>(1.0f, tiny_y)).real();
    ComputeAndCompareR1<float>(&builder, {expected}, {}, ErrorSpec{1e-4, 1e-4});
  }
  {
    // Verify NaN propagation in real/imag, including large finite y
    // (|y| >= safe_max), (NaN, +/-inf) -> (0, +/-pi/2), and signed -0.0 imag
    // in the overflow region.
    XlaBuilder builder(TestName());
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float max = std::numeric_limits<float>::max();
    const float half_pi = static_cast<float>(std::numbers::pi / 2.0);
    auto z = ConstantR1<complex64>(
        &builder,
        {complex64(nan, 0.0f), complex64(0.0f, nan), complex64(nan, nan),
         complex64(inf, nan), complex64(nan, 1e20f), complex64(nan, -1e20f),
         complex64(nan, inf), complex64(nan, -inf), complex64(inf, -0.0f),
         complex64(-inf, -0.0f), complex64(max, -0.0f)});
    Atanh(z);
    ComputeAndCompareR1<complex64>(
        &builder,
        {complex64(nan, nan), complex64(nan, nan), complex64(nan, nan),
         complex64(0.0f, nan), complex64(nan, nan), complex64(nan, nan),
         complex64(0.0f, half_pi), complex64(0.0f, -half_pi),
         complex64(0.0f, -half_pi), complex64(0.0f, -half_pi),
         complex64(0.0f, -half_pi)},
        {}, kErrorSpec);
  }
  {
    // Verify signed zero preservation in real part.
    XlaBuilder builder(TestName());
    auto z = ConstantR1<complex64>(
        &builder, {complex64(-0.0f, 0.0f), complex64(0.0f, 0.0f)});
    BitcastConvertType(Real(Atanh(z)), U32);
    ComputeAndCompareR1<uint32_t>(&builder, {0x80000000u, 0u}, {});
  }
}

TEST_F(MathTest, AtanhComplex128) {
  if (!test::BackendSupportsFloat64()) {
    GTEST_SKIP();
  }
  {
    XlaBuilder builder(TestName());
    auto inputs = ChloInteriorComplexGrid<double>();
    inputs.emplace_back(-0.99397588, -0.00042062782);
    inputs.emplace_back(0.99397588, -0.00085302145);
    inputs.emplace_back(-0.73795176, 0.08772590);
    Atanh(ConstantR1<complex128>(&builder, inputs));
    std::vector<complex128> expected;
    expected.reserve(inputs.size());
    for (complex128 z : inputs) {
      expected.push_back(std::atanh(z));
    }
    ComputeAndCompareR1<complex128>(&builder, expected, {},
                                    ErrorSpec{1e-12, 1e-12});
  }
  {
    XlaBuilder builder(TestName());
    const double max = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    const double half_pi = std::numbers::pi / 2.0;
    auto z = ConstantR1<complex128>(
        &builder, {complex128(max, max), complex128(-max, -max),
                   complex128(inf, 0.0), complex128(-inf, -1.0),
                   complex128(0.0, inf), complex128(1e150, 1e150)});
    Atanh(z);
    std::vector<complex128> expected = {
        complex128(0.0, half_pi), complex128(0.0, -half_pi),
        complex128(0.0, half_pi), complex128(0.0, -half_pi),
        complex128(0.0, half_pi), complex128(5e-151, half_pi),
    };
    ComputeAndCompareR1<complex128>(&builder, expected, {},
                                    ErrorSpec{1e-12, 1e-12});
  }
  {
    // Verify near-pole (1, 2^-512) does not overflow to +inf.
    XlaBuilder builder(TestName());
    const double tiny_y = std::ldexp(1.0, -512);
    auto z = ConstantR1<complex128>(&builder, {complex128(1.0, tiny_y)});
    Real(Atanh(z));
    const double expected =
        std::atanh(std::complex<double>(1.0, tiny_y)).real();
    ComputeAndCompareR1<double>(&builder, {expected}, {},
                                ErrorSpec{1e-12, 1e-12});
  }
  {
    XlaBuilder builder(TestName());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double half_pi = std::numbers::pi / 2.0;
    auto z = ConstantR1<complex128>(
        &builder,
        {complex128(nan, 0.0), complex128(0.0, nan), complex128(inf, nan),
         complex128(nan, 1e35), complex128(nan, -1e35), complex128(nan, inf),
         complex128(inf, -0.0)});
    Atanh(z);
    ComputeAndCompareR1<complex128>(
        &builder,
        {complex128(nan, nan), complex128(nan, nan), complex128(0.0, nan),
         complex128(nan, nan), complex128(nan, nan), complex128(0.0, half_pi),
         complex128(0.0, -half_pi)},
        {}, ErrorSpec{1e-12, 1e-12});
  }
}

TEST_F(MathTest, Lgamma) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 1.5,
                                        2.5, -1.5, -3.5, -5.5});
  Lgamma(x);

  std::vector<float> expected = {
      0,
      0,
      static_cast<float>(std::log(2)),
      static_cast<float>(std::log(6)),
      static_cast<float>(std::log(24)),
      static_cast<float>(std::log(120)),
      static_cast<float>(std::log(std::numbers::pi) / 2),
      static_cast<float>(std::log(std::numbers::pi) / 2 - std::log(2)),
      static_cast<float>(std::log(std::numbers::pi) / 2 - std::log(4) +
                         std::log(3)),
      static_cast<float>(std::log(std::numbers::pi) / 2 - std::log(3) +
                         std::log(4)),
      static_cast<float>(std::log(std::numbers::pi) / 2 - std::log(105) +
                         std::log(16)),
      static_cast<float>(std::log(std::numbers::pi) / 2 - std::log(10395) +
                         std::log(64))};
  ComputeAndCompareR1<float>(&builder, expected, {}, ErrorSpec{0.001});
}

TEST_F(MathTest, LgammaF16) {
  SetFastMathDisabled(true);

  XlaBuilder b(TestName());

  // These seemingly arbitrary inputs came from debugging the lgamma
  // implementation against a test which tried all possible f16 values.
  auto x = ConstantR1<half>(&b, {
                                    half(-7360.0),
                                    half(-4066.0),
                                    half(-5.9605e-08),
                                });
  Lgamma(x);
  std::vector<half> expected = {
      std::numeric_limits<half>::infinity(),
      std::numeric_limits<half>::infinity(),
      half(16.64),
  };
  ComputeAndCompareR1<half>(&b, expected, {}, ErrorSpec{0.1});
}

TEST_F(MathTest, Digamma) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {1.0, 0.5, 1 / 3.0, 0.25, 1 / 6.0, 0.125,
                                        2.0, 3.0, 4.0, 6.0, 8.0, 9.0});
  Digamma(x);

  constexpr double euler_mascheroni =
      0.57721566490153286060651209008240243104215933593992;
  std::vector<float> expected = {
      static_cast<float>(-euler_mascheroni),
      static_cast<float>(-2 * std::log(2) - euler_mascheroni),
      static_cast<float>(-std::numbers::pi / 2 / std::sqrt(3) -
                         3 * std::log(3) / 2 - euler_mascheroni),
      static_cast<float>(-std::numbers::pi / 2 - 3 * std::log(2) -
                         euler_mascheroni),
      static_cast<float>(-std::numbers::pi * std::sqrt(3) / 2 -
                         2 * std::log(2) - 3 * std::log(3) / 2 -
                         euler_mascheroni),
      static_cast<float>(-std::numbers::pi / 2 - 4 * std::log(2) -
                         (std::numbers::pi + std::log(2 + std::sqrt(2)) -
                          std::log(2 - std::sqrt(2))) /
                             std::sqrt(2) -
                         euler_mascheroni),
      static_cast<float>(1 - euler_mascheroni),
      static_cast<float>(1.5 - euler_mascheroni),
      static_cast<float>(11 / 6.0 - euler_mascheroni),
      static_cast<float>(137 / 60.0 - euler_mascheroni),
      static_cast<float>(363 / 140.0 - euler_mascheroni),
      static_cast<float>(761 / 280.0 - euler_mascheroni)};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, DigammaPoles) {
  // digamma has a pole at zero and at every negative integer. At zero the limit
  // is -inf from the right and +inf from the left, so the sign of the zero
  // picks the side; at the negative integers nothing picks a side, so return
  // nan.
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(&builder, {0.0, -0.0, -1.0, -2.0, -10.0, -1.5});
  Digamma(x);

  constexpr double euler_mascheroni =
      0.57721566490153286060651209008240243104215933593992;
  std::vector<float> expected = {
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::quiet_NaN(),
      // digamma(-1.5) = 2/3 + 2 - 2 * log(2) - euler_mascheroni.
      static_cast<float>(2 / 3.0 + 2 - 2 * std::log(2) - euler_mascheroni)};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, PolygammaNegativeInputs) {
  // Regression test for https://github.com/jax-ml/jax/issues/37635.
  // Polygamma for n >= 1 and x < 0 (non-integer) previously produced
  // catastrophically wrong results because Zeta's Euler-Maclaurin expansion
  // requires q > 0.  The fix applies the reflection formula
  //   psi^(n)(x) = (-1)^n * psi^(n)(1-x) - g_n(x)
  // so that Zeta is only called with a positive argument.
  //
  // Golden values generated by scipy.special.polygamma.
  XlaBuilder builder(TestName());
  // n=1 (trigamma) at several negative non-integer inputs.
  auto n1 = ConstantR1<float>(&builder, {1, 1, 1, 1, 1});
  auto x1 = ConstantR1<float>(&builder, {-0.5f, -3.3f, -8.5f, -9.5f, -16.5f});
  Polygamma(n1, x1);
  std::vector<float> expected_n1 = {8.934802f, 14.81774f, 9.758607f, 9.769687f,
                                    9.810798f};
  // Use a relaxed tolerance: the reflection formula introduces one extra
  // trigonometric evaluation, so float32 accuracy is ~1e-4.
  ErrorSpec tol(/*aabs=*/1e-2, /*arel=*/1e-4);
  ComputeAndCompareR1<float>(&builder, expected_n1, {}, tol);

  // n=2 (tetragamma).
  XlaBuilder builder2(TestName());
  auto n2 = ConstantR1<float>(&builder2, {2, 2});
  auto x2 = ConstantR1<float>(&builder2, {-0.5f, -8.5f});
  Polygamma(n2, x2);
  std::vector<float> expected_n2 = {-0.8287966f, -0.01230785f};
  ComputeAndCompareR1<float>(&builder2, expected_n2, {}, tol);

  // n=3 (pentagamma).
  XlaBuilder builder3(TestName());
  auto n3 = ConstantR1<float>(&builder3, {3, 3});
  auto x3 = ConstantR1<float>(&builder3, {-0.5f, -3.3f});
  Polygamma(n3, x3);
  std::vector<float> expected_n3 = {193.4091f, 768.9857f};
  ComputeAndCompareR1<float>(&builder3, expected_n3, {}, tol);

  // Positive inputs must be unchanged by the fix.
  XlaBuilder builder4(TestName());
  auto n4 = ConstantR1<float>(&builder4, {1, 1, 2});
  auto x4 = ConstantR1<float>(&builder4, {0.5f, 2.0f, 1.5f});
  Polygamma(n4, x4);
  std::vector<float> expected_pos = {4.934802f, 0.6449341f, -0.8287966f};
  ComputeAndCompareR1<float>(&builder4, expected_pos, {}, kErrorSpec);
}
TEST_F(MathTest, Igamma) {
  XlaBuilder builder(TestName());
  auto a = ConstantR3FromArray3D<float>(
      &builder,
      {{{0.3760359, 1.62685306, 0.53327996, 1.5111382, 0.3521143},
        {1.79378175, 1.05317882, 0.85049253, 1.399534, 0.22073882},
        {1.17725309, 0.90727209, 1.32418503, 1.53238533, 0.51984756}}});
  auto x = ConstantR3FromArray3D<float>(
      &builder,
      {{{0.56420934, 8.97671773, 2.81068609, 4.50655124, 2.88178617},
        {1.01795164, 8.86298411, 0.29232942, 8.17661015, 5.67652269},
        {1.59959565, 0.54463897, 0.6585252, 9.83192283, 3.93372669}}});

  Igamma(a, x);
  // Golden values generated by scipy.special.gammainc
  Array3D<float> expected = {
      {{0.78746926, 0.99940502, 0.98028261, 0.97033807, 0.99054696},
       {0.33265522, 0.99983558, 0.32599159, 0.99923275, 0.99980893},
       {0.74343963, 0.46703197, 0.33923541, 0.99978511, 0.99460685}}};
  ComputeAndCompareR3<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, IgammaSpecialValues) {
  SetFastMathDisabled(true);
  XlaBuilder builder(TestName());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto a =
      ConstantR1<float>(&builder, {nan, nan, 0.53327996, -6.00773744602e+37,
                                   -1.3937809742e+31, -23.351348877});
  auto x = ConstantR1<float>(
      &builder, {nan, 8.97671773, nan, nan, 0.0, 6.02455484352e-39});

  Igamma(a, x);
  std::vector<float> expected = {nan, nan, nan, nan, nan, nan};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, IgammaF16) {
  SetFastMathDisabled(true);

  XlaBuilder builder(TestName());

  auto a = ConstantR3FromArray3D<half>(
      &builder,
      {{{half(0.37603), half(1.6268), half(0.53327), half(1.5111)},
        {half(1.79378), half(1.05317), half(0.85049), half(1.3995)},
        {half(1.17725), half(0.90727), half(1.32418), half(1.5323)}}});

  Igamma(a, a);

  // Golden values generated by scipy.special.gammainc
  Array3D<half> expected = {
      {{half(0.7068214), half(0.6041154), half(0.67748886), half(0.60799426)},
       {half(0.599202), half(0.6288743), half(0.64280254), half(0.6121421)},
       {half(0.6220287), half(0.6384635), half(0.6152258), half(0.6072449)}}};
  ComputeAndCompareR3<half>(&builder, expected, {}, ErrorSpec{1e-3});
}

TEST_F(MathTest, Igammac) {
  XlaBuilder builder(TestName());
  auto a = ConstantR3FromArray3D<float>(
      &builder,
      {{{0.3760359, 1.62685306, 0.53327996, 1.5111382, 0.3521143},
        {1.79378175, 1.05317882, 0.85049253, 1.399534, 0.22073882},
        {1.17725309, 0.90727209, 1.32418503, 1.53238533, 0.51984756}}});
  auto x = ConstantR3FromArray3D<float>(
      &builder,
      {{{0.56420934, 8.97671773, 2.81068609, 4.50655124, 2.88178617},
        {1.01795164, 8.86298411, 0.29232942, 8.17661015, 5.67652269},
        {1.59959565, 0.54463897, 0.6585252, 9.83192283, 3.93372669}}});

  Igammac(a, x);
  // Golden values generated by scipy.special.gammaincc
  Array3D<float> expected = {{{2.12530741e-01, 5.94977775e-04, 1.97173867e-02,
                               2.96619296e-02, 9.45303689e-03},
                              {6.67344782e-01, 1.64421996e-04, 6.74008406e-01,
                               7.67252602e-04, 1.91071108e-04},
                              {2.56560373e-01, 5.32968026e-01, 6.60764593e-01,
                               2.14889688e-04, 5.39314824e-03}}};
  ComputeAndCompareR3<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, IgammacSpecialValues) {
  SetFastMathDisabled(true);
  XlaBuilder builder(TestName());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto a = ConstantR1<float>(
      &builder,
      {nan, nan, 0.53327996, nan, 0.6374078, -1.6019852, -0.24963307,
       0.53327996, 0.0, -2.0, -2.0, 0.53327996, 0.53327996, 0.53327996});
  auto x = ConstantR1<float>(
      &builder, {nan, 8.97671773, nan, 0.0, 0.6374078, -1.6019852, -0.24963307,
                 -1.0, 2.0, 0.0, inf, 0.0, -0.0, inf});

  Igammac(a, x);
  // Domain errors (x < 0, a <= 0) and NaN inputs give NaN as in Eigen and
  // Igamma; igammac(a, 0) = 1 and igammac(a, inf) = 0 for a > 0.
  std::vector<float> expected = {nan, nan, nan, nan, 0.33642888, nan, nan,
                                 nan, nan, nan, nan, 1.0,        1.0, 0.0};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, IgammacF16) {
  SetFastMathDisabled(true);

  XlaBuilder builder(TestName());

  auto a = ConstantR3FromArray3D<half>(
      &builder,
      {{{half(0.37603), half(1.6268), half(0.53327), half(1.5111)},
        {half(1.79378), half(1.05317), half(0.85049), half(1.3995)},
        {half(1.17725), half(0.90727), half(1.32418), half(1.5323)}}});

  Igammac(a, a);

  // Golden values generated by scipy.special.gammaincc
  Array3D<half> expected = {
      {{half(0.29317862), half(0.39588454), half(0.32251117), half(0.39200574)},
       {half(0.40079802), half(0.37112573), half(0.35719746), half(0.3878579)},
       {half(0.3779713), half(0.36153653), half(0.38477424),
        half(0.39275512)}}};
  ComputeAndCompareR3<half>(&builder, expected, {}, ErrorSpec{1e-4});
}

TEST_F(MathTest, RegularizedIncompleteBeta) {
  XlaBuilder builder(TestName());
  // The last two cases have a parameter large enough to overflow the products
  // in the continued fraction's partial numerators in float32.
  auto a = ConstantR1<float>(&builder, {3.0, 2.0, 100.0, 1e20});
  auto b = ConstantR1<float>(&builder, {5.0, 0.5, 1e20, 100.0});
  auto x = ConstantR1<float>(&builder, {0.3, 0.9, 0.5, 0.5});

  RegularizedIncompleteBeta(a, b, x);
  // Golden values generated by scipy.special.betainc
  std::vector<float> expected = {0.3529305, 0.54146974, 1.0, 0.0};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, RoundToEven) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(
      &builder, {-1.4, -1.5, -2.5, -0.5, 0, 0.5, 1.5, 2.5, 3.5, 4.5});
  RoundToEven(x);

  std::vector<float> expected = {-1.0, -2.0, -2.0, -0.0, 0,
                                 0.0,  2.0,  2.0,  4.0,  4.0};

  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, ErfRejectsComplexInputs) {
  XlaBuilder b(TestName());
  auto x = ConstantR1<std::complex<float>>(&b, {{0, 0}});
  Erf(x);
  EXPECT_FALSE(b.Build().status().ok());
}

TEST_F(MathTest, ErfcRejectsComplexInputs) {
  XlaBuilder b(TestName());
  auto x = ConstantR1<std::complex<float>>(&b, {{0, 0}});
  Erfc(x);
  EXPECT_FALSE(b.Build().status().ok());
}

TEST_F(MathTest, LgammaRejectsComplexInputs) {
  XlaBuilder b(TestName());
  auto x = ConstantR1<std::complex<float>>(&b, {{0, 0}});
  Lgamma(x);
  EXPECT_FALSE(b.Build().status().ok());
}

TEST_F(MathTest, DigammaRejectsComplexInputs) {
  XlaBuilder b(TestName());
  auto x = ConstantR1<std::complex<float>>(&b, {{0, 0}});
  Digamma(x);
  EXPECT_FALSE(b.Build().status().ok());
}

TEST_F(MathTest, RoundToEvenRejectsComplexInputs) {
  XlaBuilder b(TestName());
  auto x = ConstantR1<std::complex<float>>(&b, {{0, 0}});
  RoundToEven(x);
  EXPECT_FALSE(b.Build().status().ok());
}

TEST_F(MathTest, BesselI0eFloat) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(
      &builder,
      {-20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0,
       2.0,   4.0,   6.0,   8.0,   10.0,  12.0,  14.0, 16.0, 18.0, 20.0});
  BesselI0e(x);

  // Values were generated through scipy via scipy.special.i0e.
  std::vector<float> expected = {0.0897803118848,
                                 0.0947062952128,
                                 0.100544127361,
                                 0.107615251671,
                                 0.116426221213,
                                 0.127833337163,
                                 0.143431781857,
                                 0.16665743264,
                                 0.207001921224,
                                 0.308508322554,
                                 1.0,
                                 0.308508322554,
                                 0.207001921224,
                                 0.16665743264,
                                 0.143431781857,
                                 0.127833337163,
                                 0.116426221213,
                                 0.107615251671,
                                 0.100544127361,
                                 0.0947062952128,
                                 0.0897803118848};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, BesselI0eDouble) {
  if (test::DeviceTypeIs(test::kTpu)) {
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto x = ConstantR1<double>(
      &builder,
      {-20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0,
       2.0,   4.0,   6.0,   8.0,   10.0,  12.0,  14.0, 16.0, 18.0, 20.0});
  BesselI0e(x);

  // Values were generated through scipy via scipy.special.i0e.
  std::vector<double> expected = {0.0897803118848,
                                  0.0947062952128,
                                  0.100544127361,
                                  0.107615251671,
                                  0.116426221213,
                                  0.127833337163,
                                  0.143431781857,
                                  0.16665743264,
                                  0.207001921224,
                                  0.308508322554,
                                  1.0,
                                  0.308508322554,
                                  0.207001921224,
                                  0.16665743264,
                                  0.143431781857,
                                  0.127833337163,
                                  0.116426221213,
                                  0.107615251671,
                                  0.100544127361,
                                  0.0947062952128,
                                  0.0897803118848};
  ComputeAndCompareR1<double>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, BesselI1eFloat) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<float>(
      &builder,
      {-20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0,
       2.0,   4.0,   6.0,   8.0,   10.0,  12.0,  14.0, 16.0, 18.0, 20.0});
  BesselI1e(x);

  // Values were generated through scipy via scipy.special.i1e.
  std::vector<float> expected = {-0.0875062221833,
                                 -0.092036796872,
                                 -0.0973496147565,
                                 -0.103697667463,
                                 -0.11146429929,
                                 -0.121262681384,
                                 -0.134142493293,
                                 -0.152051459309,
                                 -0.178750839502,
                                 -0.215269289249,
                                 0.0,
                                 0.215269289249,
                                 0.178750839502,
                                 0.152051459309,
                                 0.134142493293,
                                 0.121262681384,
                                 0.11146429929,
                                 0.103697667463,
                                 0.0973496147565,
                                 0.092036796872,
                                 0.0875062221833};
  ComputeAndCompareR1<float>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, BesselI1eDouble) {
  if (test::DeviceTypeIs(test::kTpu)) {
    GTEST_SKIP();
  }
  XlaBuilder builder(TestName());
  auto x = ConstantR1<double>(
      &builder,
      {-20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0,
       2.0,   4.0,   6.0,   8.0,   10.0,  12.0,  14.0, 16.0, 18.0, 20.0});
  BesselI1e(x);

  // Values were generated through scipy via scipy.special.i1e.
  std::vector<double> expected = {-0.0875062221833,
                                  -0.092036796872,
                                  -0.0973496147565,
                                  -0.103697667463,
                                  -0.11146429929,
                                  -0.121262681384,
                                  -0.134142493293,
                                  -0.152051459309,
                                  -0.178750839502,
                                  -0.215269289249,
                                  0.0,
                                  0.215269289249,
                                  0.178750839502,
                                  0.152051459309,
                                  0.134142493293,
                                  0.121262681384,
                                  0.11146429929,
                                  0.103697667463,
                                  0.0973496147565,
                                  0.092036796872,
                                  0.0875062221833};
  ComputeAndCompareR1<double>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, AcosComplexValues) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<std::complex<float>>(
      &builder, {{0, 0}, {0, 1}, {1, 1}, {0.8, 0.2}});

  Acos(x);
  std::vector<std::complex<float>> expected = {
      {1.5707963267948966, 0},
      {1.5707963267948966, -0.881373587019543},
      {0.9045568943023814, -1.0612750619050357},
      {0.7011246914497526, -0.30527648462436596}};
  ComputeAndCompareR1<std::complex<float>>(&builder, expected, {}, kErrorSpec);
}

TEST_F(MathTest, ZetaF64) {
  XlaBuilder builder(TestName());
  auto x = ConstantR1<double>(&builder, {2.0});
  auto q = ConstantR1<double>(&builder, {1.0});
  Zeta(x, q);
  std::vector<double> expected = {1.64493406684823};

  ComputeAndCompareR1<double>(&builder, expected, {},
                              ErrorSpec{0.00000000000001});
}

TEST_F(MathTest, ZetaLargeQ) {
  XlaBuilder builder(TestName());
  const float inf = std::numeric_limits<float>::infinity();
  auto x = ConstantR1<float>(&builder, {2.0f, 4.0f, 4.0f});
  auto q = ConstantR1<float>(&builder, {inf, inf, 1e12f});
  Zeta(x, q);
  std::vector<float> expected = {0.0f, 0.0f, 1e-36f / 3.0f};

  ComputeAndCompareR1<float>(&builder, expected, {},
                             ErrorSpec{/*aabs=*/0.0, /*arel=*/1e-4});

  if (test::BackendSupportsFloat64()) {
    XlaBuilder builder_f64(TestName());
    const double inf_f64 = std::numeric_limits<double>::infinity();
    auto x_f64 = ConstantR1<double>(&builder_f64, {2.0, 4.0, 4.0});
    auto q_f64 = ConstantR1<double>(&builder_f64, {inf_f64, inf_f64, 1e100});
    Zeta(x_f64, q_f64);
    std::vector<double> expected_f64 = {0.0, 0.0, 1e-300 / 3.0};

    ComputeAndCompareR1<double>(&builder_f64, expected_f64, {},
                                ErrorSpec{/*aabs=*/0.0, /*arel=*/1e-12});
  }
}

TEST_F(MathTest, IgammaDynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  // Logical shape is identical, but one operand carries a dynamic-dimension
  // bit.
  Shape shape_a = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  shape_x.set_dynamic_dimension(0, true);
  XlaOp a = Parameter(&builder, 0, shape_a, "a");
  XlaOp x = Parameter(&builder, 1, shape_x, "x");
  Igamma(a, x);
  EXPECT_OK(builder.Build().status());
}

TEST_F(MathTest, IgammacDynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  Shape shape_a = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  shape_x.set_dynamic_dimension(0, true);
  XlaOp a = Parameter(&builder, 0, shape_a, "a");
  XlaOp x = Parameter(&builder, 1, shape_x, "x");
  Igammac(a, x);
  EXPECT_OK(builder.Build().status());
}

TEST_F(MathTest, IgammaGradADynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  Shape shape_a = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  shape_x.set_dynamic_dimension(0, true);
  XlaOp a = Parameter(&builder, 0, shape_a, "a");
  XlaOp x = Parameter(&builder, 1, shape_x, "x");
  IgammaGradA(a, x);
  EXPECT_OK(builder.Build().status());
}

TEST_F(MathTest, RandomGammaGradDynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  Shape shape_a = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  shape_x.set_dynamic_dimension(0, true);
  XlaOp a = Parameter(&builder, 0, shape_a, "a");
  XlaOp x = Parameter(&builder, 1, shape_x, "x");
  RandomGammaGrad(a, x);
  EXPECT_OK(builder.Build().status());
}

TEST_F(MathTest, ZetaDynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  // x is static; q carries a dynamic-dimension bit.
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_q = ShapeUtil::MakeShape(F32, {2, 2});
  shape_q.set_dynamic_dimension(0, true);
  XlaOp x = Parameter(&builder, 0, shape_x, "x");
  XlaOp q = Parameter(&builder, 1, shape_q, "q");
  Zeta(x, q);
  EXPECT_OK(builder.Build().status());
}

TEST_F(MathTest, PolygammaDynamicDimensionMismatch) {
  XlaBuilder builder(TestName());
  // n is static; x carries a dynamic-dimension bit.
  Shape shape_n = ShapeUtil::MakeShape(F32, {2, 2});
  Shape shape_x = ShapeUtil::MakeShape(F32, {2, 2});
  shape_x.set_dynamic_dimension(0, true);
  XlaOp n = Parameter(&builder, 0, shape_n, "n");
  XlaOp x = Parameter(&builder, 1, shape_x, "x");
  Polygamma(n, x);
  EXPECT_OK(builder.Build().status());
}

}  // namespace
}  // namespace xla
