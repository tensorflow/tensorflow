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

#include "xla/codegen/intrinsic/cpp/ynnpack_unary.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/codegen/intrinsic/cpp/vector_ops.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_unary_ll.h"
#include "xla/codegen/intrinsic/test_matchers.h"
#include "xla/types.h"
#include "tsl/platform/denormal.h"

namespace xla::codegen {
namespace {
using ::testing::AnyOf;
using ::testing::HasSubstr;
using ::testing::Not;

TEST(YnnpackUnaryTest, BitcodeIsTargetIndependentAndVectorized) {
  if (llvm_ir::kYnnpackUnaryLlIr.empty()) {
    GTEST_SKIP();
  }
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, llvm_ir::kYnnpackUnaryLlIr);
  std::string ir;
  llvm::raw_string_ostream stream(ir);
  module->print(stream, nullptr);

  EXPECT_THAT(ir, HasSubstr("xla.exp.v4f32"));
  EXPECT_THAT(ir, HasSubstr("xla.exp.v2f64"));
  EXPECT_THAT(ir, HasSubstr("xla.expm1.v4f32"));
  EXPECT_THAT(ir, HasSubstr("xla.expm1.v2f64"));
  EXPECT_THAT(ir, HasSubstr("xla.log.v4f32"));
  EXPECT_THAT(ir, HasSubstr("xla.log.v2f64"));
  EXPECT_THAT(ir, HasSubstr("xla.log1p.v4f32"));
  EXPECT_THAT(ir, HasSubstr("xla.log1p.v2f64"));
  EXPECT_THAT(ir, Not(HasSubstr("llvm.x86")));
  EXPECT_THAT(ir, Not(HasSubstr("llvm.aarch64")));
}

#if defined(__has_attribute) && __has_attribute(ext_vector_type) && \
    defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

using ::xla::codegen::intrinsic::NearUlps;

float xla_exp_f32(float x) {
  return xla_exp_v4f32(Vec4f{x, 0.0f, 0.0f, 0.0f})[0];
}
double xla_exp_f64(double x) { return xla_exp_v2f64(Vec2d{x, 0.0})[0]; }

float xla_expm1_f32(float x) {
  return xla_expm1_v4f32(Vec4f{x, 0.0f, 0.0f, 0.0f})[0];
}
double xla_expm1_f64(double x) { return xla_expm1_v2f64(Vec2d{x, 0.0})[0]; }

// The float32 result rounded from the double-precision libm result.
float RefExpF32(float x) {
  return static_cast<float>(std::exp(static_cast<double>(x)));
}

TEST(YnnpackUnaryTest, ExpF32SpecialValues) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(xla_exp_f32(0.0f), 1.0f);
  EXPECT_EQ(xla_exp_f32(-0.0f), 1.0f);
  EXPECT_EQ(xla_exp_f32(kInf), kInf);
  EXPECT_EQ(xla_exp_f32(-kInf), 0.0f);
  EXPECT_TRUE(std::isnan(xla_exp_f32(std::numeric_limits<float>::quiet_NaN())));
  // ln(FLT_MAX) is between these two.
  EXPECT_THAT(xla_exp_f32(0x1.62e42ep+6f),
              NearUlps<float>(RefExpF32(0x1.62e42ep+6f), 1));
  EXPECT_EQ(xla_exp_f32(0x1.62e430p+6f), kInf);
  EXPECT_EQ(xla_exp_f32(1000.0f), kInf);
  // Below ln(FLT_TRUE_MIN).
  EXPECT_EQ(xla_exp_f32(-104.0f), 0.0f);
  EXPECT_EQ(xla_exp_f32(-1000.0f), 0.0f);
}

TEST(YnnpackUnaryTest, ExpF32IsWithinOneUlp) {
  const uint32_t max_pos_bits = absl::bit_cast<uint32_t>(0x1.62e42ep+6f);
  const uint32_t max_neg_bits = absl::bit_cast<uint32_t>(
      std::nextafter(-std::log(std::numeric_limits<float>::min()), 0.0f));
  // Prime stride (~22k inputs across all binades).
  constexpr uint32_t kStep = 99991;
  for (uint32_t bits = 0; bits <= max_pos_bits; bits += kStep) {
    float x = absl::bit_cast<float>(bits);
    EXPECT_THAT(xla_exp_f32(x), NearUlps<float>(RefExpF32(x), 1))
        << "x = " << x;
    if (bits <= max_neg_bits) {
      EXPECT_THAT(xla_exp_f32(-x), NearUlps<float>(RefExpF32(-x), 1))
          << "x = " << -x;
    }
  }
}

TEST(YnnpackUnaryTest, ExpF64SpecialValues) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(xla_exp_f64(0.0), 1.0);
  EXPECT_EQ(xla_exp_f64(-0.0), 1.0);
  EXPECT_EQ(xla_exp_f64(kInf), kInf);
  EXPECT_EQ(xla_exp_f64(-kInf), 0.0);
  EXPECT_TRUE(
      std::isnan(xla_exp_f64(std::numeric_limits<double>::quiet_NaN())));
  // ln(DBL_MAX) is between these two.
  EXPECT_THAT(xla_exp_f64(0x1.62e42fefa39efp+9),
              NearUlps<double>(std::exp(0x1.62e42fefa39efp+9), 1));
  EXPECT_EQ(xla_exp_f64(0x1.62e42fefa39f0p+9), kInf);
  EXPECT_EQ(xla_exp_f64(1.0e4), kInf);
  // Below ln(DBL_TRUE_MIN).
  EXPECT_EQ(xla_exp_f64(-746.0), 0.0);
  EXPECT_EQ(xla_exp_f64(-1.0e4), 0.0);
}

TEST(YnnpackUnaryTest, ExpF64IsWithinOneUlp) {
  const uint64_t max_pos_bits = absl::bit_cast<uint64_t>(0x1.62e42fefa39efp+9);
  const uint64_t max_neg_bits = absl::bit_cast<uint64_t>(
      std::nextafter(-std::log(std::numeric_limits<double>::min()), 0.0));
  // Prime stride (~23k inputs across all binades).
  constexpr uint64_t kStep = 400'000'000'000'037ULL;
  for (uint64_t bits = 0; bits <= max_pos_bits; bits += kStep) {
    double x = absl::bit_cast<double>(bits);
    EXPECT_THAT(xla_exp_f64(x), NearUlps<double>(std::exp(x), 1))
        << "x = " << x;
    if (bits <= max_neg_bits) {
      EXPECT_THAT(xla_exp_f64(-x), NearUlps<double>(std::exp(-x), 1))
          << "x = " << -x;
    }
  }
}

// The float32 result rounded from the double-precision libm result.
float RefExpm1F32(float x) {
  return static_cast<float>(std::expm1(static_cast<double>(x)));
}

TEST(YnnpackUnaryTest, Expm1F32SpecialValues) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(xla_expm1_f32(0.0f), 0.0f);
  EXPECT_FALSE(std::signbit(xla_expm1_f32(0.0f)));
  EXPECT_EQ(xla_expm1_f32(-0.0f), 0.0f);
  EXPECT_TRUE(std::signbit(xla_expm1_f32(-0.0f)));
  EXPECT_EQ(xla_expm1_f32(kInf), kInf);
  EXPECT_EQ(xla_expm1_f32(-kInf), -1.0f);
  EXPECT_TRUE(
      std::isnan(xla_expm1_f32(std::numeric_limits<float>::quiet_NaN())));
  EXPECT_TRUE(
      std::isnan(xla_expm1_f32(std::numeric_limits<float>::signaling_NaN())));
  EXPECT_EQ(xla_expm1_f32(std::numeric_limits<float>::min()),
            std::numeric_limits<float>::min());
  EXPECT_EQ(xla_expm1_f32(-std::numeric_limits<float>::min()),
            -std::numeric_limits<float>::min());
  EXPECT_EQ(xla_expm1_f32(std::numeric_limits<float>::denorm_min()),
            std::numeric_limits<float>::denorm_min());
  EXPECT_EQ(xla_expm1_f32(-std::numeric_limits<float>::denorm_min()),
            -std::numeric_limits<float>::denorm_min());
  // ln(FLT_MAX) is between these two.
  EXPECT_THAT(xla_expm1_f32(0x1.62e42ep+6f),
              NearUlps<float>(RefExpm1F32(0x1.62e42ep+6f), 1));
  EXPECT_EQ(xla_expm1_f32(0x1.62e430p+6f), kInf);
  EXPECT_EQ(xla_expm1_f32(1000.0f), kInf);
  // Saturation to -1.0f and cancellation regions near +/-ln(2)/2 and +/-ln(2).
  EXPECT_EQ(xla_expm1_f32(-20.0f), -1.0f);
  EXPECT_EQ(xla_expm1_f32(-1000.0f), -1.0f);
  for (float x : {-17.32868f, -0.69314718f, -0.34657359f, 0.34657359f,
                  0.69314718f, 17.0f}) {
    EXPECT_THAT(xla_expm1_f32(x), NearUlps<float>(RefExpm1F32(x), 1))
        << "x = " << x;
  }
}

TEST(YnnpackUnaryTest, Expm1F32IsWithinOneUlp) {
  const uint32_t max_pos_bits = absl::bit_cast<uint32_t>(0x1.62e42ep+6f);
  // Prime stride (~22k inputs across all binades).
  constexpr uint32_t kStep = 99991;
  for (uint32_t bits = 0; bits <= max_pos_bits; bits += kStep) {
    float x = absl::bit_cast<float>(bits);
    EXPECT_THAT(xla_expm1_f32(x), NearUlps<float>(RefExpm1F32(x), 1))
        << "x = " << x;
    EXPECT_THAT(xla_expm1_f32(-x), NearUlps<float>(RefExpm1F32(-x), 1))
        << "x = " << -x;
  }
}

TEST(YnnpackUnaryTest, Expm1F64SpecialValues) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(xla_expm1_f64(0.0), 0.0);
  EXPECT_FALSE(std::signbit(xla_expm1_f64(0.0)));
  EXPECT_EQ(xla_expm1_f64(-0.0), 0.0);
  EXPECT_TRUE(std::signbit(xla_expm1_f64(-0.0)));
  EXPECT_EQ(xla_expm1_f64(kInf), kInf);
  EXPECT_EQ(xla_expm1_f64(-kInf), -1.0);
  EXPECT_TRUE(
      std::isnan(xla_expm1_f64(std::numeric_limits<double>::quiet_NaN())));
  EXPECT_TRUE(
      std::isnan(xla_expm1_f64(std::numeric_limits<double>::signaling_NaN())));
  EXPECT_EQ(xla_expm1_f64(std::numeric_limits<double>::min()),
            std::numeric_limits<double>::min());
  EXPECT_EQ(xla_expm1_f64(-std::numeric_limits<double>::min()),
            -std::numeric_limits<double>::min());
  EXPECT_EQ(xla_expm1_f64(std::numeric_limits<double>::denorm_min()),
            std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(xla_expm1_f64(-std::numeric_limits<double>::denorm_min()),
            -std::numeric_limits<double>::denorm_min());
  // ln(DBL_MAX) is between these two.
  EXPECT_THAT(xla_expm1_f64(0x1.62e42fefa39efp+9),
              NearUlps<double>(std::expm1(0x1.62e42fefa39efp+9), 1));
  EXPECT_EQ(xla_expm1_f64(0x1.62e42fefa39f0p+9), kInf);
  EXPECT_EQ(xla_expm1_f64(1.0e4), kInf);
  // Saturation to -1.0 and cancellation regions near +/-ln(2)/2 and +/-ln(2).
  EXPECT_EQ(xla_expm1_f64(-40.0), -1.0);
  EXPECT_EQ(xla_expm1_f64(-1.0e4), -1.0);
  for (double x : {-37.42994775023705, -0.6931471805599453, -0.3465735902799726,
                   0.3465735902799726, 0.6931471805599453, 37.0}) {
    EXPECT_THAT(xla_expm1_f64(x), NearUlps<double>(std::expm1(x), 1))
        << "x = " << x;
  }
}

TEST(YnnpackUnaryTest, Expm1F64IsWithinOneUlp) {
  const uint64_t max_pos_bits = absl::bit_cast<uint64_t>(0x1.62e42fefa39efp+9);
  // Prime stride (~23k inputs across all binades).
  constexpr uint64_t kStep = 400'000'000'000'037ULL;
  for (uint64_t bits = 0; bits <= max_pos_bits; bits += kStep) {
    double x = absl::bit_cast<double>(bits);
    EXPECT_THAT(xla_expm1_f64(x), NearUlps<double>(std::expm1(x), 1))
        << "x = " << x;
    EXPECT_THAT(xla_expm1_f64(-x), NearUlps<double>(std::expm1(-x), 1))
        << "x = " << -x;
  }
}

// float16 and bfloat16 expm1 go through the float32 kernel. The result has to
// be the rounding of the correctly rounded float32 value.
TEST(YnnpackUnaryTest, Expm1ExhaustiveF16AndBF16ViaF32) {
  for (uint32_t bits = 0; bits <= 0xFFFF; ++bits) {
    xla::half h = absl::bit_cast<xla::half>(static_cast<uint16_t>(bits));
    float xf = static_cast<float>(h);
    xla::half actual = static_cast<xla::half>(xla_expm1_f32(xf));
    xla::half expected = static_cast<xla::half>(RefExpm1F32(xf));
    if (std::isnan(static_cast<float>(expected))) {
      EXPECT_TRUE(std::isnan(static_cast<float>(actual)));
    } else {
      EXPECT_EQ(absl::bit_cast<uint16_t>(actual),
                absl::bit_cast<uint16_t>(expected))
          << "F16 mismatch at x = " << xf;
    }
  }

  for (uint32_t bits = 0; bits <= 0xFFFF; ++bits) {
    xla::bfloat16 bf =
        absl::bit_cast<xla::bfloat16>(static_cast<uint16_t>(bits));
    float xbf = static_cast<float>(bf);
    xla::bfloat16 actual = static_cast<xla::bfloat16>(xla_expm1_f32(xbf));
    xla::bfloat16 expected = static_cast<xla::bfloat16>(RefExpm1F32(xbf));
    if (std::isnan(static_cast<float>(expected))) {
      EXPECT_TRUE(std::isnan(static_cast<float>(actual)));
    } else {
      EXPECT_EQ(absl::bit_cast<uint16_t>(actual),
                absl::bit_cast<uint16_t>(expected))
          << "BF16 mismatch at x = " << xbf;
    }
  }
}

TEST(YnnpackUnaryTest, Expm1UnderFlushDenormals) {
  const float f32_subnormals[] = {
      std::numeric_limits<float>::denorm_min(),
      -std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::min() / 1024.0f,
      -std::numeric_limits<float>::min() / 1024.0f,
  };
  const double f64_subnormals[] = {
      std::numeric_limits<double>::denorm_min(),
      -std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::min() / 1024.0,
      -std::numeric_limits<double>::min() / 1024.0,
  };
  auto eval_f32_ftz = [](float x) {
    tsl::port::ScopedFlushDenormal flush;
    return xla_expm1_f32(x);
  };
  auto eval_f64_ftz = [](double x) {
    tsl::port::ScopedFlushDenormal flush;
    return xla_expm1_f64(x);
  };

  EXPECT_EQ(eval_f32_ftz(0.0f), 0.0f);
  EXPECT_FALSE(std::signbit(eval_f32_ftz(0.0f)));
  EXPECT_EQ(eval_f32_ftz(-0.0f), 0.0f);
  EXPECT_TRUE(std::signbit(eval_f32_ftz(-0.0f)));
  EXPECT_EQ(eval_f64_ftz(0.0), 0.0);
  EXPECT_FALSE(std::signbit(eval_f64_ftz(0.0)));
  EXPECT_EQ(eval_f64_ftz(-0.0), 0.0);
  EXPECT_TRUE(std::signbit(eval_f64_ftz(-0.0)));

  for (float x : f32_subnormals) {
    float y = eval_f32_ftz(x);
    EXPECT_THAT(absl::bit_cast<uint32_t>(y),
                AnyOf(absl::bit_cast<uint32_t>(std::copysign(0.0f, x)),
                      absl::bit_cast<uint32_t>(x)))
        << "x = " << x;
  }
  for (double x : f64_subnormals) {
    double y = eval_f64_ftz(x);
    EXPECT_THAT(absl::bit_cast<uint64_t>(y),
                AnyOf(absl::bit_cast<uint64_t>(std::copysign(0.0, x)),
                      absl::bit_cast<uint64_t>(x)))
        << "x = " << x;
  }

  for (float x :
       {std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
        -17.32868f, -0.34657359f, 0.34657359f, 17.0f, 0x1.62e42ep+6f}) {
    EXPECT_THAT(eval_f32_ftz(x), NearUlps<float>(RefExpm1F32(x), 1))
        << "x = " << x;
  }
  for (double x :
       {std::numeric_limits<double>::min(), -std::numeric_limits<double>::min(),
        -37.42994775023705, -0.3465735902799726, 0.3465735902799726, 37.0,
        0x1.62e42fefa39efp+9}) {
    EXPECT_THAT(eval_f64_ftz(x), NearUlps<double>(std::expm1(x), 1))
        << "x = " << x;
  }
}

#endif  // defined(__has_attribute) && __has_attribute(ext_vector_type) &&
        // defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

}  // namespace
}  // namespace xla::codegen
