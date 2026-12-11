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

namespace xla::codegen {
namespace {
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

#endif  // defined(__has_attribute) && __has_attribute(ext_vector_type) &&
        // defined(__has_builtin) && __has_builtin(__builtin_vectorelements)

}  // namespace
}  // namespace xla::codegen
