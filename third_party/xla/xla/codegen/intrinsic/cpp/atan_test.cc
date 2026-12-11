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

#include "xla/codegen/intrinsic/cpp/atan.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/codegen/intrinsic/cpp/atan_ll.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/codegen/intrinsic/cpp/vector_ops.h"
#include "xla/codegen/intrinsic/test_matchers.h"

namespace xla::codegen {
namespace {
using ::testing::AnyOf;
using ::testing::ContainsRegex;
using ::testing::HasSubstr;
using ::testing::Not;
using ::xla::codegen::intrinsic::NearUlps;

float AtanF32(float x) { return atan_v4f32(Vec4f{x, 0.0f, 0.0f, 0.0f})[0]; }
double AtanF64(double x) { return atan_v2f64(Vec2d{x, 0.0})[0]; }

std::string GetFunctionIr(const llvm::Module& module, llvm::StringRef name) {
  llvm::Function* f = module.getFunction(name);
  if (f == nullptr) {
    return "";
  }
  std::string ir;
  llvm::raw_string_ostream stream(ir);
  f->print(stream);
  return ir;
}

void ExpectOnlyIntrinsicDeclarations(const llvm::Module& module) {
  for (const llvm::Function& f : module) {
    if (f.isDeclaration()) {
      EXPECT_TRUE(f.isIntrinsic()) << f.getName().str();
    }
    EXPECT_FALSE(f.hasPersonalityFn()) << f.getName().str();
  }
}

constexpr int kAtanF32Ulps = 3;
constexpr int kAtanF64Ulps = 2;

TEST(AtanTest, AtanIsVectorized) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, llvm_ir::kAtanLlIr);
  ASSERT_NE(module, nullptr);

  std::string ir;
  llvm::raw_string_ostream stream(ir);
  module->print(stream, nullptr);

  ExpectOnlyIntrinsicDeclarations(*module);
  EXPECT_THAT(ir, Not(ContainsRegex("llvm.atan")));
  EXPECT_THAT(ir, Not(ContainsRegex("llvm.x86")));
  EXPECT_THAT(ir, Not(ContainsRegex("llvm.aarch64")));

  // Verify the canonical 128-bit bitcode templates.
  struct Width {
    absl::string_view suffix;
    absl::string_view ir_type;
  };
  for (const Width& w :
       {Width{"v4f32", "<4 x float>"}, Width{"v2f64", "<2 x double>"}}) {
    SCOPED_TRACE(w.suffix);
    EXPECT_THAT(GetFunctionIr(*module, absl::StrCat("xla.atan.", w.suffix)),
                AnyOf(HasSubstr(absl::StrCat("fmuladd.", w.suffix)),
                      HasSubstr(absl::StrCat("fmul ", w.ir_type))));
  }
}

TEST(AtanTest, v2f64AtanIsCorrect) {
  Vec2d x = {0.5, -3.0};
  Vec2d y = atan_v2f64(x);
  for (int i = 0; i < 2; ++i) {
    EXPECT_THAT(y[i], NearUlps(std::atan(x[i]), kAtanF64Ulps));
  }
}

TEST(AtanTest, LinspaceInputsAtanfCorrectness) {
  constexpr float start = -100.0f;
  constexpr float end = 100.0f;
  constexpr int steps = 1000 * 16;
  constexpr float step = (end - start) / steps;

  for (int i = 0; i < steps; i += 4) {
    Vec4f x;
    for (int j = 0; j < 4; ++j) {
      x[j] = start + (i + j) * step;
    }
    Vec4f y = atan_v4f32(x);
    for (int j = 0; j < 4; ++j) {
      EXPECT_THAT(y[j], NearUlps(std::atan(x[j]), kAtanF32Ulps));
    }
  }
}

TEST(AtanTest, v4f32AtanIsCorrect) {
  Vec4f x = {1.0f, 2.0f, -1.0f, 4.0f};
  Vec4f y = atan_v4f32(x);
  for (int i = 0; i < 4; ++i) {
    EXPECT_THAT(y[i], NearUlps(std::atan(x[i]), kAtanF32Ulps));
  }
}

TEST(AtanTest, AtanEdgeCases) {
  constexpr float kPiOver2f = 1.57079632679489661923f;
  constexpr double kPiOver2 = 1.57079632679489661923;

  // Float NaN
  float nan_f = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(std::isnan(AtanF32(nan_f)));

  // Float Infinity
  float inf_f = std::numeric_limits<float>::infinity();
  EXPECT_NEAR(AtanF32(inf_f), kPiOver2f, 1e-6f);
  EXPECT_NEAR(AtanF32(-inf_f), -kPiOver2f, 1e-6f);

  // Double NaN
  double nan_d = std::numeric_limits<double>::quiet_NaN();
  EXPECT_TRUE(std::isnan(AtanF64(nan_d)));

  // Double Infinity
  double inf_d = std::numeric_limits<double>::infinity();
  EXPECT_NEAR(AtanF64(inf_d), kPiOver2, 1e-14);
  EXPECT_NEAR(AtanF64(-inf_d), -kPiOver2, 1e-14);
}

}  // namespace
}  // namespace xla::codegen
