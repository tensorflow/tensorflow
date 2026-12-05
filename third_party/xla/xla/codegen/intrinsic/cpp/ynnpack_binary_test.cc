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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/strings/str_cat.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_binary_ll.h"
#include "xla/codegen/intrinsic/simple_jit_runner.h"
#include "xla/codegen/intrinsic/test_matchers.h"
#include "tsl/platform/denormal.h"

namespace xla::codegen {
namespace {

using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Not;
using ::xla::codegen::intrinsic::JitRunner;
using ::xla::codegen::intrinsic::NearUlps;

constexpr int kPowMaxUlps = 1;

llvm::FunctionType* BinaryType(llvm::Type* type) {
  return llvm::FunctionType::get(type, {type, type}, /*isVarArg=*/false);
}

template <typename T, size_t N>
std::vector<T> EvalPowFromIr(
    const std::vector<std::pair<T, T>>& inputs,
    std::optional<bool> flush_denormals = std::nullopt) {
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::TargetMachine> target_machine =
      intrinsic::CreateHostTargetMachine();
  auto module = std::make_unique<llvm::Module>("pow_test", *context);
  module->setDataLayout(target_machine->createDataLayout());
  module->setTargetTriple(target_machine->getTargetTriple());
  CppGenIntrinsicLibrary(llvm_ir::kYnnpackBinaryLlIr, "ynnpack_binary")
      .LinkIntoModule(*module);

  const char* elem = sizeof(T) == 4 ? "f32" : "f64";
  std::string type_name =
      N == 1 ? std::string(elem) : absl::StrCat("v", N, elem);
  std::string name = absl::StrCat("xla.pow.", type_name, ".", type_name);

  llvm::Type* scalar_ty = llvm::Type::getScalarTy<T>(*context);
  llvm::Type* ir_ty = N == 1 ? scalar_ty
                             : llvm::VectorType::get(
                                   scalar_ty, llvm::ElementCount::getFixed(N));
  llvm::Function* fn = GetCppGenFunction(module.get(), name, BinaryType(ir_ty));
  if (fn == nullptr) {
    ADD_FAILURE() << "Missing function: " << name;
    return {};
  }
  EXPECT_TRUE(fn->hasFnAttribute(llvm::Attribute::AlwaysInline)) << name;
  fn->setLinkage(llvm::Function::ExternalLinkage);

  JitRunner jit(std::move(module), std::move(context));

  std::optional<tsl::port::ScopedFlushDenormal> flush;
  std::optional<tsl::port::ScopedDontFlushDenormal> no_flush;
  if (flush_denormals.has_value()) {
    if (*flush_denormals) {
      flush.emplace();
    } else {
      no_flush.emplace();
    }
  }

  std::vector<T> results;
  results.reserve(inputs.size());
  if constexpr (N == 1) {
    auto pow_fn = jit.GetScalarFn<T(T, T)>(name);
    for (const auto& [x, y] : inputs) {
      results.push_back(pow_fn(x, y));
    }
  } else {
    auto pow_fn = jit.GetVectorizedFn<N, T, T, T>(name);
    for (size_t i = 0; i < inputs.size(); i += N) {
      size_t count = std::min(N, inputs.size() - i);
      std::array<T, N> xs;
      std::array<T, N> ys;
      xs.fill(T{1});
      ys.fill(T{1});
      for (size_t j = 0; j < count; ++j) {
        xs[j] = inputs[i + j].first;
        ys[j] = inputs[i + j].second;
      }
      std::array<T, N> out = pow_fn(xs, ys);
      results.insert(results.end(), out.begin(), out.begin() + count);
    }
  }
  return results;
}

TEST(YnnpackBinaryTest, BitcodeIsTargetIndependentAndVectorized) {
  if (llvm_ir::kYnnpackBinaryLlIr.empty()) {
    GTEST_SKIP();
  }
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, llvm_ir::kYnnpackBinaryLlIr);
  std::string ir;
  llvm::raw_string_ostream stream(ir);
  module->print(stream, nullptr);

  EXPECT_THAT(ir, HasSubstr("xla.pow.f32.f32"));
  EXPECT_THAT(ir, HasSubstr("xla.pow.v16f32.v16f32"));
  EXPECT_THAT(ir, HasSubstr("xla.pow.f64.f64"));
  EXPECT_THAT(ir, HasSubstr("xla.pow.v8f64.v8f64"));
  EXPECT_THAT(ir, Not(HasSubstr("llvm.x86")));
  EXPECT_THAT(ir, Not(HasSubstr("llvm.aarch64")));
}

template <typename T, size_t N>
void ExpectPowAccuracyAndSpecialValues() {
  SCOPED_TRACE(absl::StrCat(sizeof(T) == 4 ? "f32" : "f64", "x", N));
  using Limits = std::numeric_limits<T>;
  constexpr T kInf = Limits::infinity();
  constexpr T kNaN = Limits::quiet_NaN();
  constexpr T kSNaN = Limits::signaling_NaN();
  const T near_one_pos = T{1} + std::ldexp(T{1}, -20);
  const T near_one_neg = T{1} - std::ldexp(T{1}, -20);
  const T huge_exp = std::ldexp(T{1}, 25);

  const std::vector<std::pair<T, T>> cases = {
      {T{2}, T{3}},
      {T{2}, T{-3}},
      {T{0.25}, T{0.5}},
      {T{3.5}, T{2.25}},
      {T{10}, T{-4.5}},
      {near_one_pos, huge_exp},
      {near_one_neg, huge_exp},
      {near_one_pos, -huge_exp},
      {T{-2}, T{3}},
      {T{-2}, T{4}},
      {T{-2}, T{-3}},
      {T{-2}, T{-2}},
      {T{-2}, T{0.5}},
      {T{1}, kNaN},
      {T{1}, kSNaN},
      {T{-1}, kInf},
      {T{-1}, -kInf},
      {kNaN, T{0}},
      {kNaN, -T{0}},
      {kSNaN, T{0}},
      {kSNaN, -T{0}},
      {kInf, T{0}},
      {T{0}, T{0}},
      {-T{0}, T{3}},
      {-T{0}, T{2}},
      {-T{0}, T{-3}},
      {-T{0}, T{-2}},
      {kInf, T{2}},
      {kInf, T{-2}},
      {-kInf, T{3}},
      {-kInf, T{2}},
      {-kInf, T{-3}},
      {-kInf, T{-2}},
      {T{0.5}, kInf},
      {T{0.5}, -kInf},
      {T{2}, kInf},
      {T{2}, -kInf},
  };

  std::vector<T> actual = EvalPowFromIr<T, N>(cases, /*flush_denormals=*/false);
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto [x, y] = cases[i];
    const T expected = std::pow(x, y);
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(actual[i])) << "x=" << x << ", y=" << y;
    } else if (expected == T{0}) {
      using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
      EXPECT_THAT(absl::bit_cast<Bits>(actual[i]),
                  Eq(absl::bit_cast<Bits>(expected)))
          << "x=" << x << ", y=" << y;
    } else {
      EXPECT_THAT(actual[i], NearUlps(expected, kPowMaxUlps))
          << "x=" << x << ", y=" << y;
    }
  }
}

TEST(YnnpackBinaryTest, PowAccuracyAcrossScalarAndVectorWidths) {
  if (llvm_ir::kYnnpackBinaryLlIr.empty()) {
    GTEST_SKIP();
  }
  ExpectPowAccuracyAndSpecialValues<float, 1>();
  ExpectPowAccuracyAndSpecialValues<float, 2>();
  ExpectPowAccuracyAndSpecialValues<float, 4>();
  ExpectPowAccuracyAndSpecialValues<float, 8>();
  ExpectPowAccuracyAndSpecialValues<float, 16>();

  ExpectPowAccuracyAndSpecialValues<double, 1>();
  ExpectPowAccuracyAndSpecialValues<double, 2>();
  ExpectPowAccuracyAndSpecialValues<double, 4>();
  ExpectPowAccuracyAndSpecialValues<double, 8>();
}

template <typename T, size_t N>
void ExpectPowSubnormalHandling(bool supports_daz) {
  SCOPED_TRACE(absl::StrCat(sizeof(T) == 4 ? "f32" : "f64", "x", N));
  using Limits = std::numeric_limits<T>;
  using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  constexpr T kInf = Limits::infinity();
  constexpr T kNaN = Limits::quiet_NaN();
  const T sub = Limits::min() / T{2};
  const T tiny = Limits::denorm_min();

  if (supports_daz) {
    const std::vector<std::pair<T, T>> daz_cases = {
        {sub, T{0.5}}, {tiny, T{0.3}}, {sub, T{-0.5}}, {-sub, T{2}},
        {-sub, T{-2}}, {-sub, T{3}},   {-sub, T{-3}},  {T{2}, sub},
        {T{-2}, sub},  {T{0}, -tiny},  {kInf, tiny},   {kNaN, sub},
        {sub, tiny},
    };
    const std::vector<T> daz_expected = {
        T{0}, T{0}, kInf, T{0}, kInf, -T{0}, -kInf,
        T{1}, T{1}, T{1}, T{1}, T{1}, T{1},
    };

    std::vector<T> daz_actual =
        EvalPowFromIr<T, N>(daz_cases, /*flush_denormals=*/true);
    for (size_t i = 0; i < daz_cases.size(); ++i) {
      EXPECT_THAT(absl::bit_cast<Bits>(daz_actual[i]),
                  Eq(absl::bit_cast<Bits>(daz_expected[i])))
          << "index=" << i;
    }
  }

  // With DAZ/FTZ disabled (e.g. NanoRt), subnormal inputs and gradual-underflow
  // outputs must be preserved accurately instead of flushing to zero.
  const T underflow_exp = sizeof(T) == 4 ? T{140} : T{1050};
  const std::vector<std::pair<T, T>> nodaz_cases = {
      {sub, T{0.5}},
      {sub, T{-0.5}},
      {T{0.5}, underflow_exp},
      {T{-0.5}, underflow_exp + T{1}},
  };
  std::vector<T> nodaz_actual =
      EvalPowFromIr<T, N>(nodaz_cases, /*flush_denormals=*/false);
  for (size_t i = 0; i < nodaz_cases.size(); ++i) {
    const auto [x, y] = nodaz_cases[i];
    const T expected = std::pow(x, y);
    EXPECT_NE(nodaz_actual[i], T{0}) << "index=" << i;
    EXPECT_THAT(nodaz_actual[i], NearUlps(expected, kPowMaxUlps))
        << "index=" << i;
  }
}

TEST(YnnpackBinaryTest, PowSubnormalsWithAndWithoutDaz) {
  if (llvm_ir::kYnnpackBinaryLlIr.empty()) {
    GTEST_SKIP();
  }
  bool supports_daz = false;
  {
    tsl::port::ScopedFlushDenormal flush;
    supports_daz = tsl::port::GetDenormalState().denormals_are_zero();
  }
  ExpectPowSubnormalHandling<float, 1>(supports_daz);
  ExpectPowSubnormalHandling<float, 4>(supports_daz);
  ExpectPowSubnormalHandling<float, 16>(supports_daz);
  ExpectPowSubnormalHandling<double, 1>(supports_daz);
  ExpectPowSubnormalHandling<double, 2>(supports_daz);
  ExpectPowSubnormalHandling<double, 8>(supports_daz);
}

}  // namespace
}  // namespace xla::codegen
