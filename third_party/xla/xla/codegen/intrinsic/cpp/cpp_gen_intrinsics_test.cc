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

#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/codegen/intrinsic/cpp/atan_ll.h"
#include "xla/codegen/intrinsic/cpp/custom_cpp_intrinsics_ll.h"
#include "xla/codegen/intrinsic/cpp/exp2_ll.h"
#include "xla/codegen/intrinsic/cpp/expm1_ll.h"
#include "xla/codegen/intrinsic/cpp/trig_ll.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_unary_ll.h"
#include "xla/codegen/intrinsic/intrinsic_compiler_lib.h"
#include "xla/codegen/intrinsic/simple_jit_runner.h"
#include "xla/codegen/intrinsic/test_matchers.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "tsl/platform/denormal.h"

namespace xla::codegen {
namespace {

using ::xla::codegen::intrinsic::JitRunner;
using ::xla::codegen::intrinsic::NearUlps;

llvm::FunctionType* UnaryType(llvm::Type* type) {
  return llvm::FunctionType::get(type, {type}, /*isVarArg=*/false);
}

llvm::Type* VecF32(llvm::LLVMContext& context, int width) {
  return llvm::VectorType::get(llvm::Type::getFloatTy(context),
                               llvm::ElementCount::getFixed(width));
}

void StripHostAttrs(llvm::Module& module) {
  for (llvm::Function& f : module) {
    f.removeFnAttr("probe-stack");
    f.removeFnAttr("target-cpu");
    f.removeFnAttr("target-features");
  }
}

TEST(CppGenIntrinsicsTest, AtanV8F32HasDirectSignature) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, ::llvm_ir::kAtanLlIr);
  llvm::FunctionType* type = UnaryType(VecF32(context, 8));

  llvm::Function* fn = GetCppGenFunction(module.get(), "xla.atan.v8f32", type);
  ASSERT_NE(fn, nullptr);
  EXPECT_EQ(fn->getFunctionType(), type);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
}

TEST(CppGenIntrinsicsTest, AtanV8F32IsIdempotent) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, ::llvm_ir::kAtanLlIr);
  llvm::FunctionType* type = UnaryType(VecF32(context, 8));

  llvm::Function* first =
      GetCppGenFunction(module.get(), "xla.atan.v8f32", type);
  llvm::Function* second =
      GetCppGenFunction(module.get(), "xla.atan.v8f32", type);
  EXPECT_EQ(first, second);
  EXPECT_EQ(second->getFunctionType(), type);
}

TEST(CppGenIntrinsicsTest, DirectSignaturesAreUntouched) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, ::llvm_ir::kAtanLlIr);

  llvm::Function* scalar = GetCppGenFunction(
      module.get(), "xla.atan.f32", UnaryType(llvm::Type::getFloatTy(context)));
  EXPECT_EQ(scalar, module->getFunction("xla.atan.f32"));
  EXPECT_EQ(module->getFunction("xla.atan.f32.body"), nullptr);

  llvm::Function* v4 = GetCppGenFunction(module.get(), "xla.atan.v4f32",
                                         UnaryType(VecF32(context, 4)));
  EXPECT_EQ(v4, module->getFunction("xla.atan.v4f32"));
  EXPECT_EQ(module->getFunction("xla.atan.v4f32.body"), nullptr);
}

TEST(CppGenIntrinsicsTest, AtanV8F32ComputesThroughJit) {
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, ::llvm_ir::kAtanLlIr);
  StripHostAttrs(*module);

  llvm::Function* fn = GetCppGenFunction(module.get(), "xla.atan.v8f32",
                                         UnaryType(VecF32(*context, 8)));
  fn->setLinkage(llvm::Function::ExternalLinkage);
  std::string name = fn->getName().str();

  JitRunner jit(std::move(module), std::move(context));
  auto atan = jit.GetVectorizedFn<8, float, float>(name);

  std::array<float, 8> x = {0.0f, 0.5f, -1.5f, 3.0f, 0.4f, 2.0f, -4.0f, 5.5f};
  std::array<float, 8> y = atan(x);
  for (int i = 0; i < 8; ++i) {
    EXPECT_NEAR(y[i], std::atan(x[i]), 1e-6f) << "lane " << i;
  }
}

// xla.atan is up to 2 ulp off, e.g. float atan(0.5).
constexpr int kAtanUlps = 2;

// Applies xla.atan from the library IR, obtained through the same
// GetCppGenFunction path kernels use, to `xs` in <N x T> chunks.
template <typename T, size_t N>
std::vector<T> AtanFromIr(const std::vector<T>& xs,
                          bool flush_denormals = false) {
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, ::llvm_ir::kAtanLlIr);
  StripHostAttrs(*module);
  std::string name =
      absl::StrCat("xla.atan.v", N, sizeof(T) == 4 ? "f32" : "f64");
  llvm::Type* type = llvm::VectorType::get(llvm::Type::getScalarTy<T>(*context),
                                           llvm::ElementCount::getFixed(N));
  llvm::Function* fn = GetCppGenFunction(module.get(), name, UnaryType(type));
  EXPECT_TRUE(fn->hasFnAttribute(llvm::Attribute::AlwaysInline)) << name;
  fn->setLinkage(llvm::Function::ExternalLinkage);

  JitRunner jit(std::move(module), std::move(context));
  auto atan = jit.GetVectorizedFn<N, T, T>(name);
  std::optional<tsl::port::ScopedFlushDenormal> flush;
  if (flush_denormals) {
    flush.emplace();
  }
  std::vector<T> ys;
  for (size_t i = 0; i < xs.size(); i += N) {
    size_t n = std::min(N, xs.size() - i);
    std::array<T, N> x = {};
    std::copy_n(xs.begin() + i, n, x.begin());
    std::array<T, N> y = atan(x);
    ys.insert(ys.end(), y.begin(), y.begin() + n);
  }
  return ys;
}

template <typename T, size_t N>
void ExpectAtanNearStd(const std::vector<T>& xs) {
  std::vector<T> ys = AtanFromIr<T, N>(xs);
  for (size_t i = 0; i < xs.size(); ++i) {
    EXPECT_THAT(ys[i], NearUlps(std::atan(xs[i]), kAtanUlps)) << xs[i];
  }
}

// Wide atan widths (v16f32, v8f64) are synthesized directly from the 128-bit
// canonical bitcode templates with value signatures.
TEST(CppGenIntrinsicsTest, WideAtanIsResizedFromLibraryIr) {
  {
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module =
        ParseEmbeddedBitcode(context, ::llvm_ir::kAtanLlIr);
    EXPECT_EQ(module->getFunction("xla.atan.v16f32"), nullptr);
    EXPECT_EQ(module->getFunction("xla.atan.v8f64"), nullptr);
    EXPECT_NE(module->getFunction("xla.atan.v4f32"), nullptr);
    EXPECT_NE(module->getFunction("xla.atan.v2f64"), nullptr);
  }
  ExpectAtanNearStd<float, 16>({0.0f, 0.5f, -1.0f, 1.5f, -2.0f, 3.0f, 0.1f,
                                -0.25f, 10.0f, -40.0f, 1e-4f, -0.9f, 7.0f,
                                -1e3f, 0.75f, -5.5f});
  ExpectAtanNearStd<double, 8>({0.0, 0.5, -1.0, 1.5, -2.0, 3.0, 1e-4, -1e3});
}

TEST(CppGenIntrinsicsTest, CppGenIntrinsicsAreAvailable) {
  EXPECT_TRUE(AreCppGenIntrinsicsAvailable());
}

TEST(CppGenIntrinsicsTest, NarrowAtanFromLibraryIr) {
  const std::vector<float> xs_f32 = {0.0f,  0.5f,   -1.0f, 1.5f,
                                     -2.0f, 3.0f,   1e-4f, -0.25f,
                                     10.0f, -40.0f, 0.75f, -5.5f};
  ExpectAtanNearStd<float, 4>(xs_f32);
  ExpectAtanNearStd<float, 8>(xs_f32);
  ExpectAtanNearStd<double, 2>({0.5, -3.0, 1.0, -0.1, 1e-4, 1e3});
  ExpectAtanNearStd<double, 4>({0.0, 0.5, -1.0, 1.5, -2.0, 3.0, 1e-4, -1e3});
}

template <typename T, size_t N>
void ExpectAtanEdgeCases(bool flush_denormals) {
  using Limits = std::numeric_limits<T>;
  const T kShortcut = T(1e-3);
  const std::vector<T> xs = {T(0),
                             -T(0),
                             Limits::denorm_min(),
                             Limits::min() / 1024,
                             -Limits::min() / 1024,
                             Limits::quiet_NaN(),
                             Limits::infinity(),
                             -Limits::infinity(),
                             std::nextafter(kShortcut, T(0)),
                             std::nextafter(kShortcut, T(1)),
                             -std::nextafter(kShortcut, T(0)),
                             -std::nextafter(kShortcut, T(1)),
                             T(0.5),
                             T(-3)};
  std::vector<T> ys = AtanFromIr<T, N>(xs, flush_denormals);
  for (size_t i = 0; i < xs.size(); ++i) {
    T x = xs[i];
    T y = ys[i];
    if (flush_denormals && std::fpclassify(x) == FP_SUBNORMAL) {
      // DAZ may read a subnormal input as zero.
      EXPECT_TRUE(y == 0 || y == std::atan(x)) << x << " -> " << y;
    } else {
      EXPECT_THAT(y, NearUlps(std::atan(x), kAtanUlps)) << x;
    }
    if (!std::isnan(x)) {
      EXPECT_EQ(std::signbit(y), std::signbit(x)) << x << " -> " << y;
    }
  }
}

TEST(CppGenIntrinsicsTest, AtanEdgeCasesFromLibraryIr) {
  for (bool flush_denormals : {false, true}) {
    SCOPED_TRACE(absl::StrCat("flush_denormals=", flush_denormals));
    ExpectAtanEdgeCases<float, 4>(flush_denormals);
    ExpectAtanEdgeCases<double, 2>(flush_denormals);
  }
}

// x86-64 without AVX passes 256-bit vectors as byval pointers.
TEST(CppGenIntrinsicsTest, ByvalArgumentIsAdapted) {
  constexpr absl::string_view kIr = R"(
    define <8 x float> @xla.neg.v8f32(ptr byval(<8 x float>) align 16 %p) {
      %x = load <8 x float>, ptr %p, align 16
      %r = fneg <8 x float> %x
      ret <8 x float> %r
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, std::string(kIr));
  llvm::FunctionType* type = UnaryType(VecF32(*context, 8));

  llvm::Function* fn = GetCppGenFunction(module.get(), "xla.neg.v8f32", type);
  EXPECT_EQ(fn->getFunctionType(), type);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  fn->setLinkage(llvm::Function::ExternalLinkage);

  JitRunner jit(std::move(module), std::move(context));
  auto neg = jit.GetVectorizedFn<8, float, float>("xla.neg.v8f32");
  std::array<float, 8> x = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
  std::array<float, 8> y = neg(x);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(y[i], -x[i]) << "lane " << i;
  }
}

// AArch64 returns vectors wider than 128 bits through sret and passes them
// through an unannotated pointer.
TEST(CppGenIntrinsicsTest, SretReturnIsAdapted) {
  constexpr absl::string_view kIr = R"(
    define void @xla.neg.v8f32(ptr sret(<8 x float>) align 16 %out, ptr %p) {
      %x = load <8 x float>, ptr %p, align 16
      %r = fneg <8 x float> %x
      store <8 x float> %r, ptr %out, align 16
      ret void
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, std::string(kIr));
  llvm::FunctionType* type = UnaryType(VecF32(*context, 8));

  llvm::Function* fn = GetCppGenFunction(module.get(), "xla.neg.v8f32", type);
  EXPECT_EQ(fn->getFunctionType(), type);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  fn->setLinkage(llvm::Function::ExternalLinkage);

  JitRunner jit(std::move(module), std::move(context));
  auto neg = jit.GetVectorizedFn<8, float, float>("xla.neg.v8f32");
  std::array<float, 8> x = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
  std::array<float, 8> y = neg(x);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(y[i], -x[i]) << "lane " << i;
  }
}

class LinkTest : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(LinkTest, AdaptsMismatchedDeclaration) {
  constexpr absl::string_view kLib = R"(
    define void $0(ptr sret(<8 x float>) align 16 %out, ptr %p) {
      %x = load <8 x float>, ptr %p, align 16
      %r = fneg <8 x float> %x
      store <8 x float> %r, ptr %out, align 16
      ret void
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <8 x float> @xla.neg.v8f32(<8 x float>)
    define <8 x float> @kernel(<8 x float> %x) {
      %r = call <8 x float> @xla.neg.v8f32(<8 x float> %x)
      ret <8 x float> %r
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, std::string(kKernel));
  CppGenIntrinsicLibrary(absl::Substitute(kLib, GetParam()), "lib")
      .LinkIntoModule(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  llvm::Function* kernel = module->getFunction("kernel");
  auto* call = llvm::cast<llvm::CallInst>(&kernel->getEntryBlock().front());
  llvm::Function* callee = call->getCalledFunction();
  ASSERT_NE(callee, nullptr);
  ASSERT_FALSE(callee->isDeclaration());
  EXPECT_EQ(callee->getName(), "xla.neg.v8f32");
  EXPECT_EQ(module->getFunction("xla.neg.v8f32.old_decl"), nullptr);
  for (const llvm::Function& f : *module) {
    EXPECT_FALSE(f.getName().starts_with("\01")) << f.getName().str();
  }

  JitRunner jit(std::move(module), std::move(context));
  auto neg = jit.GetVectorizedFn<8, float, float>("kernel");
  std::array<float, 8> x = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
  std::array<float, 8> y = neg(x);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(y[i], -x[i]) << "lane " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(CppGenIntrinsicsTest, LinkTest,
                         ::testing::Values("@xla.neg.v8f32",
                                           R"(@"\01xla.neg.v8f32")"));

// When bitcode compiled for baseline SysV x86-64 (+sse2, passing <4 x double>
// via ptr byval) is linked into a kernel calling @xla.atan.v4f64(<4 x double>)
// by value, LinkIntoModule + RunInlineAndOptPasses must adapt the ABI, strip
// host target and stack-protector attributes, and fully inline the body.
TEST(CppGenIntrinsicsTest, ByvalAtanV4F64InlinesIntoCaller) {
  constexpr absl::string_view kLib = R"(
    define <4 x double> @xla.atan.v4f64(ptr nocapture readonly byval(<4 x double>) align 32 %p) #0 {
      %x = load <4 x double>, ptr %p, align 32
      %r = fneg <4 x double> %x
      ret <4 x double> %r
    }

    attributes #0 = { memory(argmem: read) nounwind ssp uwtable "frame-pointer"="all" "min-legal-vector-width"="256" "prefer-vector-width"="512" "probe-stack"="inline-asm" "stack-probe-size"="4096" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <4 x double> @xla.atan.v4f64(<4 x double>)

    define <4 x double> @kernel(<4 x double> %x) {
      %r = call <4 x double> @xla.atan.v4f64(<4 x double> %x)
      ret <4 x double> %r
    }
  )";

  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, std::string(kKernel));
  CppGenIntrinsicLibrary(kLib, "lib").LinkIntoModule(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  llvm::Function* adapter = module->getFunction("xla.atan.v4f64");
  ASSERT_NE(adapter, nullptr);
  EXPECT_TRUE(adapter->hasFnAttribute(llvm::Attribute::AlwaysInline));
  EXPECT_FALSE(adapter->hasFnAttribute("target-cpu"));
  EXPECT_FALSE(adapter->hasFnAttribute("target-features"));
  EXPECT_FALSE(adapter->hasFnAttribute(llvm::Attribute::StackProtect));

  llvm::Function* body = module->getFunction("xla.atan.v4f64.body");
  ASSERT_NE(body, nullptr);
  EXPECT_FALSE(body->hasFnAttribute("target-cpu"));
  EXPECT_FALSE(body->hasFnAttribute("target-features"));
  EXPECT_FALSE(body->hasFnAttribute("probe-stack"));
  EXPECT_FALSE(body->hasFnAttribute("stack-probe-size"));
  EXPECT_FALSE(body->hasFnAttribute("stack-protector-buffer-size"));
  EXPECT_FALSE(body->hasFnAttribute(llvm::Attribute::StackProtect));

  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_EQ(module->getFunction("xla.atan.v4f64"), nullptr);
  EXPECT_EQ(module->getFunction("xla.atan.v4f64.body"), nullptr);

  llvm::Function* kernel = module->getFunction("kernel");
  ASSERT_NE(kernel, nullptr);
  EXPECT_FALSE(kernel->hasFnAttribute("target-cpu"));
  EXPECT_FALSE(kernel->hasFnAttribute("target-features"));
  EXPECT_FALSE(kernel->hasFnAttribute("probe-stack"));
  EXPECT_FALSE(kernel->hasFnAttribute("stack-probe-size"));
  EXPECT_FALSE(kernel->hasFnAttribute("stack-protector-buffer-size"));
  EXPECT_FALSE(kernel->hasFnAttribute(llvm::Attribute::StackProtect));
  for (const llvm::BasicBlock& bb : *kernel) {
    for (const llvm::Instruction& inst : bb) {
      EXPECT_FALSE(llvm::isa<llvm::CallInst>(inst));
      EXPECT_FALSE(llvm::isa<llvm::AllocaInst>(inst));
    }
  }

  JitRunner jit(std::move(module), std::move(context));
  auto fn = jit.GetVectorizedFn<4, double, double>("kernel");
  std::array<double, 4> x = {1.0, -2.0, 3.5, -0.25};
  std::array<double, 4> y = fn(x);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(y[i], -x[i]) << "lane " << i;
  }
}

TEST(CppGenIntrinsicsTest, LinkedFunctionsAreNotContractedAfterInlining) {
  constexpr absl::string_view kLib = R"(
    declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)

    define <4 x float> @xla.two_prod.v4f32(<4 x float> %a, <4 x float> %b, <4 x float> %n) {
      %p = fmul <4 x float> %a, %b
      %neg_p = fneg <4 x float> %p
      %err = call <4 x float> @llvm.fma.v4f32(<4 x float> %a, <4 x float> %b, <4 x float> %neg_p)
      %diff = fsub <4 x float> %n, %p
      %out = fadd <4 x float> %diff, %err
      ret <4 x float> %out
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <4 x float> @xla.two_prod.v4f32(<4 x float>, <4 x float>, <4 x float>)

    define <4 x float> @kernel(<4 x float> %a, <4 x float> %b, <4 x float> %c) {
      %caller_mul = fmul <4 x float> %a, %b
      %caller_add = fadd <4 x float> %caller_mul, %c
      %res = call <4 x float> @xla.two_prod.v4f32(<4 x float> %caller_add, <4 x float> %c, <4 x float> %a)
      ret <4 x float> %res
    }
  )";

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, std::string(kKernel));
  CppGenIntrinsicLibrary(kLib, "lib").LinkIntoModule(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  llvm::Function* linked = module->getFunction("xla.two_prod.v4f32");
  ASSERT_NE(linked, nullptr);
  EXPECT_TRUE(linked->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  xla::llvm_ir::SetAllowContractOnFpArithmetic(*module);
  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_EQ(module->getFunction("xla.two_prod.v4f32"), nullptr);

  llvm::Function* kernel = module->getFunction("kernel");
  ASSERT_NE(kernel, nullptr);
  EXPECT_FALSE(kernel->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  int caller_fp_ops = 0;
  int cppgen_fp_ops = 0;
  for (const llvm::BasicBlock& bb : *kernel) {
    for (const llvm::Instruction& inst : bb) {
      const unsigned opcode = inst.getOpcode();
      if (opcode != llvm::Instruction::FAdd &&
          opcode != llvm::Instruction::FSub &&
          opcode != llvm::Instruction::FMul) {
        continue;
      }
      if (inst.getName().starts_with("caller_")) {
        ++caller_fp_ops;
        EXPECT_TRUE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      } else {
        ++cppgen_fp_ops;
        EXPECT_FALSE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      }
    }
  }
  EXPECT_EQ(caller_fp_ops, 2) << xla::llvm_ir::DumpToString(kernel);
  EXPECT_EQ(cppgen_fp_ops, 3) << xla::llvm_ir::DumpToString(kernel);
}

TEST(CppGenIntrinsicsTest,
     AdaptedBodyAndCollidingInternalHelperKeepNoFpContract) {
  constexpr absl::string_view kLib = R"(
    define internal <4 x float> @helper(<4 x float> %a, <4 x float> %b) noinline {
      %lib_mul = fmul <4 x float> %a, %b
      ret <4 x float> %lib_mul
    }

    define void @xla.adapted.v4f32(ptr sret(<4 x float>) align 16 %out, ptr %p) {
      %x = load <4 x float>, ptr %p, align 16
      %h = call <4 x float> @helper(<4 x float> %x, <4 x float> %x)
      %lib_sub = fsub <4 x float> %x, %h
      store <4 x float> %lib_sub, ptr %out, align 16
      ret void
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <4 x float> @xla.adapted.v4f32(<4 x float>)

    define internal <4 x float> @helper(<4 x float> %a, <4 x float> %b) noinline {
      %dst_add = fadd <4 x float> %a, %b
      ret <4 x float> %dst_add
    }

    define <4 x float> @kernel(<4 x float> %a, <4 x float> %b) {
      %caller_h = call <4 x float> @helper(<4 x float> %a, <4 x float> %b)
      %res = call <4 x float> @xla.adapted.v4f32(<4 x float> %caller_h)
      ret <4 x float> %res
    }
  )";

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, std::string(kKernel));
  CppGenIntrinsicLibrary(kLib, "lib").LinkIntoModule(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  llvm::Function* dst_helper = module->getFunction("helper");
  ASSERT_NE(dst_helper, nullptr);
  EXPECT_FALSE(dst_helper->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  llvm::Function* adapted_body = module->getFunction("xla.adapted.v4f32.body");
  ASSERT_NE(adapted_body, nullptr);
  EXPECT_TRUE(adapted_body->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  // Find the colliding internal helper renamed by the linker.
  llvm::Function* lib_helper = nullptr;
  for (llvm::Function& fn : *module) {
    if (fn.getName().starts_with("helper.")) {
      lib_helper = &fn;
      break;
    }
  }
  ASSERT_NE(lib_helper, nullptr) << xla::llvm_ir::DumpToString(module.get());
  EXPECT_TRUE(lib_helper->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  xla::llvm_ir::SetAllowContractOnFpArithmetic(*module);
  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  for (const llvm::BasicBlock& bb : *dst_helper) {
    for (const llvm::Instruction& inst : bb) {
      if (inst.getOpcode() == llvm::Instruction::FAdd) {
        EXPECT_TRUE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      }
    }
  }
  for (const llvm::BasicBlock& bb : *lib_helper) {
    for (const llvm::Instruction& inst : bb) {
      if (inst.getOpcode() == llvm::Instruction::FMul) {
        EXPECT_FALSE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      }
    }
  }
  llvm::Function* kernel = module->getFunction("kernel");
  ASSERT_NE(kernel, nullptr);
  int kernel_fsubs = 0;
  for (const llvm::BasicBlock& bb : *kernel) {
    for (const llvm::Instruction& inst : bb) {
      if (inst.getOpcode() == llvm::Instruction::FSub) {
        ++kernel_fsubs;
        EXPECT_FALSE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      }
    }
  }
  EXPECT_EQ(kernel_fsubs, 1) << xla::llvm_ir::DumpToString(kernel);
}

TEST(CppGenIntrinsicsTest, GetCppGenFunctionTagsReachableInternalCallees) {
  constexpr absl::string_view kBitcode = R"(
    define internal <4 x float> @helper(<4 x float> %a, <4 x float> %b, <4 x float> %c) noinline {
      %p = fmul <4 x float> %a, %b
      %s = fadd <4 x float> %p, %c
      ret <4 x float> %s
    }

    define <4 x float> @xla.fn.v4f32(<4 x float> %a, <4 x float> %b, <4 x float> %c) {
      %r = call <4 x float> @helper(<4 x float> %a, <4 x float> %b, <4 x float> %c)
      ret <4 x float> %r
    }
  )";

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(context, std::string(kBitcode));
  llvm::Type* v4f32 = VecF32(context, 4);
  llvm::FunctionType* fn_type =
      llvm::FunctionType::get(v4f32, {v4f32, v4f32, v4f32}, /*isVarArg=*/false);

  llvm::Function* fn = GetCppGenFunction(module.get(), "xla.fn.v4f32", fn_type);
  ASSERT_NE(fn, nullptr);
  EXPECT_TRUE(fn->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));

  xla::llvm_ir::SetAllowContractOnFpArithmetic(*module);

  llvm::Function* helper = module->getFunction("helper");
  ASSERT_NE(helper, nullptr);
  EXPECT_TRUE(helper->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));
  for (const llvm::BasicBlock& bb : *helper) {
    for (const llvm::Instruction& inst : bb) {
      if (inst.getOpcode() == llvm::Instruction::FMul ||
          inst.getOpcode() == llvm::Instruction::FAdd) {
        EXPECT_FALSE(inst.hasAllowContract())
            << xla::llvm_ir::DumpToString(&inst);
      }
    }
  }
}

TEST(CppGenIntrinsicsTest, LinkFunctionsIntoModuleLinksOnlyRequestedFunctions) {
  if (!AreCppGenIntrinsicsAvailable()) {
    GTEST_SKIP();
  }
  llvm::LLVMContext context;
  llvm::Module dst("dst", context);

  CppGenIntrinsicLibrary(::llvm_ir::kAtanLlIr, "atan")
      .LinkFunctionsIntoModule(dst, {"xla.atan.v8f32"});

  EXPECT_FALSE(llvm::verifyModule(dst, &llvm::errs()));
  llvm::Function* atan_v8 = dst.getFunction("xla.atan.v8f32");
  ASSERT_NE(atan_v8, nullptr);
  EXPECT_FALSE(atan_v8->isDeclaration());
  EXPECT_TRUE(atan_v8->hasInternalLinkage());
  EXPECT_TRUE(atan_v8->hasFnAttribute(llvm::Attribute::AlwaysInline));
  EXPECT_TRUE(atan_v8->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));
  for (absl::string_view sibling :
       {"xla.atan.f32", "xla.atan.v4f32", "xla.atan.v16f32", "xla.atan.f64",
        "xla.atan.v2f64", "xla.atan.v4f64", "xla.atan.v8f64"}) {
    EXPECT_EQ(dst.getFunction(llvm::StringRef(sibling.data(), sibling.size())),
              nullptr)
        << sibling;
  }
}

TEST(CppGenIntrinsicsTest,
     LinkFunctionsIntoModulePullsTransitiveHelpersAndExecutes) {
  if (!AreCppGenIntrinsicsAvailable()) {
    GTEST_SKIP();
  }
  constexpr absl::string_view kKernel = R"(
    declare <4 x float> @xla.sin.v4f32(<4 x float>)
    define <4 x float> @kernel(<4 x float> %x) {
      %r = call <4 x float> @xla.sin.v4f32(<4 x float> %x)
      ret <4 x float> %r
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, kKernel);

  CppGenIntrinsicLibrary(::llvm_ir::kCustomCppIntrinsicsLlIr, "custom")
      .LinkFunctionsIntoModule(*module, {"xla.sin.v4f32"});

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_NE(module->getFunction("xla.sin.v4f32"), nullptr);
  EXPECT_EQ(module->getFunction("xla.cos.v4f32"), nullptr);
  EXPECT_EQ(module->getFunction("xla.sin.v8f32"), nullptr);
  EXPECT_EQ(module->getFunction("xla.sin.f64"), nullptr);
  for (const llvm::Function& fn : *module) {
    if (!fn.isDeclaration() && fn.getName() != "kernel") {
      EXPECT_TRUE(fn.hasFnAttribute(xla::llvm_ir::kNoFpContractAttr))
          << fn.getName().str();
    }
  }

  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  JitRunner jit(std::move(module), std::move(context));
  auto sin_fn = jit.GetVectorizedFn<4, float, float>("kernel");
  // Covers small (< 2^12), medium ([2^12, 2^28)), and Payne-Hanek (>= 2^28).
  std::array<float, 4> x = {0.5f, -1.25f, 1e5f, 1e10f};
  std::array<float, 4> y = sin_fn(x);
  for (int i = 0; i < 4; ++i) {
    EXPECT_THAT(y[i], NearUlps(static_cast<float>(std::sin(double{x[i]})), 1))
        << "lane " << i << " x=" << x[i];
  }
}

TEST(CppGenIntrinsicsTest,
     LinkFunctionsIntoModuleAdaptsSignatureAndPreservesHelperIsolation) {
  constexpr absl::string_view kLib = R"(
    define internal <4 x float> @helper(<4 x float> %a, <4 x float> %b) noinline {
      %lib_mul = fmul <4 x float> %a, %b
      ret <4 x float> %lib_mul
    }

    define void @xla.adapted.v4f32(ptr sret(<4 x float>) align 16 %out, ptr %p) {
      %x = load <4 x float>, ptr %p, align 16
      %h = call <4 x float> @helper(<4 x float> %x, <4 x float> %x)
      store <4 x float> %h, ptr %out, align 16
      ret void
    }

    define <4 x float> @xla.unused.v4f32(<4 x float> %x) {
      ret <4 x float> %x
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <4 x float> @xla.adapted.v4f32(<4 x float>)

    define internal <4 x float> @helper(<4 x float> %a, <4 x float> %b) noinline {
      %dst_add = fadd <4 x float> %a, %b
      ret <4 x float> %dst_add
    }

    define <4 x float> @kernel(<4 x float> %a, <4 x float> %b) {
      %h = call <4 x float> @helper(<4 x float> %a, <4 x float> %b)
      %r = call <4 x float> @xla.adapted.v4f32(<4 x float> %h)
      ret <4 x float> %r
    }
  )";

  // Serialize `kLib` to bitcode with a Mach-O "\01" prefix on the entrypoint
  // so `LinkFunctionsIntoModule` exercises `getLazyBitcodeModule`, prefix
  // stripping, signature adaptation, and internal helper isolation together.
  std::string lib_bitcode;
  {
    llvm::LLVMContext lib_context;
    std::unique_ptr<llvm::Module> lib_module =
        ParseEmbeddedBitcode(lib_context, kLib);
    lib_module->getFunction("xla.adapted.v4f32")
        ->setName("\01xla.adapted.v4f32");
    llvm::raw_string_ostream os(lib_bitcode);
    llvm::WriteBitcodeToFile(*lib_module, os);
  }

  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kKernel);
  CppGenIntrinsicLibrary(lib_bitcode, "lib")
      .LinkFunctionsIntoModule(*module, {"xla.adapted.v4f32"});

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_EQ(module->getFunction("xla.unused.v4f32"), nullptr);
  ASSERT_NE(module->getFunction("xla.adapted.v4f32"), nullptr);
  ASSERT_NE(module->getFunction("xla.adapted.v4f32.body"), nullptr);
  EXPECT_FALSE(module->getFunction("helper")->hasFnAttribute(
      xla::llvm_ir::kNoFpContractAttr));
  llvm::Function* lib_helper = nullptr;
  for (llvm::Function& fn : *module) {
    if (fn.getName().starts_with("helper.")) {
      lib_helper = &fn;
      break;
    }
  }
  ASSERT_NE(lib_helper, nullptr);
  EXPECT_TRUE(lib_helper->hasFnAttribute(xla::llvm_ir::kNoFpContractAttr));
}

// Links the scalar and 8-lane widths of `op`, which are both synthesized from
// the 128-bit template, and compares JIT results against `reference`.
template <typename T>
void ExpectResizedKernelMatchesReference(absl::string_view bitcode,
                                         absl::string_view op,
                                         double (*reference)(double),
                                         int ulps) {
  constexpr bool kIsF32 = sizeof(T) == sizeof(float);
  const absl::string_view ir_type = kIsF32 ? "float" : "double";
  const absl::string_view suffix = kIsF32 ? "f32" : "f64";
  const std::string scalar_name = absl::StrCat("xla.", op, ".", suffix);
  const std::string wide_name = absl::StrCat("xla.", op, ".v8", suffix);
  SCOPED_TRACE(scalar_name);

  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(
      *context, absl::Substitute(R"(
        declare $0 @$1($0)
        declare <8 x $0> @$2(<8 x $0>)
        define $0 @run_scalar($0 %x) {
          %r = call $0 @$1($0 %x)
          ret $0 %r
        }
        define <8 x $0> @run_wide(<8 x $0> %x) {
          %r = call <8 x $0> @$2(<8 x $0> %x)
          ret <8 x $0> %r
        }
      )",
                                 ir_type, scalar_name, wide_name));
  CppGenIntrinsicLibrary(bitcode, "lib")
      .LinkFunctionsIntoModule(*module, {scalar_name, wide_name});

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  EXPECT_EQ(module->getFunction(
                absl::StrCat("xla.", op, kIsF32 ? ".v4f32" : ".v2f64")),
            nullptr);
  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  JitRunner jit(std::move(module), std::move(context));
  auto run_scalar = jit.GetScalarFn<T(T)>("run_scalar");
  auto run_wide = jit.GetVectorizedFn<8, T, T>("run_wide");
  // (0, 1) is inside the domain of every migrated kernel.
  std::array<T, 8> xs = {0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.95};
  std::array<T, 8> ys = run_wide(xs);
  for (int i = 0; i < 8; ++i) {
    const T expected = static_cast<T>(reference(static_cast<double>(xs[i])));
    EXPECT_THAT(run_scalar(xs[i]), NearUlps(expected, ulps)) << "x=" << xs[i];
    EXPECT_THAT(ys[i], NearUlps(expected, ulps)) << "lane " << i;
  }
}

TEST(CppGenIntrinsicsTest, ResizedKernelsMatchReferenceInAllMigratedLibraries) {
  if (!AreCppGenIntrinsicsAvailable()) {
    GTEST_SKIP();
  }
  struct Kernel {
    absl::string_view bitcode;
    absl::string_view op;
    bool has_f64;
    double (*reference)(double);
    int ulps;
  };
  const Kernel kKernels[] = {
      {::llvm_ir::kAtanLlIr, "atan", true,
       [](double x) { return std::atan(x); }, kAtanUlps},
      {::llvm_ir::kExp2LlIr, "exp2", true,
       [](double x) { return std::exp2(x); }, 1},
      {::llvm_ir::kExpm1LlIr, "expm1", true,
       [](double x) { return std::expm1(x); }, 1},
      {::llvm_ir::kTrigLlIr, "sinh", false,
       [](double x) { return std::sinh(x); }, 1},
      {::llvm_ir::kTrigLlIr, "cosh", false,
       [](double x) { return std::cosh(x); }, 1},
      {::llvm_ir::kTrigLlIr, "asin", false,
       [](double x) { return std::asin(x); }, 1},
      {::llvm_ir::kTrigLlIr, "acos", false,
       [](double x) { return std::acos(x); }, 1},
      {::llvm_ir::kYnnpackUnaryLlIr, "exp", true,
       [](double x) { return std::exp(x); }, 1},
      {::llvm_ir::kYnnpackUnaryLlIr, "log", true,
       [](double x) { return std::log(x); }, 2},
      {::llvm_ir::kYnnpackUnaryLlIr, "log1p", true,
       [](double x) { return std::log1p(x); }, 2},
  };
  for (const Kernel& kernel : kKernels) {
    if (kernel.bitcode.empty()) {
      continue;  // ynnpack_unary is not built on every platform.
    }
    ExpectResizedKernelMatchesReference<float>(kernel.bitcode, kernel.op,
                                               kernel.reference, kernel.ulps);
    if (kernel.has_f64) {
      ExpectResizedKernelMatchesReference<double>(
          kernel.bitcode, kernel.op, kernel.reference, kernel.ulps);
    }
  }
}

// A scalar remainder loop next to a 128-bit vector loop requests a template
// and a width synthesized from it in the same call.
TEST(CppGenIntrinsicsTest,
     LinkFunctionsIntoModuleMixesTemplateAndResizedWidths) {
  if (!AreCppGenIntrinsicsAvailable()) {
    GTEST_SKIP();
  }
  constexpr absl::string_view kKernel = R"(
    declare float @xla.atan.f32(float)
    declare <4 x float> @xla.atan.v4f32(<4 x float>)
    define float @run_scalar(float %x) {
      %r = call float @xla.atan.f32(float %x)
      ret float %r
    }
    define <4 x float> @run_v4(<4 x float> %x) {
      %r = call <4 x float> @xla.atan.v4f32(<4 x float> %x)
      ret <4 x float> %r
    }
  )";
  const std::vector<absl::string_view> kOrders[] = {
      {"xla.atan.v4f32", "xla.atan.f32"}, {"xla.atan.f32", "xla.atan.v4f32"}};
  for (const std::vector<absl::string_view>& names : kOrders) {
    SCOPED_TRACE(names.front());
    auto context = std::make_unique<llvm::LLVMContext>();
    std::unique_ptr<llvm::Module> module =
        ParseEmbeddedBitcode(*context, kKernel);
    CppGenIntrinsicLibrary(::llvm_ir::kAtanLlIr, "atan")
        .LinkFunctionsIntoModule(*module, names);
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    intrinsic::RunInlineAndOptPasses(*module);
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

    JitRunner jit(std::move(module), std::move(context));
    EXPECT_THAT(jit.GetScalarFn<float(float)>("run_scalar")(0.5f),
                NearUlps(std::atan(0.5f), kAtanUlps));
    std::array<float, 4> xs = {-1.5f, 0.25f, 0.5f, 3.0f};
    std::array<float, 4> ys =
        jit.GetVectorizedFn<4, float, float>("run_v4")(xs);
    for (int i = 0; i < 4; ++i) {
      EXPECT_THAT(ys[i], NearUlps(std::atan(xs[i]), kAtanUlps)) << "lane " << i;
    }
  }
}

TEST(CppGenIntrinsicsTest, GetCppGenFunctionDefinesDeclaredResizedWidth) {
  constexpr absl::string_view kLib = R"(
    define <4 x float> @xla.twice.v4f32(<4 x float> %x) {
      %y = fadd <4 x float> %x, %x
      ret <4 x float> %y
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare <8 x float> @xla.twice.v8f32(<8 x float>)
    define <8 x float> @kernel(<8 x float> %x) {
      %r = call <8 x float> @xla.twice.v8f32(<8 x float> %x)
      ret <8 x float> %r
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, kKernel);
  CppGenIntrinsicLibrary(kLib, "lib").LinkIntoModule(*module);

  auto* v8f32 = llvm::FixedVectorType::get(llvm::Type::getFloatTy(*context), 8);
  llvm::Function* fn =
      GetCppGenFunction(module.get(), "xla.twice.v8f32",
                        llvm::FunctionType::get(v8f32, {v8f32}, false));
  ASSERT_FALSE(fn->isDeclaration());
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  intrinsic::RunInlineAndOptPasses(*module);

  JitRunner jit(std::move(module), std::move(context));
  std::array<float, 8> xs = {0.0f, 1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f, 7.0f};
  std::array<float, 8> ys = jit.GetVectorizedFn<8, float, float>("kernel")(xs);
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(ys[i], 2.0f * xs[i]) << "lane " << i;
  }
}

TEST(CppGenIntrinsicsTest, ResizeIndirectAbiSretAndByvalTemplate) {
  constexpr absl::string_view kLib = R"(
    define void @xla.scale.v4f32(ptr sret(<4 x float>) align 16 %out,
                                 ptr byval(<4 x float>) align 16 %in) {
      %x = load <4 x float>, ptr %in, align 16
      %y = fmul <4 x float> %x, splat (float 2.500000e+00)
      store <4 x float> %y, ptr %out, align 16
      ret void
    }
  )";
  constexpr absl::string_view kKernel = R"(
    declare float @xla.scale.f32(float)
    declare <8 x float> @xla.scale.v8f32(<8 x float>)
    define float @run_f32(float %x) {
      %r = call float @xla.scale.f32(float %x)
      ret float %r
    }
    define <8 x float> @run_v8f32(<8 x float> %x) {
      %r = call <8 x float> @xla.scale.v8f32(<8 x float> %x)
      ret <8 x float> %r
    }
  )";
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<llvm::Module> module =
      ParseEmbeddedBitcode(*context, kKernel);
  CppGenIntrinsicLibrary(kLib, "lib")
      .LinkFunctionsIntoModule(*module, {"xla.scale.f32", "xla.scale.v8f32"});

  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  intrinsic::RunInlineAndOptPasses(*module);
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  JitRunner jit(std::move(module), std::move(context));
  auto run_f32 = jit.GetScalarFn<float(float)>("run_f32");
  auto run_v8f32 = jit.GetVectorizedFn<8, float, float>("run_v8f32");
  EXPECT_FLOAT_EQ(run_f32(3.0f), 7.5f);
  std::array<float, 8> xs = {0.0f, 1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f, 7.0f};
  std::array<float, 8> ys = run_v8f32(xs);
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(ys[i], xs[i] * 2.5f) << "lane " << i;
  }
}

TEST(CppGenIntrinsicsTest, ResizeRaisesAllocaAlignAndNeverPromotesLoadStore) {
  constexpr absl::string_view kLib = R"(
    define <4 x float> @xla.mem.v4f32(<4 x float> %x) {
      %slot = alloca <4 x float>, align 16
      store <4 x float> %x, ptr %slot, align 1
      %v = load <4 x float>, ptr %slot, align 16
      ret <4 x float> %v
    }
  )";
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kLib);

  auto* f32 = llvm::Type::getFloatTy(context);
  auto* v8f32 = llvm::FixedVectorType::get(f32, 8);
  llvm::Function* scalar_fn = GetCppGenFunction(
      module.get(), "xla.mem.f32", llvm::FunctionType::get(f32, {f32}, false));
  llvm::Function* wide_fn =
      GetCppGenFunction(module.get(), "xla.mem.v8f32",
                        llvm::FunctionType::get(v8f32, {v8f32}, false));
  ASSERT_NE(scalar_fn, nullptr);
  ASSERT_NE(wide_fn, nullptr);

  const llvm::DataLayout& dl = module->getDataLayout();
  for (llvm::Instruction& inst : wide_fn->getEntryBlock()) {
    if (auto* alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
      EXPECT_GE(alloca->getAlign(), dl.getABITypeAlign(v8f32));
    } else if (auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
      EXPECT_EQ(store->getAlign(), llvm::Align(1));
    } else if (auto* load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
      EXPECT_EQ(load->getAlign(), llvm::Align(16));
    }
  }
  for (llvm::Instruction& inst : scalar_fn->getEntryBlock()) {
    if (auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
      EXPECT_EQ(store->getAlign(), llvm::Align(1));
    } else if (auto* load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
      EXPECT_EQ(load->getAlign(), dl.getABITypeAlign(f32));
    }
  }
}

TEST(CppGenIntrinsicsTest, ResizeDropsStalePointerByteBoundsAndAlign) {
  constexpr absl::string_view kLib = R"(
    define void @xla.copy.v4f32(
        ptr sret(<4 x float>) align 16 dereferenceable(16)
            initializes((0, 16)) %out,
        ptr align 16 dereferenceable_or_null(16) dead_on_return %in) {
      %x = load <4 x float>, ptr %in, align 16
      store <4 x float> %x, ptr %out, align 16
      ret void
    }
  )";
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kLib);
  const llvm::DataLayout& dl = module->getDataLayout();

  auto* f32 = llvm::Type::getFloatTy(context);
  for (unsigned width : {1u, 16u}) {
    llvm::Type* ty = width == 1 ? f32 : llvm::FixedVectorType::get(f32, width);
    std::string name =
        absl::StrCat("xla.copy.", width == 1 ? "" : "v16", "f32");
    SCOPED_TRACE(name);
    GetCppGenFunction(module.get(), name,
                      llvm::FunctionType::get(ty, {ty}, false));
    llvm::Function* body = module->getFunction(name + ".body");
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(body->getParamDereferenceableBytes(0), 0u);
    EXPECT_EQ(body->getParamAlign(0).valueOrOne(), dl.getABITypeAlign(ty));
    EXPECT_EQ(body->getParamDereferenceableOrNullBytes(1), 0u);
    EXPECT_FALSE(body->getParamAlign(1).has_value());
    EXPECT_FALSE(body->hasParamAttribute(0, llvm::Attribute::Initializes));
    EXPECT_FALSE(body->hasParamAttribute(1, llvm::Attribute::DeadOnReturn));
  }
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
}

// Guards against Clang codegen changes that make a template non-resizable
// (lane-dependent instructions, non-splat constants, non-intrinsic calls).
TEST(CppGenIntrinsicsTest, EveryMigratedTemplateResizesToEverySupportedWidth) {
  if (!AreCppGenIntrinsicsAvailable()) {
    GTEST_SKIP();
  }
  const absl::string_view kLibs[] = {
      ::llvm_ir::kAtanLlIr, ::llvm_ir::kExp2LlIr, ::llvm_ir::kExpm1LlIr,
      ::llvm_ir::kTrigLlIr, ::llvm_ir::kYnnpackUnaryLlIr};
  for (absl::string_view bitcode : kLibs) {
    if (bitcode.empty()) {
      continue;
    }
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module =
        ParseEmbeddedBitcode(context, bitcode);
    std::vector<std::string> templates;
    for (const llvm::Function& fn : *module) {
      if (!fn.isDeclaration() && fn.getName().starts_with("xla.")) {
        templates.push_back(fn.getName().str());
      }
    }
    EXPECT_FALSE(templates.empty());
    for (const std::string& tmpl : templates) {
      const bool is_f32 = absl::EndsWith(tmpl, ".v4f32");
      ASSERT_TRUE(is_f32 || absl::EndsWith(tmpl, ".v2f64")) << tmpl;
      const unsigned src_width = is_f32 ? 4 : 2;
      const unsigned bits = is_f32 ? 32 : 64;
      llvm::Type* elem = is_f32 ? llvm::Type::getFloatTy(context)
                                : llvm::Type::getDoubleTy(context);
      absl::string_view base = absl::string_view(tmpl).substr(
          0, tmpl.size() - absl::string_view("v4f32").size());
      for (unsigned width : {1u, 2u, 4u, 8u, 16u}) {
        if (width == src_width || width * bits > 512) {
          continue;
        }
        std::string name =
            absl::StrCat(base, width == 1 ? "" : absl::StrCat("v", width),
                         is_f32 ? "f32" : "f64");
        SCOPED_TRACE(name);
        llvm::Type* ty =
            width == 1 ? elem : llvm::FixedVectorType::get(elem, width);
        llvm::FunctionType* fn_ty = llvm::FunctionType::get(ty, {ty}, false);
        llvm::Function* fn = GetCppGenFunction(module.get(), name, fn_ty);
        EXPECT_FALSE(fn->isDeclaration());
        EXPECT_EQ(fn->getFunctionType(), fn_ty);
      }
    }
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
  }
}

TEST(CppGenIntrinsicsTest, ResizeUsesBodyOfAlreadyAdaptedTemplate) {
  constexpr absl::string_view kLib = R"(
    define void @xla.scale.v4f32(ptr sret(<4 x float>) align 16 %out,
                                 ptr byval(<4 x float>) align 16 %in) {
      %x = load <4 x float>, ptr %in, align 16
      %y = fmul <4 x float> %x, splat (float 2.500000e+00)
      store <4 x float> %y, ptr %out, align 16
      ret void
    }
  )";
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kLib);
  auto* f32 = llvm::Type::getFloatTy(context);
  auto* v4f32 = llvm::FixedVectorType::get(f32, 4);
  auto* v8f32 = llvm::FixedVectorType::get(f32, 8);
  // Wraps the template in an adapter and renames the template to `.body`.
  GetCppGenFunction(module.get(), "xla.scale.v4f32",
                    llvm::FunctionType::get(v4f32, {v4f32}, false));
  ASSERT_NE(module->getFunction("xla.scale.v4f32.body"), nullptr);

  llvm::Function* wide =
      GetCppGenFunction(module.get(), "xla.scale.v8f32",
                        llvm::FunctionType::get(v8f32, {v8f32}, false));
  EXPECT_FALSE(wide->isDeclaration());
  EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
}

TEST(CppGenIntrinsicsDeathTest, ResizeRejectsFixedByteSizeIntrinsics) {
  constexpr absl::string_view kLib = R"(
    declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
    define <4 x float> @xla.copy.v4f32(<4 x float> %x) {
      %a = alloca <4 x float>, align 16
      %b = alloca <4 x float>, align 16
      store <4 x float> %x, ptr %a, align 16
      call void @llvm.memcpy.p0.p0.i64(ptr %b, ptr %a, i64 16, i1 false)
      %v = load <4 x float>, ptr %b, align 16
      ret <4 x float> %v
    }
  )";
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kLib);
  auto* v8f32 = llvm::FixedVectorType::get(llvm::Type::getFloatTy(context), 8);
  EXPECT_DEATH(
      GetCppGenFunction(module.get(), "xla.copy.v8f32",
                        llvm::FunctionType::get(v8f32, {v8f32}, false)),
      "Cannot resize");
}

TEST(CppGenIntrinsicsDeathTest, ResizeRejectsGlobalsInsideConstantExpressions) {
  constexpr absl::string_view kLib = R"(
    @table = internal constant [8 x float] zeroinitializer
    define <4 x float> @xla.lookup.v4f32(<4 x float> %x) {
      %t = load <4 x float>, ptr getelementptr inbounds
          ([8 x float], ptr @table, i64 0, i64 4), align 4
      %y = fadd <4 x float> %x, %t
      ret <4 x float> %y
    }
  )";
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, kLib);
  auto* v8f32 = llvm::FixedVectorType::get(llvm::Type::getFloatTy(context), 8);
  EXPECT_DEATH(
      GetCppGenFunction(module.get(), "xla.lookup.v8f32",
                        llvm::FunctionType::get(v8f32, {v8f32}, false)),
      "Cannot resize");
}

TEST(CppGenIntrinsicsTest, LinkResizesWidthThatLibraryOnlyDeclares) {
  // The call keeps the declaration alive when the library is parsed.
  constexpr absl::string_view kLib = R"(
    declare <8 x float> @xla.scale.v8f32(<8 x float>)
    define <8 x float> @xla.twice.v8f32(<8 x float> %x) {
      %y = call <8 x float> @xla.scale.v8f32(<8 x float> %x)
      ret <8 x float> %y
    }
    define <4 x float> @xla.scale.v4f32(<4 x float> %x) {
      %y = fmul <4 x float> %x, splat (float 2.500000e+00)
      ret <4 x float> %y
    }
  )";
  llvm::LLVMContext context;
  llvm::Module module("dst", context);
  CppGenIntrinsicLibrary(kLib, "scale")
      .LinkFunctionsIntoModule(module, {"xla.scale.v8f32"});
  llvm::Function* wide = module.getFunction("xla.scale.v8f32");
  ASSERT_NE(wide, nullptr);
  EXPECT_FALSE(wide->isDeclaration());
  EXPECT_FALSE(llvm::verifyModule(module, &llvm::errs()));
}

TEST(CppGenIntrinsicsTest, ParseEmbeddedBitcodeAcceptsNonNullTerminatedSlice) {
  std::string padded = "define float @id(float %x) { ret float %x }TRAILING";
  absl::string_view slice =
      absl::string_view(padded).substr(0, padded.size() - 8);
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module = ParseEmbeddedBitcode(context, slice);
  ASSERT_NE(module, nullptr);
  EXPECT_NE(module->getFunction("id"), nullptr);
}

}  // namespace
}  // namespace xla::codegen
