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

#include "xla/codegen/intrinsic/fptrunc.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/FMF.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Casting.h"
#include "xla/codegen/intrinsic/intrinsic_compiler_lib.h"
#include "xla/codegen/intrinsic/simple_jit_runner.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::codegen::intrinsics {
using ::xla::codegen::intrinsic::JitRunner;

TEST(FpTruncTest, SclarIninsic) {
  EXPECT_EQ(FpTrunc::Name({Type::S(F32), Type::S(BF16)}),
            "xla.fptrunc.f32.to.bf16");
}

TEST(FpTruncTest, VectorIninsic) {
  EXPECT_EQ(FpTrunc::Name({Type::V(F32, 4), Type::V(BF16, 4)}),
            "xla.fptrunc.v4f32.to.v4bf16");
}

TEST(FpTruncTest, IsSupportedMatchesSupportedVectorTypes) {
  for (const auto& types : FpTrunc::SupportedVectorTypes()) {
    EXPECT_TRUE(FpTrunc::IsSupported("", types));
  }
  EXPECT_FALSE(FpTrunc::IsSupported("", {Type::S(F32), Type::S(F8E5M3FNU)}));
  EXPECT_FALSE(FpTrunc::IsSupported("", {Type::S(F32), Type::S(F16)}));
  EXPECT_FALSE(
      FpTrunc::IsSupported("", {Type::V(F32, 3), Type::V(F8E4M3FN, 3)}));
  EXPECT_FALSE(
      FpTrunc::IsSupported("", {Type::V(F32, 4), Type::V(F8E4M3FN, 8)}));
  EXPECT_FALSE(FpTrunc::IsSupported("", {Type::S(F32)}));
}

JitRunner CreateJitRunner(Type from, Type to) {
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = std::make_unique<llvm::Module>("test_module", *context);

  llvm::Function* func =
      FpTrunc::CreateDefinition(module.get(), from, to).value();
  func->setLinkage(llvm::Function::ExternalLinkage);
  EXPECT_FALSE(llvm::verifyFunction(*func));

  llvm::Function* wrapper = intrinsic::CreateWrapperIntArgToFp(func);
  wrapper->setLinkage(llvm::Function::ExternalLinkage);
  EXPECT_FALSE(llvm::verifyFunction(*wrapper));

  llvm::Function* wrapper2 = intrinsic::CreateWrapperFpRetToInt(func);
  wrapper2->setLinkage(llvm::Function::ExternalLinkage);
  EXPECT_FALSE(llvm::verifyFunction(*wrapper2));

  return JitRunner(std::move(module), std::move(context));
}

TEST(FpTruncExecutionTest, F32ToBf16_Vector16) {
  constexpr size_t kN = 16;
  const Type from = Type::V(F32, kN);
  const Type to = Type::V(BF16, kN);
  JitRunner jit = CreateJitRunner(from, to);
  auto fptrunc = jit.GetVectorizedFn<kN, uint16_t, float>(
      FpTrunc::Name({from, to}) + "_fptoi");
  constexpr float kEps = std::numeric_limits<float>::epsilon();
  std::array<float, kN> vals = {
      1.0f, -2.0f, 0.5f, 0.0f, -0.0f, 3.0f, -0.75f,
      // Rounds up to 65536.0f.
      65504.0f,
      // Ties round to even: 1 + 2^-8 rounds down, 1 + 3 * 2^-8 rounds up.
      1.00390625f, 1.01171875f,
      // Just above a tie rounds up.
      1.00390625f + kEps,
      // Rounds up to infinity.
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN()};
  std::array<uint16_t, kN> expected = {
      0x3F80, 0xC000, 0x3F00, 0x0000, 0x8000, 0x4040, 0xBF40, 0x4780,
      0x3F80, 0x3F82, 0x3F81, 0x7F80, 0x0000, 0x7F80, 0xFF80, 0x7FC0};
  EXPECT_EQ(fptrunc(vals), expected);
}

TEST(FpTruncExecutionTest, F64ToF8e5m2) {
  JitRunner jit = CreateJitRunner(Type::S(F64), Type::S(F8E5M2));
  // JitRunner doesn't have a direct helper for F64 input to int8_t output
  // wrapped as int64->int8 But GetScalarFn is a template. We need to pass
  // double. However, CreateWrapperIntArgToFp creates an integer argument
  // wrapper. For F64, the wrapper will take int64_t and bitcast to double.
  auto fptrunc = jit.GetScalarFn<int8_t(int64_t)>(
      FpTrunc::Name({Type::S(F64), Type::S(F8E5M2)}) + "_itofp");

  EXPECT_EQ(fptrunc(0), 0);
  // 1.0 in double: 0x3FF0000000000000
  // F8E5M2: 1 sign, 5 exp, 2 mantissa. Bias 15.
  // 1.0 = 1.0 * 2^0 -> Exp = 15 = 01111. Mantissa 00. Result 00111100 = 0x3C
  EXPECT_EQ(fptrunc(0x3FF0000000000000), 0x3C);

  // 1.5 in double: 0x3FF8000000000000
  // F8E5M2: 1.5 = 1.1 * 2^0 -> Exp 15. Mantissa 10. Result 00111110 = 0x3E
  EXPECT_EQ(fptrunc(0x3FF8000000000000), 0x3E);

  // Max finite F8E5M2: 57344.0
  // In double: 0x40EC000000000000
  // F8E5M2: 0x7B
  EXPECT_EQ(fptrunc(0x40EC000000000000), 0x7B);

  // 60000.0 in double: 0x40ED4C0000000000
  // 60000 < 61440 (overflow threshold), so it rounds to max finite (57344).
  EXPECT_EQ(fptrunc(0x40ED4C0000000000), 0x7B);

  // Overflow -> Inf
  // 62000.0 in double: 0x40EE460000000000
  // 62000 > 61440, so overflow.
  EXPECT_EQ(fptrunc(0x40EE460000000000), 0x7C);
}

namespace {

absl::Status AddFpTruncFunctions(llvm::Module* module, PrimitiveType from,
                                 PrimitiveType to, bool set_fast_math = false) {
  auto add_one = [&](Type f, Type t) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(llvm::Function * func,
                     FpTrunc::CreateDefinition(module, f, t));
    func->setLinkage(llvm::Function::ExternalLinkage);
    if (set_fast_math) {
      for (llvm::BasicBlock& bb : *func) {
        for (llvm::Instruction& inst : bb) {
          if (llvm::isa<llvm::FPMathOperator>(inst)) {
            inst.setFastMathFlags(llvm::FastMathFlags::getFast());
          }
        }
      }
    }
    if (llvm::verifyFunction(*func)) {
      return absl::InternalError(
          absl::StrCat("LLVM verification failed for ", func->getName().str()));
    }
    llvm::Function* wrapper = intrinsic::CreateWrapperIntArgToFp(func);
    wrapper->setLinkage(llvm::Function::ExternalLinkage);
    if (llvm::verifyFunction(*wrapper)) {
      return absl::InternalError(absl::StrCat("LLVM verification failed for ",
                                              wrapper->getName().str()));
    }
    return absl::OkStatus();
  };
  ABSL_RETURN_IF_ERROR(add_one(Type::S(from), Type::S(to)));
  for (size_t width : {2, 4, 8, 16}) {
    ABSL_RETURN_IF_ERROR(add_one(Type::V(from, width), Type::V(to, width)));
  }
  return absl::OkStatus();
}

absl::StatusOr<JitRunner> CreateAllF8FromJitRunner(PrimitiveType from,
                                                   bool set_fast_math = false) {
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module =
      std::make_unique<llvm::Module>("fptrunc_all_f8_module", *context);
  for (PrimitiveType f8_type : kF8Types) {
    ABSL_RETURN_IF_ERROR(
        AddFpTruncFunctions(module.get(), from, f8_type, set_fast_math));
  }
  if (set_fast_math) {
    intrinsic::RunInlineAndOptPasses(*module);
    if (llvm::verifyModule(*module)) {
      return absl::InternalError("LLVM verification failed for module");
    }
  }
  return JitRunner(std::move(module), std::move(context));
}

template <typename Src, typename SrcBits, typename F8>
uint8_t ExpectedTruncBits(SrcBits bits) {
  Src src;
  std::memcpy(&src, &bits, sizeof(Src));
  F8 expected;
  if constexpr (std::is_same_v<Src, half> || std::is_same_v<Src, bfloat16>) {
    expected = static_cast<F8>(static_cast<float>(src));
  } else {
    expected = static_cast<F8>(src);
  }
  uint8_t expected_bits = 0;
  std::memcpy(&expected_bits, &expected, 1);
  return expected_bits;
}

template <typename Src, typename SrcBits, typename F8, size_t Width>
void VerifyVectorTrunc(JitRunner& jit, PrimitiveType from_type,
                       PrimitiveType to_type,
                       const std::vector<SrcBits>& inputs) {
  auto fn = jit.GetVectorizedFn<Width, uint8_t, SrcBits>(
      FpTrunc::Name({Type::V(from_type, Width), Type::V(to_type, Width)}) +
      "_itofp");
  for (size_t base = 0; base < inputs.size(); base += Width) {
    std::array<SrcBits, Width> in{};
    for (size_t lane = 0; lane < Width; ++lane) {
      in[lane] = inputs[base + lane];
    }
    std::array<uint8_t, Width> out = fn(in);
    for (size_t lane = 0; lane < Width; ++lane) {
      EXPECT_EQ(out[lane], (ExpectedTruncBits<Src, SrcBits, F8>(in[lane])))
          << "width=" << Width << " input=0x" << std::hex << in[lane];
    }
  }
}

template <typename Src, typename SrcBits, typename F8>
void VerifyAllWidthsTrunc(JitRunner& jit, PrimitiveType from_type,
                          PrimitiveType to_type,
                          const std::vector<SrcBits>& inputs) {
  auto scalar_fn = jit.GetScalarFn<uint8_t(SrcBits)>(
      FpTrunc::Name({Type::S(from_type), Type::S(to_type)}) + "_itofp");
  for (SrcBits bits : inputs) {
    EXPECT_EQ(scalar_fn(bits), (ExpectedTruncBits<Src, SrcBits, F8>(bits)))
        << "scalar input=0x" << std::hex << bits;
  }
  VerifyVectorTrunc<Src, SrcBits, F8, 2>(jit, from_type, to_type, inputs);
  VerifyVectorTrunc<Src, SrcBits, F8, 4>(jit, from_type, to_type, inputs);
  VerifyVectorTrunc<Src, SrcBits, F8, 8>(jit, from_type, to_type, inputs);
  VerifyVectorTrunc<Src, SrcBits, F8, 16>(jit, from_type, to_type, inputs);
}

template <typename Src, typename SrcBits>
void VerifyAllF8TypesTrunc(JitRunner& jit, PrimitiveType from_type,
                           const std::vector<SrcBits>& inputs) {
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e4m3fn>(jit, from_type, F8E4M3FN,
                                                    inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e5m2>(jit, from_type, F8E5M2,
                                                  inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e4m3>(jit, from_type, F8E4M3,
                                                  inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e3m4>(jit, from_type, F8E3M4,
                                                  inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e4m3fnuz>(jit, from_type,
                                                      F8E4M3FNUZ, inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e5m2fnuz>(jit, from_type,
                                                      F8E5M2FNUZ, inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e4m3b11fnuz>(jit, from_type,
                                                         F8E4M3B11FNUZ, inputs);
  VerifyAllWidthsTrunc<Src, SrcBits, float8_e8m0fnu>(jit, from_type, F8E8M0FNU,
                                                     inputs);
}

std::vector<uint32_t> BuildDenseF32Inputs() {
  const std::array<uint32_t, 36> mant_samples = {
      0x000000u, 0x000001u, 0x07FFFFu, 0x080000u, 0x080001u, 0x0FFFFFu,
      0x100000u, 0x100001u, 0x17FFFFu, 0x180000u, 0x180001u, 0x1FFFFFu,
      0x200000u, 0x200001u, 0x27FFFFu, 0x280000u, 0x280001u, 0x2FFFFFu,
      0x300000u, 0x300001u, 0x380000u, 0x3FFFFFu, 0x400000u, 0x400001u,
      0x4FFFFFu, 0x500000u, 0x5FFFFFu, 0x600000u, 0x600001u, 0x680000u,
      0x6FFFFFu, 0x700000u, 0x700001u, 0x77FFFFu, 0x780000u, 0x7FFFFFu,
  };
  std::vector<uint32_t> inputs;
  inputs.reserve(2 * 256 * mant_samples.size() + 16);
  for (uint32_t sign : {0u, 1u}) {
    for (uint32_t exp = 0; exp < 256; ++exp) {
      for (uint32_t mant : mant_samples) {
        inputs.push_back((sign << 31) | (exp << 23) | mant);
      }
    }
  }
  while (inputs.size() % 16 != 0) {
    inputs.push_back(0);
  }
  return inputs;
}

std::vector<uint64_t> BuildDenseF64Inputs() {
  // Includes even-LSB and odd-LSB ties (and +/-1 ULP neighbors) for 0/2/3/4-bit
  // FP8 mantissas, including carry-out from all-ones mantissas.
  const std::array<uint64_t, 36> mant_samples = {
      0x0000000000000ULL, 0x0000000000001ULL, 0x07FFFFFFFFFFFULL,
      0x0800000000000ULL, 0x0800000000001ULL, 0x0FFFFFFFFFFFFULL,
      0x1000000000000ULL, 0x1000000000001ULL, 0x17FFFFFFFFFFFULL,
      0x1800000000000ULL, 0x1800000000001ULL, 0x1FFFFFFFFFFFFULL,
      0x2000000000000ULL, 0x2000000000001ULL, 0x2FFFFFFFFFFFFULL,
      0x3000000000000ULL, 0x3000000000001ULL, 0x3FFFFFFFFFFFFULL,
      0x4000000000000ULL, 0x4000000000001ULL, 0x5FFFFFFFFFFFFULL,
      0x6000000000000ULL, 0x6000000000001ULL, 0x7FFFFFFFFFFFFULL,
      0x8000000000000ULL, 0x8000000000001ULL, 0xC000000000000ULL,
      0xDFFFFFFFFFFFFULL, 0xE000000000000ULL, 0xE000000000001ULL,
      0xEFFFFFFFFFFFFULL, 0xF000000000000ULL, 0xF000000000001ULL,
      0xF7FFFFFFFFFFFULL, 0xF800000000000ULL, 0xFFFFFFFFFFFFFULL,
  };
  std::vector<uint64_t> exp_samples = {0, 1, 2, 894, 895, 896, 897, 898};
  for (uint64_t e = 1000; e <= 1048; ++e) {
    exp_samples.push_back(e);
  }
  for (uint64_t e :
       {1148ULL, 1149ULL, 1150ULL, 1151ULL, 1152ULL, 2046ULL, 2047ULL}) {
    exp_samples.push_back(e);
  }
  std::vector<uint64_t> inputs;
  inputs.reserve(2 * exp_samples.size() * mant_samples.size() + 16);
  for (uint64_t sign : {0ULL, 1ULL}) {
    for (uint64_t exp : exp_samples) {
      for (uint64_t mant : mant_samples) {
        inputs.push_back((sign << 63) | (exp << 52) | mant);
      }
    }
  }
  while (inputs.size() % 16 != 0) {
    inputs.push_back(0);
  }
  return inputs;
}

}  // namespace

TEST(FpTruncTest, F16ToF8AvoidsFpExtRuntimeCall) {
  llvm::LLVMContext context;
  llvm::Module module("fptrunc_ir_check", context);
  for (PrimitiveType f8_type : kF8Types) {
    ASSERT_OK_AND_ASSIGN(
        llvm::Function * fn,
        FpTrunc::CreateDefinition(&module, Type::S(F16), Type::S(f8_type)));
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        EXPECT_NE(inst.getOpcode(), llvm::Instruction::FPExt)
            << "Unexpected fpext in " << fn->getName().str();
      }
    }
  }
}

TEST(FpTruncExecutionTest, ExhaustiveAllF16ToAllF8) {
  std::vector<uint16_t> all_u16(65536);
  for (int i = 0; i < 65536; ++i) {
    all_u16[i] = static_cast<uint16_t>(i);
  }
  ASSERT_OK_AND_ASSIGN(JitRunner jit, CreateAllF8FromJitRunner(F16));
  VerifyAllF8TypesTrunc<half, uint16_t>(jit, F16, all_u16);
}

TEST(FpTruncExecutionTest, ExhaustiveAllBf16ToAllF8) {
  std::vector<uint16_t> all_u16(65536);
  for (int i = 0; i < 65536; ++i) {
    all_u16[i] = static_cast<uint16_t>(i);
  }
  ASSERT_OK_AND_ASSIGN(JitRunner jit, CreateAllF8FromJitRunner(BF16));
  VerifyAllF8TypesTrunc<bfloat16, uint16_t>(jit, BF16, all_u16);
}

TEST(FpTruncExecutionTest, DenseF32ToAllF8) {
  ASSERT_OK_AND_ASSIGN(JitRunner jit, CreateAllF8FromJitRunner(F32));
  VerifyAllF8TypesTrunc<float, uint32_t>(jit, F32, BuildDenseF32Inputs());
}

TEST(FpTruncExecutionTest, DenseF64ToAllF8) {
  ASSERT_OK_AND_ASSIGN(JitRunner jit, CreateAllF8FromJitRunner(F64));
  VerifyAllF8TypesTrunc<double, uint64_t>(jit, F64, BuildDenseF64Inputs());
}

TEST(FpTruncExecutionTest, DenseF32ToAllF8FastMathSafe) {
  ASSERT_OK_AND_ASSIGN(JitRunner jit,
                       CreateAllF8FromJitRunner(F32, /*set_fast_math=*/true));
  VerifyAllF8TypesTrunc<float, uint32_t>(jit, F32, BuildDenseF32Inputs());
}

TEST(FpTruncExecutionTest, ExhaustiveAllF16ToAllF8FastMathSafe) {
  std::vector<uint16_t> all_u16(65536);
  for (int i = 0; i < 65536; ++i) {
    all_u16[i] = static_cast<uint16_t>(i);
  }
  ASSERT_OK_AND_ASSIGN(JitRunner jit,
                       CreateAllF8FromJitRunner(F16, /*set_fast_math=*/true));
  VerifyAllF8TypesTrunc<half, uint16_t>(jit, F16, all_u16);
}

}  // namespace xla::codegen::intrinsics
