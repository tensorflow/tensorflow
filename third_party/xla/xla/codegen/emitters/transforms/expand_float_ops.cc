/* Copyright 2024 The OpenXLA Authors.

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
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/emitters/implicit_arith_op_builder.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/intrinsic/fpext.h"
#include "xla/codegen/intrinsic/fptrunc.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/mlir/utils/type_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/mhlo/transforms/map_mhlo_to_scalar_op.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace emitters {

namespace ma = ::mlir::arith;

using ma::SelectOp;
using mlir::Value;

#define GEN_PASS_DEF_EXPANDFLOATOPSPASS
#include "xla/codegen/emitters/transforms/passes.h.inc"

namespace {

using Val = ImplicitArithOpBuilder;

struct RewriteErf32Pattern : public mlir::OpRewritePattern<mlir::math::ErfOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::ErfOp op, mlir::PatternRewriter& rewriter) const override {
    if (!op.getType().isF32()) {
      return rewriter.notifyMatchFailure(op, "not an f32 erf");
    }

    static const std::array<float, 5> kAlpha{
        0.00022905065861350646f, 0.0034082910107109506f, 0.050955695062380861f,
        0.18520832239976145f, 1.128379143519084f};

    static const std::array<float, 7> kBeta{-1.1791602954361697e-7,
                                            0.000023547966471313185f,
                                            0.0010179625278914885f,
                                            0.014070470171167667f,
                                            0.11098505178285362f,
                                            0.49746925110067538f,
                                            1.0f};

    // We clamp x to be within [-c;c] where c = erfinv(1-2^-23), outside of
    // which x should be +/-1.
    constexpr float kErfInvOneMinusHalfULP = 3.7439211627767994f;

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto c = [&](float v) -> Value {
      return ma::ConstantFloatOp::create(b, rewriter.getF32Type(),
                                         llvm::APFloat(v));
    };

    auto poly = [&](auto x, auto coefficients) -> Value {
      auto r = c(coefficients[0]);
      for (int i = 1; i < coefficients.size(); ++i) {
        r = mlir::math::FmaOp::create(b, r, x, c(coefficients[i]));
      }
      return r;
    };

    Value original_x = op.getOperand();
    // For |x| >= kErfInvOneMinusHalfULP, erf(x) rounds to ±1 in f32, so
    // return copysign(1, x) instead of evaluating the polynomial on the
    // clamped input. Without this the polynomial evaluated at the clamp
    // boundary gives ~0.9999998 (3 ULPs short of 1.0) for large x.
    Value abs_x = mlir::math::AbsFOp::create(b, original_x);
    Value saturates = ma::CmpFOp::create(b, ma::CmpFPredicate::OGE, abs_x,
                                         c(kErfInvOneMinusHalfULP));
    Value saturated_value =
        mlir::math::CopySignOp::create(b, c(1.0f), original_x);

    Value x = ma::MaximumFOp::create(b, original_x, c(-kErfInvOneMinusHalfULP));
    x = ma::MinimumFOp::create(b, x, c(kErfInvOneMinusHalfULP));
    Value x2 = ma::MulFOp::create(b, x, x);
    Value poly_result = ma::DivFOp::create(
        b, ma::MulFOp::create(b, x, poly(x2, kAlpha)), poly(x2, kBeta));

    rewriter.replaceOpWithNewOp<SelectOp>(op, saturates, saturated_value,
                                          poly_result);

    return mlir::success();
  }
};

int GetSignificandBits(mlir::FloatType ty) {
  return llvm::APFloat::semanticsPrecision(ty.getFloatSemantics()) - 1;
}

int GetExponentBias(mlir::FloatType ty) {
  return 1 - llvm::APFloat::semanticsMinExponent(ty.getFloatSemantics()) -
         !llvm::APFloat::semanticsHasZero(ty.getFloatSemantics());
}

bool IsFNUZ(mlir::FloatType ty) {
  return llvm::isa<mlir::Float8E4M3B11FNUZType, mlir::Float8E4M3FNUZType,
                   mlir::Float8E5M2FNUZType>(ty);
}

Value IsInf(Value value, mlir::ImplicitLocOpBuilder& b) {
  auto ty = mlir::cast<mlir::FloatType>(value.getType());
  if (mlir::LLVM::isCompatibleOuterType(ty)) {
    value = mlir::math::AbsFOp::create(b, value);
    Value inf = ma::ConstantFloatOp::create(
        b, ty, llvm::APFloat::getInf(ty.getFloatSemantics()));
    return ma::CmpFOp::create(b, ma::CmpFPredicate::OEQ, value, inf);
  }

  assert(ty.getIntOrFloatBitWidth() <= 8);
  // F8E5M2, F8E4M3, F8E3M4 are the only 8 bit float with infinities.
  if (llvm::isa<mlir::Float8E5M2Type>(ty)) {
    Val bits{ma::BitcastOp::create(b, b.getI8Type(), value), &b};
    return (bits & 0x7F) == 0x7C;
  } else if (llvm::isa<mlir::Float8E4M3Type>(ty)) {
    Val bits{ma::BitcastOp::create(b, b.getI8Type(), value), &b};
    return (bits & 0x7F) == 0x78;
  } else if (llvm::isa<mlir::Float8E3M4Type>(ty)) {
    Val bits{ma::BitcastOp::create(b, b.getI8Type(), value), &b};
    return (bits & 0x7F) == 0x70;
  } else {
    return ma::ConstantIntOp::create(b, b.getI1Type(), false);
  }
}

Value IsNaN(Value value, mlir::ImplicitLocOpBuilder& b) {
  auto ty = value.getType();
  if (mlir::LLVM::isCompatibleOuterType(ty)) {
    return ma::CmpFOp::create(b, ma::CmpFPredicate::UNO, value, value);
  }
  // MX float types have neither infinities nor NaNs.
  if (llvm::isa<mlir::Float4E2M1FNType, mlir::Float6E2M3FNType,
                mlir::Float6E3M2FNType>(ty)) {
    return ma::ConstantIntOp::create(b, b.getI1Type(), false);
  }

  assert(ty.getIntOrFloatBitWidth() == 8);
  Val bits{ma::BitcastOp::create(b, b.getI8Type(), value), &b};
  if (llvm::isa<mlir::Float8E5M2Type>(ty)) {
    return (bits & 0b0111'1111).cmp(ma::CmpIPredicate::ugt, 0b0111'1100);
  } else if (llvm::isa<mlir::Float8E4M3Type>(ty)) {
    return (bits & 0b0111'1111).cmp(ma::CmpIPredicate::ugt, 0b0111'1000);
  } else if (llvm::isa<mlir::Float8E4M3FNType>(ty)) {
    return (bits & 0b0111'1111) == 0b0111'1111;
  } else if (llvm::isa<mlir::Float8E3M4Type>(ty)) {
    return (bits & 0b0111'1111).cmp(ma::CmpIPredicate::ugt, 0b0111'0000);
  } else if (llvm::isa<mlir::Float8E8M0FNUType, mlir::Float8E5M3FNUType>(ty)) {
    return bits == 0xFF;
  }
  return bits == 0x80;
}

Value EmitReducePrecision(Value value, int exponent_bits, int mantissa_bits,
                          mlir::ImplicitLocOpBuilder& b) {
  mlir::mhlo::ReducePrecisionOp::Properties properties;
  properties.exponent_bits = b.getI32IntegerAttr(exponent_bits);
  properties.mantissa_bits = b.getI32IntegerAttr(mantissa_bits);
  return mlir::mhlo::MhloOpToStdScalarOp::mapOpOfType<
      mlir::mhlo::ReducePrecisionOp>(
      b.getLoc(), value.getType(), {value.getType()},
      mlir::mhlo::ReducePrecisionOp::Adaptor(value, nullptr, properties),
      /*attributes=*/{}, &b);
}

Value EmitF16ToF8e5m2(Value in, mlir::ImplicitLocOpBuilder& b) {
  Val in_bits{ma::BitcastOp::create(b, b.getI16Type(), in), &b};
  // Use this method of checking for NaN because it's the same as what's used
  // in the reduce precision lowering.
  Value is_nan = (in_bits & 32767).cmp(ma::CmpIPredicate::ugt, 31744);

  Value value = EmitReducePrecision(in, 5, 2, b);
  value = ma::BitcastOp::create(b, b.getI16Type(), value);
  value = ma::ShRUIOp::create(b, value,
                              ma::ConstantIntOp::create(b, b.getI16Type(), 8));
  value = ma::TruncIOp::create(b, b.getI8Type(), value);
  // When the input is NaN, just truncating can turn a NaN into an inf if the
  // mantissa becomes 0.
  value = ma::SelectOp::create(
      b, is_nan, ma::ConstantIntOp::create(b, value.getType(), 0x7F), value);
  return ma::BitcastOp::create(b, b.getType<mlir::Float8E5M2Type>(), value);
}

Value EmitFloatConversion(Value value, mlir::FloatType to_ty,
                          mlir::ImplicitLocOpBuilder& b) {
  using ma::CmpIPredicate;

  auto from_ty = mlir::cast<mlir::FloatType>(value.getType());
  if (to_ty == b.getType<mlir::Float8E5M2Type>() && from_ty == b.getF16Type()) {
    return EmitF16ToF8e5m2(value, b);
  }

  if (to_ty == b.getType<mlir::Float8E5M2Type>() &&
      from_ty == b.getBF16Type()) {
    // Going through f32 and f16 is significantly faster than the fallback code
    // below.
    return EmitF16ToF8e5m2(
        ma::TruncFOp::create(b, b.getF16Type(),
                             ma::ExtFOp::create(b, b.getF32Type(), value)),
        b);
  }

  // Fallback code. The generated code here is not good. If you end up here,
  // you might want to add a more specific conversion.
  // This is a port of ConvertImpl in
  // https://github.com/jax-ml/ml_dtypes/blob/main/ml_dtypes/include/float8.h

  int from_mantissa = GetSignificandBits(from_ty);
  int from_bias = GetExponentBias(from_ty);
  int from_min_exp =
      llvm::APFloat::semanticsMinExponent(from_ty.getFloatSemantics());
  int from_max_exp =
      llvm::APFloat::semanticsMaxExponent(from_ty.getFloatSemantics());
  auto from_int_ty = b.getIntegerType(from_ty.getIntOrFloatBitWidth());

  int to_mantissa = GetSignificandBits(to_ty);
  int to_bias = GetExponentBias(to_ty);
  int to_min_exp =
      llvm::APFloat::semanticsMinExponent(to_ty.getFloatSemantics());
  int to_max_exp =
      llvm::APFloat::semanticsMaxExponent(to_ty.getFloatSemantics());
  auto to_int_ty = b.getIntegerType(to_ty.getIntOrFloatBitWidth());

  mlir::IntegerType wide_int_ty;
  if (from_ty.getWidth() <= 8 && to_ty.getWidth() <= 8) {
    wide_int_ty = b.getI16Type();
  } else {
    wide_int_ty = b.getIntegerType(
        std::max(from_int_ty.getWidth(), to_int_ty.getWidth()));
    // Avoid overflow for bit shifts.
    auto may_overflow = [&](mlir::Type a, mlir::Type b) {
      return llvm::isa<mlir::Float8E8M0FNUType>(a) && b.isF16();
    };
    if (may_overflow(from_ty, to_ty) || may_overflow(to_ty, from_ty)) {
      wide_int_ty = b.getI32Type();
    }
  }
  auto convert_int = [&](mlir::Type ty, Value v) -> Val {
    if (v.getType() == ty) {
      return {v, &b};
    }
    if (ty.getIntOrFloatBitWidth() < v.getType().getIntOrFloatBitWidth()) {
      return {ma::TruncIOp::create(b, ty, v), &b};
    }
    return {ma::ExtUIOp::create(b, ty, v), &b};
  };

  int64_t exp_offset = to_bias - from_bias;
  int digit_shift = to_mantissa - from_mantissa;

  int from_width = value.getType().getIntOrFloatBitWidth();
  Val from_bits{ma::BitcastOp::create(b, b.getIntegerType(from_width), value),
                &b};
  if (from_width < 8) {
    from_bits = convert_int(b.getIntegerType(8), from_bits);
  }

  auto cst = [&](mlir::Type ty, int64_t n) -> Val {
    return {ma::ConstantIntOp::create(b, ty, n), &b};
  };

  bool from_signed =
      llvm::APFloat::semanticsHasSignedRepr(from_ty.getFloatSemantics());
  bool to_signed =
      llvm::APFloat::semanticsHasSignedRepr(to_ty.getFloatSemantics());
  bool from_has_zero =
      llvm::APFloat::semanticsHasZero(from_ty.getFloatSemantics());
  bool to_has_zero = llvm::APFloat::semanticsHasZero(to_ty.getFloatSemantics());

  // Shift bits to destination type, without sign bit.
  Val from_sign_bit;
  if (from_signed) {
    from_sign_bit = from_bits.shrui(from_width - 1) != 0;
    from_bits = from_bits & ((1ULL << (from_width - 1)) - 1);
  }

  auto cst_bits = [&](llvm::APFloat f) {
    return cst(b.getIntegerType(llvm::APFloat::getSizeInBits(f.getSemantics())),
               f.bitcastToAPInt().getZExtValue());
  };
  Value to_nan;
  Value to_inf;
  Val to_zero;

  // MX float types have neither infinities nor NaNs.
  if (llvm::isa<mlir::Float4E2M1FNType, mlir::Float6E2M3FNType,
                mlir::Float6E3M2FNType>(to_ty)) {
    to_zero = cst_bits(llvm::APFloat::getZero(to_ty.getFloatSemantics()));
    to_nan = to_zero | (1ULL << (to_ty.getWidth() - 1));
    to_inf = cst_bits(llvm::APFloat::getLargest(to_ty.getFloatSemantics()));
  } else if (!to_has_zero) {
    to_nan = cst_bits(llvm::APFloat::getNaN(to_ty.getFloatSemantics()));
    to_inf = to_nan;
    to_zero = Val{to_nan, &b};
  } else {
    to_inf = cst_bits(llvm::APFloat::getInf(to_ty.getFloatSemantics()));
    to_nan = cst_bits(llvm::APFloat::getNaN(to_ty.getFloatSemantics()));
    to_zero = cst_bits(llvm::APFloat::getZero(to_ty.getFloatSemantics()));
  }

  auto round_bits_to_nearest_even = [&](Val bits, Val roundoff,
                                        bool use_implicit_bit = false) {
    assert(bits.value().getType() == roundoff.value().getType());
    // Round to nearest even by adding a bias term.
    // Consider a bit pattern
    //   FFF...FLRTT...T,
    // where bits RTT...T need to be rounded-off.  We add a bias term to the
    // bit pattern s.t. a carry is introduced to round up only if
    // - L is 1, R is 1, OR
    // - L is 0, R is 1, any T is one.
    // We do this by adding L to a bit pattern consisting of all T = 1.
    Val bias = !use_implicit_bit
                   ? (bits.shrui(roundoff) & 1) +
                         (bits.MakeConstant(1).shl(roundoff - 1) - 1)
                   : bits.MakeConstant(1).shl(roundoff - 1);
    return bits + bias;
  };

  // Happy path: no subnormals, infinities or NaNs.
  Value result;
  {
    // Round the mantissa if it is shrinking.
    Val rounded_from_bits = convert_int(wide_int_ty, from_bits);
    if (digit_shift < 0) {
      rounded_from_bits =
          round_bits_to_nearest_even(
              rounded_from_bits, rounded_from_bits.MakeConstant(-digit_shift),
              /*use_implicit_bit=*/to_mantissa == 0) &
          ~((1ll << (-digit_shift)) - 1);
    }

    // Re-bias the exponent.
    rounded_from_bits = rounded_from_bits + (exp_offset << from_mantissa);

    // Check for overflows by aligning the significands. We always align the
    // narrower significand to the wider significand.
    int64_t to_highest = llvm::APFloat::getLargest(to_ty.getFloatSemantics())
                             .bitcastToAPInt()
                             .getZExtValue();
    int64_t aligned_highest = to_highest;
    if (digit_shift < 0) {
      aligned_highest <<= -digit_shift;
      // Shift down, all dropped bits should already be zero.
      result = rounded_from_bits.shrui(-digit_shift);
    } else {
      // Shift up, inserting zeros in the newly created digits.
      rounded_from_bits = rounded_from_bits.shl(digit_shift);
      result = rounded_from_bits;
    }
    result = convert_int(to_int_ty, result);

    // `From` supports larger values than `To`, we may overflow.
    if (std::make_pair(to_max_exp, to_mantissa) <
        std::make_pair(from_max_exp, from_mantissa)) {
      result = SelectOp::create(
          b, rounded_from_bits.cmp(CmpIPredicate::ugt, aligned_highest), to_inf,
          result);
    }
  }

  auto i32_ty = b.getI32Type();
  Val biased_from_exp = convert_int(i32_ty, from_bits.shrui(from_mantissa));

  if (to_min_exp < from_min_exp) {
    // `To` supports more exponents near zero which means that some subnormal
    // values in `From` may become normal.

    // Subnormals.
    Val bits = convert_int(wide_int_ty, from_bits);

    // Determine exponent in target type.
    Value clz = convert_int(
        i32_ty, mlir::math::CountLeadingZerosOp::create(b, from_bits));
    Value msb = cst(i32_ty, std::max(from_width, 8) - 1) - clz;
    Value normalization_factor = cst(i32_ty, from_mantissa) - msb;

    Val biased_exponent = cst(i32_ty, exp_offset + 1) - normalization_factor;
    // If the result is subnormal, adjust the subnormal bits to account for
    // the difference in exponent bias. Without zero, biased exponent 0 is
    // normal and values with biased_exponent < 0 clamp to code 0.
    Value subnormal_bits = bits;
    if (!to_has_zero) {
      subnormal_bits = bits.MakeConstant(0);
    } else if (exp_offset < wide_int_ty.getWidth()) {
      subnormal_bits = bits.shl(exp_offset);
    }

    // Result is normal. Shift the mantissa to account for the number of
    // leading zero digits, and clear the hidden bit.
    // Insert the exponent bits.
    Value normal_bits =
        (bits.shl(convert_int(wide_int_ty, normalization_factor)) &
         ~(1 << from_mantissa)) |
        convert_int(wide_int_ty, biased_exponent).shl(from_mantissa);

    // Without zero (E8M0), biased exponent 0 is a normal binade, not the
    // subnormal one.
    Value is_subnormal = biased_exponent.cmp(
        to_has_zero ? CmpIPredicate::sle : CmpIPredicate::slt, 0);
    bits =
        Val(SelectOp::create(b, is_subnormal, subnormal_bits, normal_bits), &b);
    if (digit_shift >= 0) {
      bits = bits.shl(digit_shift);
    } else {
      bits = round_bits_to_nearest_even(bits, bits.MakeConstant(-digit_shift),
                                        /*use_implicit_bit=*/to_mantissa == 0);
      bits = bits.shrui(-digit_shift);
    }
    bits = convert_int(to_int_ty, bits);

    result = SelectOp::create(b, biased_from_exp == 0, bits, result);
  } else if (to_min_exp > from_min_exp) {
    // `To` supports fewer exponents near zero which means that some values in
    // `From` may become subnormal.
    Val biased_to_exp = biased_from_exp + (to_bias - from_bias);
    if (!to_has_zero) {
      // Without zero or subnormals (E8M0), biased exponent 0 is normal and
      // already handled above; smaller positive inputs saturate to code 0
      // (from_bits == 0 is mapped to NaN below).
      result = SelectOp::create(b, biased_to_exp.cmp(CmpIPredicate::slt, 0),
                                cst(to_int_ty, 0), result);
    } else {
      // Subnormals and zero.
      // Round and shift mantissa down.
      Val from_has_leading_one =
          from_has_zero ? biased_from_exp != 0 : cst(i32_ty, 1);
      Val from_has_leading_one_i32 = convert_int(i32_ty, from_has_leading_one);
      from_has_leading_one = convert_int(from_int_ty, from_has_leading_one);
      Val exponent_shift_i32 =
          (from_has_leading_one_i32 - biased_to_exp) - digit_shift;
      // Insert the implicit leading 1 bit on the mantissa for normalized
      // inputs.
      Val rounded_from_bits = (from_bits & ((1ll << from_mantissa) - 1)) |
                              from_has_leading_one.shl(from_mantissa);

      // NOTE: we need to round again from the original from_bits,
      // otherwise the lower precision bits may already be lost.  There is
      // an edge-case where rounding to a normalized value would normally
      // round down, but for a subnormal, we need to round up.
      Val exponent_shift_from_ty = convert_int(from_int_ty, exponent_shift_i32);
      Val exponent_shift_to_ty = convert_int(to_int_ty, exponent_shift_i32);
      Val positive_bits = convert_int(
          to_int_ty,
          round_bits_to_nearest_even(rounded_from_bits, exponent_shift_from_ty)
              .shrui(exponent_shift_from_ty));
      // To avoid UB, limit rounding and shifting to the full mantissa plus
      // leading 1.
      positive_bits = Val(
          SelectOp::create(
              b, exponent_shift_i32.cmp(CmpIPredicate::sle, from_mantissa + 1),
              positive_bits, to_zero),
          &b);

      Val negative_bits = convert_int(to_int_ty, rounded_from_bits)
                              .shl(to_zero - exponent_shift_to_ty);
      Value bits =
          SelectOp::create(b, exponent_shift_i32.cmp(CmpIPredicate::sgt, 0),
                           positive_bits, negative_bits);
      result = SelectOp::create(b, biased_to_exp.cmp(CmpIPredicate::sle, 0),
                                bits, result);
    }
  }

  Value result_is_inf = IsInf(value, b);
  Value input_is_nan = IsNaN(value, b);

  if (from_signed) {
    if (!to_signed) {
      // Converting a negative non-zero number to an unsigned type results in
      // NaN. Negative zero maps to to_zero (zero if supported, otherwise NaN).
      input_is_nan = (from_sign_bit & (from_bits != 0)) | input_is_nan;
    } else if (IsFNUZ(to_ty)) {
      // Clear the sign bit if the result is zero (the output has no negative
      // zero). Handle the edge case when the input is zero and the result is
      // not.
      Val result_is_non_zero =
          (digit_shift > 0 ? from_bits : Val{result, &b}) != 0;
      from_sign_bit = from_sign_bit & result_is_non_zero;
    } else if (IsFNUZ(from_ty)) {
      // Clear the sign bit if the input is NaN (it's positive but encoded as
      // negative 0).
      from_sign_bit = from_sign_bit ^ input_is_nan;
    }
  }

  if (from_has_zero) {
    result = SelectOp::create(b, from_bits == 0, to_zero, result);
  }
  result = SelectOp::create(b, result_is_inf, to_inf, result);
  result = SelectOp::create(b, input_is_nan, to_nan, result);

  // Insert sign bit.
  if (from_signed && to_signed) {
    Value neg_result = Val{result, &b} | (1ll << (to_int_ty.getWidth() - 1));
    result = SelectOp::create(b, from_sign_bit, neg_result, result);
  }
  result = ma::BitcastOp::create(b, to_ty, result);
  return result;
}

template <typename Op>
class RewriteFloatCastPattern : public mlir::OpRewritePattern<Op> {
 public:
  RewriteFloatCastPattern(mlir::MLIRContext* context,
                          bool expand_f8_conversions)
      : mlir::OpRewritePattern<Op>(context),
        expand_f8_conversions_(expand_f8_conversions) {}

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    using FloatValue = mlir::TypedValue<mlir::FloatType>;
    using Intrinsic = std::conditional_t<std::is_same_v<Op, ma::TruncFOp>,
                                         codegen::intrinsics::FpTrunc,
                                         codegen::intrinsics::FpExt>;

    if (!op.getType().isFloat()) {
      return rewriter.notifyMatchFailure(op, "not a scalar float");
    }

    auto src = mlir::cast<FloatValue>(op.getOperand());
    auto dst_ty = mlir::cast<mlir::FloatType>(op.getType());
    mlir::FloatType narrow_ty =
        std::is_same_v<Op, ma::TruncFOp> ? dst_ty : src.getType();
    if (narrow_ty.getWidth() > 8) {
      return rewriter.notifyMatchFailure(op, "not an 8 bit (or less) float");
    }
    if (!expand_f8_conversions_) {
      codegen::intrinsics::Type from_type = codegen::intrinsics::Type::S(
          ConvertMlirTypeToPrimitiveType(src.getType()));
      codegen::intrinsics::Type to_type =
          codegen::intrinsics::Type::S(ConvertMlirTypeToPrimitiveType(dst_ty));
      if (Intrinsic::IsSupported("", {from_type, to_type})) {
        return rewriter.notifyMatchFailure(op, "deferred to intrinsic");
      }
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    rewriter.replaceOp(op, EmitFloatConversion(src, dst_ty, b));
    return mlir::success();
  }

 private:
  bool expand_f8_conversions_;
};

// Lowering for cmpf : f8 for float to pred conversions.
struct RewriteF8Cst : public mlir::OpRewritePattern<ma::CmpFOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ma::CmpFOp op, mlir::PatternRewriter& rewriter) const override {
    if (!op.getLhs().getType().isFloat()) {
      return rewriter.notifyMatchFailure(op, "not a scalar cmpf");
    }

    using FloatValue = mlir::TypedValue<mlir::FloatType>;
    auto lhs = mlir::cast<FloatValue>(op.getLhs());
    auto rhs = mlir::cast<FloatValue>(op.getRhs());

    if (lhs.getType().getWidth() > 8) {
      return rewriter.notifyMatchFailure(op, "not an 8 bit (or less) cmpf");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    // Skip the f32 conversion if we're comparing UNE.cst.
    llvm::APFloat rhs_cst(rhs.getType().getFloatSemantics());
    if (op.getPredicate() == ma::CmpFPredicate::UNE &&
        mlir::matchPattern(rhs, mlir::m_ConstantFloat(&rhs_cst))) {
      mlir::Type int_ty = rewriter.getIntegerType(lhs.getType().getWidth());
      Val int_value{ma::BitcastOp::create(b, int_ty, lhs), &b};
      int64_t constant = rhs_cst.bitcastToAPInt().getZExtValue();
      // If we're comparing to +-0, compare the absolute values.
      if (rhs_cst.isZero() && !IsFNUZ(lhs.getType()) &&
          llvm::APFloat::semanticsHasSignedRepr(
              lhs.getType().getFloatSemantics())) {
        int64_t mask = (1 << (lhs.getType().getWidth() - 1)) - 1;
        int_value = int_value & mask;
        constant &= mask;
      }
      auto cst = ma::ConstantIntOp::create(b, int_ty, constant);
      rewriter.replaceOpWithNewOp<ma::CmpIOp>(op, ma::CmpIPredicate::ne,
                                              int_value, cst);
      return mlir::success();
    }

    auto lhs_ext = ma::ExtFOp::create(b, b.getF32Type(), lhs);
    auto rhs_ext = ma::ExtFOp::create(b, b.getF32Type(), rhs);
    rewriter.replaceOpWithNewOp<ma::CmpFOp>(op, op->getResultTypes(),
                                            mlir::ValueRange{lhs_ext, rhs_ext},
                                            op->getAttrs());
    return mlir::success();
  }
};

struct RewriteAbsFPattern : public mlir::OpRewritePattern<mlir::math::AbsFOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::AbsFOp op, mlir::PatternRewriter& rewriter) const override {
    using FloatValue = mlir::TypedValue<mlir::FloatType>;
    auto src = mlir::dyn_cast<FloatValue>(op.getOperand());
    if (!src) {
      return rewriter.notifyMatchFailure(op, "not a scalar float");
    }
    // LowerGpuOpsToNVVMOps has a lowering for abs that doesn't work with bf16.
    // Once that's removed, remove the code for BF16 here.
    if (src.getType().getWidth() > 8 && !src.getType().isBF16()) {
      return rewriter.notifyMatchFailure(op,
                                         "not an f8 (or less) or bf16 absf");
    }

    // If type is unsigned, the operation is a no-op.
    if (!llvm::APFloat::semanticsHasSignedRepr(
            src.getType().getFloatSemantics())) {
      rewriter.replaceAllOpUsesWith(op, op.getOperand());
      return mlir::success();
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    mlir::Type i_ty = rewriter.getIntegerType(src.getType().getWidth());
    Val value{ma::BitcastOp::create(b, i_ty, src), &b};
    int64_t mask = (1ull << (src.getType().getWidth() - 1)) - 1;
    value = value & mask;
    rewriter.replaceOpWithNewOp<ma::BitcastOp>(op, src.getType(), value);
    return mlir::success();
  }
};

template <typename Op>
struct RewriteIToFpPattern : public mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    if (!op.getType().isFloat() || op.getType().getIntOrFloatBitWidth() > 8) {
      return rewriter.notifyMatchFailure(op, "not an f8 (or less) itofp");
    }
    Value to_float =
        Op::create(rewriter, op.getLoc(), rewriter.getF32Type(), op.getIn());
    rewriter.replaceOpWithNewOp<ma::TruncFOp>(op, op.getType(), to_float);
    return mlir::success();
  }
};

template <typename Op>
struct RewriteFpToIPattern : public mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    if (!op.getIn().getType().isFloat() ||
        op.getIn().getType().getIntOrFloatBitWidth() > 8) {
      return rewriter.notifyMatchFailure(op, "not an f8 (or less) fptoi");
    }
    Value to_f32 = ma::ExtFOp::create(rewriter, op.getLoc(),
                                      rewriter.getF32Type(), op.getIn());
    rewriter.replaceOpWithNewOp<Op>(op, op.getType(), to_f32);
    return mlir::success();
  }
};

template <typename Op>
struct RewriteMinMaxFPattern : public mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    using FloatValue = mlir::TypedValue<mlir::FloatType>;
    auto lhs = mlir::dyn_cast<FloatValue>(op.getLhs());
    auto rhs = mlir::dyn_cast<FloatValue>(op.getRhs());
    if (!lhs || !rhs) {
      return rewriter.notifyMatchFailure(op, "not a scalar float");
    }
    if (lhs.getType().getWidth() > 8) {
      return rewriter.notifyMatchFailure(op, "not an 8 bit (or less) float");
    }
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto lhs_f32 = ma::ExtFOp::create(b, b.getF32Type(), lhs);
    auto rhs_f32 = ma::ExtFOp::create(b, b.getF32Type(), rhs);
    auto max_f32 = Op::create(b, lhs_f32, rhs_f32, op.getFastmathAttr());
    rewriter.replaceOpWithNewOp<ma::TruncFOp>(op, lhs.getType(), max_f32);
    return mlir::success();
  }
};

class ExpandFloatOpsPass
    : public impl::ExpandFloatOpsPassBase<ExpandFloatOpsPass> {
 public:
  using ExpandFloatOpsPassBase::ExpandFloatOpsPassBase;
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<RewriteFloatCastPattern<ma::TruncFOp>,
                 RewriteFloatCastPattern<ma::ExtFOp>>(&getContext(),
                                                      expand_f8_conversions_);
    patterns.add<
        RewriteMinMaxFPattern<ma::MaximumFOp>,
        RewriteMinMaxFPattern<ma::MinimumFOp>,
        RewriteMinMaxFPattern<ma::MaxNumFOp>,
        RewriteMinMaxFPattern<ma::MinNumFOp>, RewriteAbsFPattern, RewriteF8Cst,
        RewriteIToFpPattern<ma::SIToFPOp>, RewriteIToFpPattern<ma::UIToFPOp>,
        RewriteFpToIPattern<ma::FPToSIOp>, RewriteFpToIPattern<ma::FPToUIOp>>(
        &getContext());
    if (approximate_tanh_) {
      mlir::populatePolynomialApproximateTanhPattern(patterns);
    }
    patterns.add<RewriteErf32Pattern>(&getContext());
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace emitters
}  // namespace xla
