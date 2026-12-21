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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"  // IWYU pragma: keep
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::xla {

namespace mt = ::mlir::triton;

#define GEN_PASS_DEF_ROUNDF32TOTF32FORTF32DOTREWRITEPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

// TF32 has 11 significand bits (10 explicit + 1 implicit). Signed integers in
// [-2^(W-1), 2^(W-1)-1] fit exactly for W <= 12; unsigned integers in
// [0, 2^W-1] fit exactly for W <= 11.
constexpr unsigned kTf32SignificandBits = 11;
constexpr unsigned kMaxTf32ExactSignedIntBits = kTf32SignificandBits + 1;
constexpr unsigned kMaxTf32ExactUnsignedIntBits = kTf32SignificandBits;
// Lower 13 mantissa bits of an f32 value are zero when representable in TF32.
constexpr uint32_t kTf32TruncatedMantissaMask = (uint32_t{1} << 13) - 1;
constexpr size_t kMaxVisitedNodes = 64;

bool IsFloatTypeTf32Exact(Type type) {
  auto float_type =
      mlir::dyn_cast<mlir::FloatType>(mlir::getElementTypeOrSelf(type));
  if (!float_type) {
    return false;
  }
  return llvm::APFloat::isLosslesslyConvertibleTo(
      float_type.getFloatSemantics(), llvm::APFloat::FloatTF32(),
      /*IgnoreNaNs=*/true);
}

bool IsIntTypeTf32Exact(Type type, unsigned max_bits) {
  auto int_type =
      mlir::dyn_cast<mlir::IntegerType>(mlir::getElementTypeOrSelf(type));
  return int_type && int_type.getWidth() <= max_bits;
}

bool IsF32ValueTf32Exact(const llvm::APFloat& value) {
  uint32_t bits = static_cast<uint32_t>(value.bitcastToAPInt().getZExtValue());
  return (bits & kTf32TruncatedMantissaMask) == 0;
}

// Returns true if every element of `root` (of f32 element type) is already
// representable in TF32 without rounding loss (i.e., lower 13 mantissa bits are
// zero), making `cvt.rna.tf32.f32` a no-op.
bool IsTf32Exact(Value root) {
  llvm::SmallVector<Value, 16> worklist = {root};
  llvm::SmallPtrSet<Value, 16> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second) {
      continue;
    }
    if (visited.size() > kMaxVisitedNodes) {
      return false;
    }
    Operation* def = value.getDefiningOp();
    if (def == nullptr) {
      return false;
    }
    bool exact =
        llvm::TypeSwitch<Operation*, bool>(def)
            .Case<mlir::arith::ExtFOp>([](mlir::arith::ExtFOp op) {
              return IsFloatTypeTf32Exact(op.getIn().getType());
            })
            .Case<mt::FpToFpOp>([](mt::FpToFpOp op) {
              return IsFloatTypeTf32Exact(op.getSrc().getType());
            })
            .Case<mlir::arith::SIToFPOp>([](mlir::arith::SIToFPOp op) {
              return IsIntTypeTf32Exact(op.getIn().getType(),
                                        kMaxTf32ExactSignedIntBits);
            })
            .Case<mlir::arith::UIToFPOp>([](mlir::arith::UIToFPOp op) {
              return IsIntTypeTf32Exact(op.getIn().getType(),
                                        kMaxTf32ExactUnsignedIntBits);
            })
            .Case<mlir::arith::ConstantOp>([](mlir::arith::ConstantOp op) {
              if (auto float_attr =
                      mlir::dyn_cast<mlir::FloatAttr>(op.getValue())) {
                return float_attr.getType().isF32() &&
                       IsF32ValueTf32Exact(float_attr.getValue());
              }
              if (auto dense =
                      mlir::dyn_cast<mlir::DenseElementsAttr>(op.getValue())) {
                return dense.isSplat() && dense.getElementType().isF32() &&
                       IsF32ValueTf32Exact(
                           dense.getSplatValue<llvm::APFloat>());
              }
              return false;
            })
            .Case<mlir::arith::SelectOp>([&](mlir::arith::SelectOp op) {
              worklist.push_back(op.getTrueValue());
              worklist.push_back(op.getFalseValue());
              return true;
            })
            .Case<mt::TransOp, mt::ReshapeOp, mt::BroadcastOp, mt::ExpandDimsOp,
                  mt::SplatOp, mlir::arith::NegFOp, mlir::math::AbsFOp>(
                [&](Operation* op) {
                  worklist.push_back(op->getOperand(0));
                  return true;
                })
            .Default(false);
    if (!exact) {
      return false;
    }
  }
  return true;
}

class Tf32DotPattern : public OpRewritePattern<mt::DotOp> {
 public:
  explicit Tf32DotPattern(MLIRContext* context)
      : OpRewritePattern<mt::DotOp>(context) {}

  using OpRewritePattern<mt::DotOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mt::DotOp op, PatternRewriter& rewriter) const override {
    constexpr auto kTf32ArgsRounded = "tf32_arguments_rounded";
    if (op.getInputPrecision() != mt::InputPrecision::TF32) {
      return failure();
    }
    if (!op.getA().getType().getElementType().isF32()) {
      return failure();
    }
    if (!op.getB().getType().getElementType().isF32()) {
      return failure();
    }
    if (op->hasAttr(kTf32ArgsRounded)) {
      return failure();
    }

    bool round_lhs = !IsTf32Exact(op.getA());
    bool round_rhs = !IsTf32Exact(op.getB());
    if (!round_lhs && !round_rhs) {
      return failure();
    }

    auto round_to_tf32 = [&](Value value) -> Value {
      return ElementwiseInlineAsmOp::create(
                 rewriter, op.getLoc(), value.getType(),
                 "cvt.rna.tf32.f32 $0, $1;", "=r,r",
                 /*isPure=*/true, /*pack=*/1, llvm::ArrayRef<Value>{value})
          ->getResult(0);
    };

    Value lhs = round_lhs ? round_to_tf32(op.getA()) : op.getA();
    Value rhs = round_rhs ? round_to_tf32(op.getB()) : op.getB();
    auto dot = rewriter.replaceOpWithNewOp<mt::DotOp>(
        op, op.getC().getType(), lhs, rhs, op.getC(), mt::InputPrecision::TF32,
        /*maxNumImpreciseAcc=*/0);
    dot->setAttr(kTf32ArgsRounded, rewriter.getUnitAttr());
    return success();
  }
};

struct RoundF32ToTF32ForTf32DotRewritePass
    : public impl::RoundF32ToTF32ForTf32DotRewritePassBase<
          RoundF32ToTF32ForTf32DotRewritePass> {
  void runOnOperation() override {
    auto module = getOperation();
    RewritePatternSet patterns(&getContext(),
                               std::make_unique<Tf32DotPattern>(&getContext()));
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
