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

#include <cstdint>
#include <limits>
#include <utility>

#include "absl/numeric/bits.h"
#include "absl/strings/str_cat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/LLVMVectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/util.h"

namespace xla::gpu {

#define GEN_PASS_DEF_LOWERSHUFFLEREDUCEPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

mlir::Value Shuffle32(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                      int32_t distance, int32_t warp_size) {
  return mlir::gpu::ShuffleOp::create(b, value, distance, warp_size,
                                      mlir::gpu::ShuffleMode::DOWN)
      .getShuffleResult();
}

mlir::Value ShuffleIntOrFloat(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                              int32_t distance, int32_t warp_size) {
  mlir::Type ty = value.getType();
  int bit_width = ty.getIntOrFloatBitWidth();
  if (bit_width == 32) {
    return Shuffle32(b, value, distance, warp_size);
  }
  int n_shuffles = CeilOfRatio(bit_width, 32);
  mlir::IntegerType int_ty = b.getIntegerType(bit_width);
  mlir::IntegerType padded_int_ty = b.getIntegerType(n_shuffles * 32);
  value = mlir::arith::BitcastOp::create(b, int_ty, value);
  value = mlir::arith::ExtUIOp::create(b, padded_int_ty, value);
  if (n_shuffles > 1) {
    // Don't generate vectors if the size is 1.
    mlir::Type vector_type =
        mlir::LLVM::getVectorType(b.getI32Type(), n_shuffles);
    value = mlir::LLVM::BitcastOp::create(b, vector_type, value);
    mlir::Value result_vec = mlir::LLVM::UndefOp::create(b, vector_type);
    for (int i = 0; i < n_shuffles; ++i) {
      mlir::Value idx = mlir::arith::ConstantIntOp::create(b, i, 32);
      mlir::Value elem = mlir::LLVM::ExtractElementOp::create(b, value, idx);
      result_vec = mlir::LLVM::InsertElementOp::create(
          b, result_vec, Shuffle32(b, elem, distance, warp_size), idx);
    }
    value = mlir::LLVM::BitcastOp::create(b, padded_int_ty, result_vec);
  } else {
    value = Shuffle32(b, value, distance, warp_size);
  }
  value = mlir::arith::TruncIOp::create(b, int_ty, value);
  return mlir::LLVM::BitcastOp::create(b, ty, value);
}

mlir::Value ShuffleValue(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                         int32_t distance, int32_t warp_size) {
  mlir::Type ty = value.getType();
  if (mlir::isa<mlir::ComplexType>(ty)) {
    return mlir::complex::CreateOp::create(
        b, ty,
        ShuffleIntOrFloat(b, mlir::complex::ReOp::create(b, value), distance,
                          warp_size),
        ShuffleIntOrFloat(b, mlir::complex::ImOp::create(b, value), distance,
                          warp_size));
  }
  if (ty.isUnsignedInteger()) {
    mlir::IntegerType signless_ty =
        b.getIntegerType(ty.getIntOrFloatBitWidth());
    value = mlir::UnrealizedConversionCastOp::create(
                b, mlir::TypeRange{signless_ty}, value)
                .getResult(0);
    value = ShuffleIntOrFloat(b, value, distance, warp_size);
    return mlir::UnrealizedConversionCastOp::create(b, mlir::TypeRange{ty},
                                                    value)
        .getResult(0);
  }
  return ShuffleIntOrFloat(b, value, distance, warp_size);
}

struct RewriteShuffleReduce : mlir::OpRewritePattern<ShuffleReduceOp> {
  const int32_t warp_size;

  RewriteShuffleReduce(mlir::MLIRContext* context, int32_t warp_size)
      : OpRewritePattern(context), warp_size(warp_size) {}

  mlir::LogicalResult matchAndRewrite(
      ShuffleReduceOp op, mlir::PatternRewriter& rewriter) const override {
    int64_t max_distance = op.getMaxDistance();
    // TODO(jreiffers): Do this in a verifier.
    // max_distance == 0 is emitted by MultiRowReductionFusion when a single
    // thread reduces the entire row, and lowers to a no-op below.
    if (max_distance < 0 ||
        (max_distance > 0 &&
         !absl::has_single_bit(static_cast<uint64_t>(max_distance))) ||
        max_distance >= warp_size) {
      return op->emitOpError(
          "max_distance must be 0 or a power of 2 < warp_size");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    mlir::ValueRange values = op.getOperands();
    for (int32_t distance = static_cast<int32_t>(max_distance); distance > 0;
         distance /= 2) {
      mlir::SmallVector<mlir::Value> args = values;
      for (mlir::Value value : values) {
        args.push_back(ShuffleValue(b, value, distance, warp_size));
      }
      values = PureCallOp::create(b, op.getResultTypes(),
                                  op.getCombinerAttr().getAttr(), args)
                   .getResults();
    }
    rewriter.replaceOp(op, values);
    return mlir::success();
  }
};

class LowerShuffleReducePass
    : public impl::LowerShuffleReducePassBase<LowerShuffleReducePass> {
 public:
  using LowerShuffleReducePassBase::LowerShuffleReducePassBase;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    bool has_shuffle_reduce =
        func.walk([](ShuffleReduceOp) { return mlir::WalkResult::interrupt(); })
            .wasInterrupted();
    if (!has_shuffle_reduce) {
      return;
    }
    int64_t warp_size = warp_size_;
    if (warp_size <= 0 || warp_size > std::numeric_limits<int32_t>::max()) {
      func.emitError(absl::StrCat("warp_size must be in (0, ",
                                  std::numeric_limits<int32_t>::max(),
                                  "], got ", warp_size));
      signalPassFailure();
      return;
    }
    mlir::MLIRContext* ctx = &getContext();
    mlir::RewritePatternSet patterns(ctx);
    patterns.add<RewriteShuffleReduce>(ctx, static_cast<int32_t>(warp_size));
    if (mlir::failed(mlir::applyPatternsGreedily(func, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::gpu
