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

#include <utility>

#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace mlir::triton::xla {

#define GEN_PASS_DEF_TRITONXLACONVERTUNSUPPORTEDTYPESPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

template <typename OpType>
struct GenericOpConversionPattern final : public OpConversionPattern<OpType> {
  using OpConversionPattern<OpType>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      OpType op, typename OpType::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Operation* replacement = rewriter.clone(*op);
    replacement->setOperands(adaptor.getOperands());
    const TypeConverter* converter = this->getTypeConverter();
    for (auto result : replacement->getResults()) {
      result.setType(converter->convertType(result.getType()));
    }
    rewriter.replaceOp(op, replacement);
    return success();
  }
};

struct ScatterOpConversionPattern final
    : public OpConversionPattern<::xla::xtile::ScatterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ::xla::xtile::ScatterOp op, ::xla::xtile::ScatterOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    if (!op.getCombiner().empty()) {
      return rewriter.notifyMatchFailure(
          op, "unsupported type conversion for xtile.scatter with combiner");
    }
    rewriter.replaceOpWithNewOp<::xla::xtile::ScatterOp>(
        op, adaptor.getSources(), adaptor.getDestinations(),
        adaptor.getOffsets(), adaptor.getMask(), op.getUniqueAttr());
    return success();
  }
};

struct ConstantOpConversionPattern final
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      arith::ConstantOp op, arith::ConstantOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type new_type = getTypeConverter()->convertType(op.getType());
    if (new_type == op.getType()) {
      return failure();
    }
    auto dense_attr = llvm::dyn_cast<DenseElementsAttr>(op.getValue());
    if (!dense_attr) {
      return failure();
    }
    auto new_shaped_type = llvm::cast<ShapedType>(new_type);
    auto new_attr = DenseElementsAttr::getFromRawBuffer(
        new_shaped_type, dense_attr.getRawData());
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, new_attr);
    return success();
  }
};

class TritonXLAConvertUnsupportedTypesPass
    : public impl::TritonXLAConvertUnsupportedTypesPassBase<
          TritonXLAConvertUnsupportedTypesPass> {
 public:
  using Base::Base;

 private:
  void runOnOperation() override {
    // Triton has no support for f8E8M0FNU outside of tt.dot_scaled, so we
    // store and move such values around as i8.
    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    converter.addConversion([&](Float8E8M0FNUType type) {
      return IntegerType::get(type.getContext(), 8);
    });
    converter.addConversion([&](ShapedType type) {
      return type.clone(converter.convertType(type.getElementType()));
    });

    converter.addConversion([&](triton::PointerType type) {
      return triton::PointerType::get(
          converter.convertType(type.getPointeeType()), type.getAddressSpace());
    });
    converter.addConversion([&](FunctionType type) -> Type {
      SmallVector<Type> new_inputs, new_results;
      if (failed(converter.convertTypes(type.getInputs(), new_inputs)) ||
          failed(converter.convertTypes(type.getResults(), new_results))) {
        return nullptr;
      }
      return type.clone(new_inputs, new_results);
    });

    auto* ctx = &getContext();
    ConversionTarget target(*ctx);
    target.addDynamicallyLegalOp<::xla::xtile::EntryFuncOp>(
        [&](::xla::xtile::EntryFuncOp op) {
          return converter.isSignatureLegal(op.getFunctionType()) &&
                 converter.isLegal(&op.getBody());
        });
    target.markUnknownOpDynamicallyLegal(
        [&](Operation* op) { return converter.isLegal(op); });

    RewritePatternSet patterns(ctx);
    patterns.add<
        // go/keep-sorted start
        ConstantOpConversionPattern,
        GenericOpConversionPattern<::xla::xtile::ExtractTileOp>,
        GenericOpConversionPattern<::xla::xtile::GatherOp>,
        GenericOpConversionPattern<::xla::xtile::InsertTileOp>,
        GenericOpConversionPattern<BitcastOp>,
        GenericOpConversionPattern<BroadcastOp>,
        GenericOpConversionPattern<DotScaledOp>,
        GenericOpConversionPattern<ExpandDimsOp>,
        GenericOpConversionPattern<ReshapeOp>,
        GenericOpConversionPattern<SplatOp>,
        GenericOpConversionPattern<TransOp>,
        GenericOpConversionPattern<UnsplatOp>,
        GenericOpConversionPattern<arith::BitcastOp>,
        GenericOpConversionPattern<arith::SelectOp>,
        GenericOpConversionPattern<tensor::ExtractOp>,
        GenericOpConversionPattern<tensor::FromElementsOp>,
        ScatterOpConversionPattern
        // go/keep-sorted end
        >(converter, ctx);
    scf::populateSCFStructuralTypeConversions(converter, patterns);
    populateFunctionOpInterfaceTypeConversionPattern<::xla::xtile::EntryFuncOp>(
        patterns, converter);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
