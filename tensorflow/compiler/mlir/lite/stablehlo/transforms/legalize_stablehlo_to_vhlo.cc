/* Copyright 2022 The StableHLO Authors.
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

#include <string>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"  // from @llvm-project
#include "mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/Dialect/Quant/IR/QuantTypes.h"  // from @llvm-project
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/IR/SymbolTable.h"  // from @llvm-project
#include "mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/IR/ValueRange.h"  // from @llvm-project
#include "mlir/IR/Visitors.h"  // from @llvm-project
#include "mlir/Pass/PassManager.h"  // from @llvm-project
#include "mlir/Pass/PassRegistry.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/Transforms/DialectConversion.h"  // from @llvm-project
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project
#include "stablehlo/api/PortableApi.h"  // from @stablehlo
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloTypes.h"  // from @stablehlo
#include "stablehlo/transforms/Passes.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/core/macros.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/stablehlo/transforms/stablehlo_passes.h"

#define DEBUG_TYPE "compat-passes"

namespace mlir {
namespace odml {

#define GEN_PASS_DEF_LEGALIZESTABLEHLOTOVHLOPASS
#define GEN_PASS_DEF_LEGALIZEVHLOTOSTABLEHLOPASS
#include "tensorflow/compiler/mlir/lite/stablehlo/transforms/stablehlo_passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// StableHLO --> VHLO types
//===----------------------------------------------------------------------===//

Value MaterializeIllegalCast(OpBuilder &builder, Type type,
                                            ValueRange inputs, Location loc) {
  return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
      ->getResult(0);
}

class StablehloToOdmlTypeConverter : public vhlo::VhloTypeConverter {
 public:
  StablehloToOdmlTypeConverter() : vhlo::VhloTypeConverter() {
    addConversion([](Type type) {
      if (type.getDialect().getNamespace() ==
          vhlo::VhloDialect::getDialectNamespace()) {
        return type;
      }
      LLVM_DEBUG(llvm::dbgs() << "Invalid type: " << type << '\n');
      return Type();
    });
    addConversion([](stablehlo::TokenType token) {
      return vhlo::TokenV1Type::get(token.getContext());
    });
    addBuiltinToVhloConversions();

    addSourceMaterialization(MaterializeIllegalCast);
    addTargetMaterialization(MaterializeIllegalCast);
  }

  Attribute convertEncoding(Attribute attr) const final {
    LLVM_DEBUG(llvm::dbgs() << "Converting encoding.\n" << attr << '\n');
    // Must be VHLO encoding, or convertible to VHLO encoding.
    if (attr.getDialect().getNamespace() ==
        vhlo::VhloDialect::getDialectNamespace())
      return attr;

    if (auto stablehlo_attr =
            mlir::dyn_cast_or_null<stablehlo::TypeExtensionsAttr>(attr)) {
      return vhlo::TypeExtensionsV1Attr::get(stablehlo_attr.getContext(),
                                             stablehlo_attr.getBounds());
    }

    // Was not VHLO encoding, or convertible.
    return {};
  }
};

class VhloToStablehloTypeConverter : public vhlo::VhloTypeConverter {
 public:
  VhloToStablehloTypeConverter() : vhlo::VhloTypeConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](vhlo::TokenV1Type token) {
      LLVM_DEBUG(llvm::dbgs() << "Converting TokenType\n");
      return stablehlo::TokenType::get(token.getContext());
    });
    addVhloToBuiltinConversions();

    addSourceMaterialization(MaterializeIllegalCast);
    addTargetMaterialization(MaterializeIllegalCast);
  }

  Attribute convertEncoding(Attribute attr) const final {
    if (auto vhlo_attr =
            mlir::dyn_cast_or_null<vhlo::TypeExtensionsV1Attr>(attr)) {
      return stablehlo::TypeExtensionsAttr::get(vhlo_attr.getContext(),
                                                vhlo_attr.getBounds());
    }
    // All encodings supported in StableHLO.
    return attr;
  }
};

//===----------------------------------------------------------------------===//
// StableHLO+TFL --> VHLO+TFL Ops
//===----------------------------------------------------------------------===//

// Wrap op result uses in an unrealized cast to create a cast to buffer
// any type changes to result, and apply type converter to result:
//   result = op(V0)
//   V1     = op2(result)
//   ==>
//   result = op(V0)
//   V1     = unrealized_cast(result)
//   V2     = op2(V1)
void ConvertAndWrapUsesInUnrealizedCast(Value result, TypeConverter &converter,
                                        IRRewriter &rewriter) {
  auto type = result.getType();
  result.setType(converter.convertType(result.getType()));
  auto new_value = converter.materializeSourceConversion(
      rewriter, result.getLoc(), type, {result});
  rewriter.replaceAllUsesExcept(result, new_value, new_value.getDefiningOp());
}

// Wrap operands in an an unrealized cast to create a cast to buffer any type
// changes to the operand, and apply type converter to operands:
//   V0 = op(operand)
//   ==>
//   V0 = unrealized_cast(operand)
//   V1 = op(V0)
void WrapOperandsInUnrealizedCastAndConvert(Operation *op,
                                            TypeConverter &converter,
                                            IRRewriter &rewriter) {
  for (int i = 0; i < op->getNumOperands(); ++i) {
    auto operand = op->getOperand(i);
    auto new_operand = converter.materializeSourceConversion(
        rewriter, op->getLoc(), converter.convertType(operand.getType()),
        {operand});
    op->setOperand(i, new_operand);
  }
}

// Returns true if `converter` can convert all operand, result and region block
// argument types of `op`.
//
// This is not the case for e.g. `vhlo.composite_v1` ops taking
// `!tfl.blockwise_quant` constants (see
// `SinkBlockwiseDequantizeIntoVhloComposite`): such types have no VHLO nor
// StableHLO equivalent, so these ops are kept as VHLO ops with builtin types,
// which is the form they are exported in.
bool HasConvertibleTypes(Operation* op, const TypeConverter& converter) {
  auto is_convertible = [&](Type type) {
    return static_cast<bool>(converter.convertType(type));
  };
  return llvm::all_of(op->getOperandTypes(), is_convertible) &&
         llvm::all_of(op->getResultTypes(), is_convertible) &&
         llvm::all_of(op->getRegions(), [&](Region& region) {
           return llvm::all_of(region, [&](Block& block) {
             return llvm::all_of(block.getArgumentTypes(), is_convertible);
           });
         });
}

// vhlo.op %1 : vhlo.tensor<...>
//   ==>
// vhlo.op %1 : tensor<...>
//
// VHLO ops with types that `converter` cannot convert are left untouched.
//
// TODO: There's likely a way to make MLIR manage the unrealized cast
// conversions using a specific rewriter.
LogicalResult ApplyTypeConverter(ModuleOp op, TypeConverter &converter) {
  IRRewriter rewriter(op->getContext());

  op->walk([&](Operation *op) {
    if (op->getDialect()->getNamespace() != "vhlo") return;
    if (!HasConvertibleTypes(op, converter)) return;

    // Convert operands
    rewriter.modifyOpInPlace(op, [&]() {
      rewriter.setInsertionPoint(op);
      WrapOperandsInUnrealizedCastAndConvert(op, converter, rewriter);

      // Convert op types
      for (auto value : op->getResults()) {
        rewriter.setInsertionPointAfter(value.getDefiningOp());
        ConvertAndWrapUsesInUnrealizedCast(value, converter, rewriter);
      }

      // Convert block arguments
      for (auto &region : op->getRegions()) {
        for (auto &block : region.getBlocks()) {
          rewriter.setInsertionPointToStart(&block);
          for (auto arg : block.getArguments()) {
            ConvertAndWrapUsesInUnrealizedCast(arg, converter, rewriter);
          }
        }
      }
    });
  });
  return success();
}

// Legalize StableHLO portion of program to VHLO, leaves TFL untouched
LogicalResult ApplyStablehloToVhloPatterns(ModuleOp module,
                                           bool is_func_legal) {
  MLIRContext *context = module.getContext();
  ConversionTarget target(*context);
  target.addIllegalDialect<stablehlo::StablehloDialect>();
  target.addDynamicallyLegalDialect<func::FuncDialect>(
      [&](auto) { return is_func_legal; });
  target.addLegalDialect<TFL::TensorFlowLiteDialect>();
  target.addLegalDialect<arith::ArithDialect>();
  target.addLegalDialect<vhlo::VhloDialect>();

  StablehloToOdmlTypeConverter converter;
  RewritePatternSet patterns(context);
  stablehlo::populateStablehloToVhloPatterns(context, &patterns, &converter);

  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    return module->emitError("Failed partial conversion to VHLO");
  }
  return success();
}

LogicalResult ApplyVhloToVersionPatterns(ModuleOp module,
                                         const std::string &version) {
  PassManager pm(module.getContext());
  pm.addPass(stablehlo::createVhloToVersionPass({version}));
  if (failed(pm.run(module))) {
    return module->emitError("Failed VHLO to version ") << version;
  }
  return success();
}

// Legalize VHLO portion of program to StableHLO, leaves TFL untouched.
LogicalResult ApplyVhloToStablehloPatterns(ModuleOp module) {
  MLIRContext *context = module.getContext();
  ConversionTarget target(*context);
  target.addIllegalDialect<vhlo::VhloDialect>();
  target.addLegalDialect<TFL::TensorFlowLiteDialect>();
  target.addLegalDialect<arith::ArithDialect>();
  target.addLegalDialect<func::FuncDialect>();
  target.addLegalDialect<stablehlo::StablehloDialect>();
  // VHLO ops left untouched by `ApplyTypeConverter` (same
  // `StablehloToOdmlTypeConverter` check as in `LegalizeVhloToStablehloPass`)
  // have no StableHLO equivalent, keep them as is.
  StablehloToOdmlTypeConverter to_vhlo_converter;
  target.addDynamicallyLegalDialect<vhlo::VhloDialect>([&](Operation* op) {
    return !HasConvertibleTypes(op, to_vhlo_converter);
  });

  VhloToStablehloTypeConverter converter;
  RewritePatternSet patterns(context);
  stablehlo::populateVhloToStablehloPatterns(context, &patterns, &converter);

  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    return module->emitError("Failed partial conversion to StableHLO");
  }
  return success();
}

// TODO(b/578226613): Temporary workaround to pass `!tfl.blockwise_quant`
// constants as `vhlo.composite_v1` (`STABLEHLO_COMPOSITE`) operands. Revert
// this function (and its call in `LegalizeStablehloToVhloPass`) once blockwise
// Q/DQ ops and a dedicated ODML composite op (lowered directly to
// `vhlo.composite_v1`, bypassing `stablehlo.composite`'s element-type
// constraint) are implemented.
bool TryFuseSrqBlockwiseConsumer(OpOperand& use, Type qconst_type) {
  if (use.getOperandNumber() != 1) return false;
  Operation* op = use.getOwner();
  if (auto fc = llvm::dyn_cast<TFL::FullyConnectedOp>(op)) {
    auto ranked = mlir::dyn_cast<RankedTensorType>(qconst_type);
    if (!ranked || ranked.getRank() != 2 ||
        fc.getWeightsFormat() != "DEFAULT" ||
        !mlir::isa<NoneType>(fc.getBias().getType())) {
      return false;
    }
    llvm::StringRef act = fc.getFusedActivationFunction();
    if (act != "NONE" && act != "RELU" && act != "RELU_N1_TO_1" &&
        act != "RELU6") {
      return false;
    }
  } else if (!llvm::isa<TFL::BatchMatMulOp>(op)) {
    return false;
  }

  auto is_signed_i8 = [](Type type) {
    auto qtype =
        mlir::dyn_cast<quant::UniformQuantizedType>(getElementTypeOrSelf(type));
    return qtype && qtype.isSigned() &&
           qtype.getStorageTypeIntegralWidth() == 8;
  };
  auto lhs_dq = op->getOperand(0).getDefiningOp<TFL::DequantizeOp>();
  if (!lhs_dq || !is_signed_i8(lhs_dq.getInput().getType())) return false;

  Value result = op->getResult(0);
  if (result.use_empty()) return false;
  Type out_type;
  SmallVector<Operation*> out_q_ops;
  for (Operation* user : result.getUsers()) {
    auto q = llvm::dyn_cast<TFL::QuantizeOp>(user);
    if (!q || !is_signed_i8(q.getType()) ||
        (out_type && q.getType() != out_type)) {
      return false;
    }
    out_type = q.getType();
    out_q_ops.push_back(q);
  }

  op->setOperand(0, lhs_dq.getInput());
  result.setType(out_type);
  for (Operation* q : out_q_ops) {
    q->getResult(0).replaceAllUsesWith(result);
    q->erase();
  }
  if (lhs_dq.use_empty()) lhs_dq.erase();
  return true;
}

Attribute GetVhloQuantAttr(Operation* op, llvm::StringRef name) {
  if (auto comp = mlir::dyn_cast<vhlo::CompositeOpV1>(op)) {
    auto dict = mlir::dyn_cast_or_null<vhlo::DictionaryV1Attr>(
        comp.getCompositeAttributes());
    if (!dict) return {};
    for (const auto& [k, v] : dict.getValue()) {
      if (auto ks = mlir::dyn_cast<vhlo::StringV1Attr>(k);
          ks && ks.getValue() == name) {
        return v;
      }
    }
    return {};
  }
  return op->getAttr(name);
}

Value StripUnrealizedCasts(Value value) {
  while (auto uc = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (uc.getNumOperands() != 1) break;
    value = uc.getOperand(0);
  }
  return value;
}

Value GetFullRangeInt8DrqInput(Value value) {
  Operation* op = StripUnrealizedCasts(value).getDefiningOp();
  if (!op || op->getNumOperands() == 0) return {};

  Value input;
  if (auto comp = mlir::dyn_cast<vhlo::CompositeOpV1>(op)) {
    auto name = mlir::dyn_cast_or_null<vhlo::StringV1Attr>(comp.getName());
    if (!name || name.getValue() != "quant.fake_quant") return {};
    input = comp.getOperand(0);
  } else if (auto cc = mlir::dyn_cast<vhlo::CustomCallOpV1>(op)) {
    auto target =
        mlir::dyn_cast_or_null<vhlo::StringV1Attr>(cc.getCallTargetName());
    if (!target || target.getValue() != "quant.fake_quant") return {};
    input = cc.getOperand(cc.getNumOperands() - 1);
  } else {
    return {};
  }
  input = StripUnrealizedCasts(input);

  if (GetVhloQuantAttr(op, "block_shape")) return {};

  if (Attribute scale = GetVhloQuantAttr(op, "scale")) {
    if (auto t = mlir::dyn_cast<vhlo::TensorV1Attr>(scale)) {
      if (!t.getData().empty()) return {};
    } else if (auto d = mlir::dyn_cast<DenseElementsAttr>(scale)) {
      if (!d.empty()) return {};
    } else if (auto a = mlir::dyn_cast<vhlo::ArrayV1Attr>(scale)) {
      if (!a.getValue().empty()) return {};
    } else {
      return {};
    }
  }

  Attribute dtype_attr = GetVhloQuantAttr(op, "dtype");
  llvm::StringRef dtype;
  if (auto s = mlir::dyn_cast_or_null<vhlo::StringV1Attr>(dtype_attr)) {
    dtype = s.getValue();
  } else if (auto s = mlir::dyn_cast_or_null<StringAttr>(dtype_attr)) {
    dtype = s.getValue();
  }
  if (dtype != "i8") return {};

  if (Attribute nr_attr = GetVhloQuantAttr(op, "narrow_range")) {
    if (auto b = mlir::dyn_cast<vhlo::BooleanV1Attr>(nr_attr)) {
      if (b.getValue()) return {};
    } else if (auto b = mlir::dyn_cast<BoolAttr>(nr_attr)) {
      if (b.getValue()) return {};
    } else {
      return {};
    }
  }

  if (!getElementTypeOrSelf(input.getType()).isF32()) return {};
  return input;
}

bool TryFuseDrqBlockwiseConsumer(OpOperand& use, Type qconst_type) {
  if (use.getOperandNumber() != 1) return false;
  auto fc = mlir::dyn_cast<TFL::FullyConnectedOp>(use.getOwner());
  if (!fc) return false;
  auto ranked = mlir::dyn_cast<RankedTensorType>(qconst_type);
  if (!ranked || ranked.getRank() != 2 || fc.getWeightsFormat() != "DEFAULT") {
    return false;
  }
  llvm::StringRef act = fc.getFusedActivationFunction();
  if (act != "NONE" && act != "RELU" && act != "RELU_N1_TO_1" &&
      act != "RELU6") {
    return false;
  }
  if (!getElementTypeOrSelf(fc.getResult(0).getType()).isF32()) return false;
  Value bias = fc.getBias();
  if (!mlir::isa<NoneType>(bias.getType()) &&
      !getElementTypeOrSelf(bias.getType()).isF32()) {
    return false;
  }
  Value orig_in = fc.getInput();
  Value drq_input = GetFullRangeInt8DrqInput(orig_in);
  if (!drq_input) return false;

  fc.getInputMutable().assign(drq_input);
  fc.setAsymmetricQuantizeInputsAttr(BoolAttr::get(fc.getContext(), true));
  for (Value cur = orig_in; cur && cur != drq_input && cur.use_empty();) {
    Operation* def = cur.getDefiningOp();
    if (!def || !def->use_empty() || def->getNumOperands() == 0) break;
    cur = mlir::isa<vhlo::CompositeOpV1>(def)
              ? def->getOperand(0)
              : def->getOperand(def->getNumOperands() - 1);
    def->erase();
  }
  return true;
}

void SinkBlockwiseDequantizeIntoVhloComposite(ModuleOp module) {
  SymbolTable symbol_table(module);
  module->walk([&](vhlo::CompositeOpV1 composite) {
    auto decomp_attr =
        mlir::dyn_cast<vhlo::StringV1Attr>(composite.getDecomposition());
    func::FuncOp decomp =
        decomp_attr ? symbol_table.lookup<func::FuncOp>(decomp_attr.getValue())
                    : nullptr;
    if (!decomp || decomp.isExternal() ||
        !llvm::hasSingleElement(decomp.getBody())) {
      return;
    }

    for (unsigned i = 0; i < composite.getNumOperands(); ++i) {
      Value operand = composite.getOperand(i);
      Value base = StripUnrealizedCasts(operand);
      auto cast_op = base.getDefiningOp<TFL::CastOp>();
      if (cast_op &&
          !mlir::isa<FloatType>(getElementTypeOrSelf(cast_op.getType()))) {
        cast_op = nullptr;
      }
      auto dq_op = cast_op
                       ? cast_op.getInput().getDefiningOp<TFL::DequantizeOp>()
                       : base.getDefiningOp<TFL::DequantizeOp>();
      if (!dq_op) continue;

      Value qconst = dq_op.getInput();
      if (!llvm::isa_and_nonnull<TFL::QConstOp, TFL::SparseQConstOp>(
              qconst.getDefiningOp()) ||
          !mlir::isa<TFL::BlockwiseQuantType>(
              getElementTypeOrSelf(qconst.getType())) ||
          i >= decomp.getBody().front().getNumArguments()) {
        continue;
      }

      Block& entry = decomp.getBody().front();
      BlockArgument arg = entry.getArgument(i);
      if (arg.getType() != qconst.getType()) {
        arg.setType(qconst.getType());
        SmallVector<OpOperand*> uses;
        for (OpOperand& use : arg.getUses()) {
          uses.push_back(&use);
        }
        SmallVector<OpOperand*> unfused_uses;
        for (OpOperand* use : uses) {
          if (!TryFuseSrqBlockwiseConsumer(*use, qconst.getType()) &&
              !TryFuseDrqBlockwiseConsumer(*use, qconst.getType())) {
            unfused_uses.push_back(use);
          }
        }
        if (!unfused_uses.empty()) {
          OpBuilder builder = OpBuilder::atBlockBegin(&entry);
          Value rep = TFL::DequantizeOp::create(
              builder, composite.getLoc(), dq_op.getOutput().getType(), arg);
          if (cast_op) {
            rep = TFL::CastOp::create(builder, composite.getLoc(),
                                      cast_op.getType(), rep);
          }
          for (OpOperand* use : unfused_uses) {
            use->set(rep);
          }
        }
        decomp.setFunctionType(
            FunctionType::get(decomp.getContext(), entry.getArgumentTypes(),
                              decomp.getFunctionType().getResults()));
      }

      composite.setOperand(i, qconst);
      for (Value cur = operand; cur && cur != qconst && cur.use_empty();) {
        Operation* def = cur.getDefiningOp();
        if (!def || def->getNumOperands() != 1) break;
        cur = def->getOperand(0);
        def->erase();
      }
    }
  });
}

}  // namespace

struct LegalizeStablehloToVhloPass
    : public impl::LegalizeStablehloToVhloPassBase<
          LegalizeStablehloToVhloPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::string target_version = tflite_vhlo_serialization_version;
    VhloToStablehloTypeConverter to_builtin_converter;

    // StableHLO --> VHLO (allow funcs)
    //   VHLO -> Downgrade to tflite_vhlo_serialization_version
    //     VHLO Tensor --> Builtin Tensor
    //       Remove cast(tensor->vhlo) -> cast(vhlo->tensor) pattern
    if (failed(ApplyStablehloToVhloPatterns(module,
                                            /*is_func_legal=*/true)) ||
        failed(ApplyVhloToVersionPatterns(module, target_version)) ||
        failed(ApplyTypeConverter(module, to_builtin_converter)))
      return signalPassFailure();
    SinkBlockwiseDequantizeIntoVhloComposite(module);
  }
};

struct LegalizeVhloToStablehloPass
    : public impl::LegalizeVhloToStablehloPassBase<
          LegalizeVhloToStablehloPass> {
  void runOnOperation() override {
    // Revert the tensor types to VHLO
    auto module = getOperation();
    StablehloToOdmlTypeConverter to_vhlo_converter;

    // Builtin Tensor --> VHLO Tensor
    //   StableHLO --> VHLO
    //     VHLO --> Upgrade to current
    //       VHLO --> StableHLO
    //         Remove cast(tensor->vhlo) -> cast(vhlo->tensor) pattern
    if (failed(ApplyTypeConverter(module, to_vhlo_converter)) ||
        failed(ApplyVhloToVersionPatterns(module,
                                          stablehlo::getCurrentVersion())) ||
        failed(ApplyVhloToStablehloPatterns(module)))
      return signalPassFailure();
  }
};

static PassRegistration<LegalizeStablehloToVhloPass> pass_s2v;
static PassRegistration<LegalizeVhloToStablehloPass> pass_v2s;

}  // namespace odml
}  // namespace mlir
