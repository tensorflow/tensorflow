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

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "absl/strings/string_view.h"
#include "llvm/ADT/APFloat.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/emitters/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/utils.h"
#include "xla/codegen/intrinsic/cpp/intrinsic_declarations.h"
#include "xla/codegen/intrinsic/erf.h"
#include "xla/codegen/intrinsic/exp.h"
#include "xla/codegen/intrinsic/fpext.h"
#include "xla/codegen/intrinsic/fptrunc.h"
#include "xla/codegen/intrinsic/log1p.h"
#include "xla/codegen/intrinsic/rsqrt.h"
#include "xla/codegen/intrinsic/tanh.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/mlir/utils/type_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace emitters {

#define GEN_PASS_DEF_LOWERXLAINTRINSICLIBPASS
#include "xla/codegen/emitters/transforms/passes.h.inc"

namespace {

using llvm::SmallVector;
using mlir::TypeRange;
using mlir::Value;

namespace mm = ::mlir::math;
namespace mv = ::mlir::vector;
namespace ma = ::mlir::arith;
namespace mf = ::mlir::func;
namespace ci = ::xla::codegen::intrinsics;

// TODO(talts): Add LowerMathOpPattern based on MathFunction instances.

struct TargetTypes {
  SmallVector<ci::Type, 2> vector_types;
  SmallVector<ci::Type, 2> scalar_types;
  bool needs_upcast = false;
};

bool NeedsUpcast(mlir::Type type) {
  mlir::Type elem_type = mlir::getElementTypeOrSelf(type);
  return elem_type.isBF16() || elem_type.isF16();
}

template <typename Op>
inline constexpr bool kIsFloatCastOp =
    std::is_same_v<Op, ma::TruncFOp> || std::is_same_v<Op, ma::ExtFOp>;

template <typename Op>
PrimitiveType GetTargetPrimitiveType(mlir::Type type) {
  mlir::Type elem_type = mlir::getElementTypeOrSelf(type);
  if constexpr (!kIsFloatCastOp<Op>) {
    if (NeedsUpcast(elem_type)) {
      return xla::F32;
    }
  }
  return ConvertMlirTypeToPrimitiveType(elem_type);
}

template <typename Op>
SmallVector<ci::Type, 2> GetVectorTargetTypes(Op op, int64_t num_elements) {
  SmallVector<ci::Type, 2> vector_types;
  for (mlir::Type type : TypeRange(op->getOperands())) {
    vector_types.push_back(
        ci::Type::V(GetTargetPrimitiveType<Op>(type), num_elements));
  }
  if constexpr (kIsFloatCastOp<Op>) {
    mlir::Type result_element_type = mlir::getElementTypeOrSelf(op.getType());
    PrimitiveType result_target_type =
        ConvertMlirTypeToPrimitiveType(result_element_type);
    vector_types.push_back(ci::Type::V(result_target_type, num_elements));
  }
  return vector_types;
}

template <typename Op>
TargetTypes GetTargetTypes(Op op) {
  TargetTypes target_types;
  auto vector_type = mlir::dyn_cast<mlir::VectorType>(op.getType());
  for (mlir::Type type : TypeRange(op->getOperands())) {
    if constexpr (!kIsFloatCastOp<Op>) {
      if (NeedsUpcast(type)) {
        target_types.needs_upcast = true;
      }
    }
    PrimitiveType target_type = GetTargetPrimitiveType<Op>(type);
    if (vector_type) {
      target_types.vector_types.push_back(
          ci::Type::V(target_type, vector_type.getNumElements()));
    }
    target_types.scalar_types.push_back(ci::Type::S(target_type));
  }
  if constexpr (kIsFloatCastOp<Op>) {
    mlir::Type result_element_type = mlir::getElementTypeOrSelf(op.getType());
    PrimitiveType result_target_type =
        ConvertMlirTypeToPrimitiveType(result_element_type);
    if (vector_type) {
      target_types.vector_types.push_back(
          ci::Type::V(result_target_type, vector_type.getNumElements()));
    }
    target_types.scalar_types.push_back(ci::Type::S(result_target_type));
  }
  return target_types;
}

template <typename Intrinsic, typename Op>
std::optional<int64_t> FindSupportedSubvectorSize(
    Op op, absl::string_view features_str, int64_t total_elements) {
  for (int64_t k = total_elements / 2; k >= 2; --k) {
    if (total_elements % k != 0) {
      continue;
    }
    SmallVector<ci::Type, 2> sub_vector_types = GetVectorTargetTypes<Op>(op, k);
    if (Intrinsic::IsSupported(features_str, sub_vector_types)) {
      return k;
    }
  }
  return std::nullopt;
}

template <typename Intrinsic>
mlir::func::FuncOp GetDeclaration(mlir::ImplicitLocOpBuilder& b,
                                  mlir::ModuleOp module_op,
                                  llvm::ArrayRef<ci::Type> types) {
  return Intrinsic::GetOrInsertDeclaration(b, module_op, types);
}

Value MaybeUpcastToF32(mlir::ImplicitLocOpBuilder& b, Value value,
                       bool needs_upcast) {
  if (!needs_upcast) {
    return value;
  }
  if (auto vec_type = mlir::dyn_cast<mlir::VectorType>(value.getType())) {
    return EmitFloatCast(value, vec_type.clone(b.getF32Type()), b);
  }
  return EmitFloatCast(value, b.getF32Type(), b);
}

template <typename Intrinsic, typename Op>
Value CallIntrinsicFunc(mlir::ImplicitLocOpBuilder& b, Op op,
                        const TargetTypes& target_types,
                        mlir::VectorType vec_type, bool vector_supported,
                        std::optional<int64_t> subvector_size) {
  auto module_op = op->template getParentOfType<mlir::ModuleOp>();

  if (vector_supported) {
    SmallVector<Value> compute_inputs;
    compute_inputs.reserve(op->getNumOperands());
    for (Value operand : op->getOperands()) {
      compute_inputs.push_back(
          MaybeUpcastToF32(b, operand, target_types.needs_upcast));
    }
    auto intrinsic_decl =
        GetDeclaration<Intrinsic>(b, module_op, target_types.vector_types);
    Value compute_result =
        mf::CallOp::create(b, intrinsic_decl, compute_inputs).getResult(0);
    return target_types.needs_upcast
               ? EmitFloatCast(compute_result, op.getType(), b)
               : compute_result;
  }

  if (subvector_size.has_value()) {
    int64_t k = *subvector_size;
    int64_t num_chunks = vec_type.getNumElements() / k;
    SmallVector<ci::Type, 2> sub_vector_types = GetVectorTargetTypes<Op>(op, k);
    auto sub_intrinsic_decl =
        GetDeclaration<Intrinsic>(b, module_op, sub_vector_types);

    mlir::VectorType sub_res_type =
        mlir::VectorType::get({k}, vec_type.getElementType());
    Value compute_result = ma::ConstantOp::create(b, op.getLoc(), op.getType(),
                                                  b.getZeroAttr(op.getType()));

    for (int64_t i = 0; i < num_chunks; ++i) {
      SmallVector<Value> sub_inputs;
      sub_inputs.reserve(op->getNumOperands());
      for (Value operand : op->getOperands()) {
        Value sub_input = operand;
        if (mlir::isa<mlir::VectorType>(operand.getType())) {
          sub_input = mv::ExtractStridedSliceOp::create(
              b, operand,
              /*offsets=*/llvm::ArrayRef<int64_t>{i * k},
              /*sizes=*/llvm::ArrayRef<int64_t>{k},
              /*strides=*/llvm::ArrayRef<int64_t>{1});
        }
        sub_inputs.push_back(
            MaybeUpcastToF32(b, sub_input, target_types.needs_upcast));
      }
      Value sub_result =
          mf::CallOp::create(b, sub_intrinsic_decl, sub_inputs).getResult(0);
      if (target_types.needs_upcast) {
        sub_result = EmitFloatCast(sub_result, sub_res_type, b);
      }
      compute_result = mv::InsertStridedSliceOp::create(
          b, sub_result, compute_result,
          /*offsets=*/llvm::ArrayRef<int64_t>{i * k},
          /*strides=*/llvm::ArrayRef<int64_t>{1});
    }

    return compute_result;
  }

  // Fallback to scalar.
  auto intrinsic_decl =
      GetDeclaration<Intrinsic>(b, module_op, target_types.scalar_types);

  SmallVector<Value> compute_inputs;
  compute_inputs.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    compute_inputs.push_back(
        MaybeUpcastToF32(b, operand, target_types.needs_upcast));
  }

  if (!vec_type) {
    Value scalar_result =
        mf::CallOp::create(b, intrinsic_decl, compute_inputs).getResult(0);
    return target_types.needs_upcast
               ? EmitFloatCast(scalar_result, op.getType(), b)
               : scalar_result;
  }

  llvm::SmallVector<Value> scalar_results;
  scalar_results.reserve(vec_type.getNumElements());
  for (int64_t idx = 0; idx != vec_type.getNumElements(); ++idx) {
    SmallVector<Value> scalar_inputs;
    scalar_inputs.reserve(compute_inputs.size());
    for (Value compute_input : compute_inputs) {
      if (mlir::isa<mlir::VectorType>(compute_input.getType())) {
        scalar_inputs.push_back(mv::ExtractOp::create(b, compute_input, idx));
      } else {
        scalar_inputs.push_back(compute_input);
      }
    }
    Value scalar_result =
        mf::CallOp::create(b, intrinsic_decl, scalar_inputs).getResult(0);
    scalar_results.push_back(scalar_result);
  }
  mlir::Type compute_type =
      target_types.needs_upcast ? vec_type.clone(b.getF32Type()) : op.getType();
  Value compute_result =
      mv::FromElementsOp::create(b, compute_type, scalar_results);

  return target_types.needs_upcast
             ? EmitFloatCast(compute_result, op.getType(), b)
             : compute_result;
}

template <typename Intrinsic, typename Op>
class LowerIntrinsicPattern : public mlir::OpRewritePattern<Op> {
 public:
  LowerIntrinsicPattern(mlir::MLIRContext* context,
                        absl::string_view cpu_features)
      : mlir::OpRewritePattern<Op>(context), cpu_features_(cpu_features) {}

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    auto vec_type = mlir::dyn_cast<mlir::VectorType>(op.getType());
    if (vec_type && vec_type.getRank() != 1) {
      // These will later be converted to loops of 1D vectors but will then
      // miss the XLA intrinsic lowering.
      op->emitWarning() << "Missed XLA intrinsic lowering as vector rank != 1.";
      return rewriter.notifyMatchFailure(op, "Vector rank is not 1.");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    TargetTypes target_types = GetTargetTypes(op);

    bool vector_supported =
        Intrinsic::IsSupported(cpu_features_, target_types.vector_types);
    std::optional<int64_t> subvector_size;
    if (vec_type && !vector_supported) {
      subvector_size = FindSupportedSubvectorSize<Intrinsic>(
          op, cpu_features_, vec_type.getNumElements());
    }
    bool scalar_supported =
        Intrinsic::IsSupported(cpu_features_, target_types.scalar_types);
    if (!vector_supported && !subvector_size.has_value() && !scalar_supported) {
      return rewriter.notifyMatchFailure(op, "unsupported type");
    }
    Value result = CallIntrinsicFunc<Intrinsic>(
        b, op, target_types, vec_type, vector_supported, subvector_size);
    rewriter.replaceOp(op, result);
    return mlir::success();
  }

 private:
  std::string cpu_features_;
};

// Once math.sin / math.cos are lowered to calls to `xla.sin.*` / `xla.cos.*`,
// LLVM no longer knows that sin is odd and cos is even, so it cannot apply the
// folds InstCombine does for `llvm.sin` / `llvm.cos` (sin(-x) -> -sin(x),
// cos(-x) -> cos(x)). Apply them here, before lowering. They are exact for the
// XLA implementations, which reduce |x| and then apply the sign of x for sin.
struct FoldSinOfNeg : public mlir::OpRewritePattern<mm::SinOp> {
  using OpRewritePattern::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(
      mm::SinOp op, mlir::PatternRewriter& rewriter) const override {
    auto neg = op.getOperand().getDefiningOp<ma::NegFOp>();
    if (!neg) {
      return rewriter.notifyMatchFailure(op, "operand is not negf");
    }
    Value sin = mm::SinOp::create(rewriter, op.getLoc(), neg.getOperand(),
                                  op.getFastmathAttr());
    rewriter.replaceOpWithNewOp<ma::NegFOp>(op, sin);
    return mlir::success();
  }
};

struct FoldCosOfNeg : public mlir::OpRewritePattern<mm::CosOp> {
  using OpRewritePattern::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(
      mm::CosOp op, mlir::PatternRewriter& rewriter) const override {
    auto neg = op.getOperand().getDefiningOp<ma::NegFOp>();
    if (!neg) {
      return rewriter.notifyMatchFailure(op, "operand is not negf");
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(0, neg.getOperand()); });
    return mlir::success();
  }
};

class LowerXlaIntrinsicLibPass
    : public impl::LowerXlaIntrinsicLibPassBase<LowerXlaIntrinsicLibPass> {
 public:
  using LowerXlaIntrinsicLibPassBase::LowerXlaIntrinsicLibPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::ModuleOp module_op = getOperation();
    mlir::RewritePatternSet patterns(context);
    absl::string_view cpu_features = cpu_features_.getValue();
    patterns.add<LowerIntrinsicPattern<ci::Exp, mm::ExpOp>,
                 LowerIntrinsicPattern<ci::Exp2, mm::Exp2Op>,
                 LowerIntrinsicPattern<ci::Expm1, mm::ExpM1Op>,
                 LowerIntrinsicPattern<ci::YnnLog, mm::LogOp>,
                 LowerIntrinsicPattern<ci::Log1p, mm::Log1pOp>,
                 LowerIntrinsicPattern<ci::YnnPow, mm::PowFOp>,
                 LowerIntrinsicPattern<ci::Rsqrt, mm::RsqrtOp>,
                 LowerIntrinsicPattern<ci::Tanh, mm::TanhOp>,
                 LowerIntrinsicPattern<ci::Atan, mm::AtanOp>,
                 LowerIntrinsicPattern<ci::Sin, mm::SinOp>,
                 LowerIntrinsicPattern<ci::Cos, mm::CosOp>,
                 LowerIntrinsicPattern<ci::FpTrunc, ma::TruncFOp>,
                 LowerIntrinsicPattern<ci::FpExt, ma::ExtFOp>,
                 LowerIntrinsicPattern<ci::Erf, mm::ErfOp>,
                 LowerIntrinsicPattern<ci::Sinh, mm::SinhOp>,
                 LowerIntrinsicPattern<ci::Cosh, mm::CoshOp>,
                 LowerIntrinsicPattern<ci::Asin, mm::AsinOp>,
                 LowerIntrinsicPattern<ci::Acos, mm::AcosOp>>(context,
                                                              cpu_features);
    patterns.add<FoldSinOfNeg, FoldCosOfNeg>(context, /*benefit=*/2);
    if (mlir::failed(
            mlir::applyPatternsGreedily(module_op, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace emitters
}  // namespace xla
