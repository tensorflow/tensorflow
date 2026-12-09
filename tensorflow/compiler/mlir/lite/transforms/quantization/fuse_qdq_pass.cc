/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

// This pass fuses Q and DQ ops and creates quantized kernels.

#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/Matchers.h"  // from @llvm-project
#include "mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/OperationSupport.h"  // from @llvm-project
#include "mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Pass/Pass.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/Support/TypeID.h"  // from @llvm-project
#include "mlir/Transforms/DialectConversion.h"  // from @llvm-project
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/quantization/common/quantization_lib/quantization_interface.h.inc"
#include "tensorflow/compiler/mlir/lite/quantization/common/quantization_lib/quantization_traits.h"
#include "tensorflow/compiler/mlir/lite/quantization/common/quantization_lib/quantization_utils.h"
#include "tensorflow/compiler/mlir/lite/transforms/lower_quant_annotations_helper.h"
#include "tensorflow/compiler/mlir/lite/transforms/quantization/quant_utils.h"
#include "tensorflow/compiler/mlir/lite/transforms/tfl_passes.h"  // IWYU pragma: keep

namespace mlir {
namespace TFL {
namespace {

#define GEN_PASS_DEF_FUSEQDQPASS
#include "tensorflow/compiler/mlir/lite/transforms/passes.h.inc"

//===----------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

// `tfl.custom` op codes allowed to fold constant `tfl.blockwise_dequantize`
// weight operands directly into `!tfl.blockwise_quant` `tfl.pseudo_qconst`
// inputs (eliminating a stray `DEQUANTIZE` op in front of the custom op).
constexpr std::array<llvm::StringLiteral, 1> kBlockwiseWeightFoldCustomOps = {
    "moe",
};

// Quantized `tfl.custom "moe"` (`weight_type` in {"int2", "int4", "int8"}) uses
// the >= 10-input ABI layout:
//   0: input, 1: topk_weights, 2: topk_indices,
//   3: gate_weight, 4: gate_scale,
//   5: ff1_weight, 6: ff1_scale,
//   7: linear_weight, 8: linear_scale,
//   9: per_expert_scale, [10: hidden_rot_q2, 11: hidden_rot_q1].
// Only the three expert weight tensors at indices {3, 5, 7} are folded.
constexpr unsigned kMoeQuantizedMinNumOperands = 10;
constexpr std::array<unsigned, 3> kMoeQuantizedWeightOperandIndices = {3, 5, 7};

// Parses `op.getCustomOption()` as a FlexBuffers map and returns the expected
// integer storage bit width for `"weight_type"` (`"int2"` -> 2, `"int4"` -> 4,
// `"int8"` -> 8). Returns `std::nullopt` for `"fp32"`, missing, malformed, or
// unsupported options.
std::optional<unsigned> GetMoeExpectedWeightBitWidth(TFL::CustomOp op) {
  llvm::StringRef custom_option = op.getCustomOption().getValue();
  if (custom_option.empty()) {
    return std::nullopt;
  }
  const auto* data = reinterpret_cast<const uint8_t*>(custom_option.data());
  if (!flexbuffers::VerifyBuffer(data, custom_option.size())) {
    return std::nullopt;
  }
  flexbuffers::Reference root =
      flexbuffers::GetRoot(data, custom_option.size());
  if (!root.IsMap()) {
    return std::nullopt;
  }
  flexbuffers::Reference weight_type_ref = root.AsMap()["weight_type"];
  if (!weight_type_ref.IsString()) {
    return std::nullopt;
  }
  flexbuffers::String weight_type_str = weight_type_ref.AsString();
  llvm::StringRef weight_type(weight_type_str.c_str(),
                              weight_type_str.length());
  if (weight_type == "int2") return 2;
  if (weight_type == "int4") return 4;
  if (weight_type == "int8") return 8;
  return std::nullopt;
}

enum QuantizationTrait { kFullQuantization, kDynamicRangeQuantization };

enum class OpQuantizationType { kSRQ, kDRQ, kWeightOnly, kUnsupported };

// Float activation types: f32, and f16 / bf16 in float16 graphs.
bool IsFloatActivationType(Type type) {
  return type.isF32() || type.isF16() || type.isBF16();
}

// Whether an unquantized float operand or result of type `type` can pass
// through an op of quantization type `op_quant_type` unchanged. f16 / bf16
// pass through SRQ and weight-only ops like f32, but not DRQ ops: the hybrid
// kernels only take float16 activations with blockwise filters, which are
// produced by casting to float32 around the op and folding the casts
// (`FoldFp16CastsIntoFullyConnectedPass`) instead.
bool IsPassThroughFloatType(Type type, OpQuantizationType op_quant_type) {
  if (op_quant_type == OpQuantizationType::kDRQ) return type.isF32();
  return IsFloatActivationType(type);
}

LogicalResult IsDrqTensor(mlir::Value value, mlir::Value& fq_input) {
  if (auto composite_op = llvm::dyn_cast_or_null<stablehlo::CompositeOp>(
          value.getDefiningOp())) {
    if (IsDrqFakeQuant(composite_op)) {
      fq_input = composite_op.getOperand(0);
      return success();
    }
  }
  if (auto custom_call_op = llvm::dyn_cast_or_null<stablehlo::CustomCallOp>(
          value.getDefiningOp())) {
    if (IsDrqFakeQuant(custom_call_op)) {
      int num_operands = custom_call_op.getNumOperands();
      fq_input = custom_call_op.getOperand(num_operands - 1);
      return success();
    }
  }
  return failure();
}

// Returns true if `op` fake quantizes to the full int8 range [-128, 127], the
// only range the hybrid kernels quantize their float inputs to at runtime.
template <typename OpType>
bool IsFullRangeInt8FakeQuant(OpType op) {
  // Blockwise annotations describe a per-block scheme lowered earlier.
  if (IsBlockwiseAnnotation(op)) return false;
  auto dtype = llvm::dyn_cast_or_null<StringAttr>(GetOpAttribute(op, "dtype"));
  if (dtype == nullptr || dtype.getValue() != "i8") return false;
  auto narrow_range =
      llvm::dyn_cast_or_null<BoolAttr>(GetOpAttribute(op, "narrow_range"));
  return narrow_range == nullptr || !narrow_range.getValue();
}

// Returns true if `value` is produced by a full range int8 fake quant.
bool IsFullRangeInt8DrqTensor(mlir::Value value) {
  mlir::Operation* def = value.getDefiningOp();
  if (auto composite_op = llvm::dyn_cast_or_null<stablehlo::CompositeOp>(def)) {
    return IsFullRangeInt8FakeQuant(composite_op);
  }
  if (auto custom_call_op =
          llvm::dyn_cast_or_null<stablehlo::CustomCallOp>(def)) {
    return IsFullRangeInt8FakeQuant(custom_call_op);
  }
  return false;
}

LogicalResult HasDQParent(mlir::Operation* consumer, unsigned operand_index,
                          mlir::Value value, mlir::Value& dq_input) {
  if (auto dq_op =
          llvm::dyn_cast_or_null<DequantizeOp>(value.getDefiningOp())) {
    mlir::Value input = dq_op.getOperand();
    if (mlir::isa<BlockwiseQuantType>(getElementTypeOrSelf(input.getType())) &&
        (operand_index != 1 || !IsInt8SrqBlockwiseWeightConsumer(consumer))) {
      return failure();
    }
    dq_input = input;
    return success();
  }
  return failure();
}

mlir::Value FoldBlockwiseWeightToQConst(TFL::BlockwiseDequantizeOp bw_deq,
                                        PatternRewriter& rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(bw_deq);
  auto output_type = mlir::cast<RankedTensorType>(bw_deq.getType());
  ElementsAttr values = GetConstantElements(bw_deq.getInput());
  auto storage_type = mlir::cast<IntegerType>(values.getElementType());
  ElementsAttr scales = GetConstantElements(bw_deq.getScales());
  ElementsAttr zero_points;
  if (!mlir::isa<NoneType>(bw_deq.getZeroPoints().getType())) {
    zero_points = GetConstantElements(bw_deq.getZeroPoints());
  }
  SmallVector<int64_t> block_shape;
  block_shape.reserve(bw_deq.getBlockShape().size());
  for (Attribute block_size : bw_deq.getBlockShape()) {
    block_shape.push_back(mlir::cast<IntegerAttr>(block_size).getInt());
  }
  auto blockwise_type =
      BlockwiseQuantType::get(storage_type, output_type.getElementType(),
                              block_shape, scales, zero_points);
  auto qtype =
      RankedTensorType::get(values.getShapedType().getShape(), blockwise_type);
  return TFL::QConstOp::create(rewriter, bw_deq.getLoc(), TypeAttr::get(qtype),
                               values)
      .getOutput();
}

bool IsQuantizableOp(mlir::Operation* op) {
  if (op->hasTrait<OpTrait::TFL::QuantizableResult>()) {
    return true;
  }

  auto custom_op = llvm::dyn_cast_or_null<TFL::CustomTfOp>(op);
  if (!custom_op) {
    return false;
  }

  auto quant_trait = custom_op->getAttrOfType<StringAttr>("_tfl_quant_trait");
  return quant_trait && quant_trait.getValue() == "fully_quantizable";
}

OpQuantizationType GetOpQuantizationType(mlir::Operation* op) {
  // The assumption here is that the op has at least one DQ operand since the
  // pattern's root is that.

  static const absl::NoDestructor<absl::flat_hash_set<std::string>>
      kDrqOpsWithNoDrqInput({"tfl.embedding_lookup"});

  // "return" is not going to be quantized
  if (op->hasTrait<OpTrait::IsTerminator>()) {
    return OpQuantizationType::kUnsupported;
  }

  // Indicates if an input which is not an FQ is seen.
  bool non_fq_float_input_seen = false;
  mlir::Value fq_input, dq_input;
  for (const auto& enumerated_operand : llvm::enumerate(op->getOperands())) {
    mlir::Value operand = enumerated_operand.value();
    unsigned operand_index = enumerated_operand.index();
    if (IsDrqTensor(operand, fq_input).succeeded()) {
      // As soon as a DRQ tensor is encountered, the op is DRQ.
      return OpQuantizationType::kDRQ;
    }

    if (HasDQParent(op, operand_index, operand, dq_input).succeeded()) {
      // Operands with QDQ can not specify the quantization type.
      continue;
    }

    if (CanFoldBlockwiseWeightOperand(op, operand_index, operand)) {
      // Constant blockwise-dequantized weights act like DQ operands when
      // determining whether the op is SRQ or weight-only.
      continue;
    }

    if (kDrqOpsWithNoDrqInput->contains(op->getName().getStringRef().str())) {
      return OpQuantizationType::kDRQ;
    }

    auto element_type = getElementTypeOrSelf(operand.getType());

    // Ignore non-float tensors when determining the quantization type.
    // Examples:
    //  - i32 operands are generally index tensors (e.g. in transpose
    // permutation)
    //  - bool operands can be the `condition` operand in a select_v2 op.
    // f16 and bf16 (float16 graphs) count like f32.
    if (IsFloatActivationType(element_type)) {
      non_fq_float_input_seen = true;
    }
  }
  if (non_fq_float_input_seen) {
    return OpQuantizationType::kWeightOnly;
  }

  for (auto result : op->getResults()) {
    // This check is required othwerwise ops would rematch even after their
    // uses are changed to the quantized version and before they're erased due
    // to being trivially dead.
    // If a result is not used, it doesn't affect the quantization type.
    if (result.use_empty()) {
      return OpQuantizationType::kUnsupported;
    }
    for (auto user : result.getUsers()) {
      if (!llvm::dyn_cast_or_null<QuantizeOp>(user)) {
        return OpQuantizationType::kUnsupported;
      }
    }
  }

  // SRQ kernels need to have quantizable results.
  // Note that this check is required since this can not be fully controlled by
  // user annotations due to the fact that propagation can get annotations
  // around an op that is not quantizable and this check ensures the op is not
  // incorrectly SRQ quantized.
  if (!IsQuantizableOp(op)) {
    return OpQuantizationType::kUnsupported;
  }

  return OpQuantizationType::kSRQ;
}

// Returns a list of operations that consume the result of the given
// DequantizeOp. Returns an empty list if the DequantizeOp has more than one
// result.
SmallVector<mlir::Operation*, 4> GetQuantizingOps(mlir::TFL::DequantizeOp op) {
  llvm::SmallVector<mlir::Operation*, 4> quantizing_ops;
  if (op->getNumResults() != 1) {
    return quantizing_ops;
  }
  auto users = op->getResult(0).getUsers();
  quantizing_ops.append(users.begin(), users.end());
  return quantizing_ops;
}

// Populates the inputs vector with the quantized inputs for the given
// quantizing_op. The inputs are determined based on the op_quant_type. Returns
// failure if an unsupported operand is encountered.
//
// Parameters:
//  quantizing_op: The operation whose inputs are being processed.
//  op_quant_type: The quantization type of the operation.
//  rewriter: The pattern rewriter.
//  inputs: The vector to populate with the quantized inputs.
//  updated: A boolean flag that is set to true if any input is updated.
LogicalResult GetQuantizedInputs(mlir::Operation* quantizing_op,
                                 OpQuantizationType op_quant_type,
                                 PatternRewriter& rewriter,
                                 SmallVector<mlir::Value, 4>& inputs,
                                 bool& updated) {
  inputs.reserve(quantizing_op->getNumOperands());
  for (const auto& enumerated_operand :
       llvm::enumerate(quantizing_op->getOperands())) {
    mlir::Value operand = enumerated_operand.value();
    unsigned operand_index = enumerated_operand.index();
    Type operand_type = operand.getType();

    if (mlir::Value dq_input;
        HasDQParent(quantizing_op, operand_index, operand, dq_input)
            .succeeded()) {
      if (op_quant_type == OpQuantizationType::kWeightOnly) {
        inputs.push_back(operand);
      } else {
        updated = true;
        inputs.push_back(dq_input);
      }
    } else if (CanFoldBlockwiseWeightOperand(quantizing_op, operand_index,
                                             operand)) {
      if (op_quant_type == OpQuantizationType::kSRQ) {
        updated = true;
        inputs.push_back(FoldBlockwiseWeightToQConst(
            operand.getDefiningOp<TFL::BlockwiseDequantizeOp>(), rewriter));
      } else {
        inputs.push_back(operand);
      }
    } else if (mlir::Value fq_input;
               IsDrqTensor(operand, fq_input).succeeded()) {
      updated = true;
      inputs.push_back(fq_input);
    } else if (auto ele_type = getElementTypeOrSelf(operand_type);
               IsPassThroughFloatType(ele_type, op_quant_type) ||
               ele_type.isInteger(32) || ele_type.isInteger(64) ||
               ele_type.isInteger(1) || mlir::isa<NoneType>(ele_type)) {
      // If it's float (non-weight-only and non-drq) or I32 or bool, just
      // directly add the input.
      inputs.push_back(operand);
    } else {
      return rewriter.notifyMatchFailure(
          quantizing_op,
          "has unsupported operand received during quantization");
    }
  }
  return success();
}

// Populates the output_types vector with the quantized output types for the
// given quantizing_op. The output types are determined based on the
// op_quant_type. Also populates the outputs_replaced map with the values to be
// replaced. Returns failure if an unsupported output type is encountered.
//
// Parameters:
//  quantizing_op: The operation whose output types are being determined.
//  op_quant_type: The quantization type of the operation.
//  rewriter: The pattern rewriter.
//  outputs_replaced: A map to populate with values to be replaced. The key is
//    the value to be replaced, and the value is a pair containing the result
//    index and the target QuantizeOp (if any).
//  output_types: The vector to populate with the quantized output types.
//  updated: A boolean flag that is set to true if any output type is updated.
LogicalResult GetQuantizedOutputTypes(
    mlir::Operation* quantizing_op, OpQuantizationType op_quant_type,
    PatternRewriter& rewriter,
    llvm::SmallDenseMap<mlir::Value, std::pair<int, mlir::Operation*>>&
        outputs_replaced,
    SmallVector<Type, 4>& output_types, bool& updated) {
  output_types.reserve(quantizing_op->getNumResults());
  for (const auto& enumerated_result :
       llvm::enumerate(quantizing_op->getResults())) {
    mlir::Value result = enumerated_result.value();
    Type result_type = result.getType();
    Type result_ele_type = getElementTypeOrSelf(result_type);

    if (op_quant_type == OpQuantizationType::kSRQ) {
      int num_observed_qs = 0;
      for (auto user : result.getUsers()) {
        auto user_q_op = llvm::dyn_cast_or_null<QuantizeOp>(user);
        if (!user_q_op) {
          quantizing_op->emitError(
              "SRQ quantized op result should only be used by QuantizeOps.");
          return failure();
        }
        updated = true;
        if (user_q_op->hasAttr("propagated")) {
          outputs_replaced.insert(
              {user_q_op.getInput(), {enumerated_result.index(), user_q_op}});
        } else {
          CHECK(num_observed_qs == 0)
              << "There must be only one observed scale for a tensor.";
          outputs_replaced.insert(
              {user_q_op.getOutput(), {enumerated_result.index(), nullptr}});
          output_types.push_back(user_q_op.getType());
          num_observed_qs++;
        }
      }
      if (num_observed_qs == 0) {
        CHECK(std::distance(result.use_begin(), result.use_end()) == 1)
            << "if there are no observed scales, there must be only one "
               "output annotation that is propagated from the input.";
        auto q_user =
            dyn_cast_or_null<QuantizeOp>(*result.user_begin()).getOutput();
        output_types.push_back(q_user.getType());
      }
    } else if (IsPassThroughFloatType(result_ele_type, op_quant_type) ||
               mlir::isa<NoneType>(result_type)) {
      outputs_replaced.insert({result, {enumerated_result.index(), nullptr}});
      output_types.push_back(result.getType());
    } else {
      return rewriter.notifyMatchFailure(
          quantizing_op,
          "is a fake quantized op with an output that is not float.");
    }
  }
  return success();
}

// Creates a new quantized operation based on the given quantizing_op.
// The new operation will have the given inputs and output_types.
mlir::Operation* CreateQuantizedOp(mlir::Operation* quantizing_op,
                                   const SmallVector<mlir::Value, 4>& inputs,
                                   const SmallVector<Type, 4>& output_types,
                                   PatternRewriter& rewriter) {
  rewriter.setInsertionPointAfter(quantizing_op);
  OperationState new_state(quantizing_op->getLoc(),
                           quantizing_op->getName().getStringRef(), inputs,
                           output_types, quantizing_op->getAttrs());
  for (int i = 0; i < quantizing_op->getNumRegions(); ++i) {
    new_state.addRegion();
  }
  mlir::Operation* quantized_op = rewriter.create(new_state);
  if (quantizing_op->getNumRegions() != 0) {
    for (const auto& indexed_regions :
         llvm::enumerate(quantizing_op->getRegions())) {
      Region& target_region = quantized_op->getRegion(indexed_regions.index());
      IRMapping mapping;
      indexed_regions.value().cloneInto(&target_region, mapping);
    }
  }
  return quantized_op;
}

// Replaces the uses of the old values in outputs_replaced with the
// corresponding results of the new quantized_op.
void ReplaceUses(
    const llvm::SmallDenseMap<mlir::Value, std::pair<int, mlir::Operation*>>&
        outputs_replaced,
    mlir::Operation* quantized_op, PatternRewriter& rewriter) {
  for (auto output : outputs_replaced) {
    mlir::Value replaced_value = output.getFirst();
    mlir::Operation* target_q_op = output.getSecond().second;
    int result_index = output.getSecond().first;
    if (target_q_op) {
      rewriter.replaceUsesWithIf(
          replaced_value, quantized_op->getResult(result_index),
          [&](OpOperand& use) { return use.getOwner() == target_q_op; });
    } else {
      rewriter.replaceAllUsesWith(replaced_value,
                                  quantized_op->getResult(result_index));
    }
  }
}

//===----------------------------------------------------------------------===//
// Rewrite Patterns
//===----------------------------------------------------------------------===//

class RemoveUnusedFQ : public OpRewritePattern<stablehlo::CompositeOp> {
  using OpRewritePattern<stablehlo::CompositeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::CompositeOp op,
                                PatternRewriter& rewriter) const final {
    if (IsDrqFakeQuant(op) && op->getUses().empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "is not a drq fake quant op with no uses.");
  }
};

class RemoveUnusedCustomCallFQ
    : public OpRewritePattern<stablehlo::CustomCallOp> {
  using OpRewritePattern<stablehlo::CustomCallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::CustomCallOp op,
                                PatternRewriter& rewriter) const final {
    if (IsDrqFakeQuant(op) && op->getUses().empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "is not a drq fake quant custom call with no uses.");
  }
};

// Pushes a drq fake quant op forward through a pad op.
// This is to allow DRQ FQ to be fused into the DRQ op.
// drq_fake_quant(input) -> pad -> output
// becomes
// input -> pad -> drq_fake_quant -> output
class PushForwardDrqFQ : public OpRewritePattern<stablehlo::CompositeOp> {
 public:
  using OpRewritePattern<stablehlo::CompositeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::CompositeOp drq_fq_op,
                                PatternRewriter& rewriter) const final {
    if (!IsDrqFakeQuant(drq_fq_op)) {
      return rewriter.notifyMatchFailure(drq_fq_op,
                                         "is not a drq fake quant op.");
    }

    if (!drq_fq_op.getResult(0).hasOneUse()) {
      return rewriter.notifyMatchFailure(
          drq_fq_op, "drq fake quant op does not have one use.");
    }
    auto pad_op =
        llvm::dyn_cast<TFL::PadOp>(*drq_fq_op.getResult(0).user_begin());
    if (!pad_op) {
      return rewriter.notifyMatchFailure(drq_fq_op,
                                         "user is not a tfl.pad op.");
    }

    // The input to the new pad op is the float input to the drq fake quant op.
    mlir::Value float_input =
        drq_fq_op.getOperand(drq_fq_op.getNumOperands() - 1);

    // Create a new pad op.
    auto new_pad_op =
        TFL::PadOp::create(rewriter, pad_op.getLoc(), pad_op.getType(),
                           float_input, pad_op.getPadding());

    Operation* new_drq_fq_op = rewriter.clone(*drq_fq_op.getOperation());
    new_drq_fq_op->setOperand(new_drq_fq_op->getNumOperands() - 1,
                              new_pad_op.getResult());

    rewriter.replaceOp(pad_op, new_drq_fq_op->getResult(0));
    return success();
  }
};

// Fixes keep_num_dims option of FC if output dims is different from input dims
// though keep_num_dims is true. It happens when FC's input has changed after
// quantization, e.g. by IsDrqTensor().
// Sets keep_num_dims to false if that's the case. Otherwise, it's not
// compatible with GPU. See CheckGpuDelegateCompatibility() in
// third_party/tensorflow/lite/tools/versioning/gpu_compatibility.cc.
// Note that if FC is followed by Reshape, the keep_num_dims will be set to true
// with a correct shape later by EnableFullyConnectedKeepNumDimsBeforeReshape()
// in optimize pass.
struct FixFullyConnectedKeepNumDims
    : public OpRewritePattern<TFL::FullyConnectedOp> {
  explicit FixFullyConnectedKeepNumDims(MLIRContext* context)
      : OpRewritePattern<TFL::FullyConnectedOp>(context, /*benefit=*/0) {}

  LogicalResult matchAndRewrite(TFL::FullyConnectedOp fc,
                                PatternRewriter& rewriter) const override {
    if (!fc.getKeepNumDims()) return failure();

    auto input_ty =
        mlir::dyn_cast_or_null<RankedTensorType>(fc.getInput().getType());
    auto fc_ty = mlir::dyn_cast_or_null<RankedTensorType>(fc.getType(0));
    if (!input_ty || !fc_ty) return failure();

    auto input_shape = input_ty.getShape();
    auto fc_shape = fc_ty.getShape();
    if (input_shape.size() == fc_shape.size()) {
      return failure();
    }

    rewriter.modifyOpInPlace(fc, [&]() { fc.setKeepNumDims(false); });
    return success();
  }
};

// Rewrites an int8 dynamic range quantized `tfl.fully_connected` whose filter
// is a constant `tfl.blockwise_dequantize` into a hybrid `tfl.fully_connected`
// that consumes the float input and the blockwise quantized filter directly:
//
//   drq_fake_quant(input) -> tfl.fully_connected(_, blockwise_dequantize(w))
//
// becomes
//
//   tfl.fully_connected(input, pseudo_qconst(w : !tfl.blockwise_quant<...>))
//
// The FULLY_CONNECTED kernel quantizes each input row to int8 at runtime. A
// dynamic range fake quant quantizes each row asymmetrically over the full int8
// range (the only scheme the producer emits; the annotation does not record
// it), so the rewritten op sets `asymmetric_quantize_inputs` to carry those
// semantics. The `FuseQDQ` pattern below cannot match these ops because none of
// their operands comes from a `tfl.dequantize`.
class FuseDrqBlockwiseFullyConnected
    : public OpRewritePattern<TFL::FullyConnectedOp> {
  using OpRewritePattern<TFL::FullyConnectedOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::FullyConnectedOp fc,
                                PatternRewriter& rewriter) const override {
    mlir::Value fq_input;
    if (IsDrqTensor(fc.getInput(), fq_input).failed()) {
      return rewriter.notifyMatchFailure(fc, "input is not a DRQ tensor.");
    }
    // The kernel quantizes the input rows to the full int8 range.
    if (!IsFullRangeInt8DrqTensor(fc.getInput())) {
      return rewriter.notifyMatchFailure(fc,
                                         "DRQ input is not full range int8.");
    }
    if (!IsDrqBlockwiseFilterConsumer(fc)) {
      return rewriter.notifyMatchFailure(
          fc,
          "is not supported as a dynamic range op with a blockwise filter.");
    }
    if (!getElementTypeOrSelf(fq_input.getType()).isF32()) {
      return rewriter.notifyMatchFailure(fc, "DRQ input is not float32.");
    }
    if (!IsConstantBlockwiseDequantizedFilter(fc, fc.getFilter())) {
      return rewriter.notifyMatchFailure(
          fc, "filter is not a constant tfl.blockwise_dequantize.");
    }
    mlir::Value filter = FoldBlockwiseWeightToQConst(
        fc.getFilter().getDefiningOp<TFL::BlockwiseDequantizeOp>(), rewriter);
    rewriter.modifyOpInPlace(fc, [&]() {
      fc.getInputMutable().assign(fq_input);
      fc.getFilterMutable().assign(filter);
      fc.setAsymmetricQuantizeInputsAttr(rewriter.getBoolAttr(true));
    });
    return success();
  }
};

// Folds a constant `tfl.blockwise_dequantize` table of a `tfl.embedding_lookup`
// into a `!tfl.blockwise_quant` constant, so that the EMBEDDING_LOOKUP kernel
// only dequantizes the looked up rows (as for a hybrid lookup of an affine
// quantized table) rather than the whole table being dequantized:
//
//   %table = tfl.blockwise_dequantize(%q, %scales, %zero_points)
//   %out = tfl.embedding_lookup(%ids, %table)
//
// becomes
//
//   %table = tfl.pseudo_qconst() {qtype = !tfl.blockwise_quant<...>}
//   %out = tfl.embedding_lookup(%ids, %table)
class FoldBlockwiseTableIntoEmbeddingLookup
    : public OpRewritePattern<TFL::EmbeddingLookupOp> {
  using OpRewritePattern<TFL::EmbeddingLookupOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::EmbeddingLookupOp op,
                                PatternRewriter& rewriter) const override {
    auto bw_deq = op.getValue().getDefiningOp<TFL::BlockwiseDequantizeOp>();
    if (!bw_deq || !IsFoldableBlockwiseDequantize(bw_deq)) {
      return rewriter.notifyMatchFailure(
          op, "table is not a foldable constant tfl.blockwise_dequantize");
    }
    if (!getElementTypeOrSelf(op.getType()).isF32()) {
      return rewriter.notifyMatchFailure(op, "expects an f32 output");
    }
    mlir::Value table = FoldBlockwiseWeightToQConst(bw_deq, rewriter);
    rewriter.modifyOpInPlace(op, [&]() { op.getValueMutable().assign(table); });
    return success();
  }
};

// Folds foldable constant `tfl.blockwise_dequantize` expert weight operands
// (indices {3, 5, 7} in the >= 10-input quantized `tfl.custom "moe"` ABI)
// atomically into `tfl.pseudo_qconst` (`!tfl.blockwise_quant<...>`) inputs when
// `custom_option["weight_type"]` declares a matching quantized weight type
// (`"int2"`, `"int4"`, or `"int8"`). This lets delegates consume `kTfLiteInt2`
// + `kTfLiteBlockwiseQuantizationV2` (e.g. centered int2 with a constant
// `FLOAT32 -0.5f` zero-point tensor) directly without leaving a `DEQUANTIZE`
// op in front of the custom op, aligning MoE `cint2` with linear `cint2`.
//
// Transformation:
//   Before:
//     %w_f = tfl.blockwise_dequantize(%w_raw, %scales, %zp) : tensor<...xf32>
//     %out = tfl.custom(%src, %top_w, %top_idx, %w_f, %s, ...)
//            {custom_code = "moe", custom_option = {"weight_type": "int2"}}
//   After:
//     %w_q = tfl.pseudo_qconst : tensor<...x!tfl.blockwise_quant<i2:f32, ...>>
//     %out = tfl.custom(%src, %top_w, %top_idx, %w_q, %s, ...)
//            {custom_code = "moe", custom_option = {"weight_type": "int2"}}
class FoldBlockwiseWeightsIntoCustomMoe
    : public OpRewritePattern<TFL::CustomOp> {
 public:
  using OpRewritePattern<TFL::CustomOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TFL::CustomOp op,
                                PatternRewriter& rewriter) const override {
    if (!llvm::is_contained(kBlockwiseWeightFoldCustomOps,
                            op.getCustomCode())) {
      return rewriter.notifyMatchFailure(
          op, "custom op not in kBlockwiseWeightFoldCustomOps");
    }
    if (op->getNumOperands() < kMoeQuantizedMinNumOperands) {
      return rewriter.notifyMatchFailure(
          op, "moe op has fewer operands than quantized ABI requires");
    }
    std::optional<unsigned> expected_bit_width =
        GetMoeExpectedWeightBitWidth(op);
    if (!expected_bit_width.has_value()) {
      return rewriter.notifyMatchFailure(
          op, "moe custom_option does not specify a quantized weight_type");
    }

    // Validate all three expert weight operands atomically before rewriting
    // anything so we never produce a partially-folded or mixed-type `moe` op.
    std::array<TFL::BlockwiseDequantizeOp,
               kMoeQuantizedWeightOperandIndices.size()>
        weight_deqs;
    for (auto [i, operand_idx] :
         llvm::enumerate(kMoeQuantizedWeightOperandIndices)) {
      auto bw_deq = op->getOperand(operand_idx)
                        .getDefiningOp<TFL::BlockwiseDequantizeOp>();
      if (!bw_deq || !IsFoldableBlockwiseDequantize(bw_deq)) {
        return rewriter.notifyMatchFailure(
            op,
            "moe expert weight operand is not a foldable "
            "tfl.blockwise_dequantize");
      }
      ElementsAttr values = GetConstantElements(bw_deq.getInput());
      auto storage_type = mlir::dyn_cast<IntegerType>(values.getElementType());
      if (!storage_type || storage_type.isUnsigned() ||
          storage_type.getWidth() != *expected_bit_width) {
        return rewriter.notifyMatchFailure(
            op, "moe expert weight storage type does not match weight_type");
      }
      weight_deqs[i] = bw_deq;
    }

    llvm::SmallDenseMap<Operation*, mlir::Value, 4> folded_weights;
    std::array<mlir::Value, kMoeQuantizedWeightOperandIndices.size()>
        folded_values;
    for (auto [i, bw_deq] : llvm::enumerate(weight_deqs)) {
      auto [it, inserted] =
          folded_weights.try_emplace(bw_deq.getOperation(), mlir::Value());
      if (inserted) {
        it->second = FoldBlockwiseWeightToQConst(bw_deq, rewriter);
      }
      folded_values[i] = it->second;
    }
    rewriter.modifyOpInPlace(op, [&]() {
      for (auto [i, operand_idx] :
           llvm::enumerate(kMoeQuantizedWeightOperandIndices)) {
        op->setOperand(operand_idx, folded_values[i]);
      }
    });
    return success();
  }
};

class FuseQDQ : public OpRewritePattern<mlir::TFL::DequantizeOp> {
  using OpRewritePattern<mlir::TFL::DequantizeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::TFL::DequantizeOp op,
                                PatternRewriter& rewriter) const override {
    SmallVector<mlir::Operation*, 4> quantizing_ops = GetQuantizingOps(op);
    if (quantizing_ops.empty() && op->getNumResults() == 1) {
      return failure();
    }

    bool updated = false;

    // Rewrite the floating-point ops to the quantized version, by fusing
    // preceding dequantize ops and succeding quantize ops.
    for (mlir::Operation* quantizing_op : quantizing_ops) {
      auto op_quant_type = GetOpQuantizationType(quantizing_op);

      if (op_quant_type == OpQuantizationType::kUnsupported) {
        return rewriter.notifyMatchFailure(quantizing_op,
                                           "has unsupported quantization type");
      }

      SmallVector<mlir::Value, 4> inputs;
      if (failed(GetQuantizedInputs(quantizing_op, op_quant_type, rewriter,
                                    inputs, updated))) {
        return failure();
      }

      llvm::SmallDenseMap<mlir::Value, std::pair<int, mlir::Operation*>>
          outputs_replaced;
      SmallVector<Type, 4> output_types;
      if (failed(GetQuantizedOutputTypes(quantizing_op, op_quant_type, rewriter,
                                         outputs_replaced, output_types,
                                         updated))) {
        return failure();
      }

      if (!updated) {
        return rewriter.notifyMatchFailure(
            op, "has no further opportunities to fuse Q's and DQ's.");
      }

      mlir::Operation* quantized_op =
          CreateQuantizedOp(quantizing_op, inputs, output_types, rewriter);

      ReplaceUses(outputs_replaced, quantized_op, rewriter);
    }
    return success();
  }
};

// We need control over when this happens and so this cannot happen as a folder.
// Some optimizations like fusing a mul following a conv/FC into rhs, change the
// scale of rhs. So, if we fold Q into rhs early, we'll need a requant later
// which is losing information twice.
class QuantizeConstPattern : public OpRewritePattern<QuantizeOp> {
 public:
  // Does not take ownership of context, which must not be null and must outlive
  // this pattern.
  explicit QuantizeConstPattern(MLIRContext* context)
      : OpRewritePattern<QuantizeOp>(context) {}
  LogicalResult matchAndRewrite(QuantizeOp op,
                                PatternRewriter& rewriter) const override {
    ElementsAttr attr;
    if (matchPattern(op.getInput(), m_Constant(&attr))) {
      auto qtype = op.getQtypeAttr();
      Attribute quantized_attr = mlir::TFL::Quantize(attr, qtype.getValue());
      if (quantized_attr) {
        auto qconst_op =
            QConstOp::create(rewriter, op.getLoc(), qtype, quantized_attr);
        if (auto volatile_attr = op->getAttr(mlir::TFL::kVolatileOpAttrName)) {
          qconst_op->setAttr(mlir::TFL::kVolatileOpAttrName, volatile_attr);
        }
        op.replaceAllUsesWith(qconst_op.getOutput());
        rewriter.eraseOp(op);
        return success();
      }
    }
    return failure();
  }
};

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

struct FuseQDQPass : public impl::FuseQDQPassBase<FuseQDQPass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseQDQPass)

  void runOnOperation() override;
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//
#include "tensorflow/compiler/mlir/lite/transforms/quantization/generated_strict_quantize.inc"

void FuseQDQPass::runOnOperation() {
  MLIRContext* ctx = &getContext();
  mlir::ModuleOp module = getOperation();

  RewritePatternSet patterns(ctx);
  patterns
      .add<FuseQDQ, FuseDrqBlockwiseFullyConnected, PushForwardDrqFQ,
           RemoveUnusedFQ, RemoveUnusedCustomCallFQ,
           FixFullyConnectedKeepNumDims, FoldBlockwiseTableIntoEmbeddingLookup,
           FoldBlockwiseWeightsIntoCustomMoe, QuantizeConstPattern,
           FuseDqQToRequant, FuseQQToRequant, RemoveNoOpQ>(ctx);

  // Configure the greedy pattern rewrite driver.
  GreedyRewriteConfig greedy_config;

  if (failed(
          applyPatternsGreedily(module, std::move(patterns), greedy_config))) {
    module.emitError("Failed to apply FuseQDQPass patterns.");
    signalPassFailure();
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// Pass Creation Function
//===----------------------------------------------------------------------===//

std::unique_ptr<OperationPass<mlir::ModuleOp>> CreateFuseQDQPass() {
  return std::make_unique<FuseQDQPass>();
}

}  // namespace TFL
}  // namespace mlir
