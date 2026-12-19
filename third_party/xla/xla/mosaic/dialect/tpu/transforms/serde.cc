/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/mosaic/dialect/tpu/transforms/serde.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#include "xla/mosaic/serde.h"

namespace mlir::tpu {

namespace {

constexpr StringRef kMangledDialect = "stable_mosaic.";
constexpr StringRef kVersionAttrName = "stable_mosaic.version";

using UpgradeRuleType = jaxlib::mosaic::UpgradeRuleType;
using DowngradeRuleType = jaxlib::mosaic::DowngradeRuleType;

Value create_constant_sublane_mask(Operation* op, ArrayRef<bool> sublane_mask) {
  OpBuilder builder(op);
  VectorType mask_ty =
      VectorType::get(sublane_mask.size(), builder.getI1Type());
  return arith::ConstantOp::create(
      builder, op->getLoc(), DenseElementsAttr::get(mask_ty, sublane_mask));
}

LogicalResult downgrade_sublane_mask(Operation* op, unsigned mask_idx) {
  Operation* def_op = op->getOperand(mask_idx).getDefiningOp();
  if (!def_op ||
      def_op->getName().getStringRef() !=
          (kMangledDialect + arith::ConstantOp::getOperationName()).str()) {
    return op->emitError(
        "Can only downgrade below version 23 when sublane_mask is a constant");
  }
  auto val_attr = def_op->getAttrOfType<DenseElementsAttr>("value");
  if (!val_attr || !val_attr.getElementType().isInteger(1)) {
    return op->emitError("Invalid constant sublane_mask attribute");
  }
  SmallVector<bool> bools(val_attr.getValues<bool>());
  op->setAttr("sublane_mask", DenseBoolArrayAttr::get(op->getContext(), bools));
  op->eraseOperand(mask_idx);
  if (def_op->use_empty()) {
    def_op->erase();
  }
  return success();
}

LogicalResult load_upgrade(Operation* op, int version, bool&) {
  if (version < 23) {
    DenseBoolArrayAttr sublane_mask_attr =
        op->getAttrOfType<DenseBoolArrayAttr>("sublane_mask");
    if (!sublane_mask_attr || sublane_mask_attr.empty()) {
      return op->emitError("Missing or invalid sublane_mask attribute");
    }
    Value mask =
        create_constant_sublane_mask(op, sublane_mask_attr.asArrayRef());
    op->removeAttr("sublane_mask");
    op->insertOperands(op->getNumOperands(), {mask});
  }
  return success();
}

LogicalResult load_downgrade(Operation* op, int version) {
  if (version < 23) {
    return downgrade_sublane_mask(op, op->getNumOperands() - 1);
  }
  return success();
}

bool has_valid_operand_segments(Operation* op, DenseI32ArrayAttr segment_attr,
                                size_t expected_size) {
  if (!segment_attr || segment_attr.size() != expected_size) {
    return false;
  }
  int64_t total = 0;
  for (int32_t size : segment_attr.asArrayRef()) {
    if (size < 0) {
      return false;
    }
    total += size;
  }
  return total == op->getNumOperands();
}

LogicalResult store_upgrade(Operation* op, int version, bool&) {
  if (version < 11) {
    op->setAttr("add", mlir::BoolAttr::get(op->getContext(), false));
  }
  if (version < 23) {
    DenseBoolArrayAttr sublane_mask_attr =
        op->getAttrOfType<DenseBoolArrayAttr>("sublane_mask");
    if (!sublane_mask_attr || sublane_mask_attr.empty()) {
      return op->emitError("Missing or invalid sublane_mask attribute");
    }
    DenseI32ArrayAttr segment_attr =
        op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (!has_valid_operand_segments(op, segment_attr, 4)) {
      return op->emitError("Missing or invalid operandSegmentSizes attribute");
    }
    ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    Value mask =
        create_constant_sublane_mask(op, sublane_mask_attr.asArrayRef());
    op->removeAttr("sublane_mask");
    unsigned mask_idx = sizes[0] + sizes[1] + sizes[2];
    op->insertOperands(mask_idx, {mask});
    op->setAttr(
        "operandSegmentSizes",
        DenseI32ArrayAttr::get(op->getContext(),
                               {sizes[0], sizes[1], sizes[2], 1, sizes[3]}));
  }
  return success();
}

LogicalResult store_downgrade(Operation* op, int version) {
  if (version < 23) {
    DenseI32ArrayAttr segment_attr =
        op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (!has_valid_operand_segments(op, segment_attr, 5)) {
      return op->emitError("Missing or invalid operandSegmentSizes attribute");
    }
    ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    if (sizes[3] != 1) {
      return op->emitError("Unexpected sublane_mask segment size in tpu.store");
    }
    if (failed(downgrade_sublane_mask(op, sizes[0] + sizes[1] + sizes[2]))) {
      return failure();
    }
    op->setAttr("operandSegmentSizes",
                DenseI32ArrayAttr::get(op->getContext(), {sizes[0], sizes[1],
                                                          sizes[2], sizes[4]}));
  }
  if (version < 11) {
    auto add_attr = op->getAttrOfType<BoolAttr>("add");
    if (!add_attr) {
      return op->emitError("Missing or invalid add attribute");
    }
    if (add_attr.getValue()) {
      return op->emitError(
          "Can only downgrade below version 11 when add is not set");
    }
    op->removeAttr("add");
  }
  return success();
}

LogicalResult dynamic_gather_upgrade(Operation* op, int version, bool&) {
  if (version < 5) {
    auto dimension_attr = op->getAttrOfType<IntegerAttr>("dimension");
    if (!dimension_attr || dimension_attr.getValue().getBitWidth() != 32) {
      return op->emitError("Missing or invalid dimension attribute");
    }
    const int32_t dimension = dimension_attr.getInt();
    op->removeAttr("dimension");
    op->setAttr("dimensions",
                DenseI32ArrayAttr::get(op->getContext(), {dimension}));
  }
  return success();
}

LogicalResult dynamic_gather_downgrade(Operation* op, int version) {
  if (version < 5) {
    auto dimensions_attr = op->getAttrOfType<DenseI32ArrayAttr>("dimensions");
    if (!dimensions_attr) {
      return op->emitError("Missing or invalid dimensions attribute");
    }
    const ArrayRef<int32_t> dimensions = dimensions_attr.asArrayRef();
    if (dimensions.size() != 1) {
      return op->emitError(
          "Can only downgrade below version 5 when a single dimension is "
          "specified.");
    }
    const int32_t dimension = dimensions.front();
    op->removeAttr("dimensions");
    op->setAttr("dimension",
                mlir::IntegerAttr::get(
                    mlir::IntegerType::get(op->getContext(), 32), dimension));
  }
  return success();
}

LogicalResult upgrade_reduction_kind(Operation* op, ReductionKind int_max_kind,
                                     ReductionKind int_min_kind) {
  if (op->getNumOperands() == 0) {
    return op->emitError("Missing input operand");
  }
  const auto input_type = dyn_cast<VectorType>(op->getOperand(0).getType());
  if (!input_type) {
    return op->emitError("Invalid input type");
  }
  const Type elem_type = input_type.getElementType();
  auto kind_attr = op->getAttrOfType<ReductionKindAttr>("kind");
  if (!kind_attr) {
    return op->emitError("Missing or invalid kind attribute");
  }
  std::optional<ReductionKind> new_kind;
  switch (kind_attr.getValue()) {
    case ReductionKind::kMax_DEPRECATED:
      if (isa<FloatType>(elem_type)) {
        new_kind = ReductionKind::kMaxF;
      } else if (isa<IntegerType>(elem_type)) {
        new_kind = int_max_kind;
      } else {
        return op->emitError("Unsupported element type for max reduction");
      }
      break;
    case ReductionKind::kMin_DEPRECATED:
      if (isa<FloatType>(elem_type)) {
        new_kind = ReductionKind::kMinF;
      } else if (isa<IntegerType>(elem_type)) {
        new_kind = int_min_kind;
      } else {
        return op->emitError("Unsupported element type for min reduction");
      }
      break;
    default:
      break;
  }
  if (new_kind.has_value()) {
    op->setAttr("kind", ReductionKindAttr::get(op->getContext(), *new_kind));
  }
  return success();
}

LogicalResult downgrade_reduction_kind(Operation* op,
                                       ReductionKind int_max_kind,
                                       ReductionKind int_min_kind) {
  auto kind_attr = op->getAttrOfType<ReductionKindAttr>("kind");
  if (!kind_attr) {
    return op->emitError("Missing or invalid kind attribute");
  }
  const ReductionKind kind = kind_attr.getValue();
  std::optional<ReductionKind> new_kind;
  if (kind == ReductionKind::kMaxF || kind == int_max_kind) {
    new_kind = ReductionKind::kMax_DEPRECATED;
  } else if (kind == ReductionKind::kMinF || kind == int_min_kind) {
    new_kind = ReductionKind::kMin_DEPRECATED;
  } else if (kind == ReductionKind::kMaxSI || kind == ReductionKind::kMinSI ||
             kind == ReductionKind::kMaxUI || kind == ReductionKind::kMinUI) {
    return op->emitOpError("Cannot downgrade reduction kind ")
           << stringifyReductionKind(kind) << " below version 18";
  }
  if (new_kind.has_value()) {
    op->setAttr("kind", ReductionKindAttr::get(op->getContext(), *new_kind));
  }
  return success();
}

LogicalResult scan_upgrade(Operation* op, int version, bool&) {
  if (version < 17) {
    if (op->getNumOperands() == 0) {
      return op->emitError("Missing input operand for scan operation");
    }
    const auto input_type = dyn_cast<VectorType>(op->getOperand(0).getType());
    if (!input_type) {
      return op->emitError("Invalid input type for scan operation");
    }
    const Attribute dimension_attr = IntegerAttr::get(
        IntegerType::get(op->getContext(), 64), input_type.getRank() - 1);
    op->setAttr("dimension", dimension_attr);
  }
  if (version < 18) {
    if (failed(upgrade_reduction_kind(op, ReductionKind::kMaxUI,
                                      ReductionKind::kMinUI))) {
      return failure();
    }
  }
  return success();
}

LogicalResult scan_downgrade(Operation* op, int version) {
  if (version < 18) {
    if (failed(downgrade_reduction_kind(op, ReductionKind::kMaxUI,
                                        ReductionKind::kMinUI))) {
      return failure();
    }
  }
  if (version < 17) {
    if (op->getNumOperands() == 0) {
      return op->emitError("Missing input operand for scan operation");
    }
    const auto input_type = dyn_cast<VectorType>(op->getOperand(0).getType());
    if (!input_type) {
      return op->emitError("Invalid input type for scan operation");
    }
    auto dimension_attr = op->getAttrOfType<IntegerAttr>("dimension");
    if (!dimension_attr) {
      return op->emitError("Missing or invalid dimensions attribute");
    }
    const int64_t dimension = dimension_attr.getInt();
    if (dimension != input_type.getRank() - 1) {
      return op->emitError(
          "Can only downgrade below version 16 when dimension is the last "
          "dimension");
    }
    op->removeAttr("dimension");
  }
  return success();
}

LogicalResult reduce_upgrade(Operation* op, int version, bool&) {
  if (version < 18) {
    return upgrade_reduction_kind(op, ReductionKind::kMaxSI,
                                  ReductionKind::kMinSI);
  }
  return success();
}

LogicalResult reduce_downgrade(Operation* op, int version) {
  if (version < 18) {
    return downgrade_reduction_kind(op, ReductionKind::kMaxSI,
                                    ReductionKind::kMinSI);
  }
  return success();
}

// Changes the type of the result of `op` to `new_type` and routes its uses
// through a reshape back to the original type. RunSerde does not visit ops that
// rules insert, and it runs upgrade rules only when deserializing and downgrade
// rules only when serializing. So the reshape gets its final name here: plain
// after an upgrade, mangled after a downgrade.
void retype_result_through_reshape(Operation* op, VectorType new_type,
                                   bool mangle_reshape) {
  Value result = op->getResult(0);
  OpBuilder builder(op->getContext());
  builder.setInsertionPointAfter(op);
  OperationState state(op->getLoc(),
                       ((mangle_reshape ? kMangledDialect : StringRef()) +
                        ReshapeOp::getOperationName())
                           .str());
  state.addTypes(result.getType());
  state.addOperands(result);
  Operation* reshape = builder.create(state);
  result.setType(new_type);
  result.replaceAllUsesExcept(reshape->getResult(0), reshape);
}

// Before version 20, tpu.reduce_index dropped the reduced dimension instead of
// keeping it with size 1.
LogicalResult reduce_index_upgrade(Operation* op, int version, bool&) {
  if (version < 20) {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
      return op->emitError(
          "Unexpected operand/result count in tpu.reduce_index");
    }
    const auto input_type = dyn_cast<VectorType>(op->getOperand(0).getType());
    const auto result_type = dyn_cast<VectorType>(op->getResult(0).getType());
    if (input_type == nullptr || result_type == nullptr) {
      return op->emitError("Invalid operand/result type in tpu.reduce_index");
    }
    auto axis_attr = op->getAttrOfType<IntegerAttr>("axis");
    if (axis_attr == nullptr) {
      return op->emitError("Missing or invalid axis attribute");
    }
    const int64_t axis = axis_attr.getInt();
    if (axis < 0 || axis >= input_type.getRank()) {
      return op->emitError("Invalid axis in tpu.reduce_index");
    }
    SmallVector<int64_t> shape(input_type.getShape());
    shape[axis] = 1;
    retype_result_through_reshape(
        op, VectorType::get(shape, result_type.getElementType()),
        /*mangle_reshape=*/false);
  }
  return success();
}

LogicalResult reduce_index_downgrade(Operation* op, int version) {
  if (version < 20) {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
      return op->emitError(
          "Unexpected operand/result count in tpu.reduce_index");
    }
    const auto input_type = dyn_cast<VectorType>(op->getOperand(0).getType());
    const auto result_type = dyn_cast<VectorType>(op->getResult(0).getType());
    if (input_type == nullptr || result_type == nullptr) {
      return op->emitError("Invalid operand/result type in tpu.reduce_index");
    }
    auto axis_attr = op->getAttrOfType<IntegerAttr>("axis");
    if (axis_attr == nullptr) {
      return op->emitError("Missing or invalid axis attribute");
    }
    const int64_t axis = axis_attr.getInt();
    if (axis < 0 || axis >= input_type.getRank()) {
      return op->emitError("Invalid axis in tpu.reduce_index");
    }
    SmallVector<int64_t> shape(input_type.getShape());
    shape.erase(shape.begin() + axis);
    retype_result_through_reshape(
        op, VectorType::get(shape, result_type.getElementType()),
        /*mangle_reshape=*/true);
  }
  return success();
}

// Upgrades an operation from a version without subcore_id (v13) to HEAD (v14+)
// by delinearizing a single core_id into separate core_id and subcore_id.
// This runs during deserialization (`serialize = false`), where operations have
// already been demangled from `stable_mosaic.<op>` back to regular MLIR ops.
// Therefore, we emit standard unmangled constant and arithmetic operations.
LogicalResult delinearize_subcore(Operation* op, int core_id_seg,
                                  int subcore_id_seg) {
  CoreType core_type = GetCoreTypeOfParentOp(*op);
  if (core_type != CoreType::kScVectorSubcore) {
    return success();
  }
  auto segment_attr =
      op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
  if (!segment_attr) {
    return op->emitError("Missing operandSegmentSizes attribute");
  }
  SmallVector<int32_t> sizes(segment_attr.asArrayRef());
  if (sizes.size() <= core_id_seg || sizes.size() <= subcore_id_seg) {
    return op->emitError("Unexpected size of operandSegmentSizes");
  }
  if (sizes[core_id_seg] == 0) {
    return success();
  }
  int core_id_op_idx = 0;
  for (int i = 0; i < core_id_seg; ++i) {
    core_id_op_idx += sizes[i];
  }
  int subcore_id_op_idx = 0;
  for (int i = 0; i < subcore_id_seg; ++i) {
    subcore_id_op_idx += sizes[i];
  }
  Value core_id_val = op->getOperand(core_id_op_idx);

  // For version < 14, the only supported TPUs with SC vector subcores
  // have 16 subcores per core.
  const int64_t num_subcores = 16;

  OpBuilder builder(op);
  auto loc = op->getLoc();

  auto create_constant_op = [&](Location loc, int64_t val) -> Value {
    TypedAttr val_attr = builder.getI32IntegerAttr(val);
    return builder.create<arith::ConstantOp>(loc, val_attr);
  };

  Value c16 = create_constant_op(loc, num_subcores);
  Value new_core_id = builder.create<arith::DivUIOp>(loc, core_id_val, c16);
  Value new_subcore_id = builder.create<arith::RemUIOp>(loc, core_id_val, c16);

  op->setOperand(core_id_op_idx, new_core_id);
  op->insertOperands(subcore_id_op_idx, {new_subcore_id});
  sizes[subcore_id_seg] = 1;
  op->setAttr("operandSegmentSizes",
              DenseI32ArrayAttr::get(op->getContext(), sizes));
  return success();
}

// Downgrades an operation from HEAD (v14+) to a version without subcore_id
// (v13) by combining separate core_id and subcore_id into a single linearized
// core_id. This runs during serialization (`serialize = true`), where every
// operation in the module must be mangled with `stable_mosaic.`. Because MLIR's
// post-order walk has already advanced past the insertion point of new
// constants before downgrade rules execute, `RunSerde` will not visit or
// auto-mangle them. We therefore explicitly create pre-mangled
// `stable_mosaic.arith.*` operations.
LogicalResult linearize_subcore(Operation* op, int core_id_seg,
                                int subcore_id_seg) {
  CoreType core_type = GetCoreTypeOfParentOp(*op);
  if (core_type != CoreType::kScVectorSubcore) {
    return op->emitError(
        "subcore_id linearization requested for non-SC vector subcore type");
  }
  auto segment_attr =
      op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
  if (!segment_attr) {
    return op->emitError("Missing operandSegmentSizes attribute");
  }
  SmallVector<int32_t> sizes(segment_attr.asArrayRef());
  if (sizes.size() <= core_id_seg || sizes.size() <= subcore_id_seg) {
    return op->emitError("Unexpected size of operandSegmentSizes");
  }
  // This function should only be called if subcore_id is specified, in which
  // case core_id must be specified too.
  if (sizes[core_id_seg] == 0 || sizes[subcore_id_seg] == 0) {
    return op->emitError(
        "Expected both core_id and subcore_id to be present for linearization");
  }
  int core_id_op_idx = 0;
  for (int i = 0; i < core_id_seg; ++i) {
    core_id_op_idx += sizes[i];
  }
  int subcore_id_op_idx = 0;
  for (int i = 0; i < subcore_id_seg; ++i) {
    subcore_id_op_idx += sizes[i];
  }
  Value core_id_val = op->getOperand(core_id_op_idx);
  Value subcore_id_val = op->getOperand(subcore_id_op_idx);

  OpBuilder builder(op);
  auto loc = op->getLoc();
  const int64_t num_subcores = 16;

  auto create_constant_op = [&](Location loc, int64_t val) -> Value {
    TypedAttr val_attr = builder.getI32IntegerAttr(val);
    OperationState state(loc, "stable_mosaic.arith.constant");
    state.addTypes(builder.getI32Type());
    state.addAttribute("value", val_attr);
    Operation* const_op = builder.create(state);
    return const_op->getResult(0);
  };

  Value c16 = create_constant_op(loc, num_subcores);
  OperationState mul_state(loc, "stable_mosaic.arith.muli");
  mul_state.addTypes(builder.getI32Type());
  mul_state.addOperands({core_id_val, c16});
  Operation* mul_op = builder.create(mul_state);
  OperationState add_state(loc, "stable_mosaic.arith.addi");
  add_state.addTypes(builder.getI32Type());
  add_state.addOperands({mul_op->getResult(0), subcore_id_val});
  Operation* add_op = builder.create(add_state);
  Value new_core_id = add_op->getResult(0);

  op->setOperand(core_id_op_idx, new_core_id);
  op->eraseOperand(subcore_id_op_idx);
  // The caller will update operandSegmentSizes to sizes.drop_back().
  return success();
}

LogicalResult enqueue_dma_upgrade(Operation* op, int version, bool&) {
  // Added AttrSizedOperandSegments and core_id in version 2.
  if (version < 2) {
    if (op->getNumOperands() == 3) {  // Local DMA.
      op->setAttr(
          OpTrait::AttrSizedOperandSegments<
              EnqueueDMAOp>::getOperandSegmentSizeAttr(),
          mlir::DenseI32ArrayAttr::get(op->getContext(), {1, 0, 1, 1, 0, 0}));
    } else if (op->getNumOperands() == 5) {  // Remote DMA.
      op->setAttr(
          OpTrait::AttrSizedOperandSegments<
              EnqueueDMAOp>::getOperandSegmentSizeAttr(),
          mlir::DenseI32ArrayAttr::get(op->getContext(), {1, 1, 1, 1, 1, 0}));
    } else {
      return op->emitError("Unexpected operand count in tpu.enqueue_dma: ")
             << op->getNumOperands();
    }
  }
  if (version < 4) {
    op->setAttr("priority",
                mlir::IntegerAttr::get(
                    mlir::IntegerType::get(op->getContext(), 32), 0));
  }
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    SmallVector<int32_t> new_sizes(segment_attr.asArrayRef());
    if (new_sizes.size() != 6) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for enqueue_dma");
    }
    new_sizes.push_back(0);
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), new_sizes));
    return delinearize_subcore(op, 5, 6);
  }
  return success();
}

LogicalResult enqueue_dma_downgrade(Operation* op, int version) {
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    const ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    if (sizes.size() != 7) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for enqueue_dma");
    }
    if (sizes[6] != 0) {
      LogicalResult linearize = linearize_subcore(op, 5, 6);
      if (linearize.failed()) {
        return linearize;
      }
    }
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), sizes.drop_back()));
  }
  if (version < 12) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    const ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    if (sizes.size() != 6) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for enqueue_dma");
    }
    if (sizes[3] == 0) {
      return op->emitError(
          "Cannot downgrade enqueue_dma without target_semaphore to version "
          "< 12");
    }
  }
  if (version < 8) {
    auto ordering_attr = op->getAttrOfType<BoolAttr>("strict_ordering");
    if (ordering_attr != nullptr) {
      if (ordering_attr.getValue()) {
        return op->emitError(
            "Can only downgrade below version 8 when strict ordering is not "
            "set to True");
      }
      op->removeAttr("strict_ordering");
    }
  }
  if (version < 4) {
    op->removeAttr("priority");
  }
  if (version < 2) {
    return op->emitError("Downgrade to version ") << version << " unsupported";
  }
  return success();
}

LogicalResult iota_upgrade(Operation* op, int version, bool&) {
  if (version < 6) {
    auto dimension_attr = op->getAttrOfType<IntegerAttr>("dimension");
    if (!dimension_attr || dimension_attr.getValue().getBitWidth() != 32) {
      return op->emitError("Missing or invalid dimension attribute");
    }
    const int32_t dimension = dimension_attr.getInt();
    op->removeAttr("dimension");
    op->setAttr("dimensions",
                DenseI32ArrayAttr::get(op->getContext(), {dimension}));
  }
  return success();
}

LogicalResult iota_downgrade(Operation* op, int version) {
  if (version < 6) {
    auto dimensions_attr = op->getAttrOfType<DenseI32ArrayAttr>("dimensions");
    if (!dimensions_attr) {
      return op->emitError("Missing or invalid dimensions attribute");
    }
    const ArrayRef<int32_t> dimensions = dimensions_attr.asArrayRef();
    if (dimensions.size() != 1) {
      return op->emitError(
          "Can only downgrade below version 5 when a single dimension is "
          "specified.");
    }
    const int32_t dimension = dimensions.front();
    op->removeAttr("dimensions");
    op->setAttr("dimension",
                mlir::IntegerAttr::get(
                    mlir::IntegerType::get(op->getContext(), 32), dimension));
  }
  return success();
}

LogicalResult wait_dma2_upgrade(Operation* op, int version, bool&) {
  if (version < 7) {
    if (op->getNumOperands() != 3) {
      return op->emitError("Unexpected operand count in tpu.wait_dma2: ")
             << op->getNumOperands();
    }
    op->setAttr(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr(),
        mlir::DenseI32ArrayAttr::get(op->getContext(), {1, 1, 1, 0, 0}));
  }
  return success();
}

LogicalResult wait_dma2_downgrade(Operation* op, int version) {
  if (version < 7) {
    auto operands = op->getAttrOfType<mlir::DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!operands || operands.size() != 5) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    if (operands[3] || operands[4]) {
      return op->emitError("Downgrade to version ")
             << version << " impossible: device_id and/or core_id is set";
    }
    op->removeAttr(OpTrait::AttrSizedOperandSegments<
                   EnqueueDMAOp>::getOperandSegmentSizeAttr());
  }
  if (version < 3) {
    return op->emitError("Downgrade to version ") << version << " unsupported";
  }
  return success();
}

LogicalResult wait_dma_upgrade(Operation* op, int version, bool&) {
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    SmallVector<int32_t> new_sizes(segment_attr.asArrayRef());
    if (new_sizes.size() != 6) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for wait_dma");
    }
    new_sizes.push_back(0);
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), new_sizes));
    return delinearize_subcore(op, 5, 6);
  }
  return success();
}

LogicalResult wait_dma_downgrade(Operation* op, int version) {
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    const ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    if (sizes.size() != 7) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for wait_dma");
    }
    if (sizes[6] != 0) {
      LogicalResult linearize = linearize_subcore(op, 5, 6);
      if (linearize.failed()) {
        return linearize;
      }
    }
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), sizes.drop_back()));
  }
  return success();
}

LogicalResult semaphore_signal_upgrade(Operation* op, int version, bool&) {
  // Added AttrSizedOperandSegments and core_id in version 2.
  if (version < 2) {
    if (op->getNumOperands() == 2) {  // Local signal.
      op->setAttr(OpTrait::AttrSizedOperandSegments<
                      EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                  mlir::DenseI32ArrayAttr::get(op->getContext(), {1, 1, 0, 0}));
    } else if (op->getNumOperands() == 3) {  // Remote signal.
      op->setAttr(OpTrait::AttrSizedOperandSegments<
                      EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                  mlir::DenseI32ArrayAttr::get(op->getContext(), {1, 1, 1, 0}));
    } else {
      return op->emitError("Unexpected operand count in tpu.semaphore_signal");
    }
  }
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    SmallVector<int32_t> new_sizes(segment_attr.asArrayRef());
    if (new_sizes.size() != 4) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for semaphore_signal.");
    }
    new_sizes.push_back(0);
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), new_sizes));
    return delinearize_subcore(op, 3, 4);
  }
  return success();
}

LogicalResult semaphore_signal_downgrade(Operation* op, int version) {
  if (version < 14) {
    auto segment_attr = op->getAttrOfType<DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!segment_attr) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    const ArrayRef<int32_t> sizes = segment_attr.asArrayRef();
    if (sizes.size() != 5) {
      return op->emitError(
          "Unexpected size of AttrSizedOperandSegments for semaphore_signal");
    }
    if (sizes[4] != 0) {
      LogicalResult linearize = linearize_subcore(op, 3, 4);
      if (linearize.failed()) {
        return linearize;
      }
    }
    op->setAttr(OpTrait::AttrSizedOperandSegments<
                    EnqueueDMAOp>::getOperandSegmentSizeAttr(),
                DenseI32ArrayAttr::get(op->getContext(), sizes.drop_back()));
  }
  if (version < 2) {
    auto operands = op->getAttrOfType<mlir::DenseI32ArrayAttr>(
        OpTrait::AttrSizedOperandSegments<
            EnqueueDMAOp>::getOperandSegmentSizeAttr());
    if (!operands || operands.size() != 4) {
      return op->emitError("Missing or invalid AttrSizedOperandSegments");
    }
    if (operands[3]) {
      return op->emitError("Downgrade to version ")
             << version << " impossible: core_id is set";
    }
    op->removeAttr(OpTrait::AttrSizedOperandSegments<
                   EnqueueDMAOp>::getOperandSegmentSizeAttr());
  }
  return success();
}

LogicalResult vector_multi_dim_reduce_upgrade(Operation* op, int version,
                                              bool&) {
  // Changed reductions_dims from ArrayAttr of IntegerAttrs to DenseI64ArrayAttr
  // in version 3.
  if (version < 3) {
    Attribute reduction_dims_attr = op->getAttr("reduction_dims");
    if (!reduction_dims_attr) {
      return op->emitError("Missing reduction_dims attribute");
    }
    ArrayAttr reduction_dims_array = dyn_cast<ArrayAttr>(reduction_dims_attr);
    if (!reduction_dims_array) {
      return op->emitOpError("reduction_dims attribute is not an ArrayAttr");
    }
    std::vector<int64_t> reduction_dims;
    reduction_dims.reserve(reduction_dims_array.size());
    for (Attribute reduction_dim : reduction_dims_array) {
      IntegerAttr reduction_dim_attr = dyn_cast<IntegerAttr>(reduction_dim);
      if (!reduction_dim_attr) {
        return op->emitOpError(
            "reduction_dims attribute contains a non-IntegerAttr");
      }
      reduction_dims.push_back(reduction_dim_attr.getInt());
    }
    op->setAttr("reduction_dims",
                DenseI64ArrayAttr::get(op->getContext(), reduction_dims));
  }
  return success();
}

LogicalResult vector_multi_dim_reduce_downgrade(Operation* op, int version) {
  if (version < 3) {
    return op->emitOpError("Downgrade to version ")
           << version << " unsupported";
  }
  return success();
}

LogicalResult arith_constant_upgrade(Operation* op, int version, bool&) {
  return success();
}

LogicalResult arith_constant_downgrade(Operation* op, int version) {
  // The encoding of the boolean dense elements attr changed in version 10.
  // Before, it used to be a bitpacked value, but a splat true was represented
  // by a single byte with all bits set to 1. After the change, a splat true is
  // represented by a byte with the LSB set to 1. The change happens to be
  // backwards-compatible, but not forwards-compatible, which is why we need to
  // have the downgrade rule only.
  if (version < 10) {
    auto value_attr = op->getAttrOfType<DenseElementsAttr>("value");
    // Only i1 dense elements attrs are affected.
    if (!value_attr || value_attr.getElementType() !=
                           mlir::IntegerType::get(op->getContext(), 1)) {
      return success();
    }
    if (!value_attr.isSplat()) {
      // Non-splat sublane masks are allowed since the tpu.load and tpu.store
      // downgrades later fold them into an attribute and erase the constant.
      if (!op->use_empty() && llvm::all_of(op->getUses(), [](OpOperand& use) {
            if (LoadOp load = dyn_cast<LoadOp>(use.getOwner())) {
              return &use == &load.getSublaneMaskMutable();
            }
            if (StoreOp store = dyn_cast<StoreOp>(use.getOwner())) {
              return &use == &store.getSublaneMaskMutable();
            }
            return false;
          })) {
        return success();
      }
      return op->emitOpError("Downgrade to version ")
             << version << " not implemented: value is not a splat";
    }
    char new_splat = value_attr.getSplatValue<bool>() ? 0xff : 0x00;
    op->setAttr("value", mlir::SplatElementsAttr::getFromRawBuffer(
                             value_attr.getType(), {new_splat}));
  }
  return success();
}
LogicalResult reinterpret_cast_upgrade(Operation* op, int version, bool&) {
  if (version < 15) {
    bool dynamic_offset = op->getNumOperands() > 1;
    op->setAttr("operandSegmentSizes",
                mlir::DenseI32ArrayAttr::get(op->getContext(),
                                             {1, dynamic_offset ? 1 : 0, 0}));
  }
  if (version < 16) {
    auto operand_segment_sizes =
        op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    llvm::SmallVector<int32_t> new_sizes(operand_segment_sizes.asArrayRef());
    new_sizes.push_back(0);
    op->setAttr("operandSegmentSizes",
                mlir::DenseI32ArrayAttr::get(op->getContext(), new_sizes));
  }
  return success();
}

LogicalResult reinterpret_cast_downgrade(Operation* op, int version) {
  if (version < 16) {
    auto operand_segment_sizes =
        op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (operand_segment_sizes[3] > 0) {
      return op->emitOpError(
          "Can only downgrade below version 16 when dynamic_strides is "
          "empty");
    }

    op->setAttr(
        "operandSegmentSizes",
        mlir::DenseI32ArrayAttr::get(
            op->getContext(), operand_segment_sizes.asArrayRef().drop_back()));
  }

  if (version < 15) {
    auto operand_segment_sizes =
        op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (operand_segment_sizes) {
      auto array_ref = operand_segment_sizes.asArrayRef();
      if (array_ref.size() >= 3 && array_ref[2] > 0) {
        return op->emitOpError(
            "Can only downgrade below version 15 when dynamic_sizes is empty");
      }
    }
    op->removeAttr("operandSegmentSizes");
  }

  if (version < 12) {
    if (op->getNumOperands() == 2) {
      return op->emitOpError(
          "Can only downgrade below version 12 when dynamic_offset is not set");
    }
  }
  return success();
}

#include "xla/mosaic/dialect/tpu/transforms/tpu_matmul_serde.inc"

LogicalResult matmul_upgrade(Operation* op, int version, bool&) {
  if (version < 13) {
    op->setAttr("transpose_lhs_hint",
                mlir::BoolAttr::get(op->getContext(), false));
  }
  return matmul_extensions_upgrade(op, version);
}

LogicalResult matmul_downgrade(Operation* op, int version) {
  if (failed(matmul_extensions_downgrade(op, version))) {
    return failure();
  }
  if (version < 13) {
    auto transpose_lhs_hint_attr =
        op->getAttrOfType<BoolAttr>("transpose_lhs_hint");
    if (!transpose_lhs_hint_attr) {
      return op->emitOpError("Missing transpose_lhs_hint attribute");
    }
    if (transpose_lhs_hint_attr.getValue()) {
      return op->emitOpError(
          "Can only downgrade below version 12 when transpose_lhs_hint is "
          "False ");
    }
    op->removeAttr("transpose_lhs_hint");
  }
  return success();
}

LogicalResult repeat_upgrade(Operation* op, int version, bool& erased) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
    return op->emitError("Unexpected operand/result count in tpu.repeat");
  }
  auto dimension_attr = op->getAttrOfType<IntegerAttr>("dimension");
  auto times_attr = op->getAttrOfType<IntegerAttr>("times");
  if (!dimension_attr || !times_attr) {
    return op->emitError("Missing dimension or times attribute in tpu.repeat");
  }
  Value source = op->getOperand(0);
  int32_t times = times_attr.getInt();
  if (times == 1) {
    op->replaceAllUsesWith(ValueRange{source});
  } else {
    OpBuilder builder(op);
    SmallVector<Value> operands(times, source);
    Value concat =
        ConcatenateOp::create(builder, op->getLoc(), op->getResult(0).getType(),
                              operands, dimension_attr.getInt());
    op->replaceAllUsesWith(ValueRange{concat});
  }
  op->erase();
  erased = true;
  return success();
}

LogicalResult alloca_union_downgrade(Operation* op, int version) {
  if (version < 22) {
    return op->emitOpError("Downgrade to version ")
           << version << " unsupported";
  }
  return success();
}

LogicalResult top_k_downgrade(Operation* op, int version) {
  if (version < 24) {
    return op->emitOpError("Downgrade to version ")
           << version << " unsupported";
  }
  return success();
}

const llvm::StringMap<UpgradeRuleType>& upgrade_rules() {
  static auto rules = new llvm::StringMap<UpgradeRuleType>{
      {EnqueueDMAOp::getOperationName(), enqueue_dma_upgrade},
      {WaitDMA2Op::getOperationName(), wait_dma2_upgrade},
      {WaitDMAOp::getOperationName(), wait_dma_upgrade},
      {DynamicGatherOp::getOperationName(), dynamic_gather_upgrade},
      {ScanOp::getOperationName(), scan_upgrade},
      {ReduceOp::getOperationName(), reduce_upgrade},
      {ReduceIndexOp::getOperationName(), reduce_index_upgrade},
      {IotaOp::getOperationName(), iota_upgrade},
      {SemaphoreSignalOp::getOperationName(), semaphore_signal_upgrade},
      {vector::MultiDimReductionOp::getOperationName(),
       vector_multi_dim_reduce_upgrade},
      {LoadOp::getOperationName(), load_upgrade},
      {StoreOp::getOperationName(), store_upgrade},
      {arith::ConstantOp::getOperationName(), arith_constant_upgrade},
      {ReinterpretCastOp::getOperationName(), reinterpret_cast_upgrade},
      {MatmulOp::getOperationName(), matmul_upgrade},
      {"tpu.repeat", repeat_upgrade},
  };
  return *rules;
}

const llvm::StringMap<DowngradeRuleType>& downgrade_rules() {
  static auto rules = new llvm::StringMap<DowngradeRuleType>{
      {AllocaUnionOp::getOperationName(), alloca_union_downgrade},
      {TopKOp::getOperationName(), top_k_downgrade},
      {EnqueueDMAOp::getOperationName(), enqueue_dma_downgrade},
      {WaitDMA2Op::getOperationName(), wait_dma2_downgrade},
      {WaitDMAOp::getOperationName(), wait_dma_downgrade},
      {DynamicGatherOp::getOperationName(), dynamic_gather_downgrade},
      {ScanOp::getOperationName(), scan_downgrade},
      {ReduceOp::getOperationName(), reduce_downgrade},
      {ReduceIndexOp::getOperationName(), reduce_index_downgrade},
      {IotaOp::getOperationName(), iota_downgrade},
      {SemaphoreSignalOp::getOperationName(), semaphore_signal_downgrade},
      {LoadOp::getOperationName(), load_downgrade},
      {StoreOp::getOperationName(), store_downgrade},
      {vector::MultiDimReductionOp::getOperationName(),
       vector_multi_dim_reduce_downgrade},
      {arith::ConstantOp::getOperationName(), arith_constant_downgrade},
      {ReinterpretCastOp::getOperationName(), reinterpret_cast_downgrade},
      {MatmulOp::getOperationName(), matmul_downgrade},
  };
  return *rules;
}

}  // namespace

void MosaicSerdePass::runOnOperation() {
  ModuleOp module = getOperation();
  if (!serialize.hasValue()) {
    module.emitError("serialize option must be specified");
    return signalPassFailure();
  }
  int serialize_version = -1;
  if (serialize) {
    serialize_version = target_version.hasValue() ? target_version : kVersion;
  }
  if (failed(jaxlib::mosaic::RunSerde(
          module, upgrade_rules(), downgrade_rules(), serialize,
          {.dialect_prefix = kMangledDialect,
           .highest_version = kVersion,
           .version_attr_name = kVersionAttrName,
           .serialize_version = serialize_version},
          /*keep_version_attr=*/keep_version_attr))) {
    signalPassFailure();
  }
}

}  // namespace mlir::tpu
