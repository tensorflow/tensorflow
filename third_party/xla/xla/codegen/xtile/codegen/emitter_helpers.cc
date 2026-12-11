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

#include "xla/codegen/xtile/codegen/emitter_helpers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/tiling/reshape_analysis.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/layout_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/mhlo/transforms/transformation_helpers.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {

using ::llvm::SmallVector;
using ::mlir::ArrayRef;
using ::mlir::MLIRContext;
using ::mlir::ShapedType;
using ::mlir::Type;
using ::mlir::Value;
using ::mlir::ValueRange;
using ::stream_executor::GpuComputeCapability;

namespace ma = ::mlir::arith;
namespace mh = ::mlir::mhlo;
namespace gpu = ::xla::gpu;
namespace mm = ::mlir::math;

namespace {
using TensorValue = mlir::TypedValue<mlir::RankedTensorType>;

bool ArePowersOfTwo(ArrayRef<int64_t> values) {
  return llvm::all_of(values, [](int64_t size) {
    return size > 0 && llvm::has_single_bit(static_cast<uint64_t>(size));
  });
}

// Emit a value as Index clamped to [lower, upper].
Value EmitClampedIndex(mlir::ImplicitLocOpBuilder& b, Value value,
                       int64_t lower, int64_t upper) {
  CHECK_LE(lower, upper) << "Index clamp requires lower <= upper, got ["
                         << lower << ", " << upper << "].";
  // `lower` and `upper` may not fit in the type of `value`, e.g. an s8 offset
  // into a dimension of size 300 has `upper` = 299. The constants are built in
  // the type of `value` and would be truncated silently, so in that case
  // extend `value` to 64 bits first. Note that we check signed `isIntN` even
  // for unsigned offsets because `arith.index_cast` sign-extends operands
  // narrower than `index`: if `upper` fits in `u8` (e.g. 192) but not signed
  // `i8`, keeping `i8` would sign-extend the clamped value to a negative index.
  Value clamped_index;
  auto int_type = mlir::dyn_cast<mlir::IntegerType>(value.getType());
  if (int_type && int_type.isUnsignedInteger()) {
    CHECK_GE(upper, 0)
        << "Unsigned index clamp requires non-negative upper bound.";
    lower = std::max<int64_t>(0, lower);
    value = UnsignedIntegerToSignlessInteger(b, value);
    if (int_type.getWidth() < 64 &&
        (!llvm::isIntN(int_type.getWidth(), lower) ||
         !llvm::isIntN(int_type.getWidth(), upper))) {
      value = ma::ExtUIOp::create(b, b.getI64Type(), value);
    }
    clamped_index = value;
    if (lower > 0) {
      clamped_index = ma::MaxUIOp::create(
          b, clamped_index, CreateConst(b, clamped_index.getType(), lower));
    }
    clamped_index = ma::MinUIOp::create(
        b, clamped_index, CreateConst(b, clamped_index.getType(), upper));
  } else {
    if (int_type && int_type.isSignless() && int_type.getWidth() < 64 &&
        (!llvm::isIntN(int_type.getWidth(), lower) ||
         !llvm::isIntN(int_type.getWidth(), upper))) {
      value = ma::ExtSIOp::create(b, b.getI64Type(), value);
    }
    clamped_index =
        ma::MaxSIOp::create(b, value, CreateConst(b, value.getType(), lower));
    clamped_index = ma::MinSIOp::create(b, clamped_index,
                                        CreateConst(b, value.getType(), upper));
  }
  auto index_cast = ma::IndexCastOp::create(b, b.getIndexType(), clamped_index);
  index_cast->setAttr("xla.range", b.getIndexArrayAttr({lower, upper}));
  return index_cast;
}

// Emit code corresponding to a fusion instruction somehow nested within the
// initial Triton fusion. This can happen when we carry around auxiliary
// computations, e.g. with reduces. Since we are emitting a single Triton
// fusion, we simply flatten the fusion inside the computation.
//
// TODO(b/331413981): get rid of this special handling once this is solved.
absl::StatusOr<TensorValue> EmitNestedFusion(
    mlir::ImplicitLocOpBuilder& b,
    const HloFusionInstruction& fusion_instruction,
    absl::flat_hash_map<const HloInstruction*, TensorValue>& values) {
  // TODO(b/331402498): revisit the order of scope once we completely
  // deprecate Triton fusion analysis.
  const HloComputation* fusion_computation =
      fusion_instruction.fused_instructions_computation();

  absl::flat_hash_map<const HloInstruction*, TensorValue> region_values;

  std::vector<const HloInstruction*> to_emit;
  for (const HloInstruction* instr :
       fusion_computation->MakeInstructionPostOrder()) {
    if (instr->opcode() == HloOpcode::kParameter) {
      int64_t parameter_number = instr->parameter_number();
      auto it = values.find(fusion_instruction.operand(parameter_number));
      TF_RET_CHECK(it != values.end());
      TF_RET_CHECK(region_values.insert({instr, it->second}).second);
    } else {
      to_emit.push_back(instr);
    }
  }

  TF_RET_CHECK(to_emit.back() == fusion_computation->root_instruction());

  return EmitScope(b, to_emit, region_values);
}

// Get a constant with all high bits of the same type as provided.
mlir::Value OnesLike(mlir::ImplicitLocOpBuilder& b, mlir::Type type) {
  mlir::Type element_type = mlir::getElementTypeOrSelf(type);
  CHECK(element_type.isInteger()) << "OnesLike only supports integer types.";

  mlir::Type const_type = GetSignlessType(type);

  int64_t width = element_type.getIntOrFloatBitWidth();
  mlir::APInt all_ones = mlir::APInt::getAllOnes(width);
  mlir::Value cst =
      mlir::createScalarOrSplatConstant(b, b.getLoc(), const_type, all_ones);
  if (element_type.isUnsignedInteger()) {
    cst = mlir::UnrealizedConversionCastOp::create(b, b.getLoc(), type, cst)
              .getResult(0);
  }
  return cst;
}

absl::StatusOr<Value> ReducePrecision(mlir::ImplicitLocOpBuilder& b,
                                      const HloInstruction& hlo, Value value) {
  // The lowering assumes an IEEE-like layout with a sign bit and a mantissa,
  // which F8E8M0FNU does not have.
  if (hlo.operand(0)->shape().element_type() == F8E8M0FNU) {
    return absl::UnimplementedError(
        "ReducePrecision is not supported for F8E8M0FNU.");
  }
  // Check if it's a no-op.
  auto elem_type =
      GetPrimitiveType(mlir::getElementTypeOrSelf(value.getType()));
  if (elem_type.ok() && primitive_util::IsFloatingPointType(*elem_type)) {
    if (hlo.exponent_bits() == primitive_util::ExponentWidth(*elem_type) &&
        hlo.mantissa_bits() + 1 ==
            primitive_util::SignificandWidth(*elem_type)) {
      return value;
    }
  }
  return mh::reducePrecision<mlir::tensor::BitcastOp>(
      b.getLoc(), value, hlo.exponent_bits(), hlo.mantissa_bits(), &b);
}

absl::StatusOr<int64_t> PackedElementsPerByte(PrimitiveType type) {
  if (!primitive_util::IsSubByteNonPredType(type)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Packed storage requires a sub-byte non-predicate type, got ",
        primitive_util::LowercasePrimitiveTypeName(type), "."));
  }

  const int64_t storage_bit_width = primitive_util::BitWidth(U8);
  const int64_t element_bit_width = primitive_util::BitWidth(type);
  if (storage_bit_width % element_bit_width != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Packed storage bit width ", storage_bit_width,
                     " must be divisible by element bit width ",
                     element_bit_width, " for primitive type ",
                     primitive_util::LowercasePrimitiveTypeName(type), "."));
  }
  return storage_bit_width / element_bit_width;
}

Value DivideBy(mlir::ImplicitLocOpBuilder& b, Value value,
               int64_t elements_per_byte) {
  return ma::DivSIOp::create(
      b, value, CreateConst(b, value.getType(), elements_per_byte));
}

Value MaybeBroadcastScalarToShape(mlir::ImplicitLocOpBuilder& b, Value input,
                                  Type target_type) {
  ArrayRef<int64_t> target_shape =
      mlir::cast<ShapedType>(target_type).getShape();
  if (!target_shape.empty() &&
      mlir::cast<ShapedType>(input.getType()).getShape().empty()) {
    return Splat(b, input, target_shape);
  }
  return input;
}

}  // namespace

SmallVector<int64_t> GetPaddedTileSizes(ArrayRef<int64_t> tile_sizes) {
  SmallVector<int64_t> result;
  result.reserve(tile_sizes.size());
  for (int64_t value : tile_sizes) {
    // If tile size is 0, treat it as 1 to avoid crash and empty tensors.
    result.push_back(value == 0 ? 1 : llvm::PowerOf2Ceil(value));
  }
  return result;
}

bool IsAdditiveScanCombiner(const HloComputation& combiner) {
  const HloInstruction* root = combiner.root_instruction();
  // LowerScan derives the carry from the output, so both tuple elements must
  // be the same instruction.
  if (combiner.num_parameters() != 2 || root->opcode() != HloOpcode::kTuple ||
      root->operand_count() != 2 || root->operand(0) != root->operand(1)) {
    return false;
  }
  const HloInstruction* output = root->operand(0);
  const HloInstruction* p0 = combiner.parameter_instruction(0);
  const HloInstruction* p1 = combiner.parameter_instruction(1);
  PrimitiveType type = output->shape().element_type();
  if (p0->shape().element_type() != type ||
      p1->shape().element_type() != type) {
    return false;
  }
  // FloatNormalization promotes low-precision additions by wrapping the
  // parameters and the add result in kConvert instructions.
  auto unwrap_convert = [](const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kConvert ? instr->operand(0) : instr;
  };
  const HloInstruction* add = unwrap_convert(output);
  if (add->opcode() != HloOpcode::kAdd) {
    return false;
  }
  const HloInstruction* lhs = unwrap_convert(add->operand(0));
  const HloInstruction* rhs = unwrap_convert(add->operand(1));
  return (lhs == p0 && rhs == p1) || (lhs == p1 && rhs == p0);
}

bool IsTritonDotScaledOperandType(PrimitiveType type) {
  return type == F4E2M1FN || type == F8E4M3FN || type == F8E5M2 || type == BF16;
}

bool IsPackedTritonDotScaledOperandType(PrimitiveType type) {
  return IsTritonDotScaledOperandType(type) &&
         primitive_util::IsSubByteNonPredType(type);
}

bool IsAllOnesScale(const HloInstruction& scale) {
  const HloInstruction* value = &scale;
  while (true) {
    switch (value->opcode()) {
      case HloOpcode::kBitcast:
      case HloOpcode::kBroadcast:
      case HloOpcode::kConvert:
      case HloOpcode::kCopy:
      case HloOpcode::kReshape:
        value = value->operand(0);
        break;
      case HloOpcode::kParameter: {
        const HloInstruction* fusion = value->parent()->FusionInstruction();
        if (fusion == nullptr ||
            value->parameter_number() >= fusion->operand_count()) {
          return false;
        }
        value = fusion->operand(value->parameter_number());
        break;
      }
      default:
        return value->opcode() == HloOpcode::kConstant &&
               value->literal().IsAll(1);
    }
  }
}

absl::StatusOr<SmallVector<int64_t>> GetStorageShape(
    ArrayRef<int64_t> logical_shape_dims, const Shape& logical_shape) {
  SmallVector<int64_t> storage_shape(logical_shape_dims.begin(),
                                     logical_shape_dims.end());
  if (!IsPackedTritonDotScaledOperandType(logical_shape.element_type()) ||
      storage_shape.empty()) {
    return storage_shape;
  }

  int64_t packed_dim = LayoutUtil::MinorToMajor(logical_shape).front();
  if (packed_dim < 0 ||
      packed_dim >= static_cast<int64_t>(storage_shape.size())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Packed storage dimension is out of bounds for shape ",
                     logical_shape.ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(int64_t elements_per_byte,
                   PackedElementsPerByte(logical_shape.element_type()));
  if (storage_shape[packed_dim] % elements_per_byte != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Packed storage dimension must be divisible by ",
                     elements_per_byte, ", got ", storage_shape[packed_dim],
                     " for shape ", logical_shape.ToString()));
  }
  storage_shape[packed_dim] /= elements_per_byte;
  return storage_shape;
}

absl::StatusOr<SmallVector<Value>> GetStorageOffsets(
    mlir::ImplicitLocOpBuilder& b, const Shape& logical_shape,
    ArrayRef<SymbolicExpr> logical_tile_offsets,
    SmallVector<Value> logical_offsets) {
  SmallVector<Value> storage_offsets = std::move(logical_offsets);
  if (!IsPackedTritonDotScaledOperandType(logical_shape.element_type()) ||
      LayoutUtil::MinorToMajor(logical_shape).empty()) {
    return storage_offsets;
  }
  int64_t packed_dim = LayoutUtil::MinorToMajor(logical_shape).front();
  if (packed_dim < 0 ||
      packed_dim >= static_cast<int64_t>(logical_tile_offsets.size())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Packed storage dimension is out of bounds for shape ",
                     logical_shape.ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(int64_t elements_per_byte,
                   PackedElementsPerByte(logical_shape.element_type()));
  // Packed storage is byte-addressed along the layout-minor dimension, so the
  // logical offset must be aligned before converting it to a byte offset.
  if (!logical_tile_offsets[packed_dim].IsMultipleOf(elements_per_byte)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Packed storage requires offset in dimension ", packed_dim,
                     " to be divisible by ", elements_per_byte, " for shape ",
                     logical_shape.ToString(), ", got ",
                     logical_tile_offsets[packed_dim].ToString()));
  }
  storage_offsets[packed_dim] =
      DivideBy(b, storage_offsets[packed_dim], elements_per_byte);
  return storage_offsets;
}

absl::StatusOr<SmallVector<int64_t>> GetStorageTileStrides(
    ArrayRef<int64_t> logical_tile_strides, const Shape& logical_shape) {
  if (IsPackedTritonDotScaledOperandType(logical_shape.element_type()) &&
      !LayoutUtil::MinorToMajor(logical_shape).empty()) {
    int64_t packed_dim = LayoutUtil::MinorToMajor(logical_shape).front();
    if (packed_dim < 0 ||
        packed_dim >= static_cast<int64_t>(logical_tile_strides.size())) {
      return absl::InvalidArgumentError(
          absl::StrCat("Packed storage dimension is out of bounds for shape ",
                       logical_shape.ToString()));
    }
    if (logical_tile_strides[packed_dim] != 1) {
      return absl::InvalidArgumentError(
          absl::StrCat("Packed storage requires unit stride in dimension ",
                       packed_dim, " for shape ", logical_shape.ToString()));
    }
  }
  return SmallVector<int64_t>(logical_tile_strides.begin(),
                              logical_tile_strides.end());
}

Value EmitClampedRTVar(mlir::ImplicitLocOpBuilder& b,
                       const TensorValue& tensor_value,
                       const Interval& bounds) {
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointAfterValue(tensor_value);
  Value scalar_value;
  auto ranked_type = tensor_value.getType();
  if (ranked_type.getRank() == 0) {
    // Rank-0 tensor (scalar): extract with no indices (existing behaviour).
    scalar_value = mlir::tensor::ExtractOp::create(b, tensor_value);
  } else {
    // Rank-N tensor (N >= 1): the tile has been narrowed to exactly one
    // element per dimension (e.g. group_sizes[g] with tile_G=1, or
    // group_sizes[b, g] with tile_B=1 and tile_G=1).
    // Extract element [0, 0, ..., 0].
    Value zero = CreateConst(b, b.getIndexType(), 0);
    llvm::SmallVector<mlir::Value> indices(ranked_type.getRank(), zero);
    scalar_value = mlir::tensor::ExtractOp::create(b, tensor_value, indices);
  }
  Value clamped_index =
      EmitClampedIndex(b, scalar_value, bounds.lower, bounds.upper);
  return Cast(b, clamped_index, b.getIndexType());
}

// Evaluates tiling parameters for the given affine expressions, e.g. offsets.
absl::StatusOr<SmallVector<Value>> EmitterContext::EvaluateTilingParameters(
    ArrayRef<SymbolicExpr> exprs,
    ArrayRef<std::pair<SymbolicExpr, Interval>> tile_constraints) {
  // We expect expressions to use:
  // - some parallel and sequential dimensions of tiling space d0, d1, ..
  // - some runtime variables s0, s1, .., represented as symbols.
  // To evaluate them we create first `offset_indexing_map`
  //   (pid, tid)[<sequential dims k_0, k_1, ...>, <runtime vars rt_0, rt_1>]
  //     -> (<tiling space dims>)[<runtime variables>]
  // Note that sequential dimensions are moved from dimensions to symbols.
  // Then plug in pid, sequential and runtime values.

  MLIRContext* mlir_context = tiled_computation_.GetMLIRContext();
  const gpu::TilingSpace& tiling_space = tiled_computation_.tiling_space();
  int64_t num_dimensions = tiling_space.num_dimensions();
  int64_t num_parallel_dimensions = tiling_space.num_parallel_dimensions();
  // Get all dimension and symbol IDs from all of the expressions and
  // constraints.
  SmallVector<SymbolicExpr> all_exprs(exprs.begin(), exprs.end());
  all_exprs.reserve(exprs.size() + tile_constraints.size());
  for (const auto& [constraint_expr, interval] : tile_constraints) {
    all_exprs.push_back(constraint_expr);
  }
  UsedParameters used_parameters = GetUsedParameters(all_exprs, num_dimensions);
  const llvm::SmallVector<int64_t>& dim_ids = used_parameters.dimension_ids;
  const llvm::SmallVector<int64_t>& symbol_ids = used_parameters.symbol_ids;

  SmallVector<Value> dim_values{Cast(b_, pid_, pid_.getType()),
                                Cast(b_, tid_, tid_.getType())};
  int64_t num_tiles_per_pid = schedule_.GetNumTilesPerPid();
  std::vector<IndexingMap::Variable> dim_variables{
      IndexingMap::Variable(0, schedule_.num_pids - 1, "pid"),
      IndexingMap::Variable(0, num_tiles_per_pid - 1, "tid")};
  SmallVector<std::pair<SymbolicExpr, Interval>> constraints;
  if (num_tiles_per_pid > 1) {
    SymbolicExpr pid_expr = CreateDimExpr(0, mlir_context);
    SymbolicExpr tid_expr = CreateDimExpr(1, mlir_context);
    SymbolicExpr global_tile_id_expr = pid_expr * num_tiles_per_pid + tid_expr;
    constraints.push_back(std::make_pair(global_tile_id_expr,
                                         Interval{0, schedule_.num_tiles - 1}));
  }

  int64_t symbol_count = 0;
  SmallVector<Value> symbol_values;
  symbol_values.reserve(dim_ids.size() + symbol_ids.size());
  std::vector<IndexingMap::Variable> symbol_variables;
  symbol_variables.reserve(dim_ids.size() + symbol_ids.size());

  // While the default replacement is not strictly necessary, it helps to avoid
  // errors when trying to print uninitialized SymbolicExprs.
  SymbolicExpr default_replacement = CreateSymbolicConstant(-1, mlir_context);

  // Create replacements for all tiling space dims, but replace only ones that
  // are used in the expressions.
  SmallVector<SymbolicExpr> dim_replacements(num_dimensions,
                                             default_replacement);
  for (const int64_t dim : dim_ids) {
    switch (tiling_space.dimensions()[dim].type) {
      case gpu::TilingSpace::DimensionSemantics::kParallel:
      case gpu::TilingSpace::DimensionSemantics::kReplica:
        dim_replacements[dim] = schedule_.GetPidExpr(dim);
        break;
      case gpu::TilingSpace::DimensionSemantics::kSequential: {
        dim_replacements[dim] =
            CreateSymbolExpr(symbol_count++, dim_values.size(), mlir_context);
        auto [value, range] = GetSequentialDimValue(gpu::TiledDimId(dim));
        symbol_values.push_back(value);
        symbol_variables.push_back(IndexingMap::Variable{
            range, absl::StrCat("k_", dim - num_parallel_dimensions)});
        break;
      }
      default:
        return absl::InvalidArgumentError("Unsupported dimension semantics.");
    }
  }

  // Remap symbols that correspond to runtime variables.
  SmallVector<SymbolicExpr> symbol_replacements;
  if (!symbol_ids.empty()) {
    symbol_replacements.resize(symbol_ids.back() + 1, default_replacement);
    const auto& rt_symbol_to_tiled_hlo =
        tiled_computation_.rt_symbol_to_tiled_hlo();
    for (const int64_t symbol_id : symbol_ids) {
      auto it = rt_symbol_to_tiled_hlo.find(symbol_id);
      TF_RET_CHECK(it != rt_symbol_to_tiled_hlo.end());
      const auto& [tiled_hlo, bounds] = it->second;
      TensorValue tensor_value = TiledHloToTensorValue(*tiled_hlo);
      symbol_values.push_back(EmitClampedRTVar(b_, tensor_value, bounds));
      symbol_replacements[symbol_id] =
          CreateSymbolExpr(symbol_count++, dim_values.size(), mlir_context);
      symbol_variables.push_back(
          IndexingMap::Variable{bounds, absl::StrCat("rt_", symbol_id)});
    }
  }

  // Update the expressions with the remapped dimensions and symbols.
  SmallVector<SymbolicExpr> updated_exprs;
  updated_exprs.reserve(exprs.size());
  for (const SymbolicExpr& expr : exprs) {
    updated_exprs.push_back(
        expr.ReplaceDimsAndSymbols(dim_replacements, symbol_replacements));
  }
  IndexingMap offset_indexing_map(
      SymbolicMap::Get(mlir_context, dim_values.size(), symbol_count,
                       updated_exprs),
      std::move(dim_variables), std::move(symbol_variables), /*rt_vars=*/{},
      constraints);

  for (const auto& [constraint_expr, interval] : tile_constraints) {
    offset_indexing_map.AddConstraint(
        constraint_expr.ReplaceDimsAndSymbols(dim_replacements,
                                              symbol_replacements),
        interval);
  }
  offset_indexing_map.Simplify();

  return emitters::ApplyIndexing(
      offset_indexing_map, dim_values, symbol_values, b_,
      /*preserve_result_ranges=*/!tile_constraints.empty());
}

absl::StatusOr<Type> PrimitiveTypeToMlirType(
    mlir::ImplicitLocOpBuilder& b, PrimitiveType t,
    const std::optional<se::GpuComputeCapability>& gpu_cc) {
  switch (t) {
    case F64:
      return b.getF64Type();
    case F32:
      return b.getF32Type();
    case F16:
      return b.getF16Type();
    case BF16:
      return b.getBF16Type();
    case S64:
      return b.getI64Type();
    case U64:
      return b.getIntegerType(/*width=*/64, /*isSigned=*/false);
    case S32:
      return b.getI32Type();
    case U32:
      return b.getIntegerType(/*width=*/32, /*isSigned=*/false);
    case S16:
      return b.getI16Type();
    case U16:
      return b.getIntegerType(/*width=*/16, /*isSigned=*/false);
    case S8:
      return b.getI8Type();
    case U8:
      return b.getIntegerType(/*width=*/8, /*isSigned=*/false);
    case S4:
      return b.getI4Type();
    case U4:
      return b.getIntegerType(/*width=*/4, /*isSigned=*/false);
    case PRED:
      return b.getI1Type();
    case F8E5M2:
      return b.getType<mlir::Float8E5M2Type>();
    case F8E4M3FN:
      return b.getType<mlir::Float8E4M3FNType>();
    case F8E8M0FNU:
      return b.getType<mlir::Float8E8M0FNUType>();
    case F4E2M1FN:
      return b.getType<mlir::Float4E2M1FNType>();
    case F8E5M2FNUZ:
      if (gpu_cc.has_value() && !gpu_cc.value().IsRocm()) {
        return absl::UnimplementedError(
            "F8E5M2FNUZ is not supported on this GPU.");
      }
      return b.getType<mlir::Float8E5M2FNUZType>();
    case F8E4M3FNUZ:
      if (gpu_cc.has_value() && !gpu_cc.value().IsRocm()) {
        return absl::UnimplementedError(
            "F8E4M3FNUZ is not supported on this GPU.");
      }
      return b.getType<mlir::Float8E4M3FNUZType>();
    case C64:
      return mlir::ComplexType::get(b.getF32Type());
    case C128:
      return mlir::ComplexType::get(b.getF64Type());
    default:
      return absl::UnimplementedError(
          absl::StrCat("This type is not supported yet: ",
                       primitive_util::LowercasePrimitiveTypeName(t)));
  }
}

absl::StatusOr<PrimitiveType> GetPrimitiveType(Type t) {
  // NOLINTBEGIN(google-readability-braces-around-statements)
  if (t.isF64()) return F64;
  if (t.isF32()) return F32;
  if (t.isF16()) return F16;
  if (t.isBF16()) return BF16;
  if (t.isInteger(64)) return t.isSignedInteger() ? S64 : U64;
  if (t.isInteger(32)) return t.isSignedInteger() ? S32 : U32;
  if (t.isInteger(16)) return t.isSignedInteger() ? S16 : U16;
  if (t.isInteger(8)) return t.isSignedInteger() ? S8 : U8;
  if (t.isInteger(4)) return t.isSignedInteger() ? S4 : U4;
  if (t.isInteger(1)) return PRED;
  if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(t)) {
    if (complex_type.getElementType().isF32()) {
      return C64;
    }
    if (complex_type.getElementType().isF64()) {
      return C128;
    }
  }
  if (mlir::isa<mlir::Float8E5M2Type>(t)) return F8E5M2;
  if (mlir::isa<mlir::Float8E4M3FNType>(t)) return F8E4M3FN;
  if (mlir::isa<mlir::Float8E8M0FNUType>(t)) return F8E8M0FNU;
  if (mlir::isa<mlir::Float8E5M2FNUZType>(t)) return F8E5M2FNUZ;
  if (mlir::isa<mlir::Float8E4M3FNUZType>(t)) return F8E4M3FNUZ;
  // NOLINTEND(google-readability-braces-around-statements)
  return absl::UnimplementedError("Unsupported type in getPrimitiveType.\n");
}

Type StorageType(Type t) {
  if (mlir::isa<mlir::Float4E2M1FNType>(t)) {
    return mlir::IntegerType::get(t.getContext(), 8);
  }
  return t;
}

Type MemoryStorageType(Type elem_type) {
  if (elem_type.isInteger(1)) {
    return mlir::IntegerType::get(elem_type.getContext(), 8);
  }
  return elem_type;
}

bool IsI1MemRef(Type type) {
  auto memref_type = mlir::dyn_cast<mlir::MemRefType>(type);
  return memref_type && memref_type.getElementType().isInteger(1);
}

bool HasUnlegalizedI1Storage(mlir::Operation* op) {
  if (auto entry = mlir::dyn_cast<EntryFuncOp>(op)) {
    return llvm::any_of(entry.getArgumentTypes(), IsI1MemRef);
  }
  if (auto select = mlir::dyn_cast<SelectBufferOp>(op)) {
    return IsI1MemRef(select.getType());
  }
  if (auto cast = mlir::dyn_cast<mlir::memref::ReinterpretCastOp>(op)) {
    return IsI1MemRef(cast.getSource().getType()) || IsI1MemRef(cast.getType());
  }
  if (auto tiled = mlir::dyn_cast<TiledBufferInterface>(op)) {
    return tiled.getBuffer().getType().getElementType().isInteger(1) ||
           tiled.getTile().getType().getElementType().isInteger(1);
  }
  return false;
}

TensorValue UnpackFromMemoryStorage(mlir::OpBuilder& b, mlir::Location loc,
                                    TensorValue storage_value,
                                    Type logical_elem_type) {
  if (!logical_elem_type.isInteger(1)) {
    return storage_value;
  }
  Value zero = ma::ConstantOp::create(
      b, loc,
      mlir::DenseElementsAttr::get(storage_value.getType(),
                                   b.getI8IntegerAttr(0)));
  return mlir::cast<TensorValue>(
      ma::CmpIOp::create(b, loc, ma::CmpIPredicate::ne, storage_value, zero)
          .getResult());
}

TensorValue PackToMemoryStorage(mlir::OpBuilder& b, mlir::Location loc,
                                TensorValue logical_value) {
  mlir::RankedTensorType type = logical_value.getType();
  if (!type.getElementType().isInteger(1)) {
    return logical_value;
  }
  return mlir::cast<TensorValue>(
      ma::ExtUIOp::create(b, loc, type.clone(b.getI8Type()), logical_value)
          .getResult());
}

Type GetSignlessType(Type t) {
  Type elem_type = mlir::getElementTypeOrSelf(t);
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(elem_type)) {
    if (int_type.isUnsignedInteger()) {
      Type signless_elem = mlir::IntegerType::get(
          t.getContext(), int_type.getWidth(),
          mlir::IntegerType::SignednessSemantics::Signless);
      if (auto shaped_type = mlir::dyn_cast<mlir::ShapedType>(t)) {
        return shaped_type.clone(signless_elem);
      }
      return signless_elem;
    }
  }
  return t;
}

bool IsFp8Type(Type t) {
  return llvm::isa<mlir::Float8E5M2Type, mlir::Float8E4M3FNType,
                   mlir::Float8E5M2FNUZType, mlir::Float8E4M3FNUZType,
                   mlir::Float8E4M3B11FNUZType>(t);
}

Value Cast(mlir::ImplicitLocOpBuilder& b, Value value, Type dst_element_ty) {
  auto src_ty = value.getType();
  auto dst_ty = dst_element_ty;
  if (auto src_shaped_ty = mlir::dyn_cast<ShapedType>(src_ty)) {
    dst_ty = src_shaped_ty.clone(src_shaped_ty.getShape(), dst_element_ty);
  }
  if (src_ty == dst_ty) {
    return value;
  }
  if (src_ty.isIndex() || dst_ty.isIndex()) {
    return ma::IndexCastOp::create(b, dst_ty, value);
  }
  return mlir::stablehlo::ConvertOp::create(b, dst_ty, value);
}

Value Subtract(mlir::ImplicitLocOpBuilder& b, ValueRange values) {
  return mlir::stablehlo::SubtractOp::create(b, values[0], values[1]);
}

Value Compare(mlir::ImplicitLocOpBuilder& b, ValueRange values,
              mlir::stablehlo::ComparisonDirection direction) {
  return mlir::stablehlo::CompareOp::create(b, values[0], values[1], direction);
}

Value Maximum(mlir::ImplicitLocOpBuilder& b, ValueRange values) {
  auto type = mlir::getElementTypeOrSelf(values[0]);

  if (type.isInteger(1)) {
    return ma::OrIOp::create(b, values);
  }

  return mlir::stablehlo::MaxOp::create(b, values);
}

Value Minimum(mlir::ImplicitLocOpBuilder& b, ValueRange values) {
  auto type = mlir::getElementTypeOrSelf(values[0]);

  if (type.isInteger(1)) {
    return ma::AndIOp::create(b, values);
  }

  return mlir::stablehlo::MinOp::create(b, values);
}

absl::StatusOr<Value> EmitElementwise(mlir::ImplicitLocOpBuilder& b,
                                      const HloInstruction& hlo,
                                      ValueRange inputs) {
  const bool is_integer =
      mlir::isa<mlir::IntegerType>(getElementTypeOrSelf(inputs[0].getType()));

  switch (hlo.opcode()) {
    case HloOpcode::kCopy:
      // Dimension transformations are taken care of separately.
      return inputs[0];
    case HloOpcode::kAbs:
      return mlir::stablehlo::AbsOp::create(b, inputs[0]);
    case HloOpcode::kCeil:
      return mm::CeilOp::create(b, inputs[0]);
    case HloOpcode::kFloor:
      return mm::FloorOp::create(b, inputs[0]);
    case HloOpcode::kRoundNearestEven:
      return mm::RoundEvenOp::create(b, inputs[0]);
    case HloOpcode::kNot:
      return mlir::stablehlo::XorOp::create(b, inputs[0],
                                            OnesLike(b, inputs[0].getType()));
    case HloOpcode::kNegate:
      return mlir::stablehlo::NegOp::create(b, inputs[0]);
    case HloOpcode::kSign:
      return mlir::stablehlo::SignOp::create(b, inputs[0]);
    case HloOpcode::kConvert: {
      ABSL_ASSIGN_OR_RETURN(Type dst_ty,
                       PrimitiveTypeToMlirType(b, hlo.shape().element_type()));
      return Cast(b, inputs[0], dst_ty);
    }
    case HloOpcode::kAdd:
      if (is_integer) {
        // XLA add semantics for predicates is equal to bitwise OR, while Arith
        // defines it differently. Replace add with or in this case.
        if (getElementTypeOrSelf(inputs[0]).isInteger(1)) {
          return ma::OrIOp::create(b, inputs[0], inputs[1]);
        }
      }
      return mlir::stablehlo::AddOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kSubtract:
      return Subtract(b, inputs);
    case HloOpcode::kMultiply:
      return mlir::stablehlo::MulOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kMaximum:
      return Maximum(b, inputs);
    case HloOpcode::kMinimum:
      return Minimum(b, inputs);
    case HloOpcode::kClamp: {
      Value min_val =
          MaybeBroadcastScalarToShape(b, inputs[0], inputs[1].getType());
      Value max_val =
          MaybeBroadcastScalarToShape(b, inputs[2], inputs[1].getType());
      return Minimum(b, {Maximum(b, {min_val, inputs[1]}), max_val});
    }
    case HloOpcode::kFma: {
      PrimitiveType element_type = hlo.shape().element_type();
      if (element_type != F16 && element_type != BF16 && element_type != F32 &&
          element_type != F64) {
        return absl::UnimplementedError(absl::StrCat(
            "Unsupported element type for fma: ",
            primitive_util::LowercasePrimitiveTypeName(element_type)));
      }
      Value lhs =
          MaybeBroadcastScalarToShape(b, inputs[0], inputs[1].getType());
      lhs = MaybeBroadcastScalarToShape(b, lhs, inputs[2].getType());
      Value rhs = MaybeBroadcastScalarToShape(b, inputs[1], lhs.getType());
      Value addend = MaybeBroadcastScalarToShape(b, inputs[2], lhs.getType());
      return mlir::stablehlo::FmaOp::create(b, lhs, rhs, addend);
    }
    case HloOpcode::kAnd:
      return mlir::stablehlo::AndOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kOr:
      return mlir::stablehlo::OrOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kXor:
      return mlir::stablehlo::XorOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kShiftLeft:
      return mlir::stablehlo::ShiftLeftOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kShiftRightLogical:
      return mlir::stablehlo::ShiftRightLogicalOp::create(b, inputs[0],
                                                          inputs[1]);
    case HloOpcode::kShiftRightArithmetic:
      return mlir::stablehlo::ShiftRightArithmeticOp::create(b, inputs[0],
                                                             inputs[1]);
    case HloOpcode::kDivide:
      return mlir::stablehlo::DivOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kCompare:
      return Compare(
          b, inputs,
          mlir::stablehlo::symbolizeComparisonDirection(
              ComparisonDirectionToString(hlo.comparison_direction()))
              .value());
    case HloOpcode::kSelect: {
      Value pred = Compare(b, {inputs[0], ZerosLike(b, inputs[0])},
                           mlir::stablehlo::ComparisonDirection::NE);
      pred = MaybeBroadcastScalarToShape(b, pred, inputs[1].getType());
      return ma::SelectOp::create(b, pred, inputs[1], inputs[2]);
    }
    case HloOpcode::kReducePrecision:
      return ReducePrecision(b, hlo, inputs[0]);
    case HloOpcode::kAcos:
      return mm::AcosOp::create(b, inputs[0]);
    case HloOpcode::kAcosh:
      return mm::AcoshOp::create(b, inputs[0]);
    case HloOpcode::kAsin:
      return mm::AsinOp::create(b, inputs[0]);
    case HloOpcode::kAsinh:
      return mm::AsinhOp::create(b, inputs[0]);
    case HloOpcode::kAtan2:
      return mm::Atan2Op::create(b, inputs[0], inputs[1]);
    case HloOpcode::kAtanh:
      return mm::AtanhOp::create(b, inputs[0]);
    case HloOpcode::kCos:
      return mm::CosOp::create(b, inputs[0]);
    case HloOpcode::kCosh:
      return mm::CoshOp::create(b, inputs[0]);
    case HloOpcode::kExp:
      return mm::ExpOp::create(b, inputs[0]);
    case HloOpcode::kExp2:
      return mm::Exp2Op::create(b, inputs[0]);
    case HloOpcode::kErf:
      return mm::ErfOp::create(b, inputs[0]);
    case HloOpcode::kExpm1:
      return mm::ExpM1Op::create(b, inputs[0]);
    case HloOpcode::kLog:
      return mm::LogOp::create(b, inputs[0]);
    case HloOpcode::kLog2:
      return mm::Log2Op::create(b, inputs[0]);
    case HloOpcode::kLog1p:
      return mm::Log1pOp::create(b, inputs[0]);
    case HloOpcode::kPower:
      return mlir::stablehlo::PowOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kRemainder:
      return mlir::stablehlo::RemOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kRsqrt:
      return mm::RsqrtOp::create(b, inputs[0]);
    case HloOpcode::kSin:
      return mm::SinOp::create(b, inputs[0]);
    case HloOpcode::kSinh:
      return mm::SinhOp::create(b, inputs[0]);
    case HloOpcode::kSqrt:
      return mm::SqrtOp::create(b, inputs[0]);
    case HloOpcode::kTan:
      return mm::TanOp::create(b, inputs[0]);
    case HloOpcode::kTanh:
      return mm::TanhOp::create(b, inputs[0]);
    case HloOpcode::kCbrt:
      return mm::CbrtOp::create(b, inputs[0]);
    case HloOpcode::kIsFinite:
      return mm::IsFiniteOp::create(b, inputs[0]);
    case HloOpcode::kComplex:
      return mlir::stablehlo::ComplexOp::create(b, inputs[0], inputs[1]);
    case HloOpcode::kReal:
      return mlir::stablehlo::RealOp::create(b, inputs[0]);
    case HloOpcode::kImag:
      return mlir::stablehlo::ImagOp::create(b, inputs[0]);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported elementwise operation ", hlo.ToString()));
  }
}

absl::StatusOr<mlir::TypedValue<mlir::RankedTensorType>> EmitConstant(
    mlir::ImplicitLocOpBuilder& b, const HloInstruction& constant,
    std::optional<llvm::ArrayRef<int64_t>> tile_shape) {
  ABSL_ASSIGN_OR_RETURN(Type ty,
                   PrimitiveTypeToMlirType(b, constant.shape().element_type()));
  llvm::SmallVector<int64_t> shape;
  if (tile_shape.has_value()) {
    shape.assign(tile_shape->begin(), tile_shape->end());
  } else {
    shape.assign(constant.shape().dimensions().begin(),
                 constant.shape().dimensions().end());
  }

  if (constant.shape().AreAllLeavesIntegers()) {
    if (constant.shape().element_type() == U64) {
      return CreateConst(b, ty, ScalarConstantValue<uint64_t>(constant, U64),
                         shape);
    }
    return CreateConst(b, ty, ScalarConstantValue<int64_t>(constant, S64),
                       shape);
  }
  if (primitive_util::IsComplexType(constant.shape().element_type())) {
    return CreateConst(b, ty, ScalarConstantValue<complex128>(constant, C128),
                       shape);
  }
  return CreateConst(b, ty, ScalarConstantValue<double>(constant, F64), shape);
}

Value Bitcast(mlir::ImplicitLocOpBuilder& b, Value value, Type type) {
  auto value_type = value.getType();
  value_type = mlir::dyn_cast<ShapedType>(value_type).clone(type);
  return mlir::arith::BitcastOp::create(b, value_type, value);
}

/*static */ absl::StatusOr<TileInfo> TileInfo::Construct(
    EmitterContext& emitter_ctx, const gpu::TiledHloInstruction& tiled_hlo) {
  const Shape& logical_shape = tiled_hlo.hlo()->shape();
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> logical_tile_strides,
                   tiled_hlo.tile().GetStaticTileStrides());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> storage_tile_strides,
                   GetStorageTileStrides(logical_tile_strides, logical_shape));
  ABSL_ASSIGN_OR_RETURN(
      SmallVector<Value> logical_offsets,
      emitter_ctx.EvaluateTilingParameters(tiled_hlo.tile().offsets(),
                                           tiled_hlo.tile().constraints()));
  ABSL_ASSIGN_OR_RETURN(SmallVector<Value> storage_offsets,
                   GetStorageOffsets(emitter_ctx.b(), logical_shape,
                                     tiled_hlo.tile().offsets(),
                                     std::move(logical_offsets)));

  // Triton requires that all block dimensions are a power of 2.
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> logical_tile_sizes,
                   tiled_hlo.tile().GetStaticTileSizes());
  DCHECK(ArePowersOfTwo(logical_tile_sizes))
      << "Tile sizes must be a power of 2.";

  SmallVector<int64_t> logical_shape_dims(logical_shape.dimensions().begin(),
                                          logical_shape.dimensions().end());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> storage_shape,
                   GetStorageShape(logical_shape_dims, logical_shape));
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> storage_tile_sizes,
                   GetStorageShape(logical_tile_sizes, logical_shape));

  ABSL_ASSIGN_OR_RETURN(
      Type expected_element_type,
      PrimitiveTypeToMlirType(emitter_ctx.b(), logical_shape.element_type()));
  auto storage_type = StorageType(expected_element_type);

  auto minor_to_major_layout =
      llvm::to_vector(LayoutUtil::MinorToMajor(logical_shape));
  return TileInfo(std::move(storage_offsets), std::move(storage_tile_strides),
                  std::move(storage_shape), std::move(storage_tile_sizes),
                  std::move(minor_to_major_layout), storage_type);
}

absl::StatusOr<TensorValue> EmitParameterExtract(mlir::ImplicitLocOpBuilder& b,
                                                 const TileInfo& tile_info,
                                                 Value arg) {
  auto tensor_type = mlir::RankedTensorType::get(tile_info.padded_tile_sizes(),
                                                 tile_info.storage_type());
  return xla::xtile::ExtractTileOp::create(
      b, tensor_type, arg, tile_info.offsets(), tile_info.padded_tile_sizes(),
      tile_info.tile_strides());
}

absl::StatusOr<TensorValue> EmitScope(
    mlir::ImplicitLocOpBuilder& b,
    absl::Span<const HloInstruction* const> instructions,
    absl::flat_hash_map<const HloInstruction*, TensorValue>& values) {
  TF_RET_CHECK(!instructions.empty());
  for (const HloInstruction* hlo : instructions) {
    TensorValue result;
    if (hlo->opcode() == HloOpcode::kConcatenate ||
        hlo->opcode() == HloOpcode::kDynamicSlice) {
      // Parameter loads and their concatenations are handled outside
      // EmitScope.
      TF_RET_CHECK(values.contains(hlo)) << hlo->ToString();
      continue;
    }
    if (hlo->opcode() == HloOpcode::kParameter) {
      if (hlo->users()[0]->opcode() == HloOpcode::kConcatenate ||
          hlo->users()[0]->opcode() == HloOpcode::kDynamicSlice) {
        continue;
      }
      TF_RET_CHECK(values.contains(hlo)) << hlo->ToString();
      continue;
    }
    if (hlo->opcode() == HloOpcode::kBroadcast) {
      return absl::InvalidArgumentError(
          "Broadcast is not yet supported in EmitScope().");
    }
    if (hlo->opcode() == HloOpcode::kConstant) {
      ABSL_ASSIGN_OR_RETURN(result,
                       EmitConstant(b, *hlo, /*tile_shape=*/std::nullopt));
    } else if (HloInstruction::IsOpElementwise(hlo->opcode())) {
      std::vector<Value> operands;
      operands.reserve(hlo->operands().size());
      for (const HloInstruction* operand : hlo->operands()) {
        operands.push_back(values[operand]);
      }
      ABSL_ASSIGN_OR_RETURN(Value elementwise_result,
                       EmitElementwise(b, *hlo, operands));
      result = mlir::cast<TensorValue>(elementwise_result);
    } else if (hlo->opcode() == HloOpcode::kTuple) {
      TF_RET_CHECK(hlo->IsRoot()) << hlo->ToString();
    } else if (hlo->opcode() == HloOpcode::kBitcast ||
               hlo->opcode() == HloOpcode::kTranspose ||
               hlo->opcode() == HloOpcode::kSlice ||
               hlo->opcode() == HloOpcode::kReshape ||
               hlo->opcode() == HloOpcode::kPad) {
      // All these are currently supported only as operations on indices
      // which are pushed to loads and stores. No operations on tiles are
      // performed here.
      result = values[hlo->operand(0)];
    } else if (hlo->opcode() == HloOpcode::kFusion) {
      const auto* fusion_instruction = ::xla::Cast<HloFusionInstruction>(hlo);
      ABSL_ASSIGN_OR_RETURN(result,
                       EmitNestedFusion(b, *fusion_instruction, values));
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported operation ", hlo->ToString()));
    }
    TF_RET_CHECK(values.insert({hlo, result}).second) << hlo->ToString();
    VLOG(8) << "Emitted " << hlo->ToString(HloPrintOptions::ShortParsable());
  }
  return values[instructions.back()];
}

TensorValue BroadcastInDims(mlir::ImplicitLocOpBuilder& b, TensorValue value,
                            ArrayRef<int64_t> output_shape,
                            ArrayRef<int64_t> dims) {
  CHECK(llvm::is_sorted(dims)) << "broadcast dims must be sorted";

  auto result_type = mlir::RankedTensorType::get(
      output_shape, value.getType().getElementType());

  return mlir::stablehlo::BroadcastInDimOp::create(b, result_type, value, dims);
}

TensorValue Splat(mlir::ImplicitLocOpBuilder& b, Value value,
                  ArrayRef<int64_t> output_shape) {
  auto tensor_value = mlir::dyn_cast<TensorValue>(value);
  if (!tensor_value) {
    tensor_value = mlir::tensor::FromElementsOp::create(
        b, mlir::RankedTensorType::get({}, value.getType()), value);
  }
  return BroadcastInDims(b, tensor_value, output_shape, /*dims=*/{});
}

Value UnsignedIntegerToSignlessInteger(mlir::OpBuilder& builder, Value value) {
  CHECK(getElementTypeOrSelf(value.getType()).isUnsignedInteger())
      << "Expected unsigned integer element type, got: " << value.getType();
  Type signless_integer_type_type = mlir::IntegerType::get(
      builder.getContext(),
      getElementTypeOrSelf(value.getType()).getIntOrFloatBitWidth(),
      mlir::IntegerType::SignednessSemantics::Signless);
  if (auto shaped_type = mlir::dyn_cast<ShapedType>(value.getType())) {
    signless_integer_type_type =
        shaped_type.clone(shaped_type.getShape(), signless_integer_type_type);
  }
  return mlir::UnrealizedConversionCastOp::create(
             builder, value.getLoc(), signless_integer_type_type, value)
      .getResult(0);
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetPermutationMinorToMajor(
    mlir::MemRefType memref) {
  llvm::SmallVector<int64_t> strides;
  int64_t offset;
  if (memref.getStridesAndOffset(strides, offset).failed()) {
    // This can fail if the layout is not strided (e.g., has dynamic strides).
    return absl::InvalidArgumentError("Failed to get strides and offset");
  }

  llvm::SmallVector<int64_t> permutation;
  permutation.resize(strides.size());
  absl::c_iota(permutation, 0);

  absl::c_sort(permutation, [&](int64_t lhs_dim, int64_t rhs_dim) {
    int64_t lhs_stride = strides[lhs_dim];
    int64_t rhs_stride = strides[rhs_dim];
    if (lhs_stride != rhs_stride) {
      return lhs_stride < rhs_stride;
    }

    // If the strides are the same, we need to ensure that the unit dimension
    // is the more minor.
    int64_t lhs_size = memref.getDimSize(lhs_dim);
    int64_t rhs_size = memref.getDimSize(rhs_dim);
    if (lhs_size != rhs_size) {
      return lhs_size < rhs_size;
    }

    // If all else fails just sort in the canonical order.
    return lhs_dim > rhs_dim;
  });

  // Check that the strides actually represent a permutation,
  // this could happen for example with padded buffers.
  int64_t size_product = 1;
  for (int64_t dim : permutation) {
    if (strides[dim] != size_product) {
      return absl::InvalidArgumentError("Layout is not a valid permutation");
    }
    size_product *= memref.getDimSize(dim);
  }

  return permutation;
}

absl::StatusOr<mlir::MemRefType> GetMemRefType(const Shape& shape,
                                               mlir::Type element_type) {
  mlir::MLIRContext* context = element_type.getContext();
  mlir::Type storage_type = StorageType(element_type);
  SmallVector<int64_t> logical_shape(shape.dimensions().begin(),
                                     shape.dimensions().end());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> storage_shape,
                   GetStorageShape(logical_shape, shape));

  // Don't add any attribute for default layouts as it adds a lot of noise to
  // the printed IR.
  if (LayoutUtil::IsMonotonicWithDim0Major(shape.layout())) {
    return mlir::MemRefType::get(storage_shape, storage_type);
  }

  auto minor_to_major_attr =
      mlir::DenseI64ArrayAttr::get(context, shape.layout().minor_to_major());
  auto layout = xtile::LayoutAttr::get(context, minor_to_major_attr);

  return mlir::MemRefType::get(storage_shape, storage_type, layout);
}

absl::StatusOr<Type> GetMlirType(
    mlir::ImplicitLocOpBuilder& b, PrimitiveType type,
    const std::optional<GpuComputeCapability>& gpu_cc) {
  if (type == S4) {
    return b.getI4Type();
  }
  return PrimitiveTypeToMlirType(b, type, gpu_cc);
}

std::optional<RootPeerBufferInfo> GetRootPeerBufferInfo(
    const gpu::TilingSpace& tiling_space, const HloInstruction& root_hlo) {
  for (int64_t dim = 0;
       dim < static_cast<int64_t>(root_hlo.shape().dimensions().size());
       ++dim) {
    const gpu::TilingSpace::DimensionInfo& dim_info =
        tiling_space.GetDimensionInfo(root_hlo, dim);
    if (dim_info.peer_dim.has_value() &&
        dim_info.peer_dim->mode ==
            gpu::TilingSpace::PeerIndexing::kPerPeerBuffer) {
      gpu::TiledDimId replica_dim_id = dim_info.peer_dim->dim_id;
      return RootPeerBufferInfo{
          dim, replica_dim_id,
          tiling_space.dimensions()[replica_dim_id.value()].dimension_size};
    }
  }
  return std::nullopt;
}

absl::StatusOr<SmallVector<Type>> GetFnArgTypes(
    mlir::ImplicitLocOpBuilder& b, const HloFusionInstruction& fusion,
    const CollectiveEntrySpec& collective_spec,
    const std::optional<GpuComputeCapability>& gpu_cc) {
  SmallVector<Type> fn_arg_types;

  auto hlo_computation = fusion.fused_instructions_computation();
  // Add parameter types.
  for (HloInstruction* p : hlo_computation->parameter_instructions()) {
    ABSL_ASSIGN_OR_RETURN(Type ir_type,
                     GetMlirType(b, p->shape().element_type(), gpu_cc));
    ABSL_ASSIGN_OR_RETURN(mlir::MemRefType memref_type,
                     GetMemRefType(p->shape(), ir_type));
    fn_arg_types.push_back(memref_type);
  }

  // Add result types.
  const auto leaf_shapes = ShapeUtil::GetLeafShapes(fusion.shape());
  TF_RET_CHECK(collective_spec.peer_table_results.empty() ||
               collective_spec.peer_table_results.size() == leaf_shapes.size());
  for (int64_t result_idx = 0;
       result_idx < static_cast<int64_t>(leaf_shapes.size()); ++result_idx) {
    const Shape& shape = leaf_shapes[result_idx].shape;
    if (!collective_spec.peer_table_results.empty() &&
        collective_spec.peer_table_results[result_idx]) {
      TF_RET_CHECK(collective_spec.world_size > 0);
      fn_arg_types.push_back(
          mlir::MemRefType::get({collective_spec.world_size}, b.getI64Type()));
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(Type ir_type,
                     PrimitiveTypeToMlirType(b, shape.element_type(), gpu_cc));
    ABSL_ASSIGN_OR_RETURN(mlir::MemRefType memref_type,
                     GetMemRefType(shape, ir_type));
    fn_arg_types.push_back(memref_type);
  }
  return fn_arg_types;
}

absl::StatusOr<TensorValue> EmitTiledReshape(mlir::ImplicitLocOpBuilder& b,
                                             ArrayRef<int64_t> tile_sizes,
                                             TensorValue input) {
  mlir::RankedTensorType input_type = input.getType();
  SmallVector<int64_t> padded_tile_sizes = GetPaddedTileSizes(tile_sizes);

  auto output_tensor_type = mlir::RankedTensorType::get(
      padded_tile_sizes, input_type.getElementType());

  if (input_type.getNumElements() != output_tensor_type.getNumElements()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Reshape input and output shapes must be the same, got ",
                     absl::StrJoin(input_type.getShape(), "x"), " -> ",
                     absl::StrJoin(output_tensor_type.getShape(), "x")));
  }
  return mlir::stablehlo::ReshapeOp::create(b, output_tensor_type, input);
}

absl::StatusOr<TensorValue> EmitTiledBroadcastedReshape(
    mlir::ImplicitLocOpBuilder& b, const Shape& output_shape,
    ArrayRef<int64_t> output_tile_sizes, TensorValue input) {
  SmallVector<int64_t> padded_output_tile_sizes =
      GetPaddedTileSizes(output_tile_sizes);
  SmallVector<int64_t> dim_positions =
      gpu::PositionsOfNonTrivialDims(output_shape.dimensions());
  // If all output dimensions are non-trivial, no broadcast expansion is needed.
  if (dim_positions.size() == padded_output_tile_sizes.size()) {
    return EmitTiledReshape(b, padded_output_tile_sizes, input);
  }
  SmallVector<int64_t> reshape_tile_sizes;
  reshape_tile_sizes.reserve(dim_positions.size());
  for (int64_t dim : dim_positions) {
    reshape_tile_sizes.push_back(padded_output_tile_sizes[dim]);
  }
  ABSL_ASSIGN_OR_RETURN(TensorValue re,
                   EmitTiledReshape(b, reshape_tile_sizes, input));
  // Broadcast handles expansion of trivial dimensions (tt.expand_dims if tile
  // size == 1, or tt.broadcast if tile size > 1).
  return BroadcastInDims(b, re, padded_output_tile_sizes, dim_positions);
}

TensorValue EmitTiledTranspose(mlir::ImplicitLocOpBuilder& b,
                               ArrayRef<int64_t> tile_sizes,
                               SmallVector<int64_t> dimensions,
                               TensorValue input) {
  SmallVector<int64_t> padded_tile_sizes = GetPaddedTileSizes(tile_sizes);

  Type input_element_type = input.getType().getElementType();
  Type output_tensor_type =
      mlir::RankedTensorType::get(padded_tile_sizes, input_element_type);

  mlir::DenseI64ArrayAttr order = b.getDenseI64ArrayAttr(dimensions);
  return mlir::stablehlo::TransposeOp::create(b, output_tensor_type, input,
                                              order);
}

absl::Status EmitReduceComputation(mlir::ImplicitLocOpBuilder& b,
                                   PrimitiveType element_type,
                                   const HloComputation* reduction_computation,
                                   mlir::Operation* reduction) {
  ABSL_ASSIGN_OR_RETURN(Type result_ty, PrimitiveTypeToMlirType(b, element_type));
  result_ty = mlir::RankedTensorType::get({}, result_ty);

  mlir::Location loc = b.getLoc();
  mlir::Block* reducer = b.createBlock(&reduction->getRegion(0), {},
                                       {result_ty, result_ty}, {loc, loc});
  b.setInsertionPointToStart(reducer);

  std::vector<const HloInstruction*> to_emit;
  absl::flat_hash_map<const HloInstruction*, TensorValue> region_values;
  for (const HloInstruction* instr :
       reduction_computation->MakeInstructionPostOrder()) {
    if (instr->opcode() == HloOpcode::kParameter) {
      int parameter_number = instr->parameter_number();
      TF_RET_CHECK(parameter_number < 2);
      auto argument = mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(
          reducer->getArgument(parameter_number));

      if (!argument) {
        return Internal("Expected reducer argument to be a tensor.");
      }

      TF_RET_CHECK(region_values.insert({instr, argument}).second);
    } else {
      to_emit.push_back(instr);
    }
  }

  TF_RET_CHECK(!to_emit.empty());

  ABSL_ASSIGN_OR_RETURN(TensorValue result, EmitScope(b, to_emit, region_values));
  mlir::stablehlo::ReturnOp::create(b, SmallVector<Value>({result}));
  b.setInsertionPointAfter(reduction);
  return absl::OkStatus();
}

namespace {
bool IsDim0Major(const Shape& shape) {
  return shape.layout().minor_to_major().empty() ||
         shape.layout().minor_to_major().back() == 0;
}
}  // namespace

absl::StatusOr<Value> ComputePeerScratchOffset(
    mlir::ImplicitLocOpBuilder& b, const PeerScratchOffsetParams& params) {
  const Shape& shape = params.shape;
  const int64_t elem_bytes = primitive_util::ByteWidth(shape.element_type());
  TF_RET_CHECK(!primitive_util::IsSubByteNonPredType(shape.element_type()) &&
               ShapeUtil::ByteSizeOf(shape) ==
                   ShapeUtil::ElementsIn(shape) * elem_bytes)
      << "Sub-byte peer op element type is not supported: " << shape.ToString();
  const bool dim0_major = IsDim0Major(shape);
  TF_RET_CHECK(!dim0_major || params.block_index)
      << "A scratch offset with dim 0 major needs block_index to pick the GPU "
         "slice.";
  if (!dim0_major && !params.kernel_epoch.has_value()) {
    return Value{};
  }
  const int64_t world_size = shape.dimensions(0);
  const int64_t slice_elems = ShapeUtil::ElementsIn(shape) / world_size;
  MLIRContext* ctx = b.getContext();
  std::vector<IndexingMap::Variable> dvars;
  SmallVector<Value> args;
  SymbolicExpr expr = CreateSymbolicConstant(0, ctx);
  if (dim0_major) {
    args.push_back(params.block_index);
    dvars.emplace_back(Interval{0, world_size - 1}, "block_index");
    expr = expr + CreateDimExpr(dvars.size() - 1, ctx) * slice_elems;
  }
  if (params.kernel_epoch.has_value()) {
    const int64_t half_stride =
        xla::RoundUpTo<int64_t>(ShapeUtil::ByteSizeOf(shape),
                                params.scratch_buffer_alignment_bytes) /
        elem_bytes;
    args.push_back(*params.kernel_epoch);
    // Assumes 64-bit index arithmetic so (epoch - 1) mod 2 simplifies safely
    // up to INT32_MAX.
    dvars.emplace_back(Interval{1, std::numeric_limits<int32_t>::max()},
                       "epoch");
    expr =
        expr + ((CreateDimExpr(dvars.size() - 1, ctx) - 1) % 2) * half_stride;
  }
  IndexingMap imap(SymbolicMap::Get(ctx, dvars.size(), 0, {expr}), dvars, {},
                   {});
  imap.Simplify();
  llvm::SmallBitVector removed = imap.RemoveUnusedVars();
  if (imap.GetSymbolicMap().GetResult(0) == CreateSymbolicConstant(0, ctx)) {
    return Value{};
  }
  SmallVector<Value> used;
  for (size_t i = 0; i < args.size(); ++i) {
    if (removed.empty() || !removed[i]) {
      used.push_back(args[i]);
    }
  }
  return xla::ApplyIndexingOp::create(b, used, imap).getResult(0);
}

namespace {

absl::StatusOr<Value> CastPreloadedScratch(mlir::ImplicitLocOpBuilder& b,
                                           Value buffer,
                                           mlir::MemRefType buf_memref_ty,
                                           Value buf_offset) {
  if (!buf_offset && buffer.getType() == buf_memref_ty) {
    return buffer;
  }
  SmallVector<int64_t> strides;
  int64_t static_offset = 0;
  TF_RET_CHECK(mlir::succeeded(
      buf_memref_ty.getStridesAndOffset(strides, static_offset)));
  mlir::OpFoldResult off = buf_offset ? mlir::OpFoldResult(buf_offset)
                                      : mlir::OpFoldResult(b.getIndexAttr(0));
  auto cast_ty = mlir::MemRefType::get(
      buf_memref_ty.getShape(), buf_memref_ty.getElementType(),
      mlir::StridedLayoutAttr::get(
          b.getContext(), buf_offset ? mlir::ShapedType::kDynamic : 0, strides),
      buf_memref_ty.getMemorySpace());
  return mlir::memref::ReinterpretCastOp::create(
             b, cast_ty, buffer, off,
             mlir::getAsIndexOpFoldResult(b.getContext(),
                                          buf_memref_ty.getShape()),
             mlir::getAsIndexOpFoldResult(b.getContext(), strides))
      .getResult();
}

Value SelectFlatScratchBuffer(mlir::ImplicitLocOpBuilder& b,
                              xtile::EntryFuncOp fn,
                              const FlatScratchTable& flat,
                              mlir::MemRefType buf_memref_ty, Value peer,
                              int64_t world_size, Value buf_offset) {
  Value ws = mlir::arith::ConstantIndexOp::create(b, world_size);
  Value slot =
      flat.dynamic_slot_offset.has_value()
          ? (flat.slot == 0
                 ? *flat.dynamic_slot_offset
                 : Value(mlir::arith::AddIOp::create(
                       b, mlir::arith::ConstantIndexOp::create(b, flat.slot),
                       *flat.dynamic_slot_offset)))
          : Value(mlir::arith::ConstantIndexOp::create(b, flat.slot));
  Value table_idx = mlir::arith::AddIOp::create(
      b, peer, mlir::arith::MulIOp::create(b, slot, ws));
  return xtile::SelectBufferOp::create(
      b, buf_memref_ty, fn.getScratchBuffers()[0], table_idx, buf_offset);
}

absl::Status Verify(xtile::EntryFuncOp fn, const PeerTile& tile) {
  TF_RET_CHECK(fn.getHasRank()) << "Entry func must have has_rank";
  const Shape& shape = tile.shape;
  TF_RET_CHECK(shape.IsArray() && shape.is_static() &&
               !shape.dimensions().empty() && shape.dimensions(0) > 0)
      << "Shape must be a non-empty static array: " << shape.ToString();
  const int64_t rank = static_cast<int64_t>(shape.dimensions().size());
  TF_RET_CHECK(tile.tile_type && tile.tile_type.getRank() == rank)
      << "Tile must match buffer rank " << rank << ", got " << tile.tile_type;
  TF_RET_CHECK(tile.tile_type.getDimSize(0) == 1)
      << "Tile must cover 1 GPU on dim 0, got " << tile.tile_type;
  TF_RET_CHECK(static_cast<int64_t>(tile.tile_offsets.size()) == rank)
      << "Expected " << rank << " tile offsets";
  TF_RET_CHECK(static_cast<int64_t>(tile.tile_strides.size()) == rank)
      << "Expected " << rank << " tile strides";
  TF_RET_CHECK(!tile.kernel_epoch.has_value() ||
               tile.scratch_buffer_alignment_bytes > 0);
  const int64_t world_size = shape.dimensions(0);
  mlir::Value sig = fn.getSignalBuffer();
  auto sig_ty = sig ? mlir::dyn_cast<mlir::MemRefType>(sig.getType())
                    : mlir::MemRefType{};
  TF_RET_CHECK(sig_ty && sig_ty.getRank() == 1 &&
               sig_ty.getDimSize(0) == world_size)
      << "Entry func signal buffer dim 0 must match world_size " << world_size;
  return absl::OkStatus();
}

absl::StatusOr<std::pair<Value, SmallVector<Value>>> PreparePeerScratch(
    mlir::ImplicitLocOpBuilder& b, xtile::EntryFuncOp fn, const PeerTile& tile,
    const ScratchSource& source, bool is_send) {
  ABSL_RETURN_IF_ERROR(Verify(fn, tile));
  const Shape& shape = tile.shape;
  const int64_t world_size = shape.dimensions(0);
  const bool dim0_major = IsDim0Major(shape);
  Value peer = is_send ? tile.tile_offsets[0] : fn.getRank();
  Value block_index = is_send ? Value(fn.getRank()) : tile.tile_offsets[0];
  Shape view_shape = shape;
  SmallVector<Value> buf_offsets{
      dim0_major ? Value(mlir::arith::ConstantIndexOp::create(b, 0))
                 : block_index};
  buf_offsets.append(tile.tile_offsets.begin() + 1, tile.tile_offsets.end());
  if (dim0_major) {
    view_shape.set_dimensions(0, 1);
  }
  ABSL_ASSIGN_OR_RETURN(
      Value buf_offset,
      ComputePeerScratchOffset(b, {.shape = shape,
                                   .block_index = block_index,
                                   .kernel_epoch = tile.kernel_epoch,
                                   .scratch_buffer_alignment_bytes =
                                       tile.scratch_buffer_alignment_bytes}));
  ABSL_ASSIGN_OR_RETURN(mlir::MemRefType buf_memref_ty,
                   GetMemRefType(view_shape, tile.tile_type.getElementType()));
  Value target_memref;
  if (const auto* pre = std::get_if<PreloadedScratch>(&source)) {
    ABSL_ASSIGN_OR_RETURN(
        target_memref,
        CastPreloadedScratch(b, pre->buffer, buf_memref_ty, buf_offset));
  } else if (const auto* tbl = std::get_if<ScratchTable>(&source)) {
    target_memref = xtile::SelectBufferOp::create(
        b, buf_memref_ty, fn.getScratchBuffers()[tbl->slot], peer, buf_offset);
  } else {
    target_memref =
        SelectFlatScratchBuffer(b, fn, std::get<FlatScratchTable>(source),
                                buf_memref_ty, peer, world_size, buf_offset);
  }
  return std::make_pair(target_memref, std::move(buf_offsets));
}

}  // namespace

absl::Status EmitPeerSend(mlir::ImplicitLocOpBuilder& b, xtile::EntryFuncOp fn,
                          const PeerTile& tile, const ScratchSource& source,
                          TensorValue value) {
  ABSL_ASSIGN_OR_RETURN(auto access,
                   PreparePeerScratch(b, fn, tile, source, /*is_send=*/true));
  xtile::InsertTileOp::create(b, value, access.first, access.second,
                              tile.tile_type.getShape(), tile.tile_strides);
  return absl::OkStatus();
}

absl::StatusOr<TensorValue> EmitPeerReceive(mlir::ImplicitLocOpBuilder& b,
                                            xtile::EntryFuncOp fn,
                                            const PeerTile& tile,
                                            const ScratchSource& source) {
  ABSL_ASSIGN_OR_RETURN(auto access,
                   PreparePeerScratch(b, fn, tile, source, /*is_send=*/false));
  return xtile::ExtractTileOp::create(b, tile.tile_type, access.first,
                                      access.second, tile.tile_type.getShape(),
                                      tile.tile_strides)
      .getResult();
}

}  // namespace xla::xtile
