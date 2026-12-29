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

#include "xla/codegen/xtile/codegen/peer_ops_emitter.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"

namespace xla::xtile {
namespace {

using ::llvm::SmallVector;
using ::mlir::Value;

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
  SymbolicExprContext* ctx = GetSymbolicExprContext(b.getContext());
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
