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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::xla {

#define GEN_PASS_DEF_TRITONXLALOWERXTILEPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

namespace ttir = ::mlir::triton;
namespace ma = ::mlir::arith;
namespace xtile = ::xla::xtile;

// Get the new arg types of the lowered function by translating memrefs to the
// corresponding pointer types.
llvm::SmallVector<mlir::Type> GetTransformedArgTypes(
    xtile::EntryFuncOp& entry_op) {
  llvm::SmallVector<mlir::Type> arg_types;
  // Tile id is not carried over hence -1.
  arg_types.reserve(entry_op.getNumArguments() - 1U);
  for (const auto& arg : entry_op.getBufferArgs()) {
    mlir::MemRefType memref_type = mlir::cast<mlir::MemRefType>(arg.getType());
    arg_types.push_back(ttir::getPointerType(memref_type.getElementType()));
  }
  // The GPU runtime passes device rank as a 32-bit integer kernel argument.
  if (entry_op.getHasRank()) {
    arg_types.push_back(mlir::IntegerType::get(entry_op.getContext(), 32));
  }
  return arg_types;
}

mlir::TypedValue<mlir::MemRefType> StripViewOps(
    mlir::TypedValue<mlir::MemRefType> memref) {
  while (true) {
    if (auto transpose = memref.getDefiningOp<mlir::memref::TransposeOp>()) {
      memref = transpose.getIn();
    } else if (auto cast =
                   memref.getDefiningOp<mlir::memref::ReinterpretCastOp>()) {
      auto src =
          mlir::dyn_cast<mlir::TypedValue<mlir::MemRefType>>(cast.getSource());
      if (!src) {
        break;
      }
      memref = src;
    } else {
      break;
    }
  }
  return memref;
}

// Returns a Triton pointer to the first element of memref. Views that only
// change how the same bytes are read (memref.transpose,
// memref.reinterpret_cast) become pointer moves. Example:
// reinterpret_cast(%buf, offset: 32) becomes addptr(ptr(%buf), 32).
mlir::Value CreateMemrefToPtr(mlir::OpBuilder& builder,
                              mlir::TypedValue<mlir::MemRefType> memref) {
  while (auto transpose = memref.getDefiningOp<mlir::memref::TransposeOp>()) {
    memref = transpose.getIn();
  }
  auto cast = memref.getDefiningOp<mlir::memref::ReinterpretCastOp>();
  auto src =
      cast
          ? mlir::dyn_cast<mlir::TypedValue<mlir::MemRefType>>(cast.getSource())
          : mlir::TypedValue<mlir::MemRefType>();
  // A reinterpret_cast offset counts from the start of the original buffer, not
  // from an earlier view. Example: cast(cast(%buf, offset: 8), offset: 32)
  // starts at element 32, not 40, so only the outer offset is added.
  mlir::TypedValue<mlir::MemRefType> base = src ? StripViewOps(src) : memref;
  mlir::Type ptr_type = ttir::getPointerType(base.getType().getElementType());
  mlir::Value ptr =
      MemrefToPtrOp::create(builder, base.getLoc(), ptr_type, base);
  if (!src) {
    return ptr;
  }
  mlir::OpFoldResult offset = cast.getMixedOffsets().front();
  if (mlir::isZeroInteger(offset)) {
    return ptr;
  }
  mlir::ImplicitLocOpBuilder b(cast.getLoc(), builder);
  mlir::Value offset_value =
      mlir::getValueOrCreateConstantIndexOp(b, cast.getLoc(), offset);
  mlir::Value offset_i64 =
      ma::IndexCastOp::create(b, b.getI64Type(), offset_value);
  return ttir::AddPtrOp::create(b, ptr.getType(), ptr, offset_i64);
}

// Rewrite a xtile entry to a func.func with the same body, but with memref
// arguments replaced by pointers.
class XTileEntryToTriton : public mlir::OpRewritePattern<xtile::EntryFuncOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::EntryFuncOp entry_op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::ModuleOp module = entry_op->getParentOfType<mlir::ModuleOp>();
    mlir::ImplicitLocOpBuilder builder(module->getLoc(), module);
    builder.setInsertionPointToStart(module.getBody());

    const int64_t num_buffer_args = entry_op.getBufferArgs().size();
    BlockArgument old_rank_arg = entry_op.getRank();
    BlockArgument tile_id_arg = entry_op.getProgramId();
    mlir::Attribute rank_range =
        old_rank_arg
            ? entry_op.getArgAttr(old_rank_arg.getArgNumber(), "xla.range")
            : mlir::Attribute();
    mlir::Attribute tile_id_range =
        entry_op.getArgAttr(tile_id_arg.getArgNumber(), "xla.range");
    auto new_arg_types = GetTransformedArgTypes(entry_op);
    auto new_func_op =
        mlir::func::FuncOp::create(builder, entry_op.getName(),
                                   builder.getFunctionType(new_arg_types, {}));

    // Move the old function's body to the new function
    rewriter.inlineRegionBefore(
        entry_op.getBody(), new_func_op.getFunctionBody(), new_func_op.end());

    Block& entry_block = new_func_op.front();
    builder.setInsertionPointToStart(&entry_block);

    SmallVector<BlockArgument> old_args(entry_block.getArguments());
    SmallVector<BlockArgument> new_args(entry_block.addArguments(
        new_arg_types,
        SmallVector<Location>(new_arg_types.size(), entry_op.getLoc())));

    auto pid = ttir::GetProgramIdOp::create(builder, ttir::ProgramIDDim::X);
    auto pid_idx =
        ma::IndexCastOp::create(builder, builder.getIndexType(), pid);
    if (tile_id_range) {
      pid_idx->setAttr("xla.range", tile_id_range);
    }
    rewriter.replaceAllUsesWith(tile_id_arg, pid_idx);

    // Cast the i32 kernel rank back to index for XTile ops, keeping its
    // [0, num_devices - 1] xla.range attribute for downstream bounds analysis.
    if (old_rank_arg) {
      if (!old_rank_arg.use_empty()) {
        auto rank_idx = ma::IndexCastOp::create(builder, builder.getIndexType(),
                                                new_args[num_buffer_args]);
        if (rank_range) {
          rank_idx->setAttr("xla.range", rank_range);
        }
        rewriter.replaceAllUsesWith(old_rank_arg, rank_idx);
      }
    }

    // Handle memref arguments.
    for (auto [old_arg, new_arg] : llvm::zip_equal(
             mlir::ValueRange(old_args).take_front(num_buffer_args),
             mlir::ValueRange(new_args).take_front(num_buffer_args))) {
      // Skip unused buffers (e.g. an unused scratch slot) to avoid dead casts.
      if (old_arg.use_empty()) {
        continue;
      }
      mlir::MemRefType memref_type =
          mlir::cast<mlir::MemRefType>(old_arg.getType());

      mlir::Value memref_cast =
          PtrToMemrefOp::create(builder, memref_type, new_arg);

      // Replace all uses of the old argument with the result of the cast.
      rewriter.replaceAllUsesWith(old_arg, memref_cast);
    }

    entry_block.eraseArguments(0, old_args.size());

    rewriter.setInsertionPointToEnd(&entry_block);

    rewriter.replaceOpWithNewOp<mlir::func::ReturnOp>(
        entry_block.getTerminator());

    rewriter.eraseOp(entry_op);
    return success();
  }
};

class XTileSelectBufferToTriton
    : public mlir::OpRewritePattern<xtile::SelectBufferOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::SelectBufferOp op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::TypedValue<mlir::MemRefType> buffer = op.getSource();
    mlir::Value replica_id = op.getReplicaId();
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    // Make it a triton pointer.
    // -> !tt.ptr<i64>
    mlir::Value memref_to_ptr = CreateMemrefToPtr(rewriter, buffer);
    mlir::Value replica_id_i64 =
        mlir::arith::IndexCastOp::create(b, b.getI64Type(), replica_id);
    // Add the replica id to the pointer.
    auto ptr_addr = mlir::triton::AddPtrOp::create(
        b, memref_to_ptr.getType(), memref_to_ptr, replica_id_i64);
    // Dereference the outer pointer.
    auto addr_i64 = mlir::triton::LoadOp::create(b, ptr_addr.getResult(),
                                                 /*isVolatile=*/false);
    // Turn the 64-bit address into a typed Triton pointer (e.g. !tt.ptr<f32>).
    mlir::Value final_ptr = mlir::triton::IntToPtrOp::create(
        b, ttir::getPointerType(op.getType().getElementType()),
        addr_i64.getResult(), {xtile::GetDivisibilityAttr(b)});
    // Shift forward by `offset` elements if requested.
    if (mlir::Value offset = op.getOffset()) {
      mlir::Value offset_i64 =
          mlir::arith::IndexCastOp::create(b, b.getI64Type(), offset);
      final_ptr = mlir::triton::AddPtrOp::create(b, final_ptr.getType(),
                                                 final_ptr, offset_i64);
    }
    rewriter.replaceOpWithNewOp<PtrToMemrefOp>(op, op.getType(), final_ptr);
    return mlir::success();
  }
};

// Lowers xtile.kernel_epoch to a launch counter (1, 2, 3, ...).
//
// Example (2 GPUs, 2 barriers, local = this GPU's signal buffer):
//   - With read_barrier_slot: launch 3 leaves 3 * 2 + 1 = 7 in this block's
//     slot local[pid * 2 + rank]; launch 4 reads 7 / 2 + 1 = 4, with no
//     barrier or write.
//   - Without it: launch 4 loads counter = local[num_blocks * 2 + pid], waits
//     for all warps (global_read barrier), thread 0 writes counter + 1 (GPU
//     relaxed atomic), and returns counter + 1.
class XTileKernelEpochToTriton
    : public mlir::OpRewritePattern<xtile::KernelEpochOp> {
 public:
  // Number of barriers in the module, from GetNumBarriers.
  XTileKernelEpochToTriton(mlir::MLIRContext* context, int32_t num_barriers)
      : OpRewritePattern(context), num_barriers_(num_barriers) {}

  mlir::LogicalResult matchAndRewrite(
      xtile::KernelEpochOp op, mlir::PatternRewriter& rewriter) const override {
    if (op.getReadBarrierSlot() && num_barriers_ == 0) {
      // Without barriers nothing writes the slot, so every launch would read
      // epoch 1.
      return op.emitOpError("read_barrier_slot requires at least one barrier");
    }
    // The entry function verifier keeps world_size in [1, INT32_MAX].
    const int64_t world_size = op.getSignalBuffers().getType().getDimSize(0);
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    mlir::Type i32_type = b.getI32Type();
    mlir::Type ptr_to_i32_type = ttir::getPointerType(i32_type);
    mlir::Value rank = ma::IndexCastOp::create(b, i32_type, op.getRank());
    mlir::Value signal_buffers =
        CreateMemrefToPtr(rewriter, op.getSignalBuffers());
    mlir::Value local_signal_buffer_ptr = ttir::AddPtrOp::create(
        b, signal_buffers.getType(), signal_buffers, rank);
    mlir::Value local_signal_buffer_i64 =
        ttir::LoadOp::create(b, local_signal_buffer_ptr, /*isVolatile=*/false);
    mlir::Value local_signal_buffer =
        ttir::IntToPtrOp::create(b, ptr_to_i32_type, local_signal_buffer_i64);
    mlir::Value pid = ma::IndexCastOp::create(b, i32_type, op.getPid());
    mlir::Value world_size_op = ma::ConstantOp::create(
        b, b.getI32IntegerAttr(static_cast<int32_t>(world_size)));
    if (op.getReadBarrierSlot()) {
      // Reads this block's own barrier slot, local[pid * world_size + rank].
      // - Example (2 GPUs, 2 barriers): GPU 1 block 3 reads local[3 * 2 + 1].
      // - Every barrier writes epoch * num_barriers + barrier_index there.
      mlir::Value counter_index = ma::AddIOp::create(
          b, ma::MulIOp::create(b, pid, world_size_op), rank);
      mlir::Value counter_ptr = ttir::AddPtrOp::create(
          b, ptr_to_i32_type, local_signal_buffer, counter_index);
      mlir::Value last_signal =
          ttir::LoadOp::create(b, counter_ptr, /*isVolatile=*/false);
      mlir::Value last_epoch = last_signal;
      if (num_barriers_ > 1) {
        last_epoch = ma::DivUIOp::create(
            b, last_signal,
            ma::ConstantOp::create(b, b.getI32IntegerAttr(num_barriers_)));
      }
      mlir::Value epoch = ma::AddIOp::create(
          b, last_epoch, ma::ConstantOp::create(b, b.getI32IntegerAttr(1)));
      rewriter.replaceOpWithNewOp<ma::IndexCastOp>(op, b.getIndexType(), epoch);
      return mlir::success();
    }
    // SignalBuffers[rank][num_blocks * world_size + pid]
    mlir::Value num_blocks =
        ttir::GetNumProgramsOp::create(b, ttir::ProgramIDDim::X);
    mlir::Value counter_index = ma::AddIOp::create(
        b, ma::MulIOp::create(b, num_blocks, world_size_op), pid);
    mlir::Value counter_ptr = ttir::AddPtrOp::create(
        b, ptr_to_i32_type, local_signal_buffer, counter_index);
    // Each block reads only its own write from the previous launch; the kernel
    // boundary already makes it visible, so no volatile or system-scope load is
    // needed.
    mlir::Value counter =
        ttir::LoadOp::create(b, counter_ptr, /*isVolatile=*/false);
    // Let all warps finish reading before thread 0 writes the next counter.
    mlir::triton::gpu::BarrierOp::create(
        b, mlir::triton::gpu::AddrSpace::GlobalRead);
    mlir::Value is_tid0 =
        ma::CmpIOp::create(b, ma::CmpIPredicate::eq, GetTidOp::create(b),
                           ma::ConstantOp::create(b, b.getI32IntegerAttr(0)));
    mlir::Value epoch = ma::AddIOp::create(
        b, counter, ma::ConstantOp::create(b, b.getI32IntegerAttr(1)));
    mlir::scf::IfOp::create(
        b, is_tid0, [&](mlir::OpBuilder& ob, mlir::Location loc) {
          AtomicWriteOp::create(ob, loc, /*resultTypes=*/mlir::TypeRange{},
                                counter_ptr, epoch,
                                /*mask=*/mlir::Value{}, ttir::MemSyncScope::GPU,
                                ttir::MemSemantic::RELAXED);
          mlir::scf::YieldOp::create(ob, loc);
        });
    rewriter.replaceOpWithNewOp<ma::IndexCastOp>(op, b.getIndexType(), epoch);
    return mlir::success();
  }

 private:
  const int32_t num_barriers_;
};

// Rewrite a xtile extract to a triton_xla extract.
class XTileExtractToTriton
    : public mlir::OpRewritePattern<xtile::ExtractTileOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::ExtractTileOp extract_op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::MemRefType source_type = extract_op.getSource().getType();
    mlir::RankedTensorType result_type = extract_op.getType();
    auto memref_to_ptr = CreateMemrefToPtr(rewriter, extract_op.getSource());

    if (result_type.getRank() == 0) {
      mlir::Value scalar_value =
          ttir::LoadOp::create(rewriter, extract_op->getLoc(), memref_to_ptr,
                               /*isVolatile=*/false);

      rewriter.replaceOpWithNewOp<mlir::tensor::FromElementsOp>(
          extract_op, result_type, scalar_value);
      return mlir::success();
    }

    absl::StatusOr<SmallVector<int64_t>> minor_to_major_or =
        xtile::GetPermutationMinorToMajor(source_type);
    if (!minor_to_major_or.ok()) {
      return rewriter.notifyMatchFailure(extract_op,
                                         minor_to_major_or.status().ToString());
    }
    const SmallVector<int64_t>& minor_to_major = *minor_to_major_or;
    auto triton_extract_op = ExtractOp::create(
        rewriter, extract_op.getLoc(), result_type, memref_to_ptr,
        extract_op.getOffsets(), extract_op.getFullTileShape(),
        extract_op.getStrides(), source_type.getShape(), minor_to_major);

    rewriter.replaceOp(extract_op, triton_extract_op);

    return mlir::success();
  }
};

// Broadcasts a tensor whose axes correspond to `present_axes` (sorted) up to
// `target_shape` by inserting unit dimensions and calling `tt.broadcast`.
mlir::Value ExpandAndBroadcastToShape(mlir::PatternRewriter& rewriter,
                                      mlir::Location loc, mlir::Value val,
                                      llvm::ArrayRef<int64_t> present_axes,
                                      llvm::ArrayRef<int64_t> target_shape) {
  auto tensor_type = mlir::cast<mlir::RankedTensorType>(val.getType());
  llvm::SmallDenseSet<int64_t, 4> present(present_axes.begin(),
                                          present_axes.end());
  for (int64_t axis = 0; axis < static_cast<int64_t>(target_shape.size());
       ++axis) {
    if (!present.contains(axis)) {
      val = ttir::ExpandDimsOp::create(rewriter, loc, val, axis);
    }
  }
  auto target_type =
      mlir::RankedTensorType::get(target_shape, tensor_type.getElementType());
  if (val.getType() != target_type) {
    val = ttir::BroadcastOp::create(rewriter, loc, target_type, val);
  }
  return val;
}

mlir::Value MakeIntTensorConstant(mlir::PatternRewriter& rewriter,
                                  mlir::Location loc,
                                  llvm::ArrayRef<int64_t> shape,
                                  mlir::IntegerType idx_type, int64_t value) {
  auto tensor_type = mlir::RankedTensorType::get(shape, idx_type);
  return arith::ConstantOp::create(
      rewriter, loc,
      mlir::DenseElementsAttr::get(tensor_type,
                                   rewriter.getIntegerAttr(idx_type, value)));
}

mlir::Value MakeStridedRange(mlir::PatternRewriter& rewriter,
                             mlir::Location loc, int64_t size, int64_t stride,
                             mlir::IntegerType idx_type) {
  auto range_i32_type =
      mlir::RankedTensorType::get({size}, rewriter.getI32Type());
  mlir::Value range =
      ttir::MakeRangeOp::create(rewriter, loc, range_i32_type, 0, size);
  if (idx_type.getWidth() == 64) {
    auto range_i64_type =
        mlir::RankedTensorType::get({size}, rewriter.getI64Type());
    range = arith::ExtSIOp::create(rewriter, loc, range_i64_type, range);
  }
  if (stride != 1) {
    mlir::Value stride_vec =
        MakeIntTensorConstant(rewriter, loc, {size}, idx_type, stride);
    range = arith::MulIOp::create(rewriter, loc, range, stride_vec);
  }
  return range;
}

mlir::Value CastIntTensor(mlir::OpBuilder& b, mlir::Location loc,
                          mlir::Value val, mlir::IntegerType idx_type) {
  auto tensor_type = mlir::cast<mlir::RankedTensorType>(val.getType());
  if (tensor_type.getElementType() == idx_type) {
    return val;
  }
  auto cast_type = tensor_type.clone(idx_type);
  if (tensor_type.getElementTypeBitWidth() < idx_type.getWidth()) {
    return arith::ExtSIOp::create(b, loc, cast_type, val);
  }
  return arith::TruncIOp::create(b, loc, cast_type, val);
}

mlir::Value BroadcastOffsetToResultShape(mlir::PatternRewriter& rewriter,
                                         mlir::Location loc, mlir::Value off,
                                         llvm::ArrayRef<int64_t> mapped_axes,
                                         llvm::ArrayRef<int64_t> result_shape,
                                         mlir::IntegerType idx_type) {
  if (off.getType().isIndex()) {
    auto idx_tensor_type = mlir::RankedTensorType::get(result_shape, idx_type);
    mlir::Value scalar_idx =
        arith::IndexCastOp::create(rewriter, loc, idx_type, off);
    return ttir::SplatOp::create(rewriter, loc, idx_tensor_type, scalar_idx);
  }
  off = CastIntTensor(rewriter, loc, off, idx_type);
  return ExpandAndBroadcastToShape(rewriter, loc, off, mapped_axes,
                                   result_shape);
}

mlir::Value BuildDimCoord(mlir::PatternRewriter& rewriter, xtile::GatherOp op,
                          int64_t source_dim,
                          llvm::ArrayRef<int64_t> mapped_axes,
                          mlir::IntegerType idx_type) {
  mlir::Location loc = op.getLoc();
  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> result_shape = op.getType().getShape();
  llvm::ArrayRef<int64_t> window_dims = op.getWindowDims();
  llvm::ArrayRef<int64_t> window_steps = op.getWindowSteps();
  const int64_t tile_size = op.getTileShape()[source_dim];
  const int64_t tile_stride = op.getStrides()[source_dim];
  const int64_t tile_axis = batch_shape.size() + source_dim;

  mlir::Value coord =
      BroadcastOffsetToResultShape(rewriter, loc, op.getOffsets()[source_dim],
                                   mapped_axes, result_shape, idx_type);
  if (tile_size > 1) {
    mlir::Value range =
        MakeStridedRange(rewriter, loc, tile_size, tile_stride, idx_type);
    mlir::Value bcast_range = ExpandAndBroadcastToShape(
        rewriter, loc, range, {tile_axis}, result_shape);
    coord = arith::AddIOp::create(rewriter, loc, coord, bcast_range);
  }
  for (int64_t k = 0; k < static_cast<int64_t>(window_dims.size()); ++k) {
    if (window_dims[k] != source_dim) {
      continue;
    }
    mlir::Value win_range = MakeStridedRange(rewriter, loc, batch_shape[k],
                                             window_steps[k], idx_type);
    mlir::Value bcast_win =
        ExpandAndBroadcastToShape(rewriter, loc, win_range, {k}, result_shape);
    coord = arith::AddIOp::create(rewriter, loc, coord, bcast_win);
  }
  return coord;
}

// Masks padded batch lanes (`b[k] >= batch_bounds[k]`) into `mask` (which may
// be null) using `i32` range comparisons.
mlir::Value ApplyBatchBoundMasks(mlir::PatternRewriter& rewriter,
                                 xtile::GatherOp op, mlir::Value mask) {
  mlir::Location loc = op.getLoc();
  mlir::IntegerType i32_type = rewriter.getI32Type();
  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> batch_bounds = op.getBatchBounds();
  llvm::ArrayRef<int64_t> result_shape = op.getType().getShape();
  for (int64_t k = 0; k < static_cast<int64_t>(batch_shape.size()); ++k) {
    if (batch_bounds[k] >= batch_shape[k]) {
      continue;
    }
    mlir::Value b_range =
        MakeStridedRange(rewriter, loc, batch_shape[k], /*stride=*/1, i32_type);
    mlir::Value ub_vec = MakeIntTensorConstant(rewriter, loc, {batch_shape[k]},
                                               i32_type, batch_bounds[k]);
    mlir::Value b_mask = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::slt, b_range, ub_vec);
    mlir::Value bcast_mask =
        ExpandAndBroadcastToShape(rewriter, loc, b_mask, {k}, result_shape);
    mask =
        mask
            ? arith::AndIOp::create(rewriter, loc, mask, bcast_mask).getResult()
            : bcast_mask;
  }
  return mask;
}

// Computes element strides for `buffer_shape` ordered by `minor_to_major`.
SmallVector<int64_t> ComputeMemrefStrides(
    llvm::ArrayRef<int64_t> buffer_shape,
    llvm::ArrayRef<int64_t> minor_to_major) {
  SmallVector<int64_t> memref_strides(buffer_shape.size(), 1);
  int64_t running_stride = 1;
  for (int64_t dim : minor_to_major) {
    memref_strides[dim] = running_stride;
    running_stride *= buffer_shape[dim];
  }
  return memref_strides;
}

// Builds per-element pointer and validity-mask tensors of `op.getType()` shape
// for `op`, masking out-of-bounds source coordinates and `b[k] >=
// batch_bounds[k]`. Returns `{ptrs, mask}`.
std::pair<mlir::Value, mlir::Value> BuildGatherPointersAndMask(
    mlir::PatternRewriter& rewriter, xtile::GatherOp op,
    llvm::ArrayRef<int64_t> minor_to_major) {
  mlir::Location loc = op.getLoc();
  mlir::MemRefType buffer_type = op.getSource().getType();
  llvm::ArrayRef<int64_t> buffer_shape = buffer_type.getShape();
  llvm::ArrayRef<int64_t> result_shape = op.getType().getShape();
  const int64_t buffer_rank = buffer_type.getRank();

  SmallVector<int64_t> memref_strides =
      ComputeMemrefStrides(buffer_shape, minor_to_major);
  // Perform coordinate and bounds arithmetic in i64 (matching
  // `CreateTensorOfPointersAndMask`) so scalar `index` offsets and 64-bit
  // strides/steps cannot truncate before bounds checks.
  mlir::IntegerType idx_type = rewriter.getI64Type();
  auto mask_tensor_type =
      mlir::RankedTensorType::get(result_shape, rewriter.getI1Type());

  mlir::Value linear_offset =
      MakeIntTensorConstant(rewriter, loc, result_shape, idx_type, 0);
  mlir::Value combined_mask = arith::ConstantOp::create(
      rewriter, loc, mlir::DenseElementsAttr::get(mask_tensor_type, true));

  int64_t cursor = 0;
  for (int64_t d = 0; d < buffer_rank; ++d) {
    llvm::ArrayRef<int64_t> mapped_axes;
    if (auto off_tt = mlir::dyn_cast<mlir::RankedTensorType>(
            op.getOffsets()[d].getType())) {
      int64_t rank = off_tt.getRank();
      mapped_axes = op.getIndexBatchDims().slice(cursor, rank);
      cursor += rank;
    }
    mlir::Value coord = BuildDimCoord(rewriter, op, d, mapped_axes, idx_type);
    mlir::Value ge_zero = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::sge, coord,
        MakeIntTensorConstant(rewriter, loc, result_shape, idx_type, 0));
    mlir::Value lt_bound =
        arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::slt, coord,
                              MakeIntTensorConstant(rewriter, loc, result_shape,
                                                    idx_type, buffer_shape[d]));
    combined_mask = arith::AndIOp::create(
        rewriter, loc, combined_mask,
        arith::AndIOp::create(rewriter, loc, ge_zero, lt_bound));

    mlir::Value term =
        memref_strides[d] == 1
            ? coord
            : arith::MulIOp::create(
                  rewriter, loc, coord,
                  MakeIntTensorConstant(rewriter, loc, result_shape, idx_type,
                                        memref_strides[d]))
                  .getResult();
    linear_offset = arith::AddIOp::create(rewriter, loc, linear_offset, term);
  }

  combined_mask = ApplyBatchBoundMasks(rewriter, op, combined_mask);

  mlir::Value base_ptr = CreateMemrefToPtr(rewriter, op.getSource());
  auto ptr_tensor_type =
      mlir::RankedTensorType::get(result_shape, base_ptr.getType());
  mlir::Value ptr_splat =
      ttir::SplatOp::create(rewriter, loc, ptr_tensor_type, base_ptr);
  mlir::Value ptrs = ttir::AddPtrOp::create(rewriter, loc, ptr_tensor_type,
                                            ptr_splat, linear_offset);
  return {ptrs, combined_mask};
}

struct WindowBboxPlan {
  SmallVector<int64_t> bbox_shape;
  SmallVector<int64_t> bbox_strides;
  SmallVector<int64_t> out_steps;
  SmallVector<int64_t> win_steps;
  SmallVector<std::optional<int64_t>> dim_to_window_axis;
};

// Returns a bounding-box plan for pure windowed `xtile.gather` (all scalar
// offsets, distinct window dims, and bounding box within `kMaxBboxElements`),
// or `std::nullopt` to fall back to pointer-tensor `tt.load`.
std::optional<WindowBboxPlan> TryComputeWindowBboxPlan(xtile::GatherOp op) {
  constexpr int64_t kMaxBboxElements = 65536;
  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> window_dims = op.getWindowDims();
  if (window_dims.size() != batch_shape.size() ||
      !llvm::all_of(op.getOffsets(),
                    [](mlir::Value off) { return off.getType().isIndex(); })) {
    return std::nullopt;
  }
  const int64_t source_rank = op.getSource().getType().getRank();
  WindowBboxPlan plan;
  plan.bbox_shape.resize(source_rank);
  plan.bbox_strides.resize(source_rank);
  plan.out_steps.assign(source_rank, 1);
  plan.win_steps.assign(source_rank, 0);
  plan.dim_to_window_axis.resize(source_rank);

  for (int64_t k = 0; k < static_cast<int64_t>(window_dims.size()); ++k) {
    int64_t d = window_dims[k];
    if (plan.dim_to_window_axis[d].has_value()) {
      return std::nullopt;
    }
    plan.dim_to_window_axis[d] = k;
  }

  llvm::ArrayRef<int64_t> batch_bounds = op.getBatchBounds();
  llvm::ArrayRef<int64_t> tile_shape = op.getTileShape();
  llvm::ArrayRef<int64_t> strides = op.getStrides();
  llvm::ArrayRef<int64_t> window_steps = op.getWindowSteps();
  int64_t bbox_elements = 1;
  for (int64_t d = 0; d < source_rank; ++d) {
    int64_t stride = strides[d];
    if (stride < 0) {
      return std::nullopt;
    }
    if (std::optional<int64_t> window_axis = plan.dim_to_window_axis[d]) {
      int64_t step = window_steps[*window_axis];
      int64_t tile_size = tile_shape[d];
      int64_t batch_size = batch_shape[*window_axis];
      int64_t batch_bound = batch_bounds[*window_axis];
      if (step < 0 || tile_size > kMaxBboxElements ||
          batch_size > kMaxBboxElements / tile_size) {
        return std::nullopt;
      }
      int64_t effective_stride =
          (tile_size == 1 || batch_bound == 0) ? 0 : stride;
      int64_t effective_step = (batch_bound <= 1) ? 0 : step;
      int64_t bbox_stride = std::gcd(effective_stride, effective_step);
      if (bbox_stride <= 0) {
        bbox_stride = 1;
      }
      plan.bbox_strides[d] = bbox_stride;
      plan.out_steps[d] = effective_stride / bbox_stride;
      plan.win_steps[d] = effective_step / bbox_stride;
      int64_t span = 1;
      if (batch_bound > 0) {
        if ((tile_size > 1 &&
             plan.out_steps[d] > kMaxBboxElements / (tile_size - 1)) ||
            (batch_bound > 1 &&
             plan.win_steps[d] > kMaxBboxElements / (batch_bound - 1))) {
          return std::nullopt;
        }
        int64_t tile_span = (tile_size - 1) * plan.out_steps[d];
        int64_t win_span = (batch_bound - 1) * plan.win_steps[d];
        if (tile_span > kMaxBboxElements - 1 - win_span) {
          return std::nullopt;
        }
        span = tile_span + win_span + 1;
      }
      plan.bbox_shape[d] = llvm::PowerOf2Ceil(span);
    } else {
      if ((stride == 0 && tile_shape[d] > 1) ||
          tile_shape[d] > kMaxBboxElements) {
        return std::nullopt;
      }
      plan.bbox_strides[d] = stride;
      plan.bbox_shape[d] = tile_shape[d];
    }
    if (plan.bbox_shape[d] > kMaxBboxElements / bbox_elements) {
      return std::nullopt;
    }
    bbox_elements *= plan.bbox_shape[d];
  }
  // Cap intermediate `tt.gather` tensor sizes at Triton's TensorSizeTrait
  // limit (1048576 elements).
  constexpr int64_t kMaxTensorElements = 1 << 20;
  int64_t cur_elements = bbox_elements;
  for (int64_t d = 0; d < source_rank; ++d) {
    std::optional<int64_t> window_axis = plan.dim_to_window_axis[d];
    if (!window_axis.has_value()) {
      continue;
    }
    int64_t base = cur_elements / plan.bbox_shape[d];
    int64_t next_dim = batch_shape[*window_axis] * tile_shape[d];
    if (next_dim > kMaxTensorElements / base) {
      return std::nullopt;
    }
    cur_elements = base * next_dim;
  }
  return plan;
}

// Gathers all `(b, s)` pairs along bounding-box axis `d` of `cur`, clamping
// padded batch indices (`b >= batch_bounds[window_axis]`) before scaling by
// `win_step` so `b * win_step` cannot overflow `i32` or exceed `cur`'s extent
// along `d`. Returns the gathered tensor with axis `d` resized to
// `batch_size * tile_size`.
mlir::Value GatherWindowAxisFromBbox(mlir::PatternRewriter& rewriter,
                                     mlir::Value cur, xtile::GatherOp op,
                                     const WindowBboxPlan& plan, int64_t d) {
  mlir::Location loc = op.getLoc();
  const int64_t window_axis = *plan.dim_to_window_axis[d];
  const int64_t batch_size = op.getBatchShape()[window_axis];
  const int64_t batch_bound = op.getBatchBounds()[window_axis];
  const int64_t tile_size = op.getTileShape()[d];
  const int64_t win_step = plan.win_steps[d];
  const int64_t out_step = plan.out_steps[d];

  mlir::IntegerType i32_type = rewriter.getI32Type();
  mlir::Value b_range;
  if (batch_size > batch_bound && win_step > 0) {
    b_range =
        MakeStridedRange(rewriter, loc, batch_size, /*stride=*/1, i32_type);
    mlir::Value max_b =
        MakeIntTensorConstant(rewriter, loc, {batch_size}, i32_type,
                              std::max<int64_t>(0, batch_bound - 1));
    b_range = arith::MinSIOp::create(rewriter, loc, b_range, max_b);
    if (win_step != 1) {
      mlir::Value step_vec = MakeIntTensorConstant(rewriter, loc, {batch_size},
                                                   i32_type, win_step);
      b_range = arith::MulIOp::create(rewriter, loc, b_range, step_vec);
    }
  } else {
    b_range = MakeStridedRange(rewriter, loc, batch_size, win_step, i32_type);
  }
  mlir::Value s_range =
      MakeStridedRange(rewriter, loc, tile_size, out_step, i32_type);
  SmallVector<int64_t> bs_2d = {batch_size, tile_size};
  mlir::Value b_2d =
      ExpandAndBroadcastToShape(rewriter, loc, b_range, {0}, bs_2d);
  mlir::Value s_2d =
      ExpandAndBroadcastToShape(rewriter, loc, s_range, {1}, bs_2d);
  mlir::Value idx_2d = arith::AddIOp::create(rewriter, loc, b_2d, s_2d);
  auto idx_1d_type =
      mlir::RankedTensorType::get({batch_size * tile_size}, i32_type);
  mlir::Value idx_1d =
      ttir::ReshapeOp::create(rewriter, loc, idx_1d_type, idx_2d);
  SmallVector<int64_t> gathered_shape(
      mlir::cast<mlir::RankedTensorType>(cur.getType()).getShape());
  gathered_shape[d] = batch_size * tile_size;
  mlir::Value idx_nd =
      ExpandAndBroadcastToShape(rewriter, loc, idx_1d, {d}, gathered_shape);
  return ttir::GatherOp::create(rewriter, loc, cur, idx_nd, d);
}

// Unflattens each gathered `batch_size * tile_size` axis of `cur` into separate
// batch and tile axes and transposes them to `[batch_shape..., tile_shape...]`
// matching `op.getType()`. Returns the reshaped (and transposed) tensor.
mlir::Value UnflattenAndTransposeBboxResult(mlir::PatternRewriter& rewriter,
                                            mlir::Value cur, xtile::GatherOp op,
                                            const WindowBboxPlan& plan) {
  mlir::Location loc = op.getLoc();
  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> tile_shape = op.getTileShape();
  const int64_t source_rank = op.getSource().getType().getRank();
  const int64_t num_batch = batch_shape.size();

  SmallVector<int64_t> unflat_shape;
  unflat_shape.reserve(num_batch + source_rank);
  SmallVector<int32_t> trans_order(num_batch + source_rank);
  for (int64_t d = 0; d < source_rank; ++d) {
    if (std::optional<int64_t> window_axis = plan.dim_to_window_axis[d]) {
      trans_order[*window_axis] = static_cast<int32_t>(unflat_shape.size());
      unflat_shape.push_back(batch_shape[*window_axis]);
    }
    trans_order[num_batch + d] = static_cast<int32_t>(unflat_shape.size());
    unflat_shape.push_back(tile_shape[d]);
  }
  auto unflat_type =
      mlir::RankedTensorType::get(unflat_shape, op.getType().getElementType());
  cur = ttir::ReshapeOp::create(rewriter, loc, unflat_type, cur);
  if (!llvm::is_sorted(trans_order)) {
    cur = ttir::TransOp::create(rewriter, loc, op.getType(), cur, trans_order);
  }
  return cur;
}

// Lowers a pure windowed `xtile.gather` by extracting the bounding box in
// `plan`, gathering each windowed axis in registers, unflattening to
// `op.getType()`, and zero-masking padded lanes (`b[k] >= batch_bounds[k]`).
// Relies on `triton_xla.extract` zero-filling all out-of-bounds elements
// (including negative offsets) to uphold `xtile.gather`'s zero-fill contract.
// Returns the lowered tensor of type `op.getType()`.
mlir::Value LowerGatherViaBbox(mlir::PatternRewriter& rewriter,
                               xtile::GatherOp op, const WindowBboxPlan& plan,
                               llvm::ArrayRef<int64_t> minor_to_major) {
  mlir::Location loc = op.getLoc();
  mlir::MemRefType source_type = op.getSource().getType();
  mlir::Value base_ptr = CreateMemrefToPtr(rewriter, op.getSource());
  auto bbox_type = mlir::RankedTensorType::get(plan.bbox_shape,
                                               op.getType().getElementType());
  mlir::Value cur = ExtractOp::create(
      rewriter, loc, bbox_type, base_ptr, op.getOffsets(), plan.bbox_shape,
      plan.bbox_strides, source_type.getShape(), minor_to_major);

  for (int64_t d = 0; d < source_type.getRank(); ++d) {
    if (!plan.dim_to_window_axis[d].has_value()) {
      continue;
    }
    cur = GatherWindowAxisFromBbox(rewriter, cur, op, plan, d);
  }
  mlir::Value result = UnflattenAndTransposeBboxResult(rewriter, cur, op, plan);
  mlir::RankedTensorType result_type = op.getType();
  if (mlir::Value mask =
          ApplyBatchBoundMasks(rewriter, op, /*mask=*/mlir::Value())) {
    mlir::Value zero = arith::ConstantOp::create(
        rewriter, loc, rewriter.getZeroAttr(result_type));
    result = arith::SelectOp::create(rewriter, loc, mask, result, zero);
  }
  return result;
}

// Lowers `xtile.gather` via bounding-box `triton_xla.extract` + in-register
// `tt.gather` for pure windowed loads, or pointer-tensor arithmetic +
// predicated `tt.load` for index-tensor and combined loads.
class XTileGatherToTriton : public mlir::OpRewritePattern<xtile::GatherOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::GatherOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::Location loc = op.getLoc();
    mlir::MemRefType source_type = op.getSource().getType();
    mlir::RankedTensorType result_type = op.getType();
    absl::StatusOr<SmallVector<int64_t>> minor_to_major =
        xtile::GetPermutationMinorToMajor(source_type);
    if (!minor_to_major.ok()) {
      return rewriter.notifyMatchFailure(op,
                                         minor_to_major.status().ToString());
    }
    if (std::optional<WindowBboxPlan> plan = TryComputeWindowBboxPlan(op)) {
      rewriter.replaceOp(
          op, LowerGatherViaBbox(rewriter, op, *plan, *minor_to_major));
      return mlir::success();
    }
    auto [ptrs, combined_mask] =
        BuildGatherPointersAndMask(rewriter, op, *minor_to_major);
    mlir::Value zero_other = arith::ConstantOp::create(
        rewriter, loc, rewriter.getZeroAttr(result_type));
    mlir::Value loaded = ttir::LoadOp::create(
        rewriter, loc, result_type, ptrs, combined_mask, zero_other,
        /*cachePolicy=*/nullptr, /*isVolatile=*/false);
    rewriter.replaceOp(op, loaded);
    return mlir::success();
  }
};

template <typename OpT>
mlir::Value ReduceValues(mlir::ImplicitLocOpBuilder& b,
                         llvm::ArrayRef<mlir::Value> values) {
  mlir::Value acc = values.front();
  for (mlir::Value value : values.drop_front()) {
    acc = OpT::create(b, acc, value);
  }
  return acc;
}

// Selects `i32` when total elements and `dim + tile_size - 1` fit in `i32` and
// all tensor offsets are <= 32 bits; otherwise `i64`. Dynamic `index` offsets
// are range-checked in `i64` before narrowing to `i32`.
mlir::IntegerType SelectScatterIdxType(mlir::PatternRewriter& rewriter,
                                       llvm::ArrayRef<int64_t> buffer_shape,
                                       llvm::ArrayRef<int64_t> tile_shape,
                                       mlir::ValueRange offsets) {
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  int64_t total_elements = 1;
  for (int64_t d = 0; d < static_cast<int64_t>(buffer_shape.size()); ++d) {
    int64_t dim = buffer_shape[d];
    if (dim > 0 && total_elements > kMaxI32 / dim) {
      return rewriter.getI64Type();
    }
    total_elements *= dim;
    if (tile_shape[d] - 1 > kMaxI32 - dim) {
      return rewriter.getI64Type();
    }
  }
  for (mlir::Value off : offsets) {
    if (auto tt = mlir::dyn_cast<mlir::RankedTensorType>(off.getType());
        tt && tt.getElementTypeBitWidth() > 32) {
      return rewriter.getI64Type();
    }
  }
  return rewriter.getI32Type();
}

// Per-rank offset and validity-mask terms accumulated before broadcasting to
// the full scatter tensor shape.
struct ScatterAddressTerms {
  uint64_t const_scalar_offset = 0;
  SmallVector<mlir::Value> scalar_offsets;
  SmallVector<mlir::Value> batch_offsets;
  SmallVector<mlir::Value> tensor_offsets;
  SmallVector<mlir::Value> scalar_masks;
  SmallVector<mlir::Value> batch_masks;
  SmallVector<mlir::Value> tensor_masks;
};

mlir::Value ScaleIntValue(mlir::ImplicitLocOpBuilder& b, mlir::Value val,
                          int64_t factor) {
  if (factor == 1) {
    return val;
  }
  return arith::MulIOp::create(b, val, xtile::ConstLike(b, val, factor));
}

// Appends the offset and bounds-mask terms for destination dimension `d` to
// `terms`. Uses unsigned `ult` so negative indices fail in one compare and
// Triton's `AxisInfo` preserves `maskAlignment`. Returns `false` if dimension
// `d` is statically out of bounds for every element.
bool AppendScatterDimTerms(mlir::PatternRewriter& rewriter, xtile::ScatterOp op,
                           int64_t d, int64_t mem_stride,
                           mlir::IntegerType idx_type,
                           ScatterAddressTerms& terms) {
  mlir::Location loc = op.getLoc();
  mlir::ImplicitLocOpBuilder b(loc, rewriter);
  mlir::Value off = op.getOffsets()[d];
  const int64_t dim =
      mlir::cast<mlir::MemRefType>(op.getDestinations().front().getType())
          .getDimSize(d);
  const int64_t tile_size = op.getTileShape()[d];
  const int64_t tile_axis = 1 + d;
  llvm::ArrayRef<int64_t> result_shape =
      mlir::cast<mlir::RankedTensorType>(op.getSources().front().getType())
          .getShape();

  auto in_bounds = [&](mlir::Value coord) -> mlir::Value {
    return arith::CmpIOp::create(b, arith::CmpIPredicate::ult, coord,
                                 xtile::ConstLike(b, coord, dim));
  };

  std::optional<int64_t> const_off =
      off.getType().isIndex() ? mlir::getConstantIntValue(off) : std::nullopt;
  bool const_needs_mask = false;
  if (const_off.has_value()) {
    const int64_t c = *const_off;
    const int64_t max_step = tile_size - 1;
    const bool end_fits = c <= std::numeric_limits<int64_t>::max() - max_step;
    if (c >= dim || (end_fits && c + max_step < 0)) {
      return false;
    }
    terms.const_scalar_offset +=
        static_cast<uint64_t>(c) * static_cast<uint64_t>(mem_stride);
    const_needs_mask = c < 0 || !end_fits || c + max_step >= dim;
  }

  mlir::Value range;
  if (tile_size > 1) {
    range = MakeStridedRange(rewriter, loc, tile_size, /*stride=*/1, idx_type);
    terms.tensor_offsets.push_back(ExpandAndBroadcastToShape(
        rewriter, loc, ScaleIntValue(b, range, mem_stride), {tile_axis},
        result_shape));
  }

  if (const_off.has_value()) {
    if (const_needs_mask) {
      const int64_t c = *const_off;
      mlir::Value coord = c == 0 ? range
                                 : arith::AddIOp::create(
                                       b, range, xtile::ConstLike(b, range, c))
                                       .getResult();
      terms.tensor_masks.push_back(ExpandAndBroadcastToShape(
          rewriter, loc, in_bounds(coord), {tile_axis}, result_shape));
    }
    return true;
  }

  if (off.getType().isIndex()) {
    mlir::Value scalar_off;
    if (idx_type.isInteger(32)) {
      mlir::IntegerType i64_type = b.getI64Type();
      mlir::Value off_i64 = arith::IndexCastOp::create(b, i64_type, off);
      if (tile_size == 1) {
        terms.scalar_masks.push_back(
            arith::CmpIOp::create(b, arith::CmpIPredicate::ult, off_i64,
                                  xtile::CreateConst(b, i64_type, dim)));
      } else {
        // Range-check in i64 before narrowing so out-of-range offsets cannot
        // wrap into [-(tile_size - 1), dim) after truncation to i32.
        terms.scalar_masks.push_back(arith::CmpIOp::create(
            b, arith::CmpIPredicate::sge, off_i64,
            xtile::CreateConst(b, i64_type, -(tile_size - 1))));
        terms.scalar_masks.push_back(
            arith::CmpIOp::create(b, arith::CmpIPredicate::slt, off_i64,
                                  xtile::CreateConst(b, i64_type, dim)));
      }
      scalar_off = arith::TruncIOp::create(b, idx_type, off_i64);
    } else {
      scalar_off = arith::IndexCastOp::create(b, idx_type, off);
      if (tile_size == 1) {
        terms.scalar_masks.push_back(in_bounds(scalar_off));
      }
    }
    terms.scalar_offsets.push_back(ScaleIntValue(b, scalar_off, mem_stride));
    if (tile_size > 1) {
      mlir::Value coord = arith::AddIOp::create(
          b, range, ttir::SplatOp::create(b, range.getType(), scalar_off));
      terms.tensor_masks.push_back(ExpandAndBroadcastToShape(
          rewriter, loc, in_bounds(coord), {tile_axis}, result_shape));
    }
    return true;
  }

  mlir::Value off_1d = CastIntTensor(b, loc, off, idx_type);
  terms.batch_offsets.push_back(ScaleIntValue(b, off_1d, mem_stride));
  if (tile_size == 1) {
    terms.batch_masks.push_back(in_bounds(off_1d));
  } else {
    SmallVector<int64_t> bt_shape = {op.getBatchSize(), tile_size};
    mlir::Value coord = arith::AddIOp::create(
        b, ExpandAndBroadcastToShape(rewriter, loc, off_1d, {0}, bt_shape),
        ExpandAndBroadcastToShape(rewriter, loc, range, {1}, bt_shape));
    terms.tensor_masks.push_back(ExpandAndBroadcastToShape(
        rewriter, loc, in_bounds(coord), {0, tile_axis}, result_shape));
  }
  return true;
}

struct ScatterOffsetsAndMask {
  mlir::Value scalar_offset;
  mlir::Value tensor_offset;
  mlir::Value mask;
};

// Computes shared linear element offsets (for `minor_to_major`) and optional
// validity mask of `sources[0]`'s shape, or `std::nullopt` when every element
// is statically out of bounds.
std::optional<ScatterOffsetsAndMask> ComputeScatterOffsetsAndMask(
    mlir::PatternRewriter& rewriter, xtile::ScatterOp op,
    llvm::ArrayRef<int64_t> minor_to_major) {
  mlir::Location loc = op.getLoc();
  mlir::ImplicitLocOpBuilder b(loc, rewriter);
  auto buffer_type =
      mlir::cast<mlir::MemRefType>(op.getDestinations().front().getType());
  llvm::ArrayRef<int64_t> buffer_shape = buffer_type.getShape();
  if (llvm::any_of(buffer_shape, [](int64_t d) { return d == 0; })) {
    return std::nullopt;
  }
  llvm::ArrayRef<int64_t> result_shape =
      mlir::cast<mlir::RankedTensorType>(op.getSources().front().getType())
          .getShape();
  SmallVector<int64_t> memref_strides =
      ComputeMemrefStrides(buffer_shape, minor_to_major);
  mlir::IntegerType idx_type = SelectScatterIdxType(
      rewriter, buffer_shape, op.getTileShape(), op.getOffsets());

  ScatterAddressTerms terms;
  if (mlir::Value mask = op.getMask()) {
    terms.batch_masks.push_back(mask);
  }
  for (int64_t d = 0; d < buffer_type.getRank(); ++d) {
    if (!AppendScatterDimTerms(rewriter, op, d, memref_strides[d], idx_type,
                               terms)) {
      return std::nullopt;
    }
  }

  if (terms.const_scalar_offset != 0) {
    terms.scalar_offsets.push_back(xtile::CreateConst(
        b, idx_type, static_cast<int64_t>(terms.const_scalar_offset)));
  }
  if (!terms.batch_offsets.empty()) {
    terms.tensor_offsets.push_back(ExpandAndBroadcastToShape(
        rewriter, loc, ReduceValues<arith::AddIOp>(b, terms.batch_offsets), {0},
        result_shape));
  }
  if (!terms.batch_masks.empty()) {
    terms.tensor_masks.push_back(ExpandAndBroadcastToShape(
        rewriter, loc, ReduceValues<arith::AndIOp>(b, terms.batch_masks), {0},
        result_shape));
  }
  if (!terms.scalar_masks.empty()) {
    auto mask_tensor_type =
        mlir::RankedTensorType::get(result_shape, b.getI1Type());
    terms.tensor_masks.push_back(ttir::SplatOp::create(
        b, mask_tensor_type,
        ReduceValues<arith::AndIOp>(b, terms.scalar_masks)));
  }

  // In i32 mode, Triton sign-extends each `tt.addptr` offset independently to
  // i64. Fold scalar offsets into `tensor_offsets` first so all terms wrap
  // modulo 2^32 into [0, INT32_MAX] before a single `tt.addptr`.
  if (idx_type.isInteger(32) && !terms.scalar_offsets.empty() &&
      !terms.tensor_offsets.empty()) {
    auto idx_tensor_type = mlir::RankedTensorType::get(result_shape, idx_type);
    terms.tensor_offsets.push_back(ttir::SplatOp::create(
        b, idx_tensor_type,
        ReduceValues<arith::AddIOp>(b, terms.scalar_offsets)));
    terms.scalar_offsets.clear();
  }

  mlir::Value scalar_offset =
      terms.scalar_offsets.empty()
          ? mlir::Value()
          : ReduceValues<arith::AddIOp>(b, terms.scalar_offsets);
  mlir::Value tensor_offset =
      terms.tensor_offsets.empty()
          ? mlir::Value()
          : ReduceValues<arith::AddIOp>(b, terms.tensor_offsets);
  mlir::Value combined_mask =
      terms.tensor_masks.empty()
          ? mlir::Value()
          : ReduceValues<arith::AndIOp>(b, terms.tensor_masks);
  return ScatterOffsetsAndMask{.scalar_offset = scalar_offset,
                               .tensor_offset = tensor_offset,
                               .mask = combined_mask};
}

mlir::Value BuildScatterPointers(mlir::PatternRewriter& rewriter,
                                 mlir::Location loc, mlir::Value destination,
                                 llvm::ArrayRef<int64_t> result_shape,
                                 const ScatterOffsetsAndMask& offsets) {
  mlir::ImplicitLocOpBuilder b(loc, rewriter);
  mlir::Value base_ptr = CreateMemrefToPtr(
      rewriter, mlir::cast<mlir::TypedValue<mlir::MemRefType>>(destination));
  if (offsets.scalar_offset) {
    base_ptr = ttir::AddPtrOp::create(b, base_ptr.getType(), base_ptr,
                                      offsets.scalar_offset);
  }
  auto ptr_tensor_type =
      mlir::RankedTensorType::get(result_shape, base_ptr.getType());
  mlir::Value ptrs = ttir::SplatOp::create(b, ptr_tensor_type, base_ptr);
  if (offsets.tensor_offset) {
    ptrs =
        ttir::AddPtrOp::create(b, ptr_tensor_type, ptrs, offsets.tensor_offset);
  }
  return ptrs;
}

// Unwraps 0-d `tensor.extract` / `tensor.from_elements` wrappers introduced by
// `ConvertElementwise0DTensorToScalarPass` around combiner block values.
mlir::Value UnwrapScalarTensorWrapper(
    mlir::Value val, mlir::Block* block,
    llvm::SmallDenseSet<mlir::Operation*, 8>& visited) {
  while (mlir::Operation* def = val.getDefiningOp()) {
    if (def->getBlock() != block) {
      break;
    }
    if (auto extract = mlir::dyn_cast<mlir::tensor::ExtractOp>(def);
        extract && extract.getIndices().empty()) {
      visited.insert(def);
      val = extract.getTensor();
    } else if (auto from_elems =
                   mlir::dyn_cast<mlir::tensor::FromElementsOp>(def);
               from_elems && from_elems.getType().getRank() == 0 &&
               from_elems.getElements().size() == 1) {
      visited.insert(def);
      val = from_elems.getElements().front();
    } else {
      break;
    }
  }
  return val;
}

// Matches a single-op combiner block (with no extra ops) to a direct Triton
// `RMWOp`.
std::optional<ttir::RMWOp> MatchAtomicRMWOp(mlir::Block& combiner_block) {
  auto yield_op =
      mlir::dyn_cast<xtile::YieldOp>(combiner_block.getTerminator());
  if (!yield_op || yield_op.getResults().size() != 1) {
    return std::nullopt;
  }
  llvm::SmallDenseSet<mlir::Operation*, 8> visited;
  mlir::Value yielded = UnwrapScalarTensorWrapper(yield_op.getResults().front(),
                                                  &combiner_block, visited);
  mlir::Operation* op = yielded.getDefiningOp();
  if (!op || op->getBlock() != &combiner_block || op->getNumOperands() != 2 ||
      op->getNumResults() != 1) {
    return std::nullopt;
  }
  visited.insert(op);
  mlir::Value arg0 = combiner_block.getArgument(0);
  mlir::Value arg1 = combiner_block.getArgument(1);
  mlir::Value lhs =
      UnwrapScalarTensorWrapper(op->getOperand(0), &combiner_block, visited);
  mlir::Value rhs =
      UnwrapScalarTensorWrapper(op->getOperand(1), &combiner_block, visited);
  if (!((lhs == arg0 && rhs == arg1) || (lhs == arg1 && rhs == arg0))) {
    return std::nullopt;
  }
  for (mlir::Operation& body_op : combiner_block.without_terminator()) {
    if (!visited.contains(&body_op)) {
      return std::nullopt;
    }
  }
  mlir::Type elem_type = mlir::getElementTypeOrSelf(op->getResult(0).getType());
  if (mlir::isa<arith::AddFOp>(op)) {
    if (elem_type.isF16() || elem_type.isBF16() || elem_type.isF32() ||
        elem_type.isF64()) {
      return ttir::RMWOp::FADD;
    }
    return std::nullopt;
  }
  // Triton's NVIDIA lowering (`AtomicPTXBuilder`) only supports 32/64-bit
  // integer atomics (i8 hits llvm_unreachable and i16 emits invalid PTX).
  if (!elem_type.isInteger(32) && !elem_type.isInteger(64)) {
    return std::nullopt;
  }
  if (mlir::isa<arith::AddIOp>(op)) {
    return ttir::RMWOp::ADD;
  }
  // Do not map float max/min (`arith.maximumf`, `maxnumf`, `minimumf`,
  // `minnumf`) to `RMWOp::MAX`/`MIN`: Triton's NVIDIA lowering emits
  // signed-integer `.s<bits>` PTX (`AtomicPTXBuilder`), which compares float
  // bit patterns as signed ints and emits invalid PTX for 16-bit floats.
  if (mlir::isa<arith::MaxSIOp>(op)) {
    return ttir::RMWOp::MAX;
  }
  if (mlir::isa<arith::MinSIOp>(op)) {
    return ttir::RMWOp::MIN;
  }
  if (mlir::isa<arith::MaxUIOp>(op)) {
    return ttir::RMWOp::UMAX;
  }
  if (mlir::isa<arith::MinUIOp>(op)) {
    return ttir::RMWOp::UMIN;
  }
  if (mlir::isa<arith::AndIOp>(op)) {
    return ttir::RMWOp::AND;
  }
  if (mlir::isa<arith::OrIOp>(op)) {
    return ttir::RMWOp::OR;
  }
  if (mlir::isa<arith::XOrIOp>(op)) {
    return ttir::RMWOp::XOR;
  }
  return std::nullopt;
}

bool IsScalarOr0DTensor(mlir::Type type) {
  if (auto tt = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    return tt.getRank() == 0 && tt.getElementType().isSignlessIntOrFloat();
  }
  return type.isSignlessIntOrFloat();
}

std::optional<mlir::DenseElementsAttr> TryGetSplatConstantAttr(
    mlir::Operation& op, llvm::ArrayRef<int64_t> shape) {
  mlir::Attribute attr;
  if (!op.hasTrait<mlir::OpTrait::ConstantLike>() || op.getNumOperands() != 0 ||
      op.getNumResults() != 1 || op.getNumRegions() != 0 ||
      !IsScalarOr0DTensor(op.getResult(0).getType()) ||
      !mlir::matchPattern(&op, mlir::m_Constant(&attr))) {
    return std::nullopt;
  }
  mlir::Type elem_type = mlir::getElementTypeOrSelf(op.getResult(0).getType());
  auto splat_type = mlir::RankedTensorType::get(shape, elem_type);
  if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(attr)) {
    if (!dense.isSplat()) {
      return std::nullopt;
    }
    return mlir::DenseElementsAttr::get(splat_type,
                                        dense.getSplatValue<mlir::Attribute>());
  }
  if (mlir::isa<mlir::IntegerAttr, mlir::FloatAttr>(attr) &&
      mlir::cast<mlir::TypedAttr>(attr).getType() == elem_type) {
    return mlir::DenseElementsAttr::get(splat_type, attr);
  }
  return std::nullopt;
}

bool CanInlineCombinerOnTensors(mlir::Block& combiner_block,
                                size_t num_results) {
  for (mlir::Operation& op : combiner_block.without_terminator()) {
    if (auto extract = mlir::dyn_cast<mlir::tensor::ExtractOp>(&op);
        extract && extract.getIndices().empty() &&
        IsScalarOr0DTensor(extract.getTensor().getType())) {
      continue;
    }
    if (auto from_elems = mlir::dyn_cast<mlir::tensor::FromElementsOp>(&op);
        from_elems && from_elems.getType().getRank() == 0 &&
        from_elems.getElements().size() == 1 &&
        IsScalarOr0DTensor(from_elems.getElements().front().getType())) {
      continue;
    }
    if (TryGetSplatConstantAttr(op, {}).has_value()) {
      continue;
    }
    bool is_elementwise =
        mlir::isa<arith::CmpIOp, arith::CmpFOp, arith::SelectOp,
                  mlir::stablehlo::SelectOp>(&op) ||
        (op.hasTrait<mlir::OpTrait::Elementwise>() &&
         (op.hasTrait<mlir::OpTrait::Tensorizable>() ||
          llvm::all_of(op.getOperandTypes(),
                       llvm::IsaPred<mlir::RankedTensorType>)));
    if (op.getNumRegions() != 0 || op.getNumResults() == 0 ||
        !mlir::isMemoryEffectFree(&op) || !is_elementwise ||
        !llvm::all_of(op.getOperandTypes(), IsScalarOr0DTensor) ||
        !llvm::all_of(op.getResultTypes(), IsScalarOr0DTensor)) {
      return false;
    }
  }
  auto yield_op =
      mlir::dyn_cast<xtile::YieldOp>(combiner_block.getTerminator());
  return yield_op && yield_op.getResults().size() == num_results &&
         llvm::all_of(yield_op.getResults(), [](mlir::Value v) {
           return IsScalarOr0DTensor(v.getType());
         });
}

// Clones a validated elementwise combiner block over full tensors
// `(currents..., updates...)`. Requires `CanInlineCombinerOnTensors`.
SmallVector<mlir::Value> InlineCombinerOnTensors(
    mlir::PatternRewriter& rewriter, mlir::Location loc,
    mlir::Block& combiner_block, llvm::ArrayRef<mlir::Value> currents,
    mlir::ValueRange updates) {
  llvm::ArrayRef<int64_t> tensor_shape =
      mlir::cast<mlir::RankedTensorType>(currents.front().getType()).getShape();
  mlir::IRMapping mapping;
  const size_t num_operands = currents.size();
  for (size_t i = 0; i < num_operands; ++i) {
    mapping.map(combiner_block.getArgument(i), currents[i]);
    mapping.map(combiner_block.getArgument(num_operands + i), updates[i]);
  }

  auto get_or_splat = [&](mlir::Value value) -> mlir::Value {
    if (mlir::Value mapped = mapping.lookupOrNull(value)) {
      return mapped;
    }
    mlir::Value scalar = value;
    if (mlir::isa<mlir::RankedTensorType>(value.getType())) {
      scalar = mlir::tensor::ExtractOp::create(rewriter, loc, value);
    }
    auto splat_type =
        mlir::RankedTensorType::get(tensor_shape, scalar.getType());
    mlir::Value splatted =
        ttir::SplatOp::create(rewriter, loc, splat_type, scalar);
    mapping.map(value, splatted);
    return splatted;
  };

  for (mlir::Operation& op : combiner_block.without_terminator()) {
    if (auto extract = mlir::dyn_cast<mlir::tensor::ExtractOp>(&op);
        extract && extract.getIndices().empty()) {
      mapping.map(extract.getResult(), get_or_splat(extract.getTensor()));
      continue;
    }
    if (auto from_elems = mlir::dyn_cast<mlir::tensor::FromElementsOp>(&op);
        from_elems && from_elems.getType().getRank() == 0 &&
        from_elems.getElements().size() == 1) {
      mapping.map(from_elems.getResult(),
                  get_or_splat(from_elems.getElements().front()));
      continue;
    }
    if (std::optional<mlir::DenseElementsAttr> splat_attr =
            TryGetSplatConstantAttr(op, tensor_shape)) {
      mapping.map(
          op.getResult(0),
          arith::ConstantOp::create(rewriter, loc, *splat_attr).getResult());
      continue;
    }
    for (mlir::Value operand : op.getOperands()) {
      get_or_splat(operand);
    }
    mlir::Operation* cloned = rewriter.clone(op, mapping);
    for (mlir::Value res : cloned->getResults()) {
      mlir::Type res_elem = mlir::getElementTypeOrSelf(res.getType());
      res.setType(mlir::RankedTensorType::get(tensor_shape, res_elem));
    }
  }
  auto yield_op = mlir::cast<xtile::YieldOp>(combiner_block.getTerminator());
  SmallVector<mlir::Value> results;
  results.reserve(num_operands);
  for (mlir::Value res : yield_op.getResults()) {
    results.push_back(get_or_splat(res));
  }
  return results;
}

// Lowers `xtile.scatter` via pointer-tensor arithmetic:
// - empty combiner + unique: `tt.store`
// - empty combiner + !unique: `tt.atomic_store`
// - non-empty combiner + unique: `tt.load` -> inline combiner -> `tt.store`
// - non-empty combiner + !unique: `tt.atomic_rmw`
class XTileScatterToTriton : public mlir::OpRewritePattern<xtile::ScatterOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::ScatterOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::Location loc = op.getLoc();
    mlir::ValueRange sources = op.getSources();
    mlir::ValueRange destinations = op.getDestinations();
    const size_t num_operands = sources.size();
    if (num_operands > 1 && !op.getUnique()) {
      return rewriter.notifyMatchFailure(
          op, "variadic xtile.scatter requires unique indices");
    }
    SmallVector<SmallVector<int64_t>> minor_to_majors;
    minor_to_majors.reserve(num_operands);
    for (mlir::Value dest : destinations) {
      absl::StatusOr<SmallVector<int64_t>> minor_to_major =
          xtile::GetPermutationMinorToMajor(
              mlir::cast<mlir::MemRefType>(dest.getType()));
      if (!minor_to_major.ok()) {
        return rewriter.notifyMatchFailure(op,
                                           minor_to_major.status().ToString());
      }
      minor_to_majors.push_back(std::move(*minor_to_major));
    }
    std::optional<ttir::RMWOp> rmw_op;
    if (!op.getCombiner().empty()) {
      mlir::Block& combiner_block = op.getCombiner().front();
      if (op.getUnique()) {
        if (!CanInlineCombinerOnTensors(combiner_block, num_operands)) {
          return rewriter.notifyMatchFailure(
              op, "unsupported combiner for unique xtile.scatter");
        }
      } else {
        rmw_op = MatchAtomicRMWOp(combiner_block);
        if (!rmw_op.has_value()) {
          return rewriter.notifyMatchFailure(
              op, "unsupported atomic combiner in xtile.scatter");
        }
      }
    }

    llvm::ArrayRef<int64_t> result_shape =
        mlir::cast<mlir::RankedTensorType>(sources.front().getType())
            .getShape();
    SmallVector<std::pair<llvm::ArrayRef<int64_t>, ScatterOffsetsAndMask>>
        cached_offsets;
    SmallVector<mlir::Value> ptrs;
    ptrs.reserve(num_operands);
    for (size_t i = 0; i < num_operands; ++i) {
      const ScatterOffsetsAndMask* addr = nullptr;
      for (const auto& [layout, offsets] : cached_offsets) {
        if (layout == llvm::ArrayRef<int64_t>(minor_to_majors[i])) {
          addr = &offsets;
          break;
        }
      }
      if (addr == nullptr) {
        std::optional<ScatterOffsetsAndMask> computed =
            ComputeScatterOffsetsAndMask(rewriter, op, minor_to_majors[i]);
        if (!computed.has_value()) {
          rewriter.eraseOp(op);
          return mlir::success();
        }
        cached_offsets.emplace_back(minor_to_majors[i], *computed);
        addr = &cached_offsets.back().second;
      }
      ptrs.push_back(BuildScatterPointers(rewriter, loc, destinations[i],
                                          result_shape, *addr));
    }
    // Validity masks depend only on destination shape and offsets, not layout.
    mlir::Value combined_mask = cached_offsets.front().second.mask;

    if (op.getCombiner().empty()) {
      if (op.getUnique()) {
        for (size_t i = 0; i < num_operands; ++i) {
          ttir::StoreOp::create(rewriter, loc, ptrs[i], sources[i],
                                combined_mask);
        }
      } else {
        ttir::AtomicStoreOp::create(
            rewriter, loc, ptrs.front(), sources.front(), combined_mask,
            ttir::MemSemantic::RELAXED, ttir::MemSyncScope::GPU);
      }
    } else if (op.getUnique()) {
      SmallVector<mlir::Value> loaded;
      loaded.reserve(num_operands);
      for (size_t i = 0; i < num_operands; ++i) {
        auto val_type =
            mlir::cast<mlir::RankedTensorType>(sources[i].getType());
        mlir::Value zero_other =
            combined_mask ? arith::ConstantOp::create(
                                rewriter, loc, rewriter.getZeroAttr(val_type))
                                .getResult()
                          : mlir::Value();
        loaded.push_back(ttir::LoadOp::create(
            rewriter, loc, val_type, ptrs[i], combined_mask, zero_other,
            /*cachePolicy=*/nullptr, /*isVolatile=*/false));
      }
      SmallVector<mlir::Value> combined = InlineCombinerOnTensors(
          rewriter, loc, op.getCombiner().front(), loaded, sources);
      for (size_t i = 0; i < num_operands; ++i) {
        ttir::StoreOp::create(rewriter, loc, ptrs[i], combined[i],
                              combined_mask);
      }
    } else {
      auto val_type =
          mlir::cast<mlir::RankedTensorType>(sources.front().getType());
      ttir::AtomicRMWOp::create(
          rewriter, loc, val_type, *rmw_op, ptrs.front(), sources.front(),
          combined_mask, ttir::MemSemantic::RELAXED, ttir::MemSyncScope::GPU);
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};
// Rewrite a xtile insert to a triton_xla insert.
class XTileInsertToTriton : public mlir::OpRewritePattern<xtile::InsertTileOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::InsertTileOp insert_op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::MemRefType destination_type = insert_op.getDestination().getType();
    mlir::RankedTensorType source_type = insert_op.getSource().getType();
    auto memref_to_ptr =
        CreateMemrefToPtr(rewriter, insert_op.getDestination());

    if (source_type.getRank() == 0) {
      if (!insert_op.getUpperBounds().empty()) {
        return rewriter.notifyMatchFailure(
            insert_op,
            "Rank-0 xtile.insert with dynamic upper_bounds is not supported.");
      }
      mlir::Value scalar_value = mlir::tensor::ExtractOp::create(
          rewriter, insert_op->getLoc(), insert_op.getSource());

      rewriter.replaceOpWithNewOp<ttir::StoreOp>(
          insert_op, memref_to_ptr, scalar_value, /*mask=*/nullptr);
      return mlir::success();
    }

    absl::StatusOr<SmallVector<int64_t>> minor_to_major_or =
        xtile::GetPermutationMinorToMajor(destination_type);
    if (!minor_to_major_or.ok()) {
      return rewriter.notifyMatchFailure(insert_op,
                                         minor_to_major_or.status().ToString());
    }
    const SmallVector<int64_t>& minor_to_major = *minor_to_major_or;
    auto triton_insert_op = InsertOp::create(
        rewriter, insert_op.getLoc(), insert_op.getSource(), memref_to_ptr,
        insert_op.getOffsets(), insert_op.getFullTileShape(),
        insert_op.getStrides(), destination_type.getShape(), minor_to_major,
        insert_op.getUpperBounds());

    rewriter.replaceOp(insert_op, triton_insert_op);

    return mlir::success();
  }
};

class XTileMaskToTriton : public mlir::OpRewritePattern<xtile::MaskOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::MaskOp op, mlir::PatternRewriter& rewriter) const override {
    llvm::SmallVector<int64_t> masked_dimensions = op.getMaskedDimensions();
    if (masked_dimensions.size() != 1) {
      return op.emitOpError(
          "triton masking only supports masking over a single dimension");
    }

    int64_t mask_dimension = masked_dimensions.front();
    int64_t mask_bound = op.getBounds()[mask_dimension];
    int64_t masked_dim_size = op.getType().getDimSize(mask_dimension);
    auto iota_type =
        mlir::RankedTensorType::get(masked_dim_size, rewriter.getI32Type());
    auto range = stablehlo::IotaOp::create(rewriter, op.getLoc(), iota_type, 0);
    auto bcast_type = mlir::RankedTensorType::get(op.getType().getShape(),
                                                  iota_type.getElementType());
    auto bcast = stablehlo::BroadcastInDimOp::create(
        rewriter, op.getLoc(), bcast_type, range, {mask_dimension});
    auto constant = mlir::arith::ConstantOp::create(
        rewriter, op.getLoc(),
        mlir::DenseElementsAttr::get(bcast_type,
                                     rewriter.getI32IntegerAttr(mask_bound)));
    Value mask = arith::CmpIOp::create(
        rewriter, op.getLoc(), arith::CmpIPredicate::slt, bcast, constant);

    auto mask_value_tensor = mlir::tensor::FromElementsOp::create(
        rewriter, op.getLoc(),
        mlir::RankedTensorType::get({}, op.getValue().getType()),
        op.getValue());
    auto neutral = stablehlo::BroadcastInDimOp::create(
        rewriter, op.getLoc(), op.getType(), mask_value_tensor,
        ArrayRef<int64_t>{});

    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, mask, op.getSource(),
                                                 neutral);

    return mlir::success();
  }
};

BarrierMode ToTritonBarrierMode(xtile::BarrierMode mode) {
  switch (mode) {
    case xtile::BarrierMode::kSymmetric:
      return BarrierMode::kSymmetric;
    case xtile::BarrierMode::kConsumerSymmetric:
      return BarrierMode::kConsumerSymmetric;
    case xtile::BarrierMode::kProducerSymmetric:
      return BarrierMode::kProducerSymmetric;
    case xtile::BarrierMode::kPairwiseSymmetric:
      return BarrierMode::kPairwiseSymmetric;
  }
  llvm_unreachable("unknown xtile barrier mode");
}

// Returns max(barrier_index) + 1 over the module, or 0 if there are no
// barriers. The Triton emitter puts one kernel (xtile.entry_func) in each
// module, so this is the kernel's barrier count. Each launch bumps the epoch by
// 1, so a kernel with N barriers signals epoch * N + barrier_index and values
// never repeat across launches. For example, 2 barriers signal 2, 3 on launch 1
// and 4, 5 on launch 2.
int32_t GetNumBarriers(mlir::ModuleOp module) {
  int32_t num_barriers = 0;
  module.walk([&](xtile::BarrierOp barrier) {
    // The verifier keeps barrier_index below INT32_MAX, so this fits in i32.
    num_barriers =
        std::max<int32_t>(num_barriers, barrier.getBarrierIndex() + 1);
  });
  return num_barriers;
}

// Rewrites a xtile.barrier to a CTA barrier (waiting for all local and global
// memory ops from threads in this block) followed by a
// triton_xla.block_barrier.
class XTileBarrierToTriton : public mlir::OpRewritePattern<xtile::BarrierOp> {
 public:
  // `num_barriers` comes from GetNumBarriers.
  XTileBarrierToTriton(mlir::MLIRContext* context, int32_t num_barriers)
      : OpRewritePattern(context), num_barriers_(num_barriers) {}

  mlir::LogicalResult matchAndRewrite(
      xtile::BarrierOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::TypedValue<mlir::MemRefType> signal_buffers = op.getSignalBuffers();
    // The verifiers keep world_size, signal_stride * world_size and
    // barrier_index within i32.
    const int32_t world_size = signal_buffers.getType().getDimSize(0);
    const int32_t signal_stride = op.getSignalStride();
    const int32_t barrier_index = op.getBarrierIndex();
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    mlir::Type i32_type = b.getI32Type();
    mlir::Value rank = ma::IndexCastOp::create(b, i32_type, op.getRank());
    // Each barrier waits for a value that is unique across launches:
    // epoch * num_barriers + index. For example, with 3 barriers and epoch 5
    // the barriers signal 15, 16, 17.
    mlir::Value scaled_epoch = ma::MulIOp::create(
        b, ma::IndexCastOp::create(b, i32_type, op.getEpoch()),
        ma::ConstantOp::create(b, b.getI32IntegerAttr(num_barriers_)));
    mlir::Value signal_value = ma::AddIOp::create(
        b, scaled_epoch,
        ma::ConstantOp::create(b, i32_type,
                               b.getI32IntegerAttr(barrier_index)));
    mlir::Value signal_slot;
    if (mlir::Value slot = op.getSignalSlot()) {
      signal_slot = ma::IndexCastOp::create(b, i32_type, slot);
    }
    // Finish this block's earlier writes before any thread signals peers.
    mlir::triton::gpu::BarrierOp::create(
        b, mlir::triton::gpu::AddrSpace::Local |
               mlir::triton::gpu::AddrSpace::GlobalRead |
               mlir::triton::gpu::AddrSpace::GlobalWrite);
    mlir::Value signal_buffers_ptr =
        CreateMemrefToPtr(rewriter, signal_buffers);
    BlockBarrierOp::create(
        b, signal_buffers_ptr, rank, signal_value, signal_slot,
        b.getI32IntegerAttr(world_size),
        signal_stride > 0 ? b.getI32IntegerAttr(signal_stride)
                          : mlir::IntegerAttr(),
        BarrierModeAttr::get(b.getContext(),
                             ToTritonBarrierMode(op.getBarrierMode())));
    rewriter.eraseOp(op);
    return mlir::success();
  }

 private:
  const int32_t num_barriers_;
};

class FoldIntoMemrefToPtr : public mlir::OpRewritePattern<MemrefToPtrOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      MemrefToPtrOp op, mlir::PatternRewriter& rewriter) const override {
    if (StripViewOps(op.getSrc()) == op.getSrc()) {
      return mlir::failure();
    }
    rewriter.replaceOp(op, CreateMemrefToPtr(rewriter, op.getSrc()));
    return mlir::success();
  }
};

// Rewrites a xtile.phase to an scf.if so only programs in the phase's pid range
// run the body. The body is inlined with the phase-local pid. For example, with
// pid_offset = 4 and num_pids = 2:
//   scf.if (pid >= 4 && pid < 6) { <body with local_pid = pid - 4> }
class XTilePhaseToScfIf : public mlir::OpRewritePattern<xtile::PhaseOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::PhaseOp phase_op, mlir::PatternRewriter& rewriter) const override {
    auto entry_op = phase_op->getParentOfType<xtile::EntryFuncOp>();
    if (!entry_op) {
      return rewriter.notifyMatchFailure(phase_op, "not in an entry function");
    }
    // The verifier keeps pid_offset + num_pids within i32.
    const int32_t pid_offset = phase_op.getPidOffset();
    const int32_t num_pids = phase_op.getNumPids();
    mlir::ImplicitLocOpBuilder b(phase_op.getLoc(), rewriter);
    mlir::Value pid = entry_op.getProgramId();
    const int32_t pid_end = pid_offset + num_pids;
    mlir::Value offset = ma::ConstantIndexOp::create(b, pid_offset);
    mlir::Value in_range = ma::AndIOp::create(
        b, ma::CmpIOp::create(b, ma::CmpIPredicate::sge, pid, offset),
        ma::CmpIOp::create(b, ma::CmpIPredicate::slt, pid,
                           ma::ConstantIndexOp::create(b, pid_end)));
    auto if_op = mlir::scf::IfOp::create(b, in_range, /*withElseRegion=*/false);
    b.setInsertionPoint(if_op.thenYield());
    mlir::Value local_pid = ma::SubIOp::create(b, pid, offset);
    rewriter.inlineBlockBefore(phase_op.getBody(), if_op.thenYield(),
                               local_pid);
    rewriter.eraseOp(phase_op);
    return mlir::success();
  }
};

// Runs one greedy rewrite over `module` with `Patterns`, each built from the
// context and `args`.
template <typename... Patterns, typename... Args>
mlir::LogicalResult ApplyPatterns(mlir::ModuleOp module, const Args&... args) {
  mlir::MLIRContext* context = module.getContext();
  mlir::RewritePatternSet patterns(context);
  patterns.add<Patterns...>(context, args...);
  return mlir::applyPatternsGreedily(module, std::move(patterns));
}

class TritonXLALowerXTilePass
    : public impl::TritonXLALowerXTilePassBase<TritonXLALowerXTilePass> {
 public:
  using TritonXLALowerXTilePassBase::TritonXLALowerXTilePassBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    if (module
            .walk<mlir::WalkOrder::PreOrder>([](mlir::Operation* op) {
              if (xtile::HasUnlegalizedI1Storage(op)) {
                op->emitOpError(
                    "unlegalized i1 storage; run xtile-legalize-i1-storage "
                    "first");
                return mlir::WalkResult::interrupt();
              }
              return mlir::WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }

    const int32_t num_barriers = GetNumBarriers(module);
    // Lower the ops inside the entry function first, since they read its
    // arguments (pid, rank, buffers). Then rewrite the entry function itself.
    if (mlir::failed(
            ApplyPatterns<XTileSelectBufferToTriton, XTileExtractToTriton,
                          XTileGatherToTriton, XTileInsertToTriton,
                          XTileScatterToTriton, XTileMaskToTriton,
                          XTilePhaseToScfIf, FoldIntoMemrefToPtr>(module)) ||
        mlir::failed(
            ApplyPatterns<XTileKernelEpochToTriton, XTileBarrierToTriton>(
                module, num_barriers)) ||
        mlir::failed(ApplyPatterns<XTileEntryToTriton>(module))) {
      signalPassFailure();
      return;
    }

    // Fail early if any xtile op was left unlowered by the patterns above.
    if (module
            .walk<mlir::WalkOrder::PreOrder>([](mlir::Operation* op) {
              if (llvm::isa<xtile::XTileDialect>(op->getDialect())) {
                op->emitOpError("unlowered xtile op");
                return mlir::WalkResult::interrupt();
              }
              return mlir::WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
