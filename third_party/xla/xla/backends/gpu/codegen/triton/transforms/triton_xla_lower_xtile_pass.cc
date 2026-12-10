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
#include <cstdint>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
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
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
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
        insert_op.getStrides(), destination_type.getShape(), minor_to_major);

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
                          XTileInsertToTriton, XTileMaskToTriton,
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
