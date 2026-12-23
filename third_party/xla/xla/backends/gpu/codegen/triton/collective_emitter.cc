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

#include "xla/backends/gpu/codegen/triton/collective_emitter.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"
#include "xla/backends/gpu/codegen/triton/lowering_util.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/all_gather.h"
#include "xla/backends/gpu/runtime/all_reduce.h"
#include "xla/backends/gpu/runtime/all_to_all.h"
#include "xla/backends/gpu/runtime/collective_config.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/reduce_scatter.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/translate/mhlo_to_hlo/attribute_exporter.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/mlir/utils/type_util.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/device_assignment.h"
#include "xla/service/gpu_topology.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/gpu/all_reduce_kernel.h"
#include "xla/stream_executor/gpu/collective_kernel_metadata.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace xla::gpu {
namespace {

using ::xla::se::gpu::AllReduceStrategy;
using ::xla::xtile::BlockLevelFusionConfig;

namespace ttir = ::mlir::triton;
namespace mtx = ::mlir::triton::xla;
namespace arith = ::mlir::arith;

using ReductionComputationEmitter = absl::AnyInvocable<xtile::TensorValue(
    mlir::ImplicitLocOpBuilder&, xtile::TensorValue, xtile::TensorValue)>;

// The main memory space on a device (HBM).
static constexpr auto kGlobalAddressSpace = ttir::PtrAddrSpace::Global;

// Per-operand state for reduction emitters (all-reduce and reduce-scatter).
struct ReductionOperandContext {
  // The input tile to the collective op.
  xtile::TensorValue input_tile;
  // The extract tile op that produced the input tile.
  xtile::ExtractTileOp input_extract;
  // 1D i64 memref table of the operand's per-rank remote buffers.
  mlir::Value remote_input_buffers;
  // The entire shape of the input to the collective op.
  llvm::SmallVector<int64_t, 4> non_tiled_input_shape;
  PrimitiveType element_type = PrimitiveType::PRIMITIVE_TYPE_INVALID;
  // Total number of elements in the input to the collective op.
  int64_t num_elements{0};
  // Size of one rank's part along the scatter dimension (for reduce-scatter).
  int64_t per_rank_size{0};
  llvm::SmallVector<int64_t, 4> output_tile_shape;
};

// Common context for reduction emitters (all-reduce and reduce-scatter).
struct ReductionEmitterContext {
  mlir::Operation* op = nullptr;
  // The entry function of the collective op.
  xtile::EntryFuncOp xtile_entry_fn;
  // The total number of devices in the collective group.
  int64_t world_size{0};
  llvm::SmallVector<ReductionOperandContext, 2> operands;
};

struct AllReduceEmitterContext : public ReductionEmitterContext {
  AllReduceStrategy strategy;
};

struct ReduceScatterEmitterContext : public ReductionEmitterContext {
  int64_t scatter_dimension{0};
  int64_t signal_stride{0};
};

template <typename ContextT, typename OpTy>
absl::StatusOr<ContextT> CreateReductionEmitterContext(
    OpTy op, bool allow_multiple_operands) {
  ContextT ctx;
  if (op->getNumOperands() < 1 ||
      (!allow_multiple_operands && op->getNumOperands() != 1)) {
    return absl::InvalidArgumentError(
        "Collective op must have at least one operand (or exactly one when "
        "variadic is unsupported) in order to be lowered to triton.");
  }
  if (op->getNumOperands() != op->getNumResults()) {
    return absl::InvalidArgumentError(
        "Collective op must have one result per operand.");
  }
  ctx.xtile_entry_fn = op->template getParentOfType<xtile::EntryFuncOp>();
  if (!ctx.xtile_entry_fn) {
    return absl::InvalidArgumentError(
        "Collective op must be in an XTile entry function in order to be "
        "lowered to triton.");
  }
  if (!ctx.xtile_entry_fn.getHasRank()) {
    return absl::InvalidArgumentError(
        "Collective entry function must have signal buffer and rank "
        "arguments.");
  }
  const int32_t num_input_output_args = op->getNumOperands() * 2;
  const int32_t num_scratch_buffers = op->getNumOperands();
  if (ctx.xtile_entry_fn.getInputOutputBuffers().size() !=
          num_input_output_args ||
      ctx.xtile_entry_fn.getScratchBuffers().size() != num_scratch_buffers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Collective op must have ", num_input_output_args,
        " I/O buffer arguments and ", num_scratch_buffers,
        " scratch buffer arguments in order to be lowered to triton, but it "
        "has ",
        ctx.xtile_entry_fn.getInputOutputBuffers().size(), " I/O buffers and ",
        ctx.xtile_entry_fn.getScratchBuffers().size(), " scratch buffers."));
  }
  ctx.op = op.getOperation();
  ABSL_ASSIGN_OR_RETURN(auto replica_groups,
                   xla::ConvertReplicaGroups(op.getReplicaGroups(), op));
  ctx.world_size = replica_groups->num_devices_per_group();
  if (ctx.xtile_entry_fn.getSignalBuffer().getType().getDimSize(0) !=
      ctx.world_size) {
    return absl::InvalidArgumentError(
        "Collective signal buffer size must match world_size.");
  }
  mlir::ValueRange scratch_args = ctx.xtile_entry_fn.getScratchBuffers();
  ctx.operands.reserve(op->getNumOperands());
  for (int64_t i = 0; i < op->getNumOperands(); ++i) {
    ReductionOperandContext operand;
    mlir::Type element_type =
        mlir::cast<mlir::ShapedType>(op->getOperand(i).getType())
            .getElementType();
    operand.element_type = xla::ConvertMlirTypeToPrimitiveType(element_type);
    if (operand.element_type == PrimitiveType::PRIMITIVE_TYPE_INVALID) {
      std::string type_string;
      llvm::raw_string_ostream stream(type_string);
      op->getOperand(i).print(stream);
      return absl::InvalidArgumentError(absl::StrFormat(
          "Could not convert operand type to a valid PrimitiveType."
          "Operand Type: %s",
          type_string));
    }
    operand.input_tile = mlir::cast<xtile::TensorValue>(op->getOperand(i));
    operand.input_extract = llvm::dyn_cast_if_present<xtile::ExtractTileOp>(
        operand.input_tile.getDefiningOp());
    if (!operand.input_extract) {
      return absl::InvalidArgumentError(
          "Collective op must have an extract tile op as operand in order to "
          "be lowered to triton.");
    }
    operand.remote_input_buffers = scratch_args[i];
    // The source for the extract is the non-tiled input (memref).
    operand.non_tiled_input_shape = llvm::SmallVector<int64_t, 4>(
        operand.input_extract.getSource().getType().getShape());
    operand.num_elements = Product(operand.non_tiled_input_shape);
    ctx.operands.push_back(std::move(operand));
  }
  return ctx;
}

absl::StatusOr<AllReduceEmitterContext> CreateAllReduceEmitterContext(
    mlir::stablehlo::AllReduceOp op) {
  ABSL_ASSIGN_OR_RETURN(AllReduceEmitterContext ctx,
                   CreateReductionEmitterContext<AllReduceEmitterContext>(
                       op, /*allow_multiple_operands=*/false));
  std::optional<xtile::CollectiveStrategy> strategy =
      xtile::GetCollectiveStrategy(op);
  if (!strategy.has_value()) {
    return absl::InvalidArgumentError(
        "AllReduce op must have a collective_strategy attribute.");
  }
  switch (*strategy) {
    case xtile::CollectiveStrategy::kOneShot:
      ctx.strategy = AllReduceStrategy::kOneShot;
      break;
    case xtile::CollectiveStrategy::kTwoShot:
      ctx.strategy = AllReduceStrategy::kTwoShot;
      break;
  }
  return ctx;
}

// Validates the preconditions for emitting a reduce-scatter (actual validation
// happens when the collective fusion is formed) and creates the
// ReduceScatterEmitterContext.
absl::StatusOr<ReduceScatterEmitterContext> CreateReduceScatterEmitterContext(
    xtile::ReduceScatterOp op) {
  ABSL_ASSIGN_OR_RETURN(ReduceScatterEmitterContext ctx,
                   CreateReductionEmitterContext<ReduceScatterEmitterContext>(
                       op, /*allow_multiple_operands=*/true));
  // The rank a block copies for is derived from the program id (see
  // signal_slot below).
  // This requires one tile per program, i.e. no tile loop around the op.
  if (op->getParentOp() != ctx.xtile_entry_fn.getOperation()) {
    return absl::InvalidArgumentError(
        "ReduceScatter op must be directly nested in the XTile entry "
        "function.");
  }
  const int64_t scatter_dim = op.getScatterDimension();
  int64_t signal_stride = 1;
  for (int64_t i = 0; i < ctx.operands.size(); ++i) {
    ReductionOperandContext& operand = ctx.operands[i];
    const llvm::ArrayRef<int64_t> input_tile_shape =
        operand.input_tile.getType().getShape();
    const llvm::ArrayRef<int64_t> input_shape = operand.non_tiled_input_shape;
    if (input_shape.empty() || scatter_dim < 0 ||
        scatter_dim >= static_cast<int64_t>(input_shape.size()) ||
        input_tile_shape.size() != input_shape.size()) {
      return absl::InvalidArgumentError(
          "Invalid scatter dimension for reduce-scatter.");
    }
    if (ctx.world_size <= 0 || input_shape[scatter_dim] % ctx.world_size != 0) {
      return absl::InvalidArgumentError(
          "Reduce-scatter scatter dimension is not divisible by world size.");
    }
    const llvm::ArrayRef<int64_t> output_tile_shape =
        mlir::cast<mlir::RankedTensorType>(op.getType(i)).getShape();
    if (output_tile_shape.size() != input_shape.size()) {
      return absl::InvalidArgumentError(
          "Reduce-scatter output tile rank must match input rank.");
    }
    const int64_t per_rank_size = input_shape[scatter_dim] / ctx.world_size;
    if (input_tile_shape[scatter_dim] !=
            output_tile_shape[scatter_dim] * ctx.world_size ||
        per_rank_size % input_tile_shape[scatter_dim] != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Reduce-scatter input tile size along the scatter dimension (",
          input_tile_shape[scatter_dim],
          ") must equal output_tile_size * world_size (",
          output_tile_shape[scatter_dim] * ctx.world_size,
          ") and divide the per-rank size (", per_rank_size, ")."));
    }
    int64_t programs_per_rank = per_rank_size / input_tile_shape[scatter_dim];
    for (int64_t d = 0; d < static_cast<int64_t>(input_shape.size()); ++d) {
      if (d == scatter_dim) {
        continue;
      }
      programs_per_rank *=
          xla::CeilOfRatio(input_shape[d], input_tile_shape[d]);
    }
    signal_stride = std::max(signal_stride, programs_per_rank);
    operand.per_rank_size = per_rank_size;
    operand.output_tile_shape.assign(output_tile_shape.begin(),
                                     output_tile_shape.end());
  }
  if (signal_stride * ctx.world_size > std::numeric_limits<int32_t>::max()) {
    return absl::InvalidArgumentError("Too many reduce-scatter programs.");
  }
  ctx.scatter_dimension = scatter_dim;
  ctx.signal_stride = signal_stride;
  return ctx;
}

emitters::KernelArgument CreatePeerPointerTableArgument(int64_t num_devices) {
  const Shape peer_table_shape = ShapeUtil::MakeShape(U64, {num_devices});
  // Peer pointer tables immediately follow CollectiveKernelMetadata, and table
  // p starts at p * R * 8 bytes after it.
  return emitters::KernelArgument(
      peer_table_shape, emitters::KernelArgument::UnmanagedOptions{
                            /*alignment=*/std::gcd<int64_t>(
                                alignof(CollectiveKernelMetadata),
                                ShapeUtil::ByteSizeOf(peer_table_shape)),
                            /*written=*/false,
                            /*aliased=*/false});
}

mlir::LogicalResult PopulateReductionComputation(
    mlir::PatternRewriter& rewriter, mlir::Operation* op,
    ReductionComputationEmitter& computation_emitter) {
  // At the moment we expect only one operation in the reduction computation
  // to be relevant.
  auto& reduction_computation_region = op->getRegion(0);
  int num_ops_to_emit = 0;
  for (auto& block : reduction_computation_region.getBlocks()) {
    for (auto& block_op : block.without_terminator()) {
      if (llvm::dyn_cast<mlir::tensor::ExtractOp>(block_op) ||
          (llvm::dyn_cast<mlir::tensor::FromElementsOp>(block_op))) {
        // These ops are not relevant to the reduction and are just emitted so
        // that we have a valid stablehlo all reduce op.
        // We don't emit them, but they don't count towards our only one op in
        // the reduction computation requirement.
        continue;
      }

      if (block_op.getNumOperands() != 2) {
        return rewriter.notifyMatchFailure(
            op->getLoc(),
            "AllReduce computation must only contain binary operations.");
      }

      if (block_op.getNumResults() != 1) {
        return rewriter.notifyMatchFailure(
            op->getLoc(),
            "AllReduce computation must only contain operations with one "
            "result.");
      }

      computation_emitter = [&](mlir::ImplicitLocOpBuilder& builder,
                                xtile::TensorValue accumulator,
                                xtile::TensorValue next_tile) {
        // Emit a generic binary operation with the given operands.
        mlir::OperationState state(builder.getLoc(), block_op.getName());
        state.addOperands({accumulator, next_tile});
        state.addTypes({accumulator.getType()});
        mlir::Operation* new_op = builder.create(state);
        return mlir::cast<xtile::TensorValue>(new_op->getResult(0));
      };
      num_ops_to_emit++;
    }
  }

  if (num_ops_to_emit != 1) {
    return rewriter.notifyMatchFailure(
        op->getLoc(),
        "AllReduce op must have exactly one relevant operation in order to "
        "be lowered to triton.");
  }

  return mlir::success();
}

// Emits code that reads the last barrier signal value posted by this block from
// its own slot in the local rank's signal buffer and returns `last + 1` as the
// signal value for this launch's first barrier. It replaces the host-provided
// invocation count argument (see `CollectiveCodegenConfig::device_sync_count`).
//
// Arguments:
// - `signal_buffers`: 1D i64 memref table of the per-rank signal buffers.
// - `rank`: i32 rank of this device in the replica group.
// - `block_id`: i32 program id of this block.
// - `world_size`: number of ranks in the replica group.
// - `signal_slot`, `signal_stride`: See `BlockBarrierOp` for details.
//   If not set, we use the default indexing of
//   SignalBuffers[rank][block_id * world_size + rank].
//
// After a local CTA barrier, `BlockBarrierOp` writes the barrier signal value
// into this slot of `SignalBuffers[0..world_size]`, and no other rank or block
// ever writes to this slot of `SignalBuffers[rank]`.
// For two-shot `AllReduce`, the second barrier writes `signal_value + 1`, so
// the slot advances by 2 across launches and adding 1 at entry yields the next
// launch's first signal value. Signal buffers are allocated and zeroed once per
// executor, so the counter persists across executions (including CUDA graph
// replays and device-side loops) without any extra store or thread barrier.
mlir::Value EmitDeviceInvocationCount(
    mlir::ImplicitLocOpBuilder& b,
    mlir::TypedValue<mlir::MemRefType> signal_buffers, mlir::Value rank,
    mlir::Value block_id, int64_t world_size) {
  const auto ptr_to_i32_type =
      ttir::PointerType::get(b.getI32Type(), kGlobalAddressSpace);
  const auto ptr_to_i64_type =
      ttir::PointerType::get(b.getI64Type(), kGlobalAddressSpace);
  mlir::Value signal_buffers_i64 =
      mtx::MemrefToPtrOp::create(b, ptr_to_i64_type, signal_buffers);
  // SignalBuffers[rank]
  mlir::Value local_signal_buffer_i64 = ttir::LoadOp::create(
      b, ttir::AddPtrOp::create(b, ptr_to_i64_type, signal_buffers_i64, rank),
      /*isVolatile=*/false);
  mlir::Value local_signal_buffer =
      ttir::IntToPtrOp::create(b, ptr_to_i32_type, local_signal_buffer_i64);
  // SignalBuffers[rank][block_id * world_size + rank]
  mlir::Value world_size_op = arith::ConstantOp::create(
      b, b.getI32IntegerAttr(static_cast<int32_t>(world_size)));
  mlir::Value counter_index = arith::AddIOp::create(
      b, arith::MulIOp::create(b, block_id, world_size_op), rank);
  mlir::Value counter_ptr = ttir::AddPtrOp::create(
      b, ptr_to_i32_type, local_signal_buffer, counter_index);
  // Volatile to make sure that every launch reads the counter from memory.
  mlir::Value counter =
      ttir::LoadOp::create(b, counter_ptr, /*isVolatile=*/true);
  return arith::AddIOp::create(
      b, counter, arith::ConstantOp::create(b, b.getI32IntegerAttr(1)));
}

// Picks the active half (0 or 1) of a double buffer from the lowest bit of
// `signal_value`.
mlir::Value EmitDoubleBufferIndex(mlir::ImplicitLocOpBuilder& b,
                                  mlir::Value signal_value) {
  const mlir::Type i64_type = b.getI64Type();
  mlir::Value signal_value_i64 =
      arith::ExtSIOp::create(b, i64_type, signal_value);
  mlir::Value one =
      arith::ConstantOp::create(b, i64_type, b.getI64IntegerAttr(1));
  return arith::AndIOp::create(b, signal_value_i64, one);
}

// Returns the number of elements in a buffer aligned up to
// `kXlaAllocatedBufferAlignBytes`.
int64_t AlignedElementsPerBuffer(int64_t num_elements,
                                 PrimitiveType element_type) {
  const int64_t element_size = ShapeUtil::ByteSizeOfPrimitiveType(element_type);
  const int64_t buffer_size = xla::RoundUpTo<uint64_t>(
      num_elements * element_size, kXlaAllocatedBufferAlignBytes);
  return buffer_size / element_size;
}

// Returns the element offset of the active half (`buffer_index` in {0, 1}) of
// a double buffer that holds `num_elements` elements of `element_type` per
// half.
mlir::Value EmitDoubleBufferOffsetFromIndex(mlir::ImplicitLocOpBuilder& b,
                                            mlir::Value buffer_index,
                                            int64_t num_elements,
                                            PrimitiveType element_type) {
  const mlir::Type i64_type = b.getI64Type();
  // The allocated double buffer size in bytes is aligned to
  // kXlaAllocatedBufferAlignBytes. To get the offset to the second buffer, we
  // divide the buffer size by 2 and then divide by the element size to get
  // the number of elements in the buffer. Its important to do this to make
  // sure that start of the buffers are always aligned to 16 bytes.
  const int64_t elements_per_buffer =
      AlignedElementsPerBuffer(num_elements, element_type);
  mlir::Value elements_per_buffer_op = arith::ConstantOp::create(
      b, i64_type, b.getI64IntegerAttr(elements_per_buffer));
  return arith::MulIOp::create(b, buffer_index, elements_per_buffer_op);
}

// Returns the element offset of the active half of a double buffer that holds
// `num_elements` elements of `element_type` per half. The lowest bit of
// `signal_value` selects the half.
mlir::Value EmitDoubleBufferOffset(mlir::ImplicitLocOpBuilder& b,
                                   mlir::Value signal_value,
                                   int64_t num_elements,
                                   PrimitiveType element_type) {
  mlir::Value buffer_index = EmitDoubleBufferIndex(b, signal_value);
  return EmitDoubleBufferOffsetFromIndex(b, buffer_index, num_elements,
                                         element_type);
}

// Returns the active slot of `rank`'s remote buffer as a memref with type
// `memref_type`.
mlir::TypedValue<mlir::MemRefType> EmitRemoteBufferMemref(
    mlir::ImplicitLocOpBuilder& b, mlir::MemRefType memref_type,
    mlir::Value remote_buffers, mlir::Value rank, mlir::Value buffer_offset) {
  return xtile::SelectBufferOp::create(
      b, memref_type, remote_buffers, xtile::Cast(b, rank, b.getIndexType()),
      xtile::Cast(b, buffer_offset, b.getIndexType()));
}

// Emits a barrier between this block and the matching blocks of the other
// ranks.
// Otherwise, remote ranks might start reading the data before it is ready.
void EmitBlockBarrier(mlir::ImplicitLocOpBuilder& b,
                      mlir::TypedValue<mlir::MemRefType> signal_buffers,
                      mlir::Value rank, mlir::Value signal_value,
                      int64_t world_size, mlir::Value signal_slot,
                      int64_t signal_stride, mtx::BarrierMode barrier_mode,
                      bool emit_local_barrier) {
  if (emit_local_barrier) {
    mlir::triton::gpu::BarrierOp::create(b,
                                         mlir::triton::gpu::AddrSpace::Local);
  }
  mlir::Value signal_buffers_ptr = mtx::MemrefToPtrOp::create(
      b, ttir::PointerType::get(b.getI64Type(), kGlobalAddressSpace),
      signal_buffers);
  mtx::BlockBarrierOp::create(
      b, signal_buffers_ptr, rank, signal_value, signal_slot,
      b.getI32IntegerAttr(static_cast<int32_t>(world_size)),
      signal_stride > 0
          ? b.getI32IntegerAttr(static_cast<int32_t>(signal_stride))
          : mlir::IntegerAttr(),
      mtx::BarrierModeAttr::get(b.getContext(), barrier_mode));
}

struct CollectiveOperandExtractInfo {
  xtile::ExtractTileOp input_extract;
  mlir::TypedValue<mlir::MemRefType> input_buffer;
  mlir::Value remote_buffers_arg;
  PrimitiveType element_type = PrimitiveType::PRIMITIVE_TYPE_INVALID;
};

absl::StatusOr<CollectiveOperandExtractInfo> ExtractCollectiveOperand(
    mlir::Value operand, int64_t operand_index, absl::string_view op_name,
    xtile::EntryFuncOp entry_func, mlir::ValueRange remote_buffers) {
  auto input_extract = operand.getDefiningOp<xtile::ExtractTileOp>();
  if (!input_extract) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s operand %d must be defined by xtile::ExtractTileOp.", op_name,
        operand_index));
  }

  // The collective operand must be read from a fusion parameter. Its argument
  // number selects the matching remote buffer argument.
  auto input_arg =
      mlir::dyn_cast<mlir::BlockArgument>(input_extract.getSource());
  if (!input_arg ||
      input_arg.getOwner()->getParentOp() != entry_func.getOperation() ||
      input_arg.getArgNumber() >= remote_buffers.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s operand %d must be extracted from a fusion parameter.", op_name,
        operand_index));
  }
  if (!input_extract->hasOneUse()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s input tile %d must only be used by the %s op.",
                        op_name, operand_index, op_name));
  }

  PrimitiveType element_type = xla::ConvertMlirTypeToPrimitiveType(
      input_extract.getType().getElementType());
  if (element_type == PrimitiveType::PRIMITIVE_TYPE_INVALID) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Could not convert %s operand %d element type to PrimitiveType.",
        op_name, operand_index));
  }

  CollectiveOperandExtractInfo info;
  info.input_extract = input_extract;
  info.input_buffer = input_extract.getSource();
  info.remote_buffers_arg = remote_buffers[input_arg.getArgNumber()];
  info.element_type = element_type;
  return info;
}

class ReductionEmitter {
 protected:
  struct OperandState {
    mlir::Value buffer_offset;
    // Layout of the input tensor in minor-to-major order.
    llvm::SmallVector<int64_t> layout;
    mlir::Type elem_type;
  };

  ReductionEmitter(ReductionEmitterContext& ctx,
                   mlir::PatternRewriter& rewriter)
      : base_ctx_(ctx),
        rewriter_(rewriter),
        builder_(base_ctx_.op->getLoc(), rewriter) {}

  ~ReductionEmitter() = default;

  // Initializes common emitter state. `slots_per_buffer` sets the number of
  // aligned operand copies stored in each half of the double buffer.
  absl::Status Initialize(bool is_two_shot = false,
                          int64_t slots_per_buffer = 1) {
    CHECK(!initialized_);
    // NB: This must be done before any other IR is emitted so that we can bail
    // out in case it fails.
    // Otherwise, the IR is considered modified and we end up in an infinite
    // loop.
    if (mlir::failed(PopulateReductionComputation(
            rewriter_, base_ctx_.op, reduce_computation_emitter_))) {
      return absl::InternalError("Failed to populate reduction computation.");
    }
    device_rank_ = arith::IndexCastOp::create(
        builder_, builder_.getI32Type(), base_ctx_.xtile_entry_fn.getRank());
    signal_buffers_ = base_ctx_.xtile_entry_fn.getSignalBuffer();

    block_id_ = ttir::GetProgramIdOp::create(builder_, 0);
    signal_value_ =
        EmitDeviceInvocationCount(builder_, signal_buffers_, device_rank_,
                                  block_id_, base_ctx_.world_size);
    mlir::Value signal_value = signal_value_;
    if (is_two_shot) {
      // For two-shot signal value is always incremented by 2.
      // So we need to right shift it by 1 to get the buffer index.
      signal_value = arith::ShRSIOp::create(
          builder_, signal_value_.getType(), signal_value_,
          arith::ConstantOp::create(builder_, signal_value_.getType(),
                                    builder_.getI32IntegerAttr(1)));
    }
    mlir::Value buffer_index = EmitDoubleBufferIndex(builder_, signal_value);

    operand_states_.reserve(base_ctx_.operands.size());
    for (ReductionOperandContext& op_ctx : base_ctx_.operands) {
      OperandState state;
      state.elem_type = mlir::getElementTypeOrSelf(op_ctx.input_tile.getType());
      ABSL_ASSIGN_OR_RETURN(state.layout,
                       xtile::GetPermutationMinorToMajor(
                           op_ctx.input_extract.getSource().getType()));
      state.buffer_offset = EmitDoubleBufferOffsetFromIndex(
          builder_, buffer_index,
          AlignedElementsPerBuffer(op_ctx.num_elements, op_ctx.element_type) *
              slots_per_buffer,
          op_ctx.element_type);
      operand_states_.push_back(std::move(state));
    }
    initialized_ = true;
    return absl::OkStatus();
  }

  // Returns the active remote buffer of `operand_idx` for the given rank as a
  // memref with the same type as the local input buffer.
  mlir::TypedValue<mlir::MemRefType> GetRemoteBufferMemref(
      int64_t operand_idx, mlir::Value rank_idx,
      mlir::Value buffer_offset = nullptr) {
    CHECK(initialized_);
    ReductionOperandContext& op_ctx = base_ctx_.operands[operand_idx];
    return EmitRemoteBufferMemref(
        builder_, op_ctx.input_extract.getSource().getType(),
        op_ctx.remote_input_buffers, rank_idx,
        buffer_offset ? buffer_offset
                      : operand_states_[operand_idx].buffer_offset);
  }

  // Loads a tile of `operand_idx` from `remote_memref`.
  // Offsets must be global index offsets from the start of the remote buffer.
  // Shape must be exact shape of the tile to be loaded.
  xtile::TensorValue LoadTileFromBuffer(
      int64_t operand_idx, mlir::TypedValue<mlir::MemRefType> remote_memref,
      mlir::ValueRange offsets, llvm::ArrayRef<int64_t> strides,
      llvm::ArrayRef<int64_t> shape) {
    CHECK(initialized_);
    const OperandState& state = operand_states_[operand_idx];
    auto tile_type = mlir::RankedTensorType::get(shape, state.elem_type);
    return xtile::ExtractTileOp::create(builder_, tile_type, remote_memref,
                                        offsets, shape, strides)
        .getResult();
  }

  // Loads a tile of `operand_idx` from the remote buffer of the given rank.
  xtile::TensorValue LoadTileForRank(int64_t operand_idx, mlir::Value rank_idx,
                                     mlir::ValueRange offsets,
                                     llvm::ArrayRef<int64_t> strides,
                                     llvm::ArrayRef<int64_t> shape) {
    CHECK(initialized_);
    mlir::TypedValue<mlir::MemRefType> remote_memref =
        GetRemoteBufferMemref(operand_idx, rank_idx);
    return LoadTileFromBuffer(operand_idx, remote_memref, offsets, strides,
                              shape);
  }

  // Overload for integer rank.
  xtile::TensorValue LoadTileForRank(int64_t operand_idx, int32_t rank,
                                     mlir::ValueRange offsets,
                                     llvm::ArrayRef<int64_t> strides,
                                     llvm::ArrayRef<int64_t> shape) {
    mlir::Value rank_idx = arith::ConstantIndexOp::create(builder_, rank);
    return LoadTileForRank(operand_idx, rank_idx, offsets, strides, shape);
  }

  // Stores an entire tile of `operand_idx` to the symmetric buffer of
  // `dst_rank`.
  void EmitCopyToSymmetric(int64_t operand_idx,
                           xtile::TensorValue tile_to_store,
                           mlir::ValueRange offsets,
                           llvm::ArrayRef<int64_t> strides,
                           llvm::ArrayRef<int64_t> shape,
                           mlir::Value dst_rank) {
    CHECK(initialized_);
    mlir::TypedValue<mlir::MemRefType> remote_memref =
        GetRemoteBufferMemref(operand_idx, dst_rank);
    xtile::InsertTileOp::create(builder_, tile_to_store, remote_memref, offsets,
                                shape, strides);
  }

  // Stores an entire tile of `operand_idx` to the symmetric buffer of
  // this device's rank.
  void EmitCopyToSymmetric(int64_t operand_idx,
                           xtile::TensorValue tile_to_store,
                           mlir::ValueRange offsets,
                           llvm::ArrayRef<int64_t> strides,
                           llvm::ArrayRef<int64_t> shape) {
    EmitCopyToSymmetric(operand_idx, tile_to_store, offsets, strides, shape,
                        base_ctx_.xtile_entry_fn.getRank());
  }

  void EmitSync(mlir::Value signal_value) {
    CHECK(initialized_);
    EmitBlockBarrier(builder_, signal_buffers_, device_rank_, signal_value,
                     base_ctx_.world_size, /*signal_slot=*/nullptr,
                     /*signal_stride=*/0, mtx::BarrierMode::kSymmetric,
                     /*emit_local_barrier=*/true);
  }

  ReductionEmitterContext& base_ctx_;
  mlir::PatternRewriter& rewriter_;
  mlir::ImplicitLocOpBuilder builder_;

  ReductionComputationEmitter reduce_computation_emitter_{nullptr};

  mlir::Value block_id_;
  mlir::Value device_rank_;
  mlir::Value signal_value_;
  mlir::TypedValue<mlir::MemRefType> signal_buffers_;
  llvm::SmallVector<OperandState, 2> operand_states_;

  bool initialized_ = false;
};

class AllReduceEmitter : public ReductionEmitter {
 public:
  static mlir::LogicalResult Emit(AllReduceEmitterContext ctx,
                                  mlir::PatternRewriter& rewriter) {
    AllReduceEmitter emitter(ctx, rewriter);
    if (auto result = emitter.Initialize(); !result.ok()) {
      LOG(ERROR) << "Failed to initialize AllReduceEmitter: "
                 << result.message();
      return mlir::failure();
    }
    switch (emitter.ctx_.strategy) {
      case AllReduceStrategy::kOneShot:
        return emitter.EmitOneShot();
      case AllReduceStrategy::kTwoShot:
        return emitter.EmitTwoShot();
      case AllReduceStrategy::kMultimem:
        return emitter.rewriter_.notifyMatchFailure(
            emitter.ctx_.op->getLoc(),
            "Multimem all-reduce is not yet supported for codegeneration.");
    }
  }

 private:
  AllReduceEmitter(AllReduceEmitterContext& ctx,
                   mlir::PatternRewriter& rewriter)
      : ReductionEmitter(ctx, rewriter), ctx_(ctx) {}

  absl::Status Initialize() {
    ABSL_RETURN_IF_ERROR(ReductionEmitter::Initialize(
        /*is_two_shot=*/ctx_.strategy == AllReduceStrategy::kTwoShot,
        /*slots_per_buffer=*/ctx_.strategy == AllReduceStrategy::kOneShot
            ? ctx_.world_size
            : 1));
    subtile_shapes_.reserve(ctx_.operands.size());
    for (int64_t i = 0; i < ctx_.operands.size(); ++i) {
      const ReductionOperandContext& operand = ctx_.operands[i];
      const OperandState& state = operand_states_[i];
      const llvm::ArrayRef<int64_t>& input_tile_shape_dims =
          operand.input_tile.getType().getShape();
      Shape input_tile_shape = ShapeUtil::MakeShapeWithDenseLayout(
          operand.element_type, input_tile_shape_dims, state.layout);
      // Subtile shape for one-shot is the same as the input tile shape.
      llvm::SmallVector<int64_t> subtile_shape(input_tile_shape_dims.begin(),
                                               input_tile_shape_dims.end());
      // For two-shot, divide the tile into num_devices tiles.
      if (ctx_.strategy == AllReduceStrategy::kTwoShot) {
        subtile_shape =
            GreedyPowerOfTwoTiles(input_tile_shape, ctx_.world_size);
        // Make sure subtile shape perfectly divides the input tile shape.
        // Crash Ok. This is an internal precondition which is always expected
        // to be true. Internal tile shape is 2^n / 2^m should be perfectly
        // divisible for n >= m.
        CHECK_EQ(
            Product(input_tile_shape.dimensions()) % Product(subtile_shape), 0)
            << "Input tile shape is not perfectly divisible by subtile shape."
            << "Input tile shape: " << input_tile_shape
            << "Subtile shape: " << absl::StrJoin(subtile_shape, ",");
      }
      subtile_shapes_.push_back(std::move(subtile_shape));
    }
    return absl::OkStatus();
  }

  // Returns the offsets of the sub-tile that the given rank is responsible for.
  // These are local offsets with respect to the tile.
  // For loading from the remote buffer, we need to add the global offsets.
  llvm::SmallVector<mlir::Value> RankToLocalOffsets(
      int64_t operand_idx, mlir::Value rank_idx,
      llvm::ArrayRef<int64_t> tile_dims, llvm::ArrayRef<int64_t> subtile_dims) {
    const OperandState& state = operand_states_[operand_idx];
    int32_t num_dims = tile_dims.size();
    // Calculate the number of subtiles along each dimension
    // e.g., Tile(1, 4, 32) / Subtile(1, 2, 16) -> D = [1, 2, 2]
    // We know that tile_dims[i] is divisible by subtile_dims[i].
    // See precondition during Initialize.
    llvm::SmallVector<int64_t> dimensions(num_dims, 0);
    for (int64_t i = 0; i < num_dims; ++i) {
      dimensions[i] = tile_dims[i] / subtile_dims[i];
    }
    if (!rank_idx.getType().isIndex()) {
      rank_idx = arith::IndexCastOp::create(builder_, builder_.getIndexType(),
                                            rank_idx);
    }
    // Decompose rank_idx based on layout minor-to-major.
    llvm::SmallVector<mlir::Value, 4> offsets(num_dims);
    for (int32_t i = 0; i < num_dims; ++i) {
      int layout_dim = state.layout[i];
      mlir::Value dimension =
          arith::ConstantIndexOp::create(builder_, dimensions[layout_dim]);
      mlir::Value stride =
          arith::ConstantIndexOp::create(builder_, subtile_dims[layout_dim]);
      offsets[layout_dim] = arith::MulIOp::create(
          builder_, stride,
          arith::RemSIOp::create(builder_, rank_idx, dimension));
      rank_idx = arith::DivSIOp::create(builder_, rank_idx, dimension);
    }
    return offsets;
  }

  // Calculates the offsets and shape of the sub-tile that the given rank is
  // responsible for. Only valid for two-shot.
  // Offsets are calculated as input extract + local offsets for supplied rank.
  // Note: The offsets are global offsets ie, from the beginning of the input
  // buffer. So for example if the num_elements is 1024 and the tiles are of
  // size 512 with 2 ranks. For two-shot, each ranks responsibility is 512/2 =
  // 256 per tile. Output shape is always [256]. Offsets are:
  //  - Rank0Tile0: [0]; Rank0Tile1: [512]
  //  - Rank1Tile0: [256]; Rank1Tile1: [768]
  llvm::SmallVector<mlir::Value> CalculateSubtileOffsets(int64_t operand_idx,
                                                         mlir::Value rank_idx) {
    ReductionOperandContext& operand = ctx_.operands[operand_idx];
    auto local_offsets = RankToLocalOffsets(
        operand_idx, rank_idx, operand.input_tile.getType().getShape(),
        subtile_shapes_[operand_idx]);
    // Global offsets
    llvm::SmallVector<mlir::Value> offsets = operand.input_extract.getOffsets();
    for (int i = 0; i < local_offsets.size(); ++i) {
      offsets[i] =
          arith::AddIOp::create(builder_, local_offsets[i], offsets[i]);
    }
    return offsets;
  }

  // Create a tensor of world_size rank_ids and loads it.
  // It then reshapes it to the number of sub-tiles in each dimension.
  //
  // Eg: tensor<0..7> with a tile size of 128,128 and subtile_shape of <32, 64>
  // implies the tensor is reshaped to 4, 2.
  // Then each dimension is broadcast to the subtile shape.
  // so tensor<4, 2> becomes tensor<4, 32, 2, 64>.
  // This is finally reshaped to the tile shape tensor<128, 128>.
  // The finally result is then a tensor of pointers to the remote buffers of
  // each rank. If a load is performed with this tensor, it will gather the
  // first element from the remote buffers of each rank based on the
  // responsibility of each rank.
  //
  // Returns: tensor<tile_shape x !ptr<element_type>>
  xtile::TensorValue CreateTensorOfRemoteBufferPtrs(
      int64_t operand_idx, mlir::RankedTensorType tile_type,
      llvm::ArrayRef<int64_t> subtile_shape, int64_t world_size) {
    const OperandState& state = operand_states_[operand_idx];
    const llvm::ArrayRef<int64_t> tile_shape = tile_type.getShape();
    const auto ptr_to_elem_type = ttir::PointerType::get(
        xtile::MemoryStorageType(state.elem_type), kGlobalAddressSpace);
    mlir::Value zero = arith::ConstantIndexOp::create(builder_, 0);
    // Load the 64-bit addresses from the 1D remote buffer table:
    // tensor<world_size x i64>
    mlir::Value remote_buffers =
        xtile::ExtractTileOp::create(
            builder_,
            mlir::RankedTensorType::get({world_size}, builder_.getI64Type()),
            ctx_.operands[operand_idx].remote_input_buffers,
            /*offsets=*/mlir::ValueRange{zero},
            /*full_tile_shape=*/llvm::ArrayRef<int64_t>{world_size},
            /*strides=*/llvm::ArrayRef<int64_t>{1})
            .getResult();
    // tensor<world_size x !ptr<elem_storage_type>>
    const mlir::RankedTensorType tensor_of_world_size_ptrs =
        mlir::RankedTensorType::get({world_size}, ptr_to_elem_type);
    remote_buffers = ttir::IntToPtrOp::create(
        builder_, tensor_of_world_size_ptrs, remote_buffers,
        {xtile::GetDivisibilityAttr(builder_)});
    mlir::Value buffer_offsets = ttir::SplatOp::create(
        builder_,
        mlir::RankedTensorType::get({world_size}, builder_.getI64Type()),
        state.buffer_offset);
    // Add the buffer_offset to the base of each loaded pointer.
    remote_buffers = ttir::AddPtrOp::create(builder_, tensor_of_world_size_ptrs,
                                            remote_buffers, buffer_offsets);
    // Add a new dimension of size 1 to the tensor of pointers.
    // tensor<world_size x 1 x !ptr<elem_storage_type>>
    remote_buffers =
        ttir::ExpandDimsOp::create(builder_, remote_buffers, /*axis=*/1);
    // Broadcast to RxNumElementsPerRank
    mlir::Type broadcasted_type = mlir::RankedTensorType::get(
        {world_size, Product(subtile_shape)}, ptr_to_elem_type);
    remote_buffers =
        ttir::BroadcastOp::create(builder_, broadcasted_type, remote_buffers);
    llvm::SmallVector<int64_t> physical_shape(tile_shape.size(), 0);
    bool requires_transpose = false;
    for (int i = 0; i < tile_shape.size(); ++i) {
      const auto idx = state.layout[state.layout.size() - i - 1];
      physical_shape[i] = tile_shape[idx];
      if (state.layout[i] != state.layout.size() - 1 - i) {
        requires_transpose = true;
      }
    }
    // Reshape to tile shape.
    remote_buffers = ttir::ReshapeOp::create(
        builder_, mlir::RankedTensorType::get(physical_shape, ptr_to_elem_type),
        remote_buffers);
    if (requires_transpose) {
      llvm::SmallVector<int32_t> permutation(state.layout.size());
      for (int i = 0; i < state.layout.size(); ++i) {
        permutation[state.layout[i]] = state.layout.size() - 1 - i;
      }
      remote_buffers = ttir::TransOp::create(
          builder_, mlir::RankedTensorType::get(tile_shape, ptr_to_elem_type),
          remote_buffers, permutation);
    }
    return mlir::cast<xtile::TensorValue>(remote_buffers);
  }

  // Emits instructions to load a tile from the remote buffers of all ranks
  // based on the responsibility of each rank.
  // So for a tile of size T with R ranks, each rank will be responsible for
  // T / R elements.
  // This method will arrange the pointers to size T such that
  // first T/R elements point to rank 0, next T/R elements point to rank 1, etc.
  // For each dimension.
  // And then perform a tensor<Tx!ptr<elem_type>> gathered load.
  absl::StatusOr<xtile::TensorValue> EmitGatherLoad(int64_t operand_idx) {
    ReductionOperandContext& operand = ctx_.operands[operand_idx];
    const OperandState& state = operand_states_[operand_idx];
    mlir::RankedTensorType tile_type = operand.input_tile.getType();
    const mlir::ArrayRef<int64_t> tile_shape = tile_type.getShape();
    // tensor<tile_shape x !ptr<elem_storage_type>>
    // Each pointer within subtile i points to data in the remote buffer of
    // rank i.
    xtile::TensorValue remote_buffer_tensor = CreateTensorOfRemoteBufferPtrs(
        operand_idx, tile_type, subtile_shapes_[operand_idx], ctx_.world_size);
    auto [final_ptrs, mask] = triton::CreateTensorOfPointersAndMask(
        builder_,              //
        remote_buffer_tensor,  // The tensor of rank-specific base pointers
        operand.non_tiled_input_shape,             // The full global shape
        state.layout,                              //
        operand.input_extract.getOffsets(),        // The global base offsets
        operand.input_extract.getFullTileShape(),  //
        operand.input_extract.getStrides(),
        /*reduced_dims=*/{},  // Not reducing for gather
        tile_shape);
    auto gathered_tile = mlir::cast<xtile::TensorValue>(
        ttir::LoadOp::create(builder_,                 //
                             final_ptrs,               //
                             mask,                     //
                             /*other=*/mlir::Value(),  //
                             /*isVolatile=*/false)
            .getResult());
    return xtile::UnpackFromMemoryStorage(builder_, builder_.getLoc(),
                                          gathered_tile, state.elem_type);
  }

  mlir::LogicalResult EmitOneShot() {
    CHECK(initialized_);
    const int64_t num_operands = ctx_.operands.size();
    mlir::Value local_rank = ctx_.xtile_entry_fn.getRank();
    mlir::Value local_rank_i64 =
        arith::ExtUIOp::create(builder_, builder_.getI64Type(), device_rank_);
    mlir::Value world_size_i32 = arith::ConstantOp::create(
        builder_,
        builder_.getI32IntegerAttr(static_cast<int32_t>(ctx_.world_size)));

    // 1. Push phase: write local tiles to slot `local_rank` of every rank's
    // symmetric buffer (remote peers in rotated order, then local rank).
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      mlir::ValueRange offsets = operand.input_extract.getOffsets();
      llvm::ArrayRef<int64_t> strides = operand.input_extract.getStrides();
      llvm::ArrayRef<int64_t> shape = operand.input_tile.getType().getShape();
      const int64_t slot_stride =
          AlignedElementsPerBuffer(operand.num_elements, operand.element_type);
      mlir::Value write_offset = arith::AddIOp::create(
          builder_, operand_states_[i].buffer_offset,
          arith::MulIOp::create(
              builder_, local_rank_i64,
              arith::ConstantOp::create(
                  builder_, builder_.getI64IntegerAttr(slot_stride))));
      auto push_to = [&](mlir::Value dst_rank) {
        xtile::InsertTileOp::create(
            builder_, operand.input_tile,
            GetRemoteBufferMemref(i, dst_rank, write_offset), offsets, shape,
            strides);
      };
      for (int32_t step = 1; step < ctx_.world_size; ++step) {
        mlir::Value sum = arith::AddIOp::create(
            builder_, device_rank_,
            arith::ConstantOp::create(builder_,
                                      builder_.getI32IntegerAttr(step)));
        push_to(arith::RemUIOp::create(builder_, sum, world_size_i32));
      }
      push_to(local_rank);
    }

    // 2. Synchronization phase: wait for all ranks to complete their pushes.
    EmitSync(signal_value_);

    // 3. Reduce phase: load tiles from all slots of this rank's local
    // symmetric buffer and reduce them in rank order.
    llvm::SmallVector<mlir::Value, 2> results;
    results.reserve(num_operands);
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      mlir::ValueRange offsets = operand.input_extract.getOffsets();
      llvm::ArrayRef<int64_t> strides = operand.input_extract.getStrides();
      llvm::ArrayRef<int64_t> shape = operand.input_tile.getType().getShape();
      const int64_t slot_stride =
          AlignedElementsPerBuffer(operand.num_elements, operand.element_type);
      auto load_slot = [&](int32_t src_rank) -> xtile::TensorValue {
        mlir::Value offset = operand_states_[i].buffer_offset;
        if (src_rank > 0) {
          offset = arith::AddIOp::create(
              builder_, offset,
              arith::ConstantOp::create(
                  builder_, builder_.getI64IntegerAttr(
                                static_cast<int64_t>(src_rank) * slot_stride)));
        }
        return LoadTileFromBuffer(i,
                                  GetRemoteBufferMemref(i, local_rank, offset),
                                  offsets, strides, shape);
      };
      xtile::TensorValue accumulator = load_slot(0);
      for (int32_t rank = 1; rank < ctx_.world_size; ++rank) {
        accumulator =
            reduce_computation_emitter_(builder_, accumulator, load_slot(rank));
      }
      results.push_back(accumulator);
    }
    rewriter_.replaceOp(ctx_.op, results);
    return mlir::success();
  }

  mlir::LogicalResult EmitTwoShot() {
    CHECK(initialized_);
    const int64_t num_operands = ctx_.operands.size();
    // 1. CopyPhase: Local tiles to the symmetric buffers for the current
    // device.
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      EmitCopyToSymmetric(i, operand.input_tile,
                          operand.input_extract.getOffsets(),
                          operand.input_extract.getStrides(),
                          operand.input_tile.getType().getShape());
    }
    // 2. Shot1: Wait for all ranks to complete the copy.
    EmitSync(signal_value_);
    // 3. Reduce phase:
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      llvm::ArrayRef<int64_t> strides = operand.input_extract.getStrides();
      // 3.1 Accumulate what each rank is responsible for.
      llvm::SmallVector<mlir::Value> self_offsets =
          CalculateSubtileOffsets(i, ctx_.xtile_entry_fn.getRank());
      xtile::TensorValue accumulator =
          LoadTileForRank(i, 0, self_offsets, strides, subtile_shapes_[i]);
      for (int rank = 1; rank < ctx_.world_size; ++rank) {
        xtile::TensorValue next_tile =
            LoadTileForRank(i, rank, self_offsets, strides, subtile_shapes_[i]);
        accumulator =
            reduce_computation_emitter_(builder_, accumulator, next_tile);
      }
      // 3.2 Copy reduced sub-tile back to local rank's remote buffer.
      EmitCopyToSymmetric(i, accumulator, self_offsets, strides,
                          subtile_shapes_[i]);
    }
    // 4. Shot2: Wait for all ranks to complete the reduce.
    mlir::Value next_signal_value = arith::AddIOp::create(
        builder_, signal_value_,
        arith::ConstantOp::create(builder_, builder_.getI32Type(),
                                  builder_.getI32IntegerAttr(1)));
    EmitSync(next_signal_value);
    // 5. Gather from all ranks to output tiles.
    llvm::SmallVector<mlir::Value, 2> results;
    results.reserve(num_operands);
    for (int64_t i = 0; i < num_operands; ++i) {
      absl::StatusOr<xtile::TensorValue> gathered_tensor = EmitGatherLoad(i);
      if (!gathered_tensor.ok()) {
        return rewriter_.notifyMatchFailure(
            ctx_.op, absl::StrCat("Failed to emit gathered load: ",
                                  gathered_tensor.status().message()));
      }
      results.push_back(gathered_tensor.value());
    }
    rewriter_.replaceOp(ctx_.op, results);
    return mlir::success();
  }

  AllReduceEmitterContext& ctx_;
  // Calculated per-operand sub-tile shapes for the all reduce.
  // For 1-shot this is the same as the tile shape. Since each rank operates on
  // the entire tile.
  // For 2-shot: The sub-tile is the tile shape divided by the
  // number of devices. Since tile shape is a power of 2 and the number of
  // devices is a power of 2, the sub-tile shape will also be a power of 2 and
  // consequently work with the tiling infra.
  llvm::SmallVector<llvm::SmallVector<int64_t>, 2> subtile_shapes_;
};

class ReduceScatterEmitter : public ReductionEmitter {
 public:
  static mlir::LogicalResult Emit(ReduceScatterEmitterContext ctx,
                                  mlir::PatternRewriter& rewriter) {
    ReduceScatterEmitter emitter(ctx, rewriter);
    if (auto result = emitter.Initialize(); !result.ok()) {
      LOG(ERROR) << "Failed to initialize ReduceScatterEmitter: "
                 << result.message();
      return mlir::failure();
    }
    return emitter.EmitImpl();
  }

 private:
  ReduceScatterEmitter(ReduceScatterEmitterContext& ctx,
                       mlir::PatternRewriter& rewriter)
      : ReductionEmitter(ctx, rewriter), ctx_(ctx) {}

  // Returns the tile's offset along `scatter_dimension` within `copy_rank`'s
  // input shard (`input_offset - copy_rank * per_rank_size`).
  mlir::Value CalculateIntraRankOffset(const ReductionOperandContext& operand,
                                       mlir::Value copy_rank,
                                       mlir::Value per_rank_size) {
    xtile::ExtractTileOp input_extract = operand.input_extract;
    mlir::Value copy_rank_offset =
        arith::MulIOp::create(builder_, copy_rank, per_rank_size);
    return arith::SubIOp::create(
        builder_, input_extract.getOffsets()[ctx_.scatter_dimension],
        copy_rank_offset);
  }

  // Calculates the destination offsets in `copy_rank`'s symmetric buffer at
  // slot `local_rank`.
  llvm::SmallVector<mlir::Value> CalculatePushOffsets(
      const ReductionOperandContext& operand, mlir::Value local_rank,
      mlir::Value copy_rank) {
    xtile::ExtractTileOp input_extract = operand.input_extract;
    llvm::SmallVector<mlir::Value> offsets = input_extract.getOffsets();
    mlir::Value per_rank_size =
        arith::ConstantIndexOp::create(builder_, operand.per_rank_size);
    mlir::Value intra_rank_offset =
        CalculateIntraRankOffset(operand, copy_rank, per_rank_size);
    mlir::Value local_rank_offset =
        arith::MulIOp::create(builder_, local_rank, per_rank_size);
    offsets[ctx_.scatter_dimension] =
        arith::AddIOp::create(builder_, local_rank_offset, intra_rank_offset);
    return offsets;
  }

  // Calculates the base offsets of the output sub-tile within slot 0 of the
  // local symmetric buffer (slot `rank` adds `rank * per_rank_size` along
  // `scatter_dimension`).
  llvm::SmallVector<mlir::Value> CalculateReduceBaseOffsets(
      const ReductionOperandContext& operand, mlir::Value copy_rank) {
    const int64_t scatter_dim = ctx_.scatter_dimension;
    xtile::ExtractTileOp input_extract = operand.input_extract;
    llvm::SmallVector<mlir::Value> offsets = input_extract.getOffsets();
    mlir::Value per_rank_size =
        arith::ConstantIndexOp::create(builder_, operand.per_rank_size);
    mlir::Value intra_rank_offset =
        CalculateIntraRankOffset(operand, copy_rank, per_rank_size);
    mlir::Value subtile_size = arith::ConstantIndexOp::create(
        builder_, operand.output_tile_shape[scatter_dim]);
    mlir::Value subtile_offset =
        arith::MulIOp::create(builder_, copy_rank, subtile_size);
    offsets[scatter_dim] =
        arith::AddIOp::create(builder_, intra_rank_offset, subtile_offset);
    return offsets;
  }

  // Push-based one-shot reduce-scatter.
  //
  // The input is [world_size * shard_size, ...] and the output is
  // [shard_size, ...] (scatter dimension `d`). The tiling guarantees that the
  // input tile of every program (`output_tile[d] * world_size` rows starting at
  // `output_offset[d] * world_size`) lies within a single shard, so program
  // `pid` produces a tile destined to exactly one rank (`copy_rank =
  // pid / signal_stride`).
  //   1. Push phase: every program pushes its local input tile (from shard
  //      `copy_rank`) into slot `local_rank` of peer `copy_rank`'s symmetric
  //      buffer.
  //   2. Sync phase: a producer-symmetric block barrier. Every program signals
  //      its own slot, and waits only for the (unique) program on every peer
  //      that pushed the input tile this program reduces.
  //   3. Reduce phase: read the pushed tiles from all `world_size` slots of
  //      this rank's local symmetric buffer and reduce them in rank order.
  mlir::LogicalResult EmitImpl() {
    CHECK(initialized_);
    const int64_t scatter_dim = ctx_.scatter_dimension;
    const int64_t num_operands = ctx_.operands.size();

    mlir::Value signal_slot = arith::DivUIOp::create(
        builder_, block_id_,
        arith::ConstantOp::create(
            builder_, builder_.getI32IntegerAttr(
                          static_cast<int32_t>(ctx_.signal_stride))));
    mlir::Value local_rank = ctx_.xtile_entry_fn.getRank();
    mlir::Value copy_rank = arith::IndexCastOp::create(
        builder_, builder_.getIndexType(), signal_slot);

    // 1. Push phase: push local input tiles to peer `copy_rank`'s symmetric
    // buffers at slot `local_rank`.
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      llvm::SmallVector<mlir::Value> push_offsets =
          CalculatePushOffsets(operand, local_rank, copy_rank);
      EmitCopyToSymmetric(i, operand.input_tile, push_offsets,
                          operand.input_extract.getStrides(),
                          operand.input_tile.getType().getShape(), copy_rank);
    }

    // 2. Synchronization phase: wait for the producers of our input tiles.
    EmitBlockBarrier(builder_, signal_buffers_, device_rank_, signal_value_,
                     ctx_.world_size, signal_slot, ctx_.signal_stride,
                     mtx::BarrierMode::kProducerSymmetric,
                     /*emit_local_barrier=*/true);

    // 3. Reduce phase: read this rank's output tiles from the local symmetric
    // buffer and reduce across all sender ranks.
    //
    // Each block pushes one input tile (step 1) and writes one output tile.
    // The input tile is R (world_size) times the output tile. Example with
    // R = 2, input f32[16] -> output f32[8] and two blocks, on rank 0:
    //   block 0: pushes input 0..8 (to rank 0). Writes output 0..4.
    //   block 1: pushes input 8..16 (to rank 1). Writes output 4..8.
    llvm::SmallVector<mlir::Value, 2> results;
    results.reserve(num_operands);
    for (int64_t i = 0; i < num_operands; ++i) {
      ReductionOperandContext& operand = ctx_.operands[i];
      llvm::SmallVector<mlir::Value> reduce_offsets =
          CalculateReduceBaseOffsets(operand, copy_rank);
      mlir::Value base_scatter_offset = reduce_offsets[scatter_dim];
      llvm::ArrayRef<int64_t> strides = operand.input_extract.getStrides();
      mlir::TypedValue<mlir::MemRefType> local_memref =
          GetRemoteBufferMemref(i, local_rank);
      // Accumulate in the element type (rounding after every step) to match the
      // numerics of NCCL and the Triton all-reduce kernel.
      auto load = [&](int32_t rank) -> xtile::TensorValue {
        if (rank > 0) {
          reduce_offsets[scatter_dim] =
              arith::AddIOp::create(builder_, base_scatter_offset,
                                    arith::ConstantIndexOp::create(
                                        builder_, static_cast<int64_t>(rank) *
                                                      operand.per_rank_size));
        }
        return LoadTileFromBuffer(i, local_memref, reduce_offsets, strides,
                                  operand.output_tile_shape);
      };
      xtile::TensorValue accumulator = load(0);
      for (int32_t rank = 1; rank < ctx_.world_size; ++rank) {
        accumulator =
            reduce_computation_emitter_(builder_, accumulator, load(rank));
      }
      results.push_back(accumulator);
    }
    rewriter_.replaceOp(ctx_.op, results);
    return mlir::success();
  }

  ReduceScatterEmitterContext& ctx_;
};

BlockLevelFusionConfig CreateBlockLevelFusionConfig(
    int64_t num_warps,
    absl::Span<const llvm::SmallVector<int64_t>> output_tiles) {
  BlockLevelFusionConfig config;
  config.set_num_warps(num_warps);
  config.set_num_ctas(1);    // No block-level clustering.
  config.set_num_stages(1);  // No pipelining of loops.
  for (const llvm::SmallVector<int64_t>& tile_sizes : output_tiles) {
    config.add_output_tiles()->mutable_sizes()->Assign(tile_sizes.begin(),
                                                       tile_sizes.end());
  }
  return config;
}

BlockLevelFusionConfig CreateBlockLevelFusionConfig(
    int64_t num_warps, const llvm::SmallVector<int64_t>& tile_sizes) {
  return CreateBlockLevelFusionConfig(
      num_warps, absl::MakeConstSpan(&tile_sizes, /*size=*/1));
}

absl::StatusOr<BlockLevelFusionConfig> GetBlockLevelConfigForAllReduce(
    const GpuTopology& gpu_topology, const HloAllReduceInstruction* instr,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(const AllReduceInfo all_reduce_info,
                   BuildAllReduceInfo(/*is_multimem_enabled=*/false,
                                      gpu_topology, instr, device_assignment));

  const int64_t elements_per_warp =
      WarpSize(gpu_topology.gpu_target_config().device_description) *
      se::gpu::kNumElementsPerThread;
  const int64_t elements_per_rank =
      all_reduce_info.num_elements /
      (all_reduce_info.all_reduce_strategy == AllReduceStrategy::kTwoShot
           ? all_reduce_info.num_devices
           : 1);
  const int64_t total_warps = CeilOfRatio(elements_per_rank, elements_per_warp);
  const int64_t num_warps =
      std::min<int64_t>(kMaxCollectiveWarpsPerBlock,
                        llvm::bit_ceil(static_cast<uint64_t>(total_warps)));
  const int64_t num_blocks =
      std::min(kAllReduceMaxBlocksPerGrid, CeilOfRatio(total_warps, num_warps));

  llvm::SmallVector<int64_t> tile_sizes =
      GreedyPowerOfTwoTiles(instr->shape(), num_blocks);
  const int64_t linear_tile_size = Product(tile_sizes);
  if (all_reduce_info.all_reduce_strategy == AllReduceStrategy::kTwoShot &&
      linear_tile_size % all_reduce_info.num_devices != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Two-shot all-reduce linear_tile_size(%d) %% num_devices(%d) != 0. "
        "Codegen will not be supported.",
        linear_tile_size, all_reduce_info.num_devices));
  }

  return CreateBlockLevelFusionConfig(num_warps, tile_sizes);
}

absl::StatusOr<BlockLevelFusionConfig> GetBlockLevelConfigForAllGather(
    const GpuTopology& gpu_topology, const HloAllGatherInstruction* instr,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(const AllGatherInfo all_gather_info,
                   BuildAllGatherInfo(gpu_topology, instr, device_assignment));
  return CreateBlockLevelFusionConfig(all_gather_info.num_warps,
                                      all_gather_info.output_tiles);
}

absl::StatusOr<BlockLevelFusionConfig> GetBlockLevelConfigForReduceScatter(
    const GpuTopology& gpu_topology, const HloReduceScatterInstruction* instr,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(
      const ReduceScatterInfo reduce_scatter_info,
      BuildReduceScatterInfo(gpu_topology, instr, device_assignment));

  const int64_t num_devices = reduce_scatter_info.num_devices;
  const int64_t elements_per_warp =
      WarpSize(gpu_topology.gpu_target_config().device_description) *
      se::gpu::kNumElementsPerThread;
  const int64_t elements_per_rank_tile =
      CeilOfRatio(reduce_scatter_info.num_output_elements, num_devices);
  const int64_t warps_per_rank_tile =
      CeilOfRatio(elements_per_rank_tile, elements_per_warp);
  const int64_t num_warps = std::min<int64_t>(
      kMaxCollectiveWarpsPerBlock,
      llvm::bit_ceil(static_cast<uint64_t>(warps_per_rank_tile)));
  const int64_t blocks_per_rank_tile =
      CeilOfRatio(warps_per_rank_tile, num_warps);
  const int64_t num_blocks =
      std::min(kReduceScatterMaxBlocksPerGrid,
               num_devices * static_cast<int64_t>(llvm::bit_floor(
                                 static_cast<uint64_t>(blocks_per_rank_tile))));

  ABSL_ASSIGN_OR_RETURN(std::vector<llvm::SmallVector<int64_t>> output_tiles,
                   GetCollectiveOutputTiles(*instr, instr->scatter_dimension(),
                                            num_devices, num_blocks));
  return CreateBlockLevelFusionConfig(num_warps, output_tiles);
}

absl::StatusOr<BlockLevelFusionConfig> GetBlockLevelConfigForAllToAll(
    const GpuTopology& gpu_topology, const HloAllToAllInstruction* instr,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(const AllToAllInfo all_to_all_info,
                   BuildAllToAllInfo(gpu_topology, instr, device_assignment));

  const int64_t num_devices = all_to_all_info.num_devices;
  const int64_t elements_per_warp =
      WarpSize(gpu_topology.gpu_target_config().device_description) *
      se::gpu::kNumElementsPerThread;
  const int64_t elements_per_rank =
      CeilOfRatio(all_to_all_info.num_elements, num_devices);
  const int64_t warps_per_rank =
      CeilOfRatio(elements_per_rank, elements_per_warp);
  const int64_t num_warps =
      std::min<int64_t>(kMaxCollectiveWarpsPerBlock,
                        llvm::bit_ceil(static_cast<uint64_t>(warps_per_rank)));
  const int64_t blocks_per_rank = CeilOfRatio(warps_per_rank, num_warps);
  const int64_t num_blocks =
      std::min(kAllToAllMaxBlocksPerGrid, num_devices * blocks_per_rank);

  const Shape& output_shape = instr->shape();
  const int64_t split_dim = *instr->split_dimension();
  const int64_t per_rank_size =
      output_shape.dimensions(split_dim) / num_devices;
  Shape per_rank_shape = output_shape;
  per_rank_shape.set_dimensions(split_dim, per_rank_size);
  llvm::SmallVector<int64_t> tile_sizes = GreedyPowerOfTwoTiles(
      per_rank_shape, std::max<int32_t>(1, num_blocks / num_devices));

  return CreateBlockLevelFusionConfig(num_warps, tile_sizes);
}

// Per-operand state of a one-shot all-gather rewrite.
struct AllGatherOperandContext {
  xtile::ExtractTileOp input_extract;
  // Local input buffer read by `input_extract`.
  mlir::TypedValue<mlir::MemRefType> input_buffer;
  // 1D i64 memref table of the gathered parameter's per-rank remote buffers.
  mlir::Value remote_buffers_arg;
  PrimitiveType element_type = PrimitiveType::PRIMITIVE_TYPE_INVALID;
  llvm::ArrayRef<int64_t> per_rank_shape;
  llvm::ArrayRef<int64_t> tile_sizes;
};

struct AllGatherRewriteContext {
  mlir::stablehlo::AllGatherOp op;
  xtile::EntryFuncOp entry_func;
  llvm::SmallVector<AllGatherOperandContext, 2> operands;
  mlir::TypedValue<mlir::MemRefType> signal_buffers_arg;
  int64_t world_size = 0;
  int64_t gather_dim = 0;
  // Number of consecutive programs that read from the same peer. See
  // EmitPeerReplicaId.
  int64_t signal_stride = 0;
  bool is_two_shot = false;
};

// Returns the number of programs needed to cover one rank's slice of an
// operand, i.e. the product of the per-dimension tile counts.
int64_t ProgramsPerRank(const AllGatherOperandContext& operand) {
  int64_t programs = 1;
  for (auto [dim_size, tile_size] :
       llvm::zip(operand.per_rank_shape, operand.tile_sizes)) {
    programs *= xla::CeilOfRatio(dim_size, tile_size);
  }
  return programs;
}

absl::StatusOr<AllGatherOperandContext> BuildAllGatherOperandContext(
    mlir::stablehlo::AllGatherOp op, int64_t operand_index,
    xtile::EntryFuncOp entry_func, mlir::ValueRange remote_buffers,
    int64_t gather_dim) {
  ABSL_ASSIGN_OR_RETURN(
      CollectiveOperandExtractInfo operand_info,
      ExtractCollectiveOperand(op.getOperand(operand_index), operand_index,
                               "AllGather", entry_func, remote_buffers));
  AllGatherOperandContext ctx;
  ctx.input_extract = operand_info.input_extract;
  ctx.input_buffer = operand_info.input_buffer;
  ctx.remote_buffers_arg = operand_info.remote_buffers_arg;
  ctx.element_type = operand_info.element_type;
  ctx.per_rank_shape = ctx.input_buffer.getType().getShape();
  ctx.tile_sizes = ctx.input_extract.getFullTileShape();

  // Every tile must be gathered from a single rank (see EmitPeerReplicaId).
  const int64_t per_rank_size = ctx.per_rank_shape[gather_dim];
  const int64_t tile_size = ctx.tile_sizes[gather_dim];
  if (per_rank_size % tile_size != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "AllGather tile size (%d) must divide the per-rank size (%d) along the "
        "gather dimension.",
        tile_size, per_rank_size));
  }
  return ctx;
}

absl::StatusOr<AllGatherRewriteContext> BuildAllGatherContext(
    mlir::stablehlo::AllGatherOp op) {
  if (op.getOperands().empty()) {
    return absl::InvalidArgumentError(
        "AllGather op must have at least one operand.");
  }
  auto entry_func = op->getParentOfType<xtile::EntryFuncOp>();
  if (!entry_func) {
    return absl::InvalidArgumentError(
        "AllGather op must be in an XTile entry function.");
  }
  if (!entry_func.getHasRank()) {
    return absl::InvalidArgumentError(
        "AllGather entry function must have signal buffer and rank arguments.");
  }
  // The peer rank is derived from the program id (see EmitPeerReplicaId). This
  // requires one tile per program, i.e. no tile loop around the op.
  if (op->getParentOp() != entry_func.getOperation()) {
    return absl::InvalidArgumentError(
        "AllGather op must be directly nested in the XTile entry function.");
  }

  ABSL_ASSIGN_OR_RETURN(auto replica_groups,
                   xla::ConvertReplicaGroups(op.getReplicaGroups(), op));
  const int64_t world_size = replica_groups->num_devices_per_group();
  if (world_size <= 0) {
    return absl::InvalidArgumentError("AllGather world_size must be positive.");
  }
  if (entry_func.getSignalBuffer().getType().getDimSize(0) != world_size) {
    return absl::InvalidArgumentError(
        "AllGather signal buffer size must match world_size.");
  }

  AllGatherRewriteContext ctx;
  ctx.op = op;
  ctx.entry_func = entry_func;
  ctx.world_size = world_size;
  ctx.gather_dim = op.getAllGatherDim();
  ctx.signal_buffers_arg = entry_func.getSignalBuffer();
  ctx.is_two_shot =
      xtile::GetCollectiveStrategy(op) == xtile::CollectiveStrategy::kTwoShot;

  if (ctx.is_two_shot) {
    if (!entry_func.getScratchBuffers().empty()) {
      return absl::InvalidArgumentError(
          "Two-shot AllGather EntryFuncOp must not have scratch buffers.");
    }
    if (op.getOperandTypes() != op.getResultTypes()) {
      return absl::InvalidArgumentError(
          "Two-shot AllGather operand types must match result types.");
    }
    // `fusion_emitter.cc` attaches `xla.range = [0, num_pids - 1]` to the
    // entry function's program id argument.
    std::optional<Interval> pid_range =
        xla::GetRange(entry_func.getProgramId());
    if (!pid_range.has_value() || pid_range->lower != 0 ||
        pid_range->upper < 0 ||
        pid_range->upper >= std::numeric_limits<int32_t>::max()) {
      return absl::InvalidArgumentError(
          "Two-shot AllGather EntryFuncOp program id must have a valid [0, "
          "N-1] i32 xla.range attribute.");
    }
    const int64_t num_programs = pid_range->upper + 1;
    if (num_programs % world_size != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Two-shot AllGather program count (%d) must be divisible by "
          "world_size (%d).",
          num_programs, world_size));
    }
    ctx.signal_stride = num_programs / world_size;
    return ctx;
  }

  mlir::ValueRange remote_buffers = entry_func.getScratchBuffers();
  if (remote_buffers.size() < op.getNumOperands() ||
      entry_func.getInputOutputBuffers().size() <= remote_buffers.size()) {
    return absl::InvalidArgumentError(
        "EntryFuncOp must have parameter/output I/O buffers and one scratch "
        "buffer per fusion parameter.");
  }
  for (int64_t i = 0; i < op.getNumOperands(); ++i) {
    ABSL_ASSIGN_OR_RETURN(AllGatherOperandContext operand,
                     BuildAllGatherOperandContext(
                         op, i, entry_func, remote_buffers, ctx.gather_dim));
    ctx.operands.push_back(std::move(operand));
  }

  if (op.getNumOperands() == 1) {
    // Single operand: programs enumerate the output tiles in row-major order,
    // so `signal_stride` consecutive programs cover one rank's slice along
    // `gather_dim`.
    const AllGatherOperandContext& operand = ctx.operands.front();
    ctx.signal_stride = operand.per_rank_shape[ctx.gather_dim] /
                        operand.tile_sizes[ctx.gather_dim];
    for (int64_t j = ctx.gather_dim + 1;
         j < static_cast<int64_t>(operand.per_rank_shape.size()); ++j) {
      ctx.signal_stride *=
          xla::CeilOfRatio(operand.per_rank_shape[j], operand.tile_sizes[j]);
    }
    return ctx;
  }

  // Each program handles one peer's tile. `signal_stride` is the max number of
  // programs per peer across operands; the barrier and `EmitPeerReplicaId` step
  // by `signal_stride` to find which peer a program belongs to.
  int64_t signal_stride = 0;
  for (const AllGatherOperandContext& operand : ctx.operands) {
    signal_stride = std::max(signal_stride, ProgramsPerRank(operand));
  }
  ctx.signal_stride = signal_stride;
  return ctx;
}

// Returns the peer rank assigned to `block_id`. Each run of `signal_stride`
// consecutive programs covers one peer rank's slice (wrapping modulo
// `world_size`), matching `signal_stride` and the pairwise barrier.
template <typename ContextT>
mlir::Value EmitPeerReplicaId(mlir::ImplicitLocOpBuilder& b,
                              const ContextT& ctx, mlir::Value block_id) {
  mlir::Value stride_op = arith::ConstantOp::create(
      b, b.getI32IntegerAttr(static_cast<int32_t>(ctx.signal_stride)));
  mlir::Value world_size_op = arith::ConstantOp::create(
      b, b.getI32IntegerAttr(static_cast<int32_t>(ctx.world_size)));
  mlir::Value tile_group = arith::DivUIOp::create(b, block_id, stride_op);
  return arith::RemUIOp::create(b, tile_group, world_size_op);
}

// Returns the active slot of `rank`'s remote buffer as a memref with the type
// of the local input buffer.
template <typename ContextT>
mlir::Value EmitRemoteBufferMemref(mlir::ImplicitLocOpBuilder& b,
                                   const ContextT& ctx, mlir::Value rank,
                                   mlir::Value buffer_offset) {
  return EmitRemoteBufferMemref(b, ctx.input_buffer.getType(),
                                ctx.remote_buffers_arg, rank, buffer_offset);
}

// Each rank's scratch buffer is split into `world_size` equal slots, one per
// sender rank: `[slot_0 | slot_1 | ... | slot_{world_size-1}]`.
// Returns a memref for `src_rank`'s slot inside `dst_rank`'s scratch buffer
// (e.g., `dst_rank=2, src_rank=0` is where rank 0 writes its data on GPU 2).
mlir::Value EmitRemoteBufferMemref(mlir::ImplicitLocOpBuilder& b,
                                   const AllGatherOperandContext& operand,
                                   mlir::Value dst_rank, mlir::Value src_rank,
                                   mlir::Value buffer_index,
                                   int64_t world_size) {
  const int64_t per_rank_elements = Product(operand.per_rank_shape);
  mlir::Value double_buf_offset = EmitDoubleBufferOffsetFromIndex(
      b, buffer_index, per_rank_elements * world_size, operand.element_type);
  mlir::Value src_rank_i64 =
      arith::ExtUIOp::create(b, b.getI64Type(), src_rank);
  mlir::Value per_rank_elements_val = arith::ConstantOp::create(
      b, b.getI64Type(), b.getI64IntegerAttr(per_rank_elements));
  mlir::Value slot_offset =
      arith::MulIOp::create(b, src_rank_i64, per_rank_elements_val);
  mlir::Value total_offset =
      arith::AddIOp::create(b, double_buf_offset, slot_offset);
  return EmitRemoteBufferMemref(b, operand, dst_rank, total_offset);
}

// Writes our local tile of `operand` into `dst_rank`'s scratch buffer at our
// own slot (`src_rank`).
void CopyTileToScratch(mlir::ImplicitLocOpBuilder& b,
                       const AllGatherOperandContext& operand,
                       mlir::ValueRange offsets,
                       llvm::ArrayRef<int64_t> strides, mlir::Value src_rank,
                       mlir::Value dst_rank, mlir::Value buffer_index,
                       int64_t world_size) {
  auto tile_tensor_type = mlir::RankedTensorType::get(
      operand.tile_sizes, operand.input_buffer.getType().getElementType());
  auto tile =
      xtile::ExtractTileOp::create(b, tile_tensor_type, operand.input_buffer,
                                   offsets, operand.tile_sizes, strides);
  mlir::Value scratch_slot = EmitRemoteBufferMemref(
      b, operand, dst_rank, src_rank, buffer_index, world_size);
  xtile::InsertTileOp::create(b, tile, scratch_slot, offsets,
                              operand.tile_sizes, strides);
}

// Reads the tile that `src_rank` wrote into our own local scratch buffer
// (`dst_rank=own_rank`, `src_rank=peer_rank`).
mlir::Value EmitPullTileFromPeer(mlir::ImplicitLocOpBuilder& b,
                                 const AllGatherOperandContext& operand,
                                 mlir::RankedTensorType tile_type,
                                 mlir::ValueRange offsets,
                                 llvm::ArrayRef<int64_t> strides,
                                 mlir::Value own_rank, mlir::Value src_rank,
                                 mlir::Value buffer_index, int64_t world_size) {
  mlir::Value own_scratch_slot = EmitRemoteBufferMemref(
      b, operand, /*dst_rank=*/own_rank, src_rank, buffer_index, world_size);
  return xtile::ExtractTileOp::create(b, tile_type, own_scratch_slot, offsets,
                                      operand.tile_sizes, strides)
      .getResult();
}

struct AllToAllRewriteContext {
  mlir::stablehlo::AllToAllOp op;
  xtile::EntryFuncOp entry_func;
  xtile::ExtractTileOp input_extract;
  // Local input buffer read by `input_extract`.
  mlir::TypedValue<mlir::MemRefType> input_buffer;
  mlir::TypedValue<mlir::MemRefType> signal_buffers_arg;
  // 1D i64 memref table of the per-rank remote scratch buffers.
  mlir::Value remote_buffers_arg;
  int64_t world_size = 0;
  int64_t split_dim = 0;
  int64_t shard_size = 0;
  int64_t signal_stride = 0;
  AllToAllStrategy strategy = AllToAllStrategy::kOneShot;
  PrimitiveType element_type = PrimitiveType::PRIMITIVE_TYPE_INVALID;
  llvm::ArrayRef<int64_t> input_shape;
  llvm::ArrayRef<int64_t> tile_sizes;
};

absl::StatusOr<AllToAllRewriteContext> BuildAllToAllContext(
    mlir::stablehlo::AllToAllOp op) {
  if (op.getOperands().size() != 1) {
    return absl::InvalidArgumentError(
        "AllToAll op must have exactly one operand.");
  }
  if (op.getSplitDimension() != op.getConcatDimension()) {
    return absl::InvalidArgumentError(
        "AllToAll op split_dimension must equal concat_dimension.");
  }
  auto entry_func = op->getParentOfType<xtile::EntryFuncOp>();
  if (!entry_func) {
    return absl::InvalidArgumentError(
        "AllToAll op must be in an XTile entry function.");
  }
  if (!entry_func.getHasRank()) {
    return absl::InvalidArgumentError(
        "AllToAll entry function must have signal buffer and rank arguments.");
  }
  if (op->getParentOp() != entry_func.getOperation()) {
    return absl::InvalidArgumentError(
        "AllToAll op must be directly nested in the XTile entry function.");
  }
  mlir::ValueRange scratch_buffers = entry_func.getScratchBuffers();
  if (scratch_buffers.empty() ||
      entry_func.getInputOutputBuffers().size() <= scratch_buffers.size()) {
    return absl::InvalidArgumentError(
        "EntryFuncOp must have parameter/output I/O buffers and one scratch "
        "buffer per fusion parameter.");
  }

  // stablehlo.all_to_all requires the split dimension of the operand to be
  // divisible by split_count. When this is not the case, the XTile fusion
  // emitter wraps the operand and result in unrealized_conversion_cast with a
  // padded type.
  // TODO(patrios): Use xtile.all_to_all to avoid this cast workaround.
  mlir::Value input_tile = op.getOperand(0);
  if (auto cast_in =
          input_tile.getDefiningOp<mlir::UnrealizedConversionCastOp>()) {
    if (!input_tile.hasOneUse() || cast_in.getInputs().size() != 1) {
      return absl::InvalidArgumentError(
          "Expected single-input UnrealizedConversionCastOp wrapper around "
          "AllToAll operand.");
    }
    input_tile = cast_in.getInputs()[0];
  }

  ABSL_ASSIGN_OR_RETURN(
      CollectiveOperandExtractInfo extract_info,
      ExtractCollectiveOperand(input_tile, /*operand_index=*/0, "AllToAll",
                               entry_func, scratch_buffers));

  ABSL_ASSIGN_OR_RETURN(auto replica_groups,
                   xla::ConvertReplicaGroups(op.getReplicaGroups(), op));

  AllToAllRewriteContext ctx;
  ctx.op = op;
  ctx.entry_func = entry_func;
  ctx.input_extract = extract_info.input_extract;
  ctx.input_buffer = extract_info.input_buffer;
  ctx.world_size = replica_groups->num_devices_per_group();
  ctx.split_dim = op.getSplitDimension();
  ctx.element_type = extract_info.element_type;
  ctx.input_shape = ctx.input_buffer.getType().getShape();
  ctx.tile_sizes = extract_info.input_extract.getFullTileShape();
  if (ctx.world_size <= 0 ||
      ctx.input_shape[ctx.split_dim] % ctx.world_size != 0) {
    return absl::InvalidArgumentError(
        "AllToAll split dimension must be divisible by world size.");
  }
  if (entry_func.getSignalBuffer().getType().getDimSize(0) != ctx.world_size) {
    return absl::InvalidArgumentError(
        "AllToAll signal buffer size must match world_size.");
  }
  std::optional<xtile::CollectiveStrategy> strategy =
      xtile::GetCollectiveStrategy(op);
  if (!strategy.has_value()) {
    return absl::InvalidArgumentError(
        "AllToAll op must have a collective_strategy attribute.");
  }
  switch (*strategy) {
    case xtile::CollectiveStrategy::kOneShot:
      ctx.strategy = AllToAllStrategy::kOneShot;
      break;
    case xtile::CollectiveStrategy::kTwoShot:
      ctx.strategy = AllToAllStrategy::kTwoShot;
      break;
  }
  ctx.shard_size = ctx.input_shape[ctx.split_dim] / ctx.world_size;
  const int64_t tile_size = ctx.tile_sizes[ctx.split_dim];
  if (ctx.shard_size % tile_size != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "AllToAll tile size (%d) must divide the per-rank shard size (%d) "
        "along the split dimension.",
        tile_size, ctx.shard_size));
  }

  ctx.signal_buffers_arg = entry_func.getSignalBuffer();
  ctx.remote_buffers_arg = extract_info.remote_buffers_arg;

  ctx.signal_stride = ctx.shard_size / tile_size;
  for (int64_t j = ctx.split_dim + 1;
       j < static_cast<int64_t>(ctx.input_shape.size()); ++j) {
    ctx.signal_stride *=
        xla::CeilOfRatio(ctx.input_shape[j], ctx.tile_sizes[j]);
  }
  return ctx;
}

// Returns `intra_shard_offset + replica_id * shard_size` along `split_dim`.
mlir::Value EmitShardSplitOffset(mlir::ImplicitLocOpBuilder& b,
                                 AllToAllRewriteContext& ctx,
                                 mlir::Value replica_id) {
  mlir::Value shard_off =
      arith::MulIOp::create(b, xtile::Cast(b, replica_id, b.getIndexType()),
                            arith::ConstantIndexOp::create(b, ctx.shard_size));
  return arith::AddIOp::create(b, ctx.input_extract.getOffsets()[ctx.split_dim],
                               shard_off);
}

// Pushes this program's tile from the target peer's shard of the local input
// buffer into this rank's shard of the peer's remote scratch buffer.
// Needed for push-based algorithms like AllToAll.
void CopyTileToScratch(mlir::ImplicitLocOpBuilder& b,
                       AllToAllRewriteContext& ctx, mlir::Value peer_replica_id,
                       mlir::Value peer_split_offset,
                       mlir::Value buffer_offset) {
  llvm::SmallVector<mlir::Value> read_offsets(
      ctx.input_extract.getOffsets().begin(),
      ctx.input_extract.getOffsets().end());
  read_offsets[ctx.split_dim] = peer_split_offset;

  auto tile_tensor_type = mlir::RankedTensorType::get(
      ctx.tile_sizes, ctx.input_extract.getType().getElementType());
  auto tile = xtile::ExtractTileOp::create(
      b, tile_tensor_type, ctx.input_buffer, read_offsets, ctx.tile_sizes,
      ctx.input_extract.getStrides());

  llvm::SmallVector<mlir::Value> write_offsets(
      ctx.input_extract.getOffsets().begin(),
      ctx.input_extract.getOffsets().end());
  write_offsets[ctx.split_dim] =
      EmitShardSplitOffset(b, ctx, ctx.entry_func.getRank());

  mlir::Value peer_scratch_slot =
      EmitRemoteBufferMemref(b, ctx, peer_replica_id, buffer_offset);
  xtile::InsertTileOp::create(b, tile, peer_scratch_slot, write_offsets,
                              ctx.tile_sizes, ctx.input_extract.getStrides());
}

// Flat shapes of one reduce-scatter operand and its output (see
// FlattenReduceScatterFusion).
struct FlatReduceScatterShapes {
  Shape input;
  Shape output;
};

// Returns the flattened input `[R * R, ...]` and output `[R, ...]` shapes for
// a reduce-scatter operand with `num_output_elements` output elements on
// `num_devices` ranks.
absl::StatusOr<FlatReduceScatterShapes> GetFlatReduceScatterShapes(
    PrimitiveType element_type, int64_t num_devices,
    int64_t num_output_elements) {
  TF_RET_CHECK(num_devices > 0);
  TF_RET_CHECK(num_output_elements % num_devices == 0)
      << "Reduce-scatter output element count " << num_output_elements
      << " is not divisible by the number of devices " << num_devices;
  const int64_t inner_elements = num_output_elements / num_devices;
  // If `inner_elements` isn't a power of 2 (e.g., 12288), a 2D `[R, 12288]`
  // shape rounds the inner tile up to 16384 and can underfill the grid.
  // Factor out `B = gcd(inner_elements, max_blocks_per_rank)` into a middle
  // dimension `[R, B, inner_elements / B]` so `GreedyPowerOfTwoTiles` can split
  // along `B` first.
  const int64_t max_blocks_per_rank =
      std::max<int64_t>(1, kReduceScatterMaxBlocksPerGrid / num_devices);
  const int64_t inner_blocks =
      llvm::has_single_bit(static_cast<uint64_t>(inner_elements))
          ? 1
          : std::gcd(inner_elements, max_blocks_per_rank);
  if (inner_blocks > 1) {
    return FlatReduceScatterShapes{
        ShapeUtil::MakeShapeWithDenseLayout(
            element_type,
            {num_devices * num_devices, inner_blocks,
             inner_elements / inner_blocks},
            {2, 1, 0}),
        ShapeUtil::MakeShapeWithDenseLayout(
            element_type,
            {num_devices, inner_blocks, inner_elements / inner_blocks},
            {2, 1, 0})};
  }
  return FlatReduceScatterShapes{
      ShapeUtil::MakeShapeWithDenseLayout(
          element_type, {num_devices * num_devices, inner_elements}, {1, 0}),
      ShapeUtil::MakeShapeWithDenseLayout(
          element_type, {num_devices, inner_elements}, {1, 0})};
}

// Validates that `fused_computation` is a single-operand or canonicalized
// variadic reduce-scatter fusion whose operands are direct fusion parameters
// and satisfies `IsReduceScatterFlattenable`. Returns the mutable
// `HloReduceScatterInstruction*`.
absl::StatusOr<HloReduceScatterInstruction*>
ValidateReduceScatterFusionForFlattening(HloComputation* fused_computation) {
  HloInstruction* old_root = fused_computation->root_instruction();
  auto* rs = DynCast<HloReduceScatterInstruction>(
      GetMutableCollectiveHero(fused_computation));
  TF_RET_CHECK(rs != nullptr)
      << "Expected a reduce-scatter in fusion computation.";
  const int64_t num_operands = rs->operand_count();
  TF_RET_CHECK(num_operands >= 1);
  if (num_operands > 1) {
    TF_RET_CHECK(rs->shape().IsTuple() &&
                 rs->shape().tuple_shapes().size() == num_operands)
        << "Expected one output per reduce-scatter operand.";
    TF_RET_CHECK(old_root->opcode() == HloOpcode::kTuple &&
                 old_root->operand_count() == num_operands)
        << "Expected a tuple of get-tuple-elements root for variadic "
           "reduce-scatter.";
    for (int64_t k = 0; k < num_operands; ++k) {
      const HloInstruction* gte = old_root->operand(k);
      TF_RET_CHECK(gte->opcode() == HloOpcode::kGetTupleElement &&
                   gte->operand(0) == rs && gte->tuple_index() == k)
          << "Expected root tuple operand " << k
          << " to be get-tuple-element(rs, " << k << ").";
    }
  } else {
    TF_RET_CHECK(old_root == rs && rs->shape().IsArray())
        << "Expected a reduce-scatter fusion root.";
  }
  TF_RET_CHECK(fused_computation->num_parameters() == num_operands)
      << "Expected one parameter per reduce-scatter operand.";
  for (int64_t k = 0; k < num_operands; ++k) {
    TF_RET_CHECK(rs->operand(k) == fused_computation->parameter_instruction(k))
        << "Expected operand " << k << " to be parameter " << k;
  }
  TF_RET_CHECK(IsReduceScatterFlattenable(rs))
      << "Reduce-scatter is not flattenable.";
  return rs;
}

// Bitcasts `fusion_instr`'s inputs to `param_shapes` and replaces `rs` inside
// the fusion with a reduce-scatter on `param_shapes` and `new_fusion_shape`
// with `scatter_dimension=0`.
absl::Status ApplyFlatShapesToRs(HloFusionInstruction* fusion_instr,
                                 HloReduceScatterInstruction* rs,
                                 absl::Span<const Shape> param_shapes,
                                 const Shape& new_fusion_shape) {
  HloComputation* parent = fusion_instr->parent();
  HloComputation* fused_computation =
      fusion_instr->fused_instructions_computation();
  HloInstruction* old_root = fused_computation->root_instruction();
  const int64_t num_operands = rs->operand_count();

  std::vector<HloInstruction*> params;
  params.reserve(num_operands);
  for (int64_t k = 0; k < num_operands; ++k) {
    HloInstruction* param = fused_computation->parameter_instruction(k);
    *param->mutable_shape() = param_shapes[k];
    params.push_back(param);
  }
  HloInstruction* new_rs =
      fused_computation->AddInstruction(HloInstruction::CreateReduceScatter(
          new_fusion_shape, params, rs->to_apply(), rs->device_list(),
          rs->constrain_layout(), rs->channel_id(), rs->use_global_device_ids(),
          /*scatter_dimension=*/0));
  new_rs->CopyBackendConfigFrom(rs);
  new_rs->set_metadata(rs->metadata());
  new_rs->set_frontend_attributes(rs->frontend_attributes());

  HloInstruction* new_root = new_rs;
  std::vector<HloInstruction*> old_gtes;
  if (num_operands > 1) {
    old_gtes.assign(old_root->operands().begin(), old_root->operands().end());
    std::vector<HloInstruction*> gtes;
    gtes.reserve(num_operands);
    for (int64_t k = 0; k < num_operands; ++k) {
      gtes.push_back(fused_computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(new_rs, k)));
    }
    new_root =
        fused_computation->AddInstruction(HloInstruction::CreateTuple(gtes));
    new_root->add_frontend_attribute(kDisableTupleSimplifierAttribute, "true");
  }
  fused_computation->set_root_instruction(new_root,
                                          /*accept_different_shape=*/true);
  const std::string rs_name(rs->name());
  if (num_operands > 1) {
    ABSL_RETURN_IF_ERROR(fused_computation->RemoveInstruction(old_root));
    for (HloInstruction* old_gte : old_gtes) {
      ABSL_RETURN_IF_ERROR(fused_computation->RemoveInstruction(old_gte));
    }
  }
  ABSL_RETURN_IF_ERROR(fused_computation->RemoveInstruction(rs));
  // Keep the original name so that the flattened reduce-scatter can still be
  // matched to the original HLO (e.g. in profiles).
  new_rs->SetAndSanitizeName(rs_name);

  for (int64_t k = 0; k < num_operands; ++k) {
    HloInstruction* bitcast =
        parent->AddInstruction(HloInstruction::CreateBitcast(
            param_shapes[k], fusion_instr->mutable_operand(k)));
    ABSL_RETURN_IF_ERROR(fusion_instr->ReplaceOperandWithDifferentShape(k, bitcast));
  }
  *fusion_instr->mutable_shape() = new_fusion_shape;
  return absl::OkStatus();
}

// Bitcasts the outputs of `fusion_instr` back to `original_output_shapes` in
// its parent computation.
absl::Status RestoreOriginalShapeForRs(
    HloFusionInstruction* fusion_instr,
    absl::Span<const Shape> original_output_shapes) {
  HloComputation* parent = fusion_instr->parent();
  const int64_t num_operands = original_output_shapes.size();
  if (num_operands == 1) {
    HloInstruction* bitcast = parent->AddInstruction(
        HloInstruction::CreateBitcast(original_output_shapes[0], fusion_instr));
    return fusion_instr->ReplaceAllUsesWithDifferentShape(bitcast);
  }

  const std::vector<HloInstruction*> old_users(fusion_instr->users().begin(),
                                               fusion_instr->users().end());
  std::vector<HloInstruction*> original_outputs;
  original_outputs.reserve(num_operands);
  for (int64_t k = 0; k < num_operands; ++k) {
    HloInstruction* gte = parent->AddInstruction(
        HloInstruction::CreateGetTupleElement(fusion_instr, k));
    original_outputs.push_back(parent->AddInstruction(
        HloInstruction::CreateBitcast(original_output_shapes[k], gte)));
  }
  HloInstruction* original_tuple =
      parent->AddInstruction(HloInstruction::CreateTuple(original_outputs));
  return fusion_instr->ReplaceAllUsesWithDifferentShape(old_users,
                                                        original_tuple);
}

template <typename ComputationT>
auto FindCollectiveHero(ComputationT* computation)
    -> decltype(computation->root_instruction()) {
  if (computation == nullptr) {
    return nullptr;
  }
  auto is_collective = [](const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kAllReduce ||
           instr->opcode() == HloOpcode::kAllGather ||
           instr->opcode() == HloOpcode::kAllToAll ||
           instr->opcode() == HloOpcode::kReduceScatter;
  };
  if (auto* root = computation->root_instruction(); is_collective(root)) {
    return root;
  }
  for (auto* instr : computation->instructions()) {
    if (is_collective(instr)) {
      return instr;
    }
  }
  return nullptr;
}

bool RequiresSymmetricOutputBuffers(const HloInstruction& inst) {
  return IsTritonTwoShotAllGather(inst);
}

bool RequiresScratchDataBuffers(const HloInstruction& inst) {
  return !IsTritonTwoShotAllGather(inst);
}

absl::StatusOr<xtile::CollectiveEntrySpec> BuildCollectiveEntrySpec(
    const HloFusionInstruction& fusion) {
  const HloComputation* hlo_computation =
      fusion.fused_instructions_computation();
  const HloInstruction* collective = GetCollectiveHero(hlo_computation);
  TF_RET_CHECK(collective != nullptr)
      << "Collective fusion requires a collective hero instruction.";
  xtile::CollectiveEntrySpec spec;
  if (RequiresSymmetricOutputBuffers(*collective)) {
    spec.peer_table_results.assign(
        ShapeUtil::GetLeafShapes(fusion.shape()).size(), true);
  }
  spec.num_scratch_buffers = RequiresScratchDataBuffers(*collective)
                                 ? hlo_computation->num_parameters()
                                 : 0;
  spec.has_signal_and_rank = true;
  spec.world_size = collective->device_list()->num_devices_per_group();
  return spec;
}

}  // namespace

const HloInstruction* GetCollectiveHero(const HloComputation* computation) {
  return FindCollectiveHero(computation);
}

HloInstruction* GetMutableCollectiveHero(HloComputation* computation) {
  return FindCollectiveHero(computation);
}

absl::StatusOr<BlockLevelFusionConfig> GetCollectiveBlockLevelFusionConfig(
    const GpuTopology& gpu_topology, const HloFusionInstruction* fusion_instr,
    const DeviceAssignment* device_assignment) {
  const HloInstruction* instr =
      GetCollectiveHero(fusion_instr->fused_instructions_computation());
  if (instr == nullptr) {
    return absl::UnimplementedError(absl::StrFormat(
        "No collective hero found for Triton codegen: %s",
        fusion_instr->fused_instructions_computation()->ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                   instr->backend_config<GpuBackendConfig>());
  if (!IsTritonCollectiveKernel(
          gpu_config.collective_backend_config().kernel_strategy())) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Instruction was not annotated with Triton strategy but still called "
        "for Triton codegen. %s",
        instr->ToString()));
  }
  if (!gpu_topology.has_gpu_target_config()) {
    return absl::InvalidArgumentError(
        "GpuTopology must have a target config to build "
        "BlockLevelFusionConfig.");
  }
  if (instr->shape().IsTuple()) {
    const HloInstruction* root = fusion_instr->fused_expression_root();
    TF_RET_CHECK(root->opcode() == HloOpcode::kTuple &&
                 root->operand_count() == instr->shape().tuple_shapes().size())
        << "Expected a tuple fusion root for variadic collective: "
        << fusion_instr->fused_instructions_computation()->ToString();
  }

  if (const HloAllReduceInstruction* all_reduce =
          DynCast<HloAllReduceInstruction>(instr)) {
    return GetBlockLevelConfigForAllReduce(gpu_topology, all_reduce,
                                           device_assignment);
  }

  if (const HloAllGatherInstruction* all_gather =
          DynCast<HloAllGatherInstruction>(instr)) {
    return GetBlockLevelConfigForAllGather(gpu_topology, all_gather,
                                           device_assignment);
  }

  if (const HloAllToAllInstruction* all_to_all =
          DynCast<HloAllToAllInstruction>(instr)) {
    return GetBlockLevelConfigForAllToAll(gpu_topology, all_to_all,
                                          device_assignment);
  }

  if (const HloReduceScatterInstruction* reduce_scatter =
          DynCast<HloReduceScatterInstruction>(instr)) {
    return GetBlockLevelConfigForReduceScatter(gpu_topology, reduce_scatter,
                                               device_assignment);
  }

  return absl::UnimplementedError(
      absl::StrFormat("Unsupported collective opcode for Triton codegen: %s",
                      HloOpcodeString(instr->opcode())));
}

absl::StatusOr<bool> IsPeerOpsFusion(const HloFusionInstruction& fusion) {
  const HloComputation* comp = fusion.fused_instructions_computation();
  const bool has_peer_ops =
      absl::c_any_of(comp->instructions(), xtile::IsXTileAllToAll);
  if (has_peer_ops) {
    TF_RET_CHECK(GetCollectiveHero(comp) == nullptr)
        << "Fusion cannot contain both a collective op and peer custom calls: "
        << fusion.ToString();
  }
  return has_peer_ops;
}

absl::Status TrySetGpuBackendConfigForCollective(
    const GpuTopology& gpu_topology, HloFusionInstruction* fusion_instr,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(BlockLevelFusionConfig block_config,
                   GetCollectiveBlockLevelFusionConfig(
                       gpu_topology, fusion_instr, device_assignment));
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                   fusion_instr->backend_config<GpuBackendConfig>());
  gpu_backend_config.mutable_fusion_backend_config()->set_kind(
      kTritonCollectiveFusionKind);
  *gpu_backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() = std::move(block_config);
  ABSL_RETURN_IF_ERROR(
      fusion_instr->set_backend_config(std::move(gpu_backend_config)));
  return absl::OkStatus();
}

absl::StatusOr<CollectiveCodegenInfo> BuildCollectiveCodegenInfo(
    const HloFusionInstruction& fusion) {
  ABSL_ASSIGN_OR_RETURN(xtile::CollectiveEntrySpec entry_spec,
                   BuildCollectiveEntrySpec(fusion));
  return CollectiveCodegenInfo{std::move(entry_spec)};
}

absl::StatusOr<CollectiveLaunchInfo> BuildCollectiveLaunchInfo(
    const HloFusionInstruction* absl_nonnull fusion,
    const HloFusionAnalysis& analysis,
    const GpuTopology* absl_nonnull gpu_topology) {
  TF_RET_CHECK(analysis.fusion_backend_config().kind() ==
               kTritonCollectiveFusionKind)
      << "BuildCollectiveLaunchInfo requires " << kTritonCollectiveFusionKind
      << ", got: " << analysis.fusion_backend_config().kind();
  TF_RET_CHECK(
      analysis.fusion_backend_config().block_level_fusion_config().num_ctas() <=
      1)
      << "Cluster launch is not supported for collective Triton fusions.";
  TF_RET_CHECK(analysis.fusion_heroes().size() == 1)
      << "BuildCollectiveLaunchInfo: Expected exactly one hero in a collective "
         "fusion. Found: "
      << analysis.fusion_heroes().size() << " for: " << fusion->ToString();
  ABSL_ASSIGN_OR_RETURN(CollectiveCodegenInfo codegen,
                   BuildCollectiveCodegenInfo(*fusion));
  const HloInstructionAdaptor collective_hero = analysis.fusion_hero(0);
  TF_RET_CHECK(&collective_hero.instruction() ==
               GetCollectiveHero(fusion->fused_instructions_computation()))
      << "BuildCollectiveLaunchInfo: fusion hero must be the collective hero: "
      << collective_hero.instruction().ToString();
  std::optional<bool> use_global_device_ids;
  if (collective_hero.opcode() != HloOpcode::kAllToAll) {
    use_global_device_ids = collective_hero.use_global_device_ids();
  }
  CollectiveConfig collective_config = GetCollectiveConfig(
      &collective_hero.instruction(), use_global_device_ids);
  ABSL_ASSIGN_OR_RETURN(SymmetricMemoryType symmetric_memory_type,
                   GetSymmetricMemoryType(*gpu_topology, *fusion));
  return CollectiveLaunchInfo(std::move(codegen), std::move(collective_config),
                              symmetric_memory_type, fusion, gpu_topology);
}

absl::StatusOr<emitters::KernelArguments>
CollectiveLaunchInfo::BuildKernelArguments(
    emitters::KernelArguments::SliceProvider slice_provider,
    const emitters::KernelArguments::BufferAlignment& buffer_alignment,
    emitters::KernelArguments::Options options) const {
  const xtile::CollectiveEntrySpec& spec = codegen_.entry_spec;
  TF_RET_CHECK(spec.has_signal_and_rank)
      << "Collective kernel arguments require signal and rank entries.";
  // [scratch tables..., signal table, rank]
  std::vector<emitters::KernelArgument> unmanaged;
  unmanaged.reserve(spec.num_scratch_buffers + 2);
  unmanaged.assign(spec.num_scratch_buffers + 1,
                   CreatePeerPointerTableArgument(spec.world_size));
  unmanaged.emplace_back(ShapeUtil::MakeShape(S32, {}));
  ABSL_ASSIGN_OR_RETURN(
      emitters::KernelArguments kernel_args,
      emitters::KernelArguments::Create(slice_provider, buffer_alignment,
                                        fusion_, unmanaged, options));
  if (spec.peer_table_results.empty()) {
    return kernel_args;
  }
  const std::vector<ShapeUtil::IndexedShape> leaf_shapes =
      ShapeUtil::GetLeafShapes(fusion_->shape());
  TF_RET_CHECK(spec.peer_table_results.size() == leaf_shapes.size());
  std::vector<emitters::KernelArgument> args = kernel_args.args();
  for (const auto& [i, leaf] : llvm::enumerate(leaf_shapes)) {
    if (!spec.peer_table_results[i]) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(int64_t pos, kernel_args.PositionOfResult(leaf.index));
    args[pos] = CreatePeerPointerTableArgument(spec.world_size);
  }
  return emitters::KernelArguments(std::move(args));
}

absl::StatusOr<emitters::KernelArguments>
CollectiveLaunchInfo::BuildKernelArguments(
    const BufferAssignment& buffer_assignment,
    const emitters::KernelArguments::BufferAlignment& buffer_alignment,
    emitters::KernelArguments::Options options) const {
  return BuildKernelArguments(
      [&buffer_assignment](const HloInstruction& instruction,
                           const ShapeIndex& index) {
        return buffer_assignment.GetUniqueSlice(&instruction, index);
      },
      buffer_alignment, options);
}

absl::StatusOr<CollectiveKernelSpec> CollectiveLaunchInfo::BuildKernelSpec(
    const LaunchDimensions& launch_dimensions) const {
  return CreateCollectiveKernelSpec(*gpu_topology_, fusion_, launch_dimensions,
                                    symmetric_memory_type_,
                                    /*device_assignment=*/nullptr);
}

mlir::LogicalResult RewriteAllReduce(mlir::stablehlo::AllReduceOp op,
                                     mlir::PatternRewriter& rewriter) {
  const mlir::Location loc = op->getLoc();
  absl::StatusOr<AllReduceEmitterContext> maybe_context =
      CreateAllReduceEmitterContext(op);
  if (!maybe_context.ok()) {
    VLOG(3) << "Failed to create AllReduceEmitterContext: "
            << maybe_context.status().message();
    return rewriter.notifyMatchFailure(
        loc, absl::StrCat("Failed to create AllReduceEmitterContext: ",
                          maybe_context.status().message()));
  }
  VLOG(3) << "AllReduceEmitter::Emit using strategy: "
          << maybe_context->strategy;
  return AllReduceEmitter::Emit(*std::move(maybe_context), rewriter);
}

mlir::LogicalResult RewriteReduceScatter(xtile::ReduceScatterOp op,
                                         mlir::PatternRewriter& rewriter) {
  const mlir::Location loc = op->getLoc();
  absl::StatusOr<ReduceScatterEmitterContext> maybe_context =
      CreateReduceScatterEmitterContext(op);
  if (!maybe_context.ok()) {
    VLOG(3) << "Failed to create ReduceScatterEmitterContext: "
            << maybe_context.status().message();
    return rewriter.notifyMatchFailure(
        loc, absl::StrCat("Failed to create ReduceScatterEmitterContext: ",
                          maybe_context.status().message()));
  }
  return ReduceScatterEmitter::Emit(*std::move(maybe_context), rewriter);
}

absl::StatusOr<SymmetricMemoryType> GetSymmetricMemoryType(
    const GpuTopology& gpu_topology, const HloInstruction& instr,
    const DeviceAssignment* device_assignment) {
  const HloInstruction* collective = &instr;
  if (const auto* fusion = DynCast<HloFusionInstruction>(&instr)) {
    collective = GetCollectiveHero(fusion->fused_instructions_computation());
    TF_RET_CHECK(collective != nullptr)
        << "No collective hero found in fusion: " << instr.ToString();
  }
  ABSL_ASSIGN_OR_RETURN(
      const bool is_collective_single_host,
      IsCollectiveSingleHost(gpu_topology, *collective, device_assignment));
  ABSL_ASSIGN_OR_RETURN(const bool is_cross_host_possible,
                   IsCrossHostCollectiveKernelPossible(
                       gpu_topology, *collective, device_assignment));
  const bool is_lsa_possible = IsLsaPossible(gpu_topology);

  if (!is_collective_single_host) {
    if (is_cross_host_possible && is_lsa_possible) {
      return SymmetricMemoryType::kLoadStoreAccessible;
    }
    return absl::UnimplementedError(
        "Cross-host symmetric memory collectives are not supported.");
  }
  return is_lsa_possible ? SymmetricMemoryType::kLoadStoreAccessible
                         : SymmetricMemoryType::kXlaRendezvous;
}

absl::StatusOr<CollectiveKernelSpec> CreateCollectiveKernelSpec(
    const GpuTopology& gpu_topology, const HloInstruction* instr,
    const LaunchDimensions& launch_dimensions,
    SymmetricMemoryType symmetric_memory_type,
    const DeviceAssignment* device_assignment) {
  const HloInstruction* collective = instr;
  if (const auto* fusion = DynCast<HloFusionInstruction>(instr)) {
    collective = GetCollectiveHero(fusion->fused_instructions_computation());
    TF_RET_CHECK(collective != nullptr)
        << "No collective hero found in fusion: " << instr->ToString();
  }
  switch (collective->opcode()) {
    case HloOpcode::kAllReduce:
      return CreateAllReduceKernelSpec(
          gpu_topology, Cast<HloAllReduceInstruction>(collective),
          launch_dimensions, symmetric_memory_type, device_assignment);
    case HloOpcode::kAllGather:
      return CreateAllGatherKernelSpec(collective, launch_dimensions,
                                       symmetric_memory_type);
    case HloOpcode::kAllToAll:
      return CreateAllToAllKernelSpec(collective, launch_dimensions,
                                      symmetric_memory_type);
    case HloOpcode::kReduceScatter:
      return CreateReduceScatterKernelSpec(collective, launch_dimensions,
                                           symmetric_memory_type);
    default:
      return absl::UnimplementedError(
          absl::StrFormat("CollectiveKernelSpec creation not implemented for "
                          "opcode: %s",
                          HloOpcodeString(collective->opcode())));
  }
}

mlir::LogicalResult RewriteAllGather(mlir::stablehlo::AllGatherOp op,
                                     mlir::PatternRewriter& rewriter) {
  absl::StatusOr<AllGatherRewriteContext> maybe_ctx = BuildAllGatherContext(op);
  if (!maybe_ctx.ok()) {
    return rewriter.notifyMatchFailure(op, maybe_ctx.status().message());
  }
  AllGatherRewriteContext& ctx = *maybe_ctx;

  // All local tiles (and their offsets) are defined before `op`, so the
  // rewrite is emitted right before it.
  mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
  builder.setInsertionPoint(op);

  mlir::Value rank = arith::IndexCastOp::create(builder, builder.getI32Type(),
                                                ctx.entry_func.getRank());
  mlir::Value block_id = ttir::GetProgramIdOp::create(builder, 0);
  mlir::Value peer_replica_id = EmitPeerReplicaId(builder, ctx, block_id);
  mlir::Value signal_value = EmitDeviceInvocationCount(
      builder, ctx.signal_buffers_arg, rank, block_id, ctx.world_size);

  if (ctx.is_two_shot) {
    // Entry barrier ensures the peer's symmetric output buffer is free; root
    // `xtile.insert` ops write directly into it, followed by an exit barrier.
    EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, signal_value,
                     ctx.world_size, /*signal_slot=*/peer_replica_id,
                     ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                     /*emit_local_barrier=*/false);
    // TODO(b/436548063): Remove this when moving to phase-based codegen.
    // Right now there is no post-store epilogue, so placing the exit barrier
    // before `xtile.return` waits for all peer `xtile.insert` stores. With
    // phased codegen, emit the exit barrier between the prologue and epilogue
    // loops instead.
    builder.setInsertionPoint(op->getBlock()->getTerminator());
    mlir::Value exit_signal_value = arith::AddIOp::create(
        builder, signal_value,
        arith::ConstantOp::create(builder, builder.getI32IntegerAttr(1)));
    EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, exit_signal_value,
                     ctx.world_size, /*signal_slot=*/peer_replica_id,
                     ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                     /*emit_local_barrier=*/true);
    rewriter.replaceOp(op, op.getOperands());
    return mlir::success();
  }

  // One-shot push-based AllGather (e.g., rank 0 paired with peer rank 2):
  //   1. Rank 0 writes its local tile into GPU 2's scratch buffer (at slot 0).
  //   2. Ranks 0 and 2 wait for each other's write to finish.
  //   3. Rank 0 reads GPU 2's tile from its own local scratch buffer (slot 2).
  mlir::Value buffer_index = EmitDoubleBufferIndex(builder, signal_value);
  for (const AllGatherOperandContext& operand : ctx.operands) {
    // Op handles are value types; MLIR accessors are not const-qualified.
    xtile::ExtractTileOp input_extract = operand.input_extract;
    CopyTileToScratch(builder, operand, input_extract.getOffsets(),
                      input_extract.getStrides(), /*src_rank=*/rank,
                      /*dst_rank=*/peer_replica_id, buffer_index,
                      ctx.world_size);
  }
  EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, signal_value,
                   ctx.world_size, /*signal_slot=*/peer_replica_id,
                   ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                   /*emit_local_barrier=*/true);
  llvm::SmallVector<mlir::Value, 2> peer_tiles;
  peer_tiles.reserve(ctx.operands.size());
  for (const AllGatherOperandContext& operand : ctx.operands) {
    xtile::ExtractTileOp input_extract = operand.input_extract;
    peer_tiles.push_back(EmitPullTileFromPeer(
        builder, operand, input_extract.getType(), input_extract.getOffsets(),
        input_extract.getStrides(), /*own_rank=*/ctx.entry_func.getRank(),
        /*src_rank=*/peer_replica_id, buffer_index, ctx.world_size));
  }
  rewriter.replaceOp(op, peer_tiles);
  // The local tiles were only used by `op`.
  for (const AllGatherOperandContext& operand : ctx.operands) {
    rewriter.eraseOp(operand.input_extract);
  }

  return mlir::success();
}

mlir::LogicalResult RewriteAllToAll(mlir::stablehlo::AllToAllOp op,
                                    mlir::PatternRewriter& rewriter) {
  absl::StatusOr<AllToAllRewriteContext> maybe_ctx = BuildAllToAllContext(op);
  if (!maybe_ctx.ok()) {
    return rewriter.notifyMatchFailure(op, maybe_ctx.status().message());
  }
  AllToAllRewriteContext& ctx = *maybe_ctx;

  mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
  builder.setInsertionPoint(ctx.input_extract);

  mlir::Value rank = arith::IndexCastOp::create(builder, builder.getI32Type(),
                                                ctx.entry_func.getRank());
  mlir::Value block_id = ttir::GetProgramIdOp::create(builder, 0);
  mlir::Value peer_replica_id = EmitPeerReplicaId(builder, ctx, block_id);
  mlir::Value peer_split_offset =
      EmitShardSplitOffset(builder, ctx, peer_replica_id);
  mlir::Value signal_value = EmitDeviceInvocationCount(
      builder, ctx.signal_buffers_arg, rank, block_id, ctx.world_size);

  mlir::Value buffer_offset;
  if (ctx.strategy == AllToAllStrategy::kOneShot) {
    buffer_offset = EmitDoubleBufferOffset(
        builder, signal_value, Product(ctx.input_shape), ctx.element_type);
    // Push this program's tile of the local input tensor directly into
    // `peer_replica_id`'s remote scratch buffer at shard `rank`.
    CopyTileToScratch(builder, ctx, peer_replica_id, peer_split_offset,
                      buffer_offset);
    // Wait until `peer_replica_id` has pushed its corresponding tile into this
    // rank's scratch buffer.
    EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, signal_value,
                     ctx.world_size, /*signal_slot=*/peer_replica_id,
                     ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                     /*emit_local_barrier=*/true);
  } else {
    // TODO(patrios): Instead of using scratch buffer, mark AllToAll output
    // buffer as a collective operation during compilation and write directly to
    // it. Without this right now the only benefit of two shot is lower memory
    // usage.
    buffer_offset = arith::ConstantOp::create(builder, builder.getI64Type(),
                                              builder.getI64IntegerAttr(0));
    // Synchronize with `peer_replica_id` before writing into its
    // single-buffered remote scratch buffer.
    EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, signal_value,
                     ctx.world_size, /*signal_slot=*/peer_replica_id,
                     ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                     /*emit_local_barrier=*/false);
    CopyTileToScratch(builder, ctx, peer_replica_id, peer_split_offset,
                      buffer_offset);
    mlir::Value exit_signal_value = arith::AddIOp::create(
        builder, signal_value,
        arith::ConstantOp::create(builder, builder.getI32IntegerAttr(1)));
    EmitBlockBarrier(builder, ctx.signal_buffers_arg, rank, exit_signal_value,
                     ctx.world_size, /*signal_slot=*/peer_replica_id,
                     ctx.signal_stride, mtx::BarrierMode::kPairwiseSymmetric,
                     /*emit_local_barrier=*/true);
  }

  // Read the tile pushed by `peer_replica_id` from this rank's own local
  // scratch buffer: offset along `split_dim` is `intra_shard_offset +
  // peer_replica_id * shard_size`, matching `output_insert`.
  mlir::Value own_scratch_slot = EmitRemoteBufferMemref(
      builder, ctx, ctx.entry_func.getRank(), buffer_offset);
  rewriter.modifyOpInPlace(ctx.input_extract, [&]() {
    ctx.input_extract.getSourceMutable().assign(own_scratch_slot);
    ctx.input_extract.getOffsetsMutable()[ctx.split_dim].assign(
        peer_split_offset);
  });
  rewriter.replaceOp(op, op.getOperand(0));
  return mlir::success();
}

bool ShouldFlattenReduceScatter(
    const HloReduceScatterInstruction* absl_nonnull rs) {
  const int64_t num_devices = rs->device_list()->num_devices_per_group();
  if (num_devices <= 0) {
    return false;
  }
  const int64_t scatter_dim = rs->scatter_dimension();
  for (const Shape& output_shape : GetOutputShapes(*rs)) {
    if (scatter_dim < 0 ||
        scatter_dim >= static_cast<int64_t>(output_shape.dimensions().size()) ||
        output_shape.dimensions(scatter_dim) % num_devices != 0) {
      return true;
    }
    const int64_t per_peer_elements =
        ShapeUtil::ElementsIn(output_shape) / num_devices;
    if (per_peer_elements <= 0 ||
        !llvm::has_single_bit(static_cast<uint64_t>(per_peer_elements))) {
      return true;
    }
  }
  return false;
}

absl::Status FlattenReduceScatterFusion(
    HloFusionInstruction* absl_nonnull fusion_instr) {
  HloComputation* fused_computation =
      fusion_instr->fused_instructions_computation();
  ABSL_ASSIGN_OR_RETURN(HloReduceScatterInstruction * rs,
                   ValidateReduceScatterFusionForFlattening(fused_computation));
  const int64_t num_operands = rs->operand_count();
  const int64_t num_devices = rs->device_list()->num_devices_per_group();

  std::vector<Shape> original_output_shapes;
  std::vector<Shape> param_shapes;
  std::vector<Shape> output_shapes;
  original_output_shapes.reserve(num_operands);
  param_shapes.reserve(num_operands);
  output_shapes.reserve(num_operands);
  for (const Shape& output_shape : GetOutputShapes(*rs)) {
    ABSL_ASSIGN_OR_RETURN(
        FlatReduceScatterShapes flat_shapes,
        GetFlatReduceScatterShapes(output_shape.element_type(), num_devices,
                                   ShapeUtil::ElementsIn(output_shape)));
    original_output_shapes.push_back(output_shape);
    param_shapes.push_back(std::move(flat_shapes.input));
    output_shapes.push_back(std::move(flat_shapes.output));
  }

  const Shape new_fusion_shape = num_operands == 1
                                     ? output_shapes.front()
                                     : ShapeUtil::MakeTupleShape(output_shapes);
  ABSL_RETURN_IF_ERROR(
      ApplyFlatShapesToRs(fusion_instr, rs, param_shapes, new_fusion_shape));
  VLOG(3) << "Flattened reduce-scatter fusion " << fusion_instr->name()
          << " to " << new_fusion_shape.ToString();
  return RestoreOriginalShapeForRs(fusion_instr, original_output_shapes);
}

}  // namespace xla::gpu
