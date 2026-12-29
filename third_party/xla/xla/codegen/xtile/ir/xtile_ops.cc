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

#include "xla/codegen/xtile/ir/xtile_ops.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/log/check.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"

#define GET_OP_CLASSES
#include "xla/codegen/xtile/ir/xtile_interface_ops.cc.inc"
#include "xla/codegen/xtile/ir/xtile_ops.cc.inc"

namespace xla::xtile {

llvm::SmallDenseSet<unsigned> TiledBufferInterface::getReducedDimensions() {
  std::optional<llvm::SmallDenseSet<unsigned>> mask =
      mlir::computeRankReductionMask(getFullTileShape(),
                                     getTile().getType().getShape());
  // This should have already been verified.
  CHECK(mask.has_value());
  return *mask;
}

static mlir::LogicalResult VerifyBufferOp(TiledBufferInterface op) {
  mlir::MemRefType buffer_type = op.getBuffer().getType();
  int64_t buffer_rank = buffer_type.getRank();

  if (op.getFullTileShape().size() != buffer_rank) {
    return op.emitOpError()
           << "full tile shape size: " << op.getFullTileShape().size()
           << " does not match rank of buffer: " << buffer_rank;
  }

  size_t offset_count = op.getOffsets().size();
  if (offset_count != buffer_rank) {
    return op.emitOpError() << "expected " << buffer_rank
                            << " offset operands, got " << offset_count;
  }

  mlir::RankedTensorType tile_type = op.getTile().getType();
  if (!mlir::computeRankReductionMask(op.getFullTileShape(),
                                      tile_type.getShape())) {
    return op.emitOpError() << "full tile shape: [" << op.getFullTileShape()
                            << "] does not reduce to tile shape: ["
                            << tile_type.getShape() << "]";
  }

  mlir::Type buffer_element_type = buffer_type.getElementType();
  mlir::Type tile_element_type = tile_type.getElementType();
  if (buffer_element_type != tile_element_type) {
    return op.emitOpError()
           << "buffer element type: " << buffer_element_type
           << " does not match element type of tile: " << tile_element_type;
  }

  return mlir::success();
}

// Returns true if `type` is a flat 1D array of 64-bit buffer addresses
// (for example, `memref<8xi64>` holding one pointer per GPU). Kernels index
// GPUs with 32-bit integers, so the GPU count must fit in i32.
static bool IsPeerTableMemRef(mlir::Type type) {
  auto memref_type = mlir::dyn_cast<mlir::MemRefType>(type);
  return memref_type && memref_type.getRank() == 1 &&
         memref_type.getDimSize(0) > 0 &&
         memref_type.getDimSize(0) <= std::numeric_limits<int32_t>::max() &&
         memref_type.getElementType().isInteger(64) &&
         memref_type.getLayout().isIdentity();
}

// Builds an entry_func with optional collective arguments laid out as:
//   (io_buffers..., scratch_buffers..., signal_buffer?, rank?, tile_id)
void EntryFuncOp::build(mlir::OpBuilder& builder, mlir::OperationState& state,
                        mlir::StringRef name,
                        mlir::ArrayRef<mlir::Type> io_buffer_types,
                        mlir::ArrayRef<mlir::Type> scratch_buffer_types,
                        mlir::Type signal_buffer_type,
                        mlir::ArrayRef<mlir::NamedAttribute> attrs,
                        mlir::ArrayRef<mlir::DictionaryAttr> io_arg_attrs) {
  auto& props = state.getOrAddProperties<Properties>();
  props.sym_name = builder.getStringAttr(name);
  if (!scratch_buffer_types.empty()) {
    props.num_scratch_buffers =
        builder.getI32IntegerAttr(scratch_buffer_types.size());
  }
  const bool has_rank = static_cast<bool>(signal_buffer_type);
  if (has_rank) {
    props.has_signal_buffer = builder.getUnitAttr();
    props.has_rank = builder.getUnitAttr();
  }

  mlir::SmallVector<mlir::Type> arg_types(io_buffer_types.begin(),
                                          io_buffer_types.end());
  arg_types.append(scratch_buffer_types.begin(), scratch_buffer_types.end());
  if (signal_buffer_type) {
    arg_types.push_back(signal_buffer_type);
  }
  // Append rank (if present) and tile_id, both typed as index.
  arg_types.append(has_rank ? 2 : 1, builder.getIndexType());
  mlir::FunctionType function_type = builder.getFunctionType(arg_types,
                                                             /*results=*/{});
  state.addAttribute(getFunctionTypeAttrName(state.name),
                     mlir::TypeAttr::get(function_type));
  state.attributes.append(attrs.begin(), attrs.end());
  state.addRegion();

  if (io_arg_attrs.empty()) {
    return;
  }

  assert(io_buffer_types.size() == io_arg_attrs.size());
  // io_arg_attrs only covers HLO I/O buffers; pad empty attr dicts for the
  // collective buffers, rank, and tile_id.
  llvm::SmallVector<mlir::DictionaryAttr> arg_attrs_with_trailing(
      io_arg_attrs.begin(), io_arg_attrs.end());
  arg_attrs_with_trailing.append(scratch_buffer_types.size() +
                                     (signal_buffer_type ? 1 : 0) +
                                     (has_rank ? 2 : 1),
                                 builder.getDictionaryAttr({}));
  mlir::call_interface_impl::addArgAndResultAttrs(
      builder, state, arg_attrs_with_trailing, /*resultAttrs=*/{},
      getArgAttrsAttrName(state.name), getResAttrsAttrName(state.name));
}

mlir::ParseResult EntryFuncOp::parse(mlir::OpAsmParser& parser,
                                     mlir::OperationState& result) {
  auto buildFuncType =
      [](mlir::Builder& builder, mlir::ArrayRef<mlir::Type> argTypes,
         mlir::ArrayRef<mlir::Type> results,
         mlir::function_interface_impl::VariadicFlag,
         std::string&) { return builder.getFunctionType(argTypes, results); };

  return mlir::function_interface_impl::parseFunctionOp(
      parser, result, /*allowVariadic=*/false,
      getFunctionTypeAttrName(result.name), buildFuncType,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

void EntryFuncOp::print(mlir::OpAsmPrinter& printer) {
  mlir::function_interface_impl::printFunctionOp(
      printer, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
      getArgAttrsAttrName(), getResAttrsAttrName());
}

mlir::LogicalResult EntryFuncOp::verify() {
  if (!getResultTypes().empty()) {
    return emitOpError() << "entry function should not have any return values";
  }
  const int32_t num_scratch_buffers = getScratchBufferCount();
  if (num_scratch_buffers < 0) {
    return emitOpError() << "num_scratch_buffers must be non-negative";
  }
  if (getHasSignalBuffer() != getHasRank()) {
    return emitOpError() << "signal buffer and rank must either both be "
                            "present or both be absent";
  }
  if (num_scratch_buffers > 0 && !getHasSignalBuffer()) {
    return emitOpError() << "scratch buffers require signal buffer and rank";
  }

  const mlir::ArrayRef<mlir::Type> arg_types = getArgumentTypes();
  if (arg_types.empty()) {
    return emitOpError()
           << "entry function must have at least the workgroup id";
  }

  // Deciphering the exact user error is non-trivial as they may have the
  // arguments in the wrong order or the incorrect number of workgroup ids etc,
  // so we just give a generic error message.
  const absl::string_view argument_error =
      getHasRank()
          ? "entry function arguments should be of the form (arg: memref..., "
            "rank: index, tile_id: index)"
          : "entry function arguments should be of the form (arg: memref..., "
            "tile_id: index)";

  if (static_cast<int64_t>(arg_types.size()) < getMinRequiredArgs()) {
    return emitOpError() << argument_error;
  }

  for (mlir::Type io_type : getInputOutputBufferTypes()) {
    if (!mlir::isa<mlir::MemRefType>(io_type)) {
      return emitOpError() << argument_error;
    }
  }

  // Signal buffers hold one 64-bit address per GPU (memref<Nxi64>). Scratch
  // tables hold either one address per GPU or one per (slot, GPU) pair when
  // flattened into a single table, so their size must be a multiple of N.
  if (mlir::Type signal_type = getSignalBufferType()) {
    if (!IsPeerTableMemRef(signal_type)) {
      return emitOpError()
             << "signal buffer must be a static contiguous 1D i64 memref, got "
             << signal_type;
    }
    const int64_t world_size =
        mlir::cast<mlir::MemRefType>(signal_type).getDimSize(0);
    for (mlir::Type scratch_type : getScratchBufferTypes()) {
      if (!IsPeerTableMemRef(scratch_type) ||
          mlir::cast<mlir::MemRefType>(scratch_type).getDimSize(0) %
                  world_size !=
              0) {
        return emitOpError()
               << "scratch buffer must be a static contiguous 1D i64 memref "
                  "with size a multiple of signal buffer size ("
               << world_size << "), got " << scratch_type;
      }
    }
  }

  // Trailing arguments (rank, if present, and tile_id) must be index types.
  for (mlir::Type trailing_type : getTrailingArgTypes()) {
    if (!mlir::isa<mlir::IndexType>(trailing_type)) {
      return emitOpError() << argument_error;
    }
  }

  return mlir::success();
}

mlir::LogicalResult SelectBufferOp::verify() {
  mlir::MemRefType source_type = getSource().getType();
  if (!IsPeerTableMemRef(source_type)) {
    return emitOpError(
               "expected source to be a static contiguous 1D i64 memref, got ")
           << source_type;
  }
  // Any starting shift must be passed via `offset`, not baked into the result
  // memref's layout.
  int64_t result_offset = 0;
  llvm::SmallVector<int64_t> result_strides;
  mlir::MemRefType result_type = getResult().getType();
  if (mlir::failed(
          result_type.getStridesAndOffset(result_strides, result_offset)) ||
      result_offset != 0) {
    return emitOpError("expected result memref to have zero offset, got ")
           << result_type;
  }
  return mlir::success();
}

mlir::LogicalResult KernelEpochOp::verify() {
  // HasParent<"EntryFuncOp"> is checked before this runs.
  auto entry = mlir::cast<EntryFuncOp>((*this)->getParentOp());
  if (!entry.getHasSignalBuffer() || !entry.getHasRank()) {
    return emitOpError(
        "requires the parent entry function to have a signal buffer and rank");
  }
  if (getSignalBuffers() != entry.getSignalBuffer()) {
    return emitOpError(
        "expected the signal buffer of the parent entry function");
  }
  if (getRank() != entry.getRank()) {
    return emitOpError("expected the rank of the parent entry function");
  }
  if (getPid() != entry.getProgramId()) {
    return emitOpError("expected the program id of the parent entry function");
  }
  if (*entry.getBody().getOps<KernelEpochOp>().begin() != *this) {
    return emitOpError(
        "at most one xtile.kernel_epoch is allowed per entry function");
  }
  return mlir::success();
}

mlir::LogicalResult BarrierOp::verify() {
  // Barriers may sit in nested regions, so search all ancestors.
  auto entry = (*this)->getParentOfType<EntryFuncOp>();
  if (!entry || !entry.getHasSignalBuffer() || !entry.getHasRank()) {
    return emitOpError(
        "requires an enclosing entry function with a signal buffer and rank");
  }
  if (getSignalBuffers() != entry.getSignalBuffer()) {
    return emitOpError(
        "expected the signal buffer of the parent entry function");
  }
  if (getRank() != entry.getRank()) {
    return emitOpError("expected the rank of the parent entry function");
  }
  if (!getEpoch().getDefiningOp<KernelEpochOp>()) {
    return emitOpError("expected epoch to be produced by xtile.kernel_epoch");
  }
  if ((*this)->getParentOfType<mlir::LoopLikeOpInterface>()) {
    return emitOpError("cannot be nested inside a loop");
  }
  if (getBarrierMode() == BarrierMode::kSymmetric) {
    if (getSignalSlot() || getSignalStride() != 0) {
      return emitOpError(
          "symmetric barrier_mode requires signal_slot to be omitted and "
          "signal_stride to be 0");
    }
  } else if (getSignalStride() == 0 || !getSignalSlot()) {
    return emitOpError(
        "asymmetric barrier_mode requires a positive signal_stride and a "
        "signal_slot");
  }
  // The lowering multiplies signal_stride by the GPU count in 32 bits.
  const int64_t world_size = getSignalBuffers().getType().getDimSize(0);
  if (int64_t{getSignalStride()} * world_size >
      std::numeric_limits<int32_t>::max()) {
    return emitOpError("signal_stride * world_size must fit in i32");
  }
  // Pairwise and consumer_symmetric write target_block slots that alias with
  // other modes or strides on the same program.
  auto is_exclusive = [](BarrierMode mode) {
    return mode == BarrierMode::kPairwiseSymmetric ||
           mode == BarrierMode::kConsumerSymmetric;
  };
  // The PhaseOp verifier keeps pid_offset + num_pids within i32.
  auto valid_end = [](PhaseOp phase) -> std::optional<int64_t> {
    if (!phase) {
      return std::nullopt;
    }
    return int64_t{phase.getPidOffset()} + phase.getNumPids();
  };
  PhaseOp my_phase = (*this)->getParentOfType<PhaseOp>();
  std::optional<int64_t> my_end = valid_end(my_phase);
  mlir::LogicalResult conflict = mlir::success();
  entry.walk([&](BarrierOp other) {
    if (other == *this) {
      return mlir::WalkResult::interrupt();
    }
    PhaseOp other_phase = other->getParentOfType<PhaseOp>();
    if (std::optional<int64_t> other_end = valid_end(other_phase);
        my_end && other_end &&
        (*my_end <= other_phase.getPidOffset() ||
         *other_end <= my_phase.getPidOffset())) {
      return mlir::WalkResult::advance();
    }
    if ((is_exclusive(getBarrierMode()) ||
         is_exclusive(other.getBarrierMode())) &&
        (getBarrierMode() != other.getBarrierMode() ||
         getSignalStride() != other.getSignalStride())) {
      conflict = emitOpError(
          "incompatible barrier mode or signal_stride in entry function");
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return conflict;
}

mlir::LogicalResult PhaseOp::verify() {
  // HasParent<"EntryFuncOp"> already rejects nested phases and phases outside
  // an entry function.
  // Kernels number their programs with 32-bit integers.
  if (int64_t{getPidOffset()} + getNumPids() >
      std::numeric_limits<int32_t>::max()) {
    return emitOpError("pid_offset + num_pids must fit in i32");
  }
  mlir::Block* body = getBody();
  if (body->getNumArguments() != 1 ||
      !body->getArgument(0).getType().isIndex()) {
    return emitOpError(
        "expects the body to have one index argument, the phase-local pid");
  }
  std::optional<mlir::ArrayAttr> output_tiles = getOutputTiles();
  if (output_tiles.has_value() != getNumTilesPerPid().has_value()) {
    return emitOpError(
        "output_tiles and num_tiles_per_pid must be set together");
  }
  if (output_tiles.has_value()) {
    if (output_tiles->empty()) {
      return emitOpError("output_tiles must not be empty");
    }
    for (mlir::Attribute tile_attr : *output_tiles) {
      for (int64_t size :
           mlir::cast<mlir::DenseI64ArrayAttr>(tile_attr).asArrayRef()) {
        if (size <= 0) {
          return emitOpError("output_tiles sizes must be positive");
        }
      }
    }
  }
  return mlir::success();
}

mlir::LogicalResult MemRefBitcastOp::verify() {
  mlir::MemRefType source_type = getSource().getType();
  mlir::MemRefType result_type = getResult().getType();

  if (source_type.getLayout() != result_type.getLayout()) {
    return emitOpError() << "source layout: " << source_type.getLayout()
                         << " does not match result layout: "
                         << result_type.getLayout();
  }
  if (source_type.getMemorySpace() != result_type.getMemorySpace()) {
    return emitOpError() << "source and result memory spaces differ";
  }

  mlir::Type source_element_type = source_type.getElementType();
  mlir::Type result_element_type = result_type.getElementType();
  if (!source_element_type.isIntOrFloat() ||
      !result_element_type.isIntOrFloat()) {
    return emitOpError() << "element types must be integer or float, got: "
                         << source_element_type << " and "
                         << result_element_type;
  }
  if (source_element_type.getIntOrFloatBitWidth() !=
      result_element_type.getIntOrFloatBitWidth()) {
    return emitOpError() << "element bit widths differ: " << source_element_type
                         << " vs " << result_element_type;
  }
  return mlir::success();
}

mlir::OpFoldResult MemRefBitcastOp::fold(FoldAdaptor) {
  if (getSource().getType() == getType()) {
    return getSource();
  }
  // bitcast(bitcast(x)) -> x, or a single bitcast from x otherwise.
  if (auto producer = getSource().getDefiningOp<MemRefBitcastOp>()) {
    if (producer.getSource().getType() == getType()) {
      return producer.getSource();
    }
    getSourceMutable().assign(producer.getSource());
    return getResult();
  }
  return {};
}

mlir::TypedValue<mlir::MemRefType> ExtractTileOp::getBuffer() {
  return getSource();
}

mlir::TypedValue<mlir::RankedTensorType> ExtractTileOp::getTile() {
  return getResult();
}

// This is the function ODS expects you to implement
mlir::LogicalResult ExtractTileOp::verify() { return VerifyBufferOp(*this); }

namespace {

mlir::LogicalResult VerifyGatherHeader(GatherOp op) {
  mlir::MemRefType source_type = op.getSource().getType();
  mlir::RankedTensorType result_type = op.getResult().getType();
  if (!source_type.hasStaticShape()) {
    return op.emitOpError()
           << "source must have static shape, got " << source_type;
  }
  int64_t source_rank = source_type.getRank();

  if (source_type.getElementType() != result_type.getElementType()) {
    return op.emitOpError()
           << "source element type: " << source_type.getElementType()
           << " does not match element type of result: "
           << result_type.getElementType();
  }
  if (static_cast<int64_t>(op.getOffsets().size()) != source_rank) {
    return op.emitOpError()
           << "expected " << source_rank << " offset operands, got "
           << op.getOffsets().size();
  }
  if (result_type.getRank() <= source_rank) {
    return op.emitOpError()
           << "result rank (" << result_type.getRank()
           << ") must be greater than source rank (" << source_rank << ")";
  }
  if (static_cast<int64_t>(op.getStrides().size()) != source_rank) {
    return op.emitOpError()
           << "strides size: " << op.getStrides().size()
           << " does not match rank of source: " << source_rank;
  }

  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> batch_bounds = op.getBatchBounds();
  if (batch_bounds.size() != batch_shape.size()) {
    return op.emitOpError()
           << "batch_bounds size (" << batch_bounds.size()
           << ") must match batch_shape size (" << batch_shape.size() << ")";
  }
  for (auto [k, dim_ub] :
       llvm::enumerate(llvm::zip(batch_shape, batch_bounds))) {
    auto [batch_size, batch_ub] = dim_ub;
    if (batch_size <= 0) {
      return op.emitOpError()
             << "batch_shape[" << k << "] must be positive, got " << batch_size;
    }
    if (batch_ub < 0 || batch_ub > batch_size) {
      return op.emitOpError() << "batch_bounds[" << k << "] (" << batch_ub
                              << ") must be in [0, " << batch_size << "]";
    }
  }
  for (auto [d, tile_size] : llvm::enumerate(op.getTileShape())) {
    if (mlir::ShapedType::isDynamic(tile_size) || tile_size <= 0) {
      return op.emitOpError()
             << "tile_shape[" << d
             << "] must be a positive static dimension, got " << tile_size;
    }
  }
  return mlir::success();
}

mlir::LogicalResult VerifyGatherOffsets(GatherOp op) {
  if (mlir::failed(VerifyGatherHeader(op))) {
    return mlir::failure();
  }
  int64_t source_rank = op.getSource().getType().getRank();
  llvm::ArrayRef<int64_t> batch_shape = op.getBatchShape();
  llvm::ArrayRef<int64_t> index_batch_dims = op.getIndexBatchDims();
  int64_t cursor = 0;
  for (int64_t d = 0; d < source_rank; ++d) {
    mlir::Type offset_type = op.getOffsets()[d].getType();
    if (offset_type.isIndex()) {
      continue;
    }
    auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(offset_type);
    if (!tensor_type || !tensor_type.getElementType().isSignlessInteger()) {
      return op.emitOpError()
             << "offset #" << d << " must be an index or an integer tensor";
    }
    int64_t rank = tensor_type.getRank();
    if (rank == 0) {
      return op.emitOpError()
             << "offset #" << d << " must have rank >= 1; use a scalar index";
    }
    if (cursor + rank > static_cast<int64_t>(index_batch_dims.size())) {
      return op.emitOpError()
             << "index_batch_dims has too few entries for offset #" << d;
    }
    for (int64_t j = 0; j < rank; ++j) {
      int64_t batch_axis = index_batch_dims[cursor + j];
      if (batch_axis < 0 ||
          batch_axis >= static_cast<int64_t>(batch_shape.size())) {
        return op.emitOpError()
               << "index_batch_dims entry " << batch_axis << " out of range";
      }
      if (j > 0 && batch_axis <= index_batch_dims[cursor + j - 1]) {
        return op.emitOpError() << "index_batch_dims for offset #" << d
                                << " must be strictly ascending";
      }
      if (tensor_type.getDimSize(j) != batch_shape[batch_axis]) {
        return op.emitOpError()
               << "offset #" << d << " dim " << j << " ("
               << tensor_type.getDimSize(j) << ") does not match batch_shape["
               << batch_axis << "] (" << batch_shape[batch_axis] << ")";
      }
    }
    cursor += rank;
  }
  if (cursor != static_cast<int64_t>(index_batch_dims.size())) {
    return op.emitOpError() << "sum of tensor offset ranks (" << cursor
                            << ") does not match index_batch_dims size ("
                            << index_batch_dims.size() << ")";
  }
  return mlir::success();
}

}  // namespace

mlir::LogicalResult GatherOp::verify() {
  if (mlir::failed(VerifyGatherOffsets(*this))) {
    return mlir::failure();
  }
  llvm::ArrayRef<int64_t> window_dims = getWindowDims();
  llvm::ArrayRef<int64_t> window_steps = getWindowSteps();
  if (window_dims.size() != window_steps.size()) {
    return emitOpError() << "window_dims size (" << window_dims.size()
                         << ") must match window_steps size ("
                         << window_steps.size() << ")";
  }
  if (window_dims.size() > getBatchShape().size()) {
    return emitOpError() << "window_dims size (" << window_dims.size()
                         << ") exceeds batch_shape size ("
                         << getBatchShape().size() << ")";
  }
  int64_t source_rank = getSource().getType().getRank();
  for (auto [k, dim] : llvm::enumerate(window_dims)) {
    if (dim < 0 || dim >= source_rank) {
      return emitOpError() << "window_dims[" << k << "] (" << dim
                           << ") out of range [0, " << source_rank << ")";
    }
  }
  return mlir::success();
}

mlir::LogicalResult ScatterOp::verify() {
  mlir::ValueRange sources = getSources();
  mlir::ValueRange destinations = getDestinations();
  if (sources.empty()) {
    return emitOpError() << "requires at least one source and destination";
  }
  if (sources.size() != destinations.size()) {
    return emitOpError() << "number of sources (" << sources.size()
                         << ") must match number of destinations ("
                         << destinations.size() << ")";
  }
  auto first_source_type =
      mlir::cast<mlir::RankedTensorType>(sources.front().getType());
  auto first_dest_type =
      mlir::cast<mlir::MemRefType>(destinations.front().getType());
  for (auto [i, source, dest] : llvm::enumerate(sources, destinations)) {
    auto dest_type = mlir::cast<mlir::MemRefType>(dest.getType());
    auto source_type = mlir::cast<mlir::RankedTensorType>(source.getType());
    if (!dest_type.hasStaticShape()) {
      return emitOpError() << "destination must have static shape, got "
                           << dest_type;
    }
    if (!source_type.hasStaticShape() ||
        llvm::any_of(source_type.getShape(),
                     [](int64_t d) { return d <= 0; })) {
      return emitOpError() << "source must have positive static shape, got "
                           << source_type;
    }
    if (dest_type.getElementType() != source_type.getElementType()) {
      return emitOpError() << "destination element type ("
                           << dest_type.getElementType()
                           << ") does not match source element type ("
                           << source_type.getElementType() << ")";
    }
    if (i > 0 && source_type.getShape() != first_source_type.getShape()) {
      return emitOpError() << "source #" << i << " shape (" << source_type
                           << ") must match source #0 shape ("
                           << first_source_type << ")";
    }
    if (i > 0 && dest_type.getShape() != first_dest_type.getShape()) {
      return emitOpError() << "destination #" << i << " shape (" << dest_type
                           << ") must match destination #0 shape ("
                           << first_dest_type << ")";
    }
  }
  int64_t dest_rank = first_dest_type.getRank();
  if (first_source_type.getRank() != dest_rank + 1) {
    return emitOpError() << "source rank (" << first_source_type.getRank()
                         << ") must be destination rank + 1 (" << dest_rank + 1
                         << ")";
  }
  if (static_cast<int64_t>(getOffsets().size()) != dest_rank) {
    return emitOpError() << "expected " << dest_rank << " offset operands, got "
                         << getOffsets().size();
  }
  int64_t batch_size = getBatchSize();
  for (auto [d, offset] : llvm::enumerate(getOffsets())) {
    mlir::Type offset_type = offset.getType();
    if (offset_type.isIndex()) {
      continue;
    }
    auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(offset_type);
    if (!tensor_type || !tensor_type.getElementType().isSignlessInteger() ||
        tensor_type.getRank() != 1 || tensor_type.getDimSize(0) != batch_size) {
      return emitOpError() << "offset #" << d
                           << " must be an index or a 1D signless integer "
                              "tensor of size "
                           << batch_size << ", got " << offset_type;
    }
  }
  if (mlir::Value mask = getMask()) {
    auto mask_type = mlir::dyn_cast<mlir::RankedTensorType>(mask.getType());
    if (!mask_type || !mask_type.getElementType().isInteger(1) ||
        mask_type.getRank() != 1 || mask_type.getDimSize(0) != batch_size) {
      return emitOpError() << "mask must be tensor<" << batch_size
                           << "xi1>, got " << mask.getType();
    }
  }
  if (getCombiner().empty()) {
    return mlir::success();
  }
  mlir::Block& body = getCombiner().front();
  const size_t num_operands = sources.size();
  if (body.getNumArguments() != 2 * num_operands) {
    return emitOpError() << "combiner region expects " << 2 * num_operands
                         << " arguments, got " << body.getNumArguments();
  }
  for (size_t i = 0; i < num_operands; ++i) {
    mlir::Type elem_type =
        mlir::cast<mlir::RankedTensorType>(sources[i].getType())
            .getElementType();
    mlir::Type scalar_tensor_type = mlir::RankedTensorType::get({}, elem_type);
    mlir::Type cur_type = body.getArgument(i).getType();
    mlir::Type upd_type = body.getArgument(num_operands + i).getType();
    if ((cur_type != elem_type && cur_type != scalar_tensor_type) ||
        upd_type != cur_type) {
      return emitOpError() << "combiner operand #" << i
                           << " arguments must both have type " << elem_type
                           << " or " << scalar_tensor_type << ", got "
                           << cur_type << " and " << upd_type;
    }
  }
  auto yield_op = body.mightHaveTerminator()
                      ? mlir::dyn_cast<YieldOp>(body.getTerminator())
                      : YieldOp();
  if (!yield_op || yield_op.getResults().size() != num_operands) {
    return emitOpError() << "combiner region must terminate with xtile.yield "
                            "of "
                         << num_operands << " values";
  }
  for (size_t i = 0; i < num_operands; ++i) {
    mlir::Type expected_type = body.getArgument(i).getType();
    mlir::Type actual_type = yield_op.getResults()[i].getType();
    if (actual_type != expected_type) {
      return emitOpError() << "combiner region xtile.yield result #" << i
                           << " must have type " << expected_type << ", got "
                           << actual_type;
    }
  }
  return mlir::success();
}
mlir::TypedValue<mlir::MemRefType> InsertTileOp::getBuffer() {
  return getDestination();
}

mlir::TypedValue<mlir::RankedTensorType> InsertTileOp::getTile() {
  return getSource();
}

mlir::LogicalResult InsertTileOp::verify() {
  if (!getUpperBounds().empty() &&
      getUpperBounds().size() != getDestination().getType().getRank()) {
    return emitOpError() << "upper_bounds count (" << getUpperBounds().size()
                         << ") must match destination rank ("
                         << getDestination().getType().getRank() << ")";
  }
  return VerifyBufferOp(*this);
}

llvm::SmallVector<int64_t> MaskOp::getMaskedDimensions() {
  llvm::SmallVector<int64_t> masked_dimensions;

  int64_t idx = 0;
  for (const auto [bound_size, tensor_size] :
       llvm::zip(getBounds(), getType().getShape())) {
    if (bound_size < tensor_size) {
      masked_dimensions.push_back(idx);
    }
    ++idx;
  }

  return masked_dimensions;
}

mlir::LogicalResult MaskOp::verify() {
  mlir::ArrayRef<int64_t> tensor_shape = getType().getShape();
  mlir::ArrayRef<int64_t> bounds = getBounds();

  if (tensor_shape.size() != bounds.size()) {
    return emitOpError() << "tensor rank: " << tensor_shape.size()
                         << " does not match mask bounds rank: "
                         << bounds.size();
  }

  for (const auto [bound_size, tensor_size] : llvm::zip(bounds, tensor_shape)) {
    if (bound_size > tensor_size) {
      return emitOpError()
             << "mask bound not less than or equal to the tensor size";
    }
  }

  return mlir::success();
}

mlir::OpFoldResult MaskOp::fold(FoldAdaptor) {
  if (getMaskedDimensions().empty()) {
    // If none of the dimensions are masked then the op is a nop.
    return getSource();
  }

  return {};
}

namespace {

mlir::Type DropLeadingDims(mlir::RankedTensorType type, int64_t count) {
  if (type.getRank() == count) {
    return type.getElementType();
  }
  return mlir::RankedTensorType::get(type.getShape().drop_front(count),
                                     type.getElementType());
}

bool HasDynamicLeadingDim(mlir::RankedTensorType type, int64_t count) {
  for (int64_t d = 0; d < count; ++d) {
    if (type.isDynamicDim(d)) {
      return true;
    }
  }
  return false;
}

}  // namespace

mlir::LogicalResult BatchOp::verify() {
  llvm::ArrayRef<int64_t> sizes = getSizes();
  if (sizes.empty()) {
    return emitOpError() << "sizes must be non-empty";
  }
  const int64_t batch_rank = sizes.size();
  for (auto [dim, size] : llvm::enumerate(sizes)) {
    if (size <= 0) {
      return emitOpError() << "sizes[" << dim << "] must be positive, got "
                           << size;
    }
  }
  if (getResults().empty()) {
    return emitOpError() << "expects at least one result";
  }
  auto first_result_type =
      mlir::cast<mlir::RankedTensorType>(getResults().front().getType());
  if (first_result_type.getRank() < batch_rank ||
      HasDynamicLeadingDim(first_result_type, batch_rank)) {
    return emitOpError() << "result #0 must have " << batch_rank
                         << " static leading batch dimension(s), got "
                         << first_result_type;
  }
  llvm::ArrayRef<int64_t> padded_sizes =
      first_result_type.getShape().take_front(batch_rank);
  for (auto [dim, size] : llvm::enumerate(sizes)) {
    if (size > padded_sizes[dim]) {
      return emitOpError() << "sizes[" << dim << "] (" << size
                           << ") exceeds padded batch dimension ("
                           << padded_sizes[dim] << ")";
    }
  }
  for (auto [idx, input] : llvm::enumerate(getInputs())) {
    auto input_type = mlir::cast<mlir::RankedTensorType>(input.getType());
    if (input_type.getElementType().isIndex()) {
      return emitOpError() << "input #" << idx
                           << " cannot have index element type";
    }
    if (input_type.getRank() < batch_rank ||
        input_type.getShape().take_front(batch_rank) != padded_sizes) {
      return emitOpError() << "input #" << idx << " type " << input_type
                           << " must have leading dimensions "
                           << absl::StrJoin(padded_sizes, "x");
    }
  }
  for (auto [idx, result] : llvm::enumerate(getResults())) {
    auto result_type = mlir::cast<mlir::RankedTensorType>(result.getType());
    if (result_type.getElementType().isIndex()) {
      return emitOpError() << "result #" << idx
                           << " cannot have index element type";
    }
    if (result_type.getRank() < batch_rank ||
        result_type.getShape().take_front(batch_rank) != padded_sizes) {
      return emitOpError() << "result #" << idx << " type " << result_type
                           << " must have leading dimensions "
                           << absl::StrJoin(padded_sizes, "x");
    }
  }
  if (!llvm::hasSingleElement(getBody())) {
    return emitOpError() << "body must have exactly one block";
  }
  mlir::Block& block = getBody().front();
  const size_t expected_args = batch_rank + getInputs().size();
  if (block.getNumArguments() != expected_args) {
    return emitOpError() << "body expects " << expected_args
                         << " arguments (indices plus inputs), got "
                         << block.getNumArguments();
  }
  for (int64_t d = 0; d < batch_rank; ++d) {
    if (!block.getArgument(d).getType().isIndex()) {
      return emitOpError() << "body argument #" << d
                           << " must have type index, got "
                           << block.getArgument(d).getType();
    }
  }
  for (auto [idx, input] : llvm::enumerate(getInputs())) {
    mlir::Type expected_type = DropLeadingDims(
        mlir::cast<mlir::RankedTensorType>(input.getType()), batch_rank);
    mlir::Type actual_type = block.getArgument(batch_rank + idx).getType();
    if (actual_type != expected_type) {
      return emitOpError() << "body argument #" << (batch_rank + idx)
                           << " has type " << actual_type << ", expected "
                           << expected_type;
    }
  }
  if (!block.mightHaveTerminator()) {
    return emitOpError() << "body must terminate with xtile.yield";
  }
  auto yield_op = mlir::dyn_cast<YieldOp>(block.getTerminator());
  if (!yield_op) {
    return emitOpError() << "body must terminate with xtile.yield";
  }
  if (yield_op.getResults().size() != getResults().size()) {
    return emitOpError() << "yields " << yield_op.getResults().size()
                         << " values, expected " << getResults().size();
  }
  for (auto [idx, yielded] : llvm::enumerate(yield_op.getResults())) {
    auto result_type =
        mlir::cast<mlir::RankedTensorType>(getResults()[idx].getType());
    mlir::Type expected_type = DropLeadingDims(result_type, batch_rank);
    bool is_scalar_tensor_match =
        result_type.getRank() == batch_rank &&
        yielded.getType() ==
            mlir::RankedTensorType::get({}, result_type.getElementType());
    if (yielded.getType() != expected_type && !is_scalar_tensor_match) {
      return emitOpError() << "yielded value #" << idx << " has type "
                           << yielded.getType() << ", expected "
                           << expected_type;
    }
  }
  return mlir::success();
}

mlir::LogicalResult ConcatenateOp::verify() {
  mlir::RankedTensorType result_type = getResult().getType();
  int64_t dimension = getDimension();
  if (dimension < 0 || dimension >= result_type.getRank()) {
    return emitOpError() << "dimension " << dimension
                         << " is out of range for result of rank "
                         << result_type.getRank();
  }
  if (result_type.isDynamicDim(dimension) ||
      result_type.getDimSize(dimension) <= 0) {
    return emitOpError() << "result dimension " << dimension
                         << " must be a positive static size, got "
                         << result_type;
  }
  if (getStride() <= 0) {
    return emitOpError() << "stride must be positive, got " << getStride();
  }
  llvm::ArrayRef<int64_t> operand_sizes = getOperandSizes();
  if (getBranches().size() != operand_sizes.size()) {
    return emitOpError() << "expects one branch per operand size, but got "
                         << getBranches().size() << " branches and "
                         << operand_sizes.size() << " operand sizes";
  }
  if (operand_sizes.empty()) {
    return emitOpError() << "expects at least one branch";
  }
  for (auto [index, operand_size] : llvm::enumerate(operand_sizes)) {
    if (operand_size < 0) {
      return emitOpError() << "operand size #" << index
                           << " must be non-negative, got " << operand_size;
    }
  }
  for (auto [index, branch] : llvm::enumerate(getBranches())) {
    mlir::Block& block = branch.front();
    if (block.getNumArguments() != 0) {
      return emitOpError() << "branch #" << index
                           << " must have no block arguments, got "
                           << block.getNumArguments();
    }
    auto yield_op = block.mightHaveTerminator()
                        ? mlir::dyn_cast<YieldOp>(block.getTerminator())
                        : YieldOp();
    if (!yield_op) {
      return emitOpError() << "branch #" << index
                           << " must terminate with xtile.yield";
    }
    if (yield_op.getResults().size() != 1) {
      return emitOpError() << "branch #" << index << " yields "
                           << yield_op.getResults().size()
                           << " values, expected 1";
    }
    mlir::Type yielded_type = yield_op.getResults().front().getType();
    if (yielded_type != getResult().getType()) {
      return emitOpError() << "branch #" << index << " yields a value of type "
                           << yielded_type << ", expected "
                           << getResult().getType();
    }
  }
  return mlir::success();
}

mlir::LogicalResult ScanOp::verify() {
  mlir::ValueRange inputs = getInputs();
  if (getInits().size() != inputs.size() ||
      getOutputs().size() != inputs.size() ||
      getCarries().size() != inputs.size()) {
    return emitOpError() << "expects one init, output and carry per input, but "
                            "got "
                         << inputs.size() << " inputs, " << getInits().size()
                         << " inits, " << getOutputs().size() << " outputs and "
                         << getCarries().size() << " carries";
  }

  int64_t dimension = getDimension();
  for (auto [index, input] : llvm::enumerate(inputs)) {
    mlir::RankedTensorType input_type =
        mlir::cast<mlir::RankedTensorType>(input.getType());
    if (dimension < 0 || dimension >= input_type.getRank()) {
      return emitOpError() << "scan dimension " << dimension
                           << " is out of range for input #" << index
                           << " of rank " << input_type.getRank();
    }
    if (getOutputs()[index].getType() != input_type) {
      return emitOpError() << "output #" << index << " type "
                           << getOutputs()[index].getType()
                           << " does not match input type " << input_type;
    }

    // The inits and carries keep the scan dimension as a unit dimension, so
    // that they have the same rank as the inputs and outputs.
    llvm::SmallVector<int64_t> carry_shape(input_type.getShape());
    carry_shape[dimension] = 1;
    mlir::RankedTensorType carry_type =
        mlir::RankedTensorType::get(carry_shape, input_type.getElementType());
    if (getInits()[index].getType() != carry_type) {
      return emitOpError() << "init #" << index << " type "
                           << getInits()[index].getType()
                           << " does not match expected type " << carry_type;
    }
    if (getCarries()[index].getType() != carry_type) {
      return emitOpError() << "carry #" << index << " type "
                           << getCarries()[index].getType()
                           << " does not match expected type " << carry_type;
    }
  }

  return mlir::success();
}

mlir::LogicalResult ReduceScatterOp::verify() {
  mlir::ValueRange inputs = getInputs();
  if (inputs.empty()) {
    return emitOpError() << "expects at least one input";
  }
  if (getOutputs().size() != inputs.size()) {
    return emitOpError() << "expects one output per input, but got "
                         << inputs.size() << " inputs and "
                         << getOutputs().size() << " outputs";
  }

  const int64_t scatter_dimension = getScatterDimension();
  mlir::Type element_type =
      mlir::cast<mlir::RankedTensorType>(inputs.front().getType())
          .getElementType();
  for (auto [index, input] : llvm::enumerate(inputs)) {
    mlir::RankedTensorType input_type =
        mlir::cast<mlir::RankedTensorType>(input.getType());
    mlir::RankedTensorType output_type =
        mlir::cast<mlir::RankedTensorType>(getOutputs()[index].getType());
    if (input_type.getElementType() != element_type) {
      return emitOpError() << "input #" << index << " element type "
                           << input_type.getElementType()
                           << " does not match the element type of input #0 "
                           << element_type;
    }
    if (scatter_dimension < 0 || scatter_dimension >= input_type.getRank()) {
      return emitOpError() << "scatter dimension " << scatter_dimension
                           << " is out of range for input #" << index
                           << " of rank " << input_type.getRank();
    }
    if (output_type.getRank() != input_type.getRank() ||
        output_type.getElementType() != input_type.getElementType()) {
      return emitOpError() << "output #" << index << " type " << output_type
                           << " does not match the rank and element type of "
                              "input type "
                           << input_type;
    }
    for (int64_t dim = 0; dim < input_type.getRank(); ++dim) {
      if (dim != scatter_dimension &&
          output_type.getDimSize(dim) != input_type.getDimSize(dim)) {
        return emitOpError() << "output #" << index << " type " << output_type
                             << " differs from input type " << input_type
                             << " in non-scatter dimension " << dim;
      }
    }
  }

  mlir::Block& body = getComputation().front();
  if (body.getNumArguments() != 2) {
    return emitOpError() << "expects a binary reduction computation, but the "
                            "region has "
                         << body.getNumArguments() << " arguments";
  }
  mlir::RankedTensorType scalar_type =
      mlir::RankedTensorType::get({}, element_type);
  for (mlir::BlockArgument argument : body.getArguments()) {
    if (argument.getType() != scalar_type) {
      return emitOpError() << "expects reduction computation arguments of "
                              "type "
                           << scalar_type << ", but got " << argument.getType();
    }
  }
  return mlir::success();
}

static bool IsSupportedScaleElementType(mlir::Type type) {
  return mlir::isa<mlir::Float8E8M0FNUType, mlir::Float8E4M3FNType,
                   mlir::Float8E5M2Type>(type) ||
         (mlir::isa<mlir::IntegerType>(type) &&
          mlir::cast<mlir::IntegerType>(type).getWidth() == 8);
}

static bool IsSupportedOperandElementType(mlir::Type type) {
  if (mlir::isa<mlir::FloatType>(type)) {
    return true;
  }
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(type)) {
    return int_type.getWidth() == 8 || int_type.getWidth() == 4;
  }
  return false;
}

mlir::LogicalResult DotScaledOp::verify() {
  mlir::Type lhs_storage_type =
      mlir::cast<mlir::ShapedType>(getLhs().getType()).getElementType();
  if (!IsSupportedOperandElementType(lhs_storage_type)) {
    return emitOpError() << "LHS tensor element type " << lhs_storage_type
                         << " is not supported. Supported LHS element "
                            "types are float or int8/uint8";
  }

  mlir::Type rhs_storage_type =
      mlir::cast<mlir::ShapedType>(getRhs().getType()).getElementType();
  if (!IsSupportedOperandElementType(rhs_storage_type)) {
    return emitOpError() << "RHS tensor element type " << rhs_storage_type
                         << " is not supported. Supported RHS element "
                            "types are float or int8/uint8";
  }

  if (!IsSupportedOperandElementType(getLhsElemType())) {
    return emitOpError() << "LHS logical element type " << getLhsElemType()
                         << " is not supported. Supported LHS logical "
                            "element types are float or int8/int4";
  }

  if (!IsSupportedOperandElementType(getRhsElemType())) {
    return emitOpError() << "RHS logical element type " << getRhsElemType()
                         << " is not supported. Supported RHS logical "
                            "element types are float or int8/int4";
  }

  if (mlir::Value lhs_scale = getLhsScale()) {
    mlir::Type scale_type =
        mlir::cast<mlir::ShapedType>(lhs_scale.getType()).getElementType();
    if (!IsSupportedScaleElementType(scale_type)) {
      return emitOpError() << "LHS scale element type " << scale_type
                           << " is not supported. Supported scale element "
                              "types are: f8E8M0FNU, f8E4M3FN, f8E5M2, i8/s8";
    }
  }
  if (mlir::Value rhs_scale = getRhsScale()) {
    mlir::Type scale_type =
        mlir::cast<mlir::ShapedType>(rhs_scale.getType()).getElementType();
    if (!IsSupportedScaleElementType(scale_type)) {
      return emitOpError() << "RHS scale element type " << scale_type
                           << " is not supported. Supported scale element "
                              "types are: f8E8M0FNU, f8E4M3FN, f8E5M2, i8/s8";
    }
  }
  return mlir::success();
}

}  // namespace xla::xtile
