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

#ifndef XLA_CODEGEN_XTILE_IR_XTILE_OPS
#define XLA_CODEGEN_XTILE_IR_XTILE_OPS
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/Interfaces.td"
include "xla/codegen/xtile/ir/xtile_dialect.td"
include "xla/codegen/xtile/ir/xtile_attrs.td"

class XTile_Op<string mnemonic, list<Trait> traits = []> :
      Op<XTileDialect, mnemonic, traits> {
}

def TiledBufferInterface : OpInterface<"TiledBufferInterface"> {
  let description = [{

  }];

  let cppNamespace = "::xla::xtile";

  let extraClassDeclaration = [{
    // Returns the set of unit dimensions that are removed from the tile
    // dimensions.
    llvm::SmallDenseSet<unsigned> getReducedDimensions();
  }];

  let extraTraitClassDeclaration = [{
    llvm::SmallDenseSet<unsigned> getReducedDimensions() {
      return static_cast<TiledBufferInterface>($_op).getReducedDimensions();
    }
  }];

  let methods = [
    InterfaceMethod<"Get the memref value of the buffer.",
                    "mlir::TypedValue<mlir::MemRefType>", "getBuffer">,
    InterfaceMethod<"Get the tensor value of the tile.",
                    "mlir::TypedValue<mlir::RankedTensorType>", "getTile">,
    InterfaceMethod<"Get the offsets into the buffer.",
                    "mlir::ValueRange", "getOffsets">,
    InterfaceMethod<"Get the full unreduced tile shape.",
                    "llvm::ArrayRef<int64_t>", "getFullTileShape">,
    InterfaceMethod<"Get the stride lengths of the buffer.",
                    "llvm::ArrayRef<int64_t>", "getStrides">,
  ];
}


// Define your custom entry operation
def EntryFuncOp : XTile_Op<"entry_func", [
    SymbolName,
    SymbolVisibility,
    Symbol,
    IsolatedFromAbove,
    AutomaticAllocationScope,
    FunctionOpInterface]>
{
  let summary = "My custom entry function operation";

  let description = [{
    This operation defines a custom entry function that is the starting
    point for execution. It has a single-block region, takes a
    variadic list of memrefs and exactly one tile id index arguments,
    it has no return values.

    Multi-GPU collective kernels can also take peer scratch buffers, a peer
    signal buffer, and this device's rank right before `tile_id`:
      `(io_buffers..., scratch_buffers..., signal_buffer, rank, tile_id)`
    For example, on 2 GPUs with 1 input, 1 output, and 1 scratch table:
      `(%in: memref<8xf32>, %out: memref<8xf32>, %scratch: memref<2xi64>, %signal: memref<2xi64>, %rank: index, %tile_id: index)`
    Here `%signal` holds 2 GPU addresses (`memref<2xi64>`); `%scratch` holds
    2 or `k * 2` entries (flat tables). `signal_buffer` and `rank` always come
    together, and `scratch_buffers` are only allowed when both are present.
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs,
                       // How many peer scratch pointer tables follow I/O buffers.
                       OptionalAttr<I32Attr>:$num_scratch_buffers,
                       // Whether a peer barrier signal table follows scratch buffers.
                       UnitAttr:$has_signal_buffer,
                       // Whether this device's rank is passed right before tile_id.
                       UnitAttr:$has_rank,
                       OptionalAttr<StrAttr>:$sym_visibility
  );

  // The entry function has no return values.
  let results = (outs);

  let regions = (region SizedRegion<1>:$body);

  let builders = [OpBuilder<(ins
    "mlir::StringRef":$name,
    "mlir::ArrayRef<mlir::Type>":$io_buffer_types,
    "mlir::ArrayRef<mlir::Type>":$scratch_buffer_types,
    "mlir::Type":$signal_buffer_type,
    "mlir::ArrayRef<mlir::NamedAttribute>":$attrs,
    "mlir::ArrayRef<mlir::DictionaryAttr>":$io_arg_attrs)
  >];

  let extraClassDeclaration = [{
  private:
    template <typename T>
    mlir::ArrayRef<T> sliceBuffers(mlir::ArrayRef<T> items) {
      return items.drop_back(getNumTrailingIndexArgs());
    }

    template <typename T>
    mlir::ArrayRef<T> sliceInputOutputBuffers(mlir::ArrayRef<T> items) {
      return sliceBuffers(items).drop_back(
          getScratchBufferCount() + (getHasSignalBuffer() ? 1 : 0));
    }

    template <typename T>
    mlir::ArrayRef<T> sliceScratchBuffers(mlir::ArrayRef<T> items) {
      return sliceBuffers(items)
          .drop_back(getHasSignalBuffer() ? 1 : 0)
          .take_back(getScratchBufferCount());
    }

  public:
    //===------------------------------------------------------------------===//
    // Helper Methods
    //===------------------------------------------------------------------===//
    // Trailing index arguments after all memrefs: tile_id, plus rank if set.
    int64_t getNumTrailingIndexArgs() {
      return 1 + (getHasRank() ? 1 : 0);
    }

    int32_t getScratchBufferCount() {
      return getNumScratchBuffers().value_or(0);
    }

    int64_t getMinRequiredArgs() {
      return getScratchBufferCount() + (getHasSignalBuffer() ? 1 : 0) +
             getNumTrailingIndexArgs();
    }

    // All memref arguments: I/O buffers, scratch buffers, and signal buffer.
    mlir::ArrayRef<mlir::BlockArgument> getBufferArgs() {
      return sliceBuffers<mlir::BlockArgument>(getBody().getArguments());
    }

    // Regular HLO input and output buffers (excludes collective tables).
    mlir::ArrayRef<mlir::BlockArgument> getInputOutputBuffers() {
      return sliceInputOutputBuffers<mlir::BlockArgument>(
          getBody().getArguments());
    }
    mlir::ArrayRef<mlir::Type> getInputOutputBufferTypes() {
      return sliceInputOutputBuffers(getArgumentTypes());
    }

    // Peer scratch tables (memref<Nxi64> or memref<k*Nxi64> flat tables).
    mlir::ArrayRef<mlir::BlockArgument> getScratchBuffers() {
      return sliceScratchBuffers<mlir::BlockArgument>(getBody().getArguments());
    }
    mlir::ArrayRef<mlir::Type> getScratchBufferTypes() {
      return sliceScratchBuffers(getArgumentTypes());
    }

    // Peer signal pointer table (memref<Nxi64>) for cross-GPU barriers, or null.
    mlir::TypedValue<mlir::MemRefType> getSignalBuffer() {
      if (!getHasSignalBuffer()) {
        return nullptr;
      }
      return mlir::cast<mlir::TypedValue<mlir::MemRefType>>(
          getBufferArgs().back());
    }
    mlir::Type getSignalBufferType() {
      return getHasSignalBuffer() ? sliceBuffers(getArgumentTypes()).back()
                                  : mlir::Type();
    }

    // Trailing index argument types: (rank?, tile_id).
    mlir::ArrayRef<mlir::Type> getTrailingArgTypes() {
      return getArgumentTypes().take_back(getNumTrailingIndexArgs());
    }

    // This device's rank in the collective group, or null if absent.
    mlir::BlockArgument getRank() {
      if (!getHasRank()) {
        return mlir::BlockArgument();
      }
      return getBody().getArgument(getBody().getNumArguments() - 2);
    }

    mlir::BlockArgument getProgramId() {
      return getBody().getArguments().back();
    }

    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Returns the region on the current operation that is callable.
    mlir::Region *getCallableRegion() { return &getBody(); }

    /// Returns the argument types of this function.
    mlir::ArrayRef<mlir::Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    mlir::ArrayRef<mlir::Type> getResultTypes() { return getFunctionType().getResults(); }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def EntryFuncReturnOp : XTile_Op<"return", [Pure, HasParent<"EntryFuncOp">,
                                ReturnLike, Terminator]> {
  let summary = "Terminates the entry function";

  let description = [{
    This operation terminates the entry function block. It has no operands
    and produces no results.
  }];

  let arguments = (ins);
  let results = (outs);

  let assemblyFormat = "attr-dict";
}

def SelectBufferOp : XTile_Op<"select_buffer", [Pure]> {
  let summary = "Selects a specific buffer from an array of buffers.";
  let description = [{
    Takes a source buffer (which is an array of pointers to disjoint buffers)
    and an index (replica_id), and returns a new buffer handle representing
    the selected disjoint buffer.

    This is useful when the input to a kernel is a collection of disjoint
    buffers and we want to select one of them based on the replica_id.

    If `offset` is given, shifts the start of the selected buffer forward by
    `offset` elements (for example, `offset = 128` on an `f32` buffer starts
    at element 128).
  }];
  let arguments = (ins
    AnyMemRef:$source,
    Index:$replica_id,
    Optional<Index>:$offset
  );
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = [{
    $source `[` $replica_id `]` (`offset` $offset^)? `:` type($source) `->` type($result) attr-dict
  }];
  let hasVerifier = 1;
}

def KernelEpochOp : XTile_Op<"kernel_epoch", [
    HasParent<"EntryFuncOp">, MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Returns the launch epoch of this program (starts at 1).";
  let description = [{
    Returns the launch number: 1 on the first launch, 2 on the second, and so on.

    Example with read_barrier_slot and 2 barriers:
      launch 1: the barriers write 1 * 2 + 0 = 2, then 1 * 2 + 1 = 3, into this
                block's slot
      launch 2: reads 3, so epoch = 3 / 2 + 1 = 2

    - With read_barrier_slot: read back the last value the barriers wrote to
      this block's own slot, divide by the number of barriers, and add 1.
      - Only set it when no other GPU writes this GPU's slot. Consumer-symmetric
        barriers break this (see triton_xla.block_barrier).
    - Without it: each block keeps its own counter after the barrier slots, at
      signal_buffers[rank][num_blocks * world_size + pid], and adds 1 to it.
    - Emitted once, at the start of the entry function.
    - Reads and writes memory, so the op itself (not its operands) carries the
      memory effects.

    Examples (2 GPUs):

    ```mlir
    %e = xtile.kernel_epoch %signal, %rank, %pid <read_barrier_slot> : memref<2xi64>  // read slot
    %e = xtile.kernel_epoch %signal, %rank, %pid : memref<2xi64>                      // tail counter
    ```
  }];
  let arguments = (ins
    MemRefRankOf<[I64], [1]>:$signal_buffers,
    Index:$rank,
    Index:$pid,
    UnitAttr:$read_barrier_slot
  );
  let results = (outs Index:$epoch);
  let assemblyFormat = [{
    $signal_buffers `,` $rank `,` $pid prop-dict attr-dict `:`
    type($signal_buffers)
  }];
  let hasVerifier = 1;
}

def BarrierOp : XTile_Op<"barrier"> {
  let summary = "Syncs this program with the matching programs on peer GPUs.";
  let description = [{
    Signals matching programs on peer GPUs and waits for their signals so
    earlier writes are visible to peers after the barrier. Mirrors
    `triton_xla.block_barrier`; `world_size` is the size of `signal_buffers`.

    The signal value is `epoch * num_barriers + barrier_index`, where `epoch`
    comes from `xtile.kernel_epoch`, each barrier takes the next index
    (0, 1, ...), and `num_barriers` is the largest index in the entry function
    plus 1. For example, with 2 barriers the first launch signals 2, 3 and the
    second launch signals 4, 5. Signals are 32-bit, so `barrier_index` is below
    INT32_MAX (so `num_barriers` fits in i32) and `signal_stride * world_size`
    must fit in i32.

    `barrier_mode` picks the peers (full rules on `triton_xla.block_barrier`):
    - `symmetric`: `pid` syncs with `pid` on every GPU (`signal_slot` omitted,
      `signal_stride = 0`).
    - `consumer_symmetric`, `producer_symmetric`, `pairwise_symmetric`:
      programs `signal_stride` apart share a tile, identified by `signal_slot`
      in `[0, world_size)` (`signal_stride > 0` and `signal_slot` required).

    May sit in nested regions (not inside loops, since `barrier_index` is
    static) and must use the entry function's signal buffer and rank. Barriers
    on the same program cannot mix `pairwise_symmetric` or `consumer_symmetric`
    with another mode or a different `signal_stride`. Declares no memory
    effects (MLIR assumes unknown effects).

    Example (2 GPUs):

    ```mlir
    xtile.barrier %signal, %rank, %epoch, %slot <barrier_mode =
        pairwise_symmetric, signal_stride = 8, barrier_index = 0>
        : memref<2xi64>
    ```
  }];
  let arguments = (ins
    MemRefRankOf<[I64], [1]>:$signal_buffers,
    Index:$rank,
    Index:$epoch,
    Optional<Index>:$signal_slot,
    XTile_BarrierModeAttr:$barrier_mode,
    DefaultValuedOptionalAttr<ConfinedAttr<I32Attr, [IntNonNegative]>, "0">:
        $signal_stride,
    ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<2147483646>]>:
        $barrier_index
  );
  let results = (outs);
  let assemblyFormat = [{
    $signal_buffers `,` $rank `,` $epoch (`,` $signal_slot^)? prop-dict
    attr-dict `:` type($signal_buffers)
  }];
  let hasVerifier = 1;
}

def PhaseOp : XTile_Op<"phase", [
    HasParent<"EntryFuncOp">, NoTerminator, RecursiveMemoryEffects,
    SingleBlock]> {
  let summary = "One phase of a kernel that runs in stages.";
  let description = [{
    Holds the ops of one phase of a staged kernel. Phases pass data to each
    other only through memory. An `xtile.barrier` goes between two phases when
    the later one reads what the earlier one wrote on a peer GPU; it orders
    memory only between the programs synced by its `barrier_mode`.

    Only programs with a pid in `[pid_offset, pid_offset + num_pids)` run the
    body. The block argument is the phase-local pid, `pid - pid_offset`. For
    example, with `pid_offset = 8` and `num_pids = 4`, pids in `[8, 12)` run
    with local pids in `[0, 4)` (e.g., pid `10` gets local pid `2`), while
    pids in `[0, 8)` and `[12, grid_size)` skip it.

    The body may use values defined above it (buffers, rank, epoch), but it
    should use the block argument instead of the entry function's pid. Phases
    sit directly in the entry function, so they never nest. Lowering always
    inlines the body.

    `output_tiles` (one tile per root) and `num_tiles_per_pid` (tiles per pid
    in this phase) record the tiling of a tiled phase; both are omitted on
    barrier phases.

    Example:

    ```mlir
    xtile.phase <pid_offset = 0, num_pids = 4, output_tiles = [array<i64: 16>], num_tiles_per_pid = 2> {
    ^bb0(%local_pid: index):
      ...
    }
    ```
  }];
  let arguments = (ins
    ConfinedAttr<I32Attr, [IntNonNegative]>:$pid_offset,
    ConfinedAttr<I32Attr, [IntPositive]>:$num_pids,
    OptionalAttr<TypedArrayAttrBase<DenseI64ArrayAttr,
        "list of tile sizes, one per root">>:$output_tiles,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$num_tiles_per_pid
  );
  let results = (outs);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = "prop-dict $region attr-dict";
  let hasVerifier = 1;
}

def MemRefBitcastOp : XTile_Op<"memref_bitcast",
                               [Pure, SameOperandsAndResultShape]> {
  let summary = "Reinterprets the element type of a memref.";
  let description = [{
    Shape, layout and memory space are unchanged, so no data is moved: this is
    purely a change of how the bits of each element are interpreted.

    Example:

    ```mlir
    %0 = xtile.memref_bitcast %arg0 : memref<4x16xbf16> -> memref<4x16xi16>
    ```
  }];

  let arguments = (ins AnyMemRef:$source);
  let results = (outs AnyMemRef:$result);

  let assemblyFormat = [{
    $source `:` type($source) `->` type($result) attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

def ExtractTileOp : XTile_Op<"extract", [TiledBufferInterface]> {
  let summary = "Extract a tile from a memref.";
  let description = [{
    Reads the elements `source[offsets[d] + i_d * strides[d]]` for every
    `i_d` in `[0, full_tile_shape[d])`.

    Neither the offsets nor the indices they address are required to be in
    bounds: tiling may produce offsets past the end of a dimension (e.g. for
    tiles of a high-padded operand), and even an in-bounds offset may address
    indices `offsets[d] + i_d * strides[d]` past the end. Lowerings must never
    access memory outside the `source` buffer. Elements whose index lies
    outside `[0, dim_size)` in any dimension are not read and have an
    unspecified value in the result.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    Variadic<Index>:$offsets,
    DenseI64ArrayAttr:$full_tile_shape,
    DenseI64ArrayAttr:$strides
  );


  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $source `[` $offsets `]` $full_tile_shape $strides
    `:` type($source) `->` type($result) attr-dict
  }];

  let extraClassDeclaration = [{
    mlir::TypedValue<mlir::MemRefType> getBuffer();
    mlir::TypedValue<mlir::RankedTensorType> getTile();
  }];

  let hasVerifier = 1;
}

def GatherOp : XTile_Op<"gather"> {
  let summary = "Gather a batch of tiles from a memref.";
  let description = [{
    Batched version of `xtile.extract`. Reads a tensor of shape
    `[batch_shape..., tile_shape...]` from `source`, where `tile_shape` has the
    same rank as `source` and `batch_shape` is a non-empty list of leading batch
    dimensions:

    ```
    result shape: [ b[0] .. b[W-1], b[W] .. b[B-1] | t[0] .. t[R-1] ]
                    |<- window ->|                   |<tile_shape>|
                    |<------ batch_shape ------->|   (rank = source)
                    masked where b[k] >= batch_bounds[k];
                    index_batch_dims may index any b[k] in [0, B)
    ```

    Each batch coordinate `b` extracts one tile of shape `tile_shape` with
    intra-tile stride `strides[d]` along each `source` dimension `d`. A batch
    axis varies the tile's starting offset in two ways, which may be combined
    on the same op (for example, `reduce-window(gather(src, idx))`):

    - **Index tensors (`offsets`, `index_batch_dims`):** `offsets` has one
      entry per `source` dimension `d`: either a scalar `index` (broadcast over
      all batch positions) or a ranked signless integer tensor (interpreted as
      signed). `index_batch_dims` concatenates, in ascending order of `d`, the
      batch axes in `[0, B)` indexed by each tensor `offsets[d]` (scalar `index`
      entries consume 0 items). For example, if `offsets[0]` has rank 2 and
      `offsets[1]` has rank 1, `index_batch_dims = [a, b, c]` maps `offsets[0]`
      to batch axes `(a, b)` and `offsets[1]` to batch axis `c`. Different
      `offsets[d]` may reference the same batch axis, and may also reference a
      window axis.

    - **Affine window steps (`window_dims`, `window_steps`):** Leading batch
      axes `w` in `[0, W)` (`W = len(window_dims)`) add `b[w] * window_steps[w]`
      to `source` dimension `window_dims[w]`. Multiple window axes may target
      the same `source` dimension (for example, nested `reduce-window`).

    Together, for each `source` dimension `d`, batch coordinate `b`, and
    intra-tile position `pos_d` in `[0, tile_shape[d])`, the `source` index is:
      `offsets[d](b) + pos_d * strides[d] + sum_{w : window_dims[w] == d} b[w] * window_steps[w]`

    **Masking:** `batch_shape` may be padded (for example, to a power of two);
    `batch_bounds[k]` gives the logical extent along batch axis `k`. Unlike
    `xtile.extract` (where out-of-bounds values are unspecified), elements with
    `b[k] >= batch_bounds[k]` or with any `source` coordinate outside
    `[0, source_shape[d])` do not read memory and return zero.

    Example 1 (index-tensor gather: batch axis 0 indexes `source` dim 0):
    ```mlir
    %0 = xtile.gather %src[%idx, %off : tensor<4xi32>, index] <
      strides = [1, 1],
      batch_bounds = [4],
      index_batch_dims = [0]
    > : memref<200x64xf32> -> tensor<4x1x32xf32>
    ```

    Example 2 (1D windowed extract with `%off = 0`: window size 3 padded to 4,
    intra-tile stride 2, window step 1; 2D windows add two leading batch axes):
    ```
    source idx:  0  1  2  3  4  5  6  7  8
    b=0:        [0     2     4     6]       <- strides = [2] (intra-tile step)
    b=1:           [1     3     5     7]    <- shifted by window_steps = [1]
    b=2:              [2     4     6     8]
    b=3:        [0     0     0     0]       <- b >= batch_bounds (3), masked
    ```
    ```mlir
    %1 = xtile.gather %src[%off : index] <
      strides = [2],
      batch_bounds = [3],
      window_dims = [0],
      window_steps = [1]
    > : memref<9xf32> -> tensor<4x4xf32>
    ```

    Example 3 (combined: batch axis 0 steps `source` dim 1, batch axis 1
    indexes `source` dim 0):
    ```mlir
    %2 = xtile.gather %src[%idx, %off : tensor<4xi32>, index] <
      strides = [1, 1],
      batch_bounds = [3, 4],
      index_batch_dims = [1],
      window_dims = [1],
      window_steps = [1]
    > : memref<100x64xf32> -> tensor<4x4x1x8xf32>
    ```
  }];

  let arguments = (ins
    // Source buffer to read slices from.
    AnyMemRef:$source,
    // One offset per dimension of `source`: either a scalar `index` or a
    // positive-rank signless integer tensor (interpreted as signed) of per-tile
    // offsets.
    Variadic<AnyTypeOf<[Index, AnyRankedTensor]>>:$offsets,
    // Intra-tile stride along each dimension of `source`.
    DenseI64ArrayAttr:$strides,
    // Logical (unpadded) extent along each batch axis; batch elements with
    // `b[k] >= batch_bounds[k]` are masked to zero.
    DenseI64ArrayAttr:$batch_bounds,
    // Flattened list of batch axes in `[0, rank(batch_shape))` indexed by
    // tensor-valued `offsets`, concatenated in ascending order of `source` dim
    // `d` by `rank(offsets[d])` (0 entries for scalar `index`). Entries within
    // a single tensor offset must be strictly ascending; different offsets may
    // share or reorder batch axes.
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$index_batch_dims,
    // For each leading window axis `w` in `[0, len(window_dims))`, the `source`
    // dimension `d` that it steps (`+ b[w] * window_steps[w]`).
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$window_dims,
    // Per-step offset increment along `window_dims[w]` for each leading window
    // axis `w`.
    DefaultValuedAttr<DenseI64ArrayAttr, "{}">:$window_steps
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $source `[` $offsets `:` type($offsets) `]` prop-dict attr-dict
    `:` type($source) `->` type($result)
  }];

  let extraClassDeclaration = [{
    llvm::ArrayRef<int64_t> getBatchShape() {
      return getType().getShape().drop_back(getSource().getType().getRank());
    }
    llvm::ArrayRef<int64_t> getTileShape() {
      return getType().getShape().take_back(getSource().getType().getRank());
    }
  }];

  let hasVerifier = 1;
}

def InsertTileOp : XTile_Op<"insert",
                            [TiledBufferInterface, AttrSizedOperandSegments]> {
  let summary = "Insert a tile into a memref.";
  let description = [{
    Writes the tile to `destination[offsets[d] + i_d * strides[d]]` for every
    `i_d` in `[0, full_tile_shape[d])`.

    Neither the offsets nor the indices they address are required to be in
    bounds: e.g. the last tile of a dimension that is not a multiple of the
    tile size starts in bounds but addresses indices
    `offsets[d] + i_d * strides[d]` past the end. Lowerings must never access
    memory outside the `destination` buffer. Elements whose index lies outside
    `[0, dim_size)` in any dimension are not written.

    When `upper_bounds` is provided (one index per destination dimension),
    elements whose index lies outside `[0, min(dim_size, upper_bounds[d]))` in
    any dimension are not written.
  }];

  let arguments = (ins
    AnyRankedTensor:$source,
    AnyMemRef:$destination,
    Variadic<Index>:$offsets,
    DenseI64ArrayAttr:$full_tile_shape,
    DenseI64ArrayAttr:$strides,
    Variadic<Index>:$upper_bounds
  );

  let results = (outs);

  let builders = [
    OpBuilder<(ins "mlir::Value":$source, "mlir::Value":$destination,
      "mlir::ValueRange":$offsets, "llvm::ArrayRef<int64_t>":$full_tile_shape,
      "llvm::ArrayRef<int64_t>":$strides), [{
      build($_builder, $_state, source, destination, offsets,
            $_builder.getDenseI64ArrayAttr(full_tile_shape),
            $_builder.getDenseI64ArrayAttr(strides), mlir::ValueRange{});
    }]>,
    OpBuilder<(ins "mlir::Value":$source, "mlir::Value":$destination,
      "mlir::ValueRange":$offsets, "mlir::DenseI64ArrayAttr":$full_tile_shape,
      "mlir::DenseI64ArrayAttr":$strides), [{
      build($_builder, $_state, source, destination, offsets, full_tile_shape,
            strides, mlir::ValueRange{});
    }]>
  ];

  let assemblyFormat = [{
    $source `into` $destination `[` $offsets `]` $full_tile_shape $strides
    (`upper_bounds` `[` $upper_bounds^ `]`)?
    `:` type($source) `->` type($destination) attr-dict
  }];

  let extraClassDeclaration = [{
    mlir::TypedValue<mlir::MemRefType> getBuffer();
    mlir::TypedValue<mlir::RankedTensorType> getTile();
  }];

  let hasVerifier = 1;
}

def ScatterOp : XTile_Op<"scatter", [AttrSizedOperandSegments]> {
  let summary = "Write 1D batches of tiles into one or more memrefs.";
  let description = [{
    For each `k` in `[0, N)` (`N >= 1`), writes `B` slices from `sources[k]`
    (static shape `[B, T_0, ..., T_last]`, rank `R + 1`) into `destinations[k]`
    (rank `R`, static shape `[D_0, ..., D_last]`). All `sources` share the same
    shape, all `destinations` share the same shape (layouts may differ), and
    `sources[k]` and `destinations[k]` must have the same element type.

    `offsets` has one entry per dimension `d` of the destinations: either a
    scalar `index` (shared across all `B` slices) or a 1D signless integer
    tensor of shape `[B]` (one offset per slice). Slice `b` writes element
    `sources[k][b, i_0, ..., i_last]` to
    `destinations[k][..., offsets[d][b] + i_d, ...]` (unit stride along every
    dimension).

    If `mask` (shape `[B]`, element type `i1`) is present, slices where
    `mask[b]` is false are skipped. Lowerings must never write memory outside
    the destinations; elements whose coordinate in any dimension `d` falls
    outside `[0, D_d)` are masked.

    If `unique` is true, all destination coordinates written by the operation
    (across both batch positions and program instances) are guaranteed to be
    distinct, allowing non-atomic stores and non-atomic read-modify-write.
    Otherwise, writes and read-modify-write updates must be atomic.

    If the optional `combiner` region is present, it specifies an elementwise
    reduction `(%cur_0, ..., %cur_{N-1}, %upd_0, ..., %upd_{N-1}) ->
    (%res_0, ..., %res_{N-1})` (terminated by `xtile.yield`) applied to each
    destination element instead of overwriting it.

    Examples:

    ```mlir
    // Scatter overwrite with unique indices (lowers to non-atomic `tt.store`).
    xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
      <unique = true> : tensor<4x1x32xf32> -> memref<200x64xf32>

    // Masked scatter add with non-unique indices (`tt.atomic_rmw fadd`).
    xtile.scatter %val into %dst[%idx, %off : tensor<4xi32>, index]
      mask %m : tensor<4xi1> : tensor<4x1x32xf32> -> memref<200x64xf32> {
    ^bb0(%cur: tensor<f32>, %upd: tensor<f32>):
      %sum = stablehlo.add %cur, %upd : tensor<f32>
      xtile.yield %sum : tensor<f32>
    }
    ```
  }];

  let arguments = (ins
    // Source tensors of shared shape `[B, T0, ..., T_last]` to write.
    Variadic<AnyRankedTensor>:$sources,
    // Destination buffers of shared rank `R` and shape to write slices into.
    Variadic<AnyMemRef>:$destinations,
    // One offset per dimension of the destinations: either a scalar `index` or
    // a 1D signless integer tensor of shape `[B]`.
    Variadic<AnyTypeOf<[Index, AnyRankedTensor]>>:$offsets,
    // Optional 1D `i1` mask of shape `[B]`; false batch elements are skipped.
    Optional<AnyRankedTensor>:$mask,
    // True if all written destination coordinates are guaranteed distinct
    // across batch positions and programs (allows non-atomic updates).
    DefaultValuedAttr<BoolAttr, "false">:$unique
  );

  let results = (outs);

  let regions = (region MaxSizedRegion<1>:$combiner);

  let assemblyFormat = [{
    $sources `into` $destinations `[` $offsets `:` type($offsets) `]`
    (`mask` $mask^ `:` type($mask))?
    prop-dict attr-dict `:` type($sources) `->` type($destinations)
    ($combiner^)?
  }];

  let extraClassDeclaration = [{
    int64_t getBatchSize() {
      return mlir::cast<mlir::RankedTensorType>(getSources().front().getType())
          .getDimSize(0);
    }
    llvm::ArrayRef<int64_t> getTileShape() {
      return mlir::cast<mlir::RankedTensorType>(getSources().front().getType())
          .getShape()
          .drop_front();
    }
  }];

  let hasVerifier = 1;
}

def MaskOp : XTile_Op<"mask",
                      [Pure,
                       AllTypesMatch<["source", "result"]>,
                       TypesMatchWith<"mask type matches result element type",
                          "result", "value", ElementType<"_self">.result>
                      ]> {
  let summary = "Mask the values of a tensor.";

  let description = [{
    Masks out the values of the input tensor that are outside the range of the
    given mask upper bound. Masked values are set to the provided value.
  }];


  let arguments = (ins
    AnyRankedTensor:$source,
    DenseI64ArrayAttr:$bounds,
    AnyType:$value
  );

  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $source `bounds` $bounds `,` $value `:` type($result) attr-dict
  }];

  let extraClassDeclaration = [{
    // Get the dimensions where the mask bound is smaller than the dimension
    // size. The returned array is sorted in increasing order.
    llvm::SmallVector<int64_t> getMaskedDimensions();
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

def YieldOp : XTile_Op<"yield", [Pure, ReturnLike, Terminator,
                                   ParentOneOf<["BatchOp", "ConcatenateOp",
                                                "ScanOp", "ScatterOp"]>]> {
  let summary = "Yield values from an xtile region";
  let description = [{
    This operation yields values from an xtile region, such as the body of
    an xtile.batch, xtile.scan, or xtile.scatter operation, or a branch of an
    xtile.concatenate operation. It can yield values of any type, including
    scalars and tensors.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "attr-dict ($results^ `:` type($results))?";
}

def BatchOp : XTile_Op<"batch", [RecursiveMemoryEffects, SingleBlock]> {
  let summary = "Execute a tiled region across a multi-dimensional batch.";
  let description = [{
    Evaluates `body` independently for each multi-index
    `k = (k0, ..., kN)` with `0 <= ki < sizes[i]` (`R = len(sizes) >= 1`,
    `N = R - 1`) and stacks the yielded values along `R` new leading dimensions
    of static padded extents `[B0, ..., BN]` where `Bi >= sizes[i]`. Batch
    elements with `ki` in `[sizes[i], Bi)` are padding.

    Each tensor in `inputs` must have static leading dimensions `[B0, ..., BN]`.
    The entry block of `body` takes `R + len(inputs)` arguments: `R` `index`
    batch induction variables `k0, ..., kN` followed by slice `k` of each input
    along its leading `R` dimensions (the element scalar when the input has rank
    `R`, or a tensor with rank reduced by `R` otherwise). Values captured from
    enclosing scopes are shared across all batch elements.

    The region must end with `xtile.yield` returning one value per result; each
    result has leading dimensions `[B0, ..., BN]` followed by the corresponding
    yielded shape (yielding either a scalar `T` or `tensor<T>` produces
    `tensor<B0x...xBNxT>`).

    Example:
    ```mlir
    %0 = xtile.batch(%idx) sizes = [4] : (tensor<4xi32>) -> tensor<4x1x32xf32> {
    ^bb0(%iv: index, %i: i32):
      ...
      xtile.yield %val : tensor<1x32xf32>
    }
    ```
  }];

  let arguments = (ins
    Variadic<AnyRankedTensor>:$inputs,
    DenseI64ArrayAttr:$sizes
  );

  let results = (outs Variadic<AnyRankedTensor>:$results);

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)` `sizes` `=` $sizes attr-dict
    `:` functional-type($inputs, $results)
    $body
  }];

  let hasVerifier = 1;
}

def ConcatenateOp : XTile_Op<"concatenate", [RecursiveMemoryEffects]> {
  let summary = "Computes a tile of a concatenation of tensors.";
  let description = [{
    Computes one tile of the concatenation of `N` tensors along a single
    dimension. Operand `i` of the concatenation has size `operand_sizes[i]`
    along that dimension and so covers the index range
    `[start_i, start_i + operand_sizes[i])`, where `start_i` is the sum of
    `operand_sizes[0..i)`. Branch `i` computes the tile as if the whole
    concatenation were operand `i`.

    `offset` is the position of the tile along `dimension`, which indexes
    elements `offset + k * stride` for `0 <= k < tile_size`. When tiles are
    proven not to cross an internal operand boundary (e.g., single-branch ops,
    `tile_size == 1`, or `xla.apply_indexing` offsets aligned to
    `tile_size * stride`), only the single branch containing `offset` is
    evaluated (selecting the first branch when `offset < 0`, returning zero
    when `offset >= sum(operand_sizes)`, and leaving partially out-of-range
    elements to the branch or consumer). Otherwise, each branch whose operand
    range overlaps the tile is evaluated, its in-range elements are selected
    into the result, and elements outside `[0, sum(operand_sizes))` evaluate to
    zero.

    Each branch must take no block arguments and end with `xtile.yield`
    returning a single value of the result type.

    Example:
    ```mlir
    %tile = xtile.concatenate %offset dimension = 0 operand_sizes = [24, 40]
        : tensor<8xf32> {
      %lhs = xtile.extract %arg0[%offset] [8] [1]
          : memref<24xf32> -> tensor<8xf32>
      xtile.yield %lhs : tensor<8xf32>
    }, {
      %rhs = xtile.extract %arg1[%rhs_offset] [8] [1]
          : memref<40xf32> -> tensor<8xf32>
      xtile.yield %rhs : tensor<8xf32>
    }
    ```
  }];

  let arguments = (ins
    Index:$offset,
    I64Attr:$dimension,
    DenseI64ArrayAttr:$operand_sizes,
    DefaultValuedAttr<I64Attr, "1">:$stride
  );

  let results = (outs AnyRankedTensor:$result);

  let regions = (region VariadicRegion<SizedRegion<1>>:$branches);

  let assemblyFormat = [{
    $offset `dimension` `=` $dimension `operand_sizes` `=` $operand_sizes
    prop-dict attr-dict
    `:` type($result)
    $branches
  }];

  let hasVerifier = 1;
}

def ScanOp : XTile_Op<"scan", [Pure, AttrSizedOperandSegments, AttrSizedResultSegments]> {
  let summary = "scan operation";
  let description = [{
    Mirrors HLO's kScan operation.

    Unlike HLO, the inits and carries keep the scan dimension as a unit
    dimension, i.e. they have the same rank as the inputs and outputs. This
    avoids rank-zero carries for 1D scans, which Triton does not support, and
    allows broadcasting a carry across a tile without changing its rank.

    Example: for inputs of type `tensor<16x1024xf32>` and `dimension = 1`, the
    inits and carries have type `tensor<16x1xf32>`.
  }];

  let arguments = (
    ins
    Variadic<AnyRankedTensor>:$inputs,
    Variadic<AnyRankedTensor>:$inits,
    I64Attr:$dimension,
    I64Attr:$scan_dim_size,
    DefaultValuedAttr<BoolAttr, "false">:$is_reverse
  );

  let results = (outs
    Variadic<AnyRankedTensor>:$outputs,
    Variadic<AnyRankedTensor>:$carries
  );

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `(` $inputs `)` `inits` `(` $inits `)`
    `dimension` `=` $dimension
    prop-dict attr-dict
    `:` `(` type($inputs) `)` `,` `(` type($inits) `)` `->` `(` type($outputs) `)` `,` `(` type($carries) `)`
    $body
  }];

  let hasVerifier = 1;
}

def ReduceScatterOp : XTile_Op<"reduce_scatter", [Pure]> {
  let summary = "variadic reduce-scatter operation";
  let description = [{
    Mirrors HLO's kReduceScatter operation with one or more operands.

    Output `k` on every replica is the element-wise reduction, over all
    replicas of its replica group, of that replica's shard of input `k` along
    `scatter_dimension`. The same binary reduction `computation` (a region
    with two 0-d tensor arguments, terminated by `stablehlo.return`) is applied
    to all operands.

    This op exists because `stablehlo.reduce_scatter` takes exactly one operand
    and produces one result, whereas HLO's reduce-scatter (like
    `stablehlo.all_gather` and `stablehlo.all_reduce`) is variadic. Extending
    StableHLO is out of scope for XTile, so reduce-scatters are emitted as this
    op.

    Example: for inputs of type `tensor<2x64xf32>`, `scatter_dimension = 0` and
    a replica group of size 2, the outputs have type `tensor<1x64xf32>`.
  }];

  let arguments = (
    ins
    Variadic<AnyRankedTensor>:$inputs,
    I64Attr:$scatter_dimension,
    I64ElementsAttr:$replica_groups
  );

  let results = (outs Variadic<AnyRankedTensor>:$outputs);

  let regions = (region SizedRegion<1>:$computation);

  let assemblyFormat = [{
    `(` $inputs `)` `scatter_dimension` `=` $scatter_dimension
    prop-dict attr-dict
    `:` `(` type($inputs) `)` `->` `(` type($outputs) `)`
    $computation
  }];

  let hasVerifier = 1;
}

//
// DotScaled Op
//
// TODO(basioli): This op was copied from the triton dialect. If we want to use 
// it more we should probably consider documenting it properly, and including 
// more checks (e.x. similar to the Triton DotOpInterface).
def DotScaledOp : XTile_Op<"dot_scaled", [Pure, AttrSizedOperandSegments]> {
    let summary = "dot_scaled";

    let description = [{
        $result = matrix_multiply(scale($lhs, $lhs_scale), scale($rhs, $rhs_scale)).
        Where scale(x, s) is a function that applies the scale per block following microscaling spec.
        $lhs_scale and $rhs_scale have the dimension order of $lhs and $rhs.
    }];

    let arguments = (
      ins
      // Data operands carry logical element types separately from their tensor
      // element types because packed operands use i8 storage.
      RankedTensorOf<[AnyFloat,I8]>:$lhs,
      RankedTensorOf<[AnyFloat,I8]>:$rhs,
      Optional<RankedTensorOf<[AnyFloat,I8]>>:$lhs_scale,
      Optional<RankedTensorOf<[AnyFloat,I8]>>:$rhs_scale,
      BoolAttr:$fastMath,
      DefaultValuedAttr<BoolAttr, "true">:$lhs_k_pack,
      DefaultValuedAttr<BoolAttr, "true">:$rhs_k_pack,
      TypeAttr:$lhs_elem_type,
      TypeAttr:$rhs_elem_type,
      OptionalAttr<AnyAttr>:$dot_dimension_numbers
    );

    let results = (outs RankedTensorOf<[AnyFloat]>:$result);

    let assemblyFormat = [{
      $lhs (`scale` $lhs_scale^)? `,` $rhs (`scale` $rhs_scale^)? prop-dict attr-dict
      `:` type($lhs) (`,` type($lhs_scale)^)? `*` type($rhs) (`,` type($rhs_scale)^)? `->` type($result)
    }];

    let hasVerifier = 1;
}

def ShrinkShapeOp : XTile_Op<"shrink_shape", [Pure]> {
  let summary = "Drops leading batch dimensions inside LowerBatchPass.";
  let description = [{
    Internal bridge op created and eliminated solely inside `LowerBatchPass`
    (must not escape the pass). Strips the leading batch dimensions from a
    ranked tensor (`tensor<B...xS...xT> -> tensor<S...xT>` or scalar `T`) to
    expose the value for a single implicit batch element.
  }];
  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$sizes);
  let results = (outs AnyType:$result);
  let assemblyFormat = [{
    $input `sizes` `=` $sizes attr-dict `:` type($input) `to` type($result)
  }];
}

def ExtendShapeOp : XTile_Op<"extend_shape", [Pure]> {
  let summary = "Prepends leading batch dimensions inside LowerBatchPass.";
  let description = [{
    Internal bridge op created and eliminated solely inside `LowerBatchPass`
    (must not escape the pass). Re-attaches leading batch dimensions
    (`tensor<S...xT>` or scalar `T` -> `tensor<B...xS...xT>`) at `xtile.batch`,
    `scf.for`, and `scf.if` yield boundaries.
  }];
  let arguments = (ins AnyType:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

def GenerateIndexTensorOp
    : XTile_Op<"generate_index_tensor", [Pure, AttrSizedOperandSegments]> {
  let summary = "Represents a batch-varying index inside LowerBatchPass.";
  let description = [{
    Internal bridge op created and eliminated solely inside `LowerBatchPass`
    (must not escape the pass). Represents a scalar `index` varying across
    batch elements `(k0, ..., kN)` as
    `base + sum_d(window_steps[d] * k_d) + tensor_offset[k0, ..., kN]`,
    where `base` and `tensor_offset` are optional.
  }];
  let arguments = (ins
    Optional<Index>:$base,
    Optional<AnyRankedTensor>:$tensor_offset,
    DenseI64ArrayAttr:$window_steps,
    DenseI64ArrayAttr:$padded_sizes,
    DenseI64ArrayAttr:$sizes
  );
  let results = (outs Index:$result);
  let assemblyFormat = [{
    (`base` `=` $base^)? (`offset` `=` $tensor_offset^ `:` type($tensor_offset))?
    `steps` `=` $window_steps `padded_sizes` `=` $padded_sizes
    `sizes` `=` $sizes attr-dict
  }];
}

#endif // XLA_CODEGEN_XTILE_IR_XTILE_OPS
