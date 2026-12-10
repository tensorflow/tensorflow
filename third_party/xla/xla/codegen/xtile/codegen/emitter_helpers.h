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

#ifndef XLA_CODEGEN_XTILE_CODEGEN_EMITTER_HELPERS_H_
#define XLA_CODEGEN_XTILE_CODEGEN_EMITTER_HELPERS_H_

#include <complex>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "xla/codegen/ir_emission_utils.h"  // IWYU pragma:  export
#include "xla/codegen/tiling/scheduling.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {

using TensorValue = mlir::TypedValue<mlir::RankedTensorType>;
static constexpr auto kTritonDivisibilityAttr = "tt.divisibility";

// Maps sequential dimensions to their current value and its range.
using SequentialDimValueMap =
    absl::flat_hash_map<gpu::TiledDimId, std::pair<mlir::Value, Interval>>;

// Removes `dim_id` from `map` when destroyed. Mappings are scoped because the
// mapped values, e.g. loop induction variables, do not dominate code emitted
// outside of their loop.
class ScopedSequentialDimBinding {
 public:
  ScopedSequentialDimBinding(SequentialDimValueMap* map, gpu::TiledDimId dim_id)
      : map_(map), dim_id_(dim_id) {}
  ScopedSequentialDimBinding(ScopedSequentialDimBinding&& other) noexcept
      : map_(std::exchange(other.map_, nullptr)), dim_id_(other.dim_id_) {}
  ScopedSequentialDimBinding& operator=(ScopedSequentialDimBinding&&) = delete;
  ~ScopedSequentialDimBinding() {
    if (map_ != nullptr) {
      map_->erase(dim_id_);
    }
  }

 private:
  SequentialDimValueMap* map_;
  gpu::TiledDimId dim_id_;
};

// Convenience class for holding the emitted values.
class EmitterContext {
 public:
  EmitterContext(mlir::ImplicitLocOpBuilder& b,
                 const HloFusionInstruction* fusion, mlir::Value pid,
                 mlir::Value tid, gpu::Schedule schedule,
                 xtile::EntryFuncOp entry_func,
                 const gpu::TiledHloComputation& tiled_computation,
                 bool is_cpu = false)
      : b_(b),
        pid_(pid),
        tid_(tid),
        schedule_(std::move(schedule)),
        fusion_(fusion),
        entry_func_(entry_func),
        tiled_computation_(tiled_computation),
        is_cpu_(is_cpu) {}

  mlir::ImplicitLocOpBuilder& b() { return b_; }
  mlir::Value pid() const { return pid_; }
  mlir::Value tid() const { return tid_; }
  const HloFusionInstruction& fusion() const { return *fusion_; }
  xtile::EntryFuncOp entry_func() const { return entry_func_; }
  const gpu::TiledHloComputation& tiled_computation() const {
    return tiled_computation_;
  }
  bool is_cpu() const { return is_cpu_; }

  // Returns the single result of `tiled_hlo`. Multi-result instructions (e.g.
  // variadic collectives) must be addressed with an explicit result index.
  TensorValue TiledHloToTensorValue(
      const gpu::TiledHloInstruction& tiled_hlo) const {
    const auto& results = tiled_hlo_to_tensors_.at(&tiled_hlo);
    CHECK_EQ(results.size(), 1)
        << "Expected a single result for " << tiled_hlo.hlo()->ToString();
    return results.front();
  }

  // Returns result `result_index` of `tiled_hlo`.
  TensorValue TiledHloToTensorValue(const gpu::TiledHloInstruction& tiled_hlo,
                                    int64_t result_index) const {
    const auto& results = tiled_hlo_to_tensors_.at(&tiled_hlo);
    CHECK_GE(result_index, 0);
    CHECK_LT(result_index, results.size())
        << "Result index out of range for " << tiled_hlo.hlo()->ToString();
    return results[result_index];
  }

  // Maps `tiled_hlo` to its results. Returns false if it was already mapped.
  bool MapTiledHloToTensorValues(const gpu::TiledHloInstruction* tiled_hlo,
                                 llvm::ArrayRef<TensorValue> values) {
    return tiled_hlo_to_tensors_
        .try_emplace(tiled_hlo, values.begin(), values.end())
        .second;
  }

  bool IsEmitted(const gpu::TiledHloInstruction& tiled_hlo) const {
    return tiled_hlo_to_tensors_.contains(&tiled_hlo);
  }

  bool MapTiledHloToTensorValue(const gpu::TiledHloInstruction* tiled_hlo,
                                TensorValue value) {
    return MapTiledHloToTensorValues(tiled_hlo, {value});
  }

  std::pair<mlir::Value, Interval> GetSequentialDimValue(
      gpu::TiledDimId sequential_dim_id) const {
    auto it = sequential_dim_id_to_value_.find(sequential_dim_id);
    QCHECK(it != sequential_dim_id_to_value_.end())
        << "Sequential dim id " << sequential_dim_id
        << " not found in the induction var map.";
    return it->second;
  }

  // Maps `sequential_dim_id` to `value` until the returned object is destroyed.
  // Returns an error if the dimension is already mapped.
  absl::StatusOr<ScopedSequentialDimBinding>
  MapSymbolIdToSequentialDimValueScoped(gpu::TiledDimId sequential_dim_id,
                                        mlir::Value value, Interval interval) {
    if (!sequential_dim_id_to_value_
             .try_emplace(sequential_dim_id, value, interval)
             .second) {
      return absl::InternalError(absl::StrCat(
          "Sequential dimension ", sequential_dim_id, " is already bound."));
    }
    return ScopedSequentialDimBinding(&sequential_dim_id_to_value_,
                                      sequential_dim_id);
  }

  // Evaluates tiling parameters for the given affine expressions, e.g. offsets.
  absl::StatusOr<mlir::SmallVector<mlir::Value>> EvaluateTilingParameters(
      mlir::ArrayRef<SymbolicExpr> exprs,
      mlir::ArrayRef<std::pair<SymbolicExpr, Interval>> tile_constraints = {});

  // A tiled scan leaves its `scf.for` over the scan dimension open, so that
  // the epilogue and the writes of the output tiles are emitted inside the
  // loop. EmitGeneric closes it by yielding `carries`; `binding` keeps the
  // induction variable bound until then.
  void SetOpenScanLoop(mlir::scf::ForOp for_op, mlir::ValueRange carries,
                       ScopedSequentialDimBinding binding) {
    open_scan_loop_ = for_op;
    open_scan_carries_.assign(carries.begin(), carries.end());
    open_scan_binding_.emplace(std::move(binding));
  }
  void ResetOpenScanLoop() {
    open_scan_loop_ = nullptr;
    open_scan_carries_.clear();
    open_scan_binding_.reset();
  }
  mlir::scf::ForOp open_scan_loop() const { return open_scan_loop_; }
  mlir::ValueRange open_scan_carries() const { return open_scan_carries_; }

 private:
  mlir::ImplicitLocOpBuilder& b_;
  mlir::Value pid_;
  mlir::Value tid_;
  absl::flat_hash_map<const gpu::TiledHloInstruction*,
                      llvm::SmallVector<TensorValue, 1>>
      tiled_hlo_to_tensors_;
  gpu::Schedule schedule_;
  const HloFusionInstruction* fusion_ = nullptr;
  xtile::EntryFuncOp entry_func_;
  const gpu::TiledHloComputation& tiled_computation_;
  bool is_cpu_ = false;
  SequentialDimValueMap sequential_dim_id_to_value_;
  std::optional<ScopedSequentialDimBinding> open_scan_binding_;
  mlir::scf::ForOp open_scan_loop_;
  llvm::SmallVector<mlir::Value> open_scan_carries_;
};

// Constructs and holds information needed to construct a tile. This information
// is propagated to Extract/Insert ops to use them to load and store the correct
// tiles.
class TileInfo {
 public:
  static absl::StatusOr<TileInfo> Construct(
      EmitterContext& ctx, const gpu::TiledHloInstruction& tiled_hlo);

  // Tile offsets in storage coordinates. Its size is equal to the rank of the
  // output shape.
  mlir::ValueRange offsets() const { return offsets_; }

  // Tile strides in storage coordinates. Its size is equal to the rank of the
  // output shape.
  mlir::ArrayRef<int64_t> tile_strides() const { return tile_strides_; }

  // The full tensor shape in storage coordinates.
  mlir::ArrayRef<int64_t> storage_shape() const { return storage_shape_; }

  // Tile sizes in storage coordinates after padding to a power of 2.
  mlir::ArrayRef<int64_t> padded_tile_sizes() const {
    return padded_tile_sizes_;
  }

  // The layout of the tensor in minor-to-major order.
  const llvm::SmallVector<int64_t>& minor_to_major_layout() const {
    return minor_to_major_layout_;
  }

  // Element type of the tensor in XTile SSA tiles.
  mlir::Type storage_type() const { return storage_type_; }

 private:
  llvm::SmallVector<mlir::Value> offsets_;
  llvm::SmallVector<int64_t> tile_strides_;
  llvm::SmallVector<int64_t> storage_shape_;
  llvm::SmallVector<int64_t> padded_tile_sizes_;
  llvm::SmallVector<int64_t> minor_to_major_layout_;
  mlir::Type storage_type_;

  TileInfo(llvm::SmallVector<mlir::Value> offsets,            //
           llvm::SmallVector<int64_t> tile_strides,           //
           llvm::SmallVector<int64_t> storage_shape,          //
           llvm::SmallVector<int64_t> padded_tile_sizes,      //
           llvm::SmallVector<int64_t> minor_to_major_layout,  //
           mlir::Type storage_type)
      : offsets_(std::move(offsets)),
        tile_strides_(std::move(tile_strides)),
        storage_shape_(std::move(storage_shape)),
        padded_tile_sizes_(std::move(padded_tile_sizes)),
        minor_to_major_layout_(std::move(minor_to_major_layout)),
        storage_type_(std::move(storage_type)) {}
};

// Triton requires that all block dimensions are a power of 2.
// TODO(b/353484968): Delete this function once we have constraints to only
// propagate tile sizes that are a power of 2.
llvm::SmallVector<int64_t> GetPaddedTileSizes(
    llvm::ArrayRef<int64_t> tile_sizes);

// XLA -> MLIR type conversions.
absl::StatusOr<mlir::Type> PrimitiveTypeToMlirType(
    mlir::ImplicitLocOpBuilder& b, PrimitiveType t,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc =
        std::nullopt);

// MLIR type -> XLA type conversions.
absl::StatusOr<PrimitiveType> GetPrimitiveType(mlir::Type t);

// Element type used for `t` in XTile SSA tiles.
mlir::Type StorageType(mlir::Type t);

// Byte-addressable element type used for `elem_type` in memory.
mlir::Type MemoryStorageType(mlir::Type elem_type);

bool IsI1MemRef(mlir::Type type);
bool HasUnlegalizedI1Storage(mlir::Operation* op);

// Converts `storage_value` from its `MemoryStorageType` representation to
// `logical_elem_type`.
TensorValue UnpackFromMemoryStorage(mlir::OpBuilder& b, mlir::Location loc,
                                    TensorValue storage_value,
                                    mlir::Type logical_elem_type);

// Converts `logical_value` to its `MemoryStorageType` representation.
TensorValue PackToMemoryStorage(mlir::OpBuilder& b, mlir::Location loc,
                                TensorValue logical_value);

mlir::Type GetSignlessType(mlir::Type t);

// Returns whether the scan `combiner` computes a running sum: it has two
// parameters `p0` and `p1` of the output element type, and its root is
// `tuple(x, x)`, where `x` is `add(p0, p1)` or, as produced by
// FloatNormalization, `convert(add(convert(p0), convert(p1)))`, with the add
// operands in either order. Both tuple elements must be the same instruction
// because `LowerScan` (xtile_lower_to_triton.cc) derives the carry from the
// output.
bool IsAdditiveScanCombiner(const HloComputation& combiner);

// Triton tt.dot_scaled takes scale operands only for low-precision lhs/rhs
// value dtypes that it interprets through a dot-scaled element-type attribute.
// Other HLO scaled-dot operand dtypes are emitted without attaching a scale
// operand to tt.dot_scaled.
bool IsTritonDotScaledOperandType(PrimitiveType type);

// Returns true if `scale` is provably all ones. Looks through value-preserving
// ops and fusion parameters, as the scale may be defined outside the fusion.
bool IsAllOnesScale(const HloInstruction& scale);

// Some Triton dot-scaled value dtypes are smaller than one byte. XTile stores
// those logical elements inside byte-sized carrier elements, so storage shapes
// and offsets are expressed in carrier elements rather than logical elements.
// For these operands, Triton's k_pack attribute is derived from the HLO layout.
bool IsPackedTritonDotScaledOperandType(PrimitiveType type);

absl::StatusOr<llvm::SmallVector<int64_t>> GetStorageShape(
    llvm::ArrayRef<int64_t> logical_shape_dims, const Shape& logical_shape);

// Get the value of the scalar constant's literal in a C++ type.
template <typename T>
T ScalarConstantValue(const HloInstruction& instr, PrimitiveType dst_type) {
  CHECK_EQ(instr.opcode(), HloOpcode::kConstant);
  CHECK(ShapeUtil::IsEffectiveScalar(instr.shape()));
  absl::StatusOr<Literal> converted = instr.literal().Convert(dst_type);
  CHECK_OK(converted.status());
  return converted.value().GetFirstElement<T>();
}

// Create a scalar constant.
template <typename T>
mlir::Value CreateConst(mlir::ImplicitLocOpBuilder& b, mlir::Type type,
                        T value) {
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(type)) {
    if (int_type.isUnsignedInteger()) {
      mlir::Type signless_type = GetSignlessType(type);
      mlir::Value cst = mlir::arith::ConstantOp::create(
          b, b.getIntegerAttr(signless_type, value));
      return mlir::UnrealizedConversionCastOp::create(b, b.getLoc(), type, cst)
          .getResult(0);
    }
    return mlir::arith::ConstantOp::create(b, b.getIntegerAttr(type, value));
  }

  if (mlir::isa<mlir::IndexType>(type)) {
    return mlir::arith::ConstantOp::create(b, b.getIndexAttr(value));
  }

  if (mlir::isa<mlir::FloatType>(type)) {
    return mlir::arith::ConstantOp::create(
        b, b.getFloatAttr(type, static_cast<double>(value)));
  }
  LOG(FATAL) << "Constant type not supported: " << llvm_ir::DumpToString(type);
}

template <typename T>
mlir::Value CreateConst(mlir::ImplicitLocOpBuilder& b, mlir::Type type,
                        std::complex<T> value) {
  if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(type)) {
    auto elem_type = complex_type.getElementType();
    mlir::Value real_cst = mlir::arith::ConstantOp::create(
        b, b.getFloatAttr(elem_type, static_cast<double>(value.real())));
    mlir::Value imag_cst = mlir::arith::ConstantOp::create(
        b, b.getFloatAttr(elem_type, static_cast<double>(value.imag())));
    return mlir::complex::CreateOp::create(b, complex_type, real_cst, imag_cst);
  }
  LOG(FATAL) << "Constant type not supported: " << llvm_ir::DumpToString(type);
}

// Create a tensor constant.
template <typename T>
mlir::TypedValue<mlir::RankedTensorType> CreateConst(
    mlir::ImplicitLocOpBuilder& b, mlir::Type type, T value,
    llvm::ArrayRef<int64_t> shape) {
  auto tensor_type = mlir::RankedTensorType::get(shape, type);
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(type)) {
    if (int_type.isUnsignedInteger()) {
      auto signless_tensor_type =
          mlir::cast<mlir::ShapedType>(GetSignlessType(tensor_type));
      mlir::Value cst = mlir::arith::ConstantOp::create(
          b, mlir::DenseElementsAttr::get(
                 signless_tensor_type,
                 mlir::APInt(int_type.getIntOrFloatBitWidth(), value,
                             /*isSigned=*/false, /*implicitTrunc=*/true)));
      mlir::Value cast_res = mlir::UnrealizedConversionCastOp::create(
                                 b, b.getLoc(), tensor_type, cst)
                                 .getResult(0);
      return mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(cast_res);
    }
    mlir::Value result = mlir::arith::ConstantOp::create(
        b, mlir::DenseElementsAttr::get(
               tensor_type,
               mlir::APInt(int_type.getIntOrFloatBitWidth(), value,
                           /*isSigned=*/false, /*implicitTrunc=*/true)));
    return mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(result);
  }
  if (auto float_type = mlir::dyn_cast<mlir::FloatType>(type)) {
    mlir::Value result = mlir::arith::ConstantOp::create(
        b, mlir::DenseElementsAttr::get(
               tensor_type, b.getFloatAttr(type, static_cast<double>(value))));
    return mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(result);
  }
  LOG(FATAL) << "Constant type not supported: " << llvm_ir::DumpToString(type);
}

template <typename T>
mlir::TypedValue<mlir::RankedTensorType> CreateConst(
    mlir::ImplicitLocOpBuilder& b, mlir::Type type, std::complex<T> value,
    llvm::ArrayRef<int64_t> shape) {
  auto tensor_type = mlir::RankedTensorType::get(shape, type);
  if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(type)) {
    auto elem_type = complex_type.getElementType();
    mlir::Attribute real_attr =
        b.getFloatAttr(elem_type, static_cast<double>(value.real()));
    mlir::Attribute imag_attr =
        b.getFloatAttr(elem_type, static_cast<double>(value.imag()));
    mlir::ArrayAttr complex_attr = b.getArrayAttr({real_attr, imag_attr});
    mlir::Value result = mlir::arith::ConstantOp::create(
        b, mlir::DenseElementsAttr::get(tensor_type, complex_attr));
    return mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(result);
  }
  LOG(FATAL) << "Constant type not supported: " << llvm_ir::DumpToString(type);
}

// Create a constant of the same shape as `like` but with a new type and value.
template <typename T>
mlir::Value ConstLike(mlir::ImplicitLocOpBuilder& b, mlir::Value like,
                      T new_value) {
  if (auto src_shaped_ty = mlir::dyn_cast<mlir::ShapedType>(like.getType())) {
    mlir::Type src_ty = src_shaped_ty.getElementType();
    return CreateConst(b, src_ty, new_value, src_shaped_ty.getShape());
  }
  return CreateConst(b, like.getType(), new_value);
}

inline mlir::Value ZerosLike(mlir::ImplicitLocOpBuilder& b, mlir::Value x) {
  return ConstLike(b, x, 0);
}

bool IsFp8Type(mlir::Type t);

// Triton type conversions.
mlir::Value Cast(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                 mlir::Type dst_element_ty);

// Emits a scalar constant.
absl::StatusOr<mlir::TypedValue<mlir::RankedTensorType>> EmitConstant(
    mlir::ImplicitLocOpBuilder& b, const HloInstruction& constant,
    std::optional<llvm::ArrayRef<int64_t>> tile_shape);

absl::StatusOr<mlir::Value> EmitElementwise(mlir::ImplicitLocOpBuilder& b,
                                            const HloInstruction& hlo,
                                            mlir::ValueRange inputs);

mlir::Value Bitcast(mlir::ImplicitLocOpBuilder& b, mlir::Value value,
                    mlir::Type type);

// Emits an xtile::ExtractTileOp for the given tile info and argument.
absl::StatusOr<TensorValue> EmitParameterExtract(mlir::ImplicitLocOpBuilder& b,
                                                 const TileInfo& tile_info,
                                                 mlir::Value arg);

// Emits a sequence of HLO instructions within a specific scope.
//
// This function traverses the provided `hlo_instructions` in a
// defined-before-use order and emits the corresponding MLIR operations using
// the given `mlir::ImplicitLocOpBuilder`. It uses `emitted_values` to look up
// already emitted results for instructions, typically parameters or results
// from outer scopes. New results are added to the `emitted_values` map.
//
// Example usage within [EmitReduce] includes using it to emit the body of the
// `HloInstruction::to_apply` computation.
absl::StatusOr<TensorValue> EmitScope(
    mlir::ImplicitLocOpBuilder& b,
    absl::Span<const HloInstruction* const> instructions,
    absl::flat_hash_map<const HloInstruction*, TensorValue>& values);

// Same as HLO BroadcastInDims. The sorted indices in `dims` specify the
// mapping of the input dimensions to the output dimensions.
TensorValue BroadcastInDims(mlir::ImplicitLocOpBuilder& b, TensorValue value,
                            ::mlir::ArrayRef<int64_t> output_shape,
                            ::mlir::ArrayRef<int64_t> dims);

TensorValue Splat(mlir::ImplicitLocOpBuilder& b, ::mlir::Value value,
                  ::mlir::ArrayRef<int64_t> output_shape);

// Returns a named attribute for divisibility of triton pointer function
// arguments.
inline mlir::NamedAttribute GetDivisibilityAttr(mlir::ImplicitLocOpBuilder& b) {
  return b.getNamedAttr(kTritonDivisibilityAttr,
                        b.getIntegerAttr(b.getI32Type(), 16));
}

mlir::Value UnsignedIntegerToSignlessInteger(mlir::OpBuilder& builder,
                                             mlir::Value value);

// Function to get the permutation vector from a MemRefType.
// The motivation for extracting it from getStridesAndOffset vs directly from
// xtile.layout is that when we fold memrefs (such as in a transpose) it
// will have a generic strided layout that does not directly encode the
// permutation.
absl::StatusOr<llvm::SmallVector<int64_t>> GetPermutationMinorToMajor(
    mlir::MemRefType memref);

// Function to get a MemRefType from a Shape.
absl::StatusOr<mlir::MemRefType> GetMemRefType(const Shape& shape,
                                               mlir::Type element_type);

// Function to get the MLIR type from a PrimitiveType.
absl::StatusOr<mlir::Type> GetMlirType(
    mlir::ImplicitLocOpBuilder& b, PrimitiveType type,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc);

// Per-peer output buffer indexing info for a root HLO instruction.
//
// Example:
//   ag = f32[4,32] all-gather(p0 /*f32[4,8]*/), dimensions={1},
//     replica_groups={{0,1,2,3},{4,5,6,7}}
//   ROOT out = f32[4,32] negate(ag)
//
//   Tiling space for out: d0 (axis 0), d1 (axis 1), d2 (kReplica, size 4).
//   Result for out: {collective_dim=1, replica_dim_id=d2, world_size=4}.
//   Note: collective_dim is the axis in out's shape (where xtile.insert
//   writes), which matches dimensions={1} through elementwise/GTE ops.
//   Rank r in its group writes columns [r*8, r*8+8) of axis 1 into every
//   peer's buffer (peer p = d2).
struct RootPeerBufferInfo {
  // Axis of root_hlo.shape() split across ranks (e.g. the gather dimension).
  int64_t collective_dim;
  // kReplica tiled dimension; its value selects the peer's output buffer.
  gpu::TiledDimId replica_dim_id;
  // Number of peers in one replica group (not the total device count).
  int64_t world_size;
};

// Returns per-peer output buffer info if `root_hlo` has a dimension with
// `PeerIndexing::kPerPeerBuffer` in `tiling_space`.
std::optional<RootPeerBufferInfo> GetRootPeerBufferInfo(
    const gpu::TilingSpace& tiling_space, const HloInstruction& root_hlo);

// Collective signature configuration for `xtile::EntryFuncOp`.
struct CollectiveEntrySpec {
  // Per-leaf-result mask: true when the result argument is a peer pointer
  // table (`memref<world_size x i64>`) rather than a local tensor memref.
  llvm::SmallVector<bool> peer_table_results;
  int32_t num_scratch_buffers = 0;
  bool has_signal_and_rank = false;
  int64_t world_size = 0;
};

// Returns the I/O memref argument types (`[inputs..., outputs...]`) for
// `fusion`.
absl::StatusOr<llvm::SmallVector<mlir::Type>> GetFnArgTypes(
    mlir::ImplicitLocOpBuilder& b, const HloFusionInstruction& fusion,
    const CollectiveEntrySpec& collective_spec,
    const std::optional<stream_executor::GpuComputeCapability>& gpu_cc);

absl::StatusOr<TensorValue> EmitTiledReshape(mlir::ImplicitLocOpBuilder& b,
                                             llvm::ArrayRef<int64_t> tile_sizes,
                                             TensorValue input);

// Trivial dimensions in output might be tiled with tile size > 1 and a
// simple reshape op will fail as tile size of input and output are
// different. For example:
// f32[1,8] result = reshape(f32[2,4] operand)
// where `result` has tile sizes [2,8]. Simple reshape will fail as we go from
// 8 to 16 elements in a tile.
// But if we represent this as a reshape followed by a broadcast
//   [2,4] - reshape -> [8] - broadcast -> [1,8]
// Broadcast handles the expansion of the tile size.
absl::StatusOr<TensorValue> EmitTiledBroadcastedReshape(
    mlir::ImplicitLocOpBuilder& b, const Shape& output_shape,
    llvm::ArrayRef<int64_t> output_tile_sizes, TensorValue input);

TensorValue EmitTiledTranspose(mlir::ImplicitLocOpBuilder& b,
                               llvm::ArrayRef<int64_t> tile_sizes,
                               llvm::SmallVector<int64_t> dimensions,
                               TensorValue input);

// Emits a reduction computation (two scalar arguments of `element_type`) as
// the region of `reduction`.
absl::Status EmitReduceComputation(mlir::ImplicitLocOpBuilder& b,
                                   PrimitiveType element_type,
                                   const HloComputation* reduction_computation,
                                   mlir::Operation* reduction);

// Where a tile goes in a peer scratch buffer.
struct PeerScratchOffsetParams {
  const Shape& shape;       // Shape of the whole scratch buffer.
  mlir::Value block_index;  // GPU slice index; null when dim 0 is not outer.
  // Launch counter for alternating two buffer copies; nullopt for single copy.
  std::optional<mlir::Value> kernel_epoch;
  int64_t scratch_buffer_alignment_bytes;
};

// Returns how far into a peer's scratch buffer a tile starts, in elements.
//
// Example: f32[2,4,8] on 2 GPUs (32 floats/slice, two copies):
//   copy 0: [ GPU 0: 0..31 ][ GPU 1: 32..63 ]
//   copy 1: [ GPU 0: 64..95 ][ GPU 1: 96..127 ]
//  - kernel_epoch = nullopt: one copy, so copy term is 0 (GPU slice only).
//  - kernel_epoch = epoch: two copies alternating by ((epoch - 1) % 2) * half.
//  - If dim 0 is outer in memory, adds block_index * slice_elems.
//  - Returns null Value when both GPU-slice and copy terms are 0.
absl::StatusOr<mlir::Value> ComputePeerScratchOffset(
    mlir::ImplicitLocOpBuilder& b, const PeerScratchOffsetParams& params);

// Tile shape and indexing inputs shared by send and receive.
struct PeerTile {
  const Shape& shape;                // Full scratch buffer shape, rank >= 1.
  mlir::RankedTensorType tile_type;  // Tile shape (dim 0 == 1) and dtype.
  mlir::ValueRange tile_offsets;     // [0] is peer GPU on send / src on read.
  llvm::ArrayRef<int64_t> tile_strides;
  std::optional<mlir::Value> kernel_epoch;  // Launch counter if two copies.
  int64_t scratch_buffer_alignment_bytes;
};

// Where EmitPeerOp gets the scratch buffer pointer from.
// Example: 4 GPUs, 2 exchanges (slots 0 and 1).
//
// - ScratchTable: one kernel argument per exchange, each a table of 4
//   pointers, one per GPU.
//     (%tbl0: memref<4xi64>, %tbl1: memref<4xi64>, ...)
//     slot 1, GPU 2 -> select_buffer %tbl1[2]
//
// - FlatScratchTable: one kernel argument holds every table back to back.
//     (%tbl: memref<8xi64>, ...)   // [slot 0: gpu 0..3][slot 1: gpu 0..3]
//     slot 1, GPU 2 -> select_buffer %tbl[1 * 4 + 2]
//   dynamic_slot_offset is set when one loop handles many same-shaped ops,
//   so the slot is only known at run time.
//
// - PreloadedScratch: not a kernel argument. The scratch pointer was loaded
//   once at kernel start, so no pointer load is needed here. Used when the
//   pointer is fixed for the whole block. Not used when one block sends to
//   several peers, or in same-shape loops.
struct PreloadedScratch {
  mlir::Value buffer;
};
struct ScratchTable {
  int64_t slot;
};
struct FlatScratchTable {
  int64_t slot;
  // Loop variable added to slot when one loop handles many same-shaped ops.
  std::optional<mlir::Value> dynamic_slot_offset;
};
using ScratchSource =
    std::variant<PreloadedScratch, ScratchTable, FlatScratchTable>;

// Writes value into the peer GPU's scratch buffer (first half of @all_to_all).
// Example: on 2 GPUs, GPU 0 writes its 1x16x16 tile into slot 0 on GPU 1.
absl::Status EmitPeerSend(mlir::ImplicitLocOpBuilder& b, xtile::EntryFuncOp fn,
                          const PeerTile& tile, const ScratchSource& source,
                          TensorValue value);

// Reads a tile from this GPU's own scratch buffer after the barrier.
// Example: after the barrier, GPU 1 reads peer 0's 1x16x16 tile from slot 0.
absl::StatusOr<TensorValue> EmitPeerReceive(mlir::ImplicitLocOpBuilder& b,
                                            xtile::EntryFuncOp fn,
                                            const PeerTile& tile,
                                            const ScratchSource& source);
}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_CODEGEN_EMITTER_HELPERS_H_
