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

#include "xla/hlo/analysis/tiling/tiling_space.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/constraint_expression.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_invariants.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/hlo/utils/reduction_kind_utils.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

std::string HloPtrToString(const HloInstruction* hlo) {
  return hlo == nullptr ? "nullptr" : hlo->ToString();
}

std::string FormatConstraints(
    absl::Span<const ConstraintExpression> constraints) {
  if (constraints.empty()) {
    return "always satisfied";
  }
  return absl::StrJoin(constraints, " && ",
                       [&](std::string* out, const ConstraintExpression& c) {
                         std::string s = c.ToString();
                         absl::string_view sv = absl::StripSuffix(s, "\n");
                         if (constraints.size() > 1 && c.num_clauses() > 1) {
                           absl::StrAppend(out, "(", sv, ")");
                         } else {
                           absl::StrAppend(out, sv);
                         }
                       });
}

bool HasInstructionWithIndependentOutputs(
    const HloFusionAdaptor& fusion,
    absl::Span<const HloInstructionAdaptor> roots) {
  return HloBfsAnyOf(roots, fusion, [](HloInstructionAdaptor instr) {
    return HasIndependentOutputs(instr.instruction());
  });
}

absl::Status ValidateAnchor(const HloFusionAdaptor& fusion,
                            absl::Span<const HloInstructionAdaptor> roots,
                            bool has_independent_outputs,
                            const HloInstruction* absl_nullable anchor) {
  if (anchor == nullptr) {
    return absl::OkStatus();
  }
  if (has_independent_outputs) {
    return absl::InvalidArgumentError(
        "Multi-root fusions with independent outputs cannot use a single "
        "anchor; pass nullptr instead.");
  }
  if (anchor->opcode() == HloOpcode::kTuple) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Anchor ", anchor->name(),
        " cannot be a tuple instruction; pass the unwrapped tuple operand "
        "(tuple->operand(i)) instead."));
  }
  // Check fusion roots before ContainsInstruction because HloSubgraphFusion
  // can list a boundary instruction as a root without marking it as contained
  // in the fusion.
  const bool is_root =
      absl::c_any_of(roots, [anchor](const HloInstructionAdaptor& root) {
        return &root.instruction() == anchor;
      });
  if (is_root) {
    return absl::OkStatus();
  }
  if (!fusion.ContainsInstruction(anchor)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Anchor ", anchor->name(), " is not in the fusion."));
  }
  // TODO(b/599284276): Support internal anchor seeding.
  return absl::UnimplementedError(absl::StrCat(
      "Non-root anchor ", anchor->name(), " is not supported yet."));
}

bool IsTiledDimension(TilingSpace::DimensionSemantics type) {
  switch (type) {
    case TilingSpace::DimensionSemantics::kParallel:
    case TilingSpace::DimensionSemantics::kSequential:
      return true;
    case TilingSpace::DimensionSemantics::kReplica:
    case TilingSpace::DimensionSemantics::kWindowIndex:
      return false;
  }
  LOG(FATAL) << "Unexpected DimensionSemantics: " << static_cast<int>(type);
}

// Returns true if a valid tiling has to cover the full size of `dim` with one
// tile.
bool RequiresFullDimensionTile(const TilingSpace::DimensionInfo& dim) {
  if (dim.type != TilingSpace::DimensionSemantics::kSequential ||
      dim.hlo == nullptr || dim.hlo->opcode() != HloOpcode::kReduce) {
    return false;
  }
  // A reduction that is tiled along a reduced dimension accumulates across the
  // loop iterations in the element types of its outputs. Below 32 bits that is
  // only exact for min and max: e.g. a bf16 sum stops growing once the
  // accumulator is much larger than the partial sum of one iteration.
  bool has_low_precision_output = false;
  ShapeUtil::ForEachLeafShape(
      dim.hlo->shape(), [&](const Shape& shape, const ShapeIndex&) {
        const PrimitiveType type = shape.element_type();
        has_low_precision_output |= primitive_util::IsFloatingPointType(type) &&
                                    primitive_util::BitWidth(type) <= 16;
      });
  if (!has_low_precision_output) {
    return false;
  }
  const std::optional<ReductionKind> kind =
      MatchReductionComputation(dim.hlo->to_apply());
  return kind != ReductionKind::MIN && kind != ReductionKind::MAX;
}

bool IsTwoShotCollective(const HloInstruction& hlo) {
  absl::StatusOr<gpu::GpuBackendConfig> gpu_config =
      hlo.backend_config<gpu::GpuBackendConfig>();
  return gpu_config.ok() &&
         gpu_config->collective_backend_config().kernel_strategy() ==
             gpu::CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_TWO_SHOT;
}

SymbolicExprContext* RegisterAndGetSymbolicExprContext(
    mlir::MLIRContext* mlir_context) {
  RegisterSymbolicExprStorage(mlir_context);
  return GetSymbolicExprContext(mlir_context);
}

SymbolicExpr RebindSymbolicExpr(SymbolicExpr expr,
                                SymbolicExprContext* target_context) {
  if (!expr) {
    return expr;
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kConstant:
      return CreateSymbolicConstant(expr.GetValue(), target_context);
    case SymbolicExprType::kVariable:
      return CreateSymbolicVariable(expr.GetValue(), target_context);
    default:
      return CreateSymbolicBinaryOp(
          expr.GetType(), RebindSymbolicExpr(expr.GetLHS(), target_context),
          RebindSymbolicExpr(expr.GetRHS(), target_context), target_context);
  }
}

}  // namespace

int64_t GetResultDimensionOffset(const HloInstruction& hlo,
                                 int64_t result_index) {
  if (!hlo.shape().IsTuple()) {
    return result_index * hlo.shape().dimensions().size();
  }
  if (!HasIndependentOutputs(hlo)) {
    return 0;
  }
  int64_t offset = 0;
  for (int64_t i = 0; i < result_index; ++i) {
    offset += hlo.shape().tuple_shapes(i).dimensions().size();
  }
  return offset;
}

bool HasUniformOutputTiles(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kReduce, HloOpcode::kScatter>(&hlo) &&
         hlo.shape().IsTuple();
}

llvm::DenseMap<SymbolicExpr, SymbolicExpr> GetTileSizeReplacementMap(
    const TilingSpace& tiling_space) {
  SymbolicExprContext* ctx = tiling_space.symbolic_expr_context();
  llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  const bool has_per_output_tiles = tiling_space.HasPerOutputTiles();
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacement_map;
  for (const TilingSpace::DimensionInfo& dim : dims) {
    const int64_t tile_size = *dim.tile_size;
    replacement_map[CreateSymbolExpr(dim.id.value(), ctx)] =
        CreateSymbolicConstant(tile_size, ctx);
    // If the tile size covers the dimension, replace the dimension with 0,
    // except for a variadic peer-buffer dimension that the scheduler pushes out
    // of bounds on padded programs.
    const bool is_variadic_peer_buffer_dim =
        has_per_output_tiles && dim.peer_dim.has_value() &&
        dim.peer_dim->mode == TilingSpace::PeerIndexing::kPerPeerBuffer;
    if (tiling_space.GetNumTiles(dim) == 1 && !is_variadic_peer_buffer_dim) {
      replacement_map[CreateDimExpr(dim.id.value(), ctx)] =
          CreateSymbolicConstant(0, ctx);
    }
  }
  return replacement_map;
}

TilingSpace::TilingSpace(
    SymbolicExprContext* absl_nonnull symbolic_expr_context)
    : symbolic_expr_context_(symbolic_expr_context) {}

TilingSpace::TilingSpace(mlir::MLIRContext* absl_nonnull mlir_context)
    : TilingSpace(RegisterAndGetSymbolicExprContext(mlir_context)) {}

mlir::MLIRContext* absl_nullable TilingSpace::mlir_context() const {
  return symbolic_expr_context_ != nullptr
             ? symbolic_expr_context_->mlir_context()
             : nullptr;
}

std::string TilingSpace::DimensionInfo::ToString() const {
  std::stringstream ss;
  absl::string_view type_str = "sequential";
  if (type == DimensionSemantics::kParallel) {
    type_str = "parallel";
  } else if (type == DimensionSemantics::kReplica) {
    type_str = "replica";
  } else if (type == DimensionSemantics::kWindowIndex) {
    type_str = "window";
  }
  ss << id << " type: " << type_str << " size: " << dimension_size;
  if (tile_size.has_value()) {
    ss << " tile size: " << *tile_size;
  }
  ss << " dim ID:" << dim_position << " hlo: " << HloPtrToString(hlo);
  return ss.str();
}

bool TilingSpace::RTVarInfo::is_index_tensor() const {
  if (!index_vector_slice.has_value() || hlo == nullptr) {
    return false;
  }
  int64_t rank = hlo->shape().dimensions().size();
  int64_t num_index_dims = rank - (index_vector_slice->dim < rank ? 1 : 0);
  return num_index_dims > 0;
}

void TilingSpace::AppendDimension(const HloInstruction* hlo,
                                  int64_t dim_position, int64_t dim_size,
                                  DimensionSemantics dim_type) {
  dimensions_.push_back(DimensionInfo{TiledDimId(dimensions_.size()), dim_size,
                                      dim_type, hlo, dim_position});
  hlo_to_dimension_[std::make_pair(hlo, dim_position)] = &dimensions_.back();
}

void TilingSpace::AppendRTVar(
    const HloInstruction* hlo, int64_t operand_id, const HloInstruction* rt_var,
    int64_t upper_bound,
    std::optional<RTVarInfo::IndexVectorSlice> index_vector_slice) {
  rt_vars_.push_back(RTVarInfo{
      static_cast<int64_t>(rt_vars_.size()),
      Interval{0, upper_bound},
      rt_var,
      index_vector_slice,
  });
  hlo_to_rt_var_[std::make_pair(hlo, operand_id)].push_back(&rt_vars_.back());
}

void TilingSpace::AppendRootTile(OpTile root_tile) {
  CHECK_EQ(&root_tile.tiling_space(), this);
  tiled_roots_.push_back(std::move(root_tile));
}

absl::Status TilingSpace::ProcessInstruction(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    case HloOpcode::kDot:
    case HloOpcode::kScaledDot:
      ProcessDotLike(hlo);
      break;
    case HloOpcode::kReduce:
      ProcessReduce(hlo);
      break;
    case HloOpcode::kReduceWindow:
      ProcessReduceWindow(hlo);
      break;
    case HloOpcode::kAllGather:
      // TODO(b/579307586): Remove collective-specific check once phase-based
      // collective codegen supersedes `kReplica` tiling.
      if (IsTwoShotCollective(hlo)) {
        ABSL_RETURN_IF_ERROR(AddReplicaDimensions(
            hlo, Cast<HloAllGatherInstruction>(&hlo)->all_gather_dimension(),
            PeerIndexing::kPerPeerBuffer));
      }
      break;
    case HloOpcode::kReduceScatter:
      ABSL_RETURN_IF_ERROR(AddReplicaDimensions(
          hlo, Cast<HloReduceScatterInstruction>(&hlo)->scatter_dimension(),
          PeerIndexing::kStridedWithinShard));
      break;
    case HloOpcode::kScan:
      return ProcessScan(hlo);
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
      ProcessDynamicIndex(hlo);
      break;
    case HloOpcode::kGather:
      return ProcessGather(hlo);
    case HloOpcode::kScatter:
      return ProcessScatter(hlo);
    case HloOpcode::kGetTupleElement:
      ProcessGetTupleElement(hlo);
      break;
    case HloOpcode::kRaggedDot:
      ProcessRaggedDot(hlo);
      break;
    default:
      if (HloInstruction::IsOpElementwise(hlo.opcode())) {
        for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
          auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
          if (it != hlo_to_dimension_.end()) {
            const DimensionInfo* dim_info = it->second;
            for (const HloInstruction* operand : hlo.operands()) {
              if (operand->shape().dimensions().size() ==
                  hlo.shape().dimensions().size()) {
                hlo_to_dimension_[std::make_pair(operand, i)] = dim_info;
              }
            }
          }
        }
      }
      // TODO(goncharov): should have a explicit list of supported instructions?
      break;
  }
  return absl::OkStatus();
}

// Add dot contraction dimensions in the order of contracting dimensions.
void TilingSpace::ProcessDotLike(const HloInstruction& hlo) {
  for (const SequentialDimension& dim : GetSequentialDimensions(hlo)) {
    AppendDimension(&hlo, dim.dim_position, dim.dimension_size,
                    DimensionSemantics::kSequential);
  }
}

// Add reduction dimensions.
void TilingSpace::ProcessReduce(const HloInstruction& hlo) {
  for (const SequentialDimension& dim : GetSequentialDimensions(hlo)) {
    AppendDimension(&hlo, dim.dim_position, dim.dimension_size,
                    DimensionSemantics::kSequential);
  }
}

// Adds a `kReplica` dimension for each output of `hlo` and links it to
// `peer_dim` (gather dim for two-shot all-gather, scatter dim for
// reduce-scatter). One-shot all-gathers derive the peer from the output tile
// offset and need no extra dimension.
absl::Status TilingSpace::AddReplicaDimensions(const HloInstruction& hlo,
                                               int64_t peer_dim,
                                               PeerIndexing mode) {
  const int64_t num_replicas = Cast<HloCollectiveInstruction>(&hlo)
                                   ->device_list()
                                   ->num_devices_per_group();
  if (num_replicas <= 1) {
    return absl::OkStatus();
  }
  const int64_t num_results = hlo.operand_count();
  const int64_t total_result_dims = GetResultDimensionOffset(hlo, num_results);
  for (int64_t result_index = 0; result_index < num_results; ++result_index) {
    auto it = hlo_to_dimension_.find(std::make_pair(
        &hlo, GetResultDimensionOffset(hlo, result_index) + peer_dim));
    if (it == hlo_to_dimension_.end()) {
      return absl::UnimplementedError(absl::StrCat(
          "Peer dimension ", peer_dim, " of output ", result_index, " of ",
          hlo.name(),
          " could not be located in the tiling space. Only get-tuple-element "
          "and elementwise instructions are supported between a ",
          HloOpcodeString(hlo.opcode()), " and the fusion root."));
    }
    const TiledDimId peer_dim_id = it->second->id;
    AppendDimension(&hlo, total_result_dims + result_index, num_replicas,
                    DimensionSemantics::kReplica);
    dimensions_[peer_dim_id.value()].peer_dim =
        PeerDimInfo{dimensions_.back().id, mode};
  }
  return absl::OkStatus();
}

// Register sequential dimensions and RTVars for a kRaggedDot instruction.
//
// --- kRaggedNonContracting ---
//   Shape: LHS (M_total, K) × RHS (G, K, N) × group_sizes (G,) → (M_total, N)
//   G is NOT in the output → registered as kSequential outer loop.
//   K (contracting) → kSequential.
//   M, N are already kParallel from root processing.
//
//   RTVar (ragged_dot, 2): group_size[g]
//     Array RTVar indexed by the G sequential dim's loop IV.
//     Used to build the runtime M-dimension upper-bound mask.
//   last_m (= sum of group_sizes[0..g-1]):
//     NOT an RTVar.  The emitter maintains it as a loop-carried iter_arg
//     of the G scf::ForOp and adds it directly to M pointer arithmetic.
//
// --- kRaggedContracting ---
//   Shape: LHS (M_total, K) × RHS (K, N) × group_sizes (G,) → (G, K, N)
//   G IS in the output (dim 0) → kParallel (from root processing).
//   Programs are assigned to (g, k_tile, n_tile) output tiles.
//   G is a tile-ownership dimension, never a scan loop.
//   M (ragged contracting) → kSequential (inner accumulation per tile).
//
//   RTVar (ragged_dot, 2):  group_size[g]
//     Bounds the M sequential loop for each group.
//   RTVar (ragged_dot, -1): start_m[g]   (absolute M offset / prefix sum)
//     Provides the absolute M offset.  G is kParallel so no loop-carried
//     last_m.  How each of these RTVars is materialized at emit time (a
//     per-iteration load vs. an explicit prefix-sum loop) is decided by the
//     emitter based on the ragged-dot variant; see EmitRaggedDot.
void TilingSpace::ProcessRaggedDot(const HloInstruction& hlo) {
  for (const SequentialDimension& dim : GetSequentialDimensions(hlo)) {
    AppendDimension(&hlo, dim.dim_position, dim.dimension_size,
                    DimensionSemantics::kSequential);
  }

  const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&hlo);
  const RaggedDotDimensionNumbers& ragged_dims =
      ragged_dot->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();

  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  const Shape& lhs_shape = hlo.operand(0)->shape();
  const HloInstruction* group_sizes_hlo = hlo.operand(2);
  const int64_t M_total = lhs_shape.dimensions(lhs_ragged_dim);

  // Determine the ragged mode by checking where the ragged dim appears.
  const bool is_batch =
      absl::c_count(dot_dims.lhs_batch_dimensions(), lhs_ragged_dim) > 0;
  const bool is_contracting =
      absl::c_count(dot_dims.lhs_contracting_dimensions(), lhs_ragged_dim) > 0;

  if (is_batch) {
    return;  // No RTVar needed — computation = regular batched dot.
  }

  if (!is_contracting) {
    // group_size[g]: array RTVar — at emit time load group_sizes[g_loop_iv].
    // The emitter uses this to mask the M dimension: offs_m < group_size_g.
    // last_m is NOT registered here; it is a loop-carried iter_arg maintained
    // by the emitter (see EmitRaggedDot, kRaggedNonContracting).
    AppendRTVar(&hlo, /*operand_id=*/2, group_sizes_hlo,
                /*upper_bound=*/M_total);
    return;
  }

  // group_size[g]: RTVar bounding the M sequential loop per group.
  // Keyed at operand_id=2.  Materialized by the emitter as a load of
  // group_sizes[g] (see EmitRaggedDot, kRaggedContracting).
  AppendRTVar(&hlo, /*operand_id=*/2, group_sizes_hlo,
              /*upper_bound=*/M_total);

  // start_m[g]: absolute M offset for the group.  Keyed at the sentinel
  // operand_id=-1 to distinguish it from the group_size RTVar above (both
  // reference the same group_sizes hlo).  Materialized by the emitter as an
  // explicit prefix sum over group_sizes[0..g-1] (see EmitRaggedDot,
  // kRaggedContracting), since G is kParallel and there is no loop-carried
  // last_m to accumulate it.
  AppendRTVar(&hlo, /*operand_id=*/-1, group_sizes_hlo,
              /*upper_bound=*/M_total);
}

// Ensure scan dimensions are sequential within the thread block.
absl::Status TilingSpace::ProcessScan(const HloInstruction& hlo) {
  auto scan = Cast<HloScanInstruction>(&hlo);
  int64_t scan_dim_idx = scan->scan_dimension();

  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, scan_dim_idx));
  if (it == hlo_to_dimension_.end()) {
    // Otherwise the scan dimension would stay parallel and each block would
    // compute an independent prefix sum of its tile.
    return absl::UnimplementedError(absl::StrCat(
        "Scan dimension ", scan_dim_idx, " of ", hlo.name(),
        " could not be located in the tiling space. Only get-tuple-element and "
        "elementwise instructions are supported between a scan and the fusion "
        "root."));
  }

  dimensions_[it->second->id.value()].type = DimensionSemantics::kSequential;
  dimensions_[it->second->id.value()].hlo = &hlo;
  return absl::OkStatus();
}

// Add offsets of dynamic slice or dynamic update slice.
void TilingSpace::ProcessDynamicIndex(const HloInstruction& hlo) {
  const auto* dyn_index = Cast<HloDynamicIndexInstruction>(&hlo);
  const int64_t first_index_num = dyn_index->first_index_operand_number();
  const Shape& input_shape = dyn_index->operand(0)->shape();
  absl::Span<const int64_t> slice_sizes =
      hlo.opcode() == HloOpcode::kDynamicSlice
          ? absl::MakeConstSpan(
                Cast<HloDynamicSliceInstruction>(&hlo)->dynamic_slice_sizes())
          : Cast<HloDynamicUpdateSliceInstruction>(&hlo)
                ->update()
                ->shape()
                .dimensions();
  for (auto [dim, slice_size] : llvm::enumerate(slice_sizes)) {
    const int64_t operand_id = dim + first_index_num;
    CHECK(dyn_index->operand(operand_id)->shape().dimensions().empty())
        << "b/118437727: Old form, not supported.";
    AppendRTVar(&hlo, operand_id, dyn_index->operand(operand_id),
                input_shape.dimensions(dim) - slice_size);
  }
}

void TilingSpace::ProcessReduceWindow(const HloInstruction& hlo) {
  const auto* reduce_window = Cast<HloReduceWindowInstruction>(&hlo);
  const int64_t output_rank = GetFirstShape(reduce_window).dimensions().size();
  for (const auto& [dim, window_dim] :
       llvm::enumerate(reduce_window->window().dimensions())) {
    if (window_dim.size() > 1) {
      AppendDimension(&hlo, output_rank + dim, window_dim.size(),
                      DimensionSemantics::kWindowIndex);
    }
  }
}

absl::Status TilingSpace::ProcessGather(const HloInstruction& hlo) {
  const auto* gather = Cast<HloGatherInstruction>(&hlo);
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  // Single-indexed gather with no batching dimensions uses a single runtime
  // variable for the dynamic slice offset in `operand(1)`.
  if (dnums.start_index_map_size() != 1 ||
      !dnums.operand_batching_dims().empty() ||
      !dnums.start_indices_batching_dims().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Only gather with a single indexed dimension and no batching "
        "dimensions is supported in ",
        gather->ToString()));
  }
  int64_t indexed_dim = dnums.start_index_map(0);
  int64_t slice_size = gather->gather_slice_sizes()[indexed_dim];
  const Shape& operand_shape = gather->operand(0)->shape();
  AppendRTVar(&hlo, /*operand_id=*/1, gather->operand(1),
              operand_shape.dimensions(indexed_dim) - slice_size,
              RTVarInfo::IndexVectorSlice{/*dim=*/dnums.index_vector_dim(),
                                          /*index=*/0});
  return absl::OkStatus();
}

absl::Status TilingSpace::ProcessScatter(const HloInstruction& hlo) {
  const auto* scatter = Cast<HloScatterInstruction>(&hlo);
  const int64_t num_operands = scatter->scatter_operand_count();
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  if (!IsSimplifiedScatter(scatter) || !dnums.input_batching_dims().empty() ||
      !dnums.scatter_indices_batching_dims().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Only simplified scatter without batching dimensions is supported in ",
        scatter->ToString()));
  }
  if (dnums.scatter_dims_to_operand_dims().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Scatter with empty scatter_dims_to_operand_dims is not supported in ",
        scatter->ToString()));
  }
  const Shape& operand_shape = scatter->scatter_operands()[0]->shape();
  const Shape& updates_shape = scatter->scatter_updates()[0]->shape();
  for (auto [idx, scattered_dim] :
       llvm::enumerate(dnums.scatter_dims_to_operand_dims())) {
    int64_t slice_size = updates_shape.dimensions(1 + scattered_dim);
    AppendRTVar(
        &hlo, /*operand_id=*/num_operands, scatter->scatter_indices(),
        operand_shape.dimensions(scattered_dim) - slice_size,
        RTVarInfo::IndexVectorSlice{/*dim=*/1,
                                    /*index=*/static_cast<int64_t>(idx)});
  }
  return absl::OkStatus();
}

const Shape& GetFirstShape(const HloInstruction* instr, int64_t index) {
  return instr->shape().IsTuple()
             ? ShapeUtil::GetSubshape(instr->shape(), {index})
             : instr->shape();
}

// Propagate dimensions from get-tuple-element to its operand.
void TilingSpace::ProcessGetTupleElement(const HloInstruction& hlo) {
  const int64_t offset =
      GetResultDimensionOffset(*hlo.operand(0), hlo.tuple_index());
  for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
    auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
    if (it != hlo_to_dimension_.end()) {
      const DimensionInfo* dim_info = it->second;
      hlo_to_dimension_[std::make_pair(hlo.operand(0), offset + i)] = dim_info;
    }
  }
}

void TilingSpace::ProcessElementwise(const HloInstructionAdaptor& adaptor) {
  const HloInstruction& hlo = adaptor.instruction();
  int64_t rank = hlo.shape().dimensions().size();
  for (const HloInstructionAdaptor& operand : adaptor.GetOperands()) {
    const HloInstruction* operand_hlo = &operand.instruction();
    if (GetFirstShape(operand_hlo).dimensions() != hlo.shape().dimensions()) {
      continue;
    }
    for (int64_t i = 0; i < rank; ++i) {
      auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
      if (it != hlo_to_dimension_.end()) {
        // Do not overwrite: the operand may own the dimension already, for
        // example as another root of a multi-output fusion.
        hlo_to_dimension_.insert({std::make_pair(operand_hlo, i), it->second});
      }
    }
  }
}

std::string TilingSpace::ToString() const {
  std::stringstream ss;
  ss << "Dimensions:\n";
  for (const auto& dim : dimensions_) {
    ss << dim.ToString() << "\n";
  }
  if (!rt_vars_.empty()) {
    ss << "Runtime variables:\n";
    for (const auto& rt_var : rt_vars_) {
      ss << rt_var.id << " bounds: " << rt_var.bounds
         << " hlo: " << HloPtrToString(rt_var.hlo) << "\n";
    }
  }
  ss << "Root tiles:\n";
  for (const auto& [index, tile] : llvm::enumerate(tiled_roots_)) {
    ss << index << " root tile: " << tile.ToString(/*print_variables=*/false)
       << "\n";
  }
  if (!IsUnconstrained()) {
    ss << "Constraints:\n" << FormatConstraints(constraints_) << "\n";
  }
  return ss.str();
}

llvm::SmallVector<std::string> TilingSpace::GetVariableNames() const {
  const int64_t num_dims = dimensions_.size();
  const int64_t num_rt = rt_vars_.size();
  llvm::SmallVector<std::string> var_names;
  var_names.reserve(2 * num_dims + num_rt);
  for (int64_t i = 0; i < num_dims; ++i) {
    var_names.push_back(absl::StrCat("tid_", i));
  }
  for (int64_t i = 0; i < num_dims; ++i) {
    var_names.push_back(absl::StrCat("ts_", i));
  }
  for (int64_t i = 0; i < num_rt; ++i) {
    var_names.push_back(absl::StrCat("rt_", i));
  }
  return var_names;
}

std::string TilingSpace::ToString(SymbolicExpr expr) const {
  if (!expr) {
    return "null";
  }
  llvm::SmallVector<std::string> var_names = GetVariableNames();
  absl::Span<const std::string> span = var_names;
  return xla::ToString(expr, span.subspan(0, num_dimensions()),
                       span.subspan(num_dimensions()));
}

bool TilingSpace::HasDimension(const HloInstruction& hlo,
                               int64_t dim_position) const {
  return hlo_to_dimension_.contains(std::make_pair(&hlo, dim_position));
}
const TilingSpace::DimensionInfo& TilingSpace::GetDimensionInfo(
    const HloInstruction& hlo, int64_t dim_position) const {
  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, dim_position));
  CHECK(it != hlo_to_dimension_.end())
      << "Dimension not found for " << hlo.ToString() << " dimension "
      << dim_position;
  return *it->second;
}

bool TilingSpace::HasPerPeerBuffer(const HloInstruction& hlo,
                                   int64_t dim_position) const {
  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, dim_position));
  return it != hlo_to_dimension_.end() && it->second->peer_dim.has_value() &&
         it->second->peer_dim->mode == PeerIndexing::kPerPeerBuffer;
}

std::optional<const TilingSpace::RTVarInfo*> TilingSpace::GetRTVarInfo(
    const HloInstruction& hlo, int64_t operand_id,
    int64_t index_vector_coord) const {
  auto it = hlo_to_rt_var_.find(std::make_pair(&hlo, operand_id));
  if (it == hlo_to_rt_var_.end() || index_vector_coord < 0 ||
      index_vector_coord >= static_cast<int64_t>(it->second.size())) {
    return std::nullopt;
  }
  return it->second[index_vector_coord];
}

absl::Span<const TilingSpace::RTVarInfo* const> TilingSpace::GetRTVarInfos(
    const HloInstruction& hlo, int64_t operand_id) const {
  auto it = hlo_to_rt_var_.find(std::make_pair(&hlo, operand_id));
  if (it == hlo_to_rt_var_.end()) {
    return {};
  }
  return it->second;
}

bool TilingSpace::HasPerOutputTiles(const HloInstructionAdaptor& hlo) const {
  return HasIndependentOutputs(hlo.instruction());
}

bool TilingSpace::HasPerOutputTiles() const {
  return absl::c_any_of(hlo_to_dimension_, [](const auto& kv) {
    return HasIndependentOutputs(*kv.first.first);
  });
}

llvm::SmallVector<int64_t, 4> TilingSpace::ExpandTileSizes(
    absl::Span<const int64_t> tile_sizes) const {
  llvm::SmallVector<int64_t, 4> full_tile_sizes;
  full_tile_sizes.reserve(dimensions_.size());
  size_t tile_size_index = 0;
  for (const DimensionInfo& dim : dimensions_) {
    if (!IsTiledDimension(dim.type)) {
      full_tile_sizes.push_back(1);
    } else {
      CHECK_LT(tile_size_index, tile_sizes.size())
          << "Too few tile sizes provided for TilingSpace: got "
          << tile_sizes.size() << " ([" << absl::StrJoin(tile_sizes, ", ")
          << "]), expected one per tiled dimension.\n"
          << ToString();
      full_tile_sizes.push_back(tile_sizes[tile_size_index++]);
    }
  }
  CHECK_EQ(tile_size_index, tile_sizes.size())
      << "Too many tile sizes provided for TilingSpace: got "
      << tile_sizes.size() << " ([" << absl::StrJoin(tile_sizes, ", ")
      << "]), expected " << tile_size_index << " tiled dimensions.\n"
      << ToString();
  return full_tile_sizes;
}

absl::Status TilingSpace::AssignTileSizes(
    absl::Span<const int64_t> tile_sizes) {
  if (!is_symbolic_) {
    return absl::InternalError(
        "Tile sizes have already been assigned to this tiling space.");
  }
  if (absl::c_any_of(tile_sizes, [](int64_t ts) { return ts <= 0; })) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Tile sizes must be positive, got: %s",
                        absl::StrJoin(tile_sizes, ",")));
  }
  if (!IsSatisfiedBy(tile_sizes)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Tile sizes %s do not satisfy constraints: %s",
        absl::StrJoin(tile_sizes, ","), FormatConstraints(constraints_)));
  }
  is_symbolic_ = false;

  llvm::SmallVector<int64_t, 4> full_tile_sizes = ExpandTileSizes(tile_sizes);
  for (auto [dim, tile_size] : llvm::zip(dimensions_, full_tile_sizes)) {
    dim.tile_size = tile_size;
  }

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacement_map =
      GetTileSizeReplacementMap(*this);

  InitSimplificationIndexing();

  for (auto& tiled_root : tiled_roots_) {
    tiled_root.Replace(replacement_map);
    tiled_root.Simplify();
  }
  return absl::OkStatus();
}

namespace {

const Shape& GetRootTilingShape(const HloInstruction& root_hlo,
                                bool is_in_place_dus) {
  if (is_in_place_dus) {
    return Cast<HloDynamicUpdateSliceInstruction>(&root_hlo)->update()->shape();
  }
  if (root_hlo.opcode() == HloOpcode::kScatter) {
    return Cast<HloScatterInstruction>(&root_hlo)
        ->scatter_updates()[0]
        ->shape();
  }
  return GetFirstShape(&root_hlo);
}

}  // namespace

absl::Status TilingSpace::InitializeDimensions(
    absl::Span<const HloInstructionAdaptor> roots) {
  TF_RET_CHECK(dimensions_.empty()) << "Already initialized.";
  const bool is_in_place_dus =
      !roots.empty() && CanTileDynamicUpdateSliceInPlace(roots[0].parent());

  for (const auto& root : roots) {
    const Shape& root_shape = root.shape();
    const HloInstruction& root_hlo = root.instruction();
    if (!root_shape.IsArray() && root.opcode() != HloOpcode::kReduce &&
        root.opcode() != HloOpcode::kReduceWindow &&
        root.opcode() != HloOpcode::kScan &&
        root.opcode() != HloOpcode::kScatter) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported root shape ", root_shape.ToString(),
                       " for root ", root_hlo.ToString()));
    }

    const Shape& shape = GetRootTilingShape(root_hlo, is_in_place_dus);
    for (auto [index, dim] : llvm::enumerate(shape.dimensions())) {
      DimensionSemantics dim_type = DimensionSemantics::kParallel;
      if (root.opcode() == HloOpcode::kScan) {
        auto scan = Cast<HloScanInstruction>(&root_hlo);
        if (index == scan->scan_dimension()) {
          dim_type = DimensionSemantics::kSequential;
        }
      } else if (root.opcode() == HloOpcode::kScatter && index == 0) {
        dim_type = DimensionSemantics::kSequential;
      }
      AppendDimension(&root_hlo, index, dim, dim_type);
    }
  }
  return absl::OkStatus();
}

absl::Status TilingSpace::InitializeDimensionsForSameShapeMultiOutputFusion(
    absl::Span<const HloInstructionAdaptor> roots) {
  TF_RET_CHECK(dimensions_.empty()) << "Already initialized.";
  TF_RET_CHECK(!roots.empty()) << "Roots cannot be empty.";
  TF_RET_CHECK(
      IsSameShapeMultiOutputFusion(roots, Shape::Equal().IgnoreElementType()))
      << "Roots have different shapes.";

  // This handles the specific case where all roots of a multi-output fusion
  // share the same shape (ignoring element type). We assume we can reuse the
  // same tiling for every root. This lets us significantly reduce the search
  // space.

  const HloInstructionAdaptor& first_root = roots[0];
  absl::Span<const HloInstructionAdaptor> rest_roots = roots.subspan(1);

  ABSL_RETURN_IF_ERROR(InitializeDimensions({first_root}));

  // Propagate the dimensions from the first root to the rest of the roots.
  // We can reuse the first root's `dimensions_` because all roots have the
  // same tiling shape (including update slice shapes for in-place DUS fusions).
  for (int64_t index = 0; index < dimensions_.size(); ++index) {
    const DimensionInfo& dim_info =
        GetDimensionInfo(first_root.instruction(), index);

    for (const HloInstructionAdaptor& root : rest_roots) {
      hlo_to_dimension_[std::make_pair(&root.instruction(), index)] = &dim_info;
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<TilingSpace>> TilingSpace::Create(
    const HloFusionAdaptor& fusion, mlir::MLIRContext* ctx,
    const HloInstruction* absl_nullable anchor) {
  return Create(fusion, RegisterAndGetSymbolicExprContext(ctx), anchor);
}

absl::StatusOr<std::unique_ptr<TilingSpace>> TilingSpace::Create(
    const HloFusionAdaptor& fusion, SymbolicExprContext* ctx,
    const HloInstruction* absl_nullable anchor) {
  auto tiling_space = std::make_unique<TilingSpace>(ctx);
  auto roots = fusion.GetRoots();
  TF_RET_CHECK(!roots.empty()) << "Fusion has no roots";

  // Append dimensions. This is necessary because symbols are created using the
  // total number of dimensions, which needs to be known before any symbols are
  // generated.
  const HloModule* module = fusion.GetRoots().back().instruction().GetModule();
  TF_RET_CHECK(module) << "Fusion has no module";
  const DebugOptions& debug_options = module->config().debug_options();

  if (roots.size() > 1) {
    for (const HloInstructionAdaptor& root : roots) {
      if (root.opcode() == HloOpcode::kScatter) {
        return absl::UnimplementedError(absl::StrCat(
            "Scatter is only supported as the sole fusion root in ",
            root.instruction().ToString()));
      }
    }
  }

  const bool has_independent_outputs =
      roots.size() > 1 && HasInstructionWithIndependentOutputs(fusion, roots);

  ABSL_RETURN_IF_ERROR(
      ValidateAnchor(fusion, roots, has_independent_outputs, anchor));

  if (roots.size() == 1 || has_independent_outputs) {
    ABSL_RETURN_IF_ERROR(tiling_space->InitializeDimensions(roots));
  } else if (
      IsSameShapeMultiOutputFusion(roots, Shape::Equal().IgnoreElementType()) &&
      debug_options
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion()) {
    ABSL_RETURN_IF_ERROR(
        tiling_space->InitializeDimensionsForSameShapeMultiOutputFusion(roots));
  } else {
    // TODO(b/502910372): Support arbitrary multi-output fusions.
    return absl::UnimplementedError(
        "TilingSpace does not support fusions with multiple roots.");
  }

  // Iterator in reversed post-order (use-before-def).
  auto post_order = fusion.MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    if (it->opcode() == HloOpcode::kScatter &&
        &it->instruction() != &roots[0].instruction()) {
      return absl::UnimplementedError(
          absl::StrCat("Scatter is only supported as the sole fusion root in ",
                       it->instruction().ToString()));
    }
    ABSL_RETURN_IF_ERROR(tiling_space->ProcessInstruction(it->instruction()));
    if (HloInstruction::IsOpElementwise(it->opcode())) {
      tiling_space->ProcessElementwise(*it);
    }
  }

  // Second pass: Create the root tiles now that
  // `tiling_space->num_dimensions()` is known.
  const bool is_in_place_dus = CanTileDynamicUpdateSliceInPlace(fusion);
  for (const HloInstructionAdaptor& root : roots) {
    llvm::SmallVector<DimTile> dim_tiles;
    if (root.opcode() == HloOpcode::kScatter) {
      const auto* scatter = Cast<HloScatterInstruction>(&root.instruction());
      const ScatterDimensionNumbers& dnums =
          scatter->scatter_dimension_numbers();
      const Shape& operand_shape = scatter->scatter_operands()[0]->shape();
      const Shape& updates_shape = scatter->scatter_updates()[0]->shape();
      dim_tiles.reserve(operand_shape.dimensions().size());
      for (int64_t op_dim = 0; op_dim < operand_shape.dimensions().size();
           ++op_dim) {
        const DimensionInfo& dim_info =
            tiling_space->GetDimensionInfo(root.instruction(), 1 + op_dim);
        dim_tiles.push_back(tiling_space->GetDefaultRootDimTile(
            dim_info, updates_shape.dimensions(1 + op_dim)));
      }
      absl::Span<const RTVarInfo* const> rt_var_infos =
          tiling_space->GetRTVarInfos(root.instruction(),
                                      scatter->scatter_operand_count());
      TF_RET_CHECK(rt_var_infos.size() ==
                   dnums.scatter_dims_to_operand_dims_size());
      for (auto [idx, scattered_dim] :
           llvm::enumerate(dnums.scatter_dims_to_operand_dims())) {
        const int64_t rt_sym_idx =
            tiling_space->num_dimensions() + rt_var_infos[idx]->id;
        SymbolicExpr rt_offset = CreateSymbolExpr(rt_sym_idx, ctx);
        dim_tiles[scattered_dim].offset =
            rt_offset + dim_tiles[scattered_dim].offset;
        dim_tiles[scattered_dim].upper_bound =
            dim_tiles[scattered_dim].upper_bound + rt_offset;
      }
    } else {
      absl::Span<const int64_t> dims =
          GetRootTilingShape(root.instruction(), is_in_place_dus).dimensions();
      dim_tiles.reserve(dims.size());
      for (auto [index, dim] : llvm::enumerate(dims)) {
        const DimensionInfo& dim_info =
            tiling_space->GetDimensionInfo(root.instruction(), index);
        dim_tiles.push_back(tiling_space->GetDefaultRootDimTile(dim_info, dim));
      }
    }
    OpTile root_tile{*tiling_space, std::move(dim_tiles)};
    const Shape& root_shape = root.shape();
    if (root_shape.IsTuple()) {
      for (int64_t i = 0, e = root_shape.tuple_shapes().size(); i < e; ++i) {
        tiling_space->tiled_roots_.push_back(root_tile);
      }
    } else {
      tiling_space->tiled_roots_.push_back(std::move(root_tile));
    }
  }

  return tiling_space;
}

std::unique_ptr<TilingSpace> TilingSpace::Clone(
    mlir::MLIRContext* absl_nullable target_context) const {
  if (target_context == nullptr || target_context == mlir_context()) {
    return Clone();
  }
  return Clone(RegisterAndGetSymbolicExprContext(target_context));
}

std::unique_ptr<TilingSpace> TilingSpace::Clone(
    SymbolicExprContext* absl_nullable target_context) const {
  const bool rebind =
      target_context != nullptr && target_context != symbolic_expr_context_;
  if (rebind) {
    // Only the default root tiles of a symbolic space can be rebuilt in another
    // context. Constraints hold expressions of this space's context, so they
    // must be trivial.
    CHECK(is_symbolic_) << "Cloning into another SymbolicExprContext is only "
                           "supported for a symbolic TilingSpace.";
    CHECK(IsUnconstrained())
        << "Cloning a TilingSpace with constraints into another "
           "SymbolicExprContext is not supported.";
  }

  auto cloned = std::make_unique<TilingSpace>();
  cloned->symbolic_expr_context_ =
      rebind ? target_context : symbolic_expr_context_;
  cloned->is_symbolic_ = is_symbolic_;
  cloned->constraints_ = constraints_;

  cloned->dimensions_ = dimensions_;
  cloned->hlo_to_dimension_.reserve(hlo_to_dimension_.size());
  // NOLINTNEXTLINE
  for (const auto& [key, dim_ptr] : hlo_to_dimension_) {
    cloned->hlo_to_dimension_[key] = &cloned->dimensions_[dim_ptr->id.value()];
  }

  cloned->rt_vars_ = rt_vars_;
  cloned->hlo_to_rt_var_.reserve(hlo_to_rt_var_.size());
  // NOLINTNEXTLINE
  for (const auto& [key, rt_var_ptrs] : hlo_to_rt_var_) {
    auto& cloned_vec = cloned->hlo_to_rt_var_[key];
    cloned_vec.reserve(rt_var_ptrs.size());
    for (const RTVarInfo* rt_var_ptr : rt_var_ptrs) {
      cloned_vec.push_back(&cloned->rt_vars_[rt_var_ptr->id]);
    }
  }

  cloned->tiled_roots_.reserve(tiled_roots_.size());
  for (const auto& root_tile : tiled_roots_) {
    if (!rebind) {
      cloned->tiled_roots_.push_back(
          root_tile.CloneWithNewTilingSpace(*cloned));
      continue;
    }
    // Rebind each symbolic root dim tile's expressions into `target_context`
    // directly so expressions referencing runtime variables (e.g. scatter root
    // tiles) preserve their offsets and upper bounds.
    llvm::SmallVector<DimTile> dim_tiles;
    dim_tiles.reserve(root_tile.dim_tiles().size());
    for (const DimTile& dim_tile : root_tile.dim_tiles()) {
      dim_tiles.push_back(
          DimTile{RebindSymbolicExpr(dim_tile.offset, target_context),
                  RebindSymbolicExpr(dim_tile.size, target_context),
                  RebindSymbolicExpr(dim_tile.stride, target_context),
                  RebindSymbolicExpr(dim_tile.upper_bound, target_context)});
    }
    cloned->tiled_roots_.push_back(OpTile{*cloned, std::move(dim_tiles)});
  }

  cloned->dim_vars_indexing_ = dim_vars_indexing_;
  cloned->range_vars_indexing_ = range_vars_indexing_;
  cloned->rt_vars_indexing_ = rt_vars_indexing_;

  return cloned;
}

DimTile TilingSpace::GetDefaultRootDimTile(const DimensionInfo& dim_info,
                                           int64_t dim_size) const {
  SymbolicExpr tile_size =
      CreateSymbolExpr(dim_info.id.value(), symbolic_expr_context_);
  if (!dim_info.peer_dim.has_value()) {
    return GetDefaultDimTile(dim_info.id, tile_size, dim_size);
  }
  const int64_t num_replicas =
      dimensions_[dim_info.peer_dim->dim_id.value()].dimension_size;
  if (dim_info.peer_dim->mode == PeerIndexing::kPerPeerBuffer) {
    return GetDefaultDimTile(dim_info.id, tile_size,
                             dim_info.dimension_size / num_replicas);
  }
  SymbolicExpr tile_id =
      CreateDimExpr(dim_info.id.value(), symbolic_expr_context_);
  SymbolicExpr replica_id =
      CreateDimExpr(dim_info.peer_dim->dim_id.value(), symbolic_expr_context_);
  return DimTile{(tile_id * (tile_size * num_replicas) + replica_id * tile_size)
                     .Canonicalize(),
                 tile_size, CreateSymbolicConstant(1, symbolic_expr_context_),
                 CreateSymbolicConstant(dim_size, symbolic_expr_context_)};
}

int64_t TilingSpace::GetNumTiles(const DimensionInfo& dim) const {
  CHECK(!is_symbolic_);
  CHECK(dim.tile_size.has_value());
  const int64_t step =
      *dim.tile_size *
      (dim.peer_dim.has_value()
           ? dimensions_[dim.peer_dim->dim_id.value()].dimension_size
           : 1);
  return llvm::divideCeil(dim.dimension_size, step);
}

int64_t TilingSpace::num_parallel_dimensions() const {
  return absl::c_count_if(dimensions_, [](const DimensionInfo& dim) {
    return dim.type == DimensionSemantics::kParallel;
  });
}

int64_t TilingSpace::num_sequential_dimensions() const {
  return absl::c_count_if(dimensions_, [](const DimensionInfo& dim) {
    return dim.type == DimensionSemantics::kSequential;
  });
}

void TilingSpace::InitSimplificationIndexing() {
  CHECK(!is_symbolic_) << "Tile sizes must be assigned before initializing "
                          "cached indexing map variables.";
  CHECK(dim_vars_indexing_.empty())
      << "InitSimplificationIndexing must be called once";
  CHECK(range_vars_indexing_.empty());
  CHECK(rt_vars_indexing_.empty());

  const bool has_per_output_tiles = HasPerOutputTiles();
  dim_vars_indexing_.reserve(dimensions_.size());
  range_vars_indexing_.reserve(dimensions_.size());
  for (const DimensionInfo& dim_info : dimensions_) {
    int64_t tile_size = dim_info.tile_size.value();
    CHECK_GT(tile_size, 0);
    const bool is_variadic_peer_buffer_dim =
        has_per_output_tiles && dim_info.peer_dim.has_value() &&
        dim_info.peer_dim->mode == PeerIndexing::kPerPeerBuffer;
    int64_t upper_bound = is_variadic_peer_buffer_dim
                              ? std::numeric_limits<int32_t>::max()
                              : GetNumTiles(dim_info);
    dim_vars_indexing_.push_back(IndexingMap::Variable{0, upper_bound - 1});
    // Even though ts_X must already be replaced with constants right now, we
    // initialize their bounds to [tile_size, tile_size] for completeness.
    range_vars_indexing_.push_back(IndexingMap::Variable{tile_size, tile_size});
  }
  rt_vars_indexing_.reserve(rt_vars_.size());
  for (const RTVarInfo& rt_var : rt_vars_) {
    rt_vars_indexing_.push_back(IndexingMap::Variable{rt_var.bounds});
  }
}

IndexingMap TilingSpace::BuildIndexingMap(
    llvm::ArrayRef<SymbolicExpr> expressions,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) const {
  CHECK(!is_symbolic_)
      << "Tile sizes must be assigned before building an indexing map.";
  CHECK_EQ(dimensions_.size(), dim_vars_indexing_.size());
  CHECK_EQ(dimensions_.size(), range_vars_indexing_.size());
  CHECK_EQ(rt_vars_indexing_.size(), rt_vars_.size());
  SymbolicMap map = SymbolicMap::Get(
      symbolic_expr_context(), dimensions_.size(),
      dimensions_.size() + rt_vars_.size(),
      llvm::SmallVector<SymbolicExpr>(expressions.begin(), expressions.end()));
  return IndexingMap(
      map, dim_vars_indexing_, range_vars_indexing_, rt_vars_indexing_,
      absl::MakeConstSpan(constraints.data(), constraints.size()));
}

TilingSpace::SimplificationResult TilingSpace::SimplifyExpressions(
    const llvm::SmallVector<SymbolicExpr>& expressions,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) const {
  SimplificationResult result;
  if (is_symbolic_) {
    result.expressions.reserve(expressions.size());
    for (const auto& expr : expressions) {
      result.expressions.push_back(expr.Canonicalize());
    }
    return result;
  }
  // TODO(b/565301234): add constraints from tiling space? They don't seem to
  // be used in the current implementation.
  IndexingMap indexing_map = BuildIndexingMap(expressions, constraints);
  VLOG(2) << "SimplifyExpressions original map: " << indexing_map;
  bool simplified =
      indexing_map.Simplify(IndexingMap::SimplifyPointDimensions::kReplace);
  VLOG(2) << "SimplifyExpressions simplified map: " << simplified << " "
          << indexing_map;
  if (indexing_map.IsKnownEmpty()) {
    // IndexingMap resets all results to 0 when the domain is empty, so we
    // return the original expressions instead.
    VLOG(2) << "Constraints are infeasible, expressions are not simplified: "
            << absl::StrJoin(constraints, ", ",
                             [](std::string* out, const auto& c) {
                               absl::StrAppend(out, c.first.ToString(), " in ",
                                               c.second.ToString());
                             });
    result.expressions = expressions;
    result.is_known_empty = true;
    return result;
  }
  result.expressions = std::move(indexing_map).GetSymbolicMap().GetResults();
  return result;
}

void TilingSpace::AddConstraint(const ConstraintExpression& constraint) {
  if (IsKnownUnsatisfiable()) {
    return;
  }
  ConstraintExpression simplified = constraint;
  simplified.Simplify();
  if (!simplified.is_satisfiable()) {
    constraints_.assign({ConstraintExpression::GetUnsatisfiable()});
    return;
  }
  if (simplified.IsAlwaysSatisfied()) {
    return;
  }
  // We store constraints as a conjunction of expressions to avoid
  // exponential blowup when converting (A||B) && (C||D) to
  // A&&C || A&&D || B&&C || B&&D.
  // Invariant: at most one single-clause factor exists in `constraints_`, and
  // when present it is always stored at index 0; multi-clause factors are
  // appended after it in insertion order.
  if (simplified.num_clauses() == 1) {
    if (!constraints_.empty() && constraints_[0].num_clauses() == 1) {
      constraints_[0] = constraints_[0] && simplified;
      constraints_[0].Simplify();
      if (!constraints_[0].is_satisfiable()) {
        constraints_.assign({ConstraintExpression::GetUnsatisfiable()});
      }
    } else {
      constraints_.insert(constraints_.begin(), std::move(simplified));
    }
    return;
  }
  if (!absl::c_linear_search(constraints_, simplified)) {
    constraints_.push_back(std::move(simplified));
  }
}

bool TilingSpace::IsSatisfiedBy(absl::Span<const int64_t> tile_sizes) const {
  if (absl::c_any_of(tile_sizes, [](int64_t ts) { return ts <= 0; })) {
    return false;
  }
  if (IsUnconstrained()) {
    return true;
  }
  if (IsKnownUnsatisfiable()) {
    return false;
  }
  llvm::SmallVector<int64_t, 4> full_tile_sizes = ExpandTileSizes(tile_sizes);
  return absl::c_all_of(constraints_, [&](const ConstraintExpression& factor) {
    return factor.IsSatisfiedBy(full_tile_sizes);
  });
}

absl::StatusOr<std::vector<int64_t>> GetPowerOf2TileSizesInRange(
    int64_t dim_size, int64_t min_tile_size, int64_t max_tile_size) {
  if (dim_size < 0) {
    return absl::InvalidArgumentError("Dimension size must be non-negative.");
  }
  if (min_tile_size < 1) {
    return absl::InvalidArgumentError("Minimum tile size must be positive.");
  }
  if (dim_size == 0) {
    // We require positive tile sizes even for zero-sized dimensions. That
    // matches `xtile::GetPaddedTileSizes`.
    return std::vector<int64_t>{1};
  }

  std::vector<int64_t> result;
  result.reserve(absl::bit_width(static_cast<uint64_t>(dim_size)));
  for (int64_t tile_size = llvm::PowerOf2Ceil(min_tile_size);
       tile_size < dim_size && tile_size <= max_tile_size; tile_size *= 2) {
    result.push_back(tile_size);
  }
  result.push_back(dim_size);
  return result;
}

absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
TilingSpace::GetCandidateTilings(
    TileSizesForDimFn get_tile_sizes_for_dim) const {
  if (IsKnownUnsatisfiable()) {
    return std::vector<llvm::SmallVector<int64_t, 4>>{};
  }
  std::vector<llvm::SmallVector<int64_t, 4>> candidates = {{}};
  for (const DimensionInfo& dim : dimensions_) {
    if (!IsTiledDimension(dim.type)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> possible_tile_sizes,
                     get_tile_sizes_for_dim(dim));
    const int64_t min_tile_size =
        RequiresFullDimensionTile(dim) && dim.dimension_size > 1
            ? dim.dimension_size
            : 1;
    llvm::erase_if(possible_tile_sizes, [&](int64_t tile_size) {
      return tile_size < min_tile_size;
    });
    if (possible_tile_sizes.empty()) {
      return std::vector<llvm::SmallVector<int64_t, 4>>{};
    }
    // Prune values of this variable that cannot satisfy the constraints before
    // adding it to the cartesian product.
    for (const ConstraintExpression& factor : constraints_) {
      ConstraintExpression dim_constraint =
          factor.ExtractNecessaryConstraintsForVar(dim.id.value());
      if (dim_constraint.IsAlwaysSatisfied()) {
        continue;
      }
      llvm::erase_if(possible_tile_sizes, [&](int64_t tile_size) {
        return !dim_constraint.IsSatisfiedBy({tile_size});
      });
      if (possible_tile_sizes.empty()) {
        return std::vector<llvm::SmallVector<int64_t, 4>>{};
      }
    }
    std::vector<llvm::SmallVector<int64_t, 4>> extended_tilings;
    extended_tilings.reserve(candidates.size() * possible_tile_sizes.size());
    for (const auto& tiling : candidates) {
      for (int64_t tile_size : possible_tile_sizes) {
        llvm::SmallVector<int64_t, 4> extended_tiling = tiling;
        extended_tiling.push_back(tile_size);
        extended_tilings.push_back(std::move(extended_tiling));
      }
    }
    candidates = std::move(extended_tilings);
  }
  if (!IsUnconstrained()) {
    llvm::erase_if(candidates,
                   [this](const llvm::SmallVector<int64_t, 4>& tiling) {
                     return !IsSatisfiedBy(tiling);
                   });
  }
  return candidates;
}

absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
TilingSpace::GetCandidateTilings() const {
  return GetCandidateTilings([](const DimensionInfo& dim) {
    return GetPowerOf2TileSizesInRange(dim.dimension_size);
  });
}
}  // namespace xla
