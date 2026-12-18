/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/cpu/hlo/analysis/cost_model/parallel_cost_model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "xla/backends/cpu/codegen/device_spec.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"
#include "xla/backends/cpu/codegen/work_dimensions_util.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic_lib.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/service/cpu/ir_emission_utils.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using RootIndexList = absl::InlinedVector<size_t, 2>;

void InsertSortedUnique(RootIndexList& dst, size_t index) {
  const auto it = absl::c_lower_bound(dst, index);
  if (it == dst.end() || *it != index) {
    dst.insert(it, index);
  }
}

void MergeSortedUnique(RootIndexList& dst, absl::Span<const size_t> src) {
  if (src.empty()) {
    return;
  }
  if (dst.empty()) {
    dst.assign(src.begin(), src.end());
    return;
  }
  if (src.size() == 1) {
    InsertSortedUnique(dst, src[0]);
    return;
  }
  RootIndexList merged;
  merged.reserve(dst.size() + src.size());
  absl::c_set_union(dst, src, std::back_inserter(merged));
  dst = std::move(merged);
}

double SafeArrayElements(const Shape& shape) {
  if (!shape.IsArray() || shape.is_unbounded_dynamic()) {
    return 0.0;
  }
  return static_cast<double>(ShapeUtil::ElementsIn(shape));
}

double ArrayElementBytes(const Shape& shape) {
  return static_cast<double>(ShapeUtil::ElementSizeInBits(shape)) /
         static_cast<double>(CHAR_BIT);
}

double WindowElementCount(const Window& window) {
  double elems = 1.0;
  for (const WindowDimension& dim : window.dimensions()) {
    elems *= static_cast<double>(dim.size());
  }
  return elems;
}

int64_t EffectiveMinorDimension(const Shape& shape) {
  for (int64_t dim : LayoutUtil::MinorToMajor(shape)) {
    if (shape.dimensions(dim) > 1) {
      return dim;
    }
  }
  return -1;
}

struct StridedTransposeInfo {
  double stride_bytes = 0.0;
  double sweep_bytes = 0.0;
};

// Detects physical transposes expressed either as a kTranspose or as a layout
// changing kCopy where the innermost output loop reads the source with non unit
// stride.
std::optional<StridedTransposeInfo> GetStridedTransposeInfo(
    const HloInstruction& instr) {
  const HloOpcode opcode = instr.opcode();
  if (opcode != HloOpcode::kTranspose && opcode != HloOpcode::kCopy) {
    return std::nullopt;
  }
  const Shape& src = instr.operand(0)->shape();
  const Shape& dst = instr.shape();
  if (opcode == HloOpcode::kCopy && !src.IsArray()) {
    return std::nullopt;
  }
  if (opcode == HloOpcode::kTranspose && instr.IsEffectiveBitcast()) {
    return std::nullopt;
  }
  const int64_t src_minor = EffectiveMinorDimension(src);
  const int64_t dst_minor = EffectiveMinorDimension(dst);
  if (src_minor < 0 || dst_minor < 0) {
    return std::nullopt;
  }
  const int64_t mapped_src_dim =
      opcode == HloOpcode::kTranspose ? instr.dimensions(dst_minor) : dst_minor;
  if (mapped_src_dim == src_minor) {
    return std::nullopt;
  }
  double stride_elems = 1.0;
  for (int64_t dim : LayoutUtil::MinorToMajor(src)) {
    if (dim == mapped_src_dim) {
      break;
    }
    stride_elems *= static_cast<double>(src.dimensions(dim));
  }
  const double stride_bytes = stride_elems * ArrayElementBytes(src);
  const double inner_steps = static_cast<double>(dst.dimensions(dst_minor));
  return StridedTransposeInfo{stride_bytes, stride_bytes * inner_steps};
}

const HloInstruction* DirectMemoryParameterOrConstant(
    const HloInstruction* instr) {
  while (instr->opcode() == HloOpcode::kBitcast ||
         instr->opcode() == HloOpcode::kReshape ||
         instr->opcode() == HloOpcode::kCopy ||
         (instr->opcode() == HloOpcode::kTranspose &&
          instr->IsEffectiveBitcast())) {
    instr = instr->operand(0);
  }
  if (instr->opcode() == HloOpcode::kParameter ||
      instr->opcode() == HloOpcode::kConstant) {
    return instr;
  }
  if (instr->opcode() == HloOpcode::kGetTupleElement &&
      instr->LatestNonGteAncestor()->opcode() == HloOpcode::kParameter) {
    return instr;
  }
  return nullptr;
}

// Returns strided transpose geometry only when `op` reads directly from a
// memory parameter or constant rather than a fused register intermediate and
// does not feed solely into a fused dot contraction.
std::optional<StridedTransposeInfo> GetDirectStridedTransposeInfo(
    const HloInstruction& op, const HloFusionInstruction* enclosing_fusion) {
  if (op.opcode() != HloOpcode::kTranspose && op.opcode() != HloOpcode::kCopy) {
    return std::nullopt;
  }
  if (enclosing_fusion != nullptr) {
    if (DirectMemoryParameterOrConstant(op.operand(0)) == nullptr) {
      return std::nullopt;
    }
    if (op.user_count() > 0 &&
        absl::c_all_of(op.users(), [](const HloInstruction* user) {
          return user->opcode() == HloOpcode::kDot;
        })) {
      return std::nullopt;
    }
  }
  return GetStridedTransposeInfo(op);
}

double ConcatenateOuterElements(const HloInstruction& concat) {
  const Shape& output_shape = concat.shape();
  const int64_t concat_dim = concat.concatenate_dimension();
  bool past_concat_dim = false;
  double outer_elems = 1.0;
  for (int64_t dim : LayoutUtil::MinorToMajor(output_shape)) {
    if (past_concat_dim) {
      outer_elems *= static_cast<double>(output_shape.dimensions(dim));
    } else if (dim == concat_dim) {
      past_concat_dim = true;
    }
  }
  return outer_elems;
}

// Returns the product of contiguous innermost output dimensions that are not
// sourced from the broadcast operand. LLVM LICM hoists operand evaluation out
// of those inner loops.
double BroadcastInvariantInnerElements(const HloInstruction& broadcast) {
  const Shape& out_shape = broadcast.shape();
  absl::Span<const int64_t> bcast_dims = broadcast.dimensions();
  double invariant = 1.0;
  for (int64_t dim : LayoutUtil::MinorToMajor(out_shape)) {
    if (absl::c_linear_search(bcast_dims, dim)) {
      break;
    }
    const int64_t size = out_shape.dimensions(dim);
    if (size > 0) {
      invariant *= static_cast<double>(size);
    }
  }
  return invariant;
}

bool PreservesElementwiseIndexing(const HloInstruction& instr) {
  if (instr.IsElementwise()) {
    return true;
  }
  switch (instr.opcode()) {
    case HloOpcode::kTuple:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kTranspose:
      return true;
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
      return SafeArrayElements(instr.shape()) ==
             SafeArrayElements(instr.operand(0)->shape());
    default:
      return false;
  }
}

const HloInstruction* UnwrapConstantOperand(
    const HloInstruction& operand,
    const HloFusionInstruction* enclosing_fusion) {
  const HloInstruction* cur = &operand;
  while (true) {
    switch (cur->opcode()) {
      case HloOpcode::kBroadcast:
      case HloOpcode::kReshape:
      case HloOpcode::kBitcast:
      case HloOpcode::kCopy:
        cur = cur->operand(0);
        break;
      case HloOpcode::kParameter:
        if (enclosing_fusion == nullptr) {
          return nullptr;
        }
        cur = enclosing_fusion->operand(cur->parameter_number());
        enclosing_fusion = nullptr;
        break;
      case HloOpcode::kConstant:
        return cur;
      default:
        return nullptr;
    }
  }
}

bool IsEffectiveScalarConstant(const HloInstruction& operand,
                               const HloFusionInstruction* enclosing_fusion) {
  const HloInstruction* constant =
      UnwrapConstantOperand(operand, enclosing_fusion);
  return constant != nullptr && ShapeUtil::IsEffectiveScalar(constant->shape());
}

bool IsScalarFloatOne(const HloInstruction& operand,
                      const HloFusionInstruction* enclosing_fusion) {
  const HloInstruction* constant =
      UnwrapConstantOperand(operand, enclosing_fusion);
  return constant != nullptr &&
         ShapeUtil::IsEffectiveScalar(constant->shape()) &&
         constant->literal().IsAllFloat(1.0f);
}

double GatherContiguousSliceBytes(const HloInstruction& gather) {
  if (SafeArrayElements(gather.shape()) == 0.0) {
    return 0.0;
  }
  const Shape& operand_shape = gather.operand(0)->shape();
  absl::Span<const int64_t> slice_sizes = gather.gather_slice_sizes();
  double contiguous_elems = 1.0;
  for (int64_t dim : LayoutUtil::MinorToMajor(operand_shape)) {
    const int64_t slice_dim = slice_sizes[dim];
    contiguous_elems *= static_cast<double>(slice_dim);
    if (slice_dim < operand_shape.dimensions(dim)) {
      break;
    }
  }
  return contiguous_elems * ArrayElementBytes(operand_shape);
}

bool IsAssociativeIntegerReducer(const HloComputation& comp) {
  const HloInstruction* root = comp.root_instruction();
  if (!root->shape().IsArray()) {
    return false;
  }
  const PrimitiveType root_ty = root->shape().element_type();
  if (!primitive_util::IsIntegralType(root_ty) && root_ty != PRED) {
    return false;
  }
  for (const HloInstruction* instr : comp.instructions()) {
    switch (instr->opcode()) {
      case HloOpcode::kParameter:
      case HloOpcode::kConstant:
      case HloOpcode::kAdd:
      case HloOpcode::kMultiply:
      case HloOpcode::kMinimum:
      case HloOpcode::kMaximum:
      case HloOpcode::kAnd:
      case HloOpcode::kOr:
      case HloOpcode::kXor:
        break;
      default:
        return false;
    }
  }
  return true;
}

bool ReducesOnlyContiguousMinorDimension(const Shape& input_shape,
                                         absl::Span<const int64_t> dims) {
  int64_t active_reduced = 0;
  int64_t sole_dim = -1;
  for (int64_t dim : dims) {
    if (input_shape.dimensions(dim) > 1) {
      ++active_reduced;
      sole_dim = dim;
    }
  }
  return active_reduced == 1 &&
         sole_dim == EffectiveMinorDimension(input_shape);
}

bool WindowReducesOnlyContiguousMinorDimension(const Shape& input_shape,
                                               const Window& window) {
  int64_t active_reduced = 0;
  int64_t sole_dim = -1;
  for (int64_t dim = 0; dim < window.dimensions_size(); ++dim) {
    if (window.dimensions(dim).size() > 1) {
      ++active_reduced;
      sole_dim = dim;
    }
  }
  return active_reduced == 1 &&
         sole_dim == EffectiveMinorDimension(input_shape);
}

struct FusionCostContext {
  const HloFusionInstruction* fusion = nullptr;
  const HloInstruction* concat_hero = nullptr;
  bool is_tiled_fusion = false;
};

struct ExecutionCostNs {
  // Per core execution work (ALU, SIMD intrinsics, scalar libm, scalar reducer
  // loops, random cache miss MLP stalls, and large stride DTLB miss stalls)
  // that scales linearly with core count.
  double core_ns = 0.0;
  // Shared cache and DRAM bandwidth time that saturates at max_memory_tasks_.
  double memory_ns = 0.0;
};

// Caps memory bound parallelism at ceil(sqrt(max_parallelism)), matching the
// empirically fitted I/O bound scaling on 8 to 64 core hosts, with an upper
// bound of 12 so 144+ thread servers do not oversubscribe DRAM channels.
int64_t ComputeMaxMemoryBandwidthTasks(int64_t max_parallelism) {
  if (max_parallelism <= 1) {
    return 1;
  }
  const int64_t sqrt_cap = static_cast<int64_t>(
      std::ceil(std::sqrt(static_cast<double>(max_parallelism))));
  return std::clamp<int64_t>(sqrt_cap, 1, 12);
}

// Execution time model for CPU loop fusions and parallelizable standalone ops.
// Estimates per core execution time (accounting for target SIMD width, element
// width, vectorized intrinsics vs scalar libm calls, scalar reduction loops,
// and per core miss latency) and cache tiered memory traffic (including write
// allocate traffic), then picks the task count in [1, max_parallelism] that
// minimizes the geometric mean of predicted wall time and predicted CPU time
// (wall * sqrt(tasks)) including Worker::Parallelize dispatch cost, shared
// memory bandwidth saturation, and workgroup load balance.
struct TargetIntrinsicWidths {
  absl::flat_hash_map<std::string, int64_t> max_vector_width;
  bool has_cpp_gen_intrinsics = false;
};

TargetIntrinsicWidths BuildTargetIntrinsicWidths(
    int64_t effective_vector_bytes, absl::string_view enabled_features) {
  codegen::intrinsics::IntrinsicOptions options;
  options.device_type = codegen::intrinsics::DeviceType::kIntelCpu;
  options.features = std::string(enabled_features);
  options.prefer_vector_width =
      static_cast<int>(std::max<int64_t>(0, effective_vector_bytes * CHAR_BIT));
  codegen::IntrinsicFunctionLib lib(options);
  const std::vector<llvm::VecDesc> vec_descs = lib.Vectorizations();

  TargetIntrinsicWidths out;
  out.has_cpp_gen_intrinsics = lib.IsIntrinsicFunction("xla.expm1.f32");
  if (effective_vector_bytes < 2) {
    return out;
  }
  for (const llvm::VecDesc& desc : vec_descs) {
    if (desc.getVectorizationFactor().isScalable()) {
      continue;
    }
    const int64_t width =
        static_cast<int64_t>(desc.getVectorizationFactor().getFixedValue());
    if (width >= 2) {
      int64_t& slot = out.max_vector_width[std::string(desc.getScalarFnName())];
      slot = std::max(slot, width);
    }
  }
  return out;
}

class DefaultCostModel final : public ParallelCostModel {
 public:
  DefaultCostModel(int64_t max_parallelism,
                   const HloCostAnalysis::ShapeSizeFunction& shape_size,
                   int64_t effective_vector_bytes,
                   TargetIntrinsicWidths intrinsic_widths, bool has_avx512bf16,
                   bool enable_tiled_emitter, DeviceSpec device_spec)
      : max_parallelism_(max_parallelism),
        max_memory_tasks_(ComputeMaxMemoryBandwidthTasks(max_parallelism)),
        shape_size_(shape_size),
        effective_vector_bytes_(effective_vector_bytes),
        intrinsic_widths_(std::move(intrinsic_widths)),
        has_avx512bf16_(has_avx512bf16),
        enable_tiled_emitter_(enable_tiled_emitter),
        device_spec_(device_spec) {}
  ~DefaultCostModel() override = default;

  int64_t GetParallelTaskCount(HloInstruction* instruction) override {
    if (max_parallelism_ <= 1 || instruction->shape().is_unbounded_dynamic()) {
      return 1;
    }
    for (const HloInstruction* operand : instruction->operands()) {
      if (operand->shape().is_unbounded_dynamic()) {
        return 1;
      }
    }
    if (IsCpuScatterFusion(*instruction)) {
      return ChooseScatterTaskCount(*Cast<HloFusionInstruction>(instruction));
    }

    const ExecutionCostNs cost =
        instruction->opcode() == HloOpcode::kFusion
            ? EstimateFusionCost(*Cast<HloFusionInstruction>(instruction))
            : EstimateStandaloneInstructionCost(*instruction);
    const int64_t tasks = ChooseTaskCount(cost, *instruction);
    VLOG(3) << "ParallelCostModel " << instruction->name()
            << " core_us=" << (cost.core_ns / 1e3)
            << " memory_us=" << (cost.memory_ns / 1e3)
            << " vec_bytes=" << effective_vector_bytes_
            << " -> tasks=" << tasks;
    return tasks;
  }

 private:
  struct IntrinsicCycleCosts {
    double f32_vec;
    double f64_vec;
    double f32_libm;
    double f64_libm;
  };

  struct ScatterProducerCost {
    double cycles = 0.0;
    double read_bytes = 0.0;
    double miss_ns = 0.0;
  };

  struct ScatterCostEstimate {
    double seq_core_ns = 0.0;
    double seq_mem_ns = 0.0;
    double false_share_base_ns = 0.0;
    double dest_lines = 1.0;
    double line_share_prob = 0.0;
  };

  // Nominal all core turbo frequency (2.5 GHz) for server x86 CPUs under SIMD
  // load, used to convert cycle estimates to nanoseconds for direct comparison
  // with memory bandwidth and dispatch latency.
  static constexpr double kCyclesPerNs = 2.5;
  static constexpr double kCacheLineBytes = 64.0;
  // Written cache lines incur read for ownership plus writeback (R + 2W).
  static constexpr double kWriteAllocateFactor = 2.0;

  // Piecewise single core streaming bandwidth model calibrated to x86 server
  // cache hierarchies: private L2 (first 512 KiB at 72 GB/s), active shared L3
  // working set (up to 16 MiB at 28 GB/s), and single core DRAM streaming
  // (16 GB/s, bounded by per core line fill buffers).
  static constexpr double kL2TierBytes = static_cast<double>(512LL << 10);
  static constexpr double kL3TotalBytes = static_cast<double>(16LL << 20);
  static constexpr double kL3TierBytes = kL3TotalBytes - kL2TierBytes;
  static constexpr double kL2BytesPerNs = 72.0;
  static constexpr double kL3BytesPerNs = 28.0;
  static constexpr double kDramBytesPerNs = 16.0;

  // Per core miss latency for random gather fetches beyond L2 or L3, and for
  // untiled strided transpose rows whose span exceeds hugepage L1 DTLB cover.
  static constexpr double kRandomL3FetchNs = 2.5;
  static constexpr double kRandomDramFetchNs = 8.0;
  static constexpr double kDtlbSweepThresholdBytes =
      static_cast<double>(128LL << 20);
  static constexpr double kDtlbMissStrideBytes = 2048.0;
  static constexpr double kTransposeDtlbMissCycles = 10.0;

  // Worker::Parallelize Eigen thread pool fork/join latency calibrated from
  // Perflab benchmarks (~8 us fixed wake/join barrier plus ~1.5 us per spawned
  // task) and a 16 us per task floor (~40K cycles or ~256 KiB L2/L3 traffic)
  // so small kernels stay single threaded.
  static constexpr double kDispatchBaseNs = 8'000.0;
  static constexpr double kDispatchPerTaskNs = 1'500.0;
  static constexpr double kMinWorkPerTaskNs = 16'000.0;

  // Penalty factor for workgroup counts that do not evenly divide the
  // partitioned dimension, requiring a partial tail guard or peeled tail loop
  // and steering choices toward exact divisors when available.
  static constexpr double kInBoundsGuardFactor = 1.25;

  // Scatter destination residency, atomic execution, and cross core cache line
  // coherence parameters calibrated on 64 core server CPUs. Random scatter
  // destinations up to 64 MiB stay largely within shared L3 (avoiding repeated
  // DRAM write allocate traffic), while atomic RFO traffic and sub cache line
  // unique index false sharing contend on the shared coherence interconnect.
  static constexpr double kScatterSharedL3Bytes =
      static_cast<double>(64LL << 20);
  static constexpr double kScatterRandomDramNs = 12.0;
  static constexpr double kScatterAtomicRmwNs = 5.0;
  static constexpr double kScatterAtomicCasNs = 12.0;
  static constexpr double kScatterAtomicCoherenceNs = 16.0;
  static constexpr double kScatterHotLineSerialNs = 28.0;
  static constexpr double kScatterFalseShareRmwNs = 8.0;
  static constexpr double kScatterFalseShareStoreNs = 3.5;

  static double SequentialMemoryTimeNs(double read_bytes, double write_bytes) {
    const double physical_bytes =
        read_bytes + kWriteAllocateFactor * write_bytes;
    if (physical_bytes <= 0.0) {
      return 0.0;
    }
    const double l2 = std::min(physical_bytes, kL2TierBytes);
    const double rem = physical_bytes - l2;
    const double l3 = std::min(rem, kL3TierBytes);
    const double dram = rem - l3;
    return l2 / kL2BytesPerNs + l3 / kL3BytesPerNs + dram / kDramBytesPerNs;
  }

  double ArrayBytes(const Shape& shape) const {
    if (!shape.IsArray() || shape.is_unbounded_dynamic()) {
      return 0.0;
    }
    return static_cast<double>(shape_size_(shape));
  }

  double RecursiveArrayBytes(const Shape& shape) const {
    double total = 0.0;
    ShapeUtil::ForEachSubshape(
        shape, [&](const Shape& subshape, const ShapeIndex& /*index*/) {
          total += ArrayBytes(subshape);
        });
    return total;
  }

  int64_t VectorLanes(PrimitiveType type) const {
    if (effective_vector_bytes_ <= 0) {
      return 1;
    }
    if (primitive_util::IsComplexType(type)) {
      type = primitive_util::ComplexComponentType(type);
    }
    return std::max<int64_t>(
        1, effective_vector_bytes_ / primitive_util::ByteWidth(type));
  }

  static PrimitiveType FloatComputeType(PrimitiveType type) {
    if (primitive_util::IsComplexType(type)) {
      type = primitive_util::ComplexComponentType(type);
    }
    return type == F64 ? F64 : F32;
  }

  int64_t MaxIntrinsicVectorWidth(absl::string_view base_name,
                                  PrimitiveType type, int arity = 1) const {
    const absl::string_view suffix = type == F64 ? ".f64" : ".f32";
    std::string key(base_name);
    for (int i = 0; i < arity; ++i) {
      absl::StrAppend(&key, suffix);
    }
    const auto it = intrinsic_widths_.max_vector_width.find(key);
    return it == intrinsic_widths_.max_vector_width.end() ? 0 : it->second;
  }

  double IntrinsicCycles(absl::string_view base_name, PrimitiveType type,
                         const IntrinsicCycleCosts& costs,
                         int arity = 1) const {
    const PrimitiveType cty = FloatComputeType(type);
    const int64_t width = MaxIntrinsicVectorWidth(base_name, cty, arity);
    if (width >= 2) {
      const double vec_cycles = cty == F64 ? costs.f64_vec : costs.f32_vec;
      return vec_cycles / static_cast<double>(width);
    }
    return cty == F64 ? costs.f64_libm : costs.f32_libm;
  }

  double ExpCycles(PrimitiveType type) const {
    const PrimitiveType cty = FloatComputeType(type);
    if (cty == F64) {
      return IntrinsicCycles("xla.exp", F64,
                             {/*f32_vec=*/15.0, /*f64_vec=*/26.0,
                              /*f32_libm=*/35.0, /*f64_libm=*/65.0});
    }
    // PolynomialApproximations vectorizes F32 and F16 exp at widths up to 16
    // (~9 cycles per vector across dual FMA and vector ALU ports).
    const int64_t width = std::min<int64_t>(16, VectorLanes(F32));
    return 9.0 / static_cast<double>(width) + SubF32ConvertOverhead(type);
  }

  double SinCosCycles(PrimitiveType type) const {
    return IntrinsicCycles("xla.sin", type,
                           {/*f32_vec=*/38.0, /*f64_vec=*/66.0,
                            /*f32_libm=*/45.0, /*f64_libm=*/75.0}) +
           SubF32ConvertOverhead(type);
  }

  double TanhCycles(PrimitiveType type) const {
    return IntrinsicCycles("xla.tanh", type,
                           {/*f32_vec=*/17.0, /*f64_vec=*/26.0,
                            /*f32_libm=*/35.0, /*f64_libm=*/60.0}) +
           SubF32ConvertOverhead(type);
  }

  double Expm1Cycles(PrimitiveType type) const {
    if (intrinsic_widths_.has_cpp_gen_intrinsics) {
      return IntrinsicCycles("xla.expm1", type,
                             {/*f32_vec=*/26.0, /*f64_vec=*/40.0,
                              /*f32_libm=*/40.0, /*f64_libm=*/65.0}) +
             SubF32ConvertOverhead(type);
    }
    // ExpandFloatOpsPass rewrites expm1 to exp + tanh + arithmetic when CppGen
    // intrinsics are unavailable.
    const double lanes =
        static_cast<double>(VectorLanes(FloatComputeType(type)));
    return ExpCycles(type) + TanhCycles(type) + 4.0 / lanes;
  }

  double ConvertF32ToBf16VecCycles() const {
    // Even with AVX512 BF16, XLA emits NaN canonicalization around truncation.
    return has_avx512bf16_ ? 1.5 : 2.5;
  }

  // Operations left directly on BF16 or F16 expand around an F32 computation;
  // when FloatNormalization has already inserted explicit kConvert ops, `type`
  // is F32 and this returns 0.
  double SubF32ConvertOverhead(PrimitiveType type) const {
    if (type == BF16) {
      return (1.2 + ConvertF32ToBf16VecCycles()) /
             static_cast<double>(VectorLanes(F32));
    }
    if (type == F16) {
      return 3.0 / static_cast<double>(VectorLanes(F32));
    }
    return 0.0;
  }

  static double DirectStridedTransposeCyclesPerElement(
      const HloInstruction& op, const FusionCostContext& ctx) {
    std::optional<StridedTransposeInfo> info =
        GetDirectStridedTransposeInfo(op, ctx.fusion);
    if (!info.has_value()) {
      return 0.0;
    }
    // Non contiguous scalar loads plus L1D set aliasing on 1 KiB multiples, and
    // per core DTLB page walk stalls when an untiled row sweeps past L1
    // hugepage DTLB coverage.
    double cycles = 0.45;
    const int64_t stride_int = static_cast<int64_t>(info->stride_bytes);
    if (stride_int >= 1024 && (stride_int % 1024) == 0) {
      cycles += 0.35;
    }
    if (!ctx.is_tiled_fusion && info->stride_bytes >= kDtlbMissStrideBytes &&
        info->sweep_bytes >= kDtlbSweepThresholdBytes) {
      cycles += kTransposeDtlbMissCycles;
    }
    return cycles;
  }

  double StridedTransposeExtraReadBytes(
      const HloInstruction& op, const HloFusionInstruction* enclosing_fusion,
      double utilization) const {
    std::optional<StridedTransposeInfo> info =
        GetDirectStridedTransposeInfo(op, enclosing_fusion);
    if (!info.has_value() || info->stride_bytes < kCacheLineBytes) {
      return 0.0;
    }
    return std::min(1.0, utilization) * ArrayBytes(op.shape());
  }

  double ElementwiseOpCyclesPerElement(const HloInstruction& op,
                                       const FusionCostContext& ctx) const {
    const PrimitiveType ty = op.shape().element_type();
    const bool is_complex = primitive_util::IsComplexType(ty);
    const PrimitiveType fty = FloatComputeType(ty);

    switch (op.opcode()) {
      case HloOpcode::kBitcastConvert:
        return 0.0;

      case HloOpcode::kCopy:
        return DirectStridedTransposeCyclesPerElement(op, ctx);

      case HloOpcode::kMap:
        return SubcomputationCyclesPerInvocation(*op.to_apply());

      case HloOpcode::kExp:
        if (is_complex) {
          return ExpCycles(fty) + 2.0 * SinCosCycles(fty);
        }
        return ExpCycles(ty);

      case HloOpcode::kLogistic: {
        const double lanes = static_cast<double>(VectorLanes(fty));
        const double div_cycles = (fty == F64 ? 14.0 : 8.0) / lanes;
        if (is_complex) {
          return ExpCycles(fty) + 2.0 * SinCosCycles(fty) + 24.0 / lanes;
        }
        return ExpCycles(ty) + div_cycles;
      }

      case HloOpcode::kExpm1:
        if (is_complex) {
          return ExpCycles(fty) + 2.0 * SinCosCycles(fty);
        }
        return Expm1Cycles(ty);

      case HloOpcode::kLog: {
        static constexpr IntrinsicCycleCosts kLogCosts = {
            /*f32_vec=*/17.0, /*f64_vec=*/26.0, /*f32_libm=*/35.0,
            /*f64_libm=*/60.0};
        if (is_complex) {
          // Complex log computes atan2(imag, real), which calls scalar libm.
          return (fty == F64 ? 70.0 : 40.0) +
                 IntrinsicCycles("xla.log", fty, kLogCosts);
        }
        return IntrinsicCycles("xla.log", ty, kLogCosts) +
               SubF32ConvertOverhead(ty);
      }

      case HloOpcode::kLog1p: {
        static constexpr IntrinsicCycleCosts kLog1pCosts = {
            /*f32_vec=*/24.0, /*f64_vec=*/34.0, /*f32_libm=*/40.0,
            /*f64_libm=*/65.0};
        if (is_complex) {
          return (fty == F64 ? 75.0 : 45.0) +
                 IntrinsicCycles("xla.log1p", fty, kLog1pCosts);
        }
        return IntrinsicCycles("xla.log1p", ty, kLog1pCosts) +
               SubF32ConvertOverhead(ty);
      }

      case HloOpcode::kTanh:
        if (is_complex) {
          return 2.0 * (ExpCycles(fty) + SinCosCycles(fty)) +
                 24.0 / static_cast<double>(VectorLanes(fty));
        }
        return TanhCycles(ty);

      case HloOpcode::kErf:
        if (fty == F32) {
          // ExpandFloatOpsPass rewrites F32 erf to a vectorized rational
          // polynomial regardless of target features.
          return 16.0 / static_cast<double>(VectorLanes(F32)) +
                 SubF32ConvertOverhead(ty);
        }
        return IntrinsicCycles("xla.erf", F64,
                               {/*f32_vec=*/16.0, /*f64_vec=*/40.0,
                                /*f32_libm=*/35.0, /*f64_libm=*/50.0});

      case HloOpcode::kSin:
      case HloOpcode::kCos:
        if (is_complex) {
          return 2.0 * ExpCycles(fty) + 2.0 * SinCosCycles(fty);
        }
        return SinCosCycles(ty);

      case HloOpcode::kSinh:
      case HloOpcode::kCosh:
        if (is_complex) {
          return 2.0 * (ExpCycles(fty) + 2.0 * SinCosCycles(fty));
        }
        if (fty == F64) {
          // ElementaryFunctionExpander expands F64 sinh/cosh to 2*exp + expm1 +
          // div.
          return 2.0 * ExpCycles(F64) + Expm1Cycles(F64) +
                 14.0 / static_cast<double>(VectorLanes(F64));
        }
        return IntrinsicCycles("xla.sinh", ty,
                               {/*f32_vec=*/32.0, /*f64_vec=*/60.0,
                                /*f32_libm=*/45.0, /*f64_libm=*/75.0}) +
               SubF32ConvertOverhead(ty);

      case HloOpcode::kAsin:
      case HloOpcode::kAcos:
        if (is_complex) {
          return fty == F64 ? 110.0 : 70.0;
        }
        if (fty == F64) {
          // ElementaryFunctionExpander expands F64 asin/acos to sqrt + scalar
          // libm atan2.
          return 70.0 + 8.0 / static_cast<double>(VectorLanes(F64));
        }
        return IntrinsicCycles("xla.acos", ty,
                               {/*f32_vec=*/32.0, /*f64_vec=*/80.0,
                                /*f32_libm=*/45.0, /*f64_libm=*/80.0}) +
               SubF32ConvertOverhead(ty);

      case HloOpcode::kAtan2:
        if (!is_complex && IsScalarFloatOne(*op.operand(1), ctx.fusion)) {
          // SimplifyArithPass rewrites atan2(y, 1.0) to vectorized math.atan.
          return IntrinsicCycles("xla.atan", ty,
                                 {/*f32_vec=*/17.0, /*f64_vec=*/27.0,
                                  /*f32_libm=*/40.0, /*f64_libm=*/70.0}) +
                 SubF32ConvertOverhead(ty);
        }
        // Lowered to unvectorized BuiltinAtan2 / BuiltinAtan2f.
        return fty == F64 ? 70.0 : 40.0;

      case HloOpcode::kSqrt:
        if (is_complex) {
          return 20.0 / static_cast<double>(VectorLanes(fty));
        }
        return (fty == F64 ? 8.0 : 5.0) /
                   static_cast<double>(VectorLanes(fty)) +
               SubF32ConvertOverhead(ty);

      case HloOpcode::kRsqrt: {
        if (is_complex) {
          return 30.0 / static_cast<double>(VectorLanes(fty));
        }
        const int64_t lanes = VectorLanes(fty);
        if (fty == F64) {
          const int64_t width = MaxIntrinsicVectorWidth("xla.rsqrt", F64);
          // Without AVX512 rsqrt14pd, lowers to vectorized 1.0 / sqrt(x) on
          // the non pipelined FP64 divide/sqrt unit.
          return (width >= 2 ? 12.0 : 36.0) / static_cast<double>(lanes);
        }
        return 7.5 / static_cast<double>(lanes) + SubF32ConvertOverhead(ty);
      }

      // Query `IntrinsicFunctionLib` by opcode name so any vectorized
      // intrinsic is picked up automatically; ops without one fall back to the
      // scalar libm costs.
      case HloOpcode::kAcosh:
      case HloOpcode::kAsinh:
      case HloOpcode::kAtanh:
      case HloOpcode::kCbrt:
      case HloOpcode::kExp2:
      case HloOpcode::kLog2:
      case HloOpcode::kTan:
        if (is_complex) {
          return fty == F64 ? 120.0 : 75.0;
        }
        return IntrinsicCycles(
                   absl::StrCat("xla.", HloOpcodeString(op.opcode())), ty,
                   {/*f32_vec=*/25.0, /*f64_vec=*/45.0, /*f32_libm=*/30.0,
                    /*f64_libm=*/65.0}) +
               SubF32ConvertOverhead(ty);

      case HloOpcode::kPower:
        if (primitive_util::IsIntegralType(ty)) {
          // ExpandIntegerPowerPass emits a vectorizable exponentiation loop.
          return 10.0 / static_cast<double>(VectorLanes(ty));
        }
        if (is_complex) {
          return fty == F64 ? 120.0 : 75.0;
        }
        // YnnPow computes double-double log2/exp2 with an FP divide and
        // branchless IEEE 754-2008 special-case handling (~182-208 cycles per
        // f32 vector and ~222-260 cycles per f64 vector on Zen 2/Skylake).
        return IntrinsicCycles("xla.pow", ty,
                               {/*f32_vec=*/200.0, /*f64_vec=*/240.0,
                                /*f32_libm=*/30.0, /*f64_libm=*/65.0},
                               /*arity=*/2) +
               SubF32ConvertOverhead(ty);

      case HloOpcode::kDivide:
        if (is_complex) {
          return 24.0 / static_cast<double>(VectorLanes(fty));
        }
        if (primitive_util::IsFloatingPointType(ty)) {
          return (fty == F64 ? 14.0 : 6.0) /
                     static_cast<double>(VectorLanes(fty)) +
                 SubF32ConvertOverhead(ty);
        }
        if (IsEffectiveScalarConstant(*op.operand(1), ctx.fusion)) {
          return 2.5 / static_cast<double>(VectorLanes(ty));
        }
        // Variable integer division has no SIMD instruction on x86 or ARM.
        return primitive_util::BitWidth(ty) >= 64 ? 18.0 : 12.0;

      case HloOpcode::kRemainder:
        if (primitive_util::IsFloatingPointType(ty)) {
          // Lowered to scalar libm fmod / fmodf.
          return (fty == F64 ? 55.0 : 30.0) + SubF32ConvertOverhead(ty);
        }
        if (IsEffectiveScalarConstant(*op.operand(1), ctx.fusion)) {
          return 3.5 / static_cast<double>(VectorLanes(ty));
        }
        return primitive_util::BitWidth(ty) >= 64 ? 18.0 : 12.0;

      case HloOpcode::kConvert: {
        const PrimitiveType src_ty = op.operand(0)->shape().element_type();
        if (src_ty == ty) {
          return 0.0;
        }
        if (ty == BF16) {
          const int64_t lanes = VectorLanes(src_ty == F64 ? F64 : F32);
          return ConvertF32ToBf16VecCycles() / static_cast<double>(lanes);
        }
        if (src_ty == BF16) {
          const double ext =
              1.2 / static_cast<double>(VectorLanes(ty == F64 ? F64 : F32));
          return ty == F16 ? ext + 2.5 / static_cast<double>(VectorLanes(F32))
                           : ext;
        }
        if (src_ty == F16 || ty == F16) {
          const int64_t lanes =
              VectorLanes((src_ty == F64 || ty == F64) ? F64 : F32);
          return 2.5 / static_cast<double>(lanes);
        }
        const int64_t lanes = std::min(VectorLanes(src_ty), VectorLanes(ty));
        return 1.0 / static_cast<double>(lanes);
      }

      case HloOpcode::kCompare: {
        const PrimitiveType src_ty = op.operand(0)->shape().element_type();
        if (primitive_util::IsComplexType(src_ty)) {
          return 1.0 / static_cast<double>(VectorLanes(src_ty));
        }
        if (src_ty == BF16 || src_ty == F16) {
          return 2.5 / static_cast<double>(VectorLanes(F32));
        }
        return 0.5 / static_cast<double>(VectorLanes(src_ty));
      }

      case HloOpcode::kSelect:
        if (is_complex) {
          return 1.5 / static_cast<double>(VectorLanes(fty));
        }
        if (primitive_util::IsFloatingPointType(ty) &&
            primitive_util::BitWidth(ty) < 32) {
          return 0.75 / static_cast<double>(VectorLanes(F32));
        }
        return 0.75 / static_cast<double>(VectorLanes(ty));

      case HloOpcode::kMultiply:
        if (is_complex) {
          return 3.0 / static_cast<double>(VectorLanes(fty));
        }
        if (ty == BF16 || ty == F16) {
          return 0.5 / static_cast<double>(VectorLanes(F32)) +
                 SubF32ConvertOverhead(ty);
        }
        return 0.5 / static_cast<double>(VectorLanes(ty));

      default:
        if (is_complex) {
          return 1.0 / static_cast<double>(VectorLanes(fty));
        }
        if (ty == BF16 || ty == F16) {
          return 0.5 / static_cast<double>(VectorLanes(F32)) +
                 SubF32ConvertOverhead(ty);
        }
        return 0.5 / static_cast<double>(VectorLanes(ty));
    }
  }

  // Estimates scalar loop carried latency for a single invocation of a reducer
  // computation emitted by ElementalHloToMlir::EmitReduce / EmitReduceWindow.
  double ScalarReducerCyclesPerStep(const HloComputation& comp) const {
    double cycles = 0.0;
    for (const HloInstruction* instr : comp.instructions()) {
      const HloOpcode opcode = instr->opcode();
      if (opcode == HloOpcode::kParameter || opcode == HloOpcode::kConstant ||
          opcode == HloOpcode::kTuple ||
          opcode == HloOpcode::kGetTupleElement ||
          opcode == HloOpcode::kBitcast ||
          opcode == HloOpcode::kBitcastConvert) {
        continue;
      }
      const PrimitiveType ty = instr->shape().element_type();
      switch (opcode) {
        case HloOpcode::kConvert: {
          const PrimitiveType src_ty =
              instr->operand(0)->shape().element_type();
          if (src_ty == ty) {
            break;
          }
          if (ty == BF16 && !has_avx512bf16_) {
            cycles += 6.0;
          } else if (src_ty == BF16 || src_ty == F16 || ty == F16) {
            cycles += 1.5;
          } else {
            cycles += 1.0;
          }
          break;
        }
        case HloOpcode::kCompare: {
          const PrimitiveType src_ty =
              instr->operand(0)->shape().element_type();
          cycles += primitive_util::IsFloatingPointType(src_ty) ? 1.5 : 1.0;
          break;
        }
        case HloOpcode::kSelect:
          cycles += 1.5;
          break;
        case HloOpcode::kMap:
          cycles += ScalarReducerCyclesPerStep(*instr->to_apply());
          break;
        case HloOpcode::kDivide:
        case HloOpcode::kRemainder:
        case HloOpcode::kSqrt:
        case HloOpcode::kRsqrt:
          cycles += 14.0;
          break;
        case HloOpcode::kAdd:
        case HloOpcode::kSubtract:
        case HloOpcode::kMultiply:
        case HloOpcode::kMinimum:
        case HloOpcode::kMaximum:
        case HloOpcode::kAbs:
        case HloOpcode::kNegate:
        case HloOpcode::kClamp:
          if (ty == BF16 || ty == F16) {
            // Scalar sub F32 float op expands to extend + F32 ALU + round to
            // nearest even truncate on every loop carried step.
            cycles += has_avx512bf16_ && ty == BF16 ? 5.0 : 12.0;
          } else if (primitive_util::IsFloatingPointType(ty) ||
                     primitive_util::IsComplexType(ty)) {
            cycles += 3.0;
          } else {
            cycles += opcode == HloOpcode::kMultiply ? 3.0 : 1.0;
          }
          break;
        default:
          if (instr->IsElementwise() &&
              (primitive_util::IsFloatingPointType(ty) ||
               primitive_util::IsComplexType(ty))) {
            cycles += std::max(
                3.0,
                ElementwiseOpCyclesPerElement(*instr, FusionCostContext{}) *
                    static_cast<double>(VectorLanes(FloatComputeType(ty))));
          } else {
            cycles += 1.0;
          }
          break;
      }
    }
    return std::max(1.0, cycles);
  }

  double ReducerCyclesPerStep(const HloComputation& comp,
                              PrimitiveType element_type, bool single_output,
                              bool reduces_minor_dim,
                              bool contiguous_1d) const {
    if (single_output) {
      // When the contiguous minor dimension is preserved across outputs, LLVM
      // can vectorize F32/F64 and integer reductions across independent output
      // lanes without reassociating the accumulator.
      if (!reduces_minor_dim && element_type != BF16 && element_type != F16 &&
          !primitive_util::IsComplexType(element_type)) {
        return SubcomputationCyclesPerInvocation(comp);
      }
      if (contiguous_1d) {
        // LLVM auto vectorizes single loop associative integer reductions
        // across the contiguous minor dimension.
        if (IsAssociativeIntegerReducer(comp)) {
          return SubcomputationCyclesPerInvocation(comp);
        }
        // Contiguous 1D reductions stream linearly from cache and should not
        // over split a narrow output across every thread.
        if (element_type == BF16 || element_type == F16 ||
            element_type == F32) {
          return std::min(0.6, ScalarReducerCyclesPerStep(comp));
        }
      }
    }
    return ScalarReducerCyclesPerStep(comp);
  }

  double SubcomputationCyclesPerInvocation(const HloComputation& comp) const {
    double cycles = 0.0;
    for (const HloInstruction* instr : comp.instructions()) {
      cycles += InstructionComputeCycles(*instr, FusionCostContext{});
    }
    return cycles;
  }

  double InstructionComputeCycles(const HloInstruction& op,
                                  const FusionCostContext& ctx) const {
    if (op.IsElementwise()) {
      const double elems = SafeArrayElements(op.shape());
      if (elems == 0.0) {
        return 0.0;
      }
      return elems * ElementwiseOpCyclesPerElement(op, ctx);
    }

    switch (op.opcode()) {
      case HloOpcode::kIota:
        return SafeArrayElements(op.shape()) *
               (0.5 /
                static_cast<double>(VectorLanes(op.shape().element_type())));

      case HloOpcode::kTranspose:
        return SafeArrayElements(op.shape()) *
               DirectStridedTransposeCyclesPerElement(op, ctx);

      case HloOpcode::kConcatenate: {
        const int64_t num_operands = op.operand_count();
        if (num_operands <= 1) {
          return 0.0;
        }
        if (ctx.fusion == nullptr || ctx.concat_hero == &op) {
          // ConcatenateFusionKernelEmitter emits either one CopySliceOp per
          // operand per outer index (fast copy) or one loop per operand without
          // per element binary search branches.
          return ConcatenateOuterElements(op) *
                 static_cast<double>(num_operands);
        }
        // Non hero concatenates lower through ElementalHloToMlir::EmitConcat,
        // emitting a per element binary search tree of scf.if branches.
        const double tree_depth =
            std::ceil(std::log2(static_cast<double>(num_operands)));
        return SafeArrayElements(op.shape()) * 1.5 * tree_depth;
      }

      case HloOpcode::kPad: {
        const double elems = SafeArrayElements(op.shape());
        if (elems == 0.0) {
          return 0.0;
        }
        int64_t padded_dims = 0;
        for (const PaddingConfig::PaddingConfigDimension& dim :
             op.padding_config().dimensions()) {
          if (dim.edge_padding_low() != 0 || dim.edge_padding_high() != 0 ||
              dim.interior_padding() != 0) {
            ++padded_dims;
          }
        }
        if (padded_dims == 0) {
          return 0.0;
        }
        // ElementalHloToMlir::EmitPad evaluates per element range constraints
        // and branches between the source load and padding value.
        return elems * (0.6 + 0.2 * static_cast<double>(padded_dims));
      }

      case HloOpcode::kGather: {
        const double out_elems = SafeArrayElements(op.shape());
        if (out_elems == 0.0) {
          return 0.0;
        }
        const double elem_bytes = ArrayElementBytes(op.shape());
        const double slice_elems =
            std::max(1.0, GatherContiguousSliceBytes(op) / elem_bytes);
        const double num_slices = out_elems / slice_elems;
        // Bounds clamping and offset calculation happen once per contiguous
        // slice, while elements inside a slice copy at SIMD width.
        return num_slices * 2.0 +
               out_elems * (0.5 / static_cast<double>(
                                      VectorLanes(op.shape().element_type())));
      }

      case HloOpcode::kReduce: {
        const Shape& input_shape = op.operand(0)->shape();
        const Shape& out_shape =
            op.shape().IsArray() ? op.shape() : op.shape().tuple_shapes(0);
        const double reductions = std::max(
            0.0, SafeArrayElements(input_shape) - SafeArrayElements(out_shape));
        if (reductions == 0.0) {
          return 0.0;
        }
        const int64_t minor_dim = EffectiveMinorDimension(input_shape);
        const bool reduces_minor =
            minor_dim >= 0 && absl::c_linear_search(op.dimensions(), minor_dim);
        const bool contiguous_1d =
            ReducesOnlyContiguousMinorDimension(input_shape, op.dimensions());
        return reductions * ReducerCyclesPerStep(*op.to_apply(),
                                                 out_shape.element_type(),
                                                 op.shape().IsArray(),
                                                 reduces_minor, contiguous_1d);
      }

      case HloOpcode::kReduceWindow: {
        const Shape& input_shape = op.operand(0)->shape();
        const Shape& out_shape =
            op.shape().IsArray() ? op.shape() : op.shape().tuple_shapes(0);
        const double window_elems = WindowElementCount(op.window());
        const double reductions =
            (window_elems - 1.0) * SafeArrayElements(out_shape);
        if (reductions == 0.0) {
          return 0.0;
        }
        const int64_t minor_dim = EffectiveMinorDimension(input_shape);
        const bool reduces_minor =
            minor_dim >= 0 && op.window().dimensions(minor_dim).size() > 1;
        const bool contiguous_1d =
            WindowReducesOnlyContiguousMinorDimension(input_shape, op.window());
        return reductions * ReducerCyclesPerStep(*op.to_apply(),
                                                 out_shape.element_type(),
                                                 op.shape().IsArray(),
                                                 reduces_minor, contiguous_1d);
      }

      case HloOpcode::kDot: {
        const double flops = static_cast<double>(HloCostAnalysis::GetDotFlops(
            op.operand(0)->shape(), op.shape(), op.dot_dimension_numbers()));
        // Loop fused elemental dots emit a scalar contracting loop.
        return 0.5 * flops * 1.5;
      }

      case HloOpcode::kConvolution: {
        const double flops =
            static_cast<double>(HloCostAnalysis::GetConvolutionFlops(
                &op, op.operand(0)->shape(), op.operand(1)->shape(),
                op.shape()));
        return (0.5 * flops) /
               static_cast<double>(VectorLanes(op.shape().element_type()));
      }

      default:
        return 0.0;
    }
  }

  void AccumulateGatherMemoryCost(const HloInstruction& gather,
                                  double utilization, double& gather_read_bytes,
                                  double& random_miss_ns) const {
    if (utilization <= 0.0) {
      return;
    }
    const Shape& table_shape = gather.operand(0)->shape();
    const double out_bytes = ArrayBytes(gather.shape());
    const double table_bytes = ArrayBytes(table_shape);
    const double slice_bytes = GatherContiguousSliceBytes(gather);
    if (out_bytes <= 0.0 || table_bytes <= 0.0 || slice_bytes <= 0.0) {
      return;
    }
    // Batched gathers index within a per batch sub table rather than across the
    // entire operand tensor.
    double batch_product = 1.0;
    for (int64_t dim :
         gather.gather_dimension_numbers().operand_batching_dims()) {
      batch_product *= static_cast<double>(table_shape.dimensions(dim));
    }
    const double indexed_table_bytes = table_bytes / batch_product;

    const double num_fetches = utilization * (out_bytes / slice_bytes);
    const double bytes_per_fetch =
        std::min(indexed_table_bytes, std::max(slice_bytes, kCacheLineBytes));
    double fetched_bytes = num_fetches * bytes_per_fetch;
    if (indexed_table_bytes <= kL2TierBytes) {
      // Sub tables that fit in private L1/L2 stay cache resident once loaded.
      fetched_bytes = std::min(fetched_bytes, table_bytes);
    }
    gather_read_bytes += fetched_bytes;

    // Random miss latency applies once per independent index lookup when the
    // indexed sub table exceeds private L2 cache.
    double slice_total_elems = 1.0;
    for (int64_t slice_dim : gather.gather_slice_sizes()) {
      slice_total_elems *= static_cast<double>(slice_dim);
    }
    const double num_lookups =
        utilization * (SafeArrayElements(gather.shape()) / slice_total_elems);
    if (indexed_table_bytes > kL3TotalBytes) {
      random_miss_ns += num_lookups * kRandomDramFetchNs;
    } else if (indexed_table_bytes > kL2TierBytes) {
      random_miss_ns += num_lookups * kRandomL3FetchNs;
    }
  }

  static double SliceOperandUtilization(const HloInstruction& slice,
                                        double util) {
    const Shape& in_shape = slice.operand(0)->shape();
    const Shape& out_shape = slice.shape();
    const double in_elems = SafeArrayElements(in_shape);
    const double out_elems = SafeArrayElements(out_shape);
    if (in_elems <= 0.0 || out_elems <= 0.0) {
      return 0.0;
    }
    const double elem_bytes = ArrayElementBytes(in_shape);
    double slice_contiguous_elems = 1.0;
    double row_stride_elems = 1.0;
    bool found_partial = false;
    for (int64_t dim : LayoutUtil::MinorToMajor(in_shape)) {
      const int64_t in_dim = in_shape.dimensions(dim);
      const int64_t out_dim = out_shape.dimensions(dim);
      const int64_t step =
          slice.opcode() == HloOpcode::kSlice ? slice.slice_strides(dim) : 1;
      if (out_dim < in_dim || step > 1) {
        slice_contiguous_elems *=
            step == 1 ? static_cast<double>(out_dim) : 1.0;
        row_stride_elems *= static_cast<double>(in_dim);
        found_partial = true;
        break;
      }
      slice_contiguous_elems *= static_cast<double>(out_dim);
      row_stride_elems *= static_cast<double>(in_dim);
    }
    const double num_slices = out_elems / slice_contiguous_elems;
    if (!found_partial || num_slices <= 1.0) {
      return util * (out_elems / in_elems);
    }
    const double slice_bytes = slice_contiguous_elems * elem_bytes;
    const double row_stride_bytes = row_stride_elems * elem_bytes;
    // Non contiguous slices fetch at least one cache line per row, and narrow
    // strides (<= 4 cache lines) trigger hardware adjacent line prefetching.
    double effective_slice_bytes = std::max(slice_bytes, kCacheLineBytes);
    if (row_stride_bytes <= 4.0 * kCacheLineBytes) {
      effective_slice_bytes =
          std::max(effective_slice_bytes,
                   std::min(row_stride_bytes, 2.0 * kCacheLineBytes));
    }
    effective_slice_bytes = std::min(effective_slice_bytes, row_stride_bytes);
    const double effective_read_bytes = num_slices * effective_slice_bytes;
    const double in_bytes = in_elems * elem_bytes;
    return util * std::min(1.0, effective_read_bytes / in_bytes);
  }

  ExecutionCostNs EstimateFusionCost(const HloFusionInstruction& fusion) const {
    const FusionCostContext ctx{
        /*fusion=*/&fusion,
        /*concat_hero=*/FindCpuConcatenateFusionHero(fusion),
        /*is_tiled_fusion=*/enable_tiled_emitter_ &&
            CheckTiledFusionSupported(fusion).ok() &&
            VerifyTensorRanks(fusion).ok(),
    };

    const HloComputation* comp = fusion.fused_instructions_computation();
    std::vector<HloInstruction*> instructions =
        comp->MakeInstructionPostOrder();
    absl::c_reverse(instructions);

    const size_t num_instrs = instructions.size();
    absl::flat_hash_map<const HloInstruction*, size_t> instr_index;
    instr_index.reserve(num_instrs);
    for (size_t i = 0; i < num_instrs; ++i) {
      instr_index.emplace(instructions[i], i);
    }

    // Propagate utilization backward from root so dead branches and sliced or
    // gathered parameters are weighed by what the kernel actually evaluates,
    // while shared elementwise DAG nodes are counted once per root. Roots are
    // stored as sorted reverse post order indices so summation is deterministic
    // without copying hash sets.
    std::vector<RootIndexList> elementwise_roots(num_instrs);
    std::vector<double> root_utilization(num_instrs, 0.0);
    std::vector<double> utilization(num_instrs, 0.0);
    // Tracks parameter/constant leaves read only through gather so their cache
    // line aligned gather traffic replaces full table size.
    std::vector<double> direct_gather_bytes(num_instrs, 0.0);

    const size_t root_slot = instr_index.at(fusion.fused_expression_root());
    elementwise_roots[root_slot].push_back(root_slot);
    root_utilization[root_slot] = 1.0;

    double total_compute_cycles = 0.0;
    double extra_read_bytes = 0.0;
    double random_miss_ns = 0.0;

    for (size_t i = 0; i < num_instrs; ++i) {
      const HloInstruction* instr = instructions[i];
      double util = 0.0;
      for (size_t use_root : elementwise_roots[i]) {
        util += root_utilization[use_root];
      }
      utilization[i] = util;
      if (util <= 0.0) {
        continue;
      }

      total_compute_cycles += util * InstructionComputeCycles(*instr, ctx);
      extra_read_bytes += StridedTransposeExtraReadBytes(*instr, &fusion, util);

      const HloOpcode opcode = instr->opcode();
      if (PreservesElementwiseIndexing(*instr)) {
        const RootIndexList& roots = elementwise_roots[i];
        for (const HloInstruction* operand : instr->operands()) {
          MergeSortedUnique(elementwise_roots[instr_index.at(operand)], roots);
        }
        continue;
      }

      for (int64_t idx = 0; idx < instr->operand_count(); ++idx) {
        const HloInstruction* operand = instr->operand(idx);
        double op_util = util;

        switch (opcode) {
          case HloOpcode::kSlice:
          case HloOpcode::kDynamicSlice:
            op_util = idx == 0 ? SliceOperandUtilization(*instr, util)
                               : std::min(1.0, util);
            break;

          case HloOpcode::kDynamicUpdateSlice:
            if (idx == 0) {
              const double out_elems = SafeArrayElements(instr->shape());
              const double upd_elems =
                  SafeArrayElements(instr->operand(1)->shape());
              op_util =
                  out_elems > 0.0
                      ? util * std::max(0.0, out_elems - upd_elems) / out_elems
                      : 0.0;
            } else if (idx >= 2) {
              op_util = std::min(1.0, util);
            }
            break;

          case HloOpcode::kGather:
            if (idx == 0) {
              if (const HloInstruction* mem_src =
                      DirectMemoryParameterOrConstant(operand);
                  mem_src != nullptr) {
                AccumulateGatherMemoryCost(
                    *instr, util, direct_gather_bytes[instr_index.at(mem_src)],
                    random_miss_ns);
                op_util = 0.0;
              } else {
                const double in_elems = SafeArrayElements(operand->shape());
                op_util =
                    in_elems > 0.0
                        ? util * SafeArrayElements(instr->shape()) / in_elems
                        : 0.0;
              }
            }
            break;

          case HloOpcode::kBroadcast: {
            const double in_elems = SafeArrayElements(operand->shape());
            if (in_elems <= 1.0) {
              op_util = std::min(1.0, util);
            } else {
              const double out_elems = SafeArrayElements(instr->shape());
              const double invariant = BroadcastInvariantInnerElements(*instr);
              op_util = util * (out_elems / invariant) / in_elems;
            }
            break;
          }

          case HloOpcode::kReduce:
            if (idx >= instr->operand_count() / 2) {
              op_util = std::min(1.0, util);
            }
            break;

          case HloOpcode::kReduceWindow:
            if (idx < instr->operand_count() / 2) {
              const double in_elems = SafeArrayElements(operand->shape());
              const Shape& out_shape = instr->shape().IsArray()
                                           ? instr->shape()
                                           : instr->shape().tuple_shapes(0);
              op_util = in_elems > 0.0
                            ? util * SafeArrayElements(out_shape) *
                                  WindowElementCount(instr->window()) / in_elems
                            : 0.0;
            } else {
              op_util = std::min(1.0, util);
            }
            break;

          case HloOpcode::kPad:
            if (idx == 1) {
              op_util = std::min(1.0, util);
            }
            break;

          default:
            break;
        }

        if (op_util > 0.0) {
          const size_t operand_slot = instr_index.at(operand);
          InsertSortedUnique(elementwise_roots[operand_slot], operand_slot);
          root_utilization[operand_slot] += op_util;
        }
      }
    }

    auto source_read_bytes = [&](size_t slot) -> double {
      const double full_bytes = ArrayBytes(instructions[slot]->shape());
      const double direct_util = std::min(1.0, utilization[slot]);
      // If the source is also scanned sequentially, its cache lines are already
      // counted up to full_bytes; otherwise count the gather fetches.
      return std::max(direct_util * full_bytes, direct_gather_bytes[slot]);
    };

    const double write_bytes = RecursiveArrayBytes(fusion.shape());
    double read_bytes = extra_read_bytes;

    for (size_t i = 0; i < num_instrs; ++i) {
      const HloInstruction* instr = instructions[i];
      if (instr->opcode() == HloOpcode::kParameter) {
        read_bytes += source_read_bytes(i);
      } else if (instr->opcode() == HloOpcode::kGetTupleElement &&
                 instr->LatestNonGteAncestor()->opcode() ==
                     HloOpcode::kParameter) {
        read_bytes += source_read_bytes(i);
      } else if (instr->opcode() == HloOpcode::kConstant &&
                 SafeArrayElements(instr->shape()) > 1.0) {
        read_bytes += source_read_bytes(i);
      }
    }

    return ExecutionCostNs{
        /*core_ns=*/total_compute_cycles / kCyclesPerNs + random_miss_ns,
        /*memory_ns=*/SequentialMemoryTimeNs(read_bytes, write_bytes),
    };
  }

  ExecutionCostNs EstimateStandaloneInstructionCost(
      const HloInstruction& instr) const {
    const double compute_ns =
        InstructionComputeCycles(instr, FusionCostContext{}) / kCyclesPerNs;

    const double write_bytes = RecursiveArrayBytes(instr.shape());
    double read_bytes = 0.0;
    double random_miss_ns = 0.0;

    switch (instr.opcode()) {
      case HloOpcode::kSlice:
        read_bytes += SliceOperandUtilization(instr, /*util=*/1.0) *
                      ArrayBytes(instr.operand(0)->shape());
        break;
      case HloOpcode::kDynamicSlice:
        read_bytes += SliceOperandUtilization(instr, /*util=*/1.0) *
                      ArrayBytes(instr.operand(0)->shape());
        for (int64_t i = 1; i < instr.operand_count(); ++i) {
          read_bytes += ArrayBytes(instr.operand(i)->shape());
        }
        break;
      case HloOpcode::kGather:
        AccumulateGatherMemoryCost(instr, /*utilization=*/1.0, read_bytes,
                                   random_miss_ns);
        read_bytes += ArrayBytes(instr.operand(1)->shape());
        break;
      case HloOpcode::kTranspose:
      case HloOpcode::kCopy:
        read_bytes +=
            ArrayBytes(instr.operand(0)->shape()) +
            StridedTransposeExtraReadBytes(instr, /*enclosing_fusion=*/nullptr,
                                           /*utilization=*/1.0);
        break;
      default:
        for (const HloInstruction* operand : instr.operands()) {
          read_bytes += RecursiveArrayBytes(operand->shape());
        }
        break;
    }

    return ExecutionCostNs{
        /*core_ns=*/compute_ns + random_miss_ns,
        /*memory_ns=*/SequentialMemoryTimeNs(read_bytes, write_bytes),
    };
  }

  int64_t ChooseTaskCount(const ExecutionCostNs& cost,
                          const HloInstruction& instruction) const {
    const double single_thread_ns = std::max(cost.core_ns, cost.memory_ns);
    if (!std::isfinite(single_thread_ns) ||
        single_thread_ns < 2.0 * kMinWorkPerTaskNs) {
      return 1;
    }

    const CpuWorkPartitioner partitioner =
        CpuWorkPartitioner::ForInstruction(instruction);
    if (partitioner.max_work_groups() < 2) {
      return 1;
    }

    const int64_t work_capped_tasks = static_cast<int64_t>(
        std::min<double>(static_cast<double>(max_parallelism_),
                         single_thread_ns / kMinWorkPerTaskNs));
    const int64_t max_tasks = std::min(
        {max_parallelism_, partitioner.max_work_groups(), work_capped_tasks});
    if (max_tasks < 2) {
      return 1;
    }

    // Minimize the geometric mean of predicted wall time and predicted CPU time
    // (sqrt(wall * (tasks * wall)) = wall * sqrt(tasks)), so doubling task
    // count requires at least a sqrt(2) (~1.41x) wall speedup.
    double best_objective = single_thread_ns;
    int64_t best_tasks = 1;
    absl::flat_hash_set<int64_t> evaluated_workgroups;
    evaluated_workgroups.reserve(static_cast<size_t>(max_tasks));

    for (int64_t tasks = 2; tasks <= max_tasks; ++tasks) {
      const CpuWorkPartition part = partitioner.Partition(tasks);
      if (part.num_work_groups < 2) {
        continue;
      }
      const int64_t actual_wg =
          partitioner.is_fast_concatenate()
              ? CeilOfRatio(part.partitioned_dim_size, part.split_tile_size)
              : part.num_work_groups;
      if (actual_wg < 2 || !evaluated_workgroups.insert(actual_wg).second) {
        continue;
      }

      const double work_frac = static_cast<double>(part.split_tile_size) /
                               static_cast<double>(part.partitioned_dim_size);
      const double imbalance = work_frac * static_cast<double>(actual_wg);
      const double guard_factor =
          part.has_in_bounds_guard ? kInBoundsGuardFactor : 1.0;

      const double task_core_ns = cost.core_ns * work_frac * guard_factor;
      const double mem_parallelism =
          static_cast<double>(std::min(actual_wg, max_memory_tasks_));
      const double task_memory_ns =
          (cost.memory_ns / mem_parallelism) * imbalance * guard_factor;
      const double total_ns =
          kDispatchBaseNs +
          kDispatchPerTaskNs * static_cast<double>(actual_wg) +
          std::max(task_core_ns, task_memory_ns);
      const double objective =
          total_ns * std::sqrt(static_cast<double>(actual_wg));
      if (objective < best_objective) {
        best_objective = objective;
        best_tasks = actual_wg;
      }
    }

    return best_tasks;
  }

  ScatterProducerCost EstimateScatterProducerCost(
      const HloFusionInstruction& fusion,
      const HloScatterInstruction& scatter) const {
    absl::flat_hash_set<int64_t> dest_params;
    for (const HloInstruction* operand : scatter.scatter_operands()) {
      const HloInstruction* base = operand;
      while (base->opcode() == HloOpcode::kBitcast) {
        base = base->operand(0);
      }
      if (base->opcode() == HloOpcode::kParameter) {
        dest_params.insert(base->parameter_number());
      }
    }

    const FusionCostContext ctx{/*fusion=*/&fusion};
    ScatterProducerCost cost;
    for (const HloInstruction* instr :
         fusion.fused_instructions_computation()->MakeInstructionPostOrder()) {
      if (instr == &scatter || instr->user_count() == 0) {
        continue;
      }
      if (instr->opcode() == HloOpcode::kParameter ||
          instr->opcode() == HloOpcode::kConstant) {
        if (instr->opcode() == HloOpcode::kParameter &&
            dest_params.contains(instr->parameter_number())) {
          continue;
        }
        if (instr->opcode() == HloOpcode::kConstant &&
            SafeArrayElements(instr->shape()) <= 1.0) {
          continue;
        }
        const HloInstruction* sole_user =
            instr->user_count() == 1 ? instr->users()[0] : nullptr;
        if (sole_user != nullptr && sole_user->opcode() == HloOpcode::kGather &&
            sole_user->operand(0) == instr) {
          continue;
        }
        double util = 1.0;
        if (sole_user != nullptr &&
            (sole_user->opcode() == HloOpcode::kSlice ||
             sole_user->opcode() == HloOpcode::kDynamicSlice) &&
            sole_user->operand(0) == instr) {
          util = SliceOperandUtilization(*sole_user, /*util=*/1.0);
        }
        cost.read_bytes += util * ArrayBytes(instr->shape());
        continue;
      }
      if (instr->opcode() == HloOpcode::kGather) {
        AccumulateGatherMemoryCost(*instr, /*utilization=*/1.0, cost.read_bytes,
                                   cost.miss_ns);
      }
      cost.cycles += InstructionComputeCycles(*instr, ctx);
    }
    return cost;
  }

  ScatterCostEstimate EstimateScatterCost(const HloFusionInstruction& fusion,
                                          const HloScatterInstruction& scatter,
                                          int64_t num_updates,
                                          int64_t slice_elems) const {
    const double updates = static_cast<double>(num_updates);
    const double total_elems = updates * static_cast<double>(slice_elems);
    const ScatterProducerCost producer =
        EstimateScatterProducerCost(fusion, scatter);

    const bool use_atomics = !scatter.unique_indices();
    const double unique_false_share_ns =
        use_atomics
            ? 0.0
            : (IsCpuScatterOverwrite(scatter) ? kScatterFalseShareStoreNs
                                              : kScatterFalseShareRmwNs);

    ScatterCostEstimate estimate;
    double write_bytes = 0.0;
    double dest_miss_ns = 0.0;
    int64_t min_vec_lanes =
        VectorLanes(scatter.scatter_operands()[0]->shape().element_type());
    for (int64_t i = 0; i < scatter.scatter_operand_count(); ++i) {
      const Shape& op_shape = scatter.scatter_operands()[i]->shape();
      const Shape& upd_shape = scatter.scatter_updates()[i]->shape();
      const double op_bytes = ArrayBytes(op_shape);
      const double elem_bytes = ArrayElementBytes(op_shape);

      int64_t contiguous_elems = 1;
      for (int64_t dim : LayoutUtil::MinorToMajor(op_shape)) {
        const int64_t slice_dim = upd_shape.dimensions(dim + 1);
        contiguous_elems *= slice_dim;
        if (slice_dim < op_shape.dimensions(dim)) {
          break;
        }
      }
      const double contiguous_bytes =
          static_cast<double>(contiguous_elems) * elem_bytes;
      const double bursts_per_update = static_cast<double>(slice_elems) /
                                       static_cast<double>(contiguous_elems);
      const double burst_bytes =
          std::min(op_bytes, std::max(contiguous_bytes, kCacheLineBytes));
      const double op_bursts = updates * bursts_per_update;
      const double op_lines = std::max(1.0, std::ceil(op_bytes / burst_bytes));
      const double op_line_share = -std::expm1(-op_bursts / op_lines);
      double op_write = op_bursts * burst_bytes;
      if (op_bytes <= kL2TierBytes) {
        op_write = std::min(op_write, op_bytes);
      } else if (op_bytes <= kScatterSharedL3Bytes) {
        // Repeated touches to cache lines resident in shared L3 avoid repeated
        // DRAM write allocate traffic.
        op_write = std::min(op_bytes,
                            std::max(total_elems * elem_bytes,
                                     op_lines * op_line_share * burst_bytes));
      }
      write_bytes += op_write;
      if (op_bytes > kScatterSharedL3Bytes) {
        dest_miss_ns += op_bursts * kScatterRandomDramNs;
      } else if (op_bytes > kL2TierBytes) {
        dest_miss_ns += op_bursts * kRandomL3FetchNs;
      }
      if (!use_atomics && contiguous_bytes < kCacheLineBytes) {
        estimate.false_share_base_ns +=
            op_bursts * unique_false_share_ns * op_line_share;
      }
      if (i == 0) {
        estimate.dest_lines = op_lines;
        estimate.line_share_prob = op_line_share;
      }
      min_vec_lanes = std::min<int64_t>(
          min_vec_lanes,
          std::min<int64_t>(contiguous_elems,
                            VectorLanes(op_shape.element_type())));
    }

    const ScatterDimensionNumbers& dnums = scatter.scatter_dimension_numbers();
    const int64_t index_vec_size =
        scatter.scatter_indices()->shape().dimensions(dnums.index_vector_dim());
    const double index_cycles =
        updates * (1.0 + static_cast<double>(index_vec_size));
    const double reducer_cycles =
        (total_elems / static_cast<double>(min_vec_lanes)) *
        std::max(1.5, SubcomputationCyclesPerInvocation(*scatter.to_apply()));

    estimate.seq_core_ns =
        (producer.cycles + index_cycles + reducer_cycles) / kCyclesPerNs +
        producer.miss_ns;
    estimate.seq_mem_ns = std::max(
        SequentialMemoryTimeNs(producer.read_bytes, write_bytes), dest_miss_ns);
    return estimate;
  }

  int64_t ChooseScatterTaskCount(const HloFusionInstruction& fusion) const {
    const int64_t max_scatter_wg =
        GetCpuScatterMaxWorkGroups(fusion, max_parallelism_, device_spec_);
    if (max_scatter_wg < 2) {
      return 1;
    }

    const auto& scatter =
        *Cast<HloScatterInstruction>(fusion.fused_expression_root());
    const Shape& first_update_shape = scatter.scatter_updates()[0]->shape();
    const int64_t num_updates = first_update_shape.dimensions(0);
    const int64_t slice_elems =
        Product(first_update_shape.dimensions().subspan(1));
    const double updates = static_cast<double>(num_updates);
    const double total_elems = updates * static_cast<double>(slice_elems);
    const ScatterCostEstimate cost =
        EstimateScatterCost(fusion, scatter, num_updates, slice_elems);

    const double seq_wall_ns = std::max(cost.seq_core_ns, cost.seq_mem_ns);
    if (!std::isfinite(seq_wall_ns) || seq_wall_ns < 2.0 * kMinWorkPerTaskNs) {
      return 1;
    }

    const int64_t work_capped_tasks = static_cast<int64_t>(std::min<double>(
        static_cast<double>(max_scatter_wg), seq_wall_ns / kMinWorkPerTaskNs));
    const int64_t max_tasks = std::min(max_scatter_wg, work_capped_tasks);
    if (max_tasks < 2) {
      return 1;
    }

    const bool use_atomics = !scatter.unique_indices();
    const bool direct_rmw = use_atomics && IsCpuScatterDirectAtomicRmw(scatter);
    const double cas_scale = direct_rmw ? 1.0 : 2.0;
    const double atomic_ns =
        use_atomics ? (direct_rmw ? kScatterAtomicRmwNs : kScatterAtomicCasNs)
                    : 0.0;

    // Minimize wall * sqrt(actual_wg), matching ChooseTaskCount so extra tasks
    // must justify their CPU time while charging random destination misses,
    // sub cache line false sharing, and atomic coherence against shared memory
    // parallelism.
    double best_objective = seq_wall_ns;
    int64_t best_tasks = 1;
    absl::flat_hash_set<int64_t> evaluated_workgroups;
    evaluated_workgroups.reserve(static_cast<size_t>(max_tasks));

    for (int64_t tasks = 2; tasks <= max_tasks; ++tasks) {
      const int64_t chunk = CeilOfRatio(num_updates, tasks);
      const int64_t actual_wg = CeilOfRatio(num_updates, chunk);
      if (actual_wg < 2 || !evaluated_workgroups.insert(actual_wg).second) {
        continue;
      }
      const double wg = static_cast<double>(actual_wg);
      const double work_frac = static_cast<double>(chunk) / updates;
      const double imbalance = work_frac * wg;
      const double other_frac = (wg - 1.0) / wg;
      double task_core_ns = cost.seq_core_ns * work_frac;
      double serial_line_ns = 0.0;
      double coherence_mem_ns = cost.false_share_base_ns * other_frac;
      if (use_atomics) {
        task_core_ns += total_elems * atomic_ns * work_frac;
        coherence_mem_ns = total_elems * cas_scale * kScatterAtomicCoherenceNs *
                           other_frac * cost.line_share_prob;
        serial_line_ns =
            (total_elems / cost.dest_lines) *
            (atomic_ns + cas_scale * kScatterHotLineSerialNs * other_frac);
      }
      const double mem_parallelism =
          static_cast<double>(std::min(actual_wg, max_memory_tasks_));
      const double task_mem_ns =
          ((cost.seq_mem_ns + coherence_mem_ns) / mem_parallelism) * imbalance;
      const double wall_ns =
          kDispatchBaseNs + kDispatchPerTaskNs * wg +
          std::max({task_core_ns, serial_line_ns, task_mem_ns});
      const double objective = wall_ns * std::sqrt(wg);
      if (objective < best_objective) {
        best_objective = objective;
        best_tasks = actual_wg;
      }
    }

    VLOG(3) << "ParallelCostModel scatter " << fusion.name()
            << " seq_core_us=" << (cost.seq_core_ns / 1e3)
            << " seq_mem_us=" << (cost.seq_mem_ns / 1e3)
            << " atomics=" << use_atomics << " -> tasks=" << best_tasks;
    return best_tasks;
  }

  const int64_t max_parallelism_;
  const int64_t max_memory_tasks_;
  const HloCostAnalysis::ShapeSizeFunction shape_size_;
  const int64_t effective_vector_bytes_;
  const TargetIntrinsicWidths intrinsic_widths_;
  const bool has_avx512bf16_;
  const bool enable_tiled_emitter_;
  const DeviceSpec device_spec_;
};

}  // namespace

bool IsManyOperandNarrowConcatenate(const HloInstruction& instr) {
  constexpr int64_t kMaxParallelConcatOperands = 64;
  constexpr double kMaxNarrowSliceBytes = 8.0;
  const HloInstruction* concat = nullptr;
  if (instr.opcode() == HloOpcode::kConcatenate) {
    concat = &instr;
  } else if (instr.opcode() == HloOpcode::kFusion) {
    concat = FindCpuConcatenateFusionHero(*Cast<HloFusionInstruction>(&instr));
  }
  if (concat == nullptr ||
      concat->operand_count() < kMaxParallelConcatOperands) {
    return false;
  }
  const double total_bytes =
      SafeArrayElements(concat->shape()) * ArrayElementBytes(concat->shape());
  const double slice_copies = ConcatenateOuterElements(*concat) *
                              static_cast<double>(concat->operand_count());
  if (slice_copies <= 0.0) {
    return false;
  }
  return (total_bytes / slice_copies) <= kMaxNarrowSliceBytes;
}

std::unique_ptr<ParallelCostModel> CreateDefaultParallelCostModel(
    int64_t max_parallelism,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const HloModule& module,
    const TargetMachineFeatures& target_machine_features) {
  const int32_t prefer_vector_width =
      module.config().debug_options().xla_cpu_prefer_vector_width();
  const int64_t effective_vector_bytes = std::max<int64_t>(
      0, target_machine_features.effective_vector_register_byte_size(
             prefer_vector_width));
  const std::string enabled_features =
      target_machine_features.get_enabled_target_features();
  const bool has_avx512bf16 =
      target_machine_features.has_avx512bf16() ||
      absl::StrContains(enabled_features, "+avx512bf16");
  TargetIntrinsicWidths intrinsic_widths =
      BuildTargetIntrinsicWidths(effective_vector_bytes, enabled_features);
  return std::make_unique<DefaultCostModel>(
      max_parallelism, shape_size, effective_vector_bytes,
      std::move(intrinsic_widths), has_avx512bf16,
      options::EnableTiledEmitter(module.config()),
      target_machine_features.device_spec());
}

}  // namespace xla::cpu
