/* Copyright 2019 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
=
=============================================================================*/

#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/utils/dot_utils.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/ml_dtypes.h"

namespace xla {
namespace gpu {
namespace {

namespace m = match;

// Give this instruction a more useful name than "custom-call.42".
absl::Status SetName(HloModule* module, HloInstruction* gemm) {
  if (IsCublasLtMatmul(*gemm)) {
    module->SetAndUniquifyInstrName(gemm, "cublas-lt-matmul");
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                   gemm->backend_config<GpuBackendConfig>());
  const GemmBackendConfig& config = gpu_config.gemm_backend_config();
  const DotDimensionNumbers& dot_dims = config.dot_dimension_numbers();
  bool is_batch_dot = !dot_dims.lhs_batch_dimensions().empty() ||
                      !dot_dims.rhs_batch_dimensions().empty();

  module->SetAndUniquifyInstrName(
      gemm, is_batch_dot ? "cublas-batch-gemm" : "cublas-gemm");
  return absl::OkStatus();
}

bool IsF8Type(const HloInstruction* instr) {
  return primitive_util::IsF8Type(instr->shape().element_type());
}

// Returns a new shape with non-batch dimensions padded to multiples of 16, as
// required by cuBLASLt FP8 gemms.
Shape PadShapeToMultipleOf16(const Shape old_shape,
                             const absl::Span<const int64_t> batch_dims) {
  Shape padded_shape = old_shape;
  for (int i = 0; i < old_shape.dimensions().size(); ++i) {
    if (!absl::c_linear_search(batch_dims, i)) {
      int64_t padded_dimension =
          RoundUpTo<int64_t>(old_shape.dimensions(i), 16);
      padded_shape.set_dimensions(i, padded_dimension);
    }
  }
  return padded_shape;
}

// Pad the dimensions of the operands to the target shape.
HloInstruction* PadOperandToTargetShape(const Shape& target,
                                        HloInstruction* x) {
  if (ShapeUtil::Equal(target, x->shape()) ||
      !ShapeUtil::SameElementType(x->shape(), target)) {
    return x;
  }

  PaddingConfig padding_config;
  for (int i = 0; i < x->shape().dimensions().size(); ++i) {
    auto dimension = padding_config.add_dimensions();
    dimension->set_edge_padding_low(0);
    dimension->set_edge_padding_high(target.dimensions(i) -
                                     x->shape().dimensions(i));
    dimension->set_interior_padding(0);
  }

  HloInstruction* zero = x->AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::Zero(x->shape().element_type())));
  return x->AddInstruction(
      HloInstruction::CreatePad(target, x, zero, padding_config));
}

// Pad the non-batch dimensions of the operands to multiples of 16 as required
// by cuBLASLt FP8 gemms.
HloInstruction* PadOperandToMultipleOf16(absl::Span<const int64_t> batch_dims,
                                         HloInstruction* x) {
  Shape padded_shape = PadShapeToMultipleOf16(x->shape(), batch_dims);
  return PadOperandToTargetShape(padded_shape, x);
}

// Calculates the reciprocal of scalar when invert is true and converts to FP32.
absl::StatusOr<HloInstruction*> InvertAndConvertScalar(HloInstruction* scalar,
                                                       bool invert) {
  DCHECK(ShapeUtil::IsScalar(scalar->shape()));

  if (invert) {
    Literal one_literal = LiteralUtil::One(scalar->shape().element_type());
    HloInstruction* one = scalar->parent()->AddInstruction(
        HloInstruction::CreateConstant(one_literal.Clone()));
    ABSL_ASSIGN_OR_RETURN(scalar, MakeBinaryHlo(HloOpcode::kDivide, one, scalar,
                                           &scalar->metadata()));
  }
  if (scalar->shape().element_type() != F32) {
    scalar = MakeConvertToHlo(scalar, F32, &scalar->metadata());
  }

  return scalar;
}

// A path of instructions by traversing downwards through users, as (op,
// operand_index) pairs. operand_index is the index to get to the previous
// element in the path. I.e.,
// path[i].first->operand(path[i].second) == path[i-1].first
using InstrPath = std::vector<std::pair<HloInstruction*, int>>;

// From 'instr', recursively traverses operands until an FP8 instruction is
// encountered. Only unary ops and a few types of non-unary ops are traversed.
// If an FP8 instruction is found, returns the path from the FP8 instruction to
// 'instr'. Returns nullopt when no FP8 instruction is reached.
//
// The intent is, given 'instr' is the operand of a dot, to find a sequence of
// instruction that can potentially be fused into a cuBLAS LT FP8 gemm.
std::optional<InstrPath> FindF8SubgraphRecursive(
    HloInstruction* instr, absl::flat_hash_set<int>& visited_instrs) {
  // Avoid visiting the same instruction more than once.
  if (!visited_instrs.emplace(instr->unique_id()).second) {
    return std::nullopt;
  }
  if (IsF8Type(instr)) {
    // The initial operand index is meaningless. Arbitrarily use -1.
    return InstrPath{{instr, -1}};
  }
  if (instr->operand_count() == 1 ||
      HloPredicateIsOp<HloOpcode::kDivide, HloOpcode::kDynamicSlice,
                       HloOpcode::kPad>(instr)) {
    std::optional<InstrPath> subgraph =
        FindF8SubgraphRecursive(instr->mutable_operand(0), visited_instrs);
    if (subgraph) {
      subgraph->emplace_back(std::make_pair(instr, 0));
    }
    return subgraph;
  }
  if (HloPredicateIsOp<HloOpcode::kMultiply, HloOpcode::kSelect>(instr)) {
    for (int k = 0; k < 2; ++k) {
      // Iterate over operands 0 and 1 for multiply and operands 1 and 2 for
      // select.
      int operand_idx = k + (HloPredicateIsOp<HloOpcode::kSelect>(instr));
      std::optional<InstrPath> subgraph = FindF8SubgraphRecursive(
          instr->mutable_operand(operand_idx), visited_instrs);
      if (subgraph) {
        subgraph->emplace_back(std::make_pair(instr, operand_idx));
        return subgraph;
      }
    }
  }
  return std::nullopt;
}

// Contains information on a parameter (either the LHS or RHS) for a
// gemm that can be potentially pattern-matched into an FP8 cublasLT gemm.
struct MatchedFp8Param {
  // The FP8 input to the gemm.
  HloInstruction* fp8_input = nullptr;
  // If nonnull, the scale for the 'x'
  HloInstruction* scale = nullptr;
  // Whether the scale, if present, multiplies or divides 'x'
  bool mult_scale = false;
  // A list of instructions from x to the dot instruction commutative with
  // dequantization. Such instructions can be moved before the FP8 gemm.
  InstrPath commutative_ops;
};

// Given an operand of a dot, `instr`, returns a MatchedFp8Param if this operand
// allows rewriting the dot in an FP8 cublasLT custom call, optionally with
// scaling. In particular, returns an MatchedFp8Param if either 'instr' is FP8
// or there is a there is a path from an FP8 instruction 'fp8_input' to 'instr'
// consisting of the following.
// 1. A convert to a wider type.
// 2. Optionally, a multiplication/division by a broadcast scalar, possibly
//    converted to the type of the dequantization, representing the scale. If
//    present, the scalar scale is returned as 'scale' and 'mult_scale' is set
//    to true or false depending on whether there is a multiplication or a
//    division.
// 2a. Optionally, a convert from F32 to BF16/F16 of the result of (1) or (2),
//    as produced by FloatNormalization when the dequantization is computed in
//    F32.
// 3. A possibly-empty set of ops communative with steps (1) and (2), meaning
//    they can be safely moved before step (1). Such ops are returned in
//    'commutative_ops'.
// Steps (1), (2) and (2a) together are a dequantization, and can be fused into
// a cublas LT matmul. Step (3) can be moved before the cublas LT matmul.
std::optional<MatchedFp8Param> MatchFp8Param(HloInstruction* instr) {
  absl::flat_hash_set<int> visited_instrs;
  std::optional<InstrPath> maybe_subgraph =
      FindF8SubgraphRecursive(instr, visited_instrs);
  if (!maybe_subgraph) {
    return std::nullopt;
  }
  InstrPath& subgraph = maybe_subgraph.value();

  MatchedFp8Param param;

  // Directly operating on an FP8 operand.
  if (subgraph.size() == 1) {
    CHECK(IsF8Type(subgraph[0].first));
    param.fp8_input = subgraph[0].first;
    return param;
  }

  int num_dequant_ops;
  // The broadcast scale may be converted to the dequantization type, e.g. when
  // FloatNormalization computes a bf16 dequantization in f32.
  auto is_float_scale = [](const HloInstruction* scale) {
    PrimitiveType type = scale->shape().element_type();
    return primitive_util::IsFloatingPointType(type) &&
           !primitive_util::IsF8Type(type);
  };
  auto scale_pattern = [&param, &is_float_scale]() {
    return m::AnyOf<HloInstruction>(
        m::Broadcast(m::Op(&param.scale)),
        m::Convert(
            m::Broadcast(m::Op(&param.scale).WithPredicate(is_float_scale))));
  };
  // When not operating directly on an FP8 operand, the second and
  // third instructions in the subgraph can describe a dequantization, i.e. a
  // convert instruction followed by a multiply/divide instruction.
  if (subgraph.size() > 2 &&
      Match(subgraph[2].first,
            m::MultiplyAnyOrder(
                m::Convert(m::Op(&param.fp8_input).Is(subgraph[0].first)),
                scale_pattern()))) {
    param.mult_scale = true;
    num_dequant_ops = 2;
  } else if (subgraph.size() > 2 &&
             Match(subgraph[2].first,
                   m::Divide(m::Convert(
                                 m::Op(&param.fp8_input).Is(subgraph[0].first)),
                             scale_pattern()))) {
    param.mult_scale = false;
    num_dequant_ops = 2;
  } else if (subgraph.size() > 1 &&
             Match(subgraph[1].first, m::Convert(m::Op(&param.fp8_input)))) {
    // We have a convert from FP8 without a scale in this case.
    param.scale = nullptr;
    num_dequant_ops = 1;
  } else {
    VLOG(1) << "Possible intended FP8 GEMM operating on "
            << instr->ToShortString() << " not rewritten into FP8 Custom Call.";
    return std::nullopt;
  }

  // FloatNormalization may compute a BF16/F16 dequantization in F32 and
  // convert the result back, e.g. bf16 convert(f32 multiply(f32 convert(fp8),
  // ...)). Treat that convert as part of the dequantization.
  if (subgraph.size() > 1 + num_dequant_ops) {
    const HloInstruction* next = subgraph[1 + num_dequant_ops].first;
    PrimitiveType next_type = next->shape().element_type();
    if (Match(next, m::Convert(m::Op()
                                   .Is(subgraph[num_dequant_ops].first)
                                   .WithElementType(F32))) &&
        (next_type == BF16 || next_type == F16)) {
      ++num_dequant_ops;
    }
  }

  auto preserves_element_type = [](const HloInstruction* instr) -> bool {
    return ShapeUtil::SameElementType(instr->shape(),
                                      instr->operand(0)->shape());
  };

  // Skip the initial FP8 instruction and the dequantization instructions.
  int start = 1 + num_dequant_ops;
  for (int i = start; i < subgraph.size(); ++i) {
    // The remaining instructions must be commutative with dequantization.
    // Bitcast, broadcast, copy, dynamic-slice, pad, reshape, select, slice
    // and transpose instructions are supported.
    if (!Match(subgraph[i].first,
               m::AnyOf<HloInstruction>(
                   m::Bitcast().WithPredicate(preserves_element_type),
                   m::Broadcast(), m::Copy(), m::DynamicSlice(), m::Pad(),
                   m::Reshape(), m::Select(), m::Slice(), m::Transpose()))) {
      VLOG(1) << "Possible intended FP8 GEMM operating on "
              << instr->ToShortString()
              << " not rewritten into FP8 Custom Call.";
      return std::nullopt;
    }
    // One of the operands of select must be zero for the op to be commutative
    // with dequantization.
    if (Match(subgraph[i].first, m::Select()) &&
        !Match(subgraph[i].first->operand(subgraph[i].second == 2 ? 1 : 2),
               m::Broadcast(m::ConstantScalar(0)))) {
      VLOG(1) << "Possible intended FP8 GEMM operating on "
              << instr->ToShortString()
              << " not rewritten into FP8 Custom Call. Select requires a zero "
                 "operand to be exchanged with dequantization.";
      return std::nullopt;
    }
  }

  param.commutative_ops = {subgraph.begin() + start, subgraph.end()};
  return param;
}

// Transposes a matrix by swapping the contracting and non-contracting
// dimension. There must be only one contracting and only one non-contracting
// dimension. Keeps the layout the same.
HloInstruction* TransposeMatrix(HloInstruction* instr, int64_t contracting_dim,
                                absl::Span<const int64_t> batch_dims) {
  auto input_shape = instr->shape();
  // Identify the dimensional order which describes a transpose of the
  // contracting and non-contracting dimensions of the GEMM.
  std::vector<int64_t> permutation(input_shape.dimensions().size(), -1);
  // Discard the batch dimensions.
  for (int64_t batch_dim : batch_dims) {
    permutation[batch_dim] = batch_dim;
  }
  // Identify the non-contracting dimension.
  int non_contracting_dim;
  for (int i = 0; i < input_shape.dimensions().size(); ++i) {
    if (permutation[i] == -1 && contracting_dim != i) {
      non_contracting_dim = i;
    }
  }

  if (Layout::Equal()(input_shape.layout(),
                      LayoutUtil::GetDefaultLayoutForShape(input_shape))) {
    permutation[non_contracting_dim] = contracting_dim;
    permutation[contracting_dim] = non_contracting_dim;

    Shape new_shape = ShapeUtil::PermuteDimensions(permutation, input_shape);
    *new_shape.mutable_layout() = input_shape.layout();

    return instr->AddInstruction(
        HloInstruction::CreateTranspose(new_shape, instr, permutation));
  }

  Shape normalized_input_shape =
      ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(
          input_shape);
  auto a0 = MakeBitcastHlo(instr, normalized_input_shape);

  std::vector<int64_t> layout_permuation(
      input_shape.layout().minor_to_major().begin(),
      input_shape.layout().minor_to_major().end());
  absl::c_reverse(layout_permuation);
  auto inv_perm = InversePermutation(layout_permuation);

  int new_contracting_dim = inv_perm[contracting_dim];
  int new_non_contracting_dim = inv_perm[non_contracting_dim];
  absl::c_iota(permutation, 0);
  std::swap(permutation[new_contracting_dim],
            permutation[new_non_contracting_dim]);

  Shape transpose_shape =
      ShapeUtil::PermuteDimensions(permutation, a0->shape());
  *transpose_shape.mutable_layout() = a0->shape().layout();

  HloInstruction* normalized_transpose = instr->AddInstruction(
      HloInstruction::CreateTranspose(transpose_shape, a0, permutation));

  Shape final_shape = ShapeUtil::PermuteDimensions(inv_perm, transpose_shape);
  *final_shape.mutable_layout() = input_shape.layout();
  return MakeBitcastHlo(normalized_transpose, final_shape);
}

// If the bias is a sequence of ops that depend only on broadcasts of
// constants, materialize the bias if it's small.
//
// Normally the constant-folding pass would materialize the bias if it is
// calculated entirely from constants. But if the bias is a broadcast of a
// constant, constant-folding won't expand the broadcast, on the theory that
// folding broadcasts of constants causes us to consume more memory and can
// actually make things slower (because any op which reads the constant has
// to read more memory).
//
// OTOH in our case, we don't want to run an op that just broadcasts a
// constant so we can fuse it into this gemm. That would defeat the whole
// purpose of this fusion, which is to launch fewer kernels.  So if we can,
// we expand out this constant ourselves.
HloInstruction* MaybeConstantFoldBias(HloInstruction* bias) {
  // This limit was not chosen carefully.
  constexpr int kMaxMaterializeBiasBytes = 8 * 1024 * 1024;

  // Don't fold broadcasts of scalars -- algsimp will just collapse it again.
  auto is_nonscalar = [](const HloInstruction* instr) {
    return !ShapeUtil::IsEffectiveScalar(instr->shape());
  };

  // For now, only fold broadcast(constant) or
  // reshape/transpose/bitcast(broadcast(constant)). This lets us avoid the
  // complexity in the constant-folding pass about what is and isn't legal to
  // fold.
  auto broadcast_of_nonscalar =
      m::Broadcast(m::Constant().WithPredicate(is_nonscalar));

  if (ShapeUtil::ByteSizeOf(bias->shape()) <= kMaxMaterializeBiasBytes &&
      (Match(bias, broadcast_of_nonscalar) ||
       Match(bias, m::Reshape(broadcast_of_nonscalar)) ||
       Match(bias, m::Transpose(broadcast_of_nonscalar)) ||
       Match(bias, m::Bitcast(broadcast_of_nonscalar)))) {
    HloEvaluator evaluator(/*max_loop_iterations=*/0);
    Literal result;
    if (evaluator.TryEvaluate(
            bias, &result,
            /*recursively_evaluate_nonconstant_operands=*/true)) {
      return bias->parent()->AddInstruction(
          HloInstruction::CreateConstant(std::move(result)));
    }
  }
  return bias;
}

auto CublasLtMatmul(HloInstruction** instr) {
  return m::CustomCall(instr, {kCublasLtMatmulCallTarget});
}

bool IsSingleUserWideningConvert(const HloInstruction* operand,
                                 PrimitiveType dst_type) {
  const HloInstruction* cur = operand;
  while (cur->opcode() == HloOpcode::kBitcast) {
    if (cur->user_count() != 1 || cur->HasControlDependencies()) {
      return false;
    }
    cur = cur->operand(0);
  }
  if (cur->opcode() != HloOpcode::kConvert || cur->user_count() != 1 ||
      cur->HasControlDependencies()) {
    return false;
  }
  return cur->shape().element_type() == dst_type &&
         primitive_util::BitWidth(cur->operand(0)->shape().element_type()) <
             primitive_util::BitWidth(dst_type);
}

bool IsSupportedScaleHoistPrecisionAlgorithm(PrecisionConfig::Algorithm alg) {
  switch (alg) {
    case PrecisionConfig::ALG_UNSET:
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
      return true;
    default:
      return false;
  }
}

// Checks whether broadcasting `scale_shape` onto `bcast_dims` of `mul_shape`
// (which is bitcast-equivalent to 2D `gemm_shape`) scales exclusively along
// output dim 0 (LHS non-contracting, returns 0) or output dim 1 (RHS
// non-contracting, returns 1) with matching physical order.
std::optional<int64_t> MatchNonContractingOutputDimForScale(
    const Shape& gemm_shape, const Shape& mul_shape, const Shape& scale_shape,
    absl::Span<const int64_t> bcast_dims) {
  if (!gemm_shape.has_layout() || !mul_shape.has_layout() ||
      !scale_shape.has_layout() || gemm_shape.dimensions().size() != 2) {
    return std::nullopt;
  }

  std::vector<int64_t> mul_non_trivial_m2m;
  for (int64_t dim : mul_shape.layout().minor_to_major()) {
    if (mul_shape.dimensions(dim) > 1) {
      mul_non_trivial_m2m.push_back(dim);
    }
  }

  std::vector<int64_t> mapped_scale_m2m;
  int64_t scale_elements = 1;
  for (int64_t input_dim : scale_shape.layout().minor_to_major()) {
    int64_t dim_size = scale_shape.dimensions(input_dim);
    if (dim_size > 1) {
      mapped_scale_m2m.push_back(bcast_dims[input_dim]);
      scale_elements *= dim_size;
    }
  }
  if (mapped_scale_m2m.empty() ||
      mapped_scale_m2m.size() > mul_non_trivial_m2m.size()) {
    return std::nullopt;
  }

  const int64_t minor_out_dim = gemm_shape.layout().minor_to_major()[0];
  const int64_t major_out_dim = gemm_shape.layout().minor_to_major()[1];

  if (gemm_shape.dimensions(minor_out_dim) == scale_elements &&
      absl::c_equal(mapped_scale_m2m, absl::MakeConstSpan(mul_non_trivial_m2m)
                                          .first(mapped_scale_m2m.size()))) {
    return minor_out_dim;
  }
  if (gemm_shape.dimensions(major_out_dim) == scale_elements &&
      absl::c_equal(mapped_scale_m2m, absl::MakeConstSpan(mul_non_trivial_m2m)
                                          .last(mapped_scale_m2m.size()))) {
    return major_out_dim;
  }
  return std::nullopt;
}

auto CublasLtMatmulF8(HloInstruction** instr) {
  return m::CustomCall(instr, {kCublasLtMatmulF8CallTarget});
}

auto CublasLtMatmulMaybeF8(HloInstruction** instr) {
  return m::CustomCall(
      instr, {kCublasLtMatmulCallTarget, kCublasLtMatmulF8CallTarget});
}

auto CublasLtMatmulMaybeF8OrGrouped(HloInstruction** instr) {
  return m::CustomCall(instr,
                       {kCublasLtMatmulCallTarget, kCublasLtMatmulF8CallTarget,
                        kCublasLtGroupedMatmulCallTarget});
}

auto BcastConstScalar(HloInstruction** instr, double value) {
  return m::Broadcast(instr, m::ConstantScalar(value));
}

auto BcastConstScalar(double value) { return BcastConstScalar(nullptr, value); }

auto BcastConstScalarNear(double value) {
  return m::Broadcast(m::ConstantScalar().WithPredicate(
      [expected = value](const HloInstruction* instr) {
        // Not a very robust floating-point comparison, but good enough for our
        // purposes.
        std::optional<double> actual =
            xla::Cast<const HloConstantInstruction>(instr)
                ->literal()
                .GetAsDouble({});
        if (!actual.has_value()) {
          return false;
        }
        double epsilon;
        switch (instr->shape().element_type()) {
          case F16:
            return *actual ==
                   static_cast<double>(static_cast<Eigen::half>(expected));
          case BF16:
            return *actual ==
                   static_cast<double>(static_cast<bfloat16>(expected));
          case F32:
            epsilon = 128 * std::numeric_limits<float>::epsilon();
            break;
          case F64:
            epsilon = 128 * std::numeric_limits<double>::epsilon();
            break;
          default:
            return false;
        }
        return std::abs(*actual - expected) <
               (std::abs(*actual + expected) * epsilon);
      }));
}

template <typename Pattern>
auto OptionalSlice(HloInstruction** optional_slice, Pattern pattern) {
  return m::AnyOf<HloInstruction>(m::Slice(optional_slice, pattern),
                                  std::move(pattern));
}

template <typename Pattern>
auto OptionalConvert(HloInstruction** optional_convert, Pattern pattern) {
  return m::AnyOf<HloInstruction>(m::Convert(optional_convert, pattern),
                                  std::move(pattern));
}

template <typename Pattern>
auto OptionalBitcast(HloInstruction** optional_bitcast, Pattern pattern) {
  return m::AnyOf<HloInstruction>(m::Bitcast(optional_bitcast, pattern),
                                  std::move(pattern));
}

// Counts the number of final users of an instruction, recursively traversing
// through slice and bitcast operations. If a user is a slice or bitcast, we
// recursively count its users. Otherwise, we count it as a final user.
uint32_t CountFinalUsers(const HloInstruction* instr) {
  uint32_t final_user_count = 0;
  for (const HloInstruction* user : instr->users()) {
    if (user->opcode() == HloOpcode::kSlice ||
        user->opcode() == HloOpcode::kBitcast) {
      // Recursively count users of slice/bitcast operations
      final_user_count += CountFinalUsers(user);
    } else {
      // This is a final user (not a slice or bitcast)
      final_user_count += 1;
    }
  }
  return final_user_count;
}

// Helper function to get a mutable GemmBackendConfig from either a regular
// GEMM or a grouped GEMM.
GemmBackendConfig& GetMutableGemmBackendConfig(GpuBackendConfig& gpu_config) {
  if (gpu_config.has_gemm_backend_config()) {
    return *gpu_config.mutable_gemm_backend_config();
  }
  if (gpu_config.has_grouped_gemm_backend_config()) {
    return *gpu_config.mutable_grouped_gemm_backend_config()
                ->mutable_gemm_backend_config();
  }
  CHECK(false) << "GpuBackendConfig has neither gemm_backend_config nor "
                  "grouped_gemm_backend_config";
}

// Helper function to get a const GemmBackendConfig from either a regular
// GEMM or a grouped GEMM.
const GemmBackendConfig* GetGemmBackendConfig(
    const GpuBackendConfig& gpu_config) {
  if (gpu_config.has_gemm_backend_config()) {
    return &gpu_config.gemm_backend_config();
  }
  if (gpu_config.has_grouped_gemm_backend_config()) {
    return &gpu_config.grouped_gemm_backend_config().gemm_backend_config();
  }
  return nullptr;
}

// Returns true if cuBLAS can handle the operand and output layouts of the dot
// as they are, i.e. the batch, non-contracting and contracting dimensions of
// each shape are physically sequential.
bool CublasSupportsLayouts(const HloInstruction& dot,
                           absl::Span<const DotOperandDims> dims) {
  auto supports = [](const DotOperandDims& d) {
    return MatrixLayout::For(d.shape(), d.Indices(DotOperandDims::kBatch),
                             d.Indices(DotOperandDims::kNonContracting),
                             d.Indices(DotOperandDims::kContracting))
        .ok();
  };
  return supports(dims[0]) && supports(dims[1]) &&
         MatrixLayout::For(dot.shape(), dims[0].Rank(DotOperandDims::kBatch),
                           dims[0].Rank(DotOperandDims::kNonContracting),
                           dims[1].Rank(DotOperandDims::kBatch),
                           dims[1].Rank(DotOperandDims::kNonContracting))
             .ok();
}

// Moves the batch dimensions of a dot operand to the front and merges them into
// one. The result is a bitcast if the batch dimensions are already physically
// adjacent and in order; otherwise the operand is first transposed into the
// default layout.
absl::StatusOr<HloInstruction*> MergeBatchDimensions(HloInstruction* operand,
                                                     DotOperandDims& dims) {
  absl::Span<const int64_t> batch_dims = dims.Indices(DotOperandDims::kBatch);
  std::vector<int64_t> permutation(batch_dims.begin(), batch_dims.end());
  for (int64_t dim = 0; dim < dims.shape().dimensions().size(); ++dim) {
    if (!absl::c_linear_search(batch_dims, dim)) {
      permutation.push_back(dim);
    }
  }
  // ApplyPermutation keeps the physical layout, so the whole chain is a bitcast
  // iff collapsing the transposed shape is.
  dims.ApplyPermutation(permutation);
  const Shape transposed_shape = dims.shape();
  ABSL_RETURN_IF_ERROR(dims.CollapseCategory(DotOperandDims::kBatch,
                                        /*remove_if_empty=*/false));
  Shape merged_shape = dims.shape();
  if (!ShapeUtil::ReshapeIsBitcast(transposed_shape, merged_shape)) {
    ABSL_ASSIGN_OR_RETURN(operand, MakeTransposeHlo(operand, permutation));
    LayoutUtil::SetToDefaultLayout(operand->mutable_shape());
    LayoutUtil::SetToDefaultLayout(&merged_shape);
  }
  return MakeBitcastHlo(operand, merged_shape);
}

// cuBLAS handles any number of batch dimensions as long as they are physically
// sequential, which is what layout assignment arranges for. Dots created or
// modified later (e.g. by SplitkRewriter) can violate this; for those, merge
// the batch dimensions into one.
absl::StatusOr<HloInstruction*> NormalizeBatchDimensions(HloInstruction* dot) {
  const int64_t num_batch_dims =
      dot->dot_dimension_numbers().lhs_batch_dimensions_size();
  if (num_batch_dims < 2) {
    return dot;
  }
  ABSL_ASSIGN_OR_RETURN(auto dims, DotOperandDims::FromDot(dot));
  if (CublasSupportsLayouts(*dot, dims)) {
    return dot;
  }

  std::array<HloInstruction*, 2> operands;
  for (size_t i : {0, 1}) {
    ABSL_ASSIGN_OR_RETURN(operands[i],
                     MergeBatchDimensions(dot->mutable_operand(i), dims[i]));
  }

  ABSL_ASSIGN_OR_RETURN(DotDimensionNumbers new_dnums,
                   DotOperandDims::CreateDotDimensionNumbers(dims));
  // The output batch dimensions are the leading ones; keep the assigned output
  // layout.
  Shape new_dot_shape = ShapeUtil::FilterDimensions(
      [&](int64_t dim) { return dim == 0 || dim >= num_batch_dims; },
      dot->shape());
  new_dot_shape.set_dimensions(0, dims[0].TotalSize(DotOperandDims::kBatch));
  HloInstruction* new_dot = dot->AddInstruction(
      HloInstruction::CreateDot(new_dot_shape, operands[0], operands[1],
                                new_dnums, dot->precision_config()));
  if (ShapeUtil::ReshapeIsBitcast(new_dot_shape, dot->shape())) {
    return MakeBitcastHlo(new_dot, dot->shape(), &dot->metadata());
  }
  return MakeReshapeHlo(dot->shape(), new_dot);
}

// Classifies a ragged-dot by the role its lhs ragged dimension plays in the dot
// dimension numbers. Requires `lhs_ragged_dimensions` to be non-empty; only the
// first ragged dimension is considered.
se::gpu::RaggedDotMode GetRaggedDotMode(
    const RaggedDotDimensionNumbers& ragged_dims) {
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  if (absl::c_linear_search(dot_dims.lhs_batch_dimensions(), lhs_ragged_dim)) {
    return se::gpu::RaggedDotMode::kRaggedBatch;
  }
  if (absl::c_linear_search(dot_dims.lhs_contracting_dimensions(),
                            lhs_ragged_dim)) {
    return se::gpu::RaggedDotMode::kRaggedContracting;
  }
  return se::gpu::RaggedDotMode::kRaggedNonContracting;
}

// Default XTile tile sizes for a ragged-dot fusion; an autotuner may later
// override them.
constexpr int64_t kDefaultRaggedDotBlockM = 32;
constexpr int64_t kDefaultRaggedDotBlockN = 32;
constexpr int64_t kDefaultRaggedDotBlockK = 32;

// Builds the sequential-dimension tile sizes carried by the ragged-dot inside
// an XTile fusion computation.
xtile::Tile BuildRaggedDotSequentialTile(const DotDimensionNumbers& dot_dims,
                                         se::gpu::RaggedDotMode ragged_mode) {
  xtile::Tile tile;
  switch (ragged_mode) {
    case se::gpu::RaggedDotMode::kRaggedBatch:
      // A plain batched GEMM: only the contraction is sequential.
      for (int i = 0; i < dot_dims.lhs_contracting_dimensions_size(); ++i) {
        tile.add_sizes(kDefaultRaggedDotBlockK);
      }
      break;
    case se::gpu::RaggedDotMode::kRaggedNonContracting:
      tile.add_sizes(1);                        // G sequential dim
      tile.add_sizes(kDefaultRaggedDotBlockK);  // K sequential dim
      break;
    case se::gpu::RaggedDotMode::kRaggedContracting:
      tile.add_sizes(kDefaultRaggedDotBlockM);  // M sequential dim
      break;
  }
  return tile;
}

// Builds the parallel output tile sizes carried by an XTile ragged-dot fusion
// instruction.
xtile::Tile BuildRaggedDotOutputTile(const DotDimensionNumbers& dot_dims,
                                     se::gpu::RaggedDotMode ragged_mode) {
  xtile::Tile tile;
  if (ragged_mode == se::gpu::RaggedDotMode::kRaggedContracting) {
    tile.add_sizes(1);  // G dim tile size = 1
  }
  for (int i = 0; i < dot_dims.lhs_batch_dimensions_size(); ++i) {
    tile.add_sizes(1);  // one batch element per tile
  }
  if (ragged_mode == se::gpu::RaggedDotMode::kRaggedContracting) {
    tile.add_sizes(kDefaultRaggedDotBlockK);  // K output tile
  } else {
    tile.add_sizes(kDefaultRaggedDotBlockM);  // M output tile
  }
  tile.add_sizes(kDefaultRaggedDotBlockN);  // N output tile
  return tile;
}

// The rewriting proceeds in a bottom-up way:
//
// (kDot A B) is rewritten into a (kCustomCall:gemm A B)
//
// (kMultiply (kCustomCall:gemm A B) C) is folding C (provided it's a constant)
// into an alpha parameter of the custom call.
//
// (kAdd (kCustomCall:gemm A B) C) is rewritten into (kCustomCall:gemm A B C),
// where the "beta" parameter is set to 1 (provided it was zero before,
// and provided C has no other users).
// We then guide the buffer assignment to alias the buffer of the custom call
// and C.
//
// For scaled FP8 GEMMs on Hopper systems, the following steps mentioned in
// RFC #22 (https://github.com/openxla/xla/discussions/22) are elided and
// rewritten into a Custom Call:
//
// 1. Cast each input from FP8 to a wider type such as FP16 or FP32.
// 2. Unscale each input by multiplying each input by the corresponding input
// scale.
// 3. Evaluate the matrix multiplication on the scaled inputs.
// 4. Compute the maximum of the absolute values in the result of the GEMM
// (DAmax).
// 5. Scale the output by dividing the output by the output scale.
// 6. Cast the output back to FP8. Since saturation should be done on
// overflow, this is represented by a Clamp instruction followed by a Convert
// instruction.

// Steps 1 through 3 can be elided independently of the remainder. Steps 5 and
// 6 are elided only if steps 1 through 3 were successfully transformed. Step
// 4 requires steps 5 and 6, i.e. the computation of DAmax can be elided only
// when the output of the GEMM is requested in FP8 format.
class GemmRewriterVisitor : public DfsHloRewriteVisitor {
 public:
  explicit GemmRewriterVisitor(
      const se::GpuComputeCapability& gpu_version,
      se::SemanticVersion toolkit_version, const GemmRewriterOptions options,
      se::dnn::VersionInfo cudnn_version,
      const std::function<Decision(const HloInstruction*)>&
          is_supported_by_cudnn_fusion)
      : gpu_version_(gpu_version),
        toolkit_version_(toolkit_version),
        options_(options),
        cudnn_version_(cudnn_version),
        is_supported_by_cudnn_fusion_(is_supported_by_cudnn_fusion) {}

  absl::Status HandleDot(HloInstruction* instr) override {
    ABSL_ASSIGN_OR_RETURN(
        bool is_supported_matmul,
        IsCublasSupportedMatMul(*instr,
                                /*allow_matrix_vector_multiplication=*/true));
    if (!is_supported_matmul) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(HloInstruction * normalized_instr,
                     NormalizeBatchDimensions(instr));
    if (normalized_instr != instr) {
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, normalized_instr));
      // After normalization, the dot instruction is followed by a bitcast or
      // reshape, taking the operand to get the actual dot instruction.
      instr = normalized_instr->mutable_operand(0);
    }

    int64_t gemm_rewrite_size_threshold =
        instr->GetModule()
            ->config()
            .debug_options()
            .xla_gpu_gemm_rewrite_size_threshold();
    ABSL_ASSIGN_OR_RETURN(bool is_matmul_tiny,
                     IsMatrixMultiplicationTooSmallForRewriting(
                         *instr, gemm_rewrite_size_threshold));
    if (is_matmul_tiny && IsDotSupportedByClassicalEmitters(*instr)) {
      return absl::OkStatus();
    }

    // Create a GemmBackendConfig based on the instruction.
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                     instr->backend_config<GpuBackendConfig>());
    GemmBackendConfig& gemm_backend_config =
        *gpu_backend_config.mutable_gemm_backend_config();
    gemm_backend_config.set_alpha_real(1.0);
    gemm_backend_config.set_alpha_imag(0.0);
    gemm_backend_config.set_beta(0.0);
    *gemm_backend_config.mutable_dot_dimension_numbers() =
        instr->dot_dimension_numbers();
    *gemm_backend_config.mutable_precision_config() = instr->precision_config();

    HloInstruction* lhs = instr->mutable_operand(0);
    HloInstruction* rhs = instr->mutable_operand(1);
    gemm_backend_config.set_grad_x(instr->get_frontend_attribute("grad_x") ==
                                   "true");
    gemm_backend_config.set_grad_y(instr->get_frontend_attribute("grad_y") ==
                                   "true");

    int64_t lhs_batch_dims_size =
        instr->dot_dimension_numbers().lhs_batch_dimensions_size();
    bool is_lhs_vector =
        lhs->shape().dimensions().size() == lhs_batch_dims_size + 1;
    bool is_rhs_vector =
        rhs->shape().dimensions().size() == lhs_batch_dims_size + 1;
    int64_t lhs_stride =
        is_lhs_vector ? lhs->shape().dimensions(lhs_batch_dims_size)
                      : lhs->shape().dimensions(lhs_batch_dims_size) *
                            lhs->shape().dimensions(lhs_batch_dims_size + 1);
    int64_t rhs_stride =
        is_rhs_vector ? rhs->shape().dimensions(lhs_batch_dims_size)
                      : rhs->shape().dimensions(lhs_batch_dims_size) *
                            rhs->shape().dimensions(lhs_batch_dims_size + 1);

    gemm_backend_config.set_lhs_stride(lhs_stride);
    gemm_backend_config.set_rhs_stride(rhs_stride);

    switch (options_.dtype) {
      case GemmRewriterOptions::DType::kFp8Only: {
        // Rewrite FP8 GEMMs into a type-specific cublasLT Custom Call.
        ABSL_ASSIGN_OR_RETURN(
            bool supported_by_cublaslt,
            GemmIsSupportedByCublasLt(*instr, gemm_backend_config));
        std::optional<MatchedFp8Param> a, b;
        if (supported_by_cublaslt && HloPredicateIsOp<HloOpcode::kDot>(instr) &&
            (a = MatchFp8Param(
                 const_cast<HloInstruction*>(instr->operand(0)))) &&
            (b = MatchFp8Param(
                 const_cast<HloInstruction*>(instr->operand(1))))) {
          ABSL_ASSIGN_OR_RETURN(bool created_call,
                           CreateF8CustomCall(instr, gpu_backend_config,
                                              a.value(), b.value()));
          if (created_call) {
            return absl::OkStatus();
          }
        }
        if (IsF8Type(instr->operand(0))) {
          // FP8 rewriter couldn't rewrite dot with FP8 inputs into cublasLt
          // custom call, so turn into an FP16 dot which may be rewritten as an
          // FP16 Triton, cublas or cublasLt call.
          ABSL_ASSIGN_OR_RETURN(instr, TurnF8DotIntoF16Dot(instr));
        }
        break;
      }
      case GemmRewriterOptions::DType::kNonFp8Only: {
        if (gemm_backend_config.precision_config().algorithm() ==
            PrecisionConfig::ALG_DOT_BF16_BF16_F32) {
          ABSL_RETURN_IF_ERROR(ConvertOperandsTo(instr, BF16));
          gemm_backend_config.mutable_precision_config()->clear_algorithm();
        }
        ABSL_RETURN_IF_ERROR(WidenHalfOperandsIfUnsupportedByCublasLt(
            instr, gemm_backend_config));
        // Rewrite non-FP8 GEMMs into a cublas or cublasLT Custom Call.
        ABSL_ASSIGN_OR_RETURN(
            absl::string_view gemm_custom_call_target,
            GetNonFp8GemmCustomCallTarget(*instr, gemm_backend_config));
        const Shape& output_shape = instr->shape();
        HloInstruction* gemm_call =
            instr->AddInstruction(HloInstruction::CreateCustomCall(
                output_shape,
                {instr->mutable_operand(0), instr->mutable_operand(1)},
                gemm_custom_call_target));
        ABSL_RETURN_IF_ERROR(gemm_call->set_backend_config(gpu_backend_config));
        ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, gemm_call));
      } break;
    };
    return absl::OkStatus();
  }

  absl::Status HandleRaggedDot(HloInstruction* instr) override {
    HloRaggedDotInstruction* ragged_dot = Cast<HloRaggedDotInstruction>(instr);
    absl::InlinedVector<RaggedDotBackend, 3> backends = SelectRaggedDotBackends(
        *ragged_dot, gpu_version_, cudnn_version_, toolkit_version_,
        instr->GetModule()->config().debug_options());
    // Only probe cuDNN when a lower-priority backend could take over: with
    // kCuDnn alone there is nothing to rewrite either way, and
    // RaggedDotRewriter has already expanded the ragged-dot if cuDNN refused
    // it.
    if (backends.size() > 1 && backends.front() == RaggedDotBackend::kCuDnn &&
        (is_supported_by_cudnn_fusion_ == nullptr ||
         !is_supported_by_cudnn_fusion_(ragged_dot).IsAllowed())) {
      backends.erase(backends.begin());
    }
    if (backends.empty()) {
      // Expanded into a regular dot by RaggedDotRewriter, which runs earlier.
      return absl::OkStatus();
    }
    switch (backends.front()) {
      case RaggedDotBackend::kGpuBlasLt:
        return RewriteRaggedDotAsGroupedGemmCustomCall(ragged_dot);
      case RaggedDotBackend::kTriton:
        return RewriteRaggedDotAsTritonFusion(ragged_dot);
      case RaggedDotBackend::kCuDnn:
        // Rewritten by RaggedDotFusionRewriter, which runs later in the fusion
        // pipeline.  Leave it alone.
        break;
    }
    return absl::OkStatus();
  }

  absl::Status RewriteRaggedDotAsGroupedGemmCustomCall(
      HloRaggedDotInstruction* ragged_dot) {
    const RaggedDotDimensionNumbers& ragged_dims =
        ragged_dot->ragged_dot_dimension_numbers();
    const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
    if (ragged_dims.lhs_ragged_dimensions().size() != 1) {
      return absl::UnimplementedError("lhs_ragged_dimensions must have size 1");
    }
    if (GetRaggedDotMode(ragged_dims) ==
            se::gpu::RaggedDotMode::kRaggedNonContracting &&
        ragged_dims.rhs_group_dimensions().size() != 1) {
      return absl::UnimplementedError(
          "rhs_group_dimensions must have size equal to 1 when lhs ragged "
          "dimension is a non-contracting dimension");
    }

    HloInstruction* grouped_gemm_call =
        ragged_dot->AddInstruction(HloInstruction::CreateCustomCall(
            ragged_dot->shape(), ragged_dot->mutable_operands(),
            gpu::kCublasLtGroupedMatmulCallTarget));

    // Create a GroupedGemmBackendConfig based on the instruction.
    ABSL_ASSIGN_OR_RETURN(
        gpu::GpuBackendConfig gpu_backend_config,
        grouped_gemm_call->backend_config<gpu::GpuBackendConfig>());
    GroupedGemmBackendConfig& grouped_gemm_backend_config =
        *gpu_backend_config.mutable_grouped_gemm_backend_config();
    *grouped_gemm_backend_config.mutable_ragged_dot_dimension_numbers() =
        ragged_dims;

    // Create a GemmBackendConfig based on the instruction.
    GemmBackendConfig& gemm_backend_config =
        *grouped_gemm_backend_config.mutable_gemm_backend_config();
    gemm_backend_config.set_alpha_real(1.0);
    gemm_backend_config.set_alpha_imag(0.0);
    gemm_backend_config.set_beta(0.0);
    *gemm_backend_config.mutable_dot_dimension_numbers() = dot_dims;

    gemm_backend_config.set_grad_x(
        ragged_dot->get_frontend_attribute("grad_x") == "true");
    gemm_backend_config.set_grad_y(
        ragged_dot->get_frontend_attribute("grad_y") == "true");

    ABSL_RETURN_IF_ERROR(grouped_gemm_call->set_backend_config(gpu_backend_config));
    return ReplaceInstruction(ragged_dot, grouped_gemm_call);
  }

  // Carries default tile sizes that an autotuner may later override.
  absl::Status RewriteRaggedDotAsTritonFusion(
      HloRaggedDotInstruction* ragged_dot) {
    VLOG(2) << "HandleRaggedDot Triton: " << ragged_dot->name()
            << " operand_count=" << ragged_dot->operand_count()
            << " gs_shape=" << ragged_dot->operand(2)->shape().ToString();

    // The ragged mode drives both the inner Tile (set on fused_ragged_dot
    // before the fused computation is finalised) and the outer
    // BlockLevelFusionConfig (set on the fusion instruction).
    const RaggedDotDimensionNumbers& ragged_dims =
        ragged_dot->ragged_dot_dimension_numbers();
    const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
    se::gpu::RaggedDotMode ragged_mode = GetRaggedDotMode(ragged_dims);

    xtile::Tile inner_tile_config =
        BuildRaggedDotSequentialTile(dot_dims, ragged_mode);

    HloComputation::Builder builder(absl::StrCat(
        "triton_ragged_dot_fusion_", ragged_dot->name(), "_computation"));
    std::vector<HloInstruction*> param_instrs;
    param_instrs.reserve(ragged_dot->operand_count());
    for (int i = 0; i < ragged_dot->operand_count(); ++i) {
      const HloInstruction* operand = ragged_dot->operand(i);
      param_instrs.push_back(
          builder.AddInstruction(HloInstruction::CreateParameter(
              i, operand->shape(), operand->name())));
    }
    HloInstruction* fused_ragged_dot = builder.AddInstruction(
        ragged_dot->CloneWithNewOperands(ragged_dot->shape(), param_instrs));
    ABSL_RETURN_IF_ERROR(fused_ragged_dot->set_backend_config(inner_tile_config));

    HloComputation* new_computation =
        ragged_dot->GetModule()->AddComputationAndUnifyNamesAndIds(
            builder.Build(fused_ragged_dot), /*is_entry=*/false);

    // The XTile emitter compiles a generic Triton fusion through the
    // TileAndEmitXTileModule path when it carries a block_level_fusion_config.
    std::unique_ptr<HloInstruction> fusion_instr = HloInstruction::CreateFusion(
        ragged_dot->shape(), HloInstruction::FusionKind::kCustom,
        ragged_dot->operands(), new_computation);

    GpuBackendConfig gpu_backend_config;
    FusionBackendConfig* fusion_config =
        gpu_backend_config.mutable_fusion_backend_config();
    fusion_config->set_kind(kTritonFusionKind);
    xtile::BlockLevelFusionConfig* blk_cfg =
        fusion_config->mutable_block_level_fusion_config();

    *blk_cfg->add_output_tiles() =
        BuildRaggedDotOutputTile(dot_dims, ragged_mode);

    blk_cfg->set_num_warps(4);
    blk_cfg->set_num_ctas(1);
    blk_cfg->set_num_stages(1);
    ABSL_RETURN_IF_ERROR(fusion_instr->set_backend_config(gpu_backend_config));
    fusion_instr->set_metadata(ragged_dot->metadata());

    return ReplaceWithNewInstruction(ragged_dot, std::move(fusion_instr));
  }

  absl::Status HandleMultiply(HloInstruction* instr) override {
    HloInstruction *alpha, *existing_gemm;
    if (Match(instr,
              m::MultiplyAnyOrder(
                  CublasLtMatmulMaybeF8(&existing_gemm).WithOneUser(),
                  m::Broadcast(m::ConstantScalar(&alpha)).WithOneUser()))) {
      ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                       existing_gemm->backend_config<GpuBackendConfig>());
      GemmBackendConfig& config = *gpu_config.mutable_gemm_backend_config();
      // Do not fuse alpha into S32 GEMM, as they only support fixed values for
      // alpha/beta.
      if (existing_gemm->shape().element_type() == S32) {
        return absl::OkStatus();
      }

      if (config.beta() == 0.0 &&
          config.epilogue() == GemmBackendConfig::DEFAULT &&
          existing_gemm->user_count() == 1) {
        complex128 prev_alpha = {config.alpha_real(), config.alpha_imag()};
        complex128 new_alpha =
            *alpha->literal().GetAsComplex128({}) * prev_alpha;
        config.set_alpha_real(new_alpha.real());
        config.set_alpha_imag(new_alpha.imag());
        ABSL_RETURN_IF_ERROR(existing_gemm->set_backend_config(gpu_config));
        return ReplaceInstruction(instr, existing_gemm);
      }
    }

    HloInstruction* d_scale;
    if (Match(instr, m::MultiplyAnyOrder(
                         CublasLtMatmulF8(&existing_gemm).WithOneUser(),
                         m::Broadcast(m::Op(&d_scale)).WithOneUser()))) {
      return F8ScaleD(instr, existing_gemm, d_scale);
    }

    {
      // Attempt to match approximate GELU activation (including grouped matmul)
      // (https://arxiv.org/abs/1606.08415), where:
      // approx_gelu(x) = x * cdf(x)
      // cdf(x) = 0.5 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3))
      HloInstruction *cdf, *slice_or_bitcast = nullptr;
      if (Match(
              instr,
              m::MultiplyAnyOrder(
                  m::AnyOf<HloInstruction>(
                      m::Slice(&slice_or_bitcast,
                               CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                      m::Bitcast(
                          &slice_or_bitcast,
                          CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                      CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                  m::Op(&cdf).WithOneUser())) &&
          Match(
              cdf,
              m::MultiplyAnyOrder(
                  BcastConstScalar(0.5),
                  m::AddAnyOrder(
                      BcastConstScalar(1.0),
                      m::Tanh(
                          m::MultiplyAnyOrder(
                              BcastConstScalarNear(
                                  std::sqrt(2.0 * std::numbers::inv_pi)),
                              m::AddAnyOrder(
                                  m::Op().Is(slice_or_bitcast ? slice_or_bitcast
                                                              : existing_gemm),
                                  m::MultiplyAnyOrder(
                                      BcastConstScalarNear(0.044715),
                                      m::MultiplyAnyOrder(
                                          m::Op().Is(slice_or_bitcast
                                                         ? slice_or_bitcast
                                                         : existing_gemm),
                                          m::MultiplyAnyOrder(
                                              m::Op().Is(slice_or_bitcast
                                                             ? slice_or_bitcast
                                                             : existing_gemm),
                                              m::Op().Is(slice_or_bitcast
                                                             ? slice_or_bitcast
                                                             : existing_gemm))
                                              .WithOneUser())
                                          .WithOneUser())
                                      .WithOneUser())
                                  .WithOneUser())
                              .WithOneUser())
                          .WithOneUser())))) {
        return FuseGeluActivation(instr, existing_gemm, slice_or_bitcast);
      }
    }

    const auto is_rocm = gpu_version_.IsRocm();
    if (is_rocm) {
      // Attempt to match approximate Swish activation (including grouped
      // matmul)
      // (https://flax.readthedocs.io/en/v0.5.3/_autosummary/flax.linen.swish.html),
      // where: swish(x) = x * sigmoid(x)
      // where: sigmoid(x) = 1/(1 + exp(-x))
      HloInstruction *sigmoid, *slice_or_bitcast = nullptr;
      if (Match(
              instr,
              m::MultiplyAnyOrder(
                  m::AnyOf<HloInstruction>(
                      m::Slice(&slice_or_bitcast,
                               CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                      m::Bitcast(
                          &slice_or_bitcast,
                          CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                      CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)),
                  m::Op(&sigmoid).WithOneUser())) &&
          Match(sigmoid,
                m::Divide(BcastConstScalar(1.0),
                          m::AddAnyOrder(
                              BcastConstScalar(1.0),
                              m::Exp(m::Negate(m::Op().Is(slice_or_bitcast
                                                              ? slice_or_bitcast
                                                              : existing_gemm)))
                                  .WithOneUser())))) {
        return FuseSwishActivation(instr, existing_gemm, slice_or_bitcast);
      }
    }

    HloInstruction* optional_bitcast = nullptr;
    HloInstruction* broadcast = nullptr;
    if (Match(instr,
              m::MultiplyAnyOrder(
                  OptionalBitcast(&optional_bitcast,
                                  CublasLtMatmul(&existing_gemm).WithOneUser())
                      .WithOneUser(),
                  m::Broadcast(&broadcast, m::Op())))) {
      ABSL_ASSIGN_OR_RETURN(bool hoisted,
                       TryHoistBroadcastScaleIntoConvert(
                           instr, existing_gemm, optional_bitcast, broadcast));
      if (hoisted) {
        return absl::OkStatus();
      }
    }
    return absl::OkStatus();
  }

  // Hoists a post-GEMM scalar or per-channel broadcast scale multiply into a
  // single-user widening convert operand of a cuBLASLt matmul so that the
  // scale fuses into the convert prologue and subsequent residual adds can
  // fuse with beta = 1.0.
  absl::StatusOr<bool> TryHoistBroadcastScaleIntoConvert(
      HloInstruction* instr, HloInstruction* gemm, HloInstruction* opt_bitcast,
      HloInstruction* broadcast) {
    if (!instr->GetModule()
             ->config()
             .debug_options()
             .xla_allow_excess_precision()) {
      return false;
    }
    if (gemm->operand_count() != 2 || gemm->operand(0) == gemm->operand(1) ||
        gemm->HasControlDependencies() || instr->HasControlDependencies() ||
        broadcast->HasControlDependencies() ||
        (opt_bitcast != nullptr && opt_bitcast->HasControlDependencies())) {
      return false;
    }
    HloInstruction* gemm_out = opt_bitcast != nullptr ? opt_bitcast : gemm;
    if (!ShapeUtil::Equal(gemm_out->shape(), instr->shape())) {
      return false;
    }

    const PrimitiveType out_type = gemm->shape().element_type();
    if (out_type != F32 && out_type != BF16 && out_type != F16) {
      return false;
    }
    HloInstruction* scale = broadcast->mutable_operand(0);
    if (scale->shape().element_type() != out_type ||
        instr->shape().element_type() != out_type ||
        gemm->operand(0)->shape().element_type() != out_type ||
        gemm->operand(1)->shape().element_type() != out_type) {
      return false;
    }

    ABSL_ASSIGN_OR_RETURN(auto gpu_config, gemm->backend_config<GpuBackendConfig>());
    const GemmBackendConfig& config = gpu_config.gemm_backend_config();
    if (config.beta() != 0.0 ||
        config.epilogue() != GemmBackendConfig::DEFAULT ||
        !IsSupportedScaleHoistPrecisionAlgorithm(
            config.precision_config().algorithm())) {
      return false;
    }

    const DotDimensionNumbers& dot_dims = config.dot_dimension_numbers();
    if (dot_dims.lhs_batch_dimensions_size() != 0 ||
        dot_dims.rhs_batch_dimensions_size() != 0 ||
        dot_dims.lhs_contracting_dimensions_size() != 1 ||
        dot_dims.rhs_contracting_dimensions_size() != 1 ||
        gemm->shape().dimensions().size() != 2 ||
        gemm->operand(0)->shape().dimensions().size() != 2 ||
        gemm->operand(1)->shape().dimensions().size() != 2) {
      return false;
    }

    int64_t operand_idx = -1;
    HloInstruction* scale_for_operand = nullptr;
    std::vector<int64_t> bcast_dims_for_operand;

    if (ShapeUtil::IsEffectiveScalar(scale->shape())) {
      bool lhs_ok = IsSingleUserWideningConvert(gemm->operand(0), out_type);
      bool rhs_ok = IsSingleUserWideningConvert(gemm->operand(1), out_type);
      if (!lhs_ok && !rhs_ok) {
        return false;
      }
      if (lhs_ok && rhs_ok) {
        operand_idx = ShapeUtil::ElementsIn(gemm->operand(0)->shape()) <=
                              ShapeUtil::ElementsIn(gemm->operand(1)->shape())
                          ? 0
                          : 1;
      } else {
        operand_idx = lhs_ok ? 0 : 1;
      }
      Shape scalar_shape = ShapeUtil::MakeShape(out_type, {});
      scale_for_operand = ShapeUtil::Equal(scale->shape(), scalar_shape)
                              ? scale
                              : MakeBitcastHlo(scale, scalar_shape);
    } else {
      std::optional<int64_t> out_dim = MatchNonContractingOutputDimForScale(
          gemm->shape(), gemm_out->shape(), scale->shape(),
          broadcast->dimensions());
      if (!out_dim.has_value()) {
        return false;
      }
      operand_idx = *out_dim;
      if (!IsSingleUserWideningConvert(gemm->operand(operand_idx), out_type)) {
        return false;
      }
      int64_t contracting_dim = operand_idx == 0
                                    ? dot_dims.lhs_contracting_dimensions(0)
                                    : dot_dims.rhs_contracting_dimensions(0);
      int64_t nc_dim = 1 - contracting_dim;
      int64_t nc_size = gemm->shape().dimensions(*out_dim);
      if (gemm->operand(operand_idx)->shape().dimensions(nc_dim) != nc_size) {
        return false;
      }
      Shape flat_scale_shape =
          ShapeUtil::MakeShapeWithDescendingLayout(out_type, {nc_size});
      scale_for_operand = ShapeUtil::Equal(scale->shape(), flat_scale_shape)
                              ? scale
                              : MakeBitcastHlo(scale, flat_scale_shape);
      bcast_dims_for_operand = {nc_dim};
    }

    HloComputation* comp = gemm->parent();
    HloInstruction* gemm_operand = gemm->mutable_operand(operand_idx);
    HloInstruction* bcast_scale =
        comp->AddInstruction(HloInstruction::CreateBroadcast(
            gemm_operand->shape(), scale_for_operand, bcast_dims_for_operand));
    HloInstruction* scaled_operand =
        comp->AddInstruction(HloInstruction::CreateBinary(
            gemm_operand->shape(), HloOpcode::kMultiply, gemm_operand,
            bcast_scale));
    ABSL_RETURN_IF_ERROR(gemm->ReplaceOperandWith(operand_idx, scaled_operand));
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, gemm_out));
    return true;
  }

  // Fuse the scaling of an FP8 GEMM into the Custom Call.
  absl::Status HandleDivide(HloInstruction* instr) override {
    HloInstruction *existing_gemm, *d_scale;
    if (Match(instr, m::Divide(CublasLtMatmulF8(&existing_gemm).WithOneUser(),
                               m::Broadcast(m::Op(&d_scale)).WithOneUser()))) {
      return F8ScaleD(instr, existing_gemm, d_scale);
    }
    return absl::OkStatus();
  }

  absl::Status HandleAdd(HloInstruction* instr) override {
    if (options_.bias_mode == GemmRewriterOptions::BiasMode::kNoBias) {
      // See comments for `GemmRewriterOptions::BiasMode` for details.
      return absl::OkStatus();
    }

    HloInstruction *bias, *existing_gemm = nullptr;
    HloInstruction* optional_slice = nullptr;
    HloInstruction* optional_convert = nullptr;
    HloInstruction* optional_bitcast = nullptr;
    // Attempt to elide broadcast and fuse addition of a vector bias into
    // GEMM (including grouped matmul), including when slicing is applied to the
    // result.
    if (Match(instr,
              m::AddAnyOrder(
                  OptionalBitcast(&optional_bitcast,
                                  OptionalSlice(&optional_slice,
                                                CublasLtMatmulMaybeF8OrGrouped(
                                                    &existing_gemm)
                                                    .WithOneUser())
                                      .WithOneUser())
                      .WithOneUser(),
                  m::Broadcast(&bias,
                               OptionalConvert(&optional_convert, m::Op()))))) {
      ABSL_ASSIGN_OR_RETURN(
          bool was_fused,
          FuseVectorBiasAdd(instr, bias, existing_gemm, optional_slice,
                            optional_convert, optional_bitcast));

      if (was_fused) {
        return absl::OkStatus();
      }
    }
    // Attempt to elide broadcast and fuse addition of a vector bias into
    // *batched* GEMM as a matrix bias addition using FuseMatrixBiasAdd.
    // add(bitcast(gemm(a, b)), broadcast(bias)) ->
    //   bitcast(add(gemm(a, b), bitcast(broadcast(bias)))) ->
    //   bitcast(gemm(a, b, bitcast(broadcast(bias)))) (FuseMatrixBiasAdd)
    //
    if (Match(instr,
              m::AddAnyOrder(
                  m::Bitcast(CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)
                                 .WithOneUser())
                      .WithOneUser(),
                  m::Broadcast(&bias, m::Op()).WithOneUser()))) {
      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * new_add,
          MakeBinaryHlo(HloOpcode::kAdd, existing_gemm,
                        MakeBitcastHlo(bias, existing_gemm->shape())));
      ABSL_RETURN_IF_ERROR(
          ReplaceInstruction(instr, MakeBitcastHlo(new_add, instr->shape())));

      // Continue below.
      instr = new_add;
    }

    // Do not fuse broadcast unless we can fuse its input, as it will cause
    // broadcast materialization.
    auto is_not_broadcast = HloPredicateIsNotOp<HloOpcode::kBroadcast>;

    // add(bitcast(gemm(a, b)), bias) ->
    //   bitcast(add(gemm(a, b), bitcast(bias))) ->
    //   bitcast(gemm(a, b, bitcast(bias))) (later down in this function).
    //
    // We see this idiom in models that contain batch-dots, where we cast
    // between a rank-2 shape for non-batch dots and a higher-rank shape for
    // batch-dots.
    //
    // The last stage of the transform may fail (because of any of the checks in
    // FuseMatrixBiasAdd), but if so that's okay -- we'll have done a useless
    // transformation, but it doesn't hurt anything.
    if (Match(
            instr,
            m::AddAnyOrder(
                m::Bitcast(CublasLtMatmulMaybeF8(&existing_gemm).WithOneUser())
                    .WithOneUser(),
                m::Op(&bias).WithPredicate(is_not_broadcast)))) {
      HloInstruction* new_bitcast =
          MakeBitcastHlo(bias, existing_gemm->shape(), &bias->metadata());
      ABSL_ASSIGN_OR_RETURN(HloInstruction * new_add,
                       MakeBinaryHlo(HloOpcode::kAdd, existing_gemm,
                                     new_bitcast, &bias->metadata()));
      ABSL_RETURN_IF_ERROR(
          ReplaceInstruction(instr, MakeBitcastHlo(new_add, instr->shape())));

      // Continue below transforming new_add.
      instr = new_add;
    }

    // Attempt to fuse matrix bias into gemm with optional convert
    // add(convert(gemm(a, b)), c) -> gemm(a, b, c)
    // add(gemm(a, b), c) -> gemm(a, b, c)
    if (Match(instr,
              m::AddAnyOrder(
                  m::AnyOf<HloInstruction>(
                      CublasLtMatmul(&existing_gemm).WithOneUser(),
                      m::Convert(CublasLtMatmul(&existing_gemm).WithOneUser())
                          .WithOneUser()),
                  m::Op(&bias).WithPredicate(is_not_broadcast)))) {
      ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                       existing_gemm->backend_config<GpuBackendConfig>());
      const GemmBackendConfig& gemm_backend_config =
          gpu_backend_config.gemm_backend_config();
      // check if type combination is supported here
      ABSL_ASSIGN_OR_RETURN(bool types_are_supported,
                       TypesAreSupportedByCublasLt(*existing_gemm,
                                                   gemm_backend_config, instr));

      // for mix type gemm, only fuse add if there is no consumers
      // ROOT add
      // ROOT tuple(add)
      bool has_no_consumer =
          instr->shape().element_type() ==
              existing_gemm->shape().element_type() ||
          instr->user_count() == 0 ||
          (instr->user_count() == 1 &&
           instr->users()[0]->opcode() == HloOpcode::kTuple &&
           instr->users()[0]->user_count() == 0);

      if (types_are_supported && has_no_consumer) {
        return FuseMatrixBiasAdd(instr, bias, existing_gemm);
      }
    }

    HloInstruction* optional_bitcast_matrix = nullptr;
    HloInstruction* optional_slice_matrix = nullptr;
    if (Match(instr,
              m::AddAnyOrder(
                  OptionalBitcast(&optional_bitcast_matrix,
                                  OptionalSlice(&optional_slice_matrix,
                                                CublasLtMatmulMaybeF8OrGrouped(
                                                    &existing_gemm)
                                                    .WithOneUser()))
                      .WithOneUser(),
                  m::Op(&bias).WithPredicate(is_not_broadcast)))) {
      // The matrix bias must not be FP8, see
      // https://docs.nvidia.com/cuda/cublas/index.html.
      if (!IsF8Type(bias)) {
        return FuseMatrixBiasAdd(instr, bias, existing_gemm,
                                 optional_bitcast_matrix,
                                 optional_slice_matrix);
      }
    }

    return absl::OkStatus();
  }

  absl::Status HandleMaximum(HloInstruction* instr) override {
    HloInstruction *existing_gemm, *zeros;
    HloInstruction* optional_slice_or_bitcast = nullptr;
    // Attempt to elide maximum and fuse ReLU activation into GEMM (including
    // grouped matmul), including when slicing or bitcasting is applied to the
    // result.
    if (Match(instr,
              m::MaximumAnyOrder(
                  m::AnyOf<HloInstruction>(
                      m::Slice(&optional_slice_or_bitcast,
                               CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)
                                   .WithOneUser()),
                      m::Bitcast(&optional_slice_or_bitcast,
                                 CublasLtMatmulMaybeF8OrGrouped(&existing_gemm)
                                     .WithOneUser()),
                      CublasLtMatmulMaybeF8OrGrouped(&existing_gemm))
                      .WithOneUser(),
                  m::Broadcast(&zeros, m::ConstantScalar(0))))) {
      ABSL_RETURN_IF_ERROR(FuseReluActivation(instr, zeros, existing_gemm,
                                         optional_slice_or_bitcast));
    }
    return absl::OkStatus();
  }

  absl::Status HandleConvert(HloInstruction* instr) override {
    HloInstruction *clamp_lower, *clamp_upper, *existing_gemm,
        *d_scale = nullptr, *binary = nullptr;
    // Attempt to elide the scaling and conversion of the result of an FP8
    // GEMM, including the optional calculation of the maximum of the absolute
    // values before scaling, and adapt the Custom Call.
    if (Match(instr,
              m::Convert(
                  m::Clamp(
                      m::Broadcast(m::ConstantScalar(&clamp_lower)),
                      m::AnyOf<HloInstruction>(
                          CublasLtMatmulF8(&existing_gemm),
                          m::Divide(&binary, CublasLtMatmulF8(&existing_gemm),
                                    m::Broadcast(m::Op(&d_scale))),
                          m::MultiplyAnyOrder(&binary,
                                              CublasLtMatmulF8(&existing_gemm),
                                              m::Broadcast(m::Op(&d_scale)))),
                      m::Broadcast(m::ConstantScalar(&clamp_upper)))
                      .WithOneUser()))) {
      return F8ConvertD(
          instr, existing_gemm, d_scale, clamp_lower, clamp_upper,
          /*mult_scale=*/
          (binary && HloPredicateIsOp<HloOpcode::kMultiply>(binary)));
    }
    return absl::OkStatus();
  }

  static absl::StatusOr<se::CudaComputeCapability> GetCudaComputeCapability(
      const se::GpuComputeCapability& gpu_version) {
    auto* cuda_cc = gpu_version.cuda_compute_capability();
    if (cuda_cc == nullptr) {
      return absl::InvalidArgumentError("Compute Capability is not CUDA.");
    }
    return *cuda_cc;
  }

  static absl::StatusOr<se::RocmComputeCapability> GetRocmComputeCapability(
      const se::GpuComputeCapability& gpu_version) {
    auto rocm_cc = gpu_version.rocm_compute_capability();
    if (rocm_cc == nullptr) {
      return absl::InvalidArgumentError("Compute Capability is not ROCm.");
    }
    return *rocm_cc;
  }

  absl::StatusOr<bool> CreateF8CustomCall(HloInstruction* instr,
                                          GpuBackendConfig& gpu_backend_config,
                                          MatchedFp8Param a,
                                          MatchedFp8Param b) {
    GemmBackendConfig& gemm_backend_config =
        *gpu_backend_config.mutable_gemm_backend_config();
    se::CudaComputeCapability cuda_compute_capability;
    if (gpu_version_.IsCuda()) {
      ABSL_ASSIGN_OR_RETURN(cuda_compute_capability,
                       GetCudaComputeCapability(gpu_version_));
      // FP8 GEMM kernels are only available on Ada, Hopper, and later
      // architectures.
      if (!cuda_compute_capability.IsAtLeast(8, 9)) {
        VLOG(1) << "FP8 Custom Calls require Ada, Hopper, or later "
                   "architectures. Got: "
                << cuda_compute_capability.ToString()
                << " and toolkit version: " << toolkit_version_;
        return false;
      }
      // FP8 GEMM kernels are only available with CUDA 12.0 and above
      if (toolkit_version_ < stream_executor::SemanticVersion{12, 0, 0}) {
        VLOG(1) << "FP8 Custom Calls require CUDA 12.0 or newer.";
        return false;
      }
    }

    if (gpu_version_.IsRocm()) {
      ABSL_ASSIGN_OR_RETURN(auto rocm_compute_capability,
                       GetRocmComputeCapability(gpu_version_));
      if (!rocm_compute_capability.has_fp8_support()) {
        VLOG(1) << "FP8 Custom Calls require MI300, or later architectures.";
        return false;
      }
    }

    PrimitiveType a_type = a.fp8_input->shape().element_type();
    PrimitiveType b_type = b.fp8_input->shape().element_type();

    // cuBLASLt FP8 GEMM kernels require one of the two operands to be in
    // F8E4M3FN format.
    if (gpu_version_.IsCuda()) {
      if (a_type == F8E5M2 && b_type == F8E5M2) {
        VLOG(1)
            << "Failed to rewrite " << instr->ToShortString()
            << " into FP8 Custom Call. The element type of one of the operands "
               "must be F8E4M3FN.";
        return false;
      }
      if ((a_type != F8E5M2 && a_type != F8E4M3FN) ||
          (b_type != F8E5M2 && b_type != F8E4M3FN)) {
        VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                << " into FP8 Custom Call. The input types must be F8E5M2 or "
                   "F8E4M3FN, but got "
                << PrimitiveType_Name(a_type) << " and "
                << PrimitiveType_Name(b_type);
        return false;
      }
    }

    if (gpu_version_.IsRocm()) {
      ABSL_ASSIGN_OR_RETURN(auto rocm_compute_capability,
                       GetRocmComputeCapability(gpu_version_));
      if (rocm_compute_capability.has_ocp_fp8_support()) {
        if (a_type == F8E5M2 && b_type == F8E5M2) {
          VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                  << " into FP8 Custom Call. For "
                  << rocm_compute_capability.gfx_version()
                  << " arch, one of the input types must be F8E4M3FN, but got "
                  << PrimitiveType_Name(a_type) << " and "
                  << PrimitiveType_Name(b_type);
          return false;
        }
        if ((a_type != F8E5M2 && a_type != F8E4M3FN) ||
            (b_type != F8E5M2 && b_type != F8E4M3FN)) {
          VLOG(1)
              << "Failed to rewrite " << instr->ToShortString()
              << " into FP8 Custom Call. For "
              << rocm_compute_capability.gfx_version()
              << " arch, the input types must be F8E5M2 or F8E4M3FN, but got "
              << PrimitiveType_Name(a_type) << " and "
              << PrimitiveType_Name(b_type);
          return false;
        }
      }
      if (rocm_compute_capability.has_nanoo_fp8_support()) {
        if (a_type == F8E5M2FNUZ && b_type == F8E5M2FNUZ) {
          VLOG(1)
              << "Failed to rewrite " << instr->ToShortString()
              << " into FP8 Custom Call. For "
              << rocm_compute_capability.gfx_version()
              << " arch, one of the input types must be F8E4M3FNUZ, but got "
              << PrimitiveType_Name(a_type) << " and "
              << PrimitiveType_Name(b_type);
          return false;
        }
        if ((a_type != F8E5M2FNUZ && a_type != F8E4M3FNUZ) ||
            (b_type != F8E5M2FNUZ && b_type != F8E4M3FNUZ)) {
          VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                  << " into FP8 Custom Call. For "
                  << rocm_compute_capability.gfx_version()
                  << " arch, the input types must be F8E5M2FNUZ or F8E4M3FNUZ, "
                     "but got "
                  << PrimitiveType_Name(a_type) << " and "
                  << PrimitiveType_Name(b_type);
          return false;
        }
      }
    }

    const DotDimensionNumbers& dot_dimension_numbers =
        gemm_backend_config.dot_dimension_numbers();
    absl::Span<const int64_t> a_batch_dims =
        dot_dimension_numbers.lhs_batch_dimensions();
    absl::Span<const int64_t> b_batch_dims =
        dot_dimension_numbers.rhs_batch_dimensions();
    const size_t num_batch_dims = a_batch_dims.size();

    // cuBLASLt FP8 GEMM kernels require the scaling factors to be in F32
    // format. Set the factors to one when no scaling factors were captured.
    std::array<bool, 2> mult_scale{a.mult_scale, b.mult_scale};
    std::array<HloInstruction*, 2> scales{a.scale, b.scale}, scales_f32;
    HloInstruction* one_constant = nullptr;
    auto one = [&one_constant, instr]() -> HloInstruction* {
      if (!one_constant) {
        one_constant = instr->AddInstruction(
            HloInstruction::CreateConstant(LiteralUtil::One(F32)));
      }
      return one_constant;
    };

    for (int i = 0; i < scales.size(); ++i) {
      if (scales[i]) {
        if (!ShapeUtil::IsScalar(scales[i]->shape())) {
          VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                  << " into FP8 Custom Call. The scaling factors must be "
                     "scalars.";
          return false;
        }
        scales_f32[i] = scales[i];
        if (scales_f32[i]->shape().element_type() != F32) {
          scales_f32[i] = instr->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::MakeScalarShape(F32), scales_f32[i]));
        }
        if (!mult_scale[i]) {
          scales_f32[i] = instr->AddInstruction(HloInstruction::CreateBinary(
              ShapeUtil::MakeScalarShape(F32), HloOpcode::kDivide, one(),
              scales_f32[i]));
        }
      } else {
        scales_f32[i] = one();
      }
    }

    PrimitiveType d_type = instr->shape().element_type();
    std::unordered_set<PrimitiveType> supported_d_types = {BF16, F16, F32};
    if (gpu_version_.IsCuda()) {
      supported_d_types.insert(F8E4M3FN);
      supported_d_types.insert(F8E5M2);
      if (!supported_d_types.contains(d_type)) {
        VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                << " into FP8 Custom Call. Output type must be "
                   "F8E4M3FN, F8E5M2, BF16, F16 or F32, but got "
                << PrimitiveType_Name(d_type);
        return false;
      }
    }
    if (gpu_version_.IsRocm()) {
      ABSL_ASSIGN_OR_RETURN(auto rocm_compute_capability,
                       GetRocmComputeCapability(gpu_version_));
      if (rocm_compute_capability.has_ocp_fp8_support()) {
        supported_d_types.insert(F8E4M3FN);
        supported_d_types.insert(F8E5M2);
        if (!supported_d_types.contains(d_type)) {
          VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                  << " into FP8 Custom Call. For "
                  << rocm_compute_capability.gfx_version()
                  << " arch output type must be F8E4M3FN, F8E5M2, BF16, F16 or "
                     "F32, but got "
                  << PrimitiveType_Name(d_type);
          return false;
        }
      }
      if (rocm_compute_capability.has_nanoo_fp8_support()) {
        supported_d_types.insert(F8E4M3FNUZ);
        supported_d_types.insert(F8E5M2FNUZ);
        if (!supported_d_types.contains(d_type)) {
          VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                  << " into FP8 Custom Call. For "
                  << rocm_compute_capability.gfx_version()
                  << " arch output type must be F8E4M3FNUZ, F8E5M2FNUZ, BF16, "
                     "F16 or F32, but got "
                  << PrimitiveType_Name(d_type);
          return false;
        }
      }
    }

    // Each operand must have exactly one contracting and one non-contracting
    // dimension.
    absl::Span<const int64_t> a_contracting_dims =
        dot_dimension_numbers.lhs_contracting_dimensions();
    absl::Span<const int64_t> b_contracting_dims =
        dot_dimension_numbers.rhs_contracting_dimensions();
    if (a_contracting_dims.size() != 1 || b_contracting_dims.size() != 1) {
      VLOG(1) << "Failed to rewrite " << instr->ToShortString()
              << " into FP8 Custom Call. A and B must have one contracting "
                 "dimension.";
      return false;
    }
    for (const MatchedFp8Param& param : {a, b}) {
      const HloInstruction* input = param.commutative_ops.empty()
                                        ? param.fp8_input
                                        : param.commutative_ops.back().first;
      if (input->shape().dimensions().size() != num_batch_dims + 2) {
        VLOG(1) << "Failed to rewrite " << instr->ToShortString()
                << "into FP8 Custom Call. Inputs must have exactly one "
                   "contracting and one non-contracting dimension.";
        return false;
      }
    }

    // Sequentially apply the collected unary, dynamic-slice, pad and select ops
    // to the unconverted and unscaled operands.
    auto shift_ops = [&instr](HloInstruction*& x, InstrPath& x_ops) -> void {
      for (std::pair<HloInstruction*, int> op : x_ops) {
        std::vector<HloInstruction*> operands = {x};
        // Insert the additional operands of dynamic-slice ops.
        if (HloPredicateIsOp<HloOpcode::kDynamicSlice>(op.first)) {
          for (int i = 1; i < op.first->operand_count(); ++i) {
            operands.emplace_back(op.first->mutable_operand(i));
          }
        }
        // Convert the second operand of pad ops.
        if (HloPredicateIsOp<HloOpcode::kPad>(op.first)) {
          HloInstruction* convert =
              instr->AddInstruction(HloInstruction::CreateConvert(
                  ShapeUtil::ChangeElementType(op.first->operand(1)->shape(),
                                               x->shape().element_type()),
                  op.first->mutable_operand(1)));
          operands.push_back(convert);
        }
        // Convert and insert the additional operands of select ops.
        if (HloPredicateIsOp<HloOpcode::kSelect>(op.first)) {
          // The first operand is the predicate.
          operands.emplace(operands.begin(), op.first->mutable_operand(0));
          // Convert the remaining operand.
          int operand_idx = op.second == 2 ? 1 : 2;
          HloInstruction* convert =
              instr->AddInstruction(HloInstruction::CreateConvert(
                  ShapeUtil::ChangeElementType(
                      op.first->operand(operand_idx)->shape(),
                      x->shape().element_type()),
                  op.first->mutable_operand(operand_idx)));
          operands.emplace(operands.begin() + operand_idx, convert);
        }
        x = instr->AddInstruction(op.first->CloneWithNewOperands(
            ShapeUtil::MakeShapeWithDenseLayout(
                x->shape().element_type(), op.first->shape().dimensions(),
                op.first->shape().layout().minor_to_major()),
            operands));
      }
      return;
    };
    shift_ops(a.fp8_input, a.commutative_ops);
    shift_ops(b.fp8_input, b.commutative_ops);

    ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> a_non_contracting_dims,
                     GetNonContractingDims(a.fp8_input->shape(), a_batch_dims,
                                           a_contracting_dims));
    ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> b_non_contracting_dims,
                     GetNonContractingDims(b.fp8_input->shape(), b_batch_dims,
                                           b_contracting_dims));
    if (a_non_contracting_dims.size() != 1 ||
        b_non_contracting_dims.size() != 1) {
      VLOG(1) << "Failed to rewrite " << instr->ToShortString()
              << " into FP8 Custom Call. A and B must have one "
                 "non-contracting dimension.";
      return false;
    }

    ABSL_ASSIGN_OR_RETURN(GemmConfig gemm_config,
                     GemmConfig::For(instr, gemm_backend_config, gpu_version_));

    DotDimensionNumbers* dim_nums =
        gemm_backend_config.mutable_dot_dimension_numbers();

    // On non-Blackwell systems, cuBLASLt FP8 GEMM kernels require the first
    // operand, i.e. A, to be row-major. If A is column-major, swap the
    // contracting and non-contracting dimension and transpose the matrix to
    // effectively make it column-major.
    if (!cuda_compute_capability.IsBlackwell()) {
      if (gemm_config.lhs_layout.order == MatrixLayout::Order::kColumnMajor) {
        dim_nums->set_lhs_contracting_dimensions(0, a_non_contracting_dims[0]);
        a.fp8_input =
            TransposeMatrix(a.fp8_input, a_contracting_dims[0], a_batch_dims);
      }

      // Similarly, cuBLASLt requires the second operand to be column-major on
      // non-Blackwell systems, so make it column-major if it is currently
      // row-major.
      if (gemm_config.rhs_layout.order == MatrixLayout::Order::kRowMajor) {
        dim_nums->set_rhs_contracting_dimensions(0, b_non_contracting_dims[0]);
        b.fp8_input =
            TransposeMatrix(b.fp8_input, b_contracting_dims[0], b_batch_dims);
      }
    }

    a.fp8_input = PadOperandToMultipleOf16(a_batch_dims, a.fp8_input);
    b.fp8_input = PadOperandToMultipleOf16(b_batch_dims, b.fp8_input);
    std::vector<int64_t> out_batch_dims(num_batch_dims);
    absl::c_iota(out_batch_dims, 0);
    Shape new_output_shape =
        PadShapeToMultipleOf16(instr->shape(), out_batch_dims);

    std::vector<HloInstruction*> operands_list = {a.fp8_input, b.fp8_input,
                                                  scales_f32[0], scales_f32[1]};

    gemm_backend_config.set_scale_mode(
        static_cast<int32_t>(se::gpu::ScaleMode::kTensorScaling));

    HloInstruction* new_custom_call =
        instr->AddInstruction(HloInstruction::CreateCustomCall(
            ShapeUtil::MakeShapeWithDenseLayout(
                instr->shape().element_type(), new_output_shape.dimensions(),
                instr->shape().layout().minor_to_major()),
            operands_list, kCublasLtMatmulF8CallTarget));
    ABSL_RETURN_IF_ERROR(new_custom_call->set_backend_config(gpu_backend_config));
    ABSL_RETURN_IF_ERROR(SetName(instr->GetModule(), new_custom_call));

    // Slice the result of the GEMM if the operands were padded.
    HloInstruction* slice = nullptr;
    if (new_output_shape.dimensions() != instr->shape().dimensions()) {
      std::vector<int64_t> start_indices(instr->shape().dimensions().size(), 0);
      std::vector<int64_t> strides(instr->shape().dimensions().size(), 1);
      slice = instr->AddInstruction(HloInstruction::CreateSlice(
          instr->shape(), new_custom_call, start_indices,
          instr->shape().dimensions(), strides));
    }

    ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, slice ? slice : new_custom_call));
    VLOG(1) << instr->ToString() << " rewritten into FP8 Custom Call.";
    return true;
  }

  absl::Status F8ScaleD(HloInstruction* instr, HloInstruction* existing_gemm,
                        HloInstruction* d_scale) {
    if (!ShapeUtil::IsScalar(d_scale->shape())) {
      return absl::OkStatus();
    }

    // When the output of an FP8 GEMM is scaled but not type converted to FP8,
    // cublasLT requires the scaling factor to be forwarded to the Custom Call
    // as a_scale (chosen here) or b_scale. The scaling factor is fused here
    // when no input scaling factors were fused during the creation of the
    // Custom Call. When the maximum of the absolute value of the output of an
    // FP8 GEMM is calculated and the output is scaled and type converted to
    // FP8, the scaling of the output is fused in F8ConvertD.
    if (!existing_gemm->operand(2)->IsConstant() ||
        existing_gemm->operand(2)->literal().GetAsDouble({}) != 1.) {
      return absl::OkStatus();
    }

    // The application of the scaling of the output to the input (see previous
    // comment) is not valid for epilogues other than ReLU or when a matrix bias
    // has been fused.
    ABSL_ASSIGN_OR_RETURN(auto gpu_backend_config,
                     existing_gemm->backend_config<GpuBackendConfig>());
    const GemmBackendConfig& config = gpu_backend_config.gemm_backend_config();
    if ((config.epilogue() != GemmBackendConfig::DEFAULT &&
         config.epilogue() != GemmBackendConfig::RELU) ||
        config.beta() != 0.) {
      return absl::OkStatus();
    }

    // If necessary, invert the scaling factor of D and convert to F32.
    ABSL_ASSIGN_OR_RETURN(d_scale,
                     InvertAndConvertScalar(
                         d_scale, HloPredicateIsOp<HloOpcode::kDivide>(instr)));

    ABSL_RETURN_IF_ERROR(existing_gemm->ReplaceOperandWith(2, d_scale));
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, existing_gemm));

    VLOG(1) << "Scaling of FP8 GEMM fused into Custom Call.";
    return absl::OkStatus();
  }

  // Returns whether the BLAS library supports an FP8 output of type `d_type`
  // for the input types of `gemm`. On ROCm, C has the type of D (see
  // matmul_utils.cc), and hipBLASLt supports E4M3 x E4M3 -> E4M3 and mixed
  // E4M3/E5M2 inputs -> E5M2, plus mixed inputs -> E4M3 for OCP types.
  absl::StatusOr<bool> IsSupportedF8OutputType(const HloInstruction& gemm,
                                               PrimitiveType d_type) {
    if (gpu_version_.IsCuda()) {
      return d_type == F8E4M3FN || d_type == F8E5M2;
    }
    if (!gpu_version_.IsRocm()) {
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(auto rocm_compute_capability,
                     GetRocmComputeCapability(gpu_version_));
    PrimitiveType a_type = gemm.operand(0)->shape().element_type();
    PrimitiveType b_type = gemm.operand(1)->shape().element_type();
    bool has_e5m2_input = a_type == F8E5M2 || b_type == F8E5M2 ||
                          a_type == F8E5M2FNUZ || b_type == F8E5M2FNUZ;
    switch (d_type) {
      case F8E4M3FN:
        return rocm_compute_capability.has_ocp_fp8_support();
      case F8E5M2:
        return rocm_compute_capability.has_ocp_fp8_support() && has_e5m2_input;
      case F8E4M3FNUZ:
        return rocm_compute_capability.has_nanoo_fp8_support() &&
               !has_e5m2_input;
      case F8E5M2FNUZ:
        return rocm_compute_capability.has_nanoo_fp8_support() &&
               has_e5m2_input;
      default:
        return false;
    }
  }

  // Returns whether hipBLASLt can apply a D scale to an FP8 output of type
  // `d_type` for the input types of `gemm`: only E4M3 x E4M3 -> E4M3 for OCP
  // types, and every IsSupportedF8OutputType combination for FNUZ types.
  bool SupportsF8OutputDScale(const HloInstruction& gemm,
                              PrimitiveType d_type) const {
    if (d_type != F8E4M3FN && d_type != F8E5M2) {
      return true;
    }
    return gemm.operand(0)->shape().element_type() == F8E4M3FN &&
           gemm.operand(1)->shape().element_type() == F8E4M3FN &&
           d_type == F8E4M3FN;
  }

  absl::Status F8ConvertD(HloInstruction* instr, HloInstruction* existing_gemm,
                          HloInstruction* d_scale, HloInstruction* clamp_lower,
                          HloInstruction* clamp_upper,
                          bool mult_scale = false) {
    // Verify the data types and the operands of clamp.
    if (instr->shape().element_type() == F8E4M3FN) {
      if (!clamp_lower->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e4m3fn>::lowest())) ||
          !clamp_upper->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e4m3fn>::max()))) {
        return absl::OkStatus();
      }
    } else if (instr->shape().element_type() == F8E5M2) {
      if (!clamp_lower->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e5m2>::lowest())) ||
          !clamp_upper->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e5m2>::max()))) {
        return absl::OkStatus();
      }
    } else if (instr->shape().element_type() == F8E4M3FNUZ) {
      if (!clamp_lower->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e4m3fnuz>::lowest())) ||
          !clamp_upper->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e4m3fnuz>::max()))) {
        return absl::OkStatus();
      }
    } else if (instr->shape().element_type() == F8E5M2FNUZ) {
      if (!clamp_lower->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e5m2fnuz>::lowest())) ||
          !clamp_upper->literal().IsAllFloat(static_cast<float>(
              std::numeric_limits<tsl::float8_e5m2fnuz>::max()))) {
        return absl::OkStatus();
      }
    } else {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(
        bool is_supported_output_type,
        IsSupportedF8OutputType(*existing_gemm, instr->shape().element_type()));
    if (!is_supported_output_type) {
      VLOG(1) << "The conversion of the result of "
              << existing_gemm->ToShortString() << " to "
              << PrimitiveType_Name(instr->shape().element_type())
              << " is not fused into the FP8 Custom Call because the output "
                 "type is not supported for its input types.";
      return absl::OkStatus();
    }

    if (d_scale && !ShapeUtil::IsScalar(d_scale->shape())) {
      return absl::OkStatus();
    }

    // The possible second user of the GEMM must be the calculation of the
    // maximum of the absolute value of the result of the GEMM. Since it is
    // unknown in what form this operation will be used, it is identified in a
    // top-down approach by inspecting the users of the GEMM.
    const std::vector<HloInstruction*> gemm_users = existing_gemm->users();
    HloInstruction* reduce_damax = nullptr;
    if (gemm_users.size() == 2) {
      // In the presence of a ReLU activation, the abs instruction is elided
      // since abs(ReLU(x)) = ReLU(x).
      ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                       existing_gemm->backend_config<GpuBackendConfig>());
      const GemmBackendConfig& config = gpu_config.gemm_backend_config();
      for (int i = 0; i < gemm_users.size(); ++i) {
        HloInstruction* maybe_reduce = nullptr;
        if (gemm_users[i]->opcode() == HloOpcode::kAbs) {
          if (gemm_users[i]->users().size() != 1) {
            continue;
          }
          maybe_reduce = gemm_users[i]->users()[0];
        } else {
          // If there is no Abs instruction, relu is required as epilogue to
          // ensure all values are nonnegative.
          if (config.epilogue() != GemmBackendConfig::BIAS_RELU &&
              config.epilogue() != GemmBackendConfig::RELU) {
            continue;
          }
          maybe_reduce = gemm_users[i];
        }

        if (HloPredicateIsOp<HloOpcode::kReduce>(maybe_reduce) &&
            maybe_reduce->operands().size() == 2 &&
            maybe_reduce->operand(1)->opcode() == HloOpcode::kConstant &&
            ShapeUtil::IsScalar(maybe_reduce->operand(1)->shape())) {
          HloInstruction* reduce = maybe_reduce;
          HloComputation* reduce_comp = reduce->to_apply();
          HloInstruction* reduce_comp_root = reduce_comp->root_instruction();
          if (reduce->operand(1)->literal().GetAsDouble({}) <= 0. &&
              HloPredicateIsOp<HloOpcode::kMaximum>(reduce_comp_root) &&
              reduce_comp_root->operand(0)->opcode() == HloOpcode::kParameter &&
              reduce_comp_root->operand(1)->opcode() == HloOpcode::kParameter) {
            reduce_damax = reduce;
          }
        }
      }
      if (!reduce_damax) {
        return absl::OkStatus();
      }
      // hipBLASLt ships no tuned AMAX_D kernels on current ROCm releases (none
      // for gfx950; slow ones for gfx942), so keep the amax reduction and the
      // FP8 conversion unfused.
      if (gpu_version_.IsRocm()) {
        VLOG(1) << "The scaling and conversion of the result of "
                << existing_gemm->ToShortString()
                << " is not fused into the FP8 Custom Call because hipBLASLt "
                   "does not support the amax epilogue on this platform.";
        return absl::OkStatus();
      }
    } else if (gemm_users.size() > 2) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(auto gpu_backend_config,
                     existing_gemm->backend_config<GpuBackendConfig>());
    const GemmBackendConfig& gemm_backend_config =
        gpu_backend_config.gemm_backend_config();

    if (gemm_backend_config.beta() != 0.0) {
      if (existing_gemm->operand(2)->shape().element_type() != BF16 &&
          existing_gemm->operand(2)->shape().element_type() != F16) {
        VLOG(1) << "The scaling and conversion of the result of "
                << existing_gemm->ToShortString()
                << " is not fused into the FP8 Custom Call because it "
                   "conflicts with the existing fusion of the addition of a "
                   "matrix bias with element type other than BF16 or F16.";
        return absl::OkStatus();
      }
      if (gpu_version_.IsRocm()) {
        VLOG(1) << "The scaling and conversion of the result of "
                << existing_gemm->ToShortString()
                << " is not fused into the FP8 Custom Call because "
                   "hipBLASLt does not support matrix bias with FP8 output.";
        return absl::OkStatus();
      }
      // Turn off the output to operand aliasing, since the fp8 output and
      // bf16/fp16 bias have different sizes.
      xla::Cast<HloCustomCallInstruction>(existing_gemm)
          ->set_output_to_operand_aliasing({});
    }

    // hipBLASLt reads the vector bias of a GEMM with FP8 output as F16.
    if (gpu_version_.IsRocm()) {
      ABSL_ASSIGN_OR_RETURN(
          bool has_vector_bias,
          gpublas_lt::EpilogueAddsVectorBias(gemm_backend_config.epilogue()));
      if (has_vector_bias &&
          existing_gemm->operands().back()->shape().element_type() != F16) {
        VLOG(1) << "The scaling and conversion of the result of "
                << existing_gemm->ToShortString()
                << " is not fused into the FP8 Custom Call because hipBLASLt "
                   "only supports an F16 vector bias with FP8 output.";
        return absl::OkStatus();
      }
    }

    // On ROCm, hipBLASLt applies the A and B scales with alpha before the
    // epilogue and the D scale after it, so for the DEFAULT epilogue (beta is 0
    // here) the D scale is folded into the A scale. Other epilogues need
    // kernels that apply a D scale; without them, the output stays unfused.
    if (gpu_version_.IsRocm()) {
      if (d_scale && d_scale->IsConstant() &&
          d_scale->literal().IsAllFloat(1.0f)) {
        d_scale = nullptr;
      }
      std::vector<HloInstruction*> new_operands(
          existing_gemm->operands().begin(), existing_gemm->operands().end());
      GpuBackendConfig new_gpu_backend_config = gpu_backend_config;
      if (d_scale) {
        bool fold_d_scale =
            gemm_backend_config.epilogue() == GemmBackendConfig::DEFAULT;
        if (!fold_d_scale &&
            !SupportsF8OutputDScale(*existing_gemm,
                                    instr->shape().element_type())) {
          VLOG(1) << "The scaling and conversion of the result of "
                  << existing_gemm->ToShortString()
                  << " is not fused into the FP8 Custom Call because hipBLASLt "
                     "does not support a D scale for its types.";
          return absl::OkStatus();
        }
        ABSL_ASSIGN_OR_RETURN(HloInstruction * d_scale_f32,
                         InvertAndConvertScalar(d_scale, !mult_scale));
        if (!fold_d_scale) {
          new_operands.push_back(d_scale_f32);
          new_gpu_backend_config.mutable_gemm_backend_config()->set_has_d_scale(
              true);
        } else if (new_operands[2]->IsConstant() &&
                   new_operands[2]->literal().IsAllFloat(1.0f)) {
          new_operands[2] = d_scale_f32;
        } else {
          ABSL_ASSIGN_OR_RETURN(new_operands[2],
                           MakeBinaryHlo(HloOpcode::kMultiply, new_operands[2],
                                         d_scale_f32, &d_scale->metadata()));
        }
      }
      std::unique_ptr<HloInstruction> new_gemm =
          existing_gemm->CloneWithNewOperands(instr->shape(), new_operands);
      ABSL_RETURN_IF_ERROR(new_gemm->set_backend_config(new_gpu_backend_config));
      ABSL_RETURN_IF_ERROR(ReplaceWithNewInstruction(instr, std::move(new_gemm)));
      VLOG(1) << "Conversion" << (d_scale ? " and scaling" : "")
              << " fused into FP8 GEMM.";
      return absl::OkStatus();
    }

    // If necessary, invert the scaling factor of D and convert to F32. When no
    // scaling factor was captured, set the factor to one.
    if (d_scale) {
      ABSL_ASSIGN_OR_RETURN(d_scale, InvertAndConvertScalar(d_scale, !mult_scale));
    } else {
      d_scale = instr->AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::One(F32)));
    }
    existing_gemm->AppendOperand(d_scale);

    // If present, elide the calculation of the maximum of the absolute values
    // of the result of the GEMM.
    if (reduce_damax) {
      return F8AddDAmax(instr, existing_gemm, reduce_damax);
    }

    std::unique_ptr<HloInstruction> new_gemm =
        existing_gemm->CloneWithNewShape(instr->shape());

    ABSL_RETURN_IF_ERROR(ReplaceWithNewInstruction(instr, std::move(new_gemm)));

    VLOG(1) << "Conversion" << (reduce_damax ? " and amax calculation" : "")
            << " fused into FP8 GEMM.";
    return absl::OkStatus();
  }

  // Adds a scalar DAmax return value to an FP8 GEMM.
  absl::Status F8AddDAmax(HloInstruction* instr, HloInstruction* existing_gemm,
                          HloInstruction* reduce_damax) {
    // Change the output shape of the Custom Call to tuple(D, DAmax).
    Shape damax_shape = ShapeUtil::MakeScalarShape(F32);
    Shape tuple_shape =
        ShapeUtil::MakeTupleShape({instr->shape(), damax_shape});
    HloInstruction* gemm_and_damax =
        instr->AddInstruction(existing_gemm->CloneWithNewShape(tuple_shape));

    ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                     gemm_and_damax->backend_config<GpuBackendConfig>());
    GemmBackendConfig& config = *gpu_config.mutable_gemm_backend_config();
    config.set_damax_output(true);
    ABSL_RETURN_IF_ERROR(gemm_and_damax->set_backend_config(gpu_config));

    // Obtain D and DAmax separately from the output tuple.
    HloInstruction* d =
        instr->AddInstruction(HloInstruction::CreateGetTupleElement(
            instr->shape(), gemm_and_damax, 0));
    HloInstruction* damax = instr->AddInstruction(
        HloInstruction::CreateGetTupleElement(damax_shape, gemm_and_damax, 1));

    // Convert DAmax from FP32 to the requested type and elide reduce.
    HloInstruction* damax_converted = instr->AddInstruction(
        HloInstruction::CreateConvert(reduce_damax->shape(), damax));
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(reduce_damax, damax_converted));
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, d));

    return absl::OkStatus();
  }

  // Returns whether a given PrimitiveType is supported by cuBLASLt Epilogue
  // Fusion. A table of supported data types can be found in the cuBLASLt
  // documentation:
  // https://docs.nvidia.com/cuda/cublas/index.html#cublasLtMatmul. Note that
  // `Ctype` also describes the output type of the GEMM. Rows with `Non-default
  // epilogue not supported` entries in the last column indicate data types not
  // compatible with Epilogue Fusion. DEPRECATED: This standalone function has
  // been moved to GemmRewriterVisitor as a member function to allow
  bool SupportsEpilogueFusion(PrimitiveType type) {
    // ROCm/oneAPI doesn't support F64 epilogue fusion
    if ((gpu_version_.IsRocm() || gpu_version_.IsOneAPI()) && type == F64) {
      return false;
    }

    switch (type) {
      case F8E4M3FN:
      case F8E5M2:
      case F16:
      case BF16:
      case F32:
      case F64:
        return true;
      default:
        return false;
    }
  }

  // Fuses a matrix bias into a cuBLAS call. 'instr' should be an Add
  // instruction in the following form:
  //   Add(OptionalBitcast(OptionalSlice(gemm)), bias)
  // where 'gemm' is expected to be a cuBLAS custom_call. Slice is introduced
  // when the inputs of the gemm are possibly padded. Bitcast is introduced to
  // handle high rank input.
  absl::Status FuseMatrixBiasAdd(HloInstruction* instr, HloInstruction* bias,
                                 const HloInstruction* gemm,
                                 HloInstruction* bitcast = nullptr,
                                 HloInstruction* slice = nullptr) {
    TF_RET_CHECK(Shape::Equal().IgnoreElementType()(bias->shape(),
                                                    bitcast ? bitcast->shape()
                                                    : slice ? slice->shape()
                                                            : gemm->shape()));

    // Do not fuse bias into S32 GEMM, as for this datatype cuBLAS only
    // supports fixed values for alpha/beta.
    if (gemm->shape().element_type() == S32) {
      return absl::OkStatus();
    }

    // To ensure correctness, only slices that chop off the ends of dimensions
    // are supported.
    if (slice) {
      int slice_op_dim = slice->operand(0)->shape().dimensions().size();
      if (slice->slice_starts() != std::vector<int64_t>(slice_op_dim, 0) ||
          slice->slice_strides() != std::vector<int64_t>(slice_op_dim, 1)) {
        return absl::OkStatus();
      }
    }
    // Cublas gemm overwrites the bias matrix, so fusion is only possible if the
    // gemm is the only user. CublasLt gemm can operate out-of-place.
    bool can_overwrite_bias = [bias]() {
      const HloInstruction* underlying_bias = bias;
      while (underlying_bias->opcode() == HloOpcode::kBitcast) {
        if (underlying_bias->user_count() > 1) {
          return false;
        }
        underlying_bias = underlying_bias->operand(0);
      }
      if (underlying_bias->user_count() > 1) {
        // There is another user of the data, do not overwrite it.
        return false;
      }

      if (HloPredicateIsNotOp<HloOpcode::kParameter>(underlying_bias)) {
        // Not a parameter; can overwrite.
        return true;
      }

      // The bias is a parameter of the computation; check if it is aliased.
      if (!underlying_bias->parent()->IsEntryComputation()) {
        // Only the HloModule has input/output aliasing, since this is not the
        // entry computation, there are no guarantees about aliasing; do not
        // overwrite.
        return false;
      }
      const auto& in_out_alias_config =
          underlying_bias->GetModule()->input_output_alias_config();
      // If the parameter is aliased, we can overwrite it.
      // TODO(victorstone): The assumption when calling ParameterHasAlias is
      // that bias is not a tuple. This is why we pass {} as the argument for
      // param_index.
      return in_out_alias_config.ParameterHasAlias(
          underlying_bias->parameter_number(), /*param_index=*/{});
    }();
    bool want_to_fuse_bias =
        IsCublasLtMatmulF8(*gemm) || IsCublasLtMatmul(*gemm) ||
        IsCublasLtGroupedMatmul(*gemm) || can_overwrite_bias;

    auto gpu_config = gemm->backend_config<GpuBackendConfig>().value();
    GemmBackendConfig& config = GetMutableGemmBackendConfig(gpu_config);
    // It is possible to fuse into a cublasLt matmul that already has a vector
    // bias, but no other epilogue will commute with the matrix bias add.
    bool supported_epilogue =
        ((config.epilogue() == GemmBackendConfig::DEFAULT) ||
         (config.epilogue() == GemmBackendConfig::BIAS));

    if ((config.beta() != 0) || !want_to_fuse_bias ||
        (gemm->user_count() != 1) || !supported_epilogue) {
      return absl::OkStatus();
    }

    config.set_beta(1.0);

    std::vector<HloInstruction*> operands(gemm->operands().begin(),
                                          gemm->operands().end());
    HloInstruction* maybe_constant_folded_bias = MaybeConstantFoldBias(bias);
    if (bitcast) {
      // The layout-normalization pass might add a bitcast operation
      // when the matrix bias is transposed.
      // We could therefore have a bitcast op but no slice op.
      // Consequently, we need to check if we have a slice op
      // before accessing its shape.
      const Shape& target_shape = slice ? slice->shape() : gemm->shape();
      maybe_constant_folded_bias =
          instr->AddInstruction(HloInstruction::CreateBitcast(
              target_shape, maybe_constant_folded_bias));
    }

    maybe_constant_folded_bias =
        PadOperandToTargetShape(gemm->shape(), maybe_constant_folded_bias);

    // For grouped GEMM the operand layout is fixed as:
    //   [lhs, rhs, group_sizes, matrix_bias?, vector_bias?]
    // Matrix bias is always at index 3 so that the ordering is stable
    // regardless of which epilogue (matrix vs vector bias) gets fused first.
    // Inserting at position 3 shifts any already-fused vector bias to index 4.
    // For regular GEMM, insert at position 2 (before any other operands).
    bool is_grouped_gemm =
        gemm->custom_call_target() == kCublasLtGroupedMatmulCallTarget;

    // Save the bias index (for aliasing)
    int bias_operand_index;
    if (is_grouped_gemm) {
      bias_operand_index = 3;
      operands.insert(operands.begin() + 3, maybe_constant_folded_bias);
    } else {
      bias_operand_index = 2;
      operands.insert(operands.begin() + 2, maybe_constant_folded_bias);
    }

    std::unique_ptr<HloInstruction> fused_op =
        gemm->CloneWithNewOperands(gemm->shape(), operands);
    // set output shape to bias shape if mix type
    fused_op->mutable_shape()->set_element_type(bias->shape().element_type());
    ABSL_RETURN_IF_ERROR(fused_op->set_backend_config(gpu_config));

    // Choose whether the bias must alias the output. Legacy cublas GEMMs must
    // operate in place and alias the bias with the output, whereas with
    // cublasLt we can choose.
    //
    // Operating in place is always safe; copy-insertion will insert copies if
    // necessary.  But (we assume) copying is slower than operating
    // out-of-place, so for cublasLt (where we have the choice), we try to
    // operate in place if we think it a copy won't be necessary.
    //
    // We assume that parameters are always read-only and therefore we'd need to
    // copy if we were going to operate in place. (This is not quite true; the
    // param could have input/output aliasing.)  We also assume that if there
    // are other uses of the bias, we might need to copy.  (Again, not quite
    // true if those uses all come before this operation.  But copy-insertion
    // runs before scheduling, so it can't know and has to conservatively insert
    // copies.)
    if (can_overwrite_bias) {
      xla::Cast<HloCustomCallInstruction>(fused_op.get())
          ->set_output_to_operand_aliasing({{{}, {bias_operand_index, {}}}});
    }
    ABSL_RETURN_IF_ERROR(SetName(instr->GetModule(), fused_op.get()));
    if (slice) {
      fused_op = slice->CloneWithNewOperands(
          slice->shape(),
          {slice->parent()->AddInstruction(std::move(fused_op))});
    }

    if (bitcast) {
      fused_op = bitcast->CloneWithNewOperands(
          bitcast->shape(),
          {bitcast->parent()->AddInstruction(std::move(fused_op))});
    }

    return ReplaceWithNewInstruction(instr, std::move(fused_op));
  }

  // Fuses a vector bias into a cuBLAS call. 'instr' should be an Add
  // instruction in the following form:
  //   Add(OptionalBitcast(OptionalSlice(gemm)), Broadcast(OptionalConvert()))
  // where 'gemm' is expected to be a cuBLAS custom_call. The optional
  // convert is only used for F8 matmuls as cublasLt has specific constraints
  // on the vector bias type for such matmuls. The optional bitcast is
  // necessary to handle high rank input cases.
  absl::StatusOr<bool> FuseVectorBiasAdd(HloInstruction* instr,
                                         HloInstruction* broadcast,
                                         HloInstruction* gemm,
                                         HloInstruction* slice = nullptr,
                                         HloInstruction* convert = nullptr,
                                         HloInstruction* bitcast = nullptr) {
    if (!bitcast) {
      TF_RET_CHECK(ShapeUtil::Compatible(
          broadcast->shape(), (slice ? slice->shape() : gemm->shape())));
    }
    // Verify that the data type is supported by Epilogue Fusion.
    if (!SupportsEpilogueFusion(gemm->shape().element_type())) {
      return false;
    }
    // On ROCm, hipBLASLt reads the vector bias of a GEMM with FP8 output as
    // F16, and a D scale operand must stay last.
    if (gpu_version_.IsRocm() &&
        primitive_util::IsF8Type(gemm->shape().element_type())) {
      return false;
    }

    HloInstruction* bias = broadcast->mutable_operand(0);

    ABSL_ASSIGN_OR_RETURN(auto gpu_config, gemm->backend_config<GpuBackendConfig>());
    GemmBackendConfig& config = GetMutableGemmBackendConfig(gpu_config);
    // # output column dims == # non-contracting rhs operand dims.
    const DotDimensionNumbers& dot_dims = config.dot_dimension_numbers();
    size_t num_col_dims = gemm->operand(1)->shape().dimensions().size() -
                          dot_dims.rhs_batch_dimensions_size() -
                          dot_dims.rhs_contracting_dimensions_size();

    // For grouped GEMM, subtract the group dimension from num_col_dims
    bool is_grouped_gemm =
        gemm->custom_call_target() == kCublasLtGroupedMatmulCallTarget;
    if (is_grouped_gemm && gpu_config.has_grouped_gemm_backend_config()) {
      const auto& ragged_dims = gpu_config.grouped_gemm_backend_config()
                                    .ragged_dot_dimension_numbers();
      num_col_dims -= ragged_dims.rhs_group_dimensions_size();

      // hipBLASLt grouped GEMM does not correctly handle vector bias with batch
      // dimensions Prevent fusion if the output has batch dimensions
      if (dot_dims.lhs_batch_dimensions_size() > 0 ||
          dot_dims.rhs_batch_dimensions_size() > 0) {
        return false;
      }
    }

    if ((gemm->user_count() != 1) ||
        (config.epilogue() != GemmBackendConfig::DEFAULT)) {
      return false;
    }

    // By the time the GEMM is rewritten into the custom call, it's always
    // canonicalized, e.g. has at most one non-contracting dimension on each
    // operand.
    if (num_col_dims > 1 || bias->shape().dimensions().size() != num_col_dims) {
      return false;
    }

    // We require the bias vector to have been broadcast in the most major
    // dimensions; i.e. its most minor physical dimensions align with most minor
    // physical dimensions of the gemm output.
    const Shape& out_shape =
        bitcast ? bitcast->shape() : (slice ? slice->shape() : gemm->shape());
    if (num_col_dims == 1 &&
        (broadcast->dimensions().size() != 1 ||
         broadcast->dimensions(0) != out_shape.layout().minor_to_major(0) ||
         bias->shape().dimensions(0) !=
             out_shape.dimensions(out_shape.layout().minor_to_major(0)))) {
      return false;
    }

    std::vector<HloInstruction*> operands(gemm->operands().begin(),
                                          gemm->operands().end());
    // When (non-trivial) matrix and vector bias co-exist for FP8 matmul, just
    // fuse matrix bias.
    if (gemm->custom_call_target() == kCublasLtMatmulF8CallTarget &&
        config.beta() != 0.0) {
      return true;
    }

    if (gemm->custom_call_target() == kCublasLtMatmulF8CallTarget &&
        bias->shape().element_type() == F32) {
      if (convert == nullptr) {
        return false;
      }

      HloInstruction* bias_f16_or_bf16 = convert->mutable_operand(0);
      auto compatible_bias_type = [](const PrimitiveType bias_type,
                                     const PrimitiveType output_type) {
        if (bias_type == BF16) {
          return output_type == F8E4M3FN || output_type == F8E5M2 ||
                 output_type == F32 || output_type == BF16;
        }
        if (bias_type == F16) {
          return output_type == F16 || output_type == F8E4M3FN ||
                 output_type == F8E5M2;
        }
        return false;
      };

      // cuBLAS LT does not support FP32 biases on matmuls with FP8 inputs,
      // even if the matmul output is FP32. We do not unconditionally convert
      // the bias to a supported precision (F16 or BF16) because this lowers
      // precision. Instead, we only fuse the bias if the bias itself is a
      // convert from F16 or BF16, fusing the input of the convert instruction
      // to the matmul.
      if (compatible_bias_type(bias_f16_or_bf16->shape().element_type(),
                               gemm->shape().element_type())) {
        bias = bias_f16_or_bf16;
      } else {
        VLOG(1) << "Epilogue fusion of FP32 vector bias into FP8 GEMM is "
                   "currently not supported. See the cublasLT support matrix.";
        return false;
      }
    }

    // In the case of high rank input for FP8, it is necessary to consider
    // potential padding for the bias.
    if (gemm->custom_call_target() == kCublasLtMatmulF8CallTarget && bitcast) {
      bias = PadOperandToMultipleOf16(
          config.dot_dimension_numbers().rhs_batch_dimensions(), bias);
    }
    // Replace add(gemm, broadcast) with fused new_gemm.
    operands.push_back(bias);
    config.set_epilogue(GemmBackendConfig::BIAS);
    HloComputation* computation = gemm->parent();
    HloInstruction* result = computation->AddInstruction(
        gemm->CloneWithNewOperands(gemm->shape(), operands));

    ABSL_RETURN_IF_ERROR(result->set_backend_config(gpu_config));
    ABSL_RETURN_IF_ERROR(SetName(gemm->GetModule(), result));
    if (slice) {
      result = computation->AddInstruction(
          slice->CloneWithNewOperands(slice->shape(), {result}));
    }

    if (bitcast) {
      result = computation->AddInstruction(
          bitcast->CloneWithNewOperands(bitcast->shape(), {result}));
    }
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, result));
    return true;
  }

  absl::Status FuseReluActivation(HloInstruction* instr,
                                  HloInstruction* broadcast,
                                  HloInstruction* gemm,
                                  HloInstruction* slice_or_bitcast = nullptr) {
    TF_RET_CHECK(ShapeUtil::Compatible(
        broadcast->shape(),
        (slice_or_bitcast ? slice_or_bitcast->shape() : gemm->shape())));

    if (!SupportsEpilogueFusion(gemm->shape().element_type())) {
      return absl::OkStatus();
    }

    if (gemm->user_count() != 1) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(auto gpu_config, gemm->backend_config<GpuBackendConfig>());
    GemmBackendConfig& config = GetMutableGemmBackendConfig(gpu_config);
    // The activation follows the D scale, but hipBLASLt applies it before.
    if (config.has_d_scale()) {
      return absl::OkStatus();
    }
    if (config.epilogue() == GemmBackendConfig::DEFAULT) {
      config.set_epilogue(GemmBackendConfig::RELU);
    } else if (config.epilogue() == GemmBackendConfig::BIAS) {
      config.set_epilogue(GemmBackendConfig::BIAS_RELU);
    } else {
      return absl::OkStatus();
    }

    HloComputation* computation = gemm->parent();
    HloInstruction* result = computation->AddInstruction(gemm->Clone());
    ABSL_RETURN_IF_ERROR(result->set_backend_config(gpu_config));
    ABSL_RETURN_IF_ERROR(SetName(gemm->GetModule(), result));

    if (slice_or_bitcast) {
      result =
          computation->AddInstruction(slice_or_bitcast->CloneWithNewOperands(
              slice_or_bitcast->shape(), {result}));
    }

    return ReplaceInstruction(instr, result);
  }

  absl::Status FuseGeluActivation(HloInstruction* multiply,
                                  HloInstruction* gemm,
                                  HloInstruction* slice_or_bitcast = nullptr) {
    if (!SupportsEpilogueFusion(gemm->shape().element_type())) {
      return absl::OkStatus();
    }
    // For CUDA versions less than 12.3.2, cuBLAS LT returns
    // CUBLAS_STATUS_NOT_SUPPORTED in some cases when fusing gelu into an FP8
    // matmul. We cannot check the patch version, so disable this fusion with
    // CUDA versions less than 12.4.
    if (gpu_version_.IsCuda() &&
        toolkit_version_ < stream_executor::SemanticVersion{12, 4, 0} &&
        IsCublasLtMatmulF8(*gemm)) {
      return absl::OkStatus();
    }

    // There are four users of the gemm output within the GELU calculation. We
    // need to check if there are users of the gemm output which do not belong
    // to the GELU calculation. Those need the original dot output (available as
    // auxiliary output with GELU_AUX). If we have a slice or bitcast of the
    // dot, this makes the check more complicated: one of the users of the dot
    // would be the slice or bitcast, and the slice or bitcast would have 4
    // users. If the dot or the slice or bitcast has more users than that, we
    // need the auxiliary output.
    bool has_aux = slice_or_bitcast ? (slice_or_bitcast->user_count() > 4 ||
                                       gemm->user_count() > 1)
                                    : gemm->user_count() > 4;

    // For grouped GEMM (Hipblaslt), aux output is not supported yet.
    // Do not fuse activation if aux output is required.
    if (has_aux && IsCublasLtGroupedMatmul(*gemm) && gpu_version_.IsRocm()) {
      return absl::OkStatus();
    }

    // TODO(intel-tf): will be removed when oneDNN supports aux output for GELU.
    // SYCL (OneAPI) backend: Do not fuse activation if aux output is required.
    if (has_aux && gpu_version_.IsOneAPI()) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(auto gpu_config, gemm->backend_config<GpuBackendConfig>());
    GemmBackendConfig& config = GetMutableGemmBackendConfig(gpu_config);

    if (config.epilogue() == GemmBackendConfig::DEFAULT) {
      config.set_epilogue(has_aux ? GemmBackendConfig::GELU_AUX
                                  : GemmBackendConfig::GELU);
    } else if (config.epilogue() == GemmBackendConfig::BIAS) {
      config.set_epilogue(has_aux ? GemmBackendConfig::BIAS_GELU_AUX
                                  : GemmBackendConfig::BIAS_GELU);
    } else {
      return absl::OkStatus();
    }

    std::unique_ptr<HloInstruction> output = gemm->CloneWithNewShape(
        has_aux ? ShapeUtil::MakeTupleShape({gemm->shape(), gemm->shape()})
                : gemm->shape());
    ABSL_RETURN_IF_ERROR(output->set_backend_config(gpu_config));
    ABSL_RETURN_IF_ERROR(SetName(multiply->GetModule(), output.get()));

    if (has_aux) {
      HloInstruction* tuple_output = gemm->AddInstruction(std::move(output));
      std::unique_ptr<HloInstruction> gelu_output =
          HloInstruction::CreateGetTupleElement(tuple_output, 0);
      HloInstruction* new_dot_output = gemm->AddInstruction(
          HloInstruction::CreateGetTupleElement(tuple_output, 1));
      if (slice_or_bitcast) {
        gelu_output = slice_or_bitcast->CloneWithNewOperands(
            slice_or_bitcast->shape(),
            {gemm->AddInstruction(std::move(gelu_output))});
        if (slice_or_bitcast->user_count() > 4) {
          std::unique_ptr<HloInstruction> new_dot_slice =
              slice_or_bitcast->CloneWithNewOperands(slice_or_bitcast->shape(),
                                                     {new_dot_output});
          ABSL_RETURN_IF_ERROR(ReplaceWithNewInstruction(slice_or_bitcast,
                                                    std::move(new_dot_slice)));
        }
      }
      if (!gemm->IsDead()) {
        // `gemm` may already be dead if we replaced `slice_or_bitcast` with the
        // new dot slice (as we would also delete unused operands).
        ABSL_RETURN_IF_ERROR(ReplaceInstruction(gemm, new_dot_output));
      }
      output = std::move(gelu_output);
    } else if (slice_or_bitcast) {
      output = slice_or_bitcast->CloneWithNewOperands(
          slice_or_bitcast->shape(), {gemm->AddInstruction(std::move(output))});
    }

    return ReplaceWithNewInstruction(multiply, std::move(output));
  }

  absl::Status FuseSwishActivation(HloInstruction* multiply,
                                   HloInstruction* gemm,
                                   HloInstruction* slice_or_bitcast = nullptr) {
    if (!SupportsEpilogueFusion(gemm->shape().element_type())) {
      return absl::OkStatus();
    }
    // For CUDA versions less than 12.3.2, cuBLAS LT returns
    // CUBLAS_STATUS_NOT_SUPPORTED in some cases when fusing gelu into an FP8
    // matmul. We cannot check the patch version, so disable this fusion with
    // CUDA versions less than 12.4.
    if (gpu_version_.IsCuda() &&
        toolkit_version_ < stream_executor::SemanticVersion{12, 4, 0} &&
        IsCublasLtMatmulF8(*gemm)) {
      return absl::OkStatus();
    }

    // There are 2 final users of the gemm output within the Swish calculation.
    bool has_aux = CountFinalUsers(gemm) > 2;
    if (has_aux) {
      // SILU_AUX epilogue is not supported yet.
      // https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/reference/datatypes.html
      return absl::OkStatus();
    }

    // For grouped GEMM (Hipblaslt), aux output is not supported yet.
    // Do not fuse activation if aux output is required.
    if (has_aux && IsCublasLtGroupedMatmul(*gemm) && gpu_version_.IsRocm()) {
      return absl::OkStatus();
    }

    // TODO(intel-tf): will be removed when oneDNN supports aux output for
    // Swish. SYCL (OneAPI) backend: Do not fuse activation if aux output is
    // required.
    if (has_aux && gpu_version_.IsOneAPI()) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(auto gpu_config, gemm->backend_config<GpuBackendConfig>());
    GemmBackendConfig& config = GetMutableGemmBackendConfig(gpu_config);
    // The activation follows the D scale, but hipBLASLt applies it before.
    if (config.has_d_scale()) {
      return absl::OkStatus();
    }

    if (config.epilogue() == GemmBackendConfig::DEFAULT) {
      config.set_epilogue(GemmBackendConfig::SILU);
    } else if (config.epilogue() == GemmBackendConfig::BIAS) {
      config.set_epilogue(GemmBackendConfig::BIAS_SILU);
    } else {
      return absl::OkStatus();
    }

    std::unique_ptr<HloInstruction> output =
        gemm->CloneWithNewShape(gemm->shape());
    ABSL_RETURN_IF_ERROR(output->set_backend_config(gpu_config));
    ABSL_RETURN_IF_ERROR(SetName(multiply->GetModule(), output.get()));

    if (slice_or_bitcast) {
      output = slice_or_bitcast->CloneWithNewOperands(
          slice_or_bitcast->shape(),
          {gemm->parent()->AddInstruction(std::move(output))});
    }

    return ReplaceWithNewInstruction(multiply, std::move(output));
  }

 private:
  se::GpuComputeCapability gpu_version_;
  stream_executor::SemanticVersion toolkit_version_;
  GemmRewriterOptions options_;
  se::dnn::VersionInfo cudnn_version_;
  const std::function<Decision(const HloInstruction*)>&
      is_supported_by_cudnn_fusion_;

  // Choose cublas or cublasLt for the target of the custom call that instr will
  // be rewritten into.
  absl::StatusOr<absl::string_view> GetNonFp8GemmCustomCallTarget(
      const HloInstruction& instr,
      const GemmBackendConfig& gemm_backend_config) const {
    // TODO(intel-tf): For SYCL, we currently route all GEMMs to cublasLt.
    // We should check the capabilities and route accordingly.
    if (gpu_version_.IsOneAPI()) {
      return absl::string_view(kCublasLtMatmulCallTarget);
    }

    // All internal conditions are met, check if we meet the requirements of
    // cublasLt.
    ABSL_ASSIGN_OR_RETURN(bool gemm_is_supported_by_cublas_lt,
                     GemmIsSupportedByCublasLt(instr, gemm_backend_config));
    if (gemm_is_supported_by_cublas_lt) {
      return absl::string_view(kCublasLtMatmulCallTarget);
    }

    return absl::InternalError(
        "GEMM is not supported by cublasLt and legacy cublas fallback is "
        "removed.");
  }

  absl::StatusOr<bool> TypesAreSupportedByLegacyCublas(
      const HloInstruction& instr, const GemmBackendConfig& gemm_backend_config,
      const HloInstruction* bias = nullptr) const {
    // Figure out the Atype/Btype.
    const PrimitiveType a_dtype = instr.operand(0)->shape().element_type();
    const PrimitiveType b_dtype = instr.operand(1)->shape().element_type();
    const PrimitiveType output_type =
        bias ? bias->shape().element_type() : instr.shape().element_type();
    const std::array<PrimitiveType, 12> supported_type = {
        PrimitiveType::S8,  PrimitiveType::F16, PrimitiveType::BF16,
        PrimitiveType::F32, PrimitiveType::S32, PrimitiveType::F64,
        PrimitiveType::C64, PrimitiveType::C128};
    // legacy cublas has a defined set of combinations of types that it
    // supports. Figure out the computeType and scaleType.
    if (!absl::c_linear_search(supported_type, output_type)) {
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(const se::blas::DataType output_dtype,
                     se::gpu::AsBlasDataType(output_type));
    ABSL_ASSIGN_OR_RETURN(
        const se::blas::ComputationType compute_type,
        se::gpu::GetBlasComputationType(
            instr.precision_config().algorithm(), a_dtype, output_type,
            stream_executor::blas::kDefaultComputePrecision, gpu_version_));
    se::blas::DataType scale_type =
        se::gpu::GetScaleType(output_dtype, compute_type);

    using se::blas::ComputationType;
    using se::blas::DataType;
    // This matrix of supported types is taken directly from cublas
    // documentation.
    // https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex
    const std::array<
        std::tuple<ComputationType, DataType /*scale_type*/,
                   PrimitiveType /*a_dtype*/, PrimitiveType /*b_dtype*/,
                   DataType /*output_dtype*/>,
        32>
        supported_type_combinations = {{
            {ComputationType::kF16, DataType::kHalf, PrimitiveType::F16,
             PrimitiveType::F16, DataType::kHalf},

            {ComputationType::kI32, DataType::kInt32, PrimitiveType::S8,
             PrimitiveType::S8, DataType::kInt32},

            {ComputationType::kF32, DataType::kFloat, PrimitiveType::BF16,
             PrimitiveType::BF16, DataType::kBF16},
            {ComputationType::kF32, DataType::kFloat, PrimitiveType::F16,
             PrimitiveType::F16, DataType::kHalf},
            {ComputationType::kF32, DataType::kFloat, PrimitiveType::S8,
             PrimitiveType::S8, DataType::kFloat},
            {ComputationType::kF32, DataType::kFloat, PrimitiveType::BF16,
             PrimitiveType::BF16, DataType::kFloat},
            {ComputationType::kF32, DataType::kFloat, PrimitiveType::F16,
             PrimitiveType::F16, DataType::kFloat},
            {ComputationType::kF32, DataType::kFloat, PrimitiveType::F32,
             PrimitiveType::F32, DataType::kFloat},

            // There would be an entry here for A/BType complex int8, but we do
            // not support that type.
            {ComputationType::kF32, DataType::kComplexFloat, PrimitiveType::C64,
             PrimitiveType::C64, DataType::kComplexFloat},

            {ComputationType::kF16AsF32, DataType::kFloat, PrimitiveType::F32,
             PrimitiveType::F32, DataType::kFloat},
            {ComputationType::kF16AsF32, DataType::kComplexFloat,
             PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},

            {ComputationType::kBF16AsF32, DataType::kFloat, PrimitiveType::F32,
             PrimitiveType::F32, DataType::kFloat},
            {ComputationType::kBF16AsF32, DataType::kComplexFloat,
             PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},

            {ComputationType::kTF32AsF32, DataType::kFloat, PrimitiveType::F32,
             PrimitiveType::F32, DataType::kFloat},
            {ComputationType::kTF32AsF32, DataType::kComplexFloat,
             PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},

            {ComputationType::kF64, DataType::kDouble, PrimitiveType::F64,
             PrimitiveType::F64, DataType::kDouble},
            {ComputationType::kF64, DataType::kComplexDouble,
             PrimitiveType::C128, PrimitiveType::C128,
             DataType::kComplexDouble},
        }};

    return absl::c_linear_search(
        supported_type_combinations,
        std::make_tuple(compute_type, scale_type, a_dtype, b_dtype,
                        output_dtype));
  }

  absl::StatusOr<bool> TypesAreSupportedByCublasLt(
      const HloInstruction& instr, const GemmBackendConfig& backend_config,
      const HloInstruction* bias = nullptr) const {
    // Figure out the Atype/Btype.
    const PrimitiveType a_dtype = instr.operand(0)->shape().element_type();
    const PrimitiveType b_dtype = instr.operand(1)->shape().element_type();
    const PrimitiveType output_type =
        bias ? bias->shape().element_type() : instr.shape().element_type();

    // S8 GEMM is not supported on CUDA devices with compute capability less
    // than 6.1. E.g. Tesla P100.
    if (auto* cuda_cc = gpu_version_.cuda_compute_capability();
        cuda_cc &&
        (a_dtype == PrimitiveType::S8 || b_dtype == PrimitiveType::S8) &&
        !cuda_cc->IsAtLeast(6, 1)) {
      return false;
    }

    const std::array<PrimitiveType, 12> supported_type = {
        PrimitiveType::F8E5M2FNUZ, PrimitiveType::F8E4M3FNUZ,
        PrimitiveType::F8E5M2,     PrimitiveType::F8E4M3FN,
        PrimitiveType::S8,         PrimitiveType::F16,
        PrimitiveType::BF16,       PrimitiveType::F32,
        PrimitiveType::S32,        PrimitiveType::F64,
        PrimitiveType::C64,        PrimitiveType::C128};
    if (!absl::c_linear_search(supported_type, output_type)) {
      return false;
    }
    // cublasLt has a defined set of combinations of types that it supports.
    // Figure out the computeType and scaleType.
    ABSL_ASSIGN_OR_RETURN(const se::blas::DataType output_dtype,
                     se::gpu::AsBlasDataType(output_type));
    const int max_precision = *absl::c_max_element(
        backend_config.precision_config().operand_precision());
    const PrecisionConfig::Algorithm algorithm =
        backend_config.precision_config().algorithm();
    if (!algorithm_util::IsSupportedByCublasOrCublasLt(algorithm,
                                                       gpu_version_)) {
      return false;
    }

    ABSL_ASSIGN_OR_RETURN(const se::blas::ComputationType compute_type,
                     se::gpu::GetBlasComputationType(
                         algorithm, a_dtype, instr.shape().element_type(),
                         max_precision, gpu_version_));
    se::blas::DataType scale_type =
        se::gpu::GetScaleType(output_dtype, compute_type);

    using se::blas::ComputationType;
    using se::blas::DataType;
    using TypeCombinations = std::initializer_list<std::tuple<
        ComputationType, DataType /*scale_type*/, PrimitiveType /*a_dtype*/,
        PrimitiveType /*b_dtype*/, DataType /*output_dtype*/>>;
    // This matrix of supported types is taken directly from cublasLt
    // documentation.
    // https://docs.nvidia.com/cuda/cublas/index.html#cublasLtMatmul
    const TypeCombinations supported_cublas_type_combinations = {
        // FP8 types:
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kF8E5M2},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kF8E5M2},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kFloat},
        // There would be an entry here for A/BType complex int8, but we do
        // not support that type.
        {ComputationType::kF32, DataType::kComplexFloat, PrimitiveType::C64,
         PrimitiveType::C64, DataType::kComplexFloat},

        {ComputationType::kF16AsF32, DataType::kFloat, PrimitiveType::F32,
         PrimitiveType::F32, DataType::kFloat},
        {ComputationType::kF16AsF32, DataType::kComplexFloat,
         PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},
        // The next 4 may be supported by hipblaslt, but they are not
        // covered by any unit tests
        {ComputationType::kBF16AsF32, DataType::kFloat, PrimitiveType::F32,
         PrimitiveType::F32, DataType::kFloat},
        {ComputationType::kBF16AsF32, DataType::kComplexFloat,
         PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},

        {ComputationType::kTF32AsF32, DataType::kFloat, PrimitiveType::F32,
         PrimitiveType::F32, DataType::kFloat},
        {ComputationType::kTF32AsF32, DataType::kComplexFloat,
         PrimitiveType::C64, PrimitiveType::C64, DataType::kComplexFloat},

        {ComputationType::kF64, DataType::kDouble, PrimitiveType::F64,
         PrimitiveType::F64, DataType::kDouble},
        {ComputationType::kF64, DataType::kComplexDouble, PrimitiveType::C128,
         PrimitiveType::C128, DataType::kComplexDouble},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::S8,
         PrimitiveType::S8, DataType::kFloat},
    };
    if (gpu_version_.IsCuda() &&
        absl::c_linear_search(supported_cublas_type_combinations,
                              std::tuple{compute_type, scale_type, a_dtype,
                                         b_dtype, output_dtype})) {
      return true;
    }
    const TypeCombinations supported_hipblas_type_combinations = {
        // OCP FP8 types:
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E4M3FN, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kF8E5M2},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FN,
         PrimitiveType::F8E5M2, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kF8E4M3FN},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kF8E5M2},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2,
         PrimitiveType::F8E4M3FN, DataType::kFloat},

        // NANOO FP8 types:
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kF8E4M3FNUZ},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E5M2FNUZ, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E5M2FNUZ, DataType::kF8E4M3FNUZ},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E5M2FNUZ, DataType::kF8E5M2FNUZ},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E5M2FNUZ, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E4M3FNUZ,
         PrimitiveType::F8E5M2FNUZ, DataType::kFloat},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kF8E4M3FNUZ},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kF8E5M2FNUZ},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F8E5M2FNUZ,
         PrimitiveType::F8E4M3FNUZ, DataType::kFloat},

        {ComputationType::kF64, DataType::kDouble, PrimitiveType::F64,
         PrimitiveType::F64, DataType::kDouble},

        // Complex types: hipBLASLt has no complex GEMM kernels, so the ROCm
        // BlasLt wrapper redirects C64/C128 matmuls to rocBLAS at runtime.
        {ComputationType::kF32, DataType::kComplexFloat, PrimitiveType::C64,
         PrimitiveType::C64, DataType::kComplexFloat},
        {ComputationType::kF64, DataType::kComplexDouble, PrimitiveType::C128,
         PrimitiveType::C128, DataType::kComplexDouble},

        // TF32
        {ComputationType::kTF32AsF32, DataType::kFloat, PrimitiveType::F32,
         PrimitiveType::F32, DataType::kFloat},
    };
    if (gpu_version_.IsRocm() &&
        absl::c_linear_search(supported_hipblas_type_combinations,
                              std::tuple{compute_type, scale_type, a_dtype,
                                         b_dtype, output_dtype})) {
      return true;
    }
    const TypeCombinations core_type_combinations = {
        // Other data types:
        {ComputationType::kF16, DataType::kHalf, PrimitiveType::F16,
         PrimitiveType::F16, DataType::kHalf},

        {ComputationType::kI32, DataType::kInt32, PrimitiveType::S8,
         PrimitiveType::S8, DataType::kInt32},
        {ComputationType::kI32, DataType::kFloat, PrimitiveType::S8,
         PrimitiveType::S8, DataType::kInt8},

        {ComputationType::kF32, DataType::kFloat, PrimitiveType::BF16,
         PrimitiveType::BF16, DataType::kBF16},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F16,
         PrimitiveType::F16, DataType::kHalf},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F32,
         PrimitiveType::F32, DataType::kFloat},
    };

    const TypeCombinations extended_type_combinations = {
        // hipBLASLt may lack MI200 kernels for these before ROCm 10 (HIP 7.15).
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::BF16,
         PrimitiveType::BF16, DataType::kFloat},
        {ComputationType::kF32, DataType::kFloat, PrimitiveType::F16,
         PrimitiveType::F16, DataType::kFloat}};

    const bool is_rocm = gpu_version_.IsRocm();
    const bool is_mi200 =
        is_rocm && gpu_version_.rocm_compute_capability()->gfx9_mi200();

    // core type combinations
    if (absl::c_linear_search(core_type_combinations,
                              std::make_tuple(compute_type, scale_type, a_dtype,
                                              b_dtype, output_dtype))) {
      return true;
    }

    // extended type combinations
    if (is_mi200 &&
        toolkit_version_ < stream_executor::SemanticVersion{7, 15, 0}) {
      return false;
    }
    return absl::c_linear_search(
        extended_type_combinations,
        std::make_tuple(compute_type, scale_type, a_dtype, b_dtype,
                        output_dtype));
  }

  absl::StatusOr<bool> GemmIsSupportedByCublasLt(
      const HloInstruction& instr,
      const GemmBackendConfig& gemm_backend_config) const {
    const Shape& output_shape = instr.shape();

    ABSL_ASSIGN_OR_RETURN(bool types_are_supported_by_cublas_lt,
                     TypesAreSupportedByCublasLt(instr, gemm_backend_config));
    if (!types_are_supported_by_cublas_lt) {
      return false;
    }

    if (auto isrocm = gpu_version_.rocm_compute_capability(); isrocm) {
      if (!isrocm->has_hipblaslt()) {
        return false;
      }
    }

    // 2. cublasLt does not support rhs col dimension size > 4194240 for
    // C64.
    constexpr int kMaxDimensionSize{4194240};
    if (output_shape.element_type() != C64) {
      // Does not match type in unsupported case.
      return true;
    }

    if (auto* ptr = gpu_version_.cuda_compute_capability()) {
      if (ptr->IsAtLeastAmpere()) {
        // cuBlasLt has an implementation for complex data with compute type
        // 32F_FAST_32TF that uses tensor cores and that is free from the
        // restriction. This implementation only works on Ampere
        // architecture though (where TF32 was introduced).
        return true;
      }
    }

    ABSL_ASSIGN_OR_RETURN(
        GemmConfig gemm_config,
        GemmConfig::For(&instr, gemm_backend_config, gpu_version_));

    // Check that the size of the non-contracting dimension is not too large.
    return gemm_config.rhs_layout.num_cols <= kMaxDimensionSize;
  }

  // Converts both operands of `instr` to `type`.
  absl::Status ConvertOperandsTo(HloInstruction* instr, PrimitiveType type) {
    for (int i = 0; i < 2; ++i) {
      Shape shape = instr->operand(i)->shape();
      shape.set_element_type(type);
      HloInstruction* convert = instr->AddInstruction(
          HloInstruction::CreateConvert(shape, instr->mutable_operand(i)));
      ABSL_RETURN_IF_ERROR(instr->ReplaceOperandWith(i, convert));
    }
    return absl::OkStatus();
  }

  // Converts the operands of a BF16 x BF16 -> F32 or F16 x F16 -> F32 dot to
  // F32 if cublasLt does not support these types, which can be the case for
  // hipBLASLt on MI200 before ROCm 10.0. The conversion is exact and the dot
  // accumulates in F32 either way, so the result does not change.
  absl::Status WidenHalfOperandsIfUnsupportedByCublasLt(
      HloInstruction* instr, const GemmBackendConfig& gemm_backend_config) {
    const PrimitiveType operand_type =
        instr->operand(0)->shape().element_type();
    if (instr->shape().element_type() != F32 ||
        (operand_type != BF16 && operand_type != F16) ||
        instr->operand(1)->shape().element_type() != operand_type) {
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(bool types_are_supported,
                     TypesAreSupportedByCublasLt(*instr, gemm_backend_config));
    if (types_are_supported) {
      return absl::OkStatus();
    }
    return ConvertOperandsTo(instr, F32);
  }

  // Turns an F8 dot into an F16 dot, converting operands to F16 (or BF16) and
  // converting the output back to F8.
  absl::StatusOr<HloInstruction*> TurnF8DotIntoF16Dot(HloInstruction* instr) {
    DCHECK(IsF8Type(instr->operand(0)));
    DCHECK(IsF8Type(instr->operand(1)));

    // If the output type is BF16, the input types have to be BF16 as well.
    PrimitiveType conv_type =
        instr->shape().element_type() == BF16 ? BF16 : F16;

    // Convert operands to F16 (or BF16).
    for (int i = 0; i < 2; ++i) {
      Shape operand_f16_shape = instr->operand(i)->shape();
      operand_f16_shape.set_element_type(conv_type);
      HloInstruction* convert =
          instr->AddInstruction(HloInstruction::CreateConvert(
              operand_f16_shape, instr->mutable_operand(i)));
      ABSL_RETURN_IF_ERROR(instr->ReplaceOperandWith(i, convert));
    }
    MarkAsChanged();

    // If output is F8, change output to F16 and then convert it back to F8
    if (IsF8Type(instr)) {
      Shape output_f16_shape = instr->shape();
      output_f16_shape.set_element_type(F16);
      HloInstruction* f16_dot =
          instr->AddInstruction(instr->CloneWithNewShape(output_f16_shape));
      HloInstruction* convert_to_f8 = instr->AddInstruction(
          HloInstruction::CreateConvert(instr->shape(), f16_dot));
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, convert_to_f8));
      return f16_dot;
    }
    return instr;
  }
};

// Rewriter that adds a workspace to legacy cuBLAS custom calls. We run it
// separately after gemm rewriter, so that we can do pattern matching without
// having to match output tuples.
class GemmWorkspaceRewriteVisitor : public DfsHloRewriteVisitor {
 public:
  explicit GemmWorkspaceRewriteVisitor(
      const se::GpuComputeCapability& gpu_version)
      : gpu_version_(gpu_version) {}

  absl::Status HandleCustomCall(HloInstruction* instr) override {
    bool has_aux_output = false;
    if (instr->custom_call_target() == kCublasLtMatmulCallTarget ||
        instr->custom_call_target() == kCublasLtMatmulF8CallTarget) {
      ABSL_ASSIGN_OR_RETURN(const auto gpu_config,
                       instr->backend_config<xla::gpu::GpuBackendConfig>());
      const xla::gpu::GemmBackendConfig& config =
          gpu_config.gemm_backend_config();
      xla::gpu::GemmBackendConfig_Epilogue epilogue = config.epilogue();
      ABSL_ASSIGN_OR_RETURN(
          has_aux_output,
          xla::gpu::gpublas_lt::EpilogueHasAuxiliaryOutput(epilogue));

      if (!((instr->shape().IsTuple() &&
             instr->shape().tuple_shapes().size() ==
                 has_aux_output + config.damax_output() + 1) ||
            instr->shape().IsArray())) {
        return absl::OkStatus();
      }
    } else if (instr->custom_call_target() ==
               kCublasLtGroupedMatmulCallTarget) {
      if (!instr->shape().IsArray()) {
        return absl::OkStatus();
      }
    } else if (instr->custom_call_target() != kGemmCallTarget ||
               !instr->shape().IsArray()) {
      return absl::OkStatus();
    }

    // Pass a user-managed workspace to legacy cuBLAS operations, as
    // otherwise cuBLAS will use its own internal pool which will be competing
    // with XLA allocator for device memory.
    int64_t workspace = GemmConfig::kDefaultWorkspace;
    auto* cuda_cc = gpu_version_.cuda_compute_capability();
    if (cuda_cc != nullptr && cuda_cc->IsAtLeastHopper()) {
      workspace = GemmConfig::kHopperWorkspace;
    }
    auto* rocm_cc = gpu_version_.rocm_compute_capability();
    if (rocm_cc != nullptr) {
      if (rocm_cc->gfx_version() == "gfx942") {
        workspace = GemmConfig::kGFX942Workspace;
      } else if (rocm_cc->gfx_version() == "gfx950") {
        workspace = GemmConfig::kGFX950Workspace;
      }
    }

    // We do not know the workspace size required by cuBLAS, but we can guess
    // that in a worst case cuBLAS will transpose all operands into tiled
    // layout optimal for the tensor cores. It doesn't make sense to allocate a
    // larger workspace.
    //
    // TODO(ezhulenev): This is not based on any measurement, just a common
    // sense, we should tweak it to find the minimal workspace size.
    if (instr->custom_call_target() == kGemmCallTarget) {
      int64_t operands_byte_size = 0;
      for (auto& operand : instr->operands()) {
        operands_byte_size += ShapeUtil::ByteSizeOf(operand->shape());
      }
      workspace = std::min(workspace, operands_byte_size);
    }

    // For grouped matmul, add workspace for user args updates
    if (instr->custom_call_target() == kCublasLtGroupedMatmulCallTarget) {
      size_t num_groups = instr->operand(2)->shape().dimensions().back();
      workspace = GroupedGemmConfig::kUserArgsSizeBytes * num_groups;
    }

    // Append workspace buffer to instruction outputs.
    std::vector<Shape> output_shapes = instr->shape().IsArray()
                                           ? std::vector<Shape>{instr->shape()}
                                           : instr->shape().tuple_shapes();
    output_shapes.emplace_back(ShapeUtil::MakeShape(S8, {workspace}));
    Shape output_shape = ShapeUtil::MakeTupleShape(output_shapes);

    // Clone custom call with a new shape.
    HloInstruction* new_call = instr->AddInstruction(
        instr->CloneWithNewOperands(output_shape, instr->operands()));

    // Update operand aliasing if it was a fused gemm with aliased output.
    auto* custom_call = xla::Cast<HloCustomCallInstruction>(new_call);
    if (!custom_call->output_operand_aliasing().empty()) {
      // Get the original aliasing and update the tuple index to 0
      // (since we're wrapping in a tuple with workspace)
      auto original_aliasing = instr->output_operand_aliasing();
      std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>>
          new_aliasing;
      new_aliasing.reserve(original_aliasing.size());
      for (const auto& alias : original_aliasing) {
        new_aliasing.push_back({ShapeIndex{0}, alias.second});
      }
      custom_call->set_output_to_operand_aliasing(new_aliasing);
    }

    if (instr->shape().IsTuple()) {
      for (auto user : instr->users()) {
        HloGetTupleElementInstruction* user_get_tuple =
            DynCast<HloGetTupleElementInstruction>(user);
        TF_RET_CHECK(user_get_tuple);
        HloInstruction* get_output =
            instr->AddInstruction(HloInstruction::CreateGetTupleElement(
                new_call, user_get_tuple->tuple_index()));
        ABSL_RETURN_IF_ERROR(ReplaceInstruction(user_get_tuple, get_output));
      }
      return absl::OkStatus();
    }
    HloInstruction* get_output = instr->AddInstruction(
        HloInstruction::CreateGetTupleElement(new_call, 0));
    return ReplaceInstruction(instr, get_output);
  }

 private:
  se::GpuComputeCapability gpu_version_;
};

absl::StatusOr<bool> RunOnComputation(
    HloComputation* computation, se::GpuComputeCapability gpu_version,
    se::SemanticVersion toolkit_version, GemmRewriterOptions options,
    se::dnn::VersionInfo cudnn_version,
    const std::function<Decision(const HloInstruction*)>&
        is_supported_by_cudnn_fusion) {
  GemmRewriterVisitor visitor(gpu_version, toolkit_version, options,
                              cudnn_version, is_supported_by_cudnn_fusion);
  ABSL_RETURN_IF_ERROR(computation->Accept(&visitor));
  GemmWorkspaceRewriteVisitor workspace_visitor(gpu_version);
  ABSL_RETURN_IF_ERROR(computation->Accept(&workspace_visitor));
  return visitor.changed() || workspace_visitor.changed();
}

}  // anonymous namespace

GemmRewriter::GemmRewriter(
    se::GpuComputeCapability gpu_version, se::SemanticVersion toolkit_version,
    GemmRewriterOptions options, se::dnn::VersionInfo cudnn_version,
    std::function<Decision(const HloInstruction*)> is_supported_by_cudnn_fusion)
    : gpu_version_(gpu_version),
      toolkit_version_(toolkit_version),
      options_(options),
      cudnn_version_(cudnn_version),
      is_supported_by_cudnn_fusion_(std::move(is_supported_by_cudnn_fusion)) {}

absl::StatusOr<bool> GemmRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       GetFusibleComputations(*module, execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(
        bool result,
        RunOnComputation(computation, gpu_version_, toolkit_version_, options_,
                         cudnn_version_, is_supported_by_cudnn_fusion_));
    changed |= result;
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
