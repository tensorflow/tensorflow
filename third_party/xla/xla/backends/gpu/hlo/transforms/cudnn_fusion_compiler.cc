/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_compiler.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend/graph_interface.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend/graph_properties.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend_utils.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend_version.h"
#include "third_party/gpus/cudnn/cudnn_version.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_gemm_dimensions.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/backends/gpu/hlo/utils/determinism.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/dump.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_dnn.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"

namespace xla {
namespace gpu {

namespace {

namespace fe = cudnn_frontend;
namespace graph = fe::graph;

bool IsAmaxRoot(const HloInstruction& root) {
  return root.IsRoot() && root.opcode() == HloOpcode::kTuple &&
         root.operand(1)->opcode() == HloOpcode::kReduce;
}

inline std::optional<fe::PointwiseMode_t> GetElementwiseMode(
    const HloInstruction& instruction, bool is_conv) {
  const HloOpcode opcode = instruction.opcode();
  using m = fe::PointwiseMode_t;
  switch (opcode) {
    case HloOpcode::kAbs:
      return m::ABS;
    case HloOpcode::kAdd:
      return m::ADD;
    case HloOpcode::kCeil:
      return m::CEIL;
    case HloOpcode::kCompare:
      switch (instruction.comparison_direction()) {
        case Comparison::Direction::kEq:
          return m::CMP_EQ;
        case Comparison::Direction::kNe:
          return m::CMP_NEQ;
        case Comparison::Direction::kGe:
          return m::CMP_GE;
        case Comparison::Direction::kGt:
          return m::CMP_GT;
        case Comparison::Direction::kLe:
          return m::CMP_LE;
        case Comparison::Direction::kLt:
          return m::CMP_LT;
      }
      break;
    case HloOpcode::kConvert: {
      // cuDNN saturates NaN to INT8_MIN (-128) when converting float → s8,
      // but XLA expects 0. Skip so these fall back to the XLA implementation,
      // except in convolution epilogues: quantized models end them in
      // convert<s8>(clamp(...)), and writing int8 directly is what makes the
      // fusion worthwhile. The legacy cuDNN convolution lowering converts the
      // same way.
      const PrimitiveType from_type =
          instruction.operand(0)->shape().element_type();
      if (!is_conv && primitive_util::IsFloatingPointType(from_type) &&
          instruction.shape().element_type() == S8) {
        return std::nullopt;
      }
      return m::IDENTITY;
    }
    case HloOpcode::kCos:
      return m::COS;
    case HloOpcode::kDivide:
      return m::DIV;
    case HloOpcode::kExp:
      return m::EXP;
    case HloOpcode::kFloor:
      return m::FLOOR;
    case HloOpcode::kLog:
      return m::LOG;
    case HloOpcode::kMaximum:
      return m::MAX;
    case HloOpcode::kMinimum:
      return m::MIN;
    case HloOpcode::kMultiply:
      return m::MUL;
    case HloOpcode::kNegate:
      return m::NEG;
    case HloOpcode::kNot:
      // Skip bitwise not
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_NOT;
      }
      return std::nullopt;
    case HloOpcode::kOr:
      // Skip bitwise or
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_OR;
      }
      return std::nullopt;
    case HloOpcode::kAnd:
      // Skip bitwise and
      if (instruction.shape().element_type() == PRED) {
        return m::LOGICAL_AND;
      }
      return std::nullopt;
    case HloOpcode::kPower:
      return m::POW;
    case HloOpcode::kRsqrt:
      return m::RSQRT;
#if CUDNN_VERSION >= 90100
    case HloOpcode::kSelect:
      return m::BINARY_SELECT;
#endif  // CUDNN_VERSION
    case HloOpcode::kSin:
      return m::SIN;
    case HloOpcode::kSqrt:
      return m::SQRT;
    case HloOpcode::kSubtract:
      return m::SUB;
    case HloOpcode::kTan:
      return m::TAN;
    case HloOpcode::kTanh:
      return m::TANH_FWD;
    default:
      return std::nullopt;
  }
}

std::vector<int64_t> Strides(const Shape& shape) {
  std::vector<int64_t> result;
  result.resize(shape.dimensions_size());
  // Instructions internal to a fusion (not the fusion's parameters or root)
  // are not guaranteed to carry a layout. Assume the default (descending
  // minor-to-major / row-major) layout in that case.
  const Layout layout = shape.has_layout()
                            ? shape.layout()
                            : LayoutUtil::GetDefaultLayoutForShape(shape);
  int64_t accumulator = 1;
  for (int i = 0; i < shape.dimensions_size(); ++i) {
    int logical_dim_idx = layout.minor_to_major()[i];
    result[logical_dim_idx] = accumulator;
    accumulator *= shape.dimensions(logical_dim_idx);
  }
  return result;
}

CudnnTensorLayout DimensionsAndStrides(const Shape& shape) {
  if (ShapeUtil::IsScalar(shape)) {
    // cuDNN requires non-empty dim/stride; use [1] for scalar tensors.
    return CudnnTensorLayout{{1}, {1}};
  }
  return CudnnTensorLayout{std::vector<int64_t>(shape.dimensions().cbegin(),
                                                shape.dimensions().cend()),
                           Strides(shape)};
}

inline std::optional<fe::DataType_t> ToCudnnDataType(const PrimitiveType type) {
  // Supported types must exist in cudnn frontend DataType_t
  // (see e.g. /opt/cudnn_frontend/include/cudnn_frontend_utils.h).
  using t = fe::DataType_t;
  switch (type) {
    case PrimitiveType::F64:
      return t::DOUBLE;
    case PrimitiveType::F32:
      return t::FLOAT;
    case PrimitiveType::F16:
      return t::HALF;
    case PrimitiveType::BF16:
      return t::BFLOAT16;
    case PrimitiveType::S32:
      return t::INT32;
    case PrimitiveType::S64:
      return t::INT64;
    case PrimitiveType::S4:
      return t::INT4;
    case PrimitiveType::S8:
      return t::INT8;
    case PrimitiveType::PRED:
      return t::INT8;
    case PrimitiveType::F8E5M2:
      return t::FP8_E5M2;
    case PrimitiveType::F8E4M3FN:
      return t::FP8_E4M3;
    case PrimitiveType::F8E8M0FNU:
      return t::FP8_E8M0;
    case PrimitiveType::F4E2M1FN:
      return t::FP4_E2M1;
    default:
      return std::nullopt;
  }
}

// Returns the element type that should drive the cuDNN compute_data_type for
// an elementwise op. For kCompare the output is PRED but arithmetic is in the
// input type, so use the first operand's type instead.
PrimitiveType ComputeElementType(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kCompare && !hlo.operands().empty()) {
    return hlo.operand(0)->shape().element_type();
  }
  return hlo.shape().element_type();
}

inline std::optional<fe::DataType_t> GetComputeDataType(
    const PrimitiveType type) {
  fe::DataType_t compute_dtype = fe::DataType_t::FLOAT;
  if (type == F64) {
    compute_dtype = fe::DataType_t::DOUBLE;
  } else if (type == S64) {
    compute_dtype = fe::DataType_t::INT64;
  } else if (primitive_util::IsIntegralType(type)) {
#if CUDNN_VERSION >= 90100
    compute_dtype = fe::DataType_t::INT32;
#else
    VLOG(3) << "Integer math requires cuDNN 9.1+.";
    return std::nullopt;
#endif  // CUDNN_VERSION
  }
  return compute_dtype;
}

class RaggedDotDimensionAdapter {
  explicit RaggedDotDimensionAdapter(const HloInstruction& ragged_dot,
                                     RaggedDotDimensionNumbers dnums)
      : ragged_dot_(ragged_dot), dnums_(dnums) {}

 public:
  const HloInstruction& ragged_dot_;

  static absl::StatusOr<std::optional<RaggedDotDimensionAdapter>> Create(
      const HloFusionInstruction& fusion, const HloComputation& computation) {
    const HloInstruction* maybe_ragged_dot =
        hlo_query::GetFirstInstructionWithOpcode(computation,
                                                 HloOpcode::kRaggedDot);

    if (maybe_ragged_dot == nullptr) {
      VLOG(3) << "Not a ragged dot fusion.";
      return std::nullopt;
    }

    const RaggedDotDimensionNumbers& dnums =
        DynCast<HloRaggedDotInstruction>(maybe_ragged_dot)
            ->ragged_dot_dimension_numbers();

    return RaggedDotDimensionAdapter{*maybe_ragged_dot, dnums};
  }

  // Returns true if this is a weight gradient (wgrad) ragged dot, i.e. the
  // ragged dimension is also the contracting dimension (kRaggedContracting
  // mode).
  bool IsWgrad() const { return IsRaggedDotWgrad(dnums_); }

  std::optional<CudnnTensorLayout> DimensionsAndStrides(
      const HloInstruction& hlo) {
    // placeholder FP32 data type here, it is not used
    auto desc = se::dnn::TensorDescriptor::For(
        se::dnn::DataType::kFloat, hlo.shape().dimensions(),
        hlo.shape().layout().minor_to_major());
    std::vector<int64_t> dims = desc.dimensions();
    std::vector<int64_t> strides = desc.GetLogicalStrides();

    std::vector<int64_t> fixed_dims;
    std::vector<int64_t> fixed_strides;

    bool is_output = (&hlo == &ragged_dot_);
    int operand_idx = -1;

    if (!is_output) {
      operand_idx = ragged_dot_.operand_index(&hlo);
    }

    if (IsWgrad()) {
      // Wgrad (kRaggedContracting): operand(0)=input [M,K],
      // operand(1)=doutput [M,N], operand(2)=group_offset [G],
      // output=dweight [G,K,N].
      if (is_output) {
        // dweight [G, K, N]
        fixed_dims = dims;
        fixed_strides = strides;
      } else if (operand_idx == 0 || operand_idx == 1) {
        // input [M, K] or doutput [M, N] → [1, M, K_or_N]. M isn't
        // guaranteed to be dim 0: PadWgradForCuDNNAlignment (in
        // ragged_dot_fusion_rewriter.cc) may transpose an operand so that M
        // ends up at dim 1 instead, so locate it via dnums rather than
        // assuming a fixed position.
        int m_dim = operand_idx == 0 ? dnums_.lhs_ragged_dimensions()[0]
                                     : dnums_.dot_dimension_numbers()
                                           .rhs_contracting_dimensions()[0];
        int other_dim = 1 - m_dim;
        fixed_dims = {1, dims[m_dim], dims[other_dim]};
        fixed_strides = {strides[m_dim] > strides[other_dim]
                             ? dims[m_dim] * strides[m_dim]
                             : dims[other_dim] * strides[other_dim],
                         strides[m_dim], strides[other_dim]};
      } else if (operand_idx == 2) {
        // group_offset [G] → [G, 1, 1]
        fixed_dims = {dims[0], 1, 1};
        fixed_strides = {1, 1, 1};
      } else {
        return std::nullopt;
      }
    } else {
      // Forward (kRaggedNonContracting): operand(0)=input [M,K],
      // operand(1)=weight [G,K,N], operand(2)=group_offset [G],
      // output [M,N].
      if (is_output || operand_idx == 0) {
        // input [M, K] & output [M, N]  → [1, M, K_or_N]
        int m_dim = operand_idx == 0 ? dnums_.lhs_ragged_dimensions()[0] : 0;
        int other_dim = 1 - m_dim;
        fixed_dims = {1, dims[m_dim], dims[other_dim]};
        fixed_strides = {strides[m_dim] > strides[other_dim]
                             ? dims[m_dim] * strides[m_dim]
                             : dims[other_dim] * strides[other_dim],
                         strides[m_dim], strides[other_dim]};
      } else if (operand_idx == 1) {
        // weight [G, K, N]
        const auto& dot_dims = dnums_.dot_dimension_numbers();
        const int g_dim = dnums_.rhs_group_dimensions()[0];
        const int k_dim = dot_dims.rhs_contracting_dimensions()[0];
        const int n_dim =
            GetNonContractingDims(ragged_dot_.operand(1)->shape(),
                                  dnums_.rhs_group_dimensions(),
                                  dot_dims.rhs_contracting_dimensions())
                .value()[0];
        fixed_dims = {dims[g_dim], dims[k_dim], dims[n_dim]};
        fixed_strides = {strides[g_dim], strides[k_dim], strides[n_dim]};
      } else if (operand_idx == 2) {
        // group_offset [G] → [G, 1, 1]
        fixed_dims = {dims[0], 1, 1};
        fixed_strides = {1, 1, 1};
      } else {
        return std::nullopt;
      }
    }

    CudnnTensorLayout result;
    result.sizes = fixed_dims;
    result.strides = fixed_strides;
    return result;
  }

 private:
  RaggedDotDimensionNumbers dnums_;
};

class GemmDimensionAdapter {
  explicit GemmDimensionAdapter(CuDnnGemmDimensions dimensions)
      : dimensions_(std::move(dimensions)) {}

 public:
  static absl::StatusOr<std::optional<GemmDimensionAdapter>> Create(
      const HloComputation& computation) {
    const HloInstruction* maybe_scaled_dot =
        hlo_query::GetFirstInstructionWithOpcode(computation,
                                                 HloOpcode::kScaledDot);
    const HloInstruction* maybe_dot =
        hlo_query::GetFirstInstructionWithOpcode(computation, HloOpcode::kDot);
    if (maybe_scaled_dot == nullptr && maybe_dot == nullptr) {
      VLOG(3) << "Not a GEMM fusion.";
      return std::nullopt;
    }
    const HloInstruction* dot =
        maybe_dot != nullptr ? maybe_dot : maybe_scaled_dot;
    if (absl::c_any_of(dot->precision_config().operand_precision(),
                       [](int x) { return x != PrecisionConfig::DEFAULT; })) {
      VLOG(3) << "Non-default precision is not supported.";
      return std::nullopt;
    }
    if (dot->precision_config().algorithm() != PrecisionConfig::ALG_UNSET) {
      VLOG(3) << "Non-default algorithm is not supported.";
      return std::nullopt;
    }
    ABSL_ASSIGN_OR_RETURN(CuDnnGemmDimensions dimensions,
                     CuDnnGemmDimensions::Create(*dot));
    return GemmDimensionAdapter(std::move(dimensions));
  }

  // Returns the dimensions of a parameter or an output of the fusion.
  std::optional<CudnnTensorLayout> DimensionsAndStrides(
      const HloInstruction& hlo) const {
    const CudnnTensorLayout* layout = dimensions_.TensorLayout(hlo);
    if (layout == nullptr) {
      return std::nullopt;
    }
    return *layout;
  }

  // Canonical sizes of the port that `hlo` contributes to, or nullptr.
  const std::vector<int64_t>* absl_nullable CanonicalSizes(
      const HloInstruction& hlo) const {
    return dimensions_.CanonicalSizes(hlo);
  }

 private:
  CuDnnGemmDimensions dimensions_;
};

class ConvDimensionAdapter {
  explicit ConvDimensionAdapter(const HloInstruction& conv,
                                ConvolutionKind convolution_kind,
                                ConvolutionDimensionNumbers dums)
      : conv_(conv), convolution_kind_(convolution_kind), dums_(dums) {}

 public:
  const HloInstruction& conv_;
  ConvolutionKind convolution_kind_;

  static absl::StatusOr<std::optional<ConvDimensionAdapter>> Create(
      const HloFusionInstruction& fusion, const HloComputation& computation) {
    const HloInstruction* maybe_conv = hlo_query::GetFirstInstructionWithOpcode(
        computation, HloOpcode::kConvolution);
    if (maybe_conv == nullptr) {
      VLOG(3) << "Not a Conv fusion.";
      return std::nullopt;
    }
    ConvolutionKind convolution_kind =
        DynCast<HloConvolutionInstruction>(maybe_conv)->convolution_kind();
    if (convolution_kind == CONVOLUTION_KIND_UNSET) {
      return absl::UnimplementedError(absl::StrCat(
          "Conv kind is not set for instruction: ", maybe_conv->ToString()));
    }

    ConvolutionDimensionNumbers dnums_for_layout =
        RestoreDimNumber(DynCast<HloConvolutionInstruction>(maybe_conv));
    ConvDimensionAdapter adapter{*maybe_conv, convolution_kind,
                                 dnums_for_layout};
    // A fusion parameter becomes one cuDNN tensor, so it must not be used with
    // two different sets of dimension numbers.
    for (int i : {0, 1}) {
      if (adapter.OperandDimNumbers(i) == adapter.OutputDimNumbers()) {
        continue;
      }
      const HloInstruction* operand = adapter.UnwrappedOperand(i);
      if (operand->opcode() != HloOpcode::kParameter ||
          operand->user_count() != 1 ||
          // user_count() counts an instruction used for both operands once.
          adapter.UnwrappedOperand(0) == adapter.UnwrappedOperand(1)) {
        return absl::UnimplementedError(
            "Convolution operand must be an unshared parameter when its "
            "dimension numbers differ from the output's.");
      }
    }
    return adapter;
  }

  int64_t HloDimToCudnnDim(int64_t hlo_dim) const {
    if (hlo_dim == dums_.output_batch_dimension()) {
      return 0;  // Batch (N)
    }
    if (hlo_dim == dums_.output_feature_dimension()) {
      return 1;  // Feature / Channel (C)
    }
    int64_t dummy_spatial_dims =
        std::max<int64_t>(0, 2 - dums_.output_spatial_dimensions_size());
    for (int i = 0; i < dums_.output_spatial_dimensions_size(); ++i) {
      if (hlo_dim == dums_.output_spatial_dimensions(i)) {
        return 2 + dummy_spatial_dims + i;  // Spatial dimensions (H, W, ...)
      }
    }
    return -1;
  }

  const HloInstruction* get_broadcast_user(const HloInstruction* hlo) {
    // Trace through single-user chains that preserve the 1D dimensions
    // (e.g. hlo -> elementwise -> ... -> broadcast).
    const HloInstruction* current = hlo;
    while (current->user_count() == 1) {
      const HloInstruction* user = current->users()[0];
      if (user->IsElementwise() &&
          ShapeUtil::SameDimensions(user->shape(), hlo->shape())) {
        current = user;
        continue;
      }
      break;
    }

    auto all_users_are_broadcast =
        !current->users().empty() &&
        absl::c_all_of(current->users(), [](const HloInstruction* u) {
          return u->opcode() == HloOpcode::kBroadcast;
        });
    if (all_users_are_broadcast) {
      return current->users()[0];
    }

    return nullptr;
  };

  int64_t CudnnRank() const {
    return std::max<int64_t>(2, dums_.input_spatial_dimensions_size()) + 2;
  }

  std::optional<CudnnTensorLayout> DimensionsAndStrides(
      const HloInstruction& hlo) {
    int64_t cudnn_rank = CudnnRank();

    if (ShapeUtil::IsScalar(hlo.shape())) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(cudnn_rank, 1);
      result.strides = std::vector<int64_t>(cudnn_rank, 1);
      return result;
    }

    int64_t conv_hlo_rank = dums_.input_spatial_dimensions_size() + 2;
    if (hlo.shape().dimensions().size() < conv_hlo_rank) {
      CudnnTensorLayout result;
      result.sizes = std::vector<int64_t>(cudnn_rank, 1);
      result.strides = std::vector<int64_t>(cudnn_rank, 0);

      // If the parameter is consumed by a broadcast, map its dimensions to the
      // corresponding cuDNN canonical axes (N, C, spatial...).
      if (const HloInstruction* broadcast = get_broadcast_user(&hlo)) {
        const auto& bcast_dims = broadcast->dimensions();
        for (int i = 0; i < bcast_dims.size(); ++i) {
          int64_t cudnn_dim = HloDimToCudnnDim(bcast_dims[i]);
          if (cudnn_dim >= 0 && cudnn_dim < cudnn_rank) {
            result.sizes[cudnn_dim] = hlo.shape().dimensions(i);
            result.strides[cudnn_dim] = 1;
          }
        }
        return result;
      }

      // Fallback for un-broadcasted 1D parameters: assume channel bias [1, C,
      // 1, 1].
      if (hlo.shape().dimensions().size() == 1) {
        result.sizes[1] = hlo.shape().dimensions(0);
        result.strides[1] = 1;
        return result;
      }

      return std::nullopt;
    }

    const DimNumbers dnums = DimNumbersOf(hlo);

    // Placeholder FP32 data type here, it is not used.
    auto desc = se::dnn::TensorDescriptor::For(
        se::dnn::DataType::kFloat, hlo.shape().dimensions(),
        hlo.shape().layout().minor_to_major());
    std::vector<int64_t> logical_dims = desc.dimensions();
    std::vector<int64_t> logical_strides = desc.GetLogicalStrides();
    CudnnTensorLayout result;
    result.sizes.push_back(logical_dims[dnums.batch]);
    result.sizes.push_back(logical_dims[dnums.feature]);
    result.strides.push_back(logical_strides[dnums.batch]);
    result.strides.push_back(logical_strides[dnums.feature]);
    // cuDNN frontend expects tensor rank to be at least 4 (2 spatial dims).
    // Prepend dummy spatial dimensions (e.g. H=1 for 1D convs) so 1D convs
    // are represented as (N, C, 1, W).
    while (result.sizes.size() + dnums.spatial.size() < 4) {
      result.sizes.push_back(1);
      int64_t dummy_stride = 1;
      if (!dnums.spatial.empty()) {
        dummy_stride = logical_strides[dnums.spatial[0]];
      }
      result.strides.push_back(dummy_stride);
    }
    for (int64_t spatial_dim : dnums.spatial) {
      result.sizes.push_back(logical_dims[spatial_dim]);
      result.strides.push_back(logical_strides[spatial_dim]);
    }
    return result;
  }

 private:
  // For the kernel, batch is the output feature and feature the input feature.
  struct DimNumbers {
    int64_t batch;
    int64_t feature;
    absl::Span<const int64_t> spatial;
    bool operator==(const DimNumbers&) const = default;
  };

  DimNumbers OperandDimNumbers(int i) const {
    if (i == 0) {
      return {dums_.input_batch_dimension(), dums_.input_feature_dimension(),
              dums_.input_spatial_dimensions()};
    }
    return {dums_.kernel_output_feature_dimension(),
            dums_.kernel_input_feature_dimension(),
            dums_.kernel_spatial_dimensions()};
  }

  DimNumbers OutputDimNumbers() const {
    return {dums_.output_batch_dimension(), dums_.output_feature_dimension(),
            dums_.output_spatial_dimensions()};
  }

  const HloInstruction* UnwrappedOperand(int i) const {
    const HloInstruction* operand = conv_.operand(i);
    if (operand->opcode() == HloOpcode::kConvert &&
        operand->user_count() == 1) {
      return operand->operand(0);
    }
    return operand;
  }

  // The input and the kernel have their own dimension numbers; every other
  // tensor has the shape of the convolution output.
  DimNumbers DimNumbersOf(const HloInstruction& hlo) const {
    for (int i : {0, 1}) {
      if (&hlo == UnwrappedOperand(i)) {
        return OperandDimNumbers(i);
      }
    }
    return OutputDimNumbers();
  }

  ConvolutionDimensionNumbers dums_;
};

template <PrimitiveType XlaT, typename T>
std::shared_ptr<graph::Tensor_attributes> LiteralToCudnnTensor(
    const HloInstruction& hlo, graph::Graph& graph, int64_t rank,
    bool is_gemm_or_conv) {
  using NativeT = typename primitive_util::PrimitiveTypeToNative<XlaT>::type;
  T value = T(hlo.literal().GetFirstElement<NativeT>());
  std::shared_ptr<graph::Tensor_attributes> tensor =
      is_gemm_or_conv
          ? graph.tensor(value)
          : graph.tensor(value, graph::ScalarType::COMPILE_TIME_CONST);
  if (is_gemm_or_conv) {
    tensor->set_dim(std::vector<int64_t>(rank, 1))
        .set_stride(std::vector<int64_t>(rank, 1));
  }
  tensor->set_name(std::string(hlo.name()));
  return tensor;
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleConstantHloToCudnnGraph(const HloInstruction& hlo, graph::Graph& graph,
                              int64_t rank = 3, bool is_gemm_or_conv = true) {
  CHECK(hlo.IsConstant()) << "HLO is not a constant: " << hlo.ToShortString();
  // Support scalar and single-element constants (e.g. s32[1], f32[1,1]).
  if (ShapeUtil::ElementsIn(hlo.shape()) != 1) {
    return absl::UnimplementedError(
        absl::StrCat("Currently only support fusing scalar in the graph, got: ",
                     hlo.ToString()));
  }
  PrimitiveType constant_type = hlo.shape().element_type();
  switch (constant_type) {
    case F16:
      return LiteralToCudnnTensor<F16, __half>(hlo, graph, rank,
                                               is_gemm_or_conv);
    case BF16:
      return LiteralToCudnnTensor<BF16, __nv_bfloat16>(hlo, graph, rank,
                                                       is_gemm_or_conv);
    case F32:
      return LiteralToCudnnTensor<F32, float>(hlo, graph, rank,
                                              is_gemm_or_conv);
#if CUDNN_FRONTEND_VERSION >= 12300
    case F64:
      return LiteralToCudnnTensor<F64, double>(hlo, graph, rank,
                                               is_gemm_or_conv);
#endif
    case S32:
      return LiteralToCudnnTensor<S32, int32_t>(hlo, graph, rank,
                                                is_gemm_or_conv);
    case S8:
      return LiteralToCudnnTensor<S8, int8_t>(hlo, graph, rank,
                                              is_gemm_or_conv);
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported constant type: ", PrimitiveType_Name(constant_type),
          " in instruction: ", hlo.ToString()));
  }
}

bool IsPredConvert(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kConvert) {
    return false;
  }
  const PrimitiveType from_type = hlo.operand(0)->shape().element_type();
  const PrimitiveType to_type = hlo.shape().element_type();
  return from_type != to_type && (from_type == PRED || to_type == PRED);
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
CreateZeroScalarTensor(graph::Graph& graph, PrimitiveType type, int64_t rank,
                       bool is_gemm_or_conv, absl::string_view name) {
  auto make_tensor = [&](auto value) {
    return is_gemm_or_conv
               ? graph.tensor(value)
               : graph.tensor(value, graph::ScalarType::COMPILE_TIME_CONST);
  };
  std::shared_ptr<graph::Tensor_attributes> tensor;
  switch (type) {
    case F16:
      tensor = make_tensor(__half(0.0f));
      break;
    case BF16:
      tensor = make_tensor(__nv_bfloat16(0.0f));
      break;
    case F32:
      tensor = make_tensor(0.0f);
      break;
#if CUDNN_FRONTEND_VERSION >= 12300
    case F64:
      tensor = make_tensor(0.0);
      break;
#endif
    case S32:
    case S8:
    case PRED:
      // cudnn_frontend has no int8_t scalar overload; store 0 as int32_t and
      // override the tensor data type to INT8 below (little-endian).
      tensor = make_tensor(int32_t{0});
      break;
    case S64:
      tensor = make_tensor(int64_t{0});
      break;
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported zero scalar type: ", PrimitiveType_Name(type)));
  }
  const std::optional<fe::DataType_t> data_type = ToCudnnDataType(type);
  TF_RET_CHECK(data_type.has_value());
  tensor->set_data_type(*data_type)
      .set_dim(std::vector<int64_t>(rank, 1))
      .set_stride(std::vector<int64_t>(rank, 1))
      .set_name(std::string(name));
  return tensor;
}

// Lowers conversions between PRED and another type via CMP_NEQ against 0.
// cuDNN represents PRED as INT8, so IDENTITY would neither normalize non-0/1
// PRED bytes (for PRED -> T) nor apply XLA/StableHLO's x != 0 semantics (for
// T -> PRED, e.g. 0.5f, NaN, or 256).
absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandlePredConvertToCudnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    const std::shared_ptr<graph::Tensor_attributes>& input, int64_t rank,
    bool is_gemm_or_conv, fe::DataType_t dst_compute_dtype,
    const std::vector<int64_t>* absl_nullable gemm_broadcast_sizes) {
  CHECK(IsPredConvert(hlo)) << hlo.ToShortString();
  const PrimitiveType from_type = hlo.operand(0)->shape().element_type();
  const PrimitiveType to_type = hlo.shape().element_type();

  // cuDNN's CUDNN_ATTR_TENSOR_CONSTANT_VALUE rejects INT8, so widen S8/PRED
  // zero comparisons to INT32 for compile-time constants in non-GEMM fusions.
  const PrimitiveType zero_type =
      (!is_gemm_or_conv && (from_type == PRED || from_type == S8)) ? S32
                                                                   : from_type;
  const std::optional<fe::DataType_t> cmp_compute_dtype =
      is_gemm_or_conv ? GetComputeDataType(from_type)
                      : ToCudnnDataType(zero_type);
  if (!cmp_compute_dtype.has_value()) {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported compute data type for: ", PrimitiveType_Name(from_type),
        " in instruction: ", hlo.ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<graph::Tensor_attributes> zero,
      CreateZeroScalarTensor(graph, zero_type, rank, is_gemm_or_conv,
                             absl::StrCat(hlo.name(), "_zero")));
  const auto cmp_attrs = graph::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::CMP_NEQ)
                             .set_compute_data_type(*cmp_compute_dtype);
  std::shared_ptr<graph::Tensor_attributes> cmp =
      graph.pointwise(input, zero, cmp_attrs);
  TF_RET_CHECK(cmp != nullptr);
  if (gemm_broadcast_sizes != nullptr) {
    cmp->set_dim(*gemm_broadcast_sizes);
  }
  if (to_type == PRED || to_type == S8) {
    return cmp;
  }
  cmp->set_data_type(fe::DataType_t::INT8)
      .set_name(absl::StrCat(hlo.name(), "_pred_norm"));
  if (!is_gemm_or_conv) {
    const CudnnTensorLayout dims = DimensionsAndStrides(hlo.shape());
    cmp->set_dim(dims.sizes).set_stride(dims.strides);
  }
  const auto identity_attrs = graph::Pointwise_attributes()
                                  .set_mode(fe::PointwiseMode_t::IDENTITY)
                                  .set_compute_data_type(dst_compute_dtype);
  return graph.pointwise(cmp, identity_attrs);
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleClampToCudnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<graph::Tensor_attributes>>
        hlo_to_cudnn,
    fe::DataType_t compute_dtype) {
  CHECK(hlo.opcode() == HloOpcode::kClamp)
      << "HLO is not a clamp: " << hlo.ToShortString();
  CHECK(hlo.operands().size() == 3)
      << "Clamp requires to have 3 operands: " << hlo.ToShortString();
  // XLA defines clamp(min, value, max) = min(max(value, lower), upper), i.e.
  // the lower bound is applied first. This ordering matters when lower > upper:
  // it returns the upper bound (not the lower one).
  const auto max_attrs = graph::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::MAX)
                             .set_compute_data_type(compute_dtype);
  std::shared_ptr<graph::Tensor_attributes> max_tensor = graph.pointwise(
      hlo_to_cudnn[hlo.operand(1)], hlo_to_cudnn[hlo.operand(0)], max_attrs);
  const std::optional<fe::DataType_t> data_type =
      ToCudnnDataType(hlo.shape().element_type());
  if (!data_type.has_value()) {
    return absl::UnimplementedError(
        absl::StrCat("Unimplemented data type: ",
                     PrimitiveType_Name(hlo.shape().element_type()),
                     " in instruction: ", hlo.ToString()));
  }
  max_tensor->set_data_type(*data_type).set_name(std::string(hlo.name()));
  const auto min_attrs = graph::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::MIN)
                             .set_compute_data_type(compute_dtype);
  return graph.pointwise(max_tensor, hlo_to_cudnn[hlo.operand(2)], min_attrs);
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleExpMinusOneToCudnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<graph::Tensor_attributes>>
        hlo_to_cudnn,
    fe::DataType_t compute_dtype) {
  CHECK(hlo.opcode() == HloOpcode::kExpm1)
      << "HLO is not a Exp-minus-one: " << hlo.ToShortString();
  CHECK(hlo.operands().size() == 1)
      << "Exp-minus-one requires to have 1 operand: " << hlo.ToShortString();
  // exp-minus-one = exp(value) - 1;
  const auto exp_attrs = graph::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::EXP)
                             .set_compute_data_type(compute_dtype);
  std::shared_ptr<graph::Tensor_attributes> exp_tensor =
      graph.pointwise(hlo_to_cudnn[hlo.operand(0)], exp_attrs);
  const std::optional<fe::DataType_t> data_type =
      ToCudnnDataType(hlo.shape().element_type());
  if (!data_type.has_value()) {
    return absl::UnimplementedError(
        absl::StrCat("Unimplemented data type: ",
                     PrimitiveType_Name(hlo.shape().element_type()),
                     " in instruction: ", hlo.ToString()));
  }
  exp_tensor->set_data_type(*data_type).set_name(std::string(hlo.name()));
  const auto minus_attrs = graph::Pointwise_attributes()
                               .set_mode(fe::PointwiseMode_t::SUB)
                               .set_compute_data_type(compute_dtype);
  return graph.pointwise(exp_tensor, graph.tensor(1), minus_attrs);
}

// Use RELU instead of max for max(x,0), which has precompiled kernels.
absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
HandleMaximumToCudnnGraph(
    const HloInstruction& hlo, graph::Graph& graph,
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<graph::Tensor_attributes>>
        hlo_to_cudnn,
    fe::DataType_t compute_dtype) {
  CHECK(hlo.opcode() == HloOpcode::kMaximum)
      << "HLO is not a Maximum operation: " << hlo.ToShortString();

  auto is_zero = [](const HloInstruction* h) {
    if (h->opcode() == HloOpcode::kBroadcast) {
      h = h->operand(0);
    }
    return h->IsConstant() && h->literal().IsAll(0);
  };

  const HloInstruction* lhs = hlo.operand(0);
  const HloInstruction* rhs = hlo.operand(1);
  const bool lhs_is_zero = is_zero(lhs);
  const bool rhs_is_zero = is_zero(rhs);
  // cuDNN has no int8 conv engines with a RELU_FWD epilogue; keep MAX there.
  if (!primitive_util::IsFloatingPointType(hlo.shape().element_type()) ||
      // If both operands are non-zero, max is not equivalent to RELU_FWD.
      (!lhs_is_zero && !rhs_is_zero)) {
    const auto max_attrs = graph::Pointwise_attributes()
                               .set_mode(fe::PointwiseMode_t::MAX)
                               .set_compute_data_type(compute_dtype);
    return graph.pointwise(hlo_to_cudnn[lhs], hlo_to_cudnn[rhs], max_attrs);
  }

  return graph.pointwise(hlo_to_cudnn.at(lhs_is_zero ? rhs : lhs),
                         graph::Pointwise_attributes()
                             .set_mode(fe::PointwiseMode_t::RELU_FWD)
                             .set_compute_data_type(compute_dtype));
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
LowerBitcastDecomposition(const ShapeUtil::BitcastDecompositionReshape&,
                          const HloInstruction& hlo,
                          std::shared_ptr<graph::Tensor_attributes> operand,
                          graph::Graph& graph) {
  return absl::InternalError(
      absl::StrCat("Unexpected reshape bitcast: ", hlo.ToShortString()));
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
LowerBitcastDecomposition(const ShapeUtil::BitcastDecompositionTranspose& t,
                          const HloInstruction& hlo,
                          std::shared_ptr<graph::Tensor_attributes> operand,
                          graph::Graph& graph) {
  return graph.transpose(
      std::move(operand),
      graph::Transpose_attributes().set_permutation(t.transpose_dims));
}

absl::StatusOr<std::shared_ptr<graph::Tensor_attributes>>
LowerBitcastDecomposition(const ShapeUtil::BitcastDecompositionTrt& trt,
                          const HloInstruction& hlo,
                          std::shared_ptr<graph::Tensor_attributes> operand,
                          graph::Graph& graph) {
  const std::optional<fe::DataType_t> data_type =
      ToCudnnDataType(hlo.shape().element_type());
  if (!data_type.has_value()) {
    return absl::UnimplementedError(
        absl::StrCat("Unimplemented data type: ",
                     PrimitiveType_Name(hlo.shape().element_type()),
                     " in instruction: ", hlo.ToString()));
  }
  std::shared_ptr<graph::Tensor_attributes> current = std::move(operand);
  if (!trt.IsTranspose1Identity()) {
    current = graph.transpose(
        std::move(current),
        graph::Transpose_attributes().set_permutation(trt.transpose1_dims));
    const CudnnTensorLayout dims = DimensionsAndStrides(trt.transpose1_shape);
    current->set_dim(dims.sizes)
        .set_stride(dims.strides)
        .set_data_type(*data_type)
        .set_name(absl::StrCat(hlo.name(), "_in_phys"));
  }
  current = graph.reshape(
      std::move(current),
      graph::Reshape_attributes().set_reshape_mode(fe::ReshapeMode_t::LOGICAL));
  const CudnnTensorLayout reshape_dims =
      DimensionsAndStrides(trt.reshape_shape);
  current->set_dim(reshape_dims.sizes).set_stride(reshape_dims.strides);
  if (!trt.IsTranspose2Identity()) {
    current->set_data_type(*data_type)
        .set_name(absl::StrCat(hlo.name(), "_out_phys"));
    current = graph.transpose(
        std::move(current),
        graph::Transpose_attributes().set_permutation(trt.transpose2_dims));
  }
  return current;
}

// Traverses fusion computations and creates cuDNN graphs out of them.
absl::StatusOr<se::gpu::CudnnGraph> HloFusionToCuDnnGraph(
    const HloFusionInstruction& fusion) {
  const HloComputation& computation = *fusion.fused_instructions_computation();
  VLOG(5) << fusion.ToString();
  VLOG(5) << computation.ToString();
  graph::Graph graph;
  // Intermediate data type is needed for `block_scale_dequantize` graph nodes.
  graph.set_intermediate_data_type(cudnn_frontend::DataType_t::FLOAT);

  std::vector<HloInstruction*> instructions =
      computation.MakeInstructionPostOrder();
  absl::flat_hash_map<const HloInstruction*,
                      std::shared_ptr<graph::Tensor_attributes>>
      hlo_to_cudnn;
  ABSL_ASSIGN_OR_RETURN(std::optional<GemmDimensionAdapter> gemm_adapter,
                   GemmDimensionAdapter::Create(computation));
  ABSL_ASSIGN_OR_RETURN(std::optional<ConvDimensionAdapter> conv_adapter,
                   ConvDimensionAdapter::Create(fusion, computation));
  ABSL_ASSIGN_OR_RETURN(std::optional<RaggedDotDimensionAdapter> ragged_dot_adapter,
                   RaggedDotDimensionAdapter::Create(fusion, computation));
  const bool is_gemm_or_conv = gemm_adapter.has_value() ||
                               conv_adapter.has_value() ||
                               ragged_dot_adapter.has_value();
  if (!is_gemm_or_conv) {
    VLOG(4) << "No dot or conv or ragged_dot found inside cudnn fusion.";
  }

  auto add_parameter = [&](const HloInstruction& parameter,
                           const CudnnTensorLayout& dims) -> absl::Status {
    const std::optional<fe::DataType_t> data_type =
        ToCudnnDataType(parameter.shape().element_type());
    if (!data_type.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported data type: ",
                       PrimitiveType_Name(parameter.shape().element_type()),
                       " for parameter: ", parameter.ToString()));
    }
    hlo_to_cudnn[&parameter] = graph.tensor(
        graph::Tensor_attributes()
            .set_dim(dims.sizes)
            .set_stride(dims.strides)
            .set_data_type(*data_type)
            .set_name(std::string(parameter.name()))
            .set_uid(se::gpu::CuDnnTensorUID(parameter.parameter_number())));
    if (dims.slices.has_value()) {
      hlo_to_cudnn[&parameter] = graph.slice(
          hlo_to_cudnn[&parameter],
          graph::Slice_attributes().set_slices(dims.slices.value()));
    }
    return absl::OkStatus();
  };

  if (conv_adapter.has_value()) {
    for (const HloInstruction* parameter :
         computation.parameter_instructions()) {
      const std::optional<CudnnTensorLayout> dims =
          conv_adapter->DimensionsAndStrides(*parameter);
      VLOG(3) << "parameter: " << parameter->ToString() << "\n";
      if (!dims.has_value()) {
        return absl::UnimplementedError(absl::StrCat(
            "Unsupported dimensions for parameter: ", parameter->ToString()));
      }
      ABSL_RETURN_IF_ERROR(add_parameter(*parameter, *dims));
    }
  } else if (ragged_dot_adapter.has_value()) {
    for (const HloInstruction* parameter :
         computation.parameter_instructions()) {
      const std::optional<CudnnTensorLayout> dims =
          ragged_dot_adapter->DimensionsAndStrides(*parameter);
      VLOG(3) << "parameter: " << parameter->ToString() << "\n";
      if (!dims.has_value()) {
        return absl::UnimplementedError(absl::StrCat(
            "Unsupported dimensions for parameter: ", parameter->ToString()));
      }
      ABSL_RETURN_IF_ERROR(add_parameter(*parameter, *dims));
    }
  } else if (gemm_adapter.has_value()) {
    for (const HloInstruction* parameter :
         computation.parameter_instructions()) {
      const std::optional<CudnnTensorLayout> dims =
          gemm_adapter->DimensionsAndStrides(*parameter);
      VLOG(3) << "parameter: " << parameter->ToString() << "\n";
      if (!dims.has_value()) {
        return absl::UnimplementedError(absl::StrCat(
            "Unsupported dimensions for parameter: ", parameter->ToString()));
      }
      ABSL_RETURN_IF_ERROR(add_parameter(*parameter, *dims));
    }
  } else {
    for (const HloInstruction* parameter :
         computation.parameter_instructions()) {
      const CudnnTensorLayout dims = DimensionsAndStrides(parameter->shape());
      ABSL_RETURN_IF_ERROR(add_parameter(*parameter, dims));
    }
  }

  for (const HloInstruction* hlo : instructions) {
    VLOG(5) << hlo->ToShortString();
    auto operand = [&hlo_to_cudnn, &hlo](int i) {
      return hlo_to_cudnn[hlo->operand(i)];
    };

    if (HloPredicateIsOp<HloOpcode::kConvert>(hlo) && !IsPredConvert(*hlo) &&
        hlo->user_count() == 1 &&
        HloPredicateIsOp<HloOpcode::kConvolution>(hlo->users()[0])) {
      // consume converts of inputs to conv, conv can do fp32 = conv(fp8, fp8)
      // and int32 = conv(int8, int8)
      hlo_to_cudnn[hlo] = operand(0);
      continue;
    }

    if (HloPredicateIsOp<HloOpcode::kParameter>(hlo)) {
      CHECK(hlo_to_cudnn.contains(hlo));
      continue;
    }

    if (HloPredicateIsOp<HloOpcode::kCustomCall>(hlo)) {
      if (hlo->user_count() != 1 ||
          !IsWorkspaceAllocationRoot(*hlo->users()[0])) {
        return absl::UnimplementedError(
            absl::StrCat("Custom calls are only expected to be used for "
                         "workspace allocation, got: ",
                         hlo->ToString()));
      }
      continue;
    }

    if (HloPredicateIsOp<HloOpcode::kTuple>(hlo)) {
      if (!IsWorkspaceAllocationRoot(*hlo) && !IsAmaxRoot(*hlo)) {
        return absl::UnimplementedError(
            absl::StrCat("Tuples are only expected at outputs for workspace "
                         "allocation, got: ",
                         hlo->ToString()));
      }
      continue;
    } else if (HloPredicateIsOp<HloOpcode::kConstant>(hlo)) {
      if (is_gemm_or_conv) {
        const Shape& root_shape = computation.root_instruction()->shape();
        const Shape& output_shape =
            root_shape.IsTuple() ? root_shape.tuple_shapes(0) : root_shape;
        int64_t rank = std::max<int64_t>(3, output_shape.dimensions().size());
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandleConstantHloToCudnnGraph(*hlo, graph, rank));
      } else {
        ABSL_ASSIGN_OR_RETURN(
            hlo_to_cudnn[hlo],
            HandleConstantHloToCudnnGraph(*hlo, graph,
                                          /*rank=*/3,
                                          /*is_gemm_or_conv=*/is_gemm_or_conv));
      }
    } else if (HloPredicateIsOp<HloOpcode::kBroadcast>(hlo)) {
      if (HloPredicateIsOp<HloOpcode::kConstant>(hlo->operand(0))) {
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandleConstantHloToCudnnGraph(
                             *hlo->operand(0), graph,
                             /*rank=*/hlo->shape().dimensions().size(),
                             /*is_gemm_or_conv=*/is_gemm_or_conv));
      } else if (!ShapeUtil::EqualIgnoringElementType(
                     hlo->shape(), hlo->operand(0)->shape()) &&
                 !is_gemm_or_conv) {
        // Pointwise and concatenate require same-rank inputs. Represent the
        // broadcast as a size-1 logical reshape followed by pointwise identity
        // so cuDNN materializes a full-shape virtual tensor for downstream ops.
        const Shape& result_shape = hlo->shape();
        const Shape& source_shape = hlo->operand(0)->shape();
        const int64_t result_rank = result_shape.dimensions_size();
        std::vector<int64_t> expanded_dims(result_rank, 1);
        for (int64_t j = 0; j < hlo->dimensions().size(); ++j) {
          const int64_t result_dim = hlo->dimensions()[j];
          expanded_dims[result_dim] = source_shape.dimensions(j);
        }
        std::vector<int64_t> source_strides = Strides(source_shape);
        std::vector<int64_t> broadcast_strides(result_rank, 0);
        for (int64_t j = 0; j < hlo->dimensions().size(); ++j) {
          const int64_t result_dim = hlo->dimensions()[j];
          broadcast_strides[result_dim] = source_strides[j];
        }
        const auto attrs = graph::Reshape_attributes().set_reshape_mode(
            fe::ReshapeMode_t::LOGICAL);
        std::shared_ptr<graph::Tensor_attributes> broadcast_input =
            graph.reshape(operand(0), attrs);
        const std::optional<fe::DataType_t> data_type =
            ToCudnnDataType(hlo->shape().element_type());
        if (!data_type.has_value()) {
          return absl::UnimplementedError(
              absl::StrCat("Unimplemented data type: ",
                           PrimitiveType_Name(hlo->shape().element_type()),
                           " in instruction: ", hlo->ToString()));
        }
        broadcast_input->set_dim(expanded_dims)
            .set_stride(broadcast_strides)
            .set_data_type(*data_type);
        const std::optional<fe::DataType_t> compute_dtype =
            GetComputeDataType(hlo->shape().element_type());
        if (!compute_dtype.has_value()) {
          return absl::UnimplementedError(
              absl::StrCat("Unsupported compute data type for: ",
                           PrimitiveType_Name(hlo->shape().element_type()),
                           " in instruction: ", hlo->ToString()));
        }
        const auto identity_attrs = graph::Pointwise_attributes()
                                        .set_mode(fe::PointwiseMode_t::IDENTITY)
                                        .set_compute_data_type(*compute_dtype);
        hlo_to_cudnn[hlo] = graph.pointwise(broadcast_input, identity_attrs);
        std::vector<int64_t> result_dims(result_shape.dimensions().cbegin(),
                                         result_shape.dimensions().cend());
        hlo_to_cudnn[hlo]->set_dim(result_dims);
      } else {
        hlo_to_cudnn[hlo] = operand(0);
      }
    } else if (is_gemm_or_conv &&
               HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kBitcast,
                                HloOpcode::kTranspose, HloOpcode::kSlice>(
                   hlo)) {
      // All these are accounted for separately as transformations of strides.
      hlo_to_cudnn[hlo] = operand(0);
    } else if (HloPredicateIsOp<HloOpcode::kCopy>(hlo)) {
      hlo_to_cudnn[hlo] = operand(0);
    } else if (hlo->IsElementwise()) {
      const PrimitiveType compute_element_type = ComputeElementType(*hlo);
      const std::optional<fe::DataType_t> compute_dtype =
          is_gemm_or_conv ? GetComputeDataType(compute_element_type)
                          : ToCudnnDataType(compute_element_type);
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }
      if (HloPredicateIsOp<HloOpcode::kClamp>(hlo)) {
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandleClampToCudnnGraph(*hlo, graph, hlo_to_cudnn,
                                                 compute_dtype.value()));
      } else if (HloPredicateIsOp<HloOpcode::kExpm1>(hlo)) {
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandleExpMinusOneToCudnnGraph(
                             *hlo, graph, hlo_to_cudnn, compute_dtype.value()));
      } else if (HloPredicateIsOp<HloOpcode::kMaximum>(hlo)) {
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandleMaximumToCudnnGraph(*hlo, graph, hlo_to_cudnn,
                                                   compute_dtype.value()));
      } else if (IsPredConvert(*hlo)) {
        int64_t rank = 0;
        const std::vector<int64_t>* gemm_broadcast_sizes = nullptr;
        if (conv_adapter.has_value()) {
          rank = conv_adapter->CudnnRank();
        } else if (ragged_dot_adapter.has_value()) {
          rank = 3;
        } else if (gemm_adapter.has_value()) {
          const std::vector<int64_t>* sizes =
              gemm_adapter->CanonicalSizes(*hlo);
          TF_RET_CHECK(sizes != nullptr);
          rank = sizes->size();
          if (hlo->operand(0)->opcode() == HloOpcode::kBroadcast) {
            gemm_broadcast_sizes = sizes;
          }
        } else {
          rank = DimensionsAndStrides(hlo->shape()).sizes.size();
        }
        ABSL_ASSIGN_OR_RETURN(hlo_to_cudnn[hlo],
                         HandlePredConvertToCudnnGraph(
                             *hlo, graph, operand(0), rank, is_gemm_or_conv,
                             compute_dtype.value(), gemm_broadcast_sizes));
      } else {
        const auto mode = GetElementwiseMode(*hlo, conv_adapter.has_value());
        if (!mode.has_value()) {
          return absl::UnimplementedError(absl::StrCat(
              "Unsupported elementwise operation: ", hlo->ToString()));
        }
        const auto attrs = graph::Pointwise_attributes()
                               .set_mode(mode.value())
                               .set_compute_data_type(compute_dtype.value());
        if (hlo->operand_count() == 1) {
          hlo_to_cudnn[hlo] = graph.pointwise(operand(0), attrs);
          // Sets the dimensions for unary ops whose operands are broadcast
          // for cuDNN to infer its inputs' shapes. constant has dimension [1]
          // while cuDNN requires constant to have dimension [1,1,1]. Not
          // setting output of the unary shapes results in the rejection of
          // the cuDNN graph.
          if (gemm_adapter.has_value() &&
              hlo->operand(0)->opcode() == HloOpcode::kBroadcast) {
            const std::vector<int64_t>* sizes =
                gemm_adapter->CanonicalSizes(*hlo);
            TF_RET_CHECK(sizes != nullptr);
            hlo_to_cudnn[hlo]->set_dim(*sizes);
          }
        } else if (hlo->operand_count() == 2) {
          hlo_to_cudnn[hlo] = graph.pointwise(operand(0), operand(1), attrs);
        } else if (hlo->operand_count() == 3) {
          if (HloPredicateIsNotOp<HloOpcode::kSelect>(hlo)) {
            return absl::UnimplementedError(absl::StrCat(
                "Unexpected ternary operation: ", hlo->ToString()));
          }
          // Operand order for select differs between HLO and cuDNN.
          hlo_to_cudnn[hlo] =
              graph.pointwise(operand(1), operand(2), operand(0), attrs);
        } else {
          return absl::UnimplementedError(absl::StrCat(
              "Unimplemented elementwise operation: ", hlo->ToString()));
        }
      }
    } else if (HloPredicateIsOp<HloOpcode::kDot>(hlo)) {
      const auto compute_dtype =
          GetComputeDataType(hlo->shape().element_type());
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }
      hlo_to_cudnn[hlo] =
          graph.matmul(operand(0), operand(1),
                       graph::Matmul_attributes().set_compute_data_type(
                           compute_dtype.value()));
    } else if (HloPredicateIsOp<HloOpcode::kScaledDot>(hlo)) {
      const auto compute_dtype =
          GetComputeDataType(hlo->shape().element_type());
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }
      std::array<std::shared_ptr<graph::Tensor_attributes>, 2> dot_operands;
      for (int i = 0; i < 2; ++i) {
        const Shape& scale_shape = hlo->operand(i + 2)->shape();
        int block_size = scale_shape.element_type() == F8E8M0FNU
                             ? BlockScalingRewriter::kBlockSizeMXFP8
                             : BlockScalingRewriter::kBlockSizeNVFP4;
        auto scale = operand(i + 2);
        scale->set_reordering_type(fe::TensorReordering_t::F8_128x4);
        auto dq_attrs = graph::Block_scale_dequantize_attributes()
                            .set_block_size(block_size)
                            .set_compute_data_type(*compute_dtype);
        dot_operands[i] =
            graph.block_scale_dequantize(operand(i), scale, dq_attrs);
        dot_operands[i]->set_name(
            absl::StrCat(hlo->name(), i == 0 ? "_lhs" : "_rhs", "_dq"));
      }
      hlo_to_cudnn[hlo] = graph.matmul(
          dot_operands[0], dot_operands[1],
          graph::Matmul_attributes().set_compute_data_type(*compute_dtype));
    } else if (HloPredicateIsOp<HloOpcode::kConvolution>(hlo)) {
      // translate conv windows to cudnn conv attr
      std::optional<Window> window_opt =
          RestoreWindow(DynCast<HloConvolutionInstruction>(hlo));
      CHECK(window_opt.has_value());
      Window window = window_opt.value();
      int64_t dims_size = window.dimensions_size();
      std::vector<int64_t> pre_padding, post_padding, stride, dilation;
      pre_padding.reserve(dims_size);
      post_padding.reserve(dims_size);
      stride.reserve(dims_size);
      dilation.reserve(dims_size);
      bool dims_reversed =
          dims_size > 0 && window.dimensions(0).window_reversal();
      for (int64_t i = 0; i < window.dimensions_size(); ++i) {
        const auto& dim = window.dimensions(i);
        if (dim.window_reversal() != dims_reversed) {
          return absl::UnimplementedError(absl::StrCat(
              "cuDNN fusion does not support mixed window reversal: ",
              hlo->ToString()));
        }
        pre_padding.push_back(dim.padding_low());
        post_padding.push_back(dim.padding_high());
        stride.push_back(dim.stride());
        dilation.push_back(dim.window_dilation());
      }
      // cuDNN frontend expects at least 2 spatial dimensions for conv
      // operations. Prepend dummy spatial dimensions (e.g. H=1 for 1D convs)
      // so 1D convs are represented as (N, C, 1, W).
      while (pre_padding.size() < 2) {
        pre_padding.insert(pre_padding.begin(), 0);
        post_padding.insert(post_padding.begin(), 0);
        stride.insert(stride.begin(), 1);
        dilation.insert(dilation.begin(), 1);
      }
      const auto compute_dtype =
          GetComputeDataType(hlo->shape().element_type());
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }

      // lower to different conv based on convolution_kind set in cudnn fusion
      // backend config
      auto set_conv_attr = [&](auto conv_attr) {
        auto math_mode = dims_reversed
                             ? fe::ConvolutionMode_t::CONVOLUTION
                             : fe::ConvolutionMode_t::CROSS_CORRELATION;
        return conv_attr.set_pre_padding(pre_padding)
            .set_post_padding(post_padding)
            .set_stride(stride)
            .set_dilation(dilation)
            .set_convolution_mode(math_mode)
            .set_compute_data_type(compute_dtype.value());
      };
      if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_FPROP) {
        hlo_to_cudnn[hlo] =
            graph.conv_fprop(operand(0), operand(1),
                             set_conv_attr(graph::Conv_fprop_attributes()));
      } else if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_DGRAD) {
        hlo_to_cudnn[hlo] =
            graph.conv_dgrad(operand(0), operand(1),
                             set_conv_attr(graph::Conv_dgrad_attributes()));
      } else if (conv_adapter->convolution_kind_ == CONVOLUTION_KIND_WGRAD) {
        // cudnn frontend accepts operand in the order of dout, input, but xla
        // uses reverse order
        hlo_to_cudnn[hlo] =
            graph.conv_wgrad(operand(1), operand(0),
                             set_conv_attr(graph::Conv_wgrad_attributes()));
      } else {
        return absl::UnimplementedError(
            absl::StrCat("Unimplemented conv type: ",
                         static_cast<int>(conv_adapter->convolution_kind_),
                         " in instruction: ", hlo->ToString()));
      }
      // cuDNN requires output dims to be set for conv dgrad and wgrad, it is
      // not required for fprop but we do it anyway for simplicity
      const std::optional<CudnnTensorLayout> dims =
          conv_adapter->DimensionsAndStrides(*hlo);
      hlo_to_cudnn[hlo]->set_dim(dims->sizes);
    } else if (HloPredicateIsOp<HloOpcode::kRaggedDot>(hlo)) {
      const auto compute_dtype =
          GetComputeDataType(hlo->shape().element_type());
      if (!compute_dtype.has_value()) {
        return absl::UnimplementedError(
            absl::StrCat("Unsupported compute data type for: ",
                         PrimitiveType_Name(hlo->shape().element_type()),
                         " in instruction: ", hlo->ToString()));
      }
      if (ragged_dot_adapter->IsWgrad()) {
        // Wgrad: operand(0)=input/token, operand(1)=doutput,
        // operand(2)=first_token_offset. cuDNN takes (doutput, token, offset).
        // moe_grouped_matmul_bwd was added to the cuDNN frontend in v1.22.1.
#if CUDNN_FRONTEND_VERSION >= 12201
        hlo_to_cudnn[hlo] = graph.moe_grouped_matmul_bwd(
            operand(1), operand(0), operand(2),
            graph::Moe_grouped_matmul_bwd_attributes().set_compute_data_type(
                compute_dtype.value()));
#else
        return absl::UnimplementedError(
            "moe_grouped_matmul_bwd requires cuDNN frontend 1.22.1+.");
#endif  // CUDNN_FRONTEND_VERSION >= 12201
      } else {
        // On cuDNN < 9.15 the frontend returns GRAPH_NOT_SUPPORTED from
        // build_operation_graph(), which CudnnGraph::Prepare propagates.
        auto moe_grouped_matmul_attr =
            graph::Moe_grouped_matmul_attributes()
                .set_mode(fe::MoeGroupedMatmulMode_t::NONE)
                .set_compute_data_type(compute_dtype.value())
                .set_top_k(1);
        hlo_to_cudnn[hlo] =
            graph.moe_grouped_matmul(operand(0), operand(1), operand(2),
                                     nullptr, nullptr, moe_grouped_matmul_attr);
      }
    } else if (HloPredicateIsOp<HloOpcode::kReduce>(hlo)) {
      if (!IsCudnnAmaxReduce(*hlo)) {
        return absl::UnimplementedError(absl::StrCat(
            "Only AMAX reductions are supported: ", hlo->ToString()));
      }
      if (hlo->shape().IsTuple()) {
        return absl::UnimplementedError(absl::StrCat(
            "cuDNN fusion compiler does not support variadic reduce "
            "(tuple-shaped output) in instruction: ",
            hlo->ToString()));
      }
      if (!is_gemm_or_conv) {
        return absl::UnimplementedError(
            absl::StrCat("Reduce is not supported for cudnn non gemm fusion: ",
                         hlo->ToShortString()));
      }
      hlo_to_cudnn[hlo] = graph.reduction(
          operand(0), graph::Reduction_attributes()
                          .set_mode(fe::ReductionMode_t::AMAX)
                          .set_compute_data_type(fe::DataType_t::FLOAT));
    } else if (HloPredicateIsOp<HloOpcode::kConcatenate>(hlo)) {
      const auto attrs = graph::Concatenate_attributes().set_axis(
          hlo->concatenate_dimension());
      std::vector<std::shared_ptr<graph::Tensor_attributes>> inputs;
      inputs.reserve(hlo->operand_count());
      for (int i = 0; i < hlo->operand_count(); ++i) {
        inputs.push_back(operand(i));
      }
      hlo_to_cudnn[hlo] = graph.concatenate(inputs, attrs);
    } else if (HloPredicateIsOp<HloOpcode::kSlice>(hlo)) {
      std::vector<std::pair<int64_t, int64_t>> slices;
      std::vector<int64_t> strides;
      for (int64_t i = 0; i < hlo->shape().dimensions_size(); ++i) {
        slices.push_back({hlo->slice_starts(i), hlo->slice_limits(i)});
        strides.push_back(hlo->slice_strides(i));
      }
      const auto attrs =
          graph::Slice_attributes().set_slices(slices).set_strides(strides);
      hlo_to_cudnn[hlo] = graph.slice(operand(0), attrs);
    } else if (HloPredicateIsOp<HloOpcode::kReshape>(hlo)) {
      std::vector<int64_t> output_dims(hlo->shape().dimensions().cbegin(),
                                       hlo->shape().dimensions().cend());
      // Strides must be set explicitly from the HLO layout. Otherwise cuDNN's
      // reshape node defaults to NHWC stride order for rank >= 2, which does
      // not match XLA's row-major ({rank-1,...,1,0}) layout and would yield
      // incorrect strides (e.g. (32768, 1, 8) instead of (32768, 4096, 1) for
      // a [1,8,4096]{2,1,0} tensor).
      std::vector<int64_t> output_strides = Strides(hlo->shape());
      const auto attrs = graph::Reshape_attributes().set_reshape_mode(
          fe::ReshapeMode_t::LOGICAL);
      hlo_to_cudnn[hlo] = graph.reshape(operand(0), attrs);
      if (output_dims.size() == 0 && output_strides.size() == 0) {
        hlo_to_cudnn[hlo]->set_dim({1}).set_stride({1});
      } else {
        hlo_to_cudnn[hlo]->set_dim(output_dims).set_stride(output_strides);
      }
    } else if (HloPredicateIsOp<HloOpcode::kBitcast>(hlo)) {
      std::vector<int64_t> output_dims(hlo->shape().dimensions().cbegin(),
                                       hlo->shape().dimensions().cend());
      std::vector<int64_t> output_strides = Strides(hlo->shape());
      if (ShapeUtil::ReshapeIsBitcast(hlo->operand(0)->shape(), hlo->shape())) {
        // Bitcast is equivalent to a logical reshape: emit a reshape node,
        // whether the operand is a parameter or an intermediate tensor.
        const auto attrs = graph::Reshape_attributes().set_reshape_mode(
            fe::ReshapeMode_t::LOGICAL);
        hlo_to_cudnn[hlo] = graph.reshape(operand(0), attrs);
        if (output_dims.empty()) {
          hlo_to_cudnn[hlo]->set_dim({1}).set_stride({1});
        } else {
          hlo_to_cudnn[hlo]->set_dim(output_dims).set_stride(output_strides);
        }
      } else if (HloPredicateIsOp<HloOpcode::kParameter>(hlo->operand(0)) &&
                 hlo->operand(0)->user_count() == 1) {
        // Bitcast directly on a single-user non-default-layout parameter: nop
        // at the graph level. Update the parameter tensor's dims/strides to
        // reflect the bitcast output layout and reuse the same tensor.
        if (output_dims.empty()) {
          hlo_to_cudnn[hlo->operand(0)]->set_dim({1}).set_stride({1});
        } else {
          hlo_to_cudnn[hlo->operand(0)]
              ->set_dim(output_dims)
              .set_stride(output_strides);
        }
        hlo_to_cudnn[hlo] = operand(0);
      } else {
        ShapeUtil::BitcastDecomposition decomposition =
            ShapeUtil::DecomposeBitcast(hlo->operand(0)->shape(), hlo->shape());
        if (!decomposition.has_value()) {
          return absl::UnimplementedError(absl::StrCat(
              "Unsupported bitcast in cuDNN fusion: ", hlo->ToShortString()));
        }
        auto lower_bitcast_decomposition = [&](const auto& d) {
          return LowerBitcastDecomposition(d, *hlo, operand(0), graph);
        };
        ABSL_ASSIGN_OR_RETURN(
            hlo_to_cudnn[hlo],
            std::visit(lower_bitcast_decomposition, *decomposition));
      }
    } else if (HloPredicateIsOp<HloOpcode::kTranspose>(hlo)) {
      std::vector<int64_t> permutation(hlo->dimensions().begin(),
                                       hlo->dimensions().end());
      const auto transpose_attrs =
          graph::Transpose_attributes().set_permutation(permutation);
      hlo_to_cudnn[hlo] = graph.transpose(operand(0), transpose_attrs);
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unimplemented operation: ", hlo->ToString()));
    }
    if (hlo_to_cudnn[hlo] == nullptr) {
      return absl::InternalError(absl::StrCat(
          "Creation of the operation failed for: ", hlo->ToString()));
    }
    const std::optional<fe::DataType_t> data_type =
        ToCudnnDataType(hlo->shape().element_type());
    if (!data_type.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Unimplemented data type: ",
                       PrimitiveType_Name(hlo->shape().element_type()),
                       " in instruction: ", hlo->ToString()));
    }
    hlo_to_cudnn[hlo]
        ->set_data_type(data_type.value())
        .set_name(std::string(hlo->name()));
    if (!is_gemm_or_conv) {
      const CudnnTensorLayout dims = DimensionsAndStrides(hlo->shape());
      hlo_to_cudnn[hlo]->set_dim(dims.sizes).set_stride(dims.strides);
    }
  }

  std::vector<HloInstruction*> outputs;
  if (instructions.back()->shape().IsTuple()) {
    for (auto operand : instructions.back()->operands()) {
      if (!operand->IsCustomCall(kWorkspaceAllocationCustomCallTarget)) {
        outputs.push_back(operand);
      }
    }
  } else {
    outputs.push_back(instructions.back());
  }

  for (int i = 0; i < outputs.size(); ++i) {
    HloInstruction* output = outputs[i];
    std::optional<CudnnTensorLayout> dims = std::nullopt;
    if (conv_adapter.has_value()) {
      dims = conv_adapter->DimensionsAndStrides(*output);
    } else if (ragged_dot_adapter.has_value()) {
      dims = ragged_dot_adapter->DimensionsAndStrides(*output);
    } else if (gemm_adapter.has_value()) {
      dims = gemm_adapter->DimensionsAndStrides(*output);
    } else {
      // Pin non-specialized graph outputs to the HLO shape so cuDNN does not
      // infer dims/strides from upstream tensors with a different logical rank
      // or layout.
      dims = DimensionsAndStrides(output->shape());
    }
    if (!dims.has_value()) {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported dimensions for output: ", output->ToString()));
    }
    hlo_to_cudnn[output]
        ->set_output(true)
        .set_dim(dims->sizes)
        .set_stride(dims->strides)
        .set_uid(se::gpu::CuDnnTensorUID(fusion.operand_count() + i));
  }

  if (!fusion.GetModule()->config().debug_options().xla_dump_to().empty()) {
    json dump;
    graph.serialize(dump);
    DumpToFileInDirOrStdout(
        /*module=*/*fusion.GetModule(),
        /*file_prefix=*/"",
        /*file_suffix=*/
        absl::StrCat("cudnn_fusion_", fusion.name(), ".json"),
        /*contents=*/dump.dump(1));
  }

  return se::gpu::CudnnGraph(std::move(graph));
}

// Returns true when the fusion computation contains no GEMM-like hero
// (dot / scaled dot / convolution), i.e. it is a pure non-GEMM (mem-bound)
// cuDNN fusion.
bool IsNonGemmFusion(const HloFusionInstruction& hlo) {
  const HloComputation* computation = hlo.fused_instructions_computation();
  return !hlo_query::GetFirstInstructionWithOpcode(*computation,
                                                   HloOpcode::kDot) &&
         !hlo_query::GetFirstInstructionWithOpcode(*computation,
                                                   HloOpcode::kRaggedDot) &&
         !hlo_query::GetFirstInstructionWithOpcode(*computation,
                                                   HloOpcode::kScaledDot) &&
         !hlo_query::GetFirstInstructionWithOpcode(*computation,
                                                   HloOpcode::kConvolution);
}

se::EngineOptions GetEngineOptions(const HloFusionInstruction& hlo) {
  PrecisionConfig precision_config = GetPrecisionConfig(hlo);

  bool allow_tf32 =
      tsl::tensor_float_32_execution_enabled() &&
      absl::c_all_of(precision_config.operand_precision(), [](int precision) {
        return precision <= PrecisionConfig::HIGH;
      });
  // For non-GEMM (mem-bound) fusions, restrict the fallback engines to the
  // CUDNN_GENERIC_MEMBOUND_FUSION_TENSOR_IR_ENGINE. GEMM fusions keep the full
  // set of engines (incl. the CUTLASS tensor-core fallbacks).
  const bool restrict_fallback = IsNonGemmFusion(hlo);
  return se::EngineOptions{RequireDeterminism(hlo.GetModule()->config()),
                           allow_tf32,
                           /*require_command_buffer=*/false,
                           /*force_tensor_ir=*/restrict_fallback};
}

absl::StatusOr<se::gpu::CudnnGraph> PrepareGraph(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph, HloFusionToCuDnnGraph(hlo));
  ABSL_RETURN_IF_ERROR(
      graph.Prepare(dnn_support, gpu_device_info, GetEngineOptions(hlo)));
  return graph;
}

absl::StatusOr<HloInstruction*> AddWorkspace(HloInstruction& fusion,
                                             const int64_t workspace_size) {
  HloComputation* computation = fusion.fused_instructions_computation();
  HloInstruction* custom_call =
      computation->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeShape(S8, {workspace_size}), {},
          kWorkspaceAllocationCustomCallTarget));
  HloInstruction* output_tuple;
  bool is_tuple_output =
      computation->root_instruction()->opcode() == HloOpcode::kTuple;
  if (is_tuple_output) {
    std::vector<HloInstruction*> operands;
    operands.insert(operands.begin(),
                    computation->root_instruction()->operands().begin(),
                    computation->root_instruction()->operands().end());
    operands.push_back(custom_call);
    output_tuple =
        computation->AddInstruction(HloInstruction::CreateTuple(operands));
    ABSL_RETURN_IF_ERROR(computation->ReplaceInstructionWithDifferentShape(
        computation->root_instruction(), output_tuple));
  } else {
    output_tuple = computation->AddInstruction(HloInstruction::CreateTuple(
        {computation->root_instruction(), custom_call}));
  }
  computation->set_root_instruction(output_tuple, true);
  HloInstruction* new_fusion = fusion.parent()->AddInstruction(
      fusion.CloneWithNewShape(output_tuple->shape()));
  ABSL_RETURN_IF_ERROR(new_fusion->CopyAllControlDepsFrom(&fusion));
  ABSL_RETURN_IF_ERROR(fusion.DropAllControlDeps());
  if (is_tuple_output) {
    ABSL_RETURN_IF_ERROR(fusion.parent()->ReplaceInstructionWithDifferentShape(
        &fusion, new_fusion));
  } else {
    ABSL_RETURN_IF_ERROR(fusion.ReplaceAllUsesWith(fusion.parent()->AddInstruction(
        HloInstruction::CreateGetTupleElement(new_fusion, 0))));
    ABSL_RETURN_IF_ERROR(fusion.parent()->RemoveInstruction(&fusion));
  }
  return new_fusion;
}

class CuDnnFusionVisitor : public DfsHloRewriteVisitor {
 public:
  explicit CuDnnFusionVisitor(se::StreamExecutor* stream_exec,
                              const se::DeviceDescription& gpu_device_info,
                              BinaryMap& compilation_results,
                              CompiledCudnnGraphCache* absl_nullable cache)
      : stream_exec_(stream_exec),
        gpu_device_info_(gpu_device_info),
        compilation_results_(compilation_results),
        cache_(cache),
        device_fingerprint_(gpu_device_info) {}

  absl::Status HandleFusion(HloInstruction* hlo) override {
    ABSL_ASSIGN_OR_RETURN(auto gpu_config, hlo->backend_config<GpuBackendConfig>());
    const FusionBackendConfig& fusion_backend_config =
        gpu_config.fusion_backend_config();
    if (fusion_backend_config.kind() != kCuDnnFusionKind) {
      return absl::OkStatus();
    }
    VLOG(4) << "Processing " << hlo->ToString();

    absl::Status status = ProcessCudnnFusion(hlo, gpu_config);
    if (!status.ok()) {
      tsl::errors::AppendToMessage(
          &status, "\nFailed to process cuDNN fusion: ", hlo->ToString(),
          "\nComputation:\n",
          hlo->fused_instructions_computation()->ToString());
    }
    return status;
  }

 private:
  absl::Status ProcessCudnnFusion(HloInstruction*& hlo,
                                  GpuBackendConfig& gpu_config) {
    const FusionBackendConfig& fusion_backend_config =
        gpu_config.fusion_backend_config();

    auto compile_graph = [&]() -> absl::StatusOr<se::gpu::CudnnGraph> {
      HloFusionInstruction* fusion = DynCast<HloFusionInstruction>(hlo);
      ABSL_ASSIGN_OR_RETURN(
          se::dnn::DnnSupport * dnn_support,
          ResolveCudnnSupport(hlo->GetModule()->config().debug_options(),
                              stream_exec_, gpu_device_info_.dnn_version()),
          _ << "failed to resolve cuDNN support for fusion: "
            << fusion->ToString());
      ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph,
                       PrepareGraph(dnn_support, gpu_device_info_, *fusion));

      if (fusion_backend_config.has_cudnn_fusion_config() &&
          fusion_backend_config.cudnn_fusion_config().has_plan_id()) {
        const int64_t plan_id =
            fusion_backend_config.cudnn_fusion_config().plan_id();
        VLOG(4) << "Plan ID: " << plan_id;
        // Build single plan with given ID.
        if (plan_id >= graph.Graph().get_execution_plan_count()) {
          return absl::InternalError("cuDNN graph plan does not exist.");
        }
        ABSL_RETURN_IF_ERROR(graph.Build(dnn_support, gpu_device_info_, plan_id));
      } else {
        // Build plans one by one till first successful when no plan_id was
        // provided.
        int64_t plan_id = 0;
        for (; plan_id < graph.Graph().get_execution_plan_count(); ++plan_id) {
          VLOG(7) << "Trying plan ID " << plan_id;
          if (graph.Build(dnn_support, gpu_device_info_, plan_id).ok()) {
            VLOG(7) << "Successfully built plan ID " << plan_id;
            break;
          }
        }
        if (plan_id == graph.Graph().get_execution_plan_count()) {
          return absl::InternalError("No cuDNN plans can be built.");
        }
        CuDnnFusionConfig* cudnn_config =
            gpu_config.mutable_fusion_backend_config()
                ->mutable_cudnn_fusion_config();
        cudnn_config->set_plan_id(plan_id);
        ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
      }
      return graph;
    };

    auto serialize_graph =
        [](const se::gpu::CudnnGraph& graph) -> absl::StatusOr<std::string> {
      std::vector<uint8_t> serialized_graph;
      RETURN_IF_CUDNN_FRONTEND_ERROR(graph.Graph().serialize(serialized_graph));
      return std::string(reinterpret_cast<char*>(serialized_graph.data()),
                         serialized_graph.size());
    };

    auto get_compiled_graph = [&](absl::string_view fingerprint)
        -> absl::StatusOr<CompiledCudnnGraph> {
      HloFusionInstruction* fusion = DynCast<HloFusionInstruction>(hlo);
      const DebugOptions::CudnnDevicelessCompilationMode deviceless_mode =
          hlo->GetModule()
              ->config()
              .debug_options()
              .xla_gpu_cudnn_deviceless_compilation_mode();
      const bool deviceless =
          deviceless_mode ==
              DebugOptions::CUDNN_DEVICELESS_COMPILATION_ALWAYS ||
          (deviceless_mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_AUTO &&
           stream_exec_ == nullptr);
      const se::EngineOptions options = GetEngineOptions(*fusion);
      const CuDnnFusionConfig& cudnn_config =
          fusion_backend_config.cudnn_fusion_config();
      CompiledCudnnGraphCacheKey key{
          device_fingerprint_,
          deviceless,
          options.require_determinism,
          options.allow_tf32,
          options.force_tensor_ir,
          cudnn_config.has_plan_id() ? std::optional(cudnn_config.plan_id())
                                     : std::nullopt,
          ComputationFingerprint{std::string(fingerprint)}};
      std::optional<CompiledCudnnGraph> cached;
      if (cache_ != nullptr) {
        cached = cache_->Lookup(key);
      }
      if (cached.has_value()) {
        if (!cudnn_config.has_plan_id()) {
          gpu_config.mutable_fusion_backend_config()
              ->mutable_cudnn_fusion_config()
              ->set_plan_id(cached->plan_id);
          ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
        }
        if (!hlo->GetModule()->config().debug_options().xla_dump_to().empty()) {
          // Converting the fusion dumps its cuDNN graph.
          ABSL_RETURN_IF_ERROR(HloFusionToCuDnnGraph(*fusion).status());
        }
        return *std::move(cached);
      }
      ABSL_ASSIGN_OR_RETURN(const se::gpu::CudnnGraph graph, compile_graph());
      ABSL_ASSIGN_OR_RETURN(std::string serialized, serialize_graph(graph));
      CompiledCudnnGraph compiled{
          fusion_backend_config.cudnn_fusion_config().plan_id(),
          graph.Graph().get_workspace_size(), std::move(serialized)};
      if (cache_ != nullptr) {
        cache_->Insert(std::move(key), compiled);
      }
      return compiled;
    };

    if (IsWorkspaceAllocationRoot(*hlo->fused_expression_root())) {
      // The graph already has a workspace.
      const std::string fingerprint = emitters::GetComputationFingerprint(
          hlo->fused_instructions_computation(), {});
      if (auto it = compilation_results_.find(fingerprint);
          it == compilation_results_.cend()) {
        ABSL_ASSIGN_OR_RETURN(const se::gpu::CudnnGraph graph, compile_graph());
        ABSL_ASSIGN_OR_RETURN(const std::string serialized, serialize_graph(graph));
        compilation_results_.insert(it, {fingerprint, serialized});
      }
      return absl::OkStatus();
    }

    auto add_workspace = [&](const int64_t workspace_size) {
      if (workspace_size > 0) {
        ABSL_ASSIGN_OR_RETURN(hlo, AddWorkspace(*hlo, workspace_size));
        SetVisited(*hlo);
      }
      return absl::OkStatus();
    };

    const std::string fingerprint_without_workspace =
        emitters::GetComputationFingerprint(
            hlo->fused_instructions_computation(), {});

    auto workspace_size_it =
        workspace_sizes_.find(fingerprint_without_workspace);
    if (workspace_size_it == workspace_sizes_.cend()) {
      ABSL_ASSIGN_OR_RETURN(CompiledCudnnGraph compiled,
                       get_compiled_graph(fingerprint_without_workspace));
      workspace_sizes_.insert(workspace_size_it, {fingerprint_without_workspace,
                                                  compiled.workspace_size});
      ABSL_RETURN_IF_ERROR(add_workspace(compiled.workspace_size));
      compilation_results_[emitters::GetComputationFingerprint(
          hlo->fused_instructions_computation(), {})] =
          std::move(compiled.serialized_graph);
    } else {
      VLOG(4) << "Cache hit.";
      ABSL_RETURN_IF_ERROR(add_workspace(workspace_size_it->second));
    }

    MarkAsChanged();
    return absl::OkStatus();
  }

 private:
  se::StreamExecutor* stream_exec_;
  const se::DeviceDescription& gpu_device_info_;
  // <HLO computation fingerprint, serialized compiled cuDNN graph>.
  BinaryMap& compilation_results_;
  CompiledCudnnGraphCache* absl_nullable cache_;
  DeviceFingerprint device_fingerprint_;
  absl::flat_hash_map<std::string, int64_t> workspace_sizes_;
};

}  // namespace

absl::StatusOr<bool> CuDnnFusionCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("cuDNN fusion compiler");
  return CuDnnFusionVisitor(stream_exec_, gpu_device_info_,
                            compilation_results_, cache_)
      .RunOnModule(module, execution_threads);
}

absl::StatusOr<int> CuDnnFusionCompiler::GetAvailablePlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  ABSL_ASSIGN_OR_RETURN(auto graph, PrepareGraph(dnn_support, gpu_device_info, hlo));
  return std::min(
      static_cast<int32_t>(graph.Graph().get_execution_plan_count()),
      hlo.GetModule()->config().debug_options().xla_gpu_cudnn_gemm_max_plans());
}

absl::StatusOr<std::vector<int>> CuDnnFusionCompiler::GetAvailablePlanIds(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo, const DebugOptions& debug_options) {
  ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph,
                   PrepareGraph(dnn_support, gpu_device_info, hlo));
  const int total_plans =
      static_cast<int>(graph.Graph().get_execution_plan_count());
  const int max_plans = std::min(
      total_plans, std::max(0, debug_options.xla_gpu_cudnn_gemm_max_plans()));
  std::vector<int> plan_ids;
  plan_ids.reserve(max_plans);

  // Unless runtime fusion is enabled, keep only the top-ranked
  // runtime-compiled (NVRTC) plan, since each one costs a full NVRTC
  // compilation.
  //
  // Engine filters applied in CudnnGraph::Prepare only mark plans as barred;
  // barred plans keep their index and cannot be detected here. A barred plan
  // could then take the single runtime-compiled slot, so the cap is not
  // applied while any filter is active.
  // TODO(b/593354570): Skip barred plans via a per-plan support check in
  // cudnn_frontend and remove this workaround.
  const se::EngineOptions engine_options = GetEngineOptions(hlo);
  const bool has_engine_filters =
      engine_options.require_determinism || !engine_options.allow_tf32 ||
      engine_options.require_command_buffer || engine_options.force_tensor_ir;
  const bool cap_runtime_compiled_plans =
      !debug_options.xla_gpu_use_runtime_fusion() && !has_engine_filters;
  bool kept_runtime_compiled_plan = false;
  for (int plan_id = 0;
       plan_id < total_plans && static_cast<int>(plan_ids.size()) < max_plans;
       ++plan_id) {
    if (cap_runtime_compiled_plans) {
      std::vector<cudnn_frontend::BehaviorNote_t> notes;
      const bool is_runtime_compiled =
          graph.Graph()
              .get_behavior_notes_for_plan_at_index(plan_id, notes)
              .is_good() &&
          absl::c_linear_search(
              notes, cudnn_frontend::BehaviorNote_t::RUNTIME_COMPILATION);
      if (is_runtime_compiled) {
        if (kept_runtime_compiled_plan) {
          continue;
        }
        kept_runtime_compiled_plan = true;
      }
    }
    plan_ids.push_back(plan_id);
  }
  return plan_ids;
}

absl::StatusOr<bool> CuDnnFusionCompiler::IsSupportedNonGemmFusion(
    se::StreamExecutor* stream_exec,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  // cuDNN still reports >= 1 available execution plan for fusions with more
  // than one concatenate, but fails to actually lower them.
  int64_t num_concatenates = 0;
  for (const HloInstruction* instr :
       hlo.fused_instructions_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kConcatenate) {
      ++num_concatenates;
    }
  }
  if (num_concatenates > 1) {
    VLOG(3) << "IsSupportedNonGemmFusion: " << hlo.name()
            << " is not eligible for a cuDNN fusion: fusion contains "
            << num_concatenates << " concatenate instructions";
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(
      se::dnn::DnnSupport * dnn_support,
      ResolveCudnnSupport(hlo.GetModule()->config().debug_options(),
                          stream_exec, gpu_device_info.dnn_version()));
  absl::StatusOr<int> plan_count_or =
      GetAvailablePlanCount(dnn_support, gpu_device_info, hlo);
  if (!plan_count_or.ok()) {
    VLOG(3) << "IsSupportedNonGemmFusion: " << hlo.name()
            << " is not eligible for a cuDNN fusion: "
            << plan_count_or.status();
    return plan_count_or.status();
  }
  if (*plan_count_or == 0) {
    VLOG(3) << "IsSupportedNonGemmFusion: " << hlo.name()
            << " is not eligible for a cuDNN fusion: no available execution "
               "plans";
    return false;
  }
  return true;
}

CuDnnFusionCompiler::DevicelessFusionSupport
CuDnnFusionCompiler::SupportsFusionDeviceless(
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  absl::StatusOr<se::gpu::CudnnGraph> graph =
      PrepareGraph(/*dnn_support=*/nullptr, gpu_device_info, hlo);
  if (absl::IsNotFound(graph.status())) {
    return DevicelessFusionSupport::kUnsupported;
  }
  if (!graph.ok()) {
    VLOG(1) << "Deviceless cuDNN support probe of " << hlo.name()
            << " delivered no verdict: " << graph.status();
    return DevicelessFusionSupport::kUnknown;
  }
  return graph->Graph().get_execution_plan_count() >= 1
             ? DevicelessFusionSupport::kSupported
             : DevicelessFusionSupport::kUnsupported;
}

}  // namespace gpu
}  // namespace xla
