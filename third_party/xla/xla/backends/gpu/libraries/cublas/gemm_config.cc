/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/backends/gpu/libraries/cublas/gemm_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

absl::StatusOr<Shape> GetBatchRowColumnShape(
    const Shape& shape, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> row_dims, absl::Span<const int64_t> col_dims) {
  TF_RET_CHECK(shape.has_layout());

  std::vector<int64_t> minor_to_major;
  for (size_t i = 0; i < shape.dimensions().size();) {
    // The GeMM output always has its layout set such that the batch, row, and
    // col dim groups are each laid out physically sequentially. GeMM operands
    // must, therefore, be laid out similarly.
    auto check_physically_sequential =
        [&](absl::Span<const int64_t> dims) -> absl::Status {
      for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
        // NOTE: `i` is incremented as we check the dimensions.
        if (*it != shape.layout().minor_to_major()[i++]) {
          return InvalidArgument("dims not physically_sequential");
        }
      }
      return absl::OkStatus();
    };

    int64_t dim = shape.layout().minor_to_major()[i];
    if (!row_dims.empty() && dim == row_dims.back()) {
      minor_to_major.push_back(1);
      ABSL_RETURN_IF_ERROR(check_physically_sequential(row_dims));
    } else if (!col_dims.empty() && dim == col_dims.back()) {
      minor_to_major.push_back(2);
      ABSL_RETURN_IF_ERROR(check_physically_sequential(col_dims));
    } else if (!batch_dims.empty() && (dim == batch_dims.back())) {
      minor_to_major.push_back(0);
      ABSL_RETURN_IF_ERROR(check_physically_sequential(batch_dims));
    } else {
      return InvalidArgument("dims not physically sequential");
    }
  }

  if (col_dims.empty()) {
    minor_to_major.push_back(2);
  }
  if (row_dims.empty()) {
    minor_to_major.push_back(1);
  }
  if (batch_dims.empty()) {
    minor_to_major.push_back(0);
  }

  auto dim_size = [&](absl::Span<const int64_t> dims) {
    return absl::c_accumulate(dims, int64_t{1}, [&](int64_t size, int64_t dim) {
      return size * shape.dimensions(dim);
    });
  };

  return ShapeUtil::MakeShapeWithDenseLayout(
      shape.element_type(),
      {dim_size(batch_dims), dim_size(row_dims), dim_size(col_dims)},
      minor_to_major);
}

// Returns the matrix layout for a logical shape (batch, rows, columns).
/*static*/ absl::StatusOr<MatrixLayout> MatrixLayout::For(const Shape& shape) {
  TF_RET_CHECK(shape.dimensions().size() == 3);
  TF_RET_CHECK(shape.has_layout());

  int64_t batch_size = shape.dimensions(0);
  int64_t num_rows = shape.dimensions(1);
  int64_t num_cols = shape.dimensions(2);

  Order order{Order::kRowMajor};
  int64_t leading_dim_stride = num_cols;
  int64_t batch_stride = num_rows * num_cols;

  // `MatrixLayout`, like BLAS, uses only two strides, so either the row or
  // column must be contiguous in memory (i.e. most minor physical dimension).
  absl::Span<const int64_t> minor_to_major = shape.layout().minor_to_major();
  switch (64 * minor_to_major[2] + 8 * minor_to_major[1] + minor_to_major[0]) {
    case 012:  // (B,R,C) (major-to-minor)
      break;
    case 021:  // (B,C,R)
      if (num_cols == 1) {
        // If rhs operand has no non-contracting dims, guarantee bias vector
        // length will still match matrix D rows with HIPBLASLT_EPILOGUE_BIAS
        // epilogue
        // (https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/datatypes.html).
        break;
      }
      order = Order::kColumnMajor;
      leading_dim_stride = num_rows;
      break;
    case 0102:  // (R,B,C)
      leading_dim_stride = batch_size * num_cols;
      batch_stride = num_cols;
      break;
    case 0201:  // (C,B,R)
      order = Order::kColumnMajor;
      leading_dim_stride = batch_size * num_rows;
      batch_stride = num_rows;
      break;
    default:
      return Unimplemented("batch in most minor dimension");
  }

  if (batch_size == 1) {
    batch_stride = 0;
  }
  return MatrixLayout{se::gpu::MatrixLayout{shape.element_type(), num_rows,
                                            num_cols, order, batch_size,
                                            leading_dim_stride, batch_stride}};
}

/*static*/ absl::StatusOr<MatrixLayout> MatrixLayout::For(
    const Shape& shape, absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> row_dims, absl::Span<const int64_t> col_dims) {
  ABSL_ASSIGN_OR_RETURN(
      Shape batch_row_col_shape,
      GetBatchRowColumnShape(shape, batch_dims, row_dims, col_dims));
  return MatrixLayout::For(batch_row_col_shape);
}

/*static*/ absl::StatusOr<MatrixLayout> MatrixLayout::For(
    const Shape& shape, size_t lhs_num_batch_dims, size_t lhs_num_row_dims,
    size_t rhs_num_batch_dims, size_t rhs_num_col_dims) {
  size_t num_batch_dims = std::max(lhs_num_batch_dims, rhs_num_batch_dims);

  TF_RET_CHECK(shape.dimensions().size() ==
               num_batch_dims + lhs_num_row_dims + rhs_num_col_dims);

  std::vector<int64_t> dims(shape.dimensions().size());
  absl::c_iota(dims, 0);

  auto batch_dims = absl::Span<const int64_t>(dims).first(num_batch_dims);
  auto row_dims =
      absl::Span<const int64_t>(dims).subspan(num_batch_dims, lhs_num_row_dims);
  auto col_dims = absl::Span<const int64_t>(dims).last(rhs_num_col_dims);

  return MatrixLayout::For(shape, batch_dims, row_dims, col_dims);
}

namespace {
// Returns the relative order of 'dims' as indices from 0 to dims.size() - 1.
// Let 'indices' be the returned vector, then it holds that
// dims[indices[i - 1]] < dims[indices[i]] for 0 < i < dims.size()
std::vector<int64_t> NormalizedRelativeOrder(absl::Span<const int64_t> dims) {
  // Remap the dimensions to values between 0 and dims.size() - 1, keeping their
  // relative order the same.
  std::vector<int64_t> indices(dims.size());
  absl::c_iota(indices, 0);
  absl::c_sort(indices,
               [&](int64_t a, int64_t b) { return dims[a] < dims[b]; });
  return indices;
}
}  // namespace

absl::StatusOr<bool> CanFoldTransposeOperandIntoDot(const HloInstruction& dot,
                                                    int64_t operand_idx) {
  TF_RET_CHECK(dot.opcode() == HloOpcode::kDot);
  TF_RET_CHECK(dot.operand_count() > operand_idx);

  const HloInstruction& transpose = *dot.operand(operand_idx);
  TF_RET_CHECK(transpose.opcode() == HloOpcode::kTranspose);

  const DotDimensionNumbers& dot_dims = dot.dot_dimension_numbers();

  auto transposed = [&](const auto& dims) {
    std::vector<int64_t> transposed_dims;
    transposed_dims.reserve(dims.size());
    for (int64_t dim : dims) {
      transposed_dims.push_back(transpose.dimensions(dim));
    }
    return transposed_dims;
  };

  auto batch_dims = (operand_idx == 0) ? dot_dims.lhs_batch_dimensions()
                                       : dot_dims.rhs_batch_dimensions();
  auto contracting_dims = (operand_idx == 0)
                              ? dot_dims.lhs_contracting_dimensions()
                              : dot_dims.rhs_contracting_dimensions();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> non_contracting_dims,
      GetNonContractingDims(transpose.shape(), batch_dims, contracting_dims));

  // TransposeFolding assumes that folding the transpose into the dot operand
  // doesn't change the dot shape. This means that the non-contracting
  // dimensions of the dot operand need to keep their relative order.
  auto transposed_non_contracting_dims = transposed(non_contracting_dims);
  if (NormalizedRelativeOrder(non_contracting_dims) !=
      NormalizedRelativeOrder(transposed_non_contracting_dims)) {
    return false;
  }

  // If we're able to construct a valid `MatrixLayout` for the transposed
  // dimensions, then GeMM can support folding the transpose.
  return MatrixLayout::For(transpose.operand(0)->shape(),
                           transposed(batch_dims), transposed(contracting_dims),
                           transposed_non_contracting_dims)
      .ok();
}

/*static*/ absl::StatusOr<GemmConfig> GemmConfig::For(
    const Shape& lhs_shape, absl::Span<const int64_t> lhs_batch_dims,
    absl::Span<const int64_t> lhs_contracting_dims, const Shape& rhs_shape,
    absl::Span<const int64_t> rhs_batch_dims,
    absl::Span<const int64_t> rhs_contracting_dims, const Shape& output_shape,
    double alpha_real, double alpha_imag, double beta,
    PrecisionConfig::Algorithm precision_algorithm,
    std::optional<int64_t> algorithm, int64_t compute_precision, bool grad_x,
    bool grad_y, se::gpu::ScaleMode scale_mode,
    const se::GpuComputeCapability& gpu_version) {
  return GemmConfig::For(lhs_shape, lhs_batch_dims, lhs_contracting_dims,
                         rhs_shape, rhs_batch_dims, rhs_contracting_dims,
                         /*c_shape=*/output_shape, /*bias_shape_ptr=*/nullptr,
                         output_shape, alpha_real, alpha_imag, beta,
                         precision_algorithm, algorithm, compute_precision,
                         grad_x, grad_y, scale_mode, gpu_version);
}

/*static*/ absl::StatusOr<GemmConfig> GemmConfig::For(
    const Shape& lhs_shape, absl::Span<const int64_t> lhs_batch_dims,
    absl::Span<const int64_t> lhs_contracting_dims, const Shape& rhs_shape,
    absl::Span<const int64_t> rhs_batch_dims,
    absl::Span<const int64_t> rhs_contracting_dims, const Shape& c_shape,
    const Shape* bias_shape_ptr, const Shape& output_shape, double alpha_real,
    double alpha_imag, double beta,
    PrecisionConfig::Algorithm precision_algorithm,
    std::optional<int64_t> algorithm, int64_t compute_precision, bool grad_x,
    bool grad_y, se::gpu::ScaleMode scale_mode,
    const se::GpuComputeCapability& gpu_version) {
  absl::Span<const int64_t> lhs_col_dims = lhs_contracting_dims;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> lhs_row_dims,
      GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_col_dims));

  ABSL_ASSIGN_OR_RETURN(
      MatrixLayout lhs_layout,
      MatrixLayout::For(lhs_shape, lhs_batch_dims, lhs_row_dims, lhs_col_dims));

  absl::Span<const int64_t> rhs_row_dims = rhs_contracting_dims;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> rhs_col_dims,
      GetNonContractingDims(rhs_shape, rhs_batch_dims, rhs_row_dims));

  ABSL_ASSIGN_OR_RETURN(
      MatrixLayout rhs_layout,
      MatrixLayout::For(rhs_shape, rhs_batch_dims, rhs_row_dims, rhs_col_dims));

  int64_t num_batch_dims =
      std::max(lhs_batch_dims.size(), rhs_batch_dims.size());

  TF_RET_CHECK(output_shape.dimensions().size() ==
               num_batch_dims + lhs_row_dims.size() + rhs_col_dims.size());

  std::vector<int64_t> output_dims(output_shape.dimensions().size());
  absl::c_iota(output_dims, 0);

  auto output_batch_dims =
      absl::Span<const int64_t>(output_dims).first(num_batch_dims);
  auto output_row_dims = absl::Span<const int64_t>(output_dims)
                             .subspan(num_batch_dims, lhs_row_dims.size());
  auto output_col_dims =
      absl::Span<const int64_t>(output_dims).last(rhs_col_dims.size());

  ABSL_ASSIGN_OR_RETURN(MatrixLayout output_layout,
                   MatrixLayout::For(output_shape, output_batch_dims,
                                     output_row_dims, output_col_dims));
  Shape c_matrix_shape = c_shape;
  // hipBlasLt does not yet support the C matrix to be BF16 for fp8 matmul
  // with fp8 output. Thus only do this for CUDA side.
  if (gpu_version.IsCuda() &&
      primitive_util::IsF8Type(lhs_shape.element_type()) &&
      primitive_util::IsF8Type(output_shape.element_type()) && (beta == 0.0)) {
    // By default, if c is not present (i.e., beta is 0), c_shape will be the
    // output shape. cublasLT requires a valid c_shape to be passed, even if c
    // is not present, and normally setting it to the output shape is fine.
    // But for matmuls with FP8 inputs and outputs, C must instead have the
    // same dtype as the vector bias if present, and either BF16 or F16
    // otherwise. So we set the dtype of C here. hipBlasLt does not yet
    // support the C matrix to be BF16 for fp8 matmul with fp8 output. Thus
    // only do this for CUDA side.
    c_matrix_shape.set_element_type(
        bias_shape_ptr != nullptr ? bias_shape_ptr->element_type() : BF16);
  }

  ABSL_ASSIGN_OR_RETURN(MatrixLayout c_layout,
                   MatrixLayout::For(c_matrix_shape, output_batch_dims,
                                     output_row_dims, output_col_dims));

  // TODO(cjfj): We should also check that the batch, contracting and
  // non-contracting dimensions match in size and relative physical location.
  // TODO(philipphack): Check the remaining dimensions in the FP8 case once
  // cuBLASLt supports the NN configuration.
  if (lhs_shape.element_type() != F8E4M3FN &&
      lhs_shape.element_type() != F8E5M2) {
    TF_RET_CHECK(lhs_layout.num_cols == rhs_layout.num_rows);
    TF_RET_CHECK(output_layout.num_rows == lhs_layout.num_rows);
    TF_RET_CHECK(output_layout.num_cols == rhs_layout.num_cols);
  }
  TF_RET_CHECK(c_layout.num_rows == output_layout.num_rows);
  TF_RET_CHECK(c_layout.num_cols == output_layout.num_cols);
  TF_RET_CHECK((lhs_layout.batch_size == output_layout.batch_size) ||
               (lhs_layout.batch_size == 1));
  TF_RET_CHECK((rhs_layout.batch_size == output_layout.batch_size) ||
               (rhs_layout.batch_size == 1));

  switch (output_shape.element_type()) {
    case F8E4M3FN:
    case F8E5M2:
    case F8E4M3FNUZ:
    case F8E5M2FNUZ:
    case F16:
    case BF16:
    case F32:
    case F64:
      TF_RET_CHECK(alpha_imag == 0);
      break;
    case C64:
    case C128:
      break;
    case S32:
      TF_RET_CHECK(alpha_imag == 0);
      if (lhs_layout.dtype != PrimitiveType::S8 ||
          rhs_layout.dtype != PrimitiveType::S8) {
        return Internal(
            "For int32 gemm output only int8 input is supported, got input: "
            "%s, %s",
            primitive_util::LowercasePrimitiveTypeName(lhs_layout.dtype),
            primitive_util::LowercasePrimitiveTypeName(rhs_layout.dtype));
      }
      break;
    default:
      return Internal("Unexpected GEMM datatype: %s",
                      primitive_util::LowercasePrimitiveTypeName(
                          output_shape.element_type()));
  }

  return GemmConfig(se::gpu::GemmConfig{lhs_layout,
                                        rhs_layout,
                                        c_layout,
                                        output_layout,
                                        {alpha_real, alpha_imag},
                                        beta,
                                        compute_precision,
                                        precision_algorithm,
                                        algorithm,
                                        grad_x,
                                        grad_y,
                                        scale_mode});
}

namespace {

int64_t GetAlgorithm(const GemmBackendConfig& config) {
  if (config.algorithm_case() != GemmBackendConfig::ALGORITHM_NOT_SET) {
    return config.selected_algorithm();
  }
  return se::blas::kDefaultAlgorithm;
}

int64_t GetComputePrecision(const GemmBackendConfig& config) {
  int64_t precision = se::blas::kDefaultComputePrecision;
  for (int operand_precision : config.precision_config().operand_precision()) {
    precision = std::max(precision, static_cast<int64_t>(operand_precision));
  }
  return precision;
}

const Shape& GetOutputShape(const HloInstruction* gemm) {
  return gemm->shape().IsTuple() ? gemm->shape().tuple_shapes(0)
                                 : gemm->shape();
}

int64_t GetLeadingDim(const MatrixLayout& layout, int64_t row_dim,
                      int64_t col_dim) {
  return layout.order == se::gpu::MatrixLayout::Order::kColumnMajor ? col_dim
                                                                    : row_dim;
}

}  // namespace

/*static*/ absl::StatusOr<GemmConfig> GemmConfig::For(
    const HloInstruction* gemm, const se::GpuComputeCapability& gpu_version) {
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                   gemm->backend_config<GpuBackendConfig>());
  return For(gemm, gpu_config.gemm_backend_config(), gpu_version);
}

/*static*/ absl::StatusOr<GemmConfig> GemmConfig::For(
    const HloInstruction* gemm, const GemmBackendConfig& config,
    const se::GpuComputeCapability& gpu_version) {
  const Shape& lhs_shape = gemm->operand(0)->shape();
  const Shape& rhs_shape = gemm->operand(1)->shape();
  const DotDimensionNumbers& dot_dims = config.dot_dimension_numbers();
  const Shape& output_shape = GetOutputShape(gemm);

  bool has_matrix_bias = config.beta() != 0.;
  Shape c_shape = has_matrix_bias ? gemm->operand(2)->shape() : output_shape;

  std::optional<Shape> vector_bias_shape;
  ABSL_ASSIGN_OR_RETURN(
      bool has_vector_bias,
      xla::gpu::gpublas_lt::EpilogueAddsVectorBias(config.epilogue()));
  if (has_vector_bias) {
    int vector_bias_index = has_matrix_bias ? 3 : 2;
    if (primitive_util::IsF8Type(lhs_shape.element_type())) {
      // FP8 gemms have 2 scales as inputs which come before the vector bias.
      vector_bias_index += 2;
    }
    vector_bias_shape = gemm->operand(vector_bias_index)->shape();
  }

  bool grad_x = gemm->get_frontend_attribute("grad_x") == "true";
  bool grad_y = gemm->get_frontend_attribute("grad_y") == "true";

  absl::StatusOr<GemmConfig> gemm_config = GemmConfig::For(
      lhs_shape, dot_dims.lhs_batch_dimensions(),
      dot_dims.lhs_contracting_dimensions(), rhs_shape,
      dot_dims.rhs_batch_dimensions(), dot_dims.rhs_contracting_dimensions(),
      /*c_shape=*/c_shape,
      /*bias_shape_ptr=*/
      vector_bias_shape ? &vector_bias_shape.value() : nullptr, output_shape,
      config.alpha_real(), config.alpha_imag(), config.beta(),
      config.precision_config().algorithm(), GetAlgorithm(config),
      GetComputePrecision(config), grad_x, grad_y,
      static_cast<se::gpu::ScaleMode>(config.scale_mode()), gpu_version);
  if (gemm_config.ok()) {
    gemm_config->has_d_scale = config.has_d_scale();
  }
  return gemm_config;
}

/*static*/ absl::StatusOr<GroupedGemmConfig> GroupedGemmConfig::For(
    const Shape& lhs_shape, absl::Span<const int64_t> lhs_batch_dims,
    absl::Span<const int64_t> lhs_contracting_dims,
    int64_t lhs_ragged_dimension, const Shape& rhs_shape,
    absl::Span<const int64_t> rhs_batch_dims,
    absl::Span<const int64_t> rhs_contracting_dims,
    absl::Span<const int64_t> rhs_group_dimensions, const Shape& c_shape,
    const Shape& output_shape, double alpha_real, double alpha_imag,
    double beta, PrecisionConfig::Algorithm precision_algorithm,
    std::optional<int64_t> algorithm, int64_t compute_precision,
    uint64_t group_count, const se::GpuComputeCapability& gpu_version) {
  se::gpu::RaggedDotMode ragged_mode =
      se::gpu::RaggedDotMode::kRaggedNonContracting;
  if (absl::c_linear_search(lhs_batch_dims, lhs_ragged_dimension)) {
    ragged_mode = se::gpu::RaggedDotMode::kRaggedBatch;
  } else if (absl::c_linear_search(lhs_contracting_dims,
                                   lhs_ragged_dimension)) {
    ragged_mode = se::gpu::RaggedDotMode::kRaggedContracting;
  }

  absl::Span<const int64_t> lhs_col_dims = lhs_contracting_dims;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> lhs_row_dims,
      GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_col_dims));

  ABSL_ASSIGN_OR_RETURN(
      MatrixLayout lhs_layout,
      MatrixLayout::For(lhs_shape, lhs_batch_dims, lhs_row_dims, lhs_col_dims));

  // The group dimension is assimilated to a batch dim for layout definition
  std::vector<int64_t> rhs_batch_group_dims(rhs_batch_dims.begin(),
                                            rhs_batch_dims.end());
  rhs_batch_group_dims.insert(rhs_batch_group_dims.end(),
                              rhs_group_dimensions.begin(),
                              rhs_group_dimensions.end());
  absl::Span<const int64_t> rhs_row_dims = rhs_contracting_dims;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> rhs_col_dims,
      GetNonContractingDims(rhs_shape, rhs_batch_group_dims, rhs_row_dims));
  ABSL_ASSIGN_OR_RETURN(MatrixLayout rhs_layout,
                   MatrixLayout::For(rhs_shape, rhs_batch_group_dims,
                                     rhs_row_dims, rhs_col_dims));
  uint64_t num_batch_dims =
      std::max(lhs_batch_dims.size(), rhs_batch_dims.size());

  if (ragged_mode == se::gpu::RaggedDotMode::kRaggedContracting) {
    num_batch_dims += 1;
  }

  TF_RET_CHECK(output_shape.dimensions().size() ==
               num_batch_dims + lhs_row_dims.size() + rhs_col_dims.size());

  std::vector<int64_t> output_dims(output_shape.dimensions().size());
  absl::c_iota(output_dims, 0);

  auto output_batch_dims =
      absl::Span<const int64_t>(output_dims).first(num_batch_dims);
  auto output_row_dims = absl::Span<const int64_t>(output_dims)
                             .subspan(num_batch_dims, lhs_row_dims.size());
  auto output_col_dims =
      absl::Span<const int64_t>(output_dims).last(rhs_col_dims.size());
  ABSL_ASSIGN_OR_RETURN(MatrixLayout output_layout,
                   MatrixLayout::For(output_shape, output_batch_dims,
                                     output_row_dims, output_col_dims));

  // Create C layout to properly calculate c_stride_ragged_dim
  ABSL_ASSIGN_OR_RETURN(MatrixLayout c_layout,
                   MatrixLayout::For(c_shape, output_batch_dims,
                                     output_row_dims, output_col_dims));

  if (lhs_row_dims.size() != 1) {
    return Internal("A single non-contracting dimension is expected for lhs");
  }
  if (rhs_col_dims.size() != 1) {
    return Internal("A single non-contracting dimension is expected for rhs");
  }

  if (lhs_batch_dims.size() > 1) {
    return Internal("A single batch dimension is expected");
  }

  if ((ragged_mode == se::gpu::RaggedDotMode::kRaggedNonContracting) &&
      (rhs_group_dimensions.size() != 1)) {
    return Internal(
        "A single group dimension is expected for rhs when the ragged "
        "dimension is in the non-contracting dimension.");
  }
  if ((ragged_mode != se::gpu::RaggedDotMode::kRaggedNonContracting) &&
      !rhs_group_dimensions.empty()) {
    return Internal(
        "No group dimension is expected for rhs when the ragged dimension is "
        "in the contracting or the batch dimensions.");
  }

  uint64_t m = lhs_shape.dimensions(lhs_row_dims[0]);
  uint64_t k = lhs_shape.dimensions(lhs_col_dims[0]);
  uint64_t n = rhs_shape.dimensions(rhs_col_dims[0]);
  int64_t leading_dim_a =
      GetLeadingDim(lhs_layout, lhs_row_dims[0], lhs_col_dims[0]);
  int64_t leading_dim_b =
      GetLeadingDim(rhs_layout, rhs_row_dims[0], rhs_col_dims[0]);

  uint64_t batch_count = lhs_layout.batch_size;
  int64_t input_stride_ragged_dim = (lhs_ragged_dimension == leading_dim_a)
                                        ? lhs_layout.leading_dim_stride
                                        : 1;
  if (ragged_mode == se::gpu::RaggedDotMode::kRaggedBatch) {
    input_stride_ragged_dim = m * k;
  }

  absl::Span<const int64_t> rhs_minor_to_major =
      rhs_shape.layout().minor_to_major();
  int64_t input_stride_group_dim = 1;
  for (auto dim : rhs_minor_to_major) {
    if (dim == rhs_group_dimensions.back()) {
      break;
    }
    input_stride_group_dim *= rhs_shape.dimensions(dim);
  }
  if (ragged_mode == se::gpu::RaggedDotMode::kRaggedContracting) {
    input_stride_group_dim = (rhs_contracting_dims.back() == leading_dim_b)
                                 ? rhs_layout.leading_dim_stride
                                 : 1;
  }

  auto compute_ragged_dim_stride = [&](const Shape& shape,
                                       const MatrixLayout& layout) -> int64_t {
    switch (ragged_mode) {
      case se::gpu::RaggedDotMode::kRaggedNonContracting: {
        int64_t leading_dim =
            GetLeadingDim(layout, output_row_dims[0], output_col_dims[0]);
        if ((lhs_ragged_dimension == leading_dim) ||
            (lhs_layout.order == se::gpu::MatrixLayout::Order::kColumnMajor)) {
          return layout.leading_dim_stride;
        }
        return 1;
      }
      case se::gpu::RaggedDotMode::kRaggedBatch:
        return static_cast<int64_t>(m * n);
      case se::gpu::RaggedDotMode::kRaggedContracting: {
        int64_t stride = 1;
        for (int64_t dim : shape.layout().minor_to_major()) {
          // The group dimension is always the outer dim (dim 0) for C/D.
          if (dim == 0) {
            break;
          }
          stride *= shape.dimensions(dim);
        }
        return stride;
      }
    }
    LOG(FATAL) << "Unexpected RaggedDotMode: " << static_cast<int>(ragged_mode);
  };

  int64_t output_stride_ragged_dim =
      compute_ragged_dim_stride(output_shape, output_layout);
  int64_t c_stride_ragged_dim = compute_ragged_dim_stride(c_shape, c_layout);

  ABSL_ASSIGN_OR_RETURN(se::blas::DataType type_a,
                   se::gpu::AsBlasDataType(lhs_shape.element_type()));
  ABSL_ASSIGN_OR_RETURN(se::blas::DataType type_b,
                   se::gpu::AsBlasDataType(rhs_shape.element_type()));
  ABSL_ASSIGN_OR_RETURN(se::blas::DataType type_c,
                   se::gpu::AsBlasDataType(output_shape.element_type()));
  ABSL_ASSIGN_OR_RETURN(se::blas::DataType type_d,
                   se::gpu::AsBlasDataType(output_shape.element_type()));
  ABSL_ASSIGN_OR_RETURN(
      se::blas::ComputationType compute_type,
      se::gpu::GetBlasComputationType(
          precision_algorithm, lhs_shape.element_type(),
          output_shape.element_type(), compute_precision, gpu_version));

  bool must_swap_operands =
      MakeOutputColumnMajor(lhs_layout, rhs_layout, output_layout, &c_layout);

  auto trans_a = lhs_layout.transpose, trans_b = rhs_layout.transpose;
  if (lhs_layout.order == gpu::MatrixLayout::Order::kRowMajor) {
    trans_a = se::blas::Transpose::kTranspose;
    lhs_layout.Transpose();
  }
  if (rhs_layout.order == gpu::MatrixLayout::Order::kRowMajor) {
    trans_b = se::blas::Transpose::kTranspose;
    rhs_layout.Transpose();
  }

  if (must_swap_operands) {
    std::swap(type_a, type_b);
    std::swap(m, n);
  }

  return GroupedGemmConfig(
      se::gpu::GroupedGemmConfig{m,
                                 n,
                                 k,
                                 batch_count,
                                 group_count,
                                 lhs_layout.leading_dim_stride,
                                 rhs_layout.leading_dim_stride,
                                 c_layout.leading_dim_stride,
                                 output_layout.leading_dim_stride,
                                 trans_a,
                                 trans_b,
                                 must_swap_operands,
                                 {alpha_real, alpha_imag},
                                 beta,
                                 type_a,
                                 type_b,
                                 type_c,
                                 type_d,
                                 input_stride_ragged_dim,
                                 input_stride_group_dim,
                                 c_stride_ragged_dim,
                                 output_stride_ragged_dim,
                                 precision_algorithm,
                                 compute_precision,
                                 ragged_mode,
                                 compute_type});
}

/*static*/ absl::StatusOr<GroupedGemmConfig> GroupedGemmConfig::For(
    const HloInstruction* grouped_gemm,
    const se::GpuComputeCapability& gpu_version) {
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                   grouped_gemm->backend_config<GpuBackendConfig>());
  return For(grouped_gemm, gpu_config.grouped_gemm_backend_config(),
             gpu_version);
}

/*static*/ absl::StatusOr<GroupedGemmConfig> GroupedGemmConfig::For(
    const HloInstruction* grouped_gemm, const GroupedGemmBackendConfig& config,
    const se::GpuComputeCapability& gpu_version) {
  const GemmBackendConfig& gemm_config = config.gemm_backend_config();
  const Shape& lhs_shape = grouped_gemm->operand(0)->shape();
  const Shape& rhs_shape = grouped_gemm->operand(1)->shape();
  const Shape& group_shape = grouped_gemm->operand(2)->shape();
  const RaggedDotDimensionNumbers& ragged_dot_config =
      config.ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims =
      ragged_dot_config.dot_dimension_numbers();
  const Shape& output_shape = GetOutputShape(grouped_gemm);

  // Determine C shape based on whether there's a matrix bias
  bool has_matrix_bias = gemm_config.beta() != 0.;
  Shape c_shape =
      has_matrix_bias ? grouped_gemm->operand(3)->shape() : output_shape;

  uint64_t group_count =
      group_shape.dimensions(group_shape.dimensions().size() - 1);

  return GroupedGemmConfig::For(
      lhs_shape, dot_dims.lhs_batch_dimensions(),
      dot_dims.lhs_contracting_dimensions(),
      // lhs_ragged_dimension (expected a single ragged dim)
      ragged_dot_config.lhs_ragged_dimensions()[0], rhs_shape,
      dot_dims.rhs_batch_dimensions(), dot_dims.rhs_contracting_dimensions(),
      ragged_dot_config.rhs_group_dimensions(), c_shape, output_shape,
      gemm_config.alpha_real(), gemm_config.alpha_imag(), gemm_config.beta(),
      gemm_config.precision_config().algorithm(), GetAlgorithm(gemm_config),
      GetComputePrecision(gemm_config), group_count, gpu_version);
}

absl::StatusOr<GemmConfig::DescriptorsTuple> GemmConfig::GetMatrixDescriptors(
    se::DeviceAddressBase lhs_buf, se::DeviceAddressBase rhs_buf,
    se::DeviceAddressBase out_buf,
    const se::GpuComputeCapability& gpu_version) const {
  auto create_matrix_desc = [](const se::gpu::MatrixLayout& layout,
                               se::DeviceAddressBase data)
      -> absl::StatusOr<se::gpu::MatrixDescriptor> {
    ABSL_ASSIGN_OR_RETURN(se::blas::DataType type,
                     se::gpu::AsBlasDataType(layout.dtype));
    return se::gpu::MatrixDescriptor{
        data, layout.leading_dim_stride, layout.batch_stride, type,
        // BLAS is column-major by default.
        (layout.order == se::gpu::MatrixLayout::Order::kColumnMajor
             ? se::blas::Transpose::kNoTranspose
             : se::blas::Transpose::kTranspose)};
  };
  // TODO: make a local copy to prevent modification of layouts,
  // but maybe we can modify them once instead during creation ?
  se::gpu::MatrixLayout lhs = lhs_layout, rhs = rhs_layout, out = output_layout;

  bool must_swap_operands = MakeOutputColumnMajor(lhs, rhs, out);
  if (must_swap_operands) {
    std::swap(lhs_buf, rhs_buf);
  }

  ABSL_ASSIGN_OR_RETURN(se::gpu::OutputMatrixDescriptor out_desc,
                   create_matrix_desc(out, out_buf));
  out_desc.batch_size = out.batch_size;
  out_desc.m = out.num_rows;
  out_desc.n = out.num_cols;
  out_desc.k = lhs.num_cols;
  // TODO(tdanyluk): Investigate why don't we use the actual precision (and
  // algorithm) here? Why do we use the default?
  ABSL_ASSIGN_OR_RETURN(out_desc.compute_type,
                   se::gpu::GetBlasComputationType(
                       PrecisionConfig::ALG_UNSET, lhs.dtype, out.dtype,
                       se::blas::kDefaultComputePrecision, gpu_version));

  ABSL_ASSIGN_OR_RETURN(se::gpu::MatrixDescriptor lhs_desc,
                   create_matrix_desc(lhs, lhs_buf));
  ABSL_ASSIGN_OR_RETURN(se::gpu::MatrixDescriptor rhs_desc,
                   create_matrix_desc(rhs, rhs_buf));

  return DescriptorsTuple{lhs_desc, rhs_desc, out_desc, must_swap_operands};
}

namespace gpublas_lt {

absl::StatusOr<bool> EpilogueAddsVectorBias(
    GemmBackendConfig_Epilogue epilogue) {
  switch (epilogue) {
    case GemmBackendConfig::DEFAULT:
    case GemmBackendConfig::RELU:
    case GemmBackendConfig::GELU:
    case GemmBackendConfig::GELU_AUX:
    case GemmBackendConfig::SILU:
      return false;
    case GemmBackendConfig::BIAS:
    case GemmBackendConfig::BIAS_RELU:
    case GemmBackendConfig::BIAS_GELU:
    case GemmBackendConfig::BIAS_GELU_AUX:
    case GemmBackendConfig::BIAS_SILU:
      return true;
    default:
      return Internal("Unknown Epilogue.");
  }
}

absl::StatusOr<bool> EpilogueHasAuxiliaryOutput(
    GemmBackendConfig_Epilogue epilogue) {
  switch (epilogue) {
    case GemmBackendConfig::DEFAULT:
    case GemmBackendConfig::RELU:
    case GemmBackendConfig::GELU:
    case GemmBackendConfig::BIAS:
    case GemmBackendConfig::BIAS_RELU:
    case GemmBackendConfig::BIAS_GELU:
    case GemmBackendConfig::SILU:
    case GemmBackendConfig::BIAS_SILU:
      return false;
    case GemmBackendConfig::GELU_AUX:
    case GemmBackendConfig::BIAS_GELU_AUX:
      return true;
    default:
      return Internal("Unknown Epilogue.");
  }
}

absl::StatusOr<se::gpu::BlasLt::Epilogue> AsBlasLtEpilogue(
    GemmBackendConfig_Epilogue epilogue) {
  switch (epilogue) {
    case GemmBackendConfig::DEFAULT:
      return se::gpu::BlasLt::Epilogue::kDefault;
    case GemmBackendConfig::RELU:
      return se::gpu::BlasLt::Epilogue::kReLU;
    case GemmBackendConfig::GELU:
      return se::gpu::BlasLt::Epilogue::kGELU;
    case GemmBackendConfig::GELU_AUX:
      return se::gpu::BlasLt::Epilogue::kGELUWithAux;
    case GemmBackendConfig::SILU:
      return se::gpu::BlasLt::Epilogue::kSILU;
    case GemmBackendConfig::BIAS:
      return se::gpu::BlasLt::Epilogue::kBias;
    case GemmBackendConfig::BIAS_RELU:
      return se::gpu::BlasLt::Epilogue::kBiasThenReLU;
    case GemmBackendConfig::BIAS_GELU:
      return se::gpu::BlasLt::Epilogue::kBiasThenGELU;
    case GemmBackendConfig::BIAS_GELU_AUX:
      return se::gpu::BlasLt::Epilogue::kBiasThenGELUWithAux;
    case GemmBackendConfig::BIAS_SILU:
      return se::gpu::BlasLt::Epilogue::kBiasThenSILU;
    default:
      return Internal("unexpected epilogue value");
  }
}

}  // namespace gpublas_lt

}  // namespace gpu
}  // namespace xla
