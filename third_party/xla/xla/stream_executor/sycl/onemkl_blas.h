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

#ifndef XLA_STREAM_EXECUTOR_SYCL_ONEMKL_BLAS_H_
#define XLA_STREAM_EXECUTOR_SYCL_ONEMKL_BLAS_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "oneapi/mkl.hpp"
#include "absl/base/casts.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/onemkl_util.h"

namespace stream_executor::sycl {

// Helper functions transforming blas arguments into oneMKL arguments.
inline oneapi::mkl::uplo ToMklUpperLower(blas::UpperLower uplo) {
  return (uplo == blas::UpperLower::kUpper) ? oneapi::mkl::uplo::upper
                                            : oneapi::mkl::uplo::lower;
}

inline oneapi::mkl::diag ToMklDiagonal(blas::Diagonal diag) {
  return (diag == blas::Diagonal::kUnit) ? oneapi::mkl::diag::unit
                                         : oneapi::mkl::diag::nonunit;
}

inline oneapi::mkl::side ToMklSide(blas::Side side) {
  return (side == blas::Side::kLeft) ? oneapi::mkl::side::left
                                     : oneapi::mkl::side::right;
}

inline oneapi::mkl::transpose ToMklTranspose(blas::Transpose trans) {
  if (trans == blas::Transpose::kTranspose)
    return oneapi::mkl::transpose::trans;
  else if (trans == blas::Transpose::kNoTranspose)
    return oneapi::mkl::transpose::nontrans;
  else
    return oneapi::mkl::transpose::conjtrans;
}

template <typename CType>
absl::Status ComplexMatmulImpl(const gpu::GemmConfig& config, Stream* stream,
                               const gpu::BlasLt::MemoryArgs& args) {
  gpu::MatrixLayout lhs_layout = config.lhs_layout;
  gpu::MatrixLayout rhs_layout = config.rhs_layout;
  gpu::MatrixLayout out_layout = config.output_layout;
  gpu::MatrixLayout c_layout = config.c_layout;
  // cublasLt matmul requires batch sizes to be equal. If only one operand has a
  // batch, the other will be broadcast (as its batch_stride == 0).
  size_t batch_size = std::max(lhs_layout.batch_size, rhs_layout.batch_size);
  lhs_layout.batch_size = batch_size;
  rhs_layout.batch_size = batch_size;

  DeviceAddressBase a_buf = args.a;
  DeviceAddressBase b_buf = args.b;

  // oneMKL default is column major
  bool must_swap_operands =
      gpu::MakeOutputColumnMajor(lhs_layout, rhs_layout, out_layout, &c_layout);
  if (must_swap_operands) {
    std::swap(a_buf, b_buf);
  }

  auto trans_a = (lhs_layout.order == gpu::MatrixLayout::Order::kColumnMajor
                      ? blas::Transpose::kNoTranspose
                      : blas::Transpose::kTranspose);
  auto trans_b = (rhs_layout.order == gpu::MatrixLayout::Order::kColumnMajor
                      ? blas::Transpose::kNoTranspose
                      : blas::Transpose::kTranspose);
  const uint64_t m = out_layout.num_rows;
  const uint64_t n = out_layout.num_cols;
  const uint64_t k = lhs_layout.num_cols;
  const int lda = static_cast<int>(lhs_layout.leading_dim_stride);
  const int ldb = static_cast<int>(rhs_layout.leading_dim_stride);
  const int ldc = static_cast<int>(out_layout.leading_dim_stride);

  // oneMKL overwrites the buffer c with the results. If c and d are not the
  // same, initialize d with c. Initialization is not needed if beta == 0.0
  DeviceAddressBase out_buf = args.d;
  if (config.beta != 0.0 && args.c.opaque() != args.d.opaque()) {
    ABSL_RETURN_IF_ERROR(stream->Memcpy(&out_buf, args.c, out_buf.size()));
  }
  ::sycl::queue* stream_queue =
      absl::bit_cast<::sycl::queue*>(stream->platform_specific_handle().stream);

  auto a = reinterpret_cast<const CType*>(a_buf.opaque());
  auto b = reinterpret_cast<const CType*>(b_buf.opaque());
  auto c = reinterpret_cast<CType*>(out_buf.opaque());
  CType alpha(config.alpha.real(), config.alpha.imag());
  CType beta(config.beta);
  absl::StatusOr<::sycl::event> status =
      (batch_size != 1) ? ExecMklFunc([&] {
        return oneapi::mkl::blas::gemm_batch(
            *stream_queue, ToMklTranspose(trans_a), ToMklTranspose(trans_b), m,
            n, k, alpha, a, lda, lhs_layout.batch_stride, b, ldb,
            rhs_layout.batch_stride, beta, c, ldc, out_layout.batch_stride,
            batch_size);
      })
                        : ExecMklFunc([&] {
                            return oneapi::mkl::blas::gemm(
                                *stream_queue, ToMklTranspose(trans_a),
                                ToMklTranspose(trans_b), m, n, k, alpha, a, lda,
                                b, ldb, beta, c, ldc);
                          });
  return status.status();
}

inline ::sycl::queue* GetValidatedTrsmQueue(Stream* stream, uint64_t m,
                                            uint64_t n,
                                            absl::string_view fn_name) {
  if (stream == nullptr) {
    LOG(ERROR) << fn_name << ": stream must not be null";
    return nullptr;
  }
  if (m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    LOG(ERROR) << fn_name << ": matrix dimensions (" << m << ", " << n
               << ") do not fit in int64_t";
    return nullptr;
  }
  ::sycl::queue* stream_queue =
      absl::bit_cast<::sycl::queue*>(stream->platform_specific_handle().stream);
  if (stream_queue == nullptr) {
    LOG(ERROR) << fn_name << ": stream has no SYCL queue";
    return nullptr;
  }
  return stream_queue;
}

template <typename T>
bool TrsmImpl(Stream* stream, blas::Side side, blas::UpperLower uplo,
              blas::Transpose trans, blas::Diagonal diag, uint64_t m,
              uint64_t n, T alpha, const T* a, int lda, T* b, int ldb) {
  ::sycl::queue* stream_queue =
      GetValidatedTrsmQueue(stream, m, n, "DoBlasTrsm");
  if (stream_queue == nullptr) {
    return false;
  }
  absl::StatusOr<::sycl::event> status = ExecMklFunc([&] {
    return oneapi::mkl::blas::trsm(
        *stream_queue, ToMklSide(side), ToMklUpperLower(uplo),
        ToMklTranspose(trans), ToMklDiagonal(diag), static_cast<int64_t>(m),
        static_cast<int64_t>(n), alpha, a, lda, b, ldb);
  });
  if (status.ok()) return true;
  LOG(ERROR) << status.status();
  return false;
}

template <typename T>
bool TrsmBatchImpl(Stream* stream, blas::Side side, blas::UpperLower uplo,
                   blas::Transpose trans, blas::Diagonal diag, uint64_t m,
                   uint64_t n, T alpha, const T** a, int lda, T** b, int ldb,
                   int batch_count) {
  ::sycl::queue* stream_queue =
      GetValidatedTrsmQueue(stream, m, n, "DoBlasTrsmBatched");
  if (stream_queue == nullptr) {
    return false;
  }
  oneapi::mkl::side mkl_side = ToMklSide(side);
  oneapi::mkl::uplo mkl_uplo = ToMklUpperLower(uplo);
  oneapi::mkl::transpose mkl_trans = ToMklTranspose(trans);
  oneapi::mkl::diag mkl_diag = ToMklDiagonal(diag);
  int64_t m_i64 = static_cast<int64_t>(m);
  int64_t n_i64 = static_cast<int64_t>(n);
  int64_t lda_i64 = lda;
  int64_t ldb_i64 = ldb;
  int64_t batch_size = batch_count;
  // Use Trsm_batch Group API with group_count=1 and group_size=batch_size.
  absl::StatusOr<::sycl::event> status = ExecMklFunc([&] {
    return oneapi::mkl::blas::trsm_batch(
        *stream_queue, &mkl_side, &mkl_uplo, &mkl_trans, &mkl_diag, &m_i64,
        &n_i64, &alpha, a, &lda_i64, b, &ldb_i64, 1, &batch_size);
  });
  if (status.ok()) return true;
  LOG(ERROR) << status.status();
  return false;
}

}  // namespace stream_executor::sycl
#endif  // XLA_STREAM_EXECUTOR_SYCL_ONEMKL_BLAS_H_
