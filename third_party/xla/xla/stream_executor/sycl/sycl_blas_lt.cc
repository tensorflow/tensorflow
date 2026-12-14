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

#include "xla/stream_executor/sycl/sycl_blas_lt.h"

#include <complex>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>  // NOLINT

#include "oneapi/mkl.hpp"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/gpu_helpers.h"
#include "xla/stream_executor/platform/initialize.h"
#include "xla/stream_executor/plugin_registry.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/sycl/onemkl_blas.h"
#include "xla/stream_executor/sycl/onemkl_util.h"
#include "xla/stream_executor/sycl/sycl_matmul_utils.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"

namespace stream_executor {
namespace sycl {
absl::Status BlasLt::Init() { return absl::OkStatus(); }

auto BlasLt::GetMatmulPlan(const gpu::GemmConfig& config,
                           Epilogue epilogue) const
    -> absl::StatusOr<MatmulPlanPtr> {
  TF_RET_CHECK(epilogue == Epilogue::kDefault ||
               (config.output_layout.dtype != xla::C64 &&
                config.output_layout.dtype != xla::C128))
      << "Got epilogue=" << static_cast<int>(epilogue)
      << " epiloges are not supported for complex type";
  absl::MutexLock lock(&mu_);
  if (config.output_layout.dtype == xla::C64 ||
      config.output_layout.dtype == xla::C128) {
    return std::make_unique<MatmulPlan::OneMklMatmulPlan>(config);
  } else {
    return std::make_unique<MatmulPlan>(config, epilogue);
  }
}

absl::Status BlasLt::MatmulPlan::ExecuteOnStream(
    Stream* stream, const gpu::BlasLt::MemoryArgs& args,
    blas::ProfileResult* profile_result) const {
  absl::MutexLock lock(&mu_);
  ABSL_ASSIGN_OR_RETURN(auto epilogue, sycl_gemm::AsSYCLEpilogue(epilogue_));
  if (!algorithm_) {
    return absl::InvalidArgumentError("Algorithm not set");
  }
  int64_t algorithm = std::any_cast<int64_t>(algorithm_->opaque_algo);
  absl::Status status =
      RunGemm(config_,
              args.a,          // se::DeviceAddressBase lhs
              args.b,          // se::DeviceAddressBase rhs
              args.c,          // se::DeviceAddressBase c
              args.d,          // se::DeviceAddressBase output
              args.bias,       // se::DeviceAddressBase bias
              args.workspace,  // se::DeviceAddressBase workspace
              stream, epilogue, algorithm, args.scratch_allocator);
  return status;
}

auto BlasLt::MatmulPlan::GetAlgorithms(size_t max_algorithm_count,
                                       size_t max_workspace_size) const
    -> absl::StatusOr<std::vector<MatmulAlgorithm>> {
  absl::MutexLock lock(&mu_);
  std::vector<MatmulAlgorithm> algorithms;
  algorithms.push_back({/*opaque_algo*/ kOneDnnGemm, /*workspace_size*/ 0});
  return std::move(algorithms);
}

absl::Status BlasLt::MatmulPlan::OneMklMatmulPlan::ExecuteOnStream(
    Stream* stream, const gpu::BlasLt::MemoryArgs& args,
    blas::ProfileResult* profile_result) const {
  gpu::MatrixLayout out = config_.output_layout;
  ABSL_ASSIGN_OR_RETURN(blas::DataType out_dtype, gpu::AsBlasDataType(out.dtype));
  TF_RET_CHECK(out_dtype == blas::DataType::kComplexDouble ||
               out_dtype == blas::DataType::kComplexFloat)
      << "Invalid type, expecting complex data type.";
  gpu::MatrixLayout lhs = config_.lhs_layout;
  gpu::MatrixLayout rhs = config_.rhs_layout;
  ABSL_ASSIGN_OR_RETURN(blas::DataType lhs_dtype, gpu::AsBlasDataType(lhs.dtype));
  ABSL_ASSIGN_OR_RETURN(blas::DataType rhs_dtype, gpu::AsBlasDataType(rhs.dtype));
  TF_RET_CHECK(out_dtype == lhs_dtype && out_dtype == rhs_dtype)
      << "Output datatype must match input data types.";
  return (out_dtype == blas::DataType::kComplexDouble)
             ? ComplexMatmulImpl<std::complex<double>>(config_, stream, args)
             : ComplexMatmulImpl<std::complex<float>>(config_, stream, args);
}

SyclBlasSupport::SyclBlasSupport(StreamExecutor* parent) : blas_lt_(parent) {}

SyclBlasSupport::~SyclBlasSupport() {}

namespace {

// Multiplies every element of the vector x by alpha on the stream's SYCL
// queue. The scaling factor has its own template parameter because a complex
// vector can be scaled by either a complex or a real number.
template <typename ScalarT, typename T>
bool ScalImpl(Stream* stream, uint64_t elem_count, ScalarT alpha,
              DeviceAddress<T>* x, int incx) {
  if (stream == nullptr || x == nullptr) {
    LOG(ERROR) << "DoBlasScal: stream and x must not be null";
    return false;
  }
  if (elem_count == 0) {
    return true;
  }
  // oneMKL takes the element count as a signed 64-bit integer.
  if (elem_count >
      static_cast<uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    LOG(ERROR) << "DoBlasScal: elem_count " << elem_count
               << " does not fit in int64_t";
    return false;
  }
  auto* stream_queue =
      static_cast<::sycl::queue*>(stream->platform_specific_handle().stream);
  if (stream_queue == nullptr) {
    LOG(ERROR) << "DoBlasScal: stream has no SYCL queue";
    return false;
  }
  absl::StatusOr<::sycl::event> status = ExecMklFunc([&] {
    return oneapi::mkl::blas::scal(*stream_queue,
                                   static_cast<std::int64_t>(elem_count), alpha,
                                   gpu::GpuMemoryMutable(x), incx);
  });
  if (status.ok()) {
    return true;
  }
  LOG(ERROR) << status.status();
  return false;
}

template <typename T>
bool DoTrsm(Stream* stream, blas::Side side, blas::UpperLower uplo,
            blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
            T alpha, const DeviceAddress<T>& a, int lda, DeviceAddress<T>* b,
            int ldb) {
  if (b == nullptr) {
    LOG(ERROR) << "DoBlasTrsm: b must not be null";
    return false;
  }
  return TrsmImpl(stream, side, uplo, transa, diag, m, n, alpha,
                  gpu::GpuMemory(a), lda, gpu::GpuMemoryMutable(b), ldb);
}

template <typename T>
bool DoTrsmBatched(Stream* stream, blas::Side side, blas::UpperLower uplo,
                   blas::Transpose transa, blas::Diagonal diag, uint64_t m,
                   uint64_t n, T alpha, const DeviceAddress<T*>& as, int lda,
                   DeviceAddress<T*>* bs, int ldb, int batch_count) {
  if (bs == nullptr) {
    LOG(ERROR) << "DoBlasTrsmBatched: bs must not be null";
    return false;
  }
  return TrsmBatchImpl(stream, side, uplo, transa, diag, m, n, alpha,
                       static_cast<const T**>(as.opaque()), lda,
                       gpu::GpuMemoryMutable(bs), ldb, batch_count);
}

}  // namespace

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 float alpha, DeviceAddress<float>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 double alpha, DeviceAddress<double>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 float alpha,
                                 DeviceAddress<std::complex<float>>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 double alpha,
                                 DeviceAddress<std::complex<double>>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 std::complex<float> alpha,
                                 DeviceAddress<std::complex<float>>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::DoBlasScal(Stream* stream, uint64_t elem_count,
                                 std::complex<double> alpha,
                                 DeviceAddress<std::complex<double>>* x,
                                 int incx) {
  return ScalImpl(stream, elem_count, alpha, x, incx);
}

bool SyclBlasSupport::Init() { return true; }

bool SyclBlasSupport::DoBlasTrsm(Stream* stream, blas::Side side,
                                 blas::UpperLower uplo, blas::Transpose transa,
                                 blas::Diagonal diag, uint64_t m, uint64_t n,
                                 float alpha, const DeviceAddress<float>& a,
                                 int lda, DeviceAddress<float>* b, int ldb) {
  return DoTrsm(stream, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}

bool SyclBlasSupport::DoBlasTrsm(Stream* stream, blas::Side side,
                                 blas::UpperLower uplo, blas::Transpose transa,
                                 blas::Diagonal diag, uint64_t m, uint64_t n,
                                 double alpha, const DeviceAddress<double>& a,
                                 int lda, DeviceAddress<double>* b, int ldb) {
  return DoTrsm(stream, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}

bool SyclBlasSupport::DoBlasTrsm(Stream* stream, blas::Side side,
                                 blas::UpperLower uplo, blas::Transpose transa,
                                 blas::Diagonal diag, uint64_t m, uint64_t n,
                                 std::complex<float> alpha,
                                 const DeviceAddress<std::complex<float>>& a,
                                 int lda, DeviceAddress<std::complex<float>>* b,
                                 int ldb) {
  return DoTrsm(stream, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}

bool SyclBlasSupport::DoBlasTrsm(
    Stream* stream, blas::Side side, blas::UpperLower uplo,
    blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
    std::complex<double> alpha, const DeviceAddress<std::complex<double>>& a,
    int lda, DeviceAddress<std::complex<double>>* b, int ldb) {
  return DoTrsm(stream, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb);
}

bool SyclBlasSupport::DoBlasTrsmBatched(
    Stream* stream, blas::Side side, blas::UpperLower uplo,
    blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
    float alpha, const DeviceAddress<float*>& as, int lda,
    DeviceAddress<float*>* bs, int ldb, int batch_count) {
  return DoTrsmBatched(stream, side, uplo, transa, diag, m, n, alpha, as, lda,
                       bs, ldb, batch_count);
}

bool SyclBlasSupport::DoBlasTrsmBatched(
    Stream* stream, blas::Side side, blas::UpperLower uplo,
    blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
    double alpha, const DeviceAddress<double*>& as, int lda,
    DeviceAddress<double*>* bs, int ldb, int batch_count) {
  return DoTrsmBatched(stream, side, uplo, transa, diag, m, n, alpha, as, lda,
                       bs, ldb, batch_count);
}

bool SyclBlasSupport::DoBlasTrsmBatched(
    Stream* stream, blas::Side side, blas::UpperLower uplo,
    blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
    std::complex<float> alpha, const DeviceAddress<std::complex<float>*>& as,
    int lda, DeviceAddress<std::complex<float>*>* bs, int ldb,
    int batch_count) {
  return DoTrsmBatched(stream, side, uplo, transa, diag, m, n, alpha, as, lda,
                       bs, ldb, batch_count);
}

bool SyclBlasSupport::DoBlasTrsmBatched(
    Stream* stream, blas::Side side, blas::UpperLower uplo,
    blas::Transpose transa, blas::Diagonal diag, uint64_t m, uint64_t n,
    std::complex<double> alpha, const DeviceAddress<std::complex<double>*>& as,
    int lda, DeviceAddress<std::complex<double>*>* bs, int ldb,
    int batch_count) {
  return DoTrsmBatched(stream, side, uplo, transa, diag, m, n, alpha, as, lda,
                       bs, ldb, batch_count);
}

static void RegisterSyclBlasSupport() {
  absl::Status status =
      PluginRegistry::Instance()->RegisterFactory<PluginRegistry::BlasFactory>(
          stream_executor::sycl::kSyclPlatformId, "syclBLAS",
          [](StreamExecutor* parent) -> blas::BlasSupport* {
            auto* blas = new SyclBlasSupport(parent);
            if (!blas->Init()) {
              delete blas;
              return nullptr;
            }
            return blas;
          });
  if (!status.ok()) {
    std::cerr << "Unable to register sycl_blas factory: " << status.message()
              << std::endl;
  }
}

}  // namespace sycl
}  // namespace stream_executor

STREAM_EXECUTOR_REGISTER_MODULE_INITIALIZER(
    syclblas, stream_executor::sycl::RegisterSyclBlasSupport());
