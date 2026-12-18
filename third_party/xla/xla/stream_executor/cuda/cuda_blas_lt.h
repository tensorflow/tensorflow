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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_BLAS_LT_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_BLAS_LT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "third_party/gpus/cuda/include/cublasLt.h"
#include "third_party/gpus/cuda/include/cublas_v2.h"
#include "third_party/gpus/cuda/include/library_types.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/gpu/blas_lt_matmul_algorithm.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/types.h"

namespace stream_executor {
namespace cuda {

class BlasLt : public gpu::BlasLt {
  struct HandleDeleter {
    void operator()(cublasLtHandle_t handle) const { cublasLtDestroy(handle); }
    void operator()(cublasLtMatrixLayout_t handle) const {
      cublasLtMatrixLayoutDestroy(handle);
    }
    void operator()(cublasLtMatmulDesc_t handle) const {
      cublasLtMatmulDescDestroy(handle);
    }
    void operator()(cublasLtMatmulPreference_t handle) const {
      cublasLtMatmulPreferenceDestroy(handle);
    }
  };

  template <typename T>
  using Owned = std::unique_ptr<std::remove_pointer_t<T>, HandleDeleter>;

 public:
  struct MatrixLayout {
    // If `leading_dim_stride` is not specified, it defaults to:
    //  - `num_cols` if `order == kRowMajor`,
    //  - `num_rows` if `order == kColumnMajor`.
    // If `batch_stride` is not specified, it defaults to `num_rows * num_cols`
    // if `batch_size > 1`, otherwise `0`.
    static absl::StatusOr<MatrixLayout> Create(const gpu::MatrixLayout& m);

    cudaDataType_t type() const;
    cublasLtMatrixLayout_t get() const { return handle_.get(); }

   private:
    explicit MatrixLayout(cublasLtMatrixLayout_t handle) : handle_(handle) {}

    Owned<cublasLtMatrixLayout_t> handle_;
  };

  class MatmulDesc {
   public:
    static absl::StatusOr<MatmulDesc> Create(
        blas::ComputationType compute_type, blas::DataType scale_type,
        blas::Transpose trans_a = blas::Transpose::kNoTranspose,
        blas::Transpose trans_b = blas::Transpose::kNoTranspose,
        Epilogue epilogue = Epilogue::kDefault, bool enable_fast_accum = false,
        PointerMode pointer_mode = PointerMode::kHost);

    cublasComputeType_t compute_type() const;
    cudaDataType_t scale_type() const;
    cublasLtPointerMode_t pointer_mode() const;
    cublasLtMatmulDesc_t get() const { return handle_.get(); }

   private:
    explicit MatmulDesc(cublasLtMatmulDesc_t handle) : handle_(handle) {}

    Owned<cublasLtMatmulDesc_t> handle_;
  };

  class MatmulPlan : public gpu::BlasLt::MatmulPlan {
   public:
    friend class BlasLt;
    // We use a fixed-size array to store the alpha and beta values which can
    // fit all supported scale types.
    constexpr static size_t kMaxScaleBytes = 16;

    MatmulPlan(const BlasLt& blas_lt, MatmulDesc&& op_desc,
               MatrixLayout&& a_desc, MatrixLayout&& b_desc,
               MatrixLayout&& c_desc, MatrixLayout&& d_desc, bool zero_beta,
               bool must_swap_operands)
        : blas_lt_(blas_lt),
          op_desc_(std::move(op_desc)),
          a_desc_(std::move(a_desc)),
          b_desc_(std::move(b_desc)),
          c_desc_(std::move(c_desc)),
          d_desc_(std::move(d_desc)),
          zero_beta_(zero_beta),
          must_swap_operands_(must_swap_operands) {}

    ~MatmulPlan() override = default;

    absl::Status ExecuteOnStream(
        Stream* stream, const gpu::BlasLt::MemoryArgs& args,
        blas::ProfileResult* profile_result) const override;

    absl::StatusOr<std::vector<MatmulAlgorithm>> GetAlgorithms(
        size_t max_algorithm_count, size_t max_workspace_size) const override;

    absl::StatusOr<gpu::BlasLtMatmulAlgorithm> GetBlasLtMatmulAlgorithm(
        const MatmulAlgorithm& algorithm) const override;

    absl::StatusOr<MatmulAlgorithm> GetMatmulAlgorithm(
        const gpu::BlasLtMatmulAlgorithm& algorithm,
        size_t max_workspace_size) const override;

    absl::Status SetAlgorithm(const MatmulAlgorithm& algorithm) override {
      auto palgo = std::any_cast<cublasLtMatmulAlgo_t>(&algorithm.opaque_algo);
      if (palgo == nullptr) {
        return absl::InternalError("Invalid algorithm type!");
      }
      algorithm_ = *palgo;
      workspace_size_ = algorithm.workspace_size;
      return absl::OkStatus();
    }

   private:
    absl::Status SetDummyFp8ScalePointersIfNeeded() const;

    const BlasLt& blas_lt_;
    MatmulDesc op_desc_;
    MatrixLayout a_desc_;
    MatrixLayout b_desc_;
    MatrixLayout c_desc_;
    MatrixLayout d_desc_;
    alignas(16) std::array<uint8_t, kMaxScaleBytes> alpha_, beta_;
    bool zero_beta_;
    bool must_swap_operands_;
    std::optional<cublasLtMatmulAlgo_t> algorithm_;  // selected algorithm
    size_t workspace_size_ = 0;
  };  // class MatmulPlan

  explicit BlasLt(StreamExecutor* executor) : executor_(executor) {}

  absl::Status Init() override;

  absl::StatusOr<MatmulPlanPtr> GetMatmulPlan(const gpu::GemmConfig& cfg,
                                              Epilogue epilogue) const override;

  absl::StatusOr<MatmulPlanPtr> GetMatmulPlan(
      const gpu::GroupedGemmConfig& cfg, Epilogue epilogue) const override {
    return absl::UnimplementedError(
        "Grouped GEMM is not supported for CUDA BlasLt");
  };

  ~BlasLt() override = default;

 private:
  StreamExecutor* executor_;
  mutable absl::Mutex mu_;
  Owned<cublasLtHandle_t> handle_ ABSL_GUARDED_BY(mu_);
};

}  // namespace cuda
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_BLAS_LT_H_
