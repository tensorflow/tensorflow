/* Copyright 2023 The OpenXLA Authors.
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

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIP_BLAS_LT_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIP_BLAS_LT_H_

#include <any>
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
#include "rocm/include/hipblaslt/hipblaslt-ext.hpp"
#include "rocm/include/hipblaslt/hipblaslt.h"
#include "rocm/rocm_config.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/rocm/hip_blas_utils.h"
#include "xla/stream_executor/stream.h"
#include "xla/types.h"

namespace hipblaslt_ext {
class GroupedGemm;
}  // namespace hipblaslt_ext

namespace stream_executor {

namespace rocm {

class BlasLt : public gpu::BlasLt {
  struct HandleDeleter {
    void operator()(hipblasLtHandle_t handle) const {
      hipblasLtDestroy(handle);
    }
    void operator()(hipblasLtMatrixLayout_t handle) const {
      hipblasLtMatrixLayoutDestroy(handle);
    }
    void operator()(hipblasLtMatmulDesc_t handle) const {
      hipblasLtMatmulDescDestroy(handle);
    }
    void operator()(hipblasLtMatmulPreference_t handle) const {
      hipblasLtMatmulPreferenceDestroy(handle);
    }
    template <typename T>
    void operator()(T*) const = delete;
  };

  template <typename T>
  using Owned = std::unique_ptr<std::remove_pointer_t<T>, HandleDeleter>;

 public:
  struct MatrixLayout {
    static absl::StatusOr<MatrixLayout> Create(const gpu::MatrixLayout& m);

    hipDataType type() const { return datatype_; }
    hipblasLtMatrixLayout_t get() const { return handle_.get(); }

   private:
    MatrixLayout(hipblasLtMatrixLayout_t handle, hipDataType datatype)
        : handle_(handle), datatype_(datatype) {}

    Owned<hipblasLtMatrixLayout_t> handle_;
    hipDataType datatype_;
  };

  class MatmulDesc {
   public:
    static absl::StatusOr<MatmulDesc> Create(
        blas::ComputationType compute_type, blas::DataType scale_type,
        blas::Transpose trans_a = blas::Transpose::kNoTranspose,
        blas::Transpose trans_b = blas::Transpose::kNoTranspose,
        Epilogue epilogue = Epilogue::kDefault,
        PointerMode pointer_mode = PointerMode::kHost);

    hipblasComputeType_t compute_type() const { return compute_type_; }
    hipDataType scale_type() const { return datatype_; }
    bool has_bias_epilogue() const { return has_bias_epilogue_; }
    hipblasPointerMode_t pointer_mode() const {
      return HIPBLAS_POINTER_MODE_HOST;
    }
    hipblasLtMatmulDesc_t get() const { return handle_.get(); }

   private:
    MatmulDesc(hipblasLtMatmulDesc_t handle, hipblasComputeType_t compute_type,
               hipDataType datatype, bool bias_epilogue)
        : handle_(handle),
          compute_type_(compute_type),
          datatype_(datatype),
          has_bias_epilogue_(bias_epilogue) {}

    Owned<hipblasLtMatmulDesc_t> handle_;
    hipblasComputeType_t compute_type_;
    hipDataType datatype_;
    bool has_bias_epilogue_;
  };

  class RegularMatmulPlan : public gpu::BlasLt::MatmulPlan {
   public:
    friend class BlasLt;
    // We use a fixed-size array to store the alpha and beta values which can
    // fit all supported scale types.
    constexpr static size_t kMaxScaleBytes = 16;

    RegularMatmulPlan(const BlasLt& blas_lt, MatmulDesc&& op_desc,
                      MatrixLayout&& a_desc, MatrixLayout&& b_desc,
                      MatrixLayout&& c_desc, MatrixLayout&& d_desc,
                      bool must_swap_operands, bool has_d_scale,
                      absl::Mutex* opt_rocroller_mu)
        : blas_lt_(blas_lt),
          op_desc_(std::move(op_desc)),
          a_desc_(std::move(a_desc)),
          b_desc_(std::move(b_desc)),
          c_desc_(std::move(c_desc)),
          d_desc_(std::move(d_desc)),
          must_swap_operands_(must_swap_operands),
          has_d_scale_(has_d_scale),
          opt_rocroller_mu_(opt_rocroller_mu) {}

    ~RegularMatmulPlan() override = default;

    absl::Status ExecuteOnStream(
        Stream* stream, const gpu::BlasLt::MemoryArgs& args,
        blas::ProfileResult* profile_result) const override;

    absl::StatusOr<std::vector<MatmulAlgorithm>> GetAlgorithms(
        size_t max_algorithm_count, size_t max_workspace_size) const override;

    absl::Status SetAlgorithm(const MatmulAlgorithm& algorithm) override {
      auto palgo = std::any_cast<hipblasLtMatmulAlgo_t>(&algorithm.opaque_algo);
      if (palgo == nullptr) {
        return absl::InternalError("Invalid algorithm type!");
      }
      absl::MutexLock lock(plan_mu_);
      algorithm_ = *palgo;
      workspace_size_ = algorithm.workspace_size;
      return absl::OkStatus();
    }

   private:
    const BlasLt& blas_lt_;
    MatmulDesc op_desc_ ABSL_GUARDED_BY(plan_mu_);
    MatrixLayout a_desc_;
    MatrixLayout b_desc_;
    MatrixLayout c_desc_;
    MatrixLayout d_desc_;
    alignas(16) std::array<uint8_t, kMaxScaleBytes> alpha_, beta_;
    bool must_swap_operands_;
    bool has_d_scale_;
    // &blas_lt_.rocroller_mu_ if hipBLASLt may route to RocRoller, else null.
    absl::Mutex* const opt_rocroller_mu_ ABSL_ACQUIRED_BEFORE(blas_lt_.mu_);
    mutable absl::Mutex plan_mu_ ABSL_ACQUIRED_BEFORE(opt_rocroller_mu_,
                                                      blas_lt_.mu_);
    mutable std::optional<hipblasLtMatmulAlgo_t> algorithm_
        ABSL_GUARDED_BY(plan_mu_);
    size_t workspace_size_ ABSL_GUARDED_BY(plan_mu_) = 0;
  };  // class RegularMatmulPlan

  class GroupedMatmulPlan : public gpu::BlasLt::MatmulPlan {
   public:
    friend class BlasLt;

    GroupedMatmulPlan(const BlasLt& blas_lt, const gpu::GroupedGemmConfig& cfg,
                      absl::Mutex* opt_rocroller_mu)
        : blas_lt_(blas_lt), cfg_(cfg), opt_rocroller_mu_(opt_rocroller_mu) {}

    ~GroupedMatmulPlan() override = default;

    absl::Status ExecuteOnStream(
        Stream* stream, const gpu::BlasLt::MemoryArgs& args,
        blas::ProfileResult* profile_result) const override;

    absl::StatusOr<std::vector<MatmulAlgorithm>> GetAlgorithms(
        size_t max_algorithm_count, size_t max_workspace_size) const override;

    absl::Status SetAlgorithm(const MatmulAlgorithm& algorithm) override {
      auto palgo = std::any_cast<hipblasLtMatmulAlgo_t>(&algorithm.opaque_algo);
      if (palgo == nullptr) {
        return absl::InternalError("Invalid algorithm type!");
      }
      absl::MutexLock lock(plan_mu_);
      algorithm_ = *palgo;
      algorithm_dirty_ = true;
      return absl::OkStatus();
    }

   private:
    // Transposes, data types and compute type shared by all GEMMs in the
    // group, kept here rather than read back from hipblaslt_ext::GroupedGemm,
    // whose getter returns a std::vector.
    struct ProblemType {
      hipblasOperation_t op_a;
      hipblasOperation_t op_b;
      hipDataType type_a;
      hipDataType type_b;
      hipDataType type_c;
      hipDataType type_d;
      hipblasComputeType_t compute_type;
    };

    absl::Status DoInitialize(blas::ComputationType compute_type,
                              Epilogue epilogue);

    const BlasLt& blas_lt_;
    gpu::GroupedGemmConfig cfg_;
    // &blas_lt_.rocroller_mu_ if hipBLASLt may route to RocRoller, else null.
    absl::Mutex* const opt_rocroller_mu_ ABSL_ACQUIRED_BEFORE(blas_lt_.mu_);
    Epilogue epilogue_ = Epilogue::kDefault;
    ProblemType problem_type_{};
    mutable absl::Mutex plan_mu_ ABSL_ACQUIRED_BEFORE(opt_rocroller_mu_,
                                                      blas_lt_.mu_);
    std::unique_ptr<hipblaslt_ext::GroupedGemm> grouped_gemm_
        ABSL_GUARDED_BY(plan_mu_);
    mutable std::optional<hipblasLtMatmulAlgo_t> algorithm_
        ABSL_GUARDED_BY(plan_mu_);
    mutable bool algorithm_dirty_ ABSL_GUARDED_BY(plan_mu_) = false;
    mutable DeviceAddressBase saved_address_workspace_
        ABSL_GUARDED_BY(plan_mu_){};
    // Saved default activation parameters from hipBLASLt
    int32_t activation_type_ = 0;
    int8_t bias_type_ = 0;
  };  // class GroupedMatmulPlan

  // Executes complex (C64/C128) matmuls via rocBLAS (rocblas_cgemm/zgemm) when
  // the hipBLASLt loaded at runtime has no algorithm for them.
  class RocBlasGemmPlan : public gpu::BlasLt::MatmulPlan {
   public:
    friend class BlasLt;

    RocBlasGemmPlan(const BlasLt& blas_lt, const gpu::GemmConfig& cfg)
        : blas_lt_(blas_lt), cfg_(cfg) {}

    ~RocBlasGemmPlan() override = default;

    absl::Status ExecuteOnStream(
        Stream* stream, const gpu::BlasLt::MemoryArgs& args,
        blas::ProfileResult* profile_result) const override;

    // Advertise a single no-workspace pseudo-algorithm so the autotuner /
    // thunk machinery proceeds unchanged (hipBLASLt heuristics are unused).
    absl::StatusOr<std::vector<MatmulAlgorithm>> GetAlgorithms(
        size_t /*max_algorithm_count*/,
        size_t /*max_workspace_size*/) const override {
      return std::vector<MatmulAlgorithm>{MatmulAlgorithm{std::any{}, 0}};
    }

    absl::Status SetAlgorithm(const MatmulAlgorithm& /*algorithm*/) override {
      return absl::OkStatus();
    }

   private:
    const BlasLt& blas_lt_;
    gpu::GemmConfig cfg_;
  };  // class RocBlasGemmPlan

  explicit BlasLt(StreamExecutor* executor) : executor_(executor) {}

  absl::Status Init() override;

  absl::StatusOr<MatmulPlanPtr> GetMatmulPlan(const gpu::GemmConfig& cfg,
                                              Epilogue epilogue) const override;

  absl::StatusOr<MatmulPlanPtr> GetMatmulPlan(const gpu::GroupedGemmConfig& cfg,
                                              Epilogue epilogue) const override;

  ~BlasLt() override = default;

 private:
  // Fails if hipBLASLt does not handle the requested types.
  absl::StatusOr<MatmulPlanPtr> GetHipBlasLtMatmulPlan(
      const gpu::GemmConfig& cfg, Epilogue epilogue) const;

  StreamExecutor* executor_;
  // Serializes hipBLASLt calls (heuristic queries and matmul executions) that
  // may route to RocRoller, whose per-handle kernel cache lacks internal
  // locking.
  //
  // Lock order: plan_mu_ -> rocroller_mu_ -> mu_.
  // Plans acquire plan_mu_ first to serialize per-plan descriptor and algorithm
  // state updates, then optionally rocroller_mu_ for RocRoller-routed calls,
  // and finally mu_ for handle access and matmul execution.
  mutable absl::Mutex rocroller_mu_;
  // Protects handle_ and serializes hipBLASLt handle mutations and matmul
  // executions. Released during heuristic queries (which can take ~1 s on first
  // load) so concurrent executions are not blocked; see rocroller_mu_ above for
  // the full lock order.
  mutable absl::Mutex mu_ ABSL_ACQUIRED_AFTER(rocroller_mu_);
  Owned<hipblasLtHandle_t> handle_ ABSL_GUARDED_BY(mu_);
};

}  // namespace rocm
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIP_BLAS_LT_H_
