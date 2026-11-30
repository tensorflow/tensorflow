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
#include "xla/stream_executor/rocm/hip_blas_lt.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "rocm/include/hip/library_types.h"
#include "rocm/include/hipblas/hipblas.h"
#include "rocm/include/hipblaslt/hipblaslt-ext.hpp"
#include "rocm/include/hipblaslt/hipblaslt.h"
#include "rocm/include/rocblas/internal/rocblas-types.h"
#include "rocm/rocm_config.h"
#include "xla/primitive_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event_based_timer.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/gpu/gpu_helpers.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/rocm/hip_blas_lt_helper.h"
#include "xla/stream_executor/rocm/hip_blas_utils.h"
#include "xla/stream_executor/rocm/rocm_blas.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/env_var.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

#define SET_ATTR(setter, handle, attr, value) \
  ToStatus(setter(handle, attr, &value, sizeof(decltype(value))), #setter)

// hipblasLtMatmulDescGetAttribute does not allow nullptr for the last
// argument (size_t* sizeWritten)
#define GET_ATTR(getter, handle, attr, ValueT)                          \
  [&]() -> absl::StatusOr<ValueT> {                                     \
    ValueT value;                                                       \
    size_t size;                                                        \
    ABSL_RETURN_IF_ERROR(ToStatus(                                           \
        getter(handle, attr, &value, sizeof(ValueT), &size), #getter)); \
    return std::move(value);                                            \
  }()

namespace stream_executor {

namespace rocm {

using ::xla::complex128;
using ::xla::complex64;

// hipBLASLt is built against libstdc++, but XLA may be built against libc++.
// Two hipblaslt_ext functions take std::vector arguments, so their mangled
// names contain the standard library's namespace and do not link across the
// two libraries: libc++ names std::__1::vector, libstdc++ std::vector. Call
// them through their libstdc++ names instead, passing a Vector (below) where
// they take a std::vector. With libstdc++ the declarations below name the same
// functions as the header.
//
// Everything else XLA uses from hipblaslt-ext.hpp is safe across the two
// libraries: the other functions have no std:: types in their names, and
// GroupedGemm's constructor is out of line. Its destructor is virtual but
// defined inline in hipblaslt-ext.hpp (~GemmInstance), so GroupedGemm must stay
// heap-allocated and be destroyed polymorphically, through the vtable its
// constructor installs. Never stack-allocate it or let the call be
// devirtualized: that would run libc++'s destructors on its libstdc++
// std::vector and std::shared_ptr members.
//
// TODO: Switch to a C API for grouped GEMM once hipBLASLt provides one.
namespace hipblaslt_libstdcxx {

// An owning array laid out as libstdc++'s std::vector<T>: pointers to the
// first element, past the last element and past the end of the storage.
// hipBLASLt reads it, and fills the getAllAlgos result, as a std::vector, so
// the storage it allocates or frees comes from libstdc++'s operator new and
// delete. Both libraries' versions are backed by malloc and free, so this frees
// with the unsized ::operator delete whichever side allocated.
template <typename T>
class Vector {
 public:
  Vector() = default;
  explicit Vector(size_t count) {
    for (T* p = Allocate(count); p != end_of_storage_; ++p) {
      new (p) T();
    }
    finish_ = end_of_storage_;
  }
  Vector(size_t count, const T& value) {
    for (T* p = Allocate(count); p != end_of_storage_; ++p) {
      new (p) T(value);
    }
    finish_ = end_of_storage_;
  }
  Vector(const Vector&) = delete;
  Vector& operator=(const Vector&) = delete;
  ~Vector() {
    for (T* p = start_; p != finish_; ++p) {
      p->~T();
    }
    ::operator delete(start_);
  }

  size_t size() const { return finish_ - start_; }
  T* begin() { return start_; }
  T* end() { return finish_; }
  T& operator[](size_t i) { return start_[i]; }

 private:
  static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);

  // Allocates storage for count elements, none of them constructed yet.
  T* Allocate(size_t count) {
    start_ = finish_ = static_cast<T*>(::operator new(count * sizeof(T)));
    end_of_storage_ = start_ + count;
    return start_;
  }

  T* start_ = nullptr;
  T* finish_ = nullptr;
  T* end_of_storage_ = nullptr;
};

// The type of a call to function Fn with each std::vector<T>& parameter
// replaced by Vector<T>&. A member function becomes a free function that takes
// the object pointer as its first argument, which is how it is called at the
// ABI level.
template <typename T>
struct AtBoundary {
  using type = T;
};
template <typename T>
struct AtBoundary<std::vector<T>&> {
  using type = Vector<T>&;
};
template <typename Fn>
struct WithVectors;
template <typename R, typename... Args>
struct WithVectors<R(Args...)> {
  using type = R(typename AtBoundary<Args>::type...);
};
template <typename R, typename C, typename... Args>
struct WithVectors<R (C::*)(Args...)> {
  using type = R(C*, typename AtBoundary<Args>::type...);
};

// hipblaslt_ext::GroupedGemm::setProblem(m, n, k, batch_count, lda, ldb, ldc,
// ldd, strideA, strideB, strideC, strideD, epilogue, inputs, problemtype).
using GroupedGemmSetProblemMemberFn =
    hipblasStatus_t (hipblaslt_ext::GroupedGemm::*)(
        std::vector<int64_t>& m, std::vector<int64_t>& n,
        std::vector<int64_t>& k, std::vector<int64_t>& batch_count,
        std::vector<int64_t>& lda, std::vector<int64_t>& ldb,
        std::vector<int64_t>& ldc, std::vector<int64_t>& ldd,
        std::vector<int64_t>& stride_a, std::vector<int64_t>& stride_b,
        std::vector<int64_t>& stride_c, std::vector<int64_t>& stride_d,
        std::vector<hipblaslt_ext::GemmEpilogue>& epilogue,
        std::vector<hipblaslt_ext::GemmInputs>& inputs,
        hipblaslt_ext::GemmProblemType& problem_type);
// The function types are spelled as aliases so the __asm__ labels stay on a
// short declaration that clang-format can wrap.
using GroupedGemmSetProblemFn =
    WithVectors<GroupedGemmSetProblemMemberFn>::type;
GroupedGemmSetProblemFn GroupedGemmSetProblem __asm__(
    "_ZN13hipblaslt_ext11GroupedGemm10setProblemERSt6vectorIlSaIlEES4_S4_"
    "S4_S4_S4_S4_S4_S4_S4_S4_S4_RS1_INS_12GemmEpilogueESaIS5_EERS1_INS_"
    "10GemmInputsESaIS9_EERNS_15GemmProblemTypeE");
// If hipBLASLt changes the signature, the label names a symbol that no longer
// exists, but that only fails at link time where undefined symbols are errors
// (it does not in --dynamic_mode=fully builds, which allow undefined symbols
// in shared objects). Fail at compile time instead: require the header to
// declare exactly this setProblem overload. The cast selects the overload
// (setProblem has several) and stays unevaluated, so it does not reference the
// libc++-mangled symbol.
static_assert(
    std::is_same_v<decltype(static_cast<GroupedGemmSetProblemMemberFn>(
                       &hipblaslt_ext::GroupedGemm::setProblem)),
                   GroupedGemmSetProblemMemberFn>);

// hipblaslt_ext::getAllAlgos.
using GetAllAlgosHeaderFn = hipblasStatus_t(
    hipblasLtHandle_t handle, hipblaslt_ext::GemmType gemm_type,
    hipblasOperation_t op_a, hipblasOperation_t op_b, hipDataType type_a,
    hipDataType type_b, hipDataType type_c, hipDataType type_d,
    hipblasComputeType_t compute_type,
    std::vector<hipblasLtMatmulHeuristicResult_t>& heuristic_results);
using GetAllAlgosFn = WithVectors<GetAllAlgosHeaderFn>::type;
GetAllAlgosFn GetAllAlgos __asm__(
    "_ZN13hipblaslt_ext11getAllAlgosEPvNS_8GemmTypeE18hipblasOperation_"
    "tS2_11hipDataTypeS3_S3_S3_20hipblasComputeType_tRSt6vectorI33_"
    "hipblasLtMatmulHeuristicResult_tSaIS6_EE");
// As for setProblem, require hipblaslt-ext.hpp to declare exactly this.
static_assert(std::is_same_v<decltype(static_cast<GetAllAlgosHeaderFn*>(
                                 &hipblaslt_ext::getAllAlgos)),
                             GetAllAlgosHeaderFn*>);

// The labels encode int64_t as 'l' (long).
static_assert(std::is_same_v<int64_t, long>);

// libstdc++'s std::vector is three pointers.
static_assert(std::is_standard_layout_v<Vector<int64_t>>);
static_assert(sizeof(Vector<int64_t>) == 3 * sizeof(void*));
// setProblem reads each GemmEpilogue, GemmInputs and GemmProblemType as a
// single pimpl pointer.
static_assert(sizeof(hipblaslt_ext::GemmEpilogue) == sizeof(void*));
static_assert(sizeof(hipblaslt_ext::GemmInputs) == sizeof(void*));
static_assert(sizeof(hipblaslt_ext::GemmProblemType) == sizeof(void*));
// XLA allocates GroupedGemm, so its size must match hipBLASLt's. It has no
// members of its own, and GemmInstance's only standard library members are a
// std::vector and a std::shared_ptr; check those rather than the total, which
// differs between hipBLASLt versions.
static_assert(sizeof(std::vector<hipblaslt_ext::GemmProblemType>) ==
              3 * sizeof(void*));
static_assert(sizeof(std::shared_ptr<void>) == 2 * sizeof(void*));
// XLA destroys GroupedGemm, which must dispatch to hipBLASLt's destructor.
static_assert(std::has_virtual_destructor_v<hipblaslt_ext::GroupedGemm>);

}  // namespace hipblaslt_libstdcxx

namespace {

// Upper bound for the heuristic query only, never allocated. Generous on
// purpose: a low ceiling would hide complex kernels that need scratch and
// divert the matmul to rocBLAS.
constexpr size_t kComplexProbeMaxWorkspaceBytes = 64 * 1024 * 1024;

template <typename T>
absl::Status SetAttr(hipblasLtMatrixLayout_t handle,
                     hipblasLtMatrixLayoutAttribute_t attr, T value) {
  return SET_ATTR(hipblasLtMatrixLayoutSetAttribute, handle, attr, value);
}

template <typename T>
absl::StatusOr<T> GetAttr(hipblasLtMatrixLayout_t handle,
                          hipblasLtMatrixLayoutAttribute_t attr) {
  return GET_ATTR(hipblasLtMatrixLayoutGetAttribute, handle, attr, T);
}

template <typename T>
absl::Status SetAttr(hipblasLtMatmulDesc_t handle,
                     hipblasLtMatmulDescAttributes_t attr, T value) {
  return SET_ATTR(hipblasLtMatmulDescSetAttribute, handle, attr, value);
}

template <typename T>
absl::StatusOr<T> GetAttr(hipblasLtMatmulDesc_t handle,
                          hipblasLtMatmulDescAttributes_t attr) {
  return GET_ATTR(hipblasLtMatmulDescGetAttribute, handle, attr, T);
}

template <typename T>
absl::Status SetAttr(hipblasLtMatmulPreference_t handle,
                     hipblasLtMatmulPreferenceAttributes_t attr, T value) {
  return SET_ATTR(hipblasLtMatmulPreferenceSetAttribute, handle, attr, value);
}

static absl::StatusOr<hipblasLtEpilogue_t> AsHipblasLtEpilogue(
    gpu::BlasLt::Epilogue epilogue) {
  switch (epilogue) {
    case gpu::BlasLt::Epilogue::kDefault:
      return HIPBLASLT_EPILOGUE_DEFAULT;
    case gpu::BlasLt::Epilogue::kReLU:
      return HIPBLASLT_EPILOGUE_RELU;
    case gpu::BlasLt::Epilogue::kBias:
      return HIPBLASLT_EPILOGUE_BIAS;
    case gpu::BlasLt::Epilogue::kBiasThenReLU:
      return HIPBLASLT_EPILOGUE_RELU_BIAS;
    case gpu::BlasLt::Epilogue::kGELU:
      return HIPBLASLT_EPILOGUE_GELU;
    case gpu::BlasLt::Epilogue::kGELUWithAux:
      return HIPBLASLT_EPILOGUE_GELU_AUX;
    case gpu::BlasLt::Epilogue::kBiasThenGELU:
      return HIPBLASLT_EPILOGUE_GELU_BIAS;
    case gpu::BlasLt::Epilogue::kBiasThenGELUWithAux:
      return HIPBLASLT_EPILOGUE_GELU_AUX_BIAS;
    case gpu::BlasLt::Epilogue::kSILU:
      return HIPBLASLT_EPILOGUE_SWISH_EXT;
    case gpu::BlasLt::Epilogue::kBiasThenSILU:
      return HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT;
    default:
      return absl::InternalError("Unsupported epilogue: " +
                                 std::to_string((int)epilogue));
  }
}

// Whether hipBLASLt may route this GEMM to RocRoller. RocRoller keeps a
// per-handle kernel cache without internal locking that both the heuristic
// query and hipblasLtMatmul read and populate.
bool MayUseRocRoller(gpu::ScaleMode scale_mode) {
  static const bool kForced = [] {
    bool enabled = false;
    absl::Status status = tsl::ReadBoolFromEnvVar(
        "HIPBLASLT_USE_ROCROLLER", /*default_val=*/false, &enabled);
    if (!status.ok()) {
      LOG(WARNING) << "Failed to parse HIPBLASLT_USE_ROCROLLER: " << status
                   << "; assuming RocRoller may be enabled";
      return true;
    }
    return enabled;
  }();
  return kForced || scale_mode == gpu::ScaleMode::kBlockScaling;
}

}  // namespace

absl::Status BlasLt::Init() {
  hipblasLtHandle_t handle;
  SE_HIPBLAS_RETURN_IF_ERROR(hipblasLtCreate(&handle));
  absl::MutexLock lock(mu_);
  handle_.reset(handle);
  return absl::OkStatus();
}

/*static*/ absl::StatusOr<BlasLt::MatrixLayout> BlasLt::MatrixLayout::Create(
    const gpu::MatrixLayout& m) {
  ABSL_ASSIGN_OR_RETURN(auto type, gpu::AsBlasDataType(m.dtype));

  auto hipblas_data_type_ = AsHipblasDataType(type);
  hipblasLtMatrixLayout_t hip_layout;
  SE_HIPBLAS_RETURN_IF_ERROR(
      hipblasLtMatrixLayoutCreate(&hip_layout, hipblas_data_type_, m.num_rows,
                                  m.num_cols, m.leading_dim_stride));
  // Wrap hipblas handle immediately, so it is cleaned up if an error occurs.
  BlasLt::MatrixLayout layout(hip_layout, hipblas_data_type_);
  if (m.order != gpu::MatrixLayout::Order::kColumnMajor)
    return absl::InternalError("HipblasLT does not support row-major matrices");
  ABSL_RETURN_IF_ERROR(SetAttr(hip_layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                          static_cast<int32_t>(m.batch_size)));

  VLOG(2) << "BlasLt::MatrixLayout::Create type: " << (int)type
          << " rows: " << m.num_rows << " cols: " << m.num_cols
          << " batch_size: " << m.batch_size
          << " leading_dim_stride: " << m.leading_dim_stride
          << " batch_stride: " << m.batch_stride;

  ABSL_RETURN_IF_ERROR(SetAttr(hip_layout,
                          HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                          m.batch_stride));
  return std::move(layout);
}

/*static*/ absl::StatusOr<BlasLt::MatmulDesc> BlasLt::MatmulDesc::Create(
    blas::ComputationType compute_type, blas::DataType scale_type,
    blas::Transpose trans_a, blas::Transpose trans_b, Epilogue epilogue,
    PointerMode pointer_mode, gpu::ScaleMode scale_mode) {
  hipblasLtMatmulDesc_t hip_desc;
  VLOG(2) << "BlasLt::MatmulDesc::Create compute_type: " << int(compute_type)
          << " scale_type: " << int(scale_type)
          << " epilogue: " << int(epilogue) << " trans_a: " << int(trans_a)
          << " trans_b: " << int(trans_b) << " pointer_mode "
          << int(pointer_mode)
          << " scale_mode: " << static_cast<int>(scale_mode);
  auto hip_scale_type = AsHipblasDataType(scale_type);
  auto hip_compute_type = AsHipblasComputeType(compute_type);
  SE_HIPBLAS_RETURN_IF_ERROR(
      hipblasLtMatmulDescCreate(&hip_desc, hip_compute_type, hip_scale_type));

  int32_t bias_flag =
      static_cast<int32_t>(epilogue) & static_cast<int32_t>(Epilogue::kBias);
  // Wrap hipblas handle immediately, so it is cleaned up if an error occurs.
  BlasLt::MatmulDesc desc(hip_desc, hip_compute_type, hip_scale_type,
                          bias_flag != 0, scale_mode);
  if (pointer_mode != PointerMode::kHost) {
    return absl::InternalError("hipblaslt does not support device pointers");
  }

  ABSL_RETURN_IF_ERROR(SetAttr(hip_desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                          AsHipblasOperation(trans_a)));
  ABSL_RETURN_IF_ERROR(SetAttr(hip_desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                          AsHipblasOperation(trans_b)));
  ABSL_ASSIGN_OR_RETURN(hipblasLtEpilogue_t epi, AsHipblasLtEpilogue(epilogue));
  ABSL_RETURN_IF_ERROR(SetAttr(hip_desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, epi));
  return std::move(desc);
}

auto BlasLt::RegularMatmulPlan::GetAlgorithms(size_t max_algorithm_count,
                                              size_t max_workspace_size) const
    -> absl::StatusOr<std::vector<MatmulAlgorithm>> {
  absl::MutexLock plan_lock(plan_mu_);
  max_algorithm_count = std::min(max_algorithm_count, size_t{INT_MAX});
  std::vector<hipblasLtMatmulHeuristicResult_t> results(max_algorithm_count);

  hipblasLtMatmulPreference_t hip_preference;
  SE_HIPBLAS_RETURN_IF_ERROR(hipblasLtMatmulPreferenceCreate(&hip_preference));

  // Wrap hipblas handle immediately, so it is cleaned up if an error occurs.
  Owned<hipblasLtMatmulPreference_t> preference(
      hip_preference, hipblasLtMatmulPreferenceDestroy);

  ABSL_RETURN_IF_ERROR(SetAttr<uint64_t>(hip_preference,
                                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                    max_workspace_size));

  std::unique_ptr<ActivateContext> activation = blas_lt_.executor_->Activate();

  hipblasLtHandle_t handle;
  {
    absl::MutexLock lock(blas_lt_.mu_);
    TF_RET_CHECK(blas_lt_.handle_ != nullptr);
    handle = blas_lt_.handle_.get();
  }

  // hipBlasLt requires setting the bias pointer (even a dummy one), otherwise
  // no algorithms can be found for "bias epilogues". This is to be removed
  // later when this limitation is gone.
  if (op_desc_.has_bias_epilogue()) {
    static int64_t dummy_pointer = 0xACEBALL;
    ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(), HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                            &dummy_pointer));
  }

  // hipBlasLt requires setting the a/b scale pointer (even a dummy one),
  // otherwise no algorithms can be found for "a/b scaling". This is to be
  // removed later when this limitation is gone.
  switch (op_desc_.scale_mode()) {
    case gpu::ScaleMode::kNone:
      break;
    case gpu::ScaleMode::kTensorScaling: {
      static int64_t dummy_pointer = 0xACEBALL;
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                              &dummy_pointer));
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                              &dummy_pointer));
      break;
    }
    case gpu::ScaleMode::kBlockScaling: {
      static int64_t dummy_pointer = 0xACEBALL;
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                              &dummy_pointer));
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                              &dummy_pointer));
      hipblasLtMatmulMatrixScale_t mx_scale =
          HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, mx_scale));
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, mx_scale));
      break;
    }
  }

  // hipBLASLt only returns algorithms that honor D_SCALE_POINTER if it is
  // set before the heuristic query. Otherwise it may return algorithms that
  // silently ignore the D scale at execution time.
  if (has_d_scale_) {
    static int64_t dummy_pointer = 0xACEBALL;
    ABSL_RETURN_IF_ERROR(SetAttr(
        op_desc_.get(), HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dummy_pointer));
  }

  // The first query per problem type can take ~1 s, so it does not hold mu_:
  // hipBLASLt only reads the handle there and locks its shared Tensile library
  // state internally. RocRoller GEMMs serialize on rocroller_mu_ instead.
  int found_algorithm_count = 0;
  hipblasStatus_t error;
  {
    absl::MutexLockMaybe rocroller_lock(MayUseRocRoller(op_desc_.scale_mode())
                                            ? &blas_lt_.rocroller_mu_
                                            : nullptr);
    error = hipblasLtMatmulAlgoGetHeuristic(
        handle, op_desc_.get(), a_desc_.get(), b_desc_.get(), c_desc_.get(),
        d_desc_.get(), preference.get(), max_algorithm_count, results.data(),
        &found_algorithm_count);
  }
  if (error != 0) {
    VLOG(0) << "hipblasLtMatmulAlgoGetHeuristic returned " << (int)error;
    SE_HIPBLAS_RETURN_IF_ERROR(error);
  }
  results.resize(found_algorithm_count);

  std::vector<MatmulAlgorithm> algorithms;
  algorithms.reserve(results.size());
  for (const hipblasLtMatmulHeuristicResult_t& result : results) {
    if (result.state == HIPBLAS_STATUS_SUCCESS) {  // Skip failed algos.
      algorithms.push_back({result.algo, result.workspaceSize});
    }
  }
  return algorithms;
}

absl::StatusOr<BlasLt::MatmulPlanPtr> BlasLt::GetHipBlasLtMatmulPlan(
    const gpu::GemmConfig& cfg, Epilogue epilogue) const {
  if (cfg.has_d_scale &&
      !xla::primitive_util::IsF8Type(cfg.output_layout.dtype)) {
    return xla::InvalidArgument("A D scale requires an FP8 output.");
  }
  auto lhs_layout = cfg.lhs_layout, rhs_layout = cfg.rhs_layout,
       output_layout = cfg.output_layout, c_layout = cfg.c_layout;

  // cublasLt matmul requires batch sizes to be equal. If only one operand has a
  // batch, the other will be broadcast (as its batch_stride == 0).
  size_t batch_size = std::max(lhs_layout.batch_size, rhs_layout.batch_size);
  lhs_layout.batch_size = batch_size;
  rhs_layout.batch_size = batch_size;

  bool must_swap_operands =
      MakeOutputColumnMajor(lhs_layout, rhs_layout, output_layout, &c_layout);

  // Do not transpose either input. Note the cuBLASLt documentation somewhat
  // incorrectly claims "A must be transposed and B non-transposed" when A and B
  // are FP8 (https://docs.nvidia.com/cuda/cublas/#cublasltmatmul). In reality,
  // this is only true if A and B are column-major. If A is row-major, A must
  // *not* be transposed, and if B is row-major, B must be transposed. We never
  // transpose A or B, and expect the caller to ensure A is row-major and B is
  // column when A and B are FP8.
  auto trans_a = lhs_layout.transpose, trans_b = rhs_layout.transpose;

  auto IsScaledType = [](xla::PrimitiveType dtype) {
    return xla::primitive_util::IsF8Type(dtype) || dtype == xla::F4E2M1FN;
  };
  if (IsScaledType(lhs_layout.dtype) &&
      lhs_layout.order == gpu::MatrixLayout::Order::kColumnMajor) {
    return xla::Internal("The F8/MX LHS must be row-major");
  }
  if (IsScaledType(rhs_layout.dtype) &&
      rhs_layout.order == gpu::MatrixLayout::Order::kRowMajor) {
    return xla::Internal("The F8/MX RHS must be column-major");
  }

  ABSL_ASSIGN_OR_RETURN(auto output_dtype, gpu::AsBlasDataType(output_layout.dtype));

  auto compute_type = cfg.compute_type;
  if (!compute_type) {  // obtain compute_type unless provided by the user
    ABSL_ASSIGN_OR_RETURN(
        compute_type,
        gpu::GetBlasComputationType(
            cfg.precision_algorithm, lhs_layout.dtype, output_layout.dtype,
            cfg.compute_precision,
            executor_->GetDeviceDescription().gpu_compute_capability()));
  }

  if (lhs_layout.order == gpu::MatrixLayout::Order::kRowMajor) {
    trans_a = blas::Transpose::kTranspose;
    lhs_layout.Transpose();
  }
  if (rhs_layout.order == gpu::MatrixLayout::Order::kRowMajor) {
    trans_b = blas::Transpose::kTranspose;
    rhs_layout.Transpose();
  }

  ABSL_ASSIGN_OR_RETURN(
      auto op_desc,
      MatmulDesc::Create(
          *compute_type, gpu::GetScaleType(output_dtype, *compute_type),
          trans_a, trans_b, epilogue, PointerMode::kHost, cfg.scale_mode));

  ABSL_ASSIGN_OR_RETURN(auto a_desc, MatrixLayout::Create(lhs_layout));
  ABSL_ASSIGN_OR_RETURN(auto b_desc, MatrixLayout::Create(rhs_layout));
  ABSL_ASSIGN_OR_RETURN(auto c_desc, MatrixLayout::Create(c_layout));
  ABSL_ASSIGN_OR_RETURN(auto d_desc, MatrixLayout::Create(output_layout));

  // Currently, the default bias data type in hipblasLt is the same with output
  // data type for fp8 matmul, which is different from cublasLt. This is a
  // workaround to match cublasLt behavior.
  if (epilogue == gpu::BlasLt::Epilogue::kBias) {
    auto a_dtype = a_desc.type(), b_dtype = b_desc.type();
    if ((a_dtype == HIP_R_8F_E4M3_FNUZ || a_dtype == HIP_R_8F_E5M2_FNUZ) &&
        (b_dtype == HIP_R_8F_E4M3_FNUZ || b_dtype == HIP_R_8F_E5M2_FNUZ)) {
      auto bias_dtype = d_desc.type();
      if (bias_dtype == HIP_R_32F) {
        ABSL_RETURN_IF_ERROR(SetAttr(
            op_desc.get(), HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, HIP_R_16BF));
      }
    }
  }

  std::tuple operand_types{a_desc.type(), b_desc.type(), c_desc.type(),
                           d_desc.type()};

  auto plan = std::make_unique<RegularMatmulPlan>(
      *this, std::move(op_desc), std::move(a_desc), std::move(b_desc),
      std::move(c_desc), std::move(d_desc), must_swap_operands,
      cfg.has_d_scale);

  auto assign_alpha_beta = [&](auto scale) {
    using Scale = decltype(scale);
    static_assert(sizeof(Scale) <= RegularMatmulPlan::kMaxScaleBytes,
                  "Scale type must fit in kMaxScaleBytes");
    auto* palpha = reinterpret_cast<Scale*>(&plan->alpha_[0]);
    if constexpr (std::is_same_v<Scale, xla::complex64> ||
                  std::is_same_v<Scale, xla::complex128>) {
      *palpha = static_cast<Scale>(cfg.alpha);
    } else {
      *palpha = static_cast<Scale>(cfg.alpha.real());
    }
    auto* pbeta = reinterpret_cast<Scale*>(&plan->beta_[0]);
    *pbeta = static_cast<Scale>(cfg.beta);
  };

  // clang-format off
#define TYPED_MATMUL(Scale, ATYPE, BTYPE, CTYPE, DTYPE)               \
  } else if (operand_types == std::tuple{ATYPE, BTYPE, CTYPE, DTYPE}) { \
    assign_alpha_beta(Scale{});
  // clang-format on

  if (false) {  // This is needed to avoid compiler error for the else clause.
    // FP8 compatible types combinations (Full table in
    // https://github.com/ROCm/hipBLASLt/blob/develop/docs/api-reference.rst?plain=1)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16F,
                 HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_32F,
                 HIP_R_32F)

    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16F,
                 HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_32F,
                 HIP_R_32F)

    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16F,
                 HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_32F,
                 HIP_R_32F)

    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF,
                 HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16F,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16BF,
                 HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16BF,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16BF,
                 HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16F,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ, HIP_R_16F,
                 HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF,
                 HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16BF,
                 HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16F,
                 HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ, HIP_R_16F,
                 HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ,
                 HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ,
                 HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E5M2_FNUZ,
                 HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ,
                 HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E5M2_FNUZ)
    TYPED_MATMUL(float, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ,
                 HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ)

    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_8F_E4M3,
                 HIP_R_8F_E4M3)

    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_8F_E5M2,
                 HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_8F_E4M3,
                 HIP_R_8F_E4M3)

    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_8F_E4M3)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_8F_E5M2,
                 HIP_R_8F_E5M2)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_8F_E4M3, HIP_R_8F_E4M3,
                 HIP_R_8F_E4M3)

    // MX FP4 (F4E2M1FN) type combinations
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16F)

    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_32F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E4M3, HIP_R_16BF, HIP_R_16F)

    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_32F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_32F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_4F_E2M1, HIP_R_8F_E5M2, HIP_R_16BF, HIP_R_16F)

    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E4M3, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16F)

    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_32F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16F, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_8F_E5M2, HIP_R_4F_E2M1, HIP_R_16BF, HIP_R_16F)

    // Other data types:
    TYPED_MATMUL(float, HIP_R_16BF, HIP_R_16BF, HIP_R_16BF, HIP_R_16BF)
    TYPED_MATMUL(float, HIP_R_16F, HIP_R_16F, HIP_R_16F, HIP_R_16F)
    TYPED_MATMUL(float, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_16F, HIP_R_16F, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(float, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(double, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F)
    TYPED_MATMUL(int32_t, HIP_R_8I, HIP_R_8I, HIP_R_32I, HIP_R_32I)
    TYPED_MATMUL(float, HIP_R_8I, HIP_R_8I, HIP_R_32F, HIP_R_32F)
    TYPED_MATMUL(complex64, HIP_C_32F, HIP_C_32F, HIP_C_32F, HIP_C_32F)
    TYPED_MATMUL(complex128, HIP_C_64F, HIP_C_64F, HIP_C_64F, HIP_C_64F)
  } else {
    return xla::Internal("Unexpected operand types for hipblaslt matmul");
  }
#undef TYPED_MATMUL
  return plan;
}

absl::StatusOr<BlasLt::MatmulPlanPtr> BlasLt::GetMatmulPlan(
    const gpu::GemmConfig& cfg, Epilogue epilogue) const {
  if (cfg.output_layout.dtype != xla::C64 &&
      cfg.output_layout.dtype != xla::C128) {
    return GetHipBlasLtMatmulPlan(cfg, epilogue);
  }

  // Older hipBLASLt rejects the complex matmul descriptor outright, and a newer
  // one can still have no kernels for this device, so test both rather than the
  // ROCm version XLA was built against.
  auto plan = GetHipBlasLtMatmulPlan(cfg, epilogue);
  if (plan.ok()) {
    auto algorithms = (*plan)->GetAlgorithms(/*max_algorithm_count=*/1,
                                             kComplexProbeMaxWorkspaceBytes);
    if (algorithms.ok() && !algorithms->empty()) {
      return plan;
    }
  }

  TF_RET_CHECK(epilogue == Epilogue::kDefault)
      << "rocBLAS complex fallback does not support epilogues (bias, GELU, "
         "etc.); got epilogue="
      << static_cast<int>(epilogue);
  VLOG(1) << "hipBLASLt offers no complex GEMM algorithm here; routing "
          << xla::primitive_util::LowercasePrimitiveTypeName(
                 cfg.output_layout.dtype)
          << " matmul to rocBLAS";
  return std::make_unique<RocBlasGemmPlan>(*this, cfg);
}

absl::Status BlasLt::RocBlasGemmPlan::ExecuteOnStream(
    Stream* stream, const gpu::BlasLt::MemoryArgs& args,
    blas::ProfileResult* profile_result) const {
  blas::BlasSupport* blas = blas_lt_.executor_->AsBlas();
  if (blas == nullptr) {
    return absl::InternalError(
        "No BLAS support for stream (complex rocBLAS fallback).");
  }

  // Replicate GemmConfig::GetMatrixDescriptors so rocBLAS receives the same
  // canonicalized (column-major output) descriptors the legacy GEMM path used.
  gpu::MatrixLayout lhs = cfg_.lhs_layout, rhs = cfg_.rhs_layout,
                    out = cfg_.output_layout;
  // Broadcast batch sizes like the regular hipBLASLt plan does.
  size_t batch_size = std::max(lhs.batch_size, rhs.batch_size);
  lhs.batch_size = batch_size;
  rhs.batch_size = batch_size;

  DeviceAddressBase a_buf = args.a, b_buf = args.b;
  bool must_swap_operands = gpu::MakeOutputColumnMajor(lhs, rhs, out);
  if (must_swap_operands) {
    std::swap(a_buf, b_buf);
  }

  auto transpose_of = [](const gpu::MatrixLayout& l) {
    return l.order == gpu::MatrixLayout::Order::kColumnMajor
               ? blas::Transpose::kNoTranspose
               : blas::Transpose::kTranspose;
  };
  blas::Transpose trans_a = transpose_of(lhs), trans_b = transpose_of(rhs);

  const uint64_t m = out.num_rows, n = out.num_cols, k = lhs.num_cols;
  const int lda = static_cast<int>(lhs.leading_dim_stride),
            ldb = static_cast<int>(rhs.leading_dim_stride),
            ldc = static_cast<int>(out.leading_dim_stride);

  ABSL_ASSIGN_OR_RETURN(blas::DataType dtype, gpu::AsBlasDataType(out.dtype));

  // rocBLAS GEMM accumulates in-place into the output buffer. When beta != 0
  // and C and D are distinct buffers, stage C into D first.
  DeviceAddressBase out_buf = args.d;
  if (cfg_.beta != 0.0 && args.c.opaque() != args.d.opaque()) {
    ABSL_RETURN_IF_ERROR(stream->Memcpy(&out_buf, args.c, out_buf.size()));
  }

  const blas::CallContext context = blas::CallContext::kNone;
  const EngineOptions engine_options{};

  auto run = [&](auto alpha, auto beta) -> absl::Status {
    if (batch_size != 1) {
      return blas->DoBlasGemmStridedBatched(
          stream, trans_a, trans_b, m, n, k, dtype, &alpha, a_buf, lda,
          lhs.batch_stride, b_buf, ldb, rhs.batch_stride, &beta, &out_buf, ldc,
          out.batch_stride, static_cast<int>(batch_size), engine_options,
          context);
    }
    return blas->DoBlasGemm(stream, trans_a, trans_b, m, n, k, dtype, &alpha,
                            a_buf, lda, b_buf, ldb, &beta, &out_buf, ldc,
                            engine_options, context);
  };

  if (out.dtype == xla::C64) {
    xla::complex64 alpha(static_cast<float>(cfg_.alpha.real()),
                         static_cast<float>(cfg_.alpha.imag()));
    xla::complex64 beta(static_cast<float>(cfg_.beta), 0.0f);
    return run(alpha, beta);
  }
  xla::complex128 alpha = cfg_.alpha;
  xla::complex128 beta(cfg_.beta, 0.0);
  return run(alpha, beta);
}

absl::Status BlasLt::RegularMatmulPlan::ExecuteOnStream(
    Stream* stream, const gpu::BlasLt::MemoryArgs& args,
    blas::ProfileResult* profile_result) const {
  absl::MutexLock plan_lock(plan_mu_);
  if (!algorithm_.has_value()) {
    return absl::InternalError(
        "Algorithm must be set before calling ExecuteOnStream!");
  }
  // The algorithms depend on whether a D scale was set at query time.
  if (has_d_scale_ != (args.d_scale != nullptr)) {
    return xla::InvalidArgument(
        "hipBLASLt plan created %s a D scale but called %s one.",
        has_d_scale_ ? "with" : "without", has_d_scale_ ? "without" : "with");
  }
  DeviceAddressBase a = args.a, b = args.b;
  DeviceAddressBase a_scale = args.a_scale, b_scale = args.b_scale;
  if (must_swap_operands_) {
    std::swap(a, b);
    std::swap(a_scale, b_scale);
  }

  std::unique_ptr<EventBasedTimer> timer;
  if (profile_result != nullptr) {
    ABSL_ASSIGN_OR_RETURN(timer, stream->CreateEventBasedTimer(
                                profile_result->warmup_run_executed()));
  }

  void* workspace_addr = nullptr;
  uint64_t workspace_size = workspace_size_;
  if (workspace_size > 0) {
    if (args.scratch_allocator != nullptr) {
      ABSL_ASSIGN_OR_RETURN(DeviceAddress<uint8_t> alloc,
                       args.scratch_allocator->AllocateBytes(workspace_size));
      workspace_addr = gpu::GpuMemoryMutable(&alloc);
    } else {
      workspace_addr = args.workspace.opaque();
      size_t new_size = args.workspace.size();
      TF_RET_CHECK(workspace_addr != nullptr && new_size >= workspace_size);
      workspace_size = new_size;
    }
  }

  {
    absl::MutexLockMaybe rocroller_lock(MayUseRocRoller(op_desc_.scale_mode())
                                            ? &blas_lt_.rocroller_mu_
                                            : nullptr);
    absl::MutexLock lock(blas_lt_.mu_);
    TF_RET_CHECK(blas_lt_.handle_ != nullptr);
    if (op_desc_.has_bias_epilogue() && args.bias != nullptr) {
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                              args.bias.opaque()));
    }

    if (a_scale != nullptr) {
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                              a_scale.opaque()));
    }
    if (b_scale != nullptr) {
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                              b_scale.opaque()));
    }
    if (args.c_scale != nullptr) {
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                              args.c_scale.opaque()));
    }
    if (args.d_scale != nullptr) {
      ABSL_RETURN_IF_ERROR(SetAttr(op_desc_.get(),
                              HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                              args.d_scale.opaque()));
    }
    if (args.d_amax != nullptr) {
      return absl::InternalError("hipblaslt does not support amax");
    }
    if (args.aux != nullptr) {
      return absl::InternalError(
          "hipblaslt does not support auxiliary inputs / outputs");
    }

    std::unique_ptr<ActivateContext> activation =
        blas_lt_.executor_->Activate();

    SE_HIPBLAS_RETURN_IF_ERROR(hipblasLtMatmul(
        blas_lt_.handle_.get(), op_desc_.get(), &alpha_[0], a.opaque(),
        a_desc_.get(), b.opaque(), b_desc_.get(), &beta_[0], args.c.opaque(),
        c_desc_.get(), args.d.opaque(), d_desc_.get(), &algorithm_.value(),
        workspace_addr, workspace_size,
        absl::bit_cast<hipStream_t>(
            stream->platform_specific_handle().stream)));
  }

  if (profile_result != nullptr) {
    ABSL_ASSIGN_OR_RETURN(absl::Duration elapsed, timer->GetElapsedDuration());
    // set algorithm ID to be unique (otherwise it gets kDefaultAlgorithm ID)
    profile_result->set_algorithm(hipblaslt_ext::getIndexFromAlgo(*algorithm_));
    profile_result->set_is_valid(true);
    profile_result->set_elapsed_time_in_ms(absl::ToDoubleMilliseconds(elapsed));
  }
  return absl::OkStatus();
}

auto BlasLt::GroupedMatmulPlan::GetAlgorithms(size_t max_algorithm_count,
                                              size_t max_workspace_size) const
    -> absl::StatusOr<std::vector<MatmulAlgorithm>> {
  absl::MutexLock plan_lock(plan_mu_);
  std::unique_ptr<ActivateContext> activation = blas_lt_.executor_->Activate();

  TF_RET_CHECK(grouped_gemm_ != nullptr) << "Grouped GEMM is not initialized";
  grouped_gemm_->setMaxWorkspaceBytes(max_workspace_size);
  hipblasLtHandle_t handle;
  {
    absl::MutexLock lock(blas_lt_.mu_);
    TF_RET_CHECK(blas_lt_.handle_ != nullptr);
    handle = blas_lt_.handle_.get();
  }

  // Not under mu_, as in RegularMatmulPlan::GetAlgorithms: the first
  // GetAllAlgos call can take several seconds. RocRoller queries serialize on
  // rocroller_mu_ instead.
  const ProblemType& problem = problem_type_;
  hipblaslt_libstdcxx::Vector<hipblasLtMatmulHeuristicResult_t> heuristicResult;
  std::vector<MatmulAlgorithm> algorithms;
  algorithms.reserve(max_algorithm_count);
  {
    absl::MutexLockMaybe rocroller_lock(MayUseRocRoller(gpu::ScaleMode::kNone)
                                            ? &blas_lt_.rocroller_mu_
                                            : nullptr);
    hipblasStatus_t status = hipblaslt_libstdcxx::GetAllAlgos(
        handle, hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM, problem.op_a,
        problem.op_b, problem.type_a, problem.type_b, problem.type_c,
        problem.type_d, problem.compute_type, heuristicResult);
    SE_HIPBLAS_RETURN_IF_ERROR(status);
    VLOG(2) << "Total heuristics found: " << heuristicResult.size();
    for (hipblasLtMatmulHeuristicResult_t& result : heuristicResult) {
      if (algorithms.size() >= max_algorithm_count) {
        break;
      }
      size_t workspace_size = 0;
      if ((result.state == HIPBLAS_STATUS_SUCCESS) &&
          (grouped_gemm_->isAlgoSupported(result.algo, workspace_size) ==
           HIPBLAS_STATUS_SUCCESS)) {
        algorithms.push_back({result.algo, result.workspaceSize});
      }
    }
  }

  VLOG(2) << "Grouped GEMM algorithms found with epilogue "
          << static_cast<int>(epilogue_) << ": " << algorithms.size();

  return std::move(algorithms);
}

absl::Status BlasLt::GroupedMatmulPlan::DoInitialize(
    blas::ComputationType compute_type, Epilogue epilogue) {
  epilogue_ = epilogue;
  auto batch_stride_a = (cfg_.m * cfg_.k);
  auto batch_stride_b = (cfg_.n * cfg_.k);
  if (cfg_.ragged_mode == gpu::RaggedDotMode::kRaggedNonContracting) {
    if (cfg_.must_swap_operands) {
      batch_stride_a *= cfg_.group_count;
    } else {
      batch_stride_b *= cfg_.group_count;
    }
  }

  hipblaslt_libstdcxx::Vector<int64_t> v_m(cfg_.group_count, cfg_.m),
      v_n(cfg_.group_count, cfg_.n), v_k(cfg_.group_count, cfg_.k),
      v_batch_count(cfg_.group_count, cfg_.batch_count),
      v_lda(cfg_.group_count, cfg_.lhs_leading_dim_stride),
      v_ldb(cfg_.group_count, cfg_.rhs_leading_dim_stride),
      v_ldc(cfg_.group_count, cfg_.output_leading_dim_stride),
      v_ldd(cfg_.group_count, cfg_.output_leading_dim_stride),
      v_strideA(cfg_.group_count, batch_stride_a),
      v_strideB(cfg_.group_count, batch_stride_b),
      v_strideC(cfg_.group_count, (cfg_.m * cfg_.n)),
      v_strideD(cfg_.group_count, (cfg_.m * cfg_.n));

  switch (cfg_.ragged_mode) {
    case gpu::RaggedDotMode::kRaggedNonContracting: {
      if (cfg_.must_swap_operands) {
        // ragged dimension in the n dimension
        std::fill(v_n.begin() + 1, v_n.end(), 1);
      } else {
        std::fill(v_m.begin() + 1, v_m.end(), 1);
      }
      break;
    }
    case gpu::RaggedDotMode::kRaggedContracting: {
      std::fill(v_k.begin() + 1, v_k.end(), 1);
      break;
    }
    case gpu::RaggedDotMode::kRaggedBatch: {
      std::fill(v_batch_count.begin() + 1, v_batch_count.end(), 1);
      break;
    }
  }

  hipblaslt_libstdcxx::Vector<hipblaslt_ext::GemmEpilogue> epilogues(
      cfg_.group_count);
  hipblaslt_libstdcxx::Vector<hipblaslt_ext::GemmInputs> inputs(
      cfg_.group_count);

  // Convert the epilogue from the stored member variable
  ABSL_ASSIGN_OR_RETURN(auto hip_epilogue, AsHipblasLtEpilogue(epilogue));

  float salpha = cfg_.alpha.real();
  float sbeta = cfg_.beta;
  // Dummy bias pointer for initialization (similar to A, B, C, D)
  static void* dummy_bias = reinterpret_cast<void*>(~0ULL);

  for (int64_t i = 0; i < cfg_.group_count; i++) {
    epilogues[i].setMode(hip_epilogue);
    // Set bias data type and dummy bias pointer for bias epilogues
    if (epilogue == Epilogue::kBias || epilogue == Epilogue::kBiasThenReLU ||
        epilogue == Epilogue::kBiasThenGELU ||
        epilogue == Epilogue::kBiasThenSILU) {
      epilogues[i].setBiasDataType(AsHipblasDataType(cfg_.type_d));
      inputs[i].setBias(dummy_bias);
    }
    inputs[i].setA(reinterpret_cast<void*>(~0ULL));
    inputs[i].setB(reinterpret_cast<void*>(~0ULL));
    inputs[i].setC(reinterpret_cast<void*>(~0ULL));
    inputs[i].setD(reinterpret_cast<void*>(~0ULL));
    inputs[i].setAlpha(static_cast<void*>(&salpha));
    inputs[i].setBeta(static_cast<void*>(&sbeta));
  }

  hipblaslt_ext::GemmProblemType problem(
      AsHipblasOperation(cfg_.trans_a), AsHipblasOperation(cfg_.trans_b),
      AsHipblasDataType(cfg_.type_a), AsHipblasDataType(cfg_.type_b),
      AsHipblasDataType(cfg_.type_c), AsHipblasDataType(cfg_.type_d),
      AsHipblasComputeType(compute_type));

  absl::MutexLock plan_lock(plan_mu_);
  absl::MutexLock lock(blas_lt_.mu_);
  problem_type_ = ProblemType{problem.getOpA(),        problem.getOpB(),
                              problem.getTypeA(),      problem.getTypeB(),
                              problem.getTypeC(),      problem.getTypeD(),
                              problem.getTypeCompute()};
  grouped_gemm_ = std::make_unique<hipblaslt_ext::GroupedGemm>(
      blas_lt_.handle_.get(), problem.getOpA(), problem.getOpB(),
      problem.getTypeA(), problem.getTypeB(), problem.getTypeC(),
      problem.getTypeD(), problem.getTypeCompute());

  // Note that Matrices given to HipBlasLt Group-Gemm
  // are expected to be in COLUMN-MAJOR order.

  SE_HIPBLAS_RETURN_IF_ERROR(hipblaslt_libstdcxx::GroupedGemmSetProblem(
      grouped_gemm_.get(), v_m, v_n, v_k, v_batch_count, v_lda, v_ldb, v_ldc,
      v_ldd, v_strideA, v_strideB, v_strideC, v_strideD, epilogues, inputs,
      problem));

  // UserArgument is expecting specific code for activation and bias types.
  // These are defined by the hipBLASLt library during the problem
  // initialization. However, as the current implementation explicity sets all
  // UserArgument parameters in the "GroupGemmUpdateArgs" kernels to avoid an
  // extra copy from host to device memory, we need a to retrieve these codes
  // and pass them to the "GroupGemmUpdateArgs" kernel to be set in the final
  // UserArgument that will be used to perform the group-gemm operation. Note
  // that we opt for this method because these codes does not appear to
  // correspond to any public enum exposed by hipBLASLt. Thus, retrieving these
  // code from the library defined UserArgument makes it more robust to
  // different versions of hipBLASLt.

  // Get default UserArguments from hipBLASLt and save required parameters
  auto default_ua =
      std::make_unique<hipblaslt_ext::UserArguments[]>(cfg_.group_count);
  SE_HIPBLAS_RETURN_IF_ERROR(
      grouped_gemm_->getDefaultValueForDeviceUserArguments(
          static_cast<void*>(default_ua.get())));
  // The ragged-dot API enforce that activation and bias types are the same
  // for all the gemm operations.
  // We can therefore only retrieve/verify value of the first gemm op.
  activation_type_ = default_ua[0].activationType;
  bias_type_ = default_ua[0].biasType;
  // Verify that act0 and act1 are 0 as they are forced to 0 in the userarg
  // update kernels
  TF_RET_CHECK(default_ua[0].act0 == 0.0f)
      << "Expected act0 == 0 in hipBLASLt default UserArguments, got "
      << default_ua[0].act0;
  TF_RET_CHECK(default_ua[0].act1 == 0.0f)
      << "Expected act1 == 0 in hipBLASLt default UserArguments, got "
      << default_ua[0].act1;
  return absl::OkStatus();
}

absl::StatusOr<BlasLt::MatmulPlanPtr> BlasLt::GetMatmulPlan(
    const gpu::GroupedGemmConfig& cfg, Epilogue epilogue) const {
  auto compute_type = cfg.compute_type;
  if (!compute_type) {  // obtain compute_type unless provided by the user
    ABSL_ASSIGN_OR_RETURN(xla::PrimitiveType primitive_type_a,
                     gpu::AsXlaPrimitiveType(cfg.type_a));
    ABSL_ASSIGN_OR_RETURN(xla::PrimitiveType primitive_type_d,
                     gpu::AsXlaPrimitiveType(cfg.type_d));
    ABSL_ASSIGN_OR_RETURN(
        compute_type,
        gpu::GetBlasComputationType(
            cfg.precision_algorithm, primitive_type_a, primitive_type_d,
            cfg.compute_precision,
            executor_->GetDeviceDescription().gpu_compute_capability()));
  }

  auto plan = std::make_unique<GroupedMatmulPlan>(*this, cfg);
  ABSL_RETURN_IF_ERROR(plan->DoInitialize(*compute_type, epilogue));
  return plan;
}

absl::Status BlasLt::GroupedMatmulPlan::ExecuteOnStream(
    Stream* stream, const MemoryArgs& args,
    blas::ProfileResult* profile_result) const {
  absl::MutexLock plan_lock(plan_mu_);
  if (!algorithm_.has_value()) {
    return absl::InternalError(
        "Algorithm must be set before calling ExecuteOnStream!");
  }

  absl::MutexLockMaybe rocroller_lock(MayUseRocRoller(gpu::ScaleMode::kNone)
                                          ? &blas_lt_.rocroller_mu_
                                          : nullptr);
  absl::MutexLock lock(blas_lt_.mu_);

  // The first chunk of the workspace is reserved for userargs.
  if (algorithm_dirty_ || !args.workspace.IsSameAs(saved_address_workspace_)) {
    void* addr_workspace = static_cast<void*>(
        static_cast<uint8_t*>(args.workspace.opaque()) +
        sizeof(hipblaslt_ext::UserArguments) * cfg_.group_count);
    SE_HIPBLAS_RETURN_IF_ERROR(
        grouped_gemm_->initialize(*algorithm_, addr_workspace));
    algorithm_dirty_ = false;
    saved_address_workspace_ = args.workspace;
  }

  auto ByteWidth = [](blas::DataType ty) -> uint32_t {
    switch (ty) {
      case blas::DataType::kInt8:
      case blas::DataType::kF8E5M2:
      case blas::DataType::kF8E4M3FN:
      case blas::DataType::kF8E5M2FNUZ:
      case blas::DataType::kF8E4M3FNUZ:
      case blas::DataType::kF8E4M3:
      case blas::DataType::kF8E3M4:
      case blas::DataType::kF8E8M0FNU:
        return 1;
      case blas::DataType::kBF16:
      case blas::DataType::kHalf:
        return 2;
      case blas::DataType::kFloat:
      case blas::DataType::kInt32:
        return 4;
      case blas::DataType::kComplexFloat:
      case blas::DataType::kDouble:
      case blas::DataType::kInt64:
        return 8;
      case blas::DataType::kComplexDouble:
        return 16;
      default:
        LOG(FATAL) << "Unknown DataType " << static_cast<int32_t>(ty);
    }
  };

  DeviceAddressBase a = args.a, b = args.b;
  if (cfg_.must_swap_operands) {
    std::swap(a, b);
  }
  const DeviceAddressBase& d_userArgs = args.workspace;

  auto group_size_bytewidth =
      (cfg_.ragged_mode != gpu::RaggedDotMode::kRaggedBatch)
          ? static_cast<size_t>(args.group_sizes.size() /
                                (cfg_.group_count * cfg_.batch_count))
          : static_cast<size_t>(args.group_sizes.size() / cfg_.group_count);

  std::unique_ptr<EventBasedTimer> timer;

  if (profile_result != nullptr) {
    ABSL_ASSIGN_OR_RETURN(timer, stream->CreateEventBasedTimer(
                                profile_result->warmup_run_executed()));
  }

  uint32_t strideA1 = cfg_.lhs_leading_dim_stride;
  uint32_t strideA2 = cfg_.m * cfg_.k;
  uint32_t strideB1 = cfg_.rhs_leading_dim_stride;
  uint32_t strideB2 = cfg_.n * cfg_.k;
  if (cfg_.ragged_mode == gpu::RaggedDotMode::kRaggedNonContracting) {
    if (cfg_.must_swap_operands) {
      strideA2 *= cfg_.group_count;
    } else {
      strideB2 *= cfg_.group_count;
    }
  }
  uint32_t strideC1 = cfg_.c_leading_dim_stride;
  uint32_t strideC2 = cfg_.m * cfg_.n;
  uint32_t strideD1 = cfg_.output_leading_dim_stride;
  uint32_t strideD2 = cfg_.m * cfg_.n;

  auto hip_stream =
      absl::bit_cast<hipStream_t>(stream->platform_specific_handle().stream);

  bool has_matrix_bias = (cfg_.beta != 0.0);

  // Convert element strides to byte strides. The operand swap is applied first
  // so each stride is premultiplied by its own operand's element width, which
  // lets the kernel skip the per-element width shift.
  uint64_t stride_a_bytes = static_cast<uint64_t>(cfg_.stride_ragged_dim);
  uint64_t stride_b_bytes = static_cast<uint64_t>(cfg_.stride_group_dim);
  if (cfg_.must_swap_operands) {
    std::swap(stride_a_bytes, stride_b_bytes);
  }
  stride_a_bytes *= ByteWidth(cfg_.type_a);
  stride_b_bytes *= ByteWidth(cfg_.type_b);
  uint64_t c_stride_ragged_dim_bytes =
      static_cast<uint64_t>(cfg_.c_stride_ragged_dim) * ByteWidth(cfg_.type_c);
  uint64_t output_stride_ragged_dim_bytes =
      static_cast<uint64_t>(cfg_.output_stride_ragged_dim) *
      ByteWidth(cfg_.type_d);

  GroupGemmUpdateArgsParams update_args_params{
      /*args=*/d_userArgs,
      /*a=*/a,
      /*b=*/b,
      /*c=*/args.c,
      /*d=*/args.d,
      /*bias=*/args.bias,
      /*group_sizes=*/args.group_sizes,
      /*group_size_bytewidth=*/static_cast<uint8_t>(group_size_bytewidth),
      stride_a_bytes,
      stride_b_bytes,
      c_stride_ragged_dim_bytes,
      output_stride_ragged_dim_bytes,
      cfg_.must_swap_operands,
      /*m=*/static_cast<uint32_t>(cfg_.m),
      /*n=*/static_cast<uint32_t>(cfg_.n),
      /*k=*/static_cast<uint32_t>(cfg_.k),
      /*batch=*/static_cast<uint32_t>(cfg_.batch_count),
      strideA1,
      strideA2,
      strideB1,
      strideB2,
      strideC1,
      strideC2,
      strideD1,
      strideD2,
      cfg_.ragged_mode,
      /*num_gemms=*/static_cast<uint32_t>(cfg_.group_count),
      activation_type_,
      bias_type_,
      has_matrix_bias,
  };
  GroupGemmUpdateArgs(hip_stream, update_args_params);

  SE_HIPBLAS_RETURN_IF_ERROR(
      grouped_gemm_->run(d_userArgs.opaque(), hip_stream));

  // The profiling has not been tested yet
  if (profile_result != nullptr) {
    ABSL_ASSIGN_OR_RETURN(absl::Duration elapsed, timer->GetElapsedDuration());
    // set algorithm ID to be unique (otherwise it gets kDefaultAlgorithm ID)
    profile_result->set_algorithm(hipblaslt_ext::getIndexFromAlgo(*algorithm_));
    profile_result->set_is_valid(true);
    profile_result->set_elapsed_time_in_ms(absl::ToDoubleMilliseconds(elapsed));
  }
  return absl::OkStatus();
}

}  // namespace rocm

}  // namespace stream_executor
