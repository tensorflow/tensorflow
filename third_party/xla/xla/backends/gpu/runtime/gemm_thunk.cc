/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/gemm_thunk.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/traced_command.h"
#include "xla/primitive_util.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/buffer_allocation.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/nvtx_utils.h"

namespace xla {
namespace gpu {

namespace {

bool IsTf32Allowed(PrecisionConfig::Algorithm algorithm,
                   int64_t compute_precision) {
  if (algorithm == PrecisionConfig::ALG_UNSET) {
    return compute_precision <= 1;
  }

  return algorithm_util::HasTf32InputType(algorithm);
}

template <typename Scale, typename Input, typename Output>
absl::Status DoGemmWithAlgorithm(const se::gpu::MatrixDescriptor& lhs,
                                 const se::gpu::MatrixDescriptor& rhs,
                                 const se::gpu::OutputMatrixDescriptor& output,
                                 se::DeviceAddressBase workspace, Scale alpha,
                                 Scale beta, se::Stream* stream,
                                 PrecisionConfig::Algorithm precision_algorithm,
                                 se::blas::AlgorithmType algorithm,
                                 se::blas::ComputePrecision compute_precision,
                                 const se::EngineOptions& engine_options,
                                 se::blas::ProfileResult* profile_result,
                                 se::blas::CallContext context) {
  CHECK(output.transpose == se::blas::Transpose::kNoTranspose);
  PrimitiveType lhs_type = primitive_util::NativeToPrimitiveType<Input>();
  PrimitiveType output_type = primitive_util::NativeToPrimitiveType<Output>();
  ABSL_ASSIGN_OR_RETURN(
      se::blas::ComputationType computation_type,
      se::gpu::GetBlasComputationType(
          precision_algorithm, lhs_type, output_type, compute_precision,
          stream->parent()->GetDeviceDescription().gpu_compute_capability()));
  se::DeviceAddress<Output> output_data(output.data);

  // Set a workspace for all Blas operations launched below.
  auto* blas = stream->parent()->AsBlas();
  if (blas == nullptr) {
    return absl::InternalError("No Blas support for stream");
  }

  se::blas::BlasSupport::ScopedWorkspace scoped_workspace(blas, &workspace);

  if (output.batch_size != 1) {
    return blas->BlasGemmStridedBatchedWithAlgorithm(
        stream, lhs.transpose, rhs.transpose, output.m, output.n, output.k,
        alpha, lhs.cast<Input>(), lhs.leading_dim_stride, lhs.batch_stride,
        rhs.cast<Input>(), rhs.leading_dim_stride, rhs.batch_stride, beta,
        &output_data, output.leading_dim_stride, output.batch_stride,
        output.batch_size, computation_type, algorithm, engine_options,
        profile_result, context);
  }
  return blas->BlasGemmWithAlgorithm(
      stream, lhs.transpose, rhs.transpose, output.m, output.n, output.k, alpha,
      lhs.cast<Input>(), lhs.leading_dim_stride, rhs.cast<Input>(),
      rhs.leading_dim_stride, beta, &output_data, output.leading_dim_stride,
      computation_type, algorithm, engine_options, profile_result, context);
}

template <typename Scale, typename Input, typename Output>
absl::Status DoGemm(const se::gpu::MatrixDescriptor& lhs,
                    const se::gpu::MatrixDescriptor& rhs,
                    const se::gpu::OutputMatrixDescriptor& output,
                    se::DeviceAddressBase workspace, Scale alpha, Scale beta,
                    se::Stream* stream,
                    PrecisionConfig::Algorithm precision_algorithm,
                    std::optional<se::blas::AlgorithmType> algorithm,
                    se::blas::ComputePrecision compute_precision,
                    const se::EngineOptions& engine_options,
                    se::blas::ProfileResult* profile_result,
                    se::blas::CallContext context) {
  CHECK(output.transpose == se::blas::Transpose::kNoTranspose);
  se::DeviceAddress<Output> output_data(output.data);
  auto* blas = stream->parent()->AsBlas();
  if (blas == nullptr) {
    return absl::InternalError("No Blas support for stream");
  }

  if (algorithm) {
    return DoGemmWithAlgorithm<Scale, Input, Output>(
        lhs, rhs, output, workspace, alpha, beta, stream, precision_algorithm,
        *algorithm, compute_precision, engine_options, profile_result, context);
  }

  // Set a workspace for all Blas operations launched below.
  se::blas::BlasSupport::ScopedWorkspace scoped_workspace(blas, &workspace);

  if (output.batch_size != 1) {
    return blas->BlasGemmStridedBatched(
        stream, lhs.transpose, rhs.transpose, output.m, output.n, output.k,
        alpha, lhs.cast<Input>(), lhs.leading_dim_stride, lhs.batch_stride,
        rhs.cast<Input>(), rhs.leading_dim_stride, rhs.batch_stride, beta,
        &output_data, output.leading_dim_stride, output.batch_stride,
        output.batch_size, engine_options, context);
  }

  return blas->BlasGemm(stream, lhs.transpose, rhs.transpose, output.m,
                        output.n, output.k, alpha, lhs.cast<Input>(),
                        lhs.leading_dim_stride, rhs.cast<Input>(),
                        rhs.leading_dim_stride, beta, &output_data,
                        output.leading_dim_stride, engine_options, context);
}

absl::Status RunGemm(
    const GemmConfig& config, se::DeviceAddressBase lhs_buffer,
    se::DeviceAddressBase rhs_buffer, se::DeviceAddressBase output_buffer,
    se::DeviceAddressBase workspace_buffer, bool deterministic_ops,
    se::Stream* stream,
    std::optional<se::blas::AlgorithmType> algorithm = std::nullopt,
    se::blas::ProfileResult* profile_result = nullptr) {
  VLOG(2) << "Executing a GemmThunk";

  ABSL_ASSIGN_OR_RETURN(
      GemmConfig::DescriptorsTuple desc,
      config.GetMatrixDescriptors(
          lhs_buffer, rhs_buffer, output_buffer,
          stream->parent()->GetDeviceDescription().gpu_compute_capability()));

  se::EngineOptions engine_options{
      deterministic_ops,
      /*allow_tf32=*/
      IsTf32Allowed(config.precision_algorithm, config.compute_precision),
      /*require_command_buffer=*/false};

  if (!algorithm) {
    algorithm = config.algorithm;
  }

  se::blas::CallContext context = se::blas::CallContext::kNone;
  if (config.grad_x) {
    context = desc.operands_swapped ? se::blas::CallContext::kBackpropInput2
                                    : se::blas::CallContext::kBackpropInput1;
  }
  if (config.grad_y) {
    context = desc.operands_swapped ? se::blas::CallContext::kBackpropInput1
                                    : se::blas::CallContext::kBackpropInput2;
  }

  std::tuple operand_types{config.lhs_layout.dtype, config.rhs_layout.dtype,
                           config.output_layout.dtype};

  // Skip degenerate gemm with memzero. In general this is not safe, because it
  // will suppress NaN propagation, however cuBLAS internally has exactly the
  // same optimization for compatibility with NETLIB implementation, so we are
  // not making things worse (and cuBLAS optimization is incompatible with CUDA
  // graphs, so we are making sure we do not trigger it).
  if (config.alpha.real() == 0.0 && config.alpha.imag() == 0.0 &&
      config.beta == 0.0) {
    return stream->MemZero(&output_buffer, output_buffer.size());
  }

#define TYPED_GEMM(SCALENTYPE, ATYPE, BTYPE, CTYPE)                         \
  if (operand_types == std::make_tuple(ATYPE, BTYPE, CTYPE)) {              \
    using NativeScaleType =                                                 \
        primitive_util::PrimitiveTypeToNative<SCALENTYPE>::type;            \
    using NativeAType = primitive_util::PrimitiveTypeToNative<ATYPE>::type; \
    using NativeCType = primitive_util::PrimitiveTypeToNative<CTYPE>::type; \
    return DoGemm<NativeScaleType, NativeAType, NativeCType>(               \
        desc.lhs, desc.rhs, desc.output, workspace_buffer,                  \
        static_cast<NativeScaleType>(config.alpha.real()),                  \
        static_cast<NativeScaleType>(config.beta), stream,                  \
        config.precision_algorithm, algorithm, config.compute_precision,    \
        engine_options, profile_result, context);                           \
  }

#define TYPED_GEMM_COMPLEX(SCALENTYPE, ATYPE, BTYPE, CTYPE)                 \
  if (operand_types == std::make_tuple(ATYPE, BTYPE, CTYPE)) {              \
    using NativeScaleType =                                                 \
        primitive_util::PrimitiveTypeToNative<SCALENTYPE>::type;            \
    using NativeAType = primitive_util::PrimitiveTypeToNative<ATYPE>::type; \
    using NativeCType = primitive_util::PrimitiveTypeToNative<CTYPE>::type; \
    return DoGemm<NativeScaleType, NativeAType, NativeCType>(               \
        desc.lhs, desc.rhs, desc.output, workspace_buffer,                  \
        static_cast<NativeScaleType>(config.alpha),                         \
        static_cast<NativeScaleType>(config.beta), stream,                  \
        config.precision_algorithm, algorithm, config.compute_precision,    \
        engine_options, profile_result, context);                           \
  }

  if (config.output_layout.dtype == S32) {
    if (!algorithm) {
      algorithm = se::blas::kDefaultGemmAlgo;
    }
    // TODO(tdanyluk): Investigate why don't we use the actual precision (and
    // algorithm) here? Why do we use the default?
    return DoGemmWithAlgorithm<int32_t, int8_t, int32_t>(
        desc.lhs, desc.rhs, desc.output, workspace_buffer,
        static_cast<int32_t>(config.alpha.real()),
        static_cast<int32_t>(config.beta), stream, PrecisionConfig::ALG_UNSET,
        *algorithm, se::blas::kDefaultComputePrecision, engine_options,
        profile_result, context);
  }

  TYPED_GEMM(F32, BF16, BF16, BF16)
  TYPED_GEMM(F32, F16, F16, F16)
  TYPED_GEMM(F32, S8, S8, F32)
  TYPED_GEMM(F32, BF16, BF16, F32)
  TYPED_GEMM(F32, F16, F16, F32)
  TYPED_GEMM(F32, F32, F32, F32)
  TYPED_GEMM(F64, F64, F64, F64)
  TYPED_GEMM_COMPLEX(C64, C64, C64, C64)
  TYPED_GEMM_COMPLEX(C128, C128, C128, C128)

#undef TYPED_GEMM
#undef TYPED_GEMM_COMPLEX
  return absl::InternalError(absl::StrCat(
      "Unexpected GEMM dtype: ",
      primitive_util::LowercasePrimitiveTypeName(config.lhs_layout.dtype), " ",
      primitive_util::LowercasePrimitiveTypeName(config.rhs_layout.dtype), " ",
      primitive_util::LowercasePrimitiveTypeName(config.output_layout.dtype)));
}

}  // namespace

GemmThunk::GemmThunk(ThunkInfo thunk_info, GemmConfig config,
                     const BufferAllocation::Slice& lhs_buffer,
                     const BufferAllocation::Slice& rhs_buffer,
                     const BufferAllocation::Slice& output_buffer,
                     std::optional<const BufferAllocation::Slice> workspace,
                     bool deterministic)
    : TracedCommand(Thunk::Kind::kGemm, std::move(thunk_info)),
      config_(std::move(config)),
      lhs_buffer_(lhs_buffer),
      rhs_buffer_(rhs_buffer),
      output_buffer_(output_buffer),
      workspace_(workspace),
      deterministic_(deterministic) {}

absl::Status GemmThunk::ExecuteOnStream(const ExecuteParams& params) {
  VLOG(3) << "Running GEMM thunk";
  const BufferAllocations& allocs = *params.buffer_allocations;
  se::DeviceAddressBase workspace(/*opaque=*/nullptr, /*size=*/0);
  if (workspace_.has_value()) {
    workspace = allocs.GetDeviceAddress(workspace_.value());
  }

  // Sanitizer initcheck may return false positives for TMA (DTCS-1123).
  auto output = allocs.GetDeviceAddress(output_buffer_);
  tsl::profiler::MarkMemoryInitialized(
      output.opaque(), output.size(),
      static_cast<tsl::profiler::StreamHandle>(
          params.stream->platform_specific_handle().stream));

  return RunGemm(config_, allocs.GetDeviceAddress(lhs_buffer_),
                 allocs.GetDeviceAddress(rhs_buffer_), output, workspace,
                 deterministic_, params.stream);
}

absl::Status GemmThunk::Initialize(const InitializeParams& params) {
  if (!params.executor->AsBlas()) {
    return absl::InternalError("Failed to initialize BLAS support");
  }
  return absl::OkStatus();
}

Thunk::BufferUses GemmThunk::buffer_uses() const {
  BufferUses res{
      BufferUse::Read(lhs_buffer_, config_.lhs_layout.ToShape()),
      BufferUse::Read(rhs_buffer_, config_.rhs_layout.ToShape()),
      BufferUse::Write(output_buffer_, config_.output_layout.ToShape()),
  };

  if (workspace_.has_value()) {
    res.push_back(BufferUse::Write(
        *workspace_, ShapeUtil::MakeShape(S8, {workspace_->size()})));
  }

  return res;
}

absl::StatusOr<ThunkProto> GemmThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  auto* gemm_thunk_proto = proto.mutable_gemm_thunk();
  *gemm_thunk_proto->mutable_gemm_config() = config_.ToProto();
  ABSL_ASSIGN_OR_RETURN(*gemm_thunk_proto->mutable_lhs_buffer(),
                   lhs_buffer_.ToProto());
  ABSL_ASSIGN_OR_RETURN(*gemm_thunk_proto->mutable_rhs_buffer(),
                   rhs_buffer_.ToProto());
  ABSL_ASSIGN_OR_RETURN(*gemm_thunk_proto->mutable_output_buffer(),
                   output_buffer_.ToProto());
  if (workspace_.has_value()) {
    ABSL_ASSIGN_OR_RETURN(*gemm_thunk_proto->mutable_workspace(),
                     workspace_.value().ToProto());
  }
  gemm_thunk_proto->set_deterministic(deterministic_);
  return proto;
}

absl::StatusOr<std::unique_ptr<GemmThunk>> GemmThunk::FromProto(
    ThunkInfo thunk_info, const GemmThunkProto& proto,
    absl::Span<const BufferAllocation> buffer_allocations) {
  ABSL_ASSIGN_OR_RETURN(stream_executor::gpu::GemmConfig config,
                   GemmConfig::FromProto(proto.gemm_config()));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice lhs_buffer,
                   BufferAllocation::Slice::FromProto(proto.lhs_buffer(),
                                                      buffer_allocations));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice rhs_buffer,
                   BufferAllocation::Slice::FromProto(proto.rhs_buffer(),
                                                      buffer_allocations));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice output_buffer,
                   BufferAllocation::Slice::FromProto(proto.output_buffer(),
                                                      buffer_allocations));
  std::optional<BufferAllocation::Slice> workspace;
  if (proto.has_workspace()) {
    ABSL_ASSIGN_OR_RETURN(workspace, BufferAllocation::Slice::FromProto(
                                    proto.workspace(), buffer_allocations));
  }
  return std::make_unique<GemmThunk>(thunk_info, GemmConfig(config), lhs_buffer,
                                     rhs_buffer, output_buffer, workspace,
                                     proto.deterministic());
}

}  // namespace gpu
}  // namespace xla
