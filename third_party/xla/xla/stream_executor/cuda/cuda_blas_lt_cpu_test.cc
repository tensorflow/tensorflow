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

#include <cstdint>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "third_party/gpus/cuda/include/cublasLt.h"
#include "third_party/gpus/cuda/include/cublas_api.h"
#include "third_party/gpus/cuda/include/library_types.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/cuda/cuda_blas_lt.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/xla_data.pb.h"

namespace stream_executor::cuda {
namespace {

// These tests exercise host-only cuBLASLt descriptor and plan creation and
// teardown without initializing the CUDA platform or requiring a GPU (which
// also catches CFI issues on the cuBLASLt destroy boundary).

TEST(CudaBlasLtCpuTest, MatrixLayoutCreateAndDestroy) {
  constexpr int64_t kDim = 32;
  gpu::MatrixLayout spec(xla::PrimitiveType::F32, kDim, kDim,
                         gpu::MatrixLayout::Order::kRowMajor);
  ASSERT_OK_AND_ASSIGN(BlasLt::MatrixLayout layout,
                       BlasLt::MatrixLayout::Create(spec));
  EXPECT_NE(layout.get(), nullptr);
  EXPECT_EQ(layout.type(), CUDA_R_32F);
}

TEST(CudaBlasLtCpuTest, MatmulDescCreateAndDestroy) {
  ASSERT_OK_AND_ASSIGN(BlasLt::MatmulDesc desc,
                       BlasLt::MatmulDesc::Create(blas::ComputationType::kF32,
                                                  blas::DataType::kFloat));
  EXPECT_NE(desc.get(), nullptr);
  EXPECT_EQ(desc.compute_type(), CUBLAS_COMPUTE_32F);
  EXPECT_EQ(desc.scale_type(), CUDA_R_32F);
  EXPECT_EQ(desc.pointer_mode(), CUBLASLT_POINTER_MODE_HOST);
}

TEST(CudaBlasLtCpuTest, GetMatmulPlanAndDestroy) {
  constexpr int64_t kDim = 32;
  gpu::MatrixLayout layout(xla::PrimitiveType::F32, kDim, kDim,
                           gpu::MatrixLayout::Order::kColumnMajor);
  // Set compute_type explicitly so GetMatmulPlan does not query a device
  // description from the executor.
  gpu::GemmConfig cfg = {
      layout,                           // lhs_layout
      layout,                           // rhs_layout
      layout,                           // c_layout
      layout,                           // output_layout
      {1.0, 0.0},                       // alpha
      0.0,                              // beta
      0,                                // compute_precision
      xla::PrecisionConfig::ALG_UNSET,  // precision_algorithm
      std::nullopt,                     // algorithm
      false,                            // grad_x
      false,                            // grad_y
      gpu::ScaleMode::kNone,            // scale_mode
      blas::ComputationType::kF32,      // compute_type
  };

  BlasLt blas_lt(/*executor=*/nullptr);
  ASSERT_OK_AND_ASSIGN(
      gpu::BlasLt::MatmulPlanPtr plan,
      blas_lt.GetMatmulPlan(cfg, gpu::BlasLt::Epilogue::kDefault));
  ASSERT_NE(plan, nullptr);
  plan.reset();
}

}  // namespace
}  // namespace stream_executor::cuda
