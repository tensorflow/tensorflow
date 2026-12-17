/* Copyright 2021 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_LIBRARIES_CUBLAS_CUBLAS_SUPPORT_UTILS_H_
#define XLA_BACKENDS_GPU_LIBRARIES_CUBLAS_CUBLAS_SUPPORT_UTILS_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {
namespace gpu {

// Matrix multiplication rewritten into a GEMM custom call.
// All matrix multiplications should be rewritten as such custom calls
// after a GemmRewriter lowering pass.
bool IsCublasLtGemm(const HloInstruction& hlo);

// Legacy alias for IsCublasLtGemm that also includes legacy cublas.
bool IsCublasGemm(const HloInstruction& hlo);

// Matrix multiplication that calls into legacy cublas.
bool IsLegacyCublasMatmul(const HloInstruction& hlo);

// Matrix multiplication that calls into cublasLt.
bool IsCublasLtMatmul(const HloInstruction& hlo);

// Returns true if hlo is a non-fused cublasLt matmul (default epilogue,
// beta=0).
bool IsNonFusedCublasLtMatmul(const HloInstruction& hlo);

// Scaled matrix multiplication in FP8. Calls into cublasLt.
bool IsCublasLtMatmulF8(const HloInstruction& hlo);

// Block-scaled matrix multiplication in MX formats. Calls into hipBLASLt.
bool IsCublasLtMatmulMx(const HloInstruction& hlo);

// Matrix multiplication that calls into cublasLt-ext.
bool IsCublasLtGroupedMatmul(const HloInstruction& hlo);

// Triangular solve that calls into legacy cublas.
bool IsTriangularSolve(const HloInstruction& hlo);

// Returns true if the given dot is supported by cuBLAS. If `is_normalized` is
// false, checks whether the dot will be supported after DotDimensionNormalizer
// and GpuLayoutAssignment run.
absl::StatusOr<bool> IsCublasSupportedMatMul(
    const HloInstruction& dot, bool allow_matrix_vector_multiplication,
    bool is_normalized = true);

// A call to cuBLAS general matrix multiplication API.
inline constexpr absl::string_view kGemmCallTarget = "__cublas$gemm";

// A call to cuBLAS Lt API matrix multiplication.
inline constexpr absl::string_view kCublasLtMatmulCallTarget =
    "__cublas$lt$matmul";

// A call to cuBLASLt for scaled matrix multiplication in FP8.
inline constexpr absl::string_view kCublasLtMatmulF8CallTarget =
    "__cublas$lt$matmul$f8";

// A call to hipBLASLt for block-scaled matrix multiplication in MX formats.
inline constexpr absl::string_view kCublasLtMatmulMxCallTarget =
    "__cublas$lt$matmul$mx";

// A call to cuBLAS Lt Ext API Grouped matrix multiplication.
inline constexpr absl::string_view kCublasLtGroupedMatmulCallTarget =
    "__cublas$lt$groupedMatmul";

// A call to cuBLAS for a triangular solve.
//
// Like cudnn convolutions, this op returns a tuple (result, scratch_memory).
inline constexpr absl::string_view kTriangularSolveCallTarget =
    "__cublas$triangularSolve";

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_LIBRARIES_CUBLAS_CUBLAS_SUPPORT_UTILS_H_
