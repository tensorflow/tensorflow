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

#ifndef XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_KERNELS_H_
#define XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_KERNELS_H_

#include <cstdint>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Embedded KernelLoaderSpecs and optional static histogram attributes required
// to emit a multi-tile 1D Onesweep radix sort.
struct CubSortOnesweepKernelSpecs {
  stream_executor::KernelLoaderSpec histogram;
  // Statically extracted from the matched uncompressed CUBIN ELF when present;
  // nullopt when falling back to the full fatbinary (compressed-CUBIN or PTX
  // JIT builds), so callers should use a conservative occupancy fallback.
  std::optional<stream_executor::cuda::CudaKernelFuncAttributes>
      histogram_attrs;
  stream_executor::KernelLoaderSpec exclusive_sum;
  stream_executor::KernelLoaderSpec onesweep;
};

// Embedded KernelLoaderSpecs required to emit a multi-pass uniform segmented
// radix sort (primary and alternate radix bit widths).
struct CubSortSegmentedKernelSpecs {
  stream_executor::KernelLoaderSpec primary;
  stream_executor::KernelLoaderSpec alt;
};

// Returns the embedded KernelLoaderSpec for the unified SingleTile radix sort
// kernel (handling both unbatched and batched segments whose segment size fits
// within `CubRadixSortPolicySpec::single_tile.tile_items()`).
//
// Prefers the single-architecture CUBIN ELF matching `compute_capability`.
// When none can be extracted (for example, compressed-CUBIN or PTX-only
// builds), falls back to the fatbinary only if it embeds a CUBIN that can run
// on `compute_capability` or its highest JIT-eligible PTX entry maps to the
// same canonical policy tier as `CanonicalCubSortPolicySmVersion(cc.major)`.
//
// Kernel ABI:
// - Keys-only (arity 3): `(const Key* keys_in,
//                          Key* keys_out,
//                          int32_t segment_size)`
// - Pairs (arity 5):     `(const Key* keys_in,
//                          Key* keys_out,
//                          const Value* values_in,
//                          Value* values_out,
//                          int32_t segment_size)`
// Launch geometry: `BlockDim(num_segments)`,
// `ThreadDim(policy.single_tile.block_threads)`, with
// `0 <= segment_size <= policy.single_tile.tile_items()`. Input and output
// buffers must be non-aliasing.
absl::StatusOr<stream_executor::KernelLoaderSpec>
GetCubSortSingleTileKernelSpec(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability);

// Returns the embedded KernelLoaderSpecs (plus optional statically parsed
// histogram function attributes for occupancy calculation) for a multi-tile
// unbatched Onesweep radix sort.
//
// Prefers the single-architecture CUBIN ELF matching `compute_capability`,
// falling back to the fatbinary under the same fallback validation as
// `GetCubSortSingleTileKernelSpec`.
//
// Kernel ABIs (all pointer arguments must be non-aliasing):
// - `histogram` (arity 5):
//     `(CubGlobalOffset* d_bins_out, const Key* d_keys_in,
//       CubGlobalOffset num_items, int32_t begin_bit, int32_t end_bit)`
//     Launch geometry: `ThreadDim(policy.histogram.block_threads)`,
//     `BlockDim(histogram_grid)` bounded by SM occupancy and
//     `ceil(num_items / policy.histogram.tile_items())`. `d_bins_out`
//     (`num_passes * kCubSortOnesweepRadixDigits` elements) must be zeroed
//     before launch.
// - `exclusive_sum` (arity 4):
//     `(const CubGlobalOffset* d_bins_in, CubGlobalOffset* d_bins_out,
//       int32_t* d_ctrs_out, int32_t num_portions)`
//     Launch geometry: `BlockDim(num_passes)`,
//     `ThreadDim(kCubSortExclusiveSumBlockThreads)`. Computes out-of-place
//     exclusive prefix sums over each pass's 256 bins and zeroes all
//     `num_portions * num_passes` 256-byte-strided counter slots in
//     `d_ctrs_out`.
// - `onesweep`:
//   - Keys-only (arity 10):
//       `(int32_t* d_lookback, int32_t* d_ctrs, CubGlobalOffset* d_bins_out,
//         const CubGlobalOffset* d_bins_in, Key* d_keys_out,
//         const Key* d_keys_in, int64_t portion_item_offset,
//         int32_t portion_num_items, int32_t current_bit, int32_t num_bits)`
//   - Pairs (arity 12):
//       `(int32_t* d_lookback, int32_t* d_ctrs, CubGlobalOffset* d_bins_out,
//         const CubGlobalOffset* d_bins_in, Key* d_keys_out,
//         const Key* d_keys_in, Value* d_values_out, const Value* d_values_in,
//         int64_t portion_item_offset, int32_t portion_num_items,
//         int32_t current_bit, int32_t num_bits)`
//   Launch geometry per `(pass, portion)`:
//   `BlockDim(ceil(portion_num_items / policy.onesweep.tile_items()))`,
//   `ThreadDim(policy.onesweep.block_threads)`. `d_lookback` must be zeroed
//   before each portion launch; `d_bins_out` is `nullptr` on the final portion
//   of each pass; every non-final `portion_num_items` must be an exact multiple
//   of `policy.onesweep.tile_items()`.
absl::StatusOr<CubSortOnesweepKernelSpecs> GetCubSortOnesweepKernelSpecs(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability);

// Returns the embedded KernelLoaderSpecs (`primary` and `alt` radix bit-width
// policies) for a multi-pass uniform-segment batched radix sort.
//
// Prefers the single-architecture CUBIN ELF matching `compute_capability`,
// falling back to the fatbinary under the same fallback validation as
// `GetCubSortSingleTileKernelSpec`.
//
// Kernel ABI (shared by `primary` and `alt`):
// - Keys-only (arity 5): `(const Key* keys_in,
//                          Key* keys_out,
//                          int32_t segment_size,
//                          int32_t current_bit,
//                          int32_t pass_bits)`
// - Pairs (arity 7):     `(const Key* keys_in,
//                          Key* keys_out,
//                          const Value* values_in,
//                          Value* values_out,
//                          int32_t segment_size,
//                          int32_t current_bit,
//                          int32_t pass_bits)`
// Launch geometry per pass: `BlockDim(num_segments)`,
// `ThreadDim(policy.segmented.block_threads)` for `primary`
// (`1 <= pass_bits <= policy.segmented.radix_bits`) or
// `ThreadDim(policy.alt_segmented.block_threads)` for `alt`
// (`1 <= pass_bits <= policy.alt_segmented.radix_bits`). Each thread block
// sorts segment `blockIdx.x` at element offset `blockIdx.x * segment_size`
// (with `segment_size <= MaxCudaCubSortSegmentedSegmentSize(...)`). Input and
// output buffers must be non-aliasing.
absl::StatusOr<CubSortSegmentedKernelSpecs> GetCubSortSegmentedKernelSpecs(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability);

namespace internal {

// Verifies that `fatbin` is runnable on `compute_capability` with a matching
// canonical SM policy tier: it must contain a compatible embedded CUBIN (for
// example, a compressed CUBIN that could not be statically extracted as a raw
// ELF) or a JIT-eligible PTX entry, and whenever any JIT-eligible PTX entry is
// present its highest matching PTX arch must map to the same canonical SM
// policy tier as `CanonicalCubSortPolicySmVersion(cc.major)`. Exposed for unit
// tests.
absl::Status ValidateFatbinFallbackPolicyTier(
    absl::Span<const uint8_t> fatbin,
    const stream_executor::CudaComputeCapability& compute_capability);

}  // namespace internal

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SORT_KERNELS_H_
