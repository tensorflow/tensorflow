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

#include "xla/backends/gpu/libraries/cub/cub_sort_kernels.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_kernels_impl.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_policy.h"
#include "xla/primitive_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/stream_executor/cuda/cudart_kernel_registry.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

absl::StatusOr<internal::CubSortKeysKernelRefs> GetKeysHostRefs(
    PrimitiveType key_type, internal::SortDirection direction) {
  switch (key_type) {
    case BF16:
      return internal::GetCubSortKeysRefs<BF16>(direction);
    case F16:
      return internal::GetCubSortKeysRefs<F16>(direction);
    case F32:
      return internal::GetCubSortKeysRefs<F32>(direction);
    case F64:
      return internal::GetCubSortKeysRefs<F64>(direction);
    case S8:
      return internal::GetCubSortKeysRefs<S8>(direction);
    case S16:
      return internal::GetCubSortKeysRefs<S16>(direction);
    case S32:
      return internal::GetCubSortKeysRefs<S32>(direction);
    case S64:
      return internal::GetCubSortKeysRefs<S64>(direction);
    case U8:
      return internal::GetCubSortKeysRefs<U8>(direction);
    case U16:
      return internal::GetCubSortKeysRefs<U16>(direction);
    case U32:
      return internal::GetCubSortKeysRefs<U32>(direction);
    case U64:
      return internal::GetCubSortKeysRefs<U64>(direction);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported key type for CUB sort: ",
                       primitive_util::LowercasePrimitiveTypeName(key_type)));
  }
}

template <PrimitiveType kKeyType>
absl::StatusOr<internal::CubSortTypeKernelRefs> GetPairsHostRefsForKey(
    int value_bit_width, internal::SortDirection direction) {
  switch (value_bit_width) {
    case 16:
      return internal::GetCubSortPairsRefs<kKeyType, 16>(direction);
    case 32:
      return internal::GetCubSortPairsRefs<kKeyType, 32>(direction);
    case 64:
      return internal::GetCubSortPairsRefs<kKeyType, 64>(direction);
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported value bit width for CUB sort pairs: ", value_bit_width));
  }
}

absl::StatusOr<internal::CubSortTypeKernelRefs> GetPairsHostRefs(
    PrimitiveType key_type, int value_bit_width,
    internal::SortDirection direction) {
  switch (key_type) {
    case U8:
      return GetPairsHostRefsForKey<U8>(value_bit_width, direction);
    case U16:
      return GetPairsHostRefsForKey<U16>(value_bit_width, direction);
    case S32:
      return GetPairsHostRefsForKey<S32>(value_bit_width, direction);
    case U32:
      return GetPairsHostRefsForKey<U32>(value_bit_width, direction);
    case U64:
      return GetPairsHostRefsForKey<U64>(value_bit_width, direction);
    case F32:
      return GetPairsHostRefsForKey<F32>(value_bit_width, direction);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported key type for CUB sort pairs: ",
                       primitive_util::LowercasePrimitiveTypeName(key_type)));
  }
}

absl::StatusOr<internal::CubSortTypeKernelRefs> GetTypeKernelRefs(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    internal::SortDirection direction) {
  if (!value_type.has_value()) {
    ABSL_ASSIGN_OR_RETURN(internal::CubSortKeysKernelRefs key_refs,
                     GetKeysHostRefs(key_type, direction));
    return key_refs.sort;
  }
  if (!primitive_util::IsArrayType(*value_type)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported value type for CUB sort pairs: ",
                     primitive_util::LowercasePrimitiveTypeName(*value_type)));
  }
  return GetPairsHostRefs(key_type, primitive_util::BitWidth(*value_type),
                          direction);
}

absl::StatusOr<stream_executor::KernelLoaderSpec> LoadCubinSpec(
    internal::KernelHostRef ref,
    const stream_executor::CudaComputeCapability& compute_capability) {
  absl::StatusOr<stream_executor::cuda::CudaRuntimeKernel> cubin_kernel =
      stream_executor::cuda::FindCudaRuntimeKernel(ref.host_fun,
                                                   compute_capability);
  if (cubin_kernel.ok()) {
    return stream_executor::KernelLoaderSpec::CreateCudaCubinInMemorySpec(
        cubin_kernel->cubin, std::string(cubin_kernel->name), ref.arity);
  }
  if (!absl::IsNotFound(cubin_kernel.status())) {
    return cubin_kernel.status();
  }
  ABSL_ASSIGN_OR_RETURN(stream_executor::cuda::CudaRuntimeKernel fatbin_kernel,
                   stream_executor::cuda::FindCudaRuntimeKernel(ref.host_fun));
  // Fall back to the full fatbinary when no uncompressed single-arch CUBIN
  // matches `compute_capability` (either because the fatbinary's CUBIN entries
  // are compressed, such as CUDA < 12.8 clang builds where `--compress-all`
  // overrides `--compress=false`, or because execution relies on driver PTX
  // JIT, e.g., GB300 sm_103a or sm_120 with compute_100/compute_120 PTX),
  // after verifying the fatbinary contains a compatible CUBIN or a
  // JIT-eligible PTX matching the host policy tier.
  ABSL_RETURN_IF_ERROR(internal::ValidateFatbinFallbackPolicyTier(
      fatbin_kernel.cubin, compute_capability));
  VLOG(1) << "CUB sort kernel " << fatbin_kernel.name
          << ": no extractable CUBIN for " << compute_capability.ToString()
          << "; loading the full fatbinary.";
  return stream_executor::KernelLoaderSpec::CreateCudaCubinInMemorySpec(
      fatbin_kernel.cubin, std::string(fatbin_kernel.name), ref.arity);
}

absl::StatusOr<std::optional<stream_executor::cuda::CudaKernelFuncAttributes>>
LoadFuncAttributes(
    internal::KernelHostRef ref,
    const stream_executor::CudaComputeCapability& compute_capability) {
  absl::StatusOr<stream_executor::cuda::CudaKernelFuncAttributes> attrs =
      stream_executor::cuda::FindCudaRuntimeKernelFuncAttributes(
          ref.host_fun, compute_capability);
  if (!absl::IsNotFound(attrs.status())) {
    ABSL_RETURN_IF_ERROR(attrs.status());
    return *attrs;
  }
  // Fall back to the minor-0 accelerated CUBIN of the same major architecture
  // (e.g. sm_100a for sm_103a / sm_107) for occupancy attributes.
  const stream_executor::CudaComputeCapability base_accel(
      compute_capability.major, 0,
      stream_executor::CudaComputeCapability::FeatureExtension::
          kAcceleratedFeatures);
  if (compute_capability != base_accel) {
    attrs = stream_executor::cuda::FindCudaRuntimeKernelFuncAttributes(
        ref.host_fun, base_accel);
    if (!absl::IsNotFound(attrs.status())) {
      ABSL_RETURN_IF_ERROR(attrs.status());
      return *attrs;
    }
  }
  // No matching CUBIN ELF in fatbinary; return nullopt so callers use their
  // conservative occupancy fallback.
  return std::nullopt;
}

}  // namespace

namespace internal {

// Verifies that `fatbin` is runnable on `compute_capability` with a matching
// canonical SM policy tier: it must contain either a compatible embedded CUBIN
// (e.g. a compressed CUBIN that static single-arch extraction skipped) or a
// JIT-eligible PTX entry, and whenever any JIT-eligible PTX entry is present
// its highest matching PTX arch must map to the same canonical SM policy tier
// as `CanonicalCubSortPolicySmVersion(cc.major)`. Checking PTX policy-tier
// compatibility unconditionally protects AOT-compiled executables if
// `CUDA_FORCE_PTX_JIT=1` is set at runtime (forcing the driver to ignore
// embedded CUBINs and JIT PTX instead), while still allowing compressed CUBINs
// paired only with newer non-JIT-compatible PTX (e.g. `sm_70` CUBIN with
// `compute_90` PTX on SM 7.5).
// Because `XlaChainedPolicy` binds `ActivePolicy` at PTX compile time via
// `CUB_PTX_ARCH`, JITting PTX from a different major policy tier would mismatch
// the host planner's block geometry and cause launch failures or corruption.
absl::Status ValidateFatbinFallbackPolicyTier(
    absl::Span<const uint8_t> fatbin,
    const stream_executor::CudaComputeCapability& compute_capability) {
  if (compute_capability.major < 5) {
    return absl::FailedPreconditionError(
        absl::StrCat("CUDA CUB sort requires SM >= 5.0, got ",
                     compute_capability.ToString()));
  }
  absl::StatusOr<std::vector<stream_executor::CudaComputeCapability>>
      cubin_archs = stream_executor::cuda::ParseFatbinCubinArchs(fatbin);
  if (absl::IsInvalidArgument(cubin_archs.status())) {
    return absl::FailedPreconditionError(
        absl::StrCat("Kernel binary for ", compute_capability.ToString(),
                     " is not a valid CUDA fatbinary container: ",
                     cubin_archs.status().message()));
  }
  ABSL_RETURN_IF_ERROR(cubin_archs.status());
  absl::StatusOr<std::vector<stream_executor::CudaComputeCapability>>
      ptx_archs = stream_executor::cuda::ParseFatbinPtxArchs(fatbin);
  // `fatbin` was already validated as a container above.
  ABSL_RETURN_IF_ERROR(ptx_archs.status());

  // `CanRunOn` enforces matching major version, which guarantees a compatible
  // CUBIN's compiled policy tier matches
  // `CanonicalCubSortPolicySmVersion(compute_capability.major)`.
  bool has_compatible_cubin = false;
  for (const stream_executor::CudaComputeCapability& cubin_cc : *cubin_archs) {
    if (stream_executor::cuda::CanRunOn(cubin_cc, compute_capability)) {
      has_compatible_cubin = true;
      break;
    }
  }

  std::optional<stream_executor::CudaComputeCapability> best_ptx_cc;
  std::vector<std::string> found_ptx_archs;
  found_ptx_archs.reserve(ptx_archs->size());
  for (const stream_executor::CudaComputeCapability& ptx_cc : *ptx_archs) {
    found_ptx_archs.push_back(ptx_cc.GetPtxAsTargetName(
        stream_executor::CudaComputeCapability::CompileMode::kPtx));
    if (compute_capability.SupportsAllFeaturesOf(ptx_cc) &&
        (!best_ptx_cc.has_value() ||
         std::tie(ptx_cc.major, ptx_cc.minor) >
             std::tie(best_ptx_cc->major, best_ptx_cc->minor))) {
      best_ptx_cc = ptx_cc;
    }
  }

  const std::vector<stream_executor::CudaComputeCapability>& cubin_arch_list =
      *cubin_archs;
  auto cubin_inventory = [&] {
    return absl::StrJoin(
        cubin_arch_list, ", ",
        [](std::string* out, const stream_executor::CudaComputeCapability& cc) {
          absl::StrAppend(out, cc.GetPtxAsTargetName());
        });
  };

  if (best_ptx_cc.has_value()) {
    const int ptx_tier = CanonicalCubSortPolicySmVersion(best_ptx_cc->major);
    const int target_tier =
        CanonicalCubSortPolicySmVersion(compute_capability.major);
    if (ptx_tier != target_tier) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Embedded CUB sort fatbinary has JIT-compatible PTX (",
          best_ptx_cc->GetPtxAsTargetName(
              stream_executor::CudaComputeCapability::CompileMode::kPtx),
          ", policy tier SM", ptx_tier, ") for ", compute_capability.ToString(),
          " that does not match host policy tier SM", target_tier,
          " (embedded CUBIN archs: [", cubin_inventory(), "])"));
    }
    return absl::OkStatus();
  }

  if (has_compatible_cubin) {
    return absl::OkStatus();
  }

  return absl::FailedPreconditionError(
      absl::StrCat("No matching CUBIN or JIT-compatible PTX for ",
                   compute_capability.ToString(),
                   " in embedded CUB sort fatbinary (embedded CUBIN archs: [",
                   cubin_inventory(), "], embedded PTX archs: [",
                   absl::StrJoin(found_ptx_archs, ", "), "])"));
}

}  // namespace internal

absl::StatusOr<stream_executor::KernelLoaderSpec>
GetCubSortSingleTileKernelSpec(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability) {
  const internal::SortDirection direction =
      descending ? internal::SortDirection::kDescending
                 : internal::SortDirection::kAscending;
  ABSL_ASSIGN_OR_RETURN(internal::CubSortTypeKernelRefs refs,
                   GetTypeKernelRefs(key_type, value_type, direction));
  return LoadCubinSpec(refs.single_tile, compute_capability);
}

absl::StatusOr<CubSortOnesweepKernelSpecs> GetCubSortOnesweepKernelSpecs(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability) {
  const internal::SortDirection direction =
      descending ? internal::SortDirection::kDescending
                 : internal::SortDirection::kAscending;
  internal::KernelHostRef onesweep_ref;
  internal::KernelHostRef histo_ref;
  if (value_type.has_value()) {
    ABSL_ASSIGN_OR_RETURN(internal::CubSortTypeKernelRefs pair_refs,
                     GetTypeKernelRefs(key_type, value_type, direction));
    ABSL_ASSIGN_OR_RETURN(internal::CubSortKeysKernelRefs key_refs,
                     GetKeysHostRefs(key_type, direction));
    onesweep_ref = pair_refs.onesweep;
    histo_ref = key_refs.histogram;
  } else {
    ABSL_ASSIGN_OR_RETURN(internal::CubSortKeysKernelRefs key_refs,
                     GetKeysHostRefs(key_type, direction));
    onesweep_ref = key_refs.sort.onesweep;
    histo_ref = key_refs.histogram;
  }

  ABSL_ASSIGN_OR_RETURN(stream_executor::KernelLoaderSpec histogram,
                   LoadCubinSpec(histo_ref, compute_capability));
  ABSL_ASSIGN_OR_RETURN(
      std::optional<stream_executor::cuda::CudaKernelFuncAttributes>
          histo_attrs,
      LoadFuncAttributes(histo_ref, compute_capability));
  ABSL_ASSIGN_OR_RETURN(
      stream_executor::KernelLoaderSpec exclusive_sum,
      LoadCubinSpec(internal::GetCubSortExclusiveSumRef(), compute_capability));
  ABSL_ASSIGN_OR_RETURN(stream_executor::KernelLoaderSpec onesweep,
                   LoadCubinSpec(onesweep_ref, compute_capability));

  return CubSortOnesweepKernelSpecs{
      /*histogram=*/std::move(histogram),
      /*histogram_attrs=*/histo_attrs,
      /*exclusive_sum=*/std::move(exclusive_sum),
      /*onesweep=*/std::move(onesweep),
  };
}

absl::StatusOr<CubSortSegmentedKernelSpecs> GetCubSortSegmentedKernelSpecs(
    PrimitiveType key_type, std::optional<PrimitiveType> value_type,
    bool descending,
    const stream_executor::CudaComputeCapability& compute_capability) {
  const internal::SortDirection direction =
      descending ? internal::SortDirection::kDescending
                 : internal::SortDirection::kAscending;
  ABSL_ASSIGN_OR_RETURN(internal::CubSortTypeKernelRefs refs,
                   GetTypeKernelRefs(key_type, value_type, direction));

  ABSL_ASSIGN_OR_RETURN(stream_executor::KernelLoaderSpec primary,
                   LoadCubinSpec(refs.segmented_primary, compute_capability));
  ABSL_ASSIGN_OR_RETURN(stream_executor::KernelLoaderSpec alt,
                   LoadCubinSpec(refs.segmented_alt, compute_capability));

  return CubSortSegmentedKernelSpecs{
      /*primary=*/std::move(primary),
      /*alt=*/std::move(alt),
  };
}

}  // namespace xla::gpu
