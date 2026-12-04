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

#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"

#include <optional>
#include <tuple>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/compiled_cuda_architectures_data.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda {
namespace {

bool CubinCanRunOn(const CudaComputeCapability& compiled_cc,
                   const CudaComputeCapability& target_cc) {
  if (compiled_cc.major != target_cc.major) {
    return false;
  }
  switch (compiled_cc.feature_extension) {
    case CudaComputeCapability::FeatureExtension::kNone:
    case CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures:
      return compiled_cc.minor <= target_cc.minor;
    case CudaComputeCapability::FeatureExtension::kAcceleratedFeatures:
      return compiled_cc.minor == target_cc.minor;
  }
}

int FeatureExtensionRank(CudaComputeCapability::FeatureExtension ext) {
  switch (ext) {
    case CudaComputeCapability::FeatureExtension::kNone:
      return 0;
    case CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures:
      return 1;
    case CudaComputeCapability::FeatureExtension::kAcceleratedFeatures:
      return 2;
  }
}

}  // namespace

absl::StatusOr<CompiledCudaArchitecture> ParseCompiledCudaArchitecture(
    absl::string_view arch) {
  bool includes_ptx = false;
  absl::string_view rest = arch;
  if (absl::ConsumePrefix(&rest, "compute_")) {
    includes_ptx = true;
  } else if (!absl::ConsumePrefix(&rest, "sm_")) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected 'sm_' or 'compute_' prefix, got: '", arch, "'"));
  }

  auto feature_extension = CudaComputeCapability::FeatureExtension::kNone;
  if (absl::ConsumeSuffix(&rest, "a")) {
    feature_extension =
        CudaComputeCapability::FeatureExtension::kAcceleratedFeatures;
  } else if (absl::ConsumeSuffix(&rest, "f")) {
    feature_extension =
        CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures;
  }

  if (rest.size() < 2 || rest.size() > 3) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid CUDA architecture version in: '", arch, "'"));
  }
  for (char c : rest) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid CUDA architecture digits in: '", arch, "'"));
    }
  }

  int sm_number = 0;
  if (!absl::SimpleAtoi(rest, &sm_number) || sm_number < 10) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid CUDA architecture number in: '", arch, "'"));
  }

  return CompiledCudaArchitecture{
      CudaComputeCapability(sm_number / 10, sm_number % 10, feature_extension),
      includes_ptx,
  };
}

absl::Span<const CompiledCudaArchitecture> CompiledCudaArchitectures() {
  static const absl::NoDestructor<std::vector<CompiledCudaArchitecture>> kArchs(
      [] {
        std::vector<CompiledCudaArchitecture> result;
        for (const char* raw : internal::kRawCompiledCudaArchitectures) {
          if (raw == nullptr) {
            break;
          }
          absl::StatusOr<CompiledCudaArchitecture> parsed =
              ParseCompiledCudaArchitecture(raw);
          CHECK_OK(parsed.status())
              << "Failed to parse build-configured CUDA architecture: " << raw;
          result.push_back(*parsed);
        }
        return result;
      }());
  return *kArchs;
}

bool HasCompiledCubinFor(
    const CudaComputeCapability& target_cc,
    absl::Span<const CompiledCudaArchitecture> compiled_archs) {
  for (const CompiledCudaArchitecture& arch : compiled_archs) {
    if (CubinCanRunOn(arch.compute_capability, target_cc)) {
      return true;
    }
  }
  return false;
}

bool HasCompiledCubinFor(const CudaComputeCapability& target_cc) {
  return HasCompiledCubinFor(target_cc, CompiledCudaArchitectures());
}

std::optional<CudaComputeCapability> BestCompiledPtxFor(
    const CudaComputeCapability& target_cc,
    absl::Span<const CompiledCudaArchitecture> compiled_archs) {
  auto rank = [](const CudaComputeCapability& cc) {
    return std::make_tuple(cc.major, cc.minor,
                           FeatureExtensionRank(cc.feature_extension));
  };
  std::optional<CudaComputeCapability> best;
  for (const CompiledCudaArchitecture& arch : compiled_archs) {
    if (!arch.includes_ptx) {
      continue;
    }
    if (target_cc.SupportsAllFeaturesOf(arch.compute_capability) &&
        (!best.has_value() || rank(arch.compute_capability) > rank(*best))) {
      best = arch.compute_capability;
    }
  }
  return best;
}

std::optional<CudaComputeCapability> BestCompiledPtxFor(
    const CudaComputeCapability& target_cc) {
  return BestCompiledPtxFor(target_cc, CompiledCudaArchitectures());
}

}  // namespace stream_executor::cuda
