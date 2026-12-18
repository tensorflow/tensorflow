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

#include "xla/backends/gpu/target_lowering/nvptx_compilation_target.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <string>

#include "absl/base/call_once.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/util.h"

namespace xla::gpu::nvptx {

namespace {

constexpr se::CudaComputeCapability kSupportedVersions[] = {
    {12, 1}, {12, 0}, {11, 0}, {10, 7}, {10, 3}, {10, 0}, {9, 0}, {8, 9},
    {8, 7},  {8, 6},  {8, 0},  {7, 5},  {7, 2},  {7, 0},  {6, 2}, {6, 1},
    {6, 0},  {5, 3},  {5, 2},  {5, 0},  {3, 7},  {3, 5},  {3, 2}, {3, 0}};

stream_executor::SemanticVersion GetMinimumRequiredPtxVersion(
    se::CudaComputeCapability cc) {
  if (cc.major == 12) {
    if (cc.minor >= 1) {
      return {8, 8, 0};
    }
    return {8, 7, 0};
  }
  if (cc.major == 11) {
    return {9, 0, 0};
  }
  if (cc.major == 10) {
    if (cc.minor >= 7) {
      return {9, 4, 0};
    }
    if (cc.minor >= 3) {
      return {8, 8, 0};
    }
    return {8, 7, 0};
  }
  if (cc.major == 9) {
    return {7, 8, 0};
  }
  if (cc.major == 8) {
    if (cc.minor >= 9) {
      return {7, 8, 0};
    }
    if (cc.minor >= 7) {
      return {7, 4, 0};
    }
    if (cc.minor >= 6) {
      return {7, 1, 0};
    }
    return {7, 0, 0};
  }
  if (cc.major == 7) {
    if (cc.minor >= 5) {
      return {6, 3, 0};
    }
    if (cc.minor >= 2) {
      return {6, 1, 0};
    }
    return {6, 0, 0};
  }
  if (cc.major == 6) {
    return {5, 0, 0};
  }
  if (cc.major == 5) {
    if (cc.minor >= 3) {
      return {4, 2, 0};
    }
    if (cc.minor >= 2) {
      return {4, 1, 0};
    }
    return {4, 0, 0};
  }
  if (cc.major == 3) {
    if (cc.minor >= 7) {
      return {4, 1, 0};
    }
    if (cc.minor >= 5) {
      return {3, 5, 0};
    }
    if (cc.minor >= 2) {
      return {3, 2, 0};
    }
    return {3, 0, 0};
  }
  return {3, 0, 0};
}

}  // namespace

void InitializeNvptxTargetInfoAndMc() {
  static absl::once_flag init_flag;
  absl::call_once(init_flag, [] {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTargetMC();
  });
}

absl::StatusOr<int> GetMaxPtxVersionSupportedByLlvm(
    const llvm::Triple& target_triple) {
  InitializeNvptxTargetInfoAndMc();
  std::string error;
  const llvm::Target* target =
      llvm::TargetRegistry::lookupTarget(target_triple, error);
  if (target == nullptr) {
    return Internal("Failed to look up LLVM target for triple %s: %s",
                    target_triple.str(), error);
  }

  std::unique_ptr<const llvm::MCSubtargetInfo> subtarget_info{
      target->createMCSubtargetInfo(target_triple, "", "")};
  if (subtarget_info == nullptr) {
    return Internal("Failed to get LLVM subtarget info for triple %s",
                    target_triple.str());
  }

  int max_ptx_version = 0;
  for (const llvm::SubtargetFeatureKV& feature :
       subtarget_info->getAllProcessorFeatures()) {
    absl::string_view version_string = feature.key();
    if (!absl::ConsumePrefix(&version_string, "ptx")) {
      continue;
    }

    int ptx_version;
    if (!absl::SimpleAtoi(version_string, &ptx_version)) {
      return Internal("Failed to parse LLVM PTX feature: %s", version_string);
    }
    max_ptx_version = std::max(max_ptx_version, ptx_version);
  }

  if (max_ptx_version == 0) {
    return Internal("LLVM target %s does not define any PTX features",
                    target_triple.str());
  }
  return max_ptx_version;
}

absl::StatusOr<se::SemanticVersion> GetPtxVersionForCompilation(
    const llvm::Triple& target_triple, std::optional<int> max_ptx_isa_version) {
  ABSL_ASSIGN_OR_RETURN(int llvm_max_ptx_version,
                   GetMaxPtxVersionSupportedByLlvm(target_triple));
  int ptx_version = max_ptx_isa_version.has_value()
                        ? std::min(*max_ptx_isa_version, llvm_max_ptx_version)
                        : llvm_max_ptx_version;
  return se::SemanticVersion{static_cast<unsigned>(ptx_version / 10),
                             static_cast<unsigned>(ptx_version % 10), 0};
}

se::CudaComputeCapability ResolveSupportedComputeCapability(
    se::CudaComputeCapability compute_capability,
    std::optional<stream_executor::SemanticVersion> ptx_version) {
  using CudaComputeCapabilities =
      se::CudaComputeCapability::CudaComputeCapabilities;

  auto gpu_compute_capability = compute_capability;
  gpu_compute_capability.feature_extension =
      se::CudaComputeCapability::FeatureExtension::kNone;
  // If the current compute capability isn't known, fallback to the
  // most recent version before it.
  // Initialize to the least supported version, which acts as a safe fallback
  auto target_compute_capability =
      kSupportedVersions[std::size(kSupportedVersions) - 1];

  for (const auto& v : kSupportedVersions) {
    if (gpu_compute_capability.SupportsAllFeaturesOf(v)) {
      if (ptx_version.has_value() &&
          *ptx_version < GetMinimumRequiredPtxVersion(v)) {
        continue;
      }
      // Found the most advanced supported capability
      target_compute_capability = v;
      break;
    }
  }

  if (target_compute_capability.major == gpu_compute_capability.major &&
      target_compute_capability.minor == gpu_compute_capability.minor) {
    // If we support the requested compute capability, then we can also enable
    // the requested feature extension.
    target_compute_capability.feature_extension =
        compute_capability.feature_extension;
  } else if (target_compute_capability.major >=
                 CudaComputeCapabilities::kBlackwell &&
             target_compute_capability.major <= kSupportedVersions[0].major &&
             target_compute_capability.major == compute_capability.major &&
             target_compute_capability.minor <= gpu_compute_capability.minor) {
    // If we don't support the requested compute capability, but an
    // earlier one with the same major version, then we can enable
    // the forward compatible feature extension - if the particular
    // major version supports the forward compatible feature
    // extension.
    target_compute_capability.feature_extension =
        se::CudaComputeCapability::FeatureExtension::kFamilyCompatibleFeatures;
  }

  return target_compute_capability;
}

std::string GetSmName(
    se::CudaComputeCapability compute_capability,
    std::optional<stream_executor::SemanticVersion> ptx_version) {
  se::CudaComputeCapability target_compute_capability =
      ResolveSupportedComputeCapability(compute_capability, ptx_version);

  // If the current CC isn't supported by LLVM and it is newer then
  // the max supported LLVM version, do not warn about it. The end
  // user can't do anything about this. E.g., PTX compiled for SM75 will
  // run on SM80 too.
  if (target_compute_capability != compute_capability &&
      target_compute_capability.major != kSupportedVersions[0].major &&
      target_compute_capability.minor != kSupportedVersions[0].minor) {
    LOG(WARNING)
        << "Unknown compute capability " << compute_capability.ToString()
        << ". Defaulting to telling LLVM that we're compiling for "
        << target_compute_capability.GetPtxAsTargetName(
               stream_executor::CudaComputeCapability::CompileMode::kSass);
  }
  return target_compute_capability.GetPtxAsTargetName(
      stream_executor::CudaComputeCapability::CompileMode::kSass);
}

}  // namespace xla::gpu::nvptx
