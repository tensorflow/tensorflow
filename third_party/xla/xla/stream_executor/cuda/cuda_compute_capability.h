/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_COMPUTE_CAPABILITY_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_COMPUTE_CAPABILITY_H_

#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.pb.h"

namespace stream_executor {

class TargetCudaComputeCapability;

// This type represents either
// - a compute capability of a NVIDIA GPU.
// - a compilation target compute capability.
//
// A CUDA compute capability is a pair of major and minor versions, e.g. 8.0,
// 9.2, 10.1 plus potentially a feature extension, e.g. 9.0a, 10.0f.
//
// Feature extensions only make sense when talking about a compilation target
// compute capability since they restrict on which GPUs the generated code can
// be run.
//
// 1. The accelerated feature extension "a":
//   Kernels compiled with this extension can only be run on GPUs with the same
//   compute capability. For example, a sm_90a kernel can run on a sm_90 GPU,
//   but not on a sm_91 GPU.
//
// 2. The forward compatible feature extension "f":
//   Kernels compiled with this extension can only be run on GPUs with the same
//   major version and a later or same minor version. For example, a sm_100f
//   kernel can run on a sm_100 or sm_103 GPUs, but not on a sm_120 GPU.
//
// TODO(b/592571332): Migrate compilation targets to TargetCudaComputeCapability
// and turn this type into the device-only DeviceCudaComputeCapability.
struct CudaComputeCapability {
  int major = 0;
  int minor = 0;

  enum class FeatureExtension : uint8_t {
    kNone,  // No additional features - Generated PTX will run on all GPUs with
            // a higher compute capability. Example: sm_90
    kAcceleratedFeatures,  // Enables features that only work on GPUs with the
                           // same compute capability. Example: sm_90a
    kFamilyCompatibleFeatures  // Enables features that only work on GPUs
                               // within the same major version and a later
                               // minor version. Example: sm_100f
  };
  FeatureExtension feature_extension = FeatureExtension::kNone;

  // MSVC does not like "PASCAL" symbol.
  enum CudaComputeCapabilities {
    kPascal = 6,
    kVolta = 7,
    kAmpere = 8,
    kHopper = 9,
    kBlackwell = 10,
    kBlackwell_11 = 11,
    kBlackwell_12 = 12
  };

  constexpr CudaComputeCapability() = default;
  constexpr CudaComputeCapability(int major, int minor)
      : CudaComputeCapability(major, minor, FeatureExtension::kNone) {}

  constexpr CudaComputeCapability(int major, int minor,
                                  FeatureExtension feature_extension)
      : major{major}, minor{minor}, feature_extension{feature_extension} {}

  static absl::StatusOr<CudaComputeCapability> FromProto(
      const CudaComputeCapabilityProto& proto);

  // Parses the architecture name in the format
  // "major.minor<feature_extension>", example: "8.6" or "9.0a" or "10.0f".
  static absl::StatusOr<CudaComputeCapability> FromString(
      absl::string_view cuda_arch_name);

  constexpr static CudaComputeCapability Pascal() {
    return CudaComputeCapability{kPascal, 0};
  }

  constexpr static CudaComputeCapability Volta() {
    return CudaComputeCapability{kVolta, 0};
  }

  constexpr static CudaComputeCapability Ampere() {
    return CudaComputeCapability{kAmpere, 0};
  }

  // Includes all GPUs with compute capability 9.0, notably H100, H200, and
  // GH200. When comparing with `IsAtLeast` this will only be true for GPUs with
  // compute capability 9.0.
  constexpr static CudaComputeCapability H100Accelerated() {
    return CudaComputeCapability{kHopper, 0,
                                 FeatureExtension::kAcceleratedFeatures};
  }

  // Includes all GPUs with compute capability 9.x. When comparing with
  // `IsAtLeast` this will return true for all compute capabilities of at
  // least 9.0.
  constexpr static CudaComputeCapability Hopper() {
    return CudaComputeCapability{kHopper, 0, FeatureExtension::kNone};
  }

  // Includes all GPUs with compute capability 10.0, notably B200 and GB200.
  // When comparing with `IsAtLeast` this will only be true for GPUs with
  // compute capability 10.0.
  constexpr static CudaComputeCapability B200Accelerated() {
    return CudaComputeCapability{kBlackwell, 0,
                                 FeatureExtension::kAcceleratedFeatures};
  }

  // Includes all GPUs with compute capability 10.x. When comparing with
  // `IsAtLeast` this will true for all compute capabilities of 10.0 or higher.
  constexpr static CudaComputeCapability Blackwell() {
    return CudaComputeCapability{kBlackwell, 0, FeatureExtension::kNone};
  }

  // Includes all GPUs with compute capability 10.x. When comparing with
  // `IsAtLeast` this will true for all 10.x compute capabilities but not for
  // compute capabilities with a higher major version.
  constexpr static CudaComputeCapability BlackwellFamily() {
    return CudaComputeCapability{kBlackwell, 0,
                                 FeatureExtension::kFamilyCompatibleFeatures};
  }

  // Represents the baseline Rubin architecture with compute capability 10.7.
  constexpr static CudaComputeCapability Rubin() {
    return CudaComputeCapability{kBlackwell, 7, FeatureExtension::kNone};
  }

  // Returns true if the compute capability is at least
  // `other_major.other_minor`.
  constexpr bool IsAtLeast(int other_major, int other_minor = 0) const {
    return std::tie(major, minor) >= std::tie(other_major, other_minor);
  }

  // Compares only `(major, minor)`, ignoring `feature_extension` (use
  // `CanRunPtx` or `CanRunSass` for target compatibility).
  constexpr bool IsAtLeast(const CudaComputeCapability& other) const {
    return IsAtLeast(other.major, other.minor);
  }

  bool IsAtLeastPascal() const {
    return major >= CudaComputeCapabilities::kPascal;
  }

  bool IsAtLeastVolta() const {
    return major >= CudaComputeCapabilities::kVolta;
  }

  bool IsAtLeastAmpere() const {
    return major >= CudaComputeCapabilities::kAmpere;
  }

  bool IsAtLeastAda() const { return IsAtLeast(8, 9); }

  bool IsAtLeastHopper() const {
    return major >= CudaComputeCapabilities::kHopper;
  }

  bool IsAtLeastBlackwell() const {
    return major >= CudaComputeCapabilities::kBlackwell;
  }

  bool IsPascal() const { return major == CudaComputeCapabilities::kPascal; }

  bool IsVolta() const { return major == CudaComputeCapabilities::kVolta; }

  bool IsAmpere() const { return major == CudaComputeCapabilities::kAmpere; }

  bool IsAda() const {
    constexpr int kAdaMinor = 9;
    return major == CudaComputeCapabilities::kAmpere && minor == kAdaMinor;
  }

  bool IsHopper() const { return major == CudaComputeCapabilities::kHopper; }

  bool IsBlackwell() const {
    return major == CudaComputeCapabilities::kBlackwell;
  }

  bool IsRubin() const {
    return major == Rubin().major && minor == Rubin().minor;
  }

  // TensorCore 5th Generation Family Instructions (tcgen05)
  // are available on SM 10.0, 10.3, and 11.0 but not on SM 12.0.
  bool HasTcgen05() const {
    return major == CudaComputeCapabilities::kBlackwell ||
           major == CudaComputeCapabilities::kBlackwell_11;
  }

  // Returns true if a kernel compiled for compute capability `other` can be run
  // on a GPU with compute capability `this`.
  bool SupportsAllFeaturesOf(const CudaComputeCapability& other) const {
    switch (other.feature_extension) {
      case FeatureExtension::kNone:
        return std::tie(major, minor) >= std::tie(other.major, other.minor);
      case FeatureExtension::kAcceleratedFeatures:
        return std::tie(major, minor) == std::tie(other.major, other.minor);
      case FeatureExtension::kFamilyCompatibleFeatures:
        return major == other.major && minor >= other.minor;
    }
  }

  // Returns true if a kernel compiled for compute capability `this` can be run
  // on a GPU with compute capability `other`.
  bool CanRunOn(const CudaComputeCapability& other) const {
    return other.SupportsAllFeaturesOf(*this);
  }

  // Returns a copy of this compute capability without any feature extension
  // set.
  CudaComputeCapability WithoutAnyFeatureExtension() const {
    return CudaComputeCapability{major, minor, FeatureExtension::kNone};
  }

  // Returns a string representation of the compute capability. The format is
  // not guaranteed to follow any standard and should only be used for logging.
  std::string ToString() const;

  friend constexpr bool operator==(const CudaComputeCapability&,
                                   const CudaComputeCapability&) = default;

  CudaComputeCapabilityProto ToProto() const;

  template <typename H>
  friend H AbslHashValue(H state, const CudaComputeCapability& cc) {
    return H::combine(std::move(state), cc.major, cc.minor,
                      cc.feature_extension);
  }

  // Returns true if PTX compiled for `target` can run on a GPU with this
  // compute capability.
  constexpr bool CanRunPtx(const TargetCudaComputeCapability& target) const;

  // Returns true if SASS compiled for `target` can run on a GPU with this
  // compute capability.
  constexpr bool CanRunSass(const TargetCudaComputeCapability& target) const;

  // Represents the compile mode as it can be passed to tools like NVCC,
  // ptxas, or nvprune.
  enum class CompileMode : uint8_t {
    kPtx,  // This means nvcc/ptxas will generate PTX for the given compute
           // architecture.
    kLto,  // This means nvcc/ptxas will generate NVVM-IR for Link Time
           // Optimization.
    kSass  // This means nvcc/ptxas will generate SASS for the given compute
           // architecture.
  };

  // Returns the target identifier that can be passed to ptxas's `--gpu-name`
  // option.
  std::string GetPtxAsTargetName(
      CompileMode compile_mode = CompileMode::kSass) const;
};

// Temporary alias while compilation target callers migrate to
// TargetCudaComputeCapability (b/592571332). Once targets migrate,
// CudaComputeCapability will drop feature_extension and be renamed to
// DeviceCudaComputeCapability (with a reverse `using CudaComputeCapability`
// alias during device caller cleanup).
using DeviceCudaComputeCapability = CudaComputeCapability;

// Represents a CUDA compilation target compute capability (for example sm_90,
// sm_90a, or sm_100f), consisting of a (major, minor) version pair and a
// FeatureExtension restricting which physical GPUs can execute the artifact.
//
// Invariant: `major_version() >= 0`, `minor_version() >= 0`,
// `kAcceleratedFeatures` ('a') requires `major_version() >= 9`, and
// `kFamilyCompatibleFeatures` ('f') requires `major_version() >= 10`.
// Default-constructed instances represent (0, 0, kNone).
class TargetCudaComputeCapability {
 public:
  using FeatureExtension = CudaComputeCapability::FeatureExtension;
  using CompileMode = CudaComputeCapability::CompileMode;

  static constexpr bool IsValid(
      int major, int minor,
      FeatureExtension feature_extension = FeatureExtension::kNone) {
    if (major < 0 || minor < 0) {
      return false;
    }
    switch (feature_extension) {
      case FeatureExtension::kNone:
        return true;
      case FeatureExtension::kAcceleratedFeatures:
        return major >= DeviceCudaComputeCapability::kHopper;
      case FeatureExtension::kFamilyCompatibleFeatures:
        return major >= DeviceCudaComputeCapability::kBlackwell;
    }
    return false;
  }

  constexpr TargetCudaComputeCapability() = default;
  constexpr TargetCudaComputeCapability(const TargetCudaComputeCapability&) =
      default;
  constexpr TargetCudaComputeCapability& operator=(
      const TargetCudaComputeCapability&) = default;

  // Returns a compile-time validated TargetCudaComputeCapability.
  template <int kMajor, int kMinor,
            FeatureExtension kFeatureExtension = FeatureExtension::kNone>
  static constexpr TargetCudaComputeCapability Create() {
    static_assert(
        IsValid(kMajor, kMinor, kFeatureExtension),
        "Invalid TargetCudaComputeCapability: major and minor must be "
        "non-negative, 'a' requires major >= 9, and 'f' requires major >= 10.");
    return TargetCudaComputeCapability(kMajor, kMinor, kFeatureExtension);
  }

  // Returns an InvalidArgumentError if (major, minor, feature_extension)
  // violates `IsValid`.
  static absl::StatusOr<TargetCudaComputeCapability> Create(
      int major, int minor,
      FeatureExtension feature_extension = FeatureExtension::kNone);

  // Creates a target from `device`'s (major, minor) and an explicit
  // `feature_extension` (ignoring any legacy `device.feature_extension` while
  // DeviceCudaComputeCapability aliases CudaComputeCapability).
  static absl::StatusOr<TargetCudaComputeCapability> Create(
      const DeviceCudaComputeCapability& device,
      FeatureExtension feature_extension);

  // Named `major_version`/`minor_version` (matching SemanticVersion) to avoid
  // colliding with glibc's `major`/`minor` macros from <sys/sysmacros.h>.
  constexpr int major_version() const { return major_; }
  constexpr int minor_version() const { return minor_; }
  constexpr FeatureExtension feature_extension() const {
    return feature_extension_;
  }

  // Temporary migration bridge preserving legacy feature_extension
  // (b/592571332).
  static absl::StatusOr<TargetCudaComputeCapability> FromLegacy(
      const CudaComputeCapability& cc) {
    return Create(cc.major, cc.minor, cc.feature_extension);
  }

  // Temporary migration bridge to legacy CudaComputeCapability (b/592571332).
  constexpr CudaComputeCapability ToLegacy() const {
    return CudaComputeCapability(major_, minor_, feature_extension_);
  }

  // Default compilation target for a live device, matching legacy
  // CudaExecutor's GetComputeCapability: Hopper (9) and newer use accelerated
  // features ('a'); pre-Hopper architectures default to kNone.
  // CHECK-fails if `device.major < 0` or `device.minor < 0`.
  static TargetCudaComputeCapability DefaultForDevice(
      const DeviceCudaComputeCapability& device);

  static constexpr TargetCudaComputeCapability Ampere() {
    return Create<DeviceCudaComputeCapability::kAmpere, 0>();
  }

  static constexpr TargetCudaComputeCapability Hopper() {
    return Create<DeviceCudaComputeCapability::kHopper, 0>();
  }

  static constexpr TargetCudaComputeCapability H100Accelerated() {
    return Create<DeviceCudaComputeCapability::kHopper, 0,
                  FeatureExtension::kAcceleratedFeatures>();
  }

  static constexpr TargetCudaComputeCapability Blackwell() {
    return Create<DeviceCudaComputeCapability::kBlackwell, 0>();
  }

  static constexpr TargetCudaComputeCapability B200Accelerated() {
    return Create<DeviceCudaComputeCapability::kBlackwell, 0,
                  FeatureExtension::kAcceleratedFeatures>();
  }

  static constexpr TargetCudaComputeCapability BlackwellFamily() {
    return Create<DeviceCudaComputeCapability::kBlackwell, 0,
                  FeatureExtension::kFamilyCompatibleFeatures>();
  }

  static constexpr TargetCudaComputeCapability Rubin() {
    return Create<DeviceCudaComputeCapability::kBlackwell, 7>();
  }

  // Validates FeatureExtension enum and preserves legacy UNSPECIFIED -> 'a'
  // defaulting for Hopper (9) and Blackwell (10) for AOT backward
  // compatibility.
  static absl::StatusOr<TargetCudaComputeCapability> FromProto(
      const CudaComputeCapabilityProto& proto);

  // Parses the target architecture name in the format
  // "major.minor[a|f]", for example "8.6", "9.0a", or "10.0f".
  static absl::StatusOr<TargetCudaComputeCapability> FromString(
      absl::string_view cuda_arch_name);

  // Returns the underlying (major, minor) pair as a
  // DeviceCudaComputeCapability.
  constexpr DeviceCudaComputeCapability device_capability() const {
    return DeviceCudaComputeCapability{major_, minor_};
  }

  // Returns a copy of this target without any feature extension set.
  constexpr TargetCudaComputeCapability WithoutFeatureExtension() const {
    return TargetCudaComputeCapability(major_, minor_, FeatureExtension::kNone);
  }

  // Returns true if PTX compiled for `this` can run on `device`.
  // PTX without feature extensions is forward-compatible across major versions.
  constexpr bool CanRunPtxOn(const DeviceCudaComputeCapability& device) const {
    switch (feature_extension_) {
      case FeatureExtension::kNone:
        return device.IsAtLeast(major_, minor_);
      case FeatureExtension::kAcceleratedFeatures:
        // Compare (major, minor) explicitly rather than using operator== so
        // Phases 1-2 (while DeviceCudaComputeCapability aliases legacy
        // CudaComputeCapability carrying feature_extension) stay accurate.
        return device.major == major_ && device.minor == minor_;
      case FeatureExtension::kFamilyCompatibleFeatures:
        return device.major == major_ && device.minor >= minor_;
    }
    return false;
  }

  // Returns true if native SASS compiled for `this` can run on `device`.
  // SASS is only compatible within the same major version.
  constexpr bool CanRunSassOn(const DeviceCudaComputeCapability& device) const {
    if (device.major != major_) {
      return false;
    }
    switch (feature_extension_) {
      case FeatureExtension::kNone:
      case FeatureExtension::kFamilyCompatibleFeatures:
        return device.minor >= minor_;
      case FeatureExtension::kAcceleratedFeatures:
        return device.minor == minor_;
    }
    return false;
  }

  // Returns true if every device that can execute a SASS CUBIN compiled for
  // `target` can also execute a SASS CUBIN compiled for `this`. Used when
  // selecting an embedded CUBIN for an AOT compilation target (for example,
  // an sm_100f target must not select an sm_100a-only CUBIN).
  constexpr bool IsSassCompatibleWithTarget(
      const TargetCudaComputeCapability& target) const {
    if (major_ != target.major_) {
      return false;
    }
    if (target.feature_extension_ == FeatureExtension::kAcceleratedFeatures) {
      return CanRunSassOn(target.device_capability());
    }
    return feature_extension_ != FeatureExtension::kAcceleratedFeatures &&
           minor_ <= target.minor_;
  }

  // Returns a string representation such as "8.6", "9.0a", or "10.0f".
  std::string ToString() const;

  // Returns the target identifier passed to ptxas's `--gpu-name` / `-arch`
  // option (for example "sm_90a", "compute_100f", or "lto_80").
  std::string GetPtxAsTargetName(
      CompileMode compile_mode = CompileMode::kSass) const;

  CudaComputeCapabilityProto ToProto() const;

  friend constexpr bool operator==(const TargetCudaComputeCapability&,
                                   const TargetCudaComputeCapability&) =
      default;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const TargetCudaComputeCapability& cc) {
    sink.Append(cc.ToString());
  }

  template <typename H>
  friend H AbslHashValue(H state, const TargetCudaComputeCapability& cc) {
    return H::combine(std::move(state), cc.major_, cc.minor_,
                      cc.feature_extension_);
  }

 private:
  constexpr TargetCudaComputeCapability(int major, int minor,
                                        FeatureExtension feature_extension)
      : major_(major), minor_(minor), feature_extension_(feature_extension) {}

  int major_ = 0;
  int minor_ = 0;
  FeatureExtension feature_extension_ = FeatureExtension::kNone;
};

constexpr bool CudaComputeCapability::CanRunPtx(
    const TargetCudaComputeCapability& target) const {
  return target.CanRunPtxOn(*this);
}

constexpr bool CudaComputeCapability::CanRunSass(
    const TargetCudaComputeCapability& target) const {
  return target.CanRunSassOn(*this);
}

}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_COMPUTE_CAPABILITY_H_
