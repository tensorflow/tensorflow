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

#include "xla/stream_executor/cuda/cuda_compute_capability.h"

#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.pb.h"

namespace stream_executor {
namespace {

using FeatureExtension = CudaComputeCapability::FeatureExtension;
using CompileMode = CudaComputeCapability::CompileMode;

absl::string_view FeatureExtensionToString(FeatureExtension feature_extension) {
  switch (feature_extension) {
    case FeatureExtension::kNone:
      return "";
    case FeatureExtension::kAcceleratedFeatures:
      return "a";
    case FeatureExtension::kFamilyCompatibleFeatures:
      return "f";
  }
  return "";
}

std::string FormatToString(int major, int minor,
                           FeatureExtension feature_extension) {
  return absl::StrCat(major, ".", minor,
                      FeatureExtensionToString(feature_extension));
}

std::string FormatPtxAsTargetName(int major, int minor,
                                  FeatureExtension feature_extension,
                                  CompileMode compile_mode) {
  absl::string_view prefix = [&]() {
    switch (compile_mode) {
      case CompileMode::kPtx:
        return "compute";
      case CompileMode::kLto:
        return "lto";
      case CompileMode::kSass:
        return "sm";
    }
    return "sm";
  }();
  return absl::StrFormat("%s_%d%d%s", prefix, major, minor,
                         FeatureExtensionToString(feature_extension));
}

CudaComputeCapabilityProto FormatToProto(int major, int minor,
                                         FeatureExtension feature_extension) {
  CudaComputeCapabilityProto proto;
  proto.set_major(major);
  proto.set_minor(minor);

  switch (feature_extension) {
    case FeatureExtension::kNone:
      proto.set_feature_extension(CudaComputeCapabilityProto::NONE);
      break;
    case FeatureExtension::kAcceleratedFeatures:
      proto.set_feature_extension(
          CudaComputeCapabilityProto::ACCELERATED_FEATURES);
      break;
    case FeatureExtension::kFamilyCompatibleFeatures:
      proto.set_feature_extension(
          CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES);
      break;
  }
  return proto;
}

absl::StatusOr<CudaComputeCapability> ParseString(
    absl::string_view cuda_arch_name) {
  std::vector<absl::string_view> split = absl::StrSplit(cuda_arch_name, '.');
  if (split.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid CUDA architecture name: ", cuda_arch_name));
  }

  absl::string_view major_str = split[0];
  absl::string_view minor_str = split[1];

  FeatureExtension feature_extension = FeatureExtension::kNone;
  if (!minor_str.empty() &&
      (minor_str.back() == 'a' || minor_str.back() == 'A')) {
    feature_extension = FeatureExtension::kAcceleratedFeatures;
    minor_str.remove_suffix(1);
  } else if (!minor_str.empty() &&
             (minor_str.back() == 'f' || minor_str.back() == 'F')) {
    feature_extension = FeatureExtension::kFamilyCompatibleFeatures;
    minor_str.remove_suffix(1);
  }

  int major;
  int minor;
  if (!absl::SimpleAtoi(major_str, &major) ||
      !absl::SimpleAtoi(minor_str, &minor)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid CUDA architecture name: ", cuda_arch_name));
  }
  return CudaComputeCapability{major, minor, feature_extension};
}

absl::StatusOr<CudaComputeCapability> ParseProto(
    const CudaComputeCapabilityProto& proto) {
  CudaComputeCapability cc;
  cc.major = proto.major();
  cc.minor = proto.minor();
  switch (proto.feature_extension()) {
    case CudaComputeCapabilityProto::UNSPECIFIED:
      // For backward compatibility we assume sm_90a and sm_100a for Hopper and
      // Blackwell generation GPUs.
      if (cc.major == 9 || cc.major == 10) {
        cc.feature_extension = FeatureExtension::kAcceleratedFeatures;
      } else {
        cc.feature_extension = FeatureExtension::kNone;
      }
      break;
    case CudaComputeCapabilityProto::NONE:
      cc.feature_extension = FeatureExtension::kNone;
      break;
    case CudaComputeCapabilityProto::ACCELERATED_FEATURES:
      cc.feature_extension = FeatureExtension::kAcceleratedFeatures;
      break;
    case CudaComputeCapabilityProto::FAMILY_COMPATIBLE_FEATURES:
      cc.feature_extension = FeatureExtension::kFamilyCompatibleFeatures;
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid feature extension: ", proto.feature_extension()));
  }
  return cc;
}

}  // namespace

absl::StatusOr<CudaComputeCapability> CudaComputeCapability::FromString(
    absl::string_view cuda_arch_name) {
  return ParseString(cuda_arch_name);
}

std::string CudaComputeCapability::ToString() const {
  return FormatToString(major, minor, feature_extension);
}

std::string CudaComputeCapability::GetPtxAsTargetName(
    CompileMode compile_mode) const {
  return FormatPtxAsTargetName(major, minor, feature_extension, compile_mode);
}

absl::StatusOr<CudaComputeCapability> CudaComputeCapability::FromProto(
    const CudaComputeCapabilityProto& proto) {
  return ParseProto(proto);
}

CudaComputeCapabilityProto CudaComputeCapability::ToProto() const {
  return FormatToProto(major, minor, feature_extension);
}

absl::StatusOr<TargetCudaComputeCapability> TargetCudaComputeCapability::Create(
    int major, int minor, FeatureExtension feature_extension) {
  if (major < 0 || minor < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid CUDA compute capability ",
                     FormatToString(major, minor, feature_extension),
                     ": major and minor must be non-negative."));
  }
  switch (feature_extension) {
    case FeatureExtension::kNone:
      return TargetCudaComputeCapability(major, minor, feature_extension);
    case FeatureExtension::kAcceleratedFeatures:
      if (major < DeviceCudaComputeCapability::kHopper) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid CUDA compute capability ",
            FormatToString(major, minor, feature_extension),
            ": accelerated feature extension 'a' requires SM 9.0 or newer."));
      }
      return TargetCudaComputeCapability(major, minor, feature_extension);
    case FeatureExtension::kFamilyCompatibleFeatures:
      if (major < DeviceCudaComputeCapability::kBlackwell) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid CUDA compute capability ",
                         FormatToString(major, minor, feature_extension),
                         ": family-compatible feature extension 'f' requires "
                         "SM 10.0 or newer."));
      }
      return TargetCudaComputeCapability(major, minor, feature_extension);
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Invalid CUDA feature extension: ", static_cast<int>(feature_extension)));
}

absl::StatusOr<TargetCudaComputeCapability> TargetCudaComputeCapability::Create(
    const DeviceCudaComputeCapability& device,
    FeatureExtension feature_extension) {
  return Create(device.major, device.minor, feature_extension);
}

TargetCudaComputeCapability TargetCudaComputeCapability::DefaultForDevice(
    const DeviceCudaComputeCapability& device) {
  FeatureExtension feature_extension =
      device.major >= DeviceCudaComputeCapability::kHopper
          ? FeatureExtension::kAcceleratedFeatures
          : FeatureExtension::kNone;
  absl::StatusOr<TargetCudaComputeCapability> target =
      Create(device, feature_extension);
  CHECK_OK(target);
  return *target;
}

absl::StatusOr<TargetCudaComputeCapability>
TargetCudaComputeCapability::FromString(absl::string_view cuda_arch_name) {
  absl::StatusOr<CudaComputeCapability> parsed = ParseString(cuda_arch_name);
  if (!parsed.ok()) {
    return parsed.status();
  }
  return Create(parsed->major, parsed->minor, parsed->feature_extension);
}

std::string TargetCudaComputeCapability::ToString() const {
  return FormatToString(major_, minor_, feature_extension_);
}

std::string TargetCudaComputeCapability::GetPtxAsTargetName(
    CompileMode compile_mode) const {
  return FormatPtxAsTargetName(major_, minor_, feature_extension_,
                               compile_mode);
}

absl::StatusOr<TargetCudaComputeCapability>
TargetCudaComputeCapability::FromProto(
    const CudaComputeCapabilityProto& proto) {
  absl::StatusOr<CudaComputeCapability> parsed = ParseProto(proto);
  if (!parsed.ok()) {
    return parsed.status();
  }
  return Create(parsed->major, parsed->minor, parsed->feature_extension);
}

CudaComputeCapabilityProto TargetCudaComputeCapability::ToProto() const {
  return FormatToProto(major_, minor_, feature_extension_);
}

}  // namespace stream_executor
