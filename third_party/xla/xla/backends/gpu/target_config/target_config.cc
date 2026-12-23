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

#include "xla/backends/gpu/target_config/target_config.h"

#include <cstddef>
#include <optional>
#include <string>

#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/target_config/embed_gpu_specs.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

namespace se = ::stream_executor;

namespace {

absl::StatusOr<absl::string_view> GetEmbeddedGpuTargetConfigData(
    GpuModel gpu_model) {
  absl::string_view filename;
  switch (gpu_model) {
    case GpuModel::A100_PCIE_80:
      filename = "a100_pcie_80.txtpb";
      break;
    case GpuModel::A100_SXM_40:
      filename = "a100_sxm_40.txtpb";
      break;
    case GpuModel::A100_SXM_80:
      filename = "a100_sxm_80.txtpb";
      break;
    case GpuModel::A6000:
      filename = "a6000.txtpb";
      break;
    case GpuModel::B200:
      filename = "b200.txtpb";
      break;
    case GpuModel::B200_MIG:
      filename = "b200_mig.txtpb";
      break;
    case GpuModel::B300:
      filename = "b300.txtpb";
      break;
    case GpuModel::BMG_G21:
      filename = "bmg_g21.txtpb";
      break;
    case GpuModel::H100_PCIE:
      filename = "h100_pcie.txtpb";
      break;
    case GpuModel::H100_SXM:
      filename = "h100_sxm.txtpb";
      break;
    case GpuModel::H100_SXM_MIG:
      filename = "h100_sxm_mig.txtpb";
      break;
    case GpuModel::H200:
      filename = "h200.txtpb";
      break;
    case GpuModel::MI200:
      filename = "mi200.txtpb";
      break;
    case GpuModel::MI300:
      filename = "mi300.txtpb";
      break;
    case GpuModel::MI350:
      filename = "mi350.txtpb";
      break;
    case GpuModel::MI450:
      filename = "mi450.txtpb";
      break;
    case GpuModel::GFX1250_STRICT:
      filename = "gfx1250_strict.txtpb";
      break;
    case GpuModel::P100:
      filename = "p100.txtpb";
      break;
    case GpuModel::PVC:
      filename = "pvc.txtpb";
      break;
    case GpuModel::VR_NVL72:
      filename = "vr_nvl72.txtpb";
      break;
    case GpuModel::V100:
      filename = "v100.txtpb";
      break;
    case GpuModel::GB200:
      filename = "gb200.txtpb";
      break;
    case GpuModel::GB300:
      filename = "gb300.txtpb";
      break;
    case GpuModel::RTX6000PRO:
      filename = "rtx6000pro.txtpb";
      break;
    default:
      return absl::NotFoundError(
          absl::StrCat("Embedded file not found: ", gpu_model, ".txtpb"));
  }

  const struct FileToc* toc = embed_gpu_specs_create();
  for (size_t i = 0; i < embed_gpu_specs_size(); ++i) {
    if (toc[i].name == filename) {
      return absl::string_view(toc[i].data, toc[i].size);
    }
  }
  return absl::NotFoundError(
      absl::StrCat("Embedded file not found: ", filename));
}

}  // namespace

absl::StatusOr<stream_executor::GpuTargetConfigProto> GetGpuTargetConfig(
    GpuModel gpu_model) {
  using GpuModelTargetConfigMap =
      absl::flat_hash_map<GpuModel, stream_executor::GpuTargetConfigProto>;

  static absl::Mutex mu(absl::kConstInit);
  static absl::NoDestructor<GpuModelTargetConfigMap> cache ABSL_GUARDED_BY(mu);

  {
    absl::MutexLock lock(mu);
    auto it = cache->find(gpu_model);
    if (it != cache->end()) {
      return it->second;
    }
  }

  ABSL_ASSIGN_OR_RETURN(absl::string_view gpu_spec,
                   GetEmbeddedGpuTargetConfigData(gpu_model));

  stream_executor::GpuTargetConfigProto config;
  if (!google::protobuf::TextFormat::ParseFromString(gpu_spec, &config)) {
    return absl::InternalError(absl::StrCat(
        "Failed to parse GpuTargetConfigProto from embedded data for: ",
        gpu_model));
  }

  {
    absl::MutexLock lock(mu);
    cache->emplace(gpu_model, config);
  }

  return config;
}

GpuTargetConfig::GpuTargetConfig(se::StreamExecutor* s)
    : device_description(
          s->GetDeviceDescription().DeviceSpecificFieldsCleared()),
      target_compute_capability(
          se::TargetGpuComputeCapability::DefaultForDevice(
              device_description.gpu_compute_capability())),
      platform_name(s->GetPlatform()->Name()),
      device_description_str(s->GetDeviceDescription().name()) {}

bool GpuTargetConfig::MatchesTargetConfig(const GpuTargetConfig& target) const {
  if (target.device_description.memory_bus_width().has_value()) {
    return *this == target;
  }
  GpuTargetConfig legacy_local = *this;
  legacy_local.device_description.set_memory_bus_width(std::nullopt);
  return legacy_local == target;
}

absl::StatusOr<GpuTargetConfig> GpuTargetConfig::FromProto(
    const se::GpuTargetConfigProto& proto) {
  GpuTargetConfig target_config;
  ABSL_ASSIGN_OR_RETURN(target_config.device_description,
                   se::DeviceDescription::FromProto(proto.gpu_device_info()));
  if (proto.has_target_compute_capability()) {
    ABSL_ASSIGN_OR_RETURN(target_config.target_compute_capability,
                     se::TargetGpuComputeCapability::FromProto(
                         proto.target_compute_capability()));
    if (proto.gpu_device_info().compute_capability_case() ==
        se::GpuDeviceInfoProto::COMPUTE_CAPABILITY_NOT_SET) {
      return absl::InvalidArgumentError(
          "GpuTargetConfigProto has target_compute_capability set, but "
          "gpu_device_info has no compute capability set.");
    }
    const se::DeviceGpuComputeCapability& device_cc =
        target_config.device_description.gpu_compute_capability();
    if (const se::TargetCudaComputeCapability* target_cuda =
            target_config.target_compute_capability.cuda_compute_capability()) {
      const se::DeviceCudaComputeCapability* device_cuda =
          device_cc.cuda_compute_capability();
      if (device_cuda == nullptr) {
        return absl::InvalidArgumentError(
            "GpuTargetConfigProto has CUDA target_compute_capability but "
            "non-CUDA gpu_device_info.");
      }
      if (!target_cuda->CanRunSassOn(*device_cuda)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Target CUDA compute capability ", target_cuda->ToString(),
            " cannot run SASS on device CUDA compute capability ",
            device_cuda->major, ".", device_cuda->minor, "."));
      }
    } else if (const se::RocmComputeCapability* target_rocm =
                   target_config.target_compute_capability
                       .rocm_compute_capability()) {
      const se::RocmComputeCapability* device_rocm =
          device_cc.rocm_compute_capability();
      if (device_rocm == nullptr || *target_rocm != *device_rocm) {
        return absl::InvalidArgumentError(
            "GpuTargetConfigProto ROCm target_compute_capability does not "
            "match gpu_device_info.");
      }
    } else if (const se::OneAPIComputeCapability* target_oneapi =
                   target_config.target_compute_capability
                       .oneapi_compute_capability()) {
      const se::OneAPIComputeCapability* device_oneapi =
          device_cc.oneapi_compute_capability();
      if (device_oneapi == nullptr || *target_oneapi != *device_oneapi) {
        return absl::InvalidArgumentError(
            "GpuTargetConfigProto oneAPI target_compute_capability does not "
            "match gpu_device_info.");
      }
    }
  } else if (proto.gpu_device_info().has_cuda_compute_capability()) {
    // 6-month backward-compatibility fallback for protos serialized before
    // target_compute_capability (field 9) existed (b/592571332).
    ABSL_ASSIGN_OR_RETURN(se::TargetCudaComputeCapability target_cuda,
                     se::TargetCudaComputeCapability::FromProto(
                         proto.gpu_device_info().cuda_compute_capability()));
    target_config.target_compute_capability = target_cuda;
  } else {
    target_config.target_compute_capability =
        se::TargetGpuComputeCapability::DefaultForDevice(
            target_config.device_description.gpu_compute_capability());
  }
  target_config.platform_name = proto.platform_name();
  target_config.device_description_str = proto.device_description_str();
  // Fall back to device_description_str for legacy protos that omit
  // gpu_device_info.name (or leave it at kUndefinedString).
  if ((target_config.device_description.name().empty() ||
       target_config.device_description.name() ==
           se::DeviceDescription::kUndefinedString) &&
      !target_config.device_description_str.empty()) {
    target_config.device_description.set_name(
        target_config.device_description_str);
  }
  // TODO(b/497743152): Move all GPU version numbers into GpuTargetConfig.
  if (proto.has_runtime_version() &&
      target_config.device_description.runtime_version() ==
          se::SemanticVersion(0, 0, 0)) {
    se::SemanticVersion runtime_version(proto.runtime_version().major(),
                                        proto.runtime_version().minor(),
                                        proto.runtime_version().patch());
    target_config.device_description.set_runtime_version(runtime_version);
  }
  return target_config;
}

se::GpuTargetConfigProto GpuTargetConfig::ToProto() const {
  se::GpuTargetConfigProto proto;
  *proto.mutable_gpu_device_info() = device_description.ToProto();
  *proto.mutable_target_compute_capability() =
      target_compute_capability.ToProto();
  // TODO(b/592571332): Stop dual-writing feature_extension onto
  // gpu_device_info.cuda_compute_capability >= 14 days after this lands
  // (2-week GPU AOT forward-compatibility window).
  if (const se::TargetCudaComputeCapability* target_cuda =
          target_compute_capability.cuda_compute_capability();
      target_cuda != nullptr &&
      proto.gpu_device_info().has_cuda_compute_capability()) {
    const se::CudaComputeCapabilityProto& device_cuda =
        proto.gpu_device_info().cuda_compute_capability();
    if (se::TargetCudaComputeCapability::IsValid(
            device_cuda.major(), device_cuda.minor(),
            target_cuda->feature_extension())) {
      proto.mutable_gpu_device_info()
          ->mutable_cuda_compute_capability()
          ->set_feature_extension(target_cuda->ToProto().feature_extension());
    }
  }
  proto.set_platform_name(platform_name);
  se::RuntimeVersionProto runtime_version_proto;
  runtime_version_proto.set_major(
      device_description.runtime_version().major_version());
  runtime_version_proto.set_minor(
      device_description.runtime_version().minor_version());
  runtime_version_proto.set_patch(
      device_description.runtime_version().patch_version());
  *proto.mutable_runtime_version() = runtime_version_proto;
  proto.set_device_description_str(device_description_str);
  return proto;
}

absl::StatusOr<GpuTargetConfig> GetTargetConfigFromFile(
    absl::string_view filename) {
  TF_RET_CHECK(!filename.empty());
  std::string gpu_target_config_string;
  ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
      tsl::Env::Default(), std::string(filename), &gpu_target_config_string));
  stream_executor::GpuTargetConfigProto gpu_target_config_proto;
  if (!google::protobuf::TextFormat::ParseFromString(gpu_target_config_string,
                                           &gpu_target_config_proto)) {
    return absl::FailedPreconditionError(
        "Failed to parse GpuTargetConfigProto");
  }
  return GpuTargetConfig::FromProto(gpu_target_config_proto);
}

}  // namespace xla::gpu
