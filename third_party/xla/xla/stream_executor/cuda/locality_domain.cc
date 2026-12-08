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

#include "xla/stream_executor/cuda/locality_domain.h"

#include <cstring>  // IWYU pragma: keep
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"  // IWYU pragma: keep
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"  // IWYU pragma: keep
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/cuda/cuda_status.h"  // IWYU pragma: keep
#include "xla/stream_executor/cuda/green_context.h"

namespace stream_executor::gpu {

#if CUDA_VERSION >= 13040
namespace {

// Returns the CUDA driver version encoded as 1000 * major + 10 * minor
// (matching CUDA_VERSION, e.g. 13040 for CUDA 13.4).
absl::StatusOr<int> GetCudaDriverVersion() {
  int driver_version = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDriverGetVersion(&driver_version),
                                 "Failed to query CUDA driver version"));
  return driver_version;
}

}  // namespace
#endif  // CUDA_VERSION >= 13040

LocalityDomain::LocalityDomain(int locality_domain_id,
                               std::unique_ptr<GreenContext> green_context)
    : locality_domain_id_(locality_domain_id),
      green_context_(std::move(green_context)) {}

absl::StatusOr<int> GetLocalityDomainCount(CUdevice device) {
#if CUDA_VERSION >= 13040
  ABSL_ASSIGN_OR_RETURN(int driver_version, GetCudaDriverVersion());
  if (driver_version < 13040) {
    return absl::UnimplementedError(absl::StrCat(
        "CUDA locality domains require CUDA driver 13.4 or newer; driver "
        "version is ",
        driver_version));
  }

  int count = 0;
  absl::Status status = cuda::ToStatus(cuDeviceGetAttribute(
      &count, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, device));
  if (!status.ok()) {
    return absl::InternalError(absl::StrCat(
        "Failed to query CUDA locality domain count: ", status.ToString()));
  }
  if (count <= 0) {
    return absl::InternalError(
        absl::StrCat("Invalid CUDA locality domain count for device: ", count));
  }
  return count;
#else
  (void)device;
  return absl::UnimplementedError(
      "CUDA locality domains require CUDA 13.4 or newer");
#endif  // CUDA_VERSION >= 13040
}

absl::StatusOr<std::vector<std::unique_ptr<LocalityDomain>>>
CreateLocalityDomains(CUdevice device) {
#if CUDA_VERSION >= 13040
  ABSL_ASSIGN_OR_RETURN(int count, GetLocalityDomainCount(device));
  ABSL_ASSIGN_OR_RETURN(int driver_version, GetCudaDriverVersion());

  CUdevResource sm_resource;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuDeviceGetDevResource(device, &sm_resource, CU_DEV_RESOURCE_TYPE_SM)));

#if CUDA_VERSION >= 13050
  constexpr unsigned int kLocalityDomainSupplementalSmsFlag =
      CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
#else
  constexpr unsigned int kLocalityDomainSupplementalSmsFlag = 0;
#endif  // CUDA_VERSION >= 13050

  // On CUDA 13.5+, pass smCount = 0 with SUPPLEMENTAL_SMS (and no BACKFILL)
  // to assign each domain all physical SMs on its die. Requesting an equal
  // share with BACKFILL (the CUDA 13.4 fallback) pulls SMs across dies when
  // dies have unequal SM counts due to harvesting.
  unsigned int sm_count = 0;
  unsigned int group_flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
  if (CUDA_VERSION >= 13050 && driver_version >= 13050) {
    group_flags |= kLocalityDomainSupplementalSmsFlag;
  } else {
    sm_count = sm_resource.sm.smCount / static_cast<unsigned int>(count);
    group_flags |= CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
  }

  std::vector<CUdevResource> domain_sms(count);
  std::vector<CU_DEV_SM_RESOURCE_GROUP_PARAMS> params(count);
  for (int i = 0; i < count; ++i) {
    std::memset(&params[i], 0, sizeof(params[i]));
    params[i].smCount = sm_count;
    params[i].flags = group_flags;
    params[i].localityDomainId = static_cast<unsigned int>(i);
  }

  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDevSmResourceSplit(
      domain_sms.data(), static_cast<unsigned int>(count), &sm_resource,
      /*remainder=*/nullptr, /*flags=*/0, params.data())));

  std::vector<std::unique_ptr<LocalityDomain>> domains;
  domains.reserve(count);
  for (int i = 0; i < count; ++i) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<GreenContext> green_context,
                     GreenContext::Create(device, domain_sms[i]));
    domains.push_back(
        std::make_unique<LocalityDomain>(i, std::move(green_context)));
  }
  return domains;
#else
  (void)device;
  return absl::UnimplementedError(
      "CUDA locality domains require CUDA 13.4 or newer");
#endif  // CUDA_VERSION >= 13040
}

}  // namespace stream_executor::gpu
