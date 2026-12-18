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

#include "absl/base/no_destructor.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_driver_cbid.h"
#include "xla/backends/profiler/gpu/cuda_version_variants.h"

namespace xla {
namespace profiler {
namespace cuda_versions {

// Previous impacted version is 12.0, Cbids supported here are [701, 724).
const CbidCategoryMap& GetExtraCallbackIdCategories12030(int cuda_version) {
  if (cuda_version < 12030) {
    return EmptyCallbackIdCategories();
  }
  static const absl::NoDestructor<CbidCategoryMap> kCbidCategoryMap({
      {CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode /* 712 */,
       CbidCategory::kGraphNode},
      {CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v2 /* 723 */,
       CbidCategory::kGraphNode},
      {CUPTI_DRIVER_TRACE_CBID_cuMulticastCreate /* 706 */, CbidCategory::kVmm},
      {CUPTI_DRIVER_TRACE_CBID_cuMulticastAddDevice /* 707 */,
       CbidCategory::kVmm},
      {CUPTI_DRIVER_TRACE_CBID_cuMulticastBindMem /* 708 */,
       CbidCategory::kVmm},
      {CUPTI_DRIVER_TRACE_CBID_cuMulticastUnbind /* 710 */, CbidCategory::kVmm},
      {CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams /* 714 */,
       CbidCategory::kGraphNode},
      {CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph /* 720 */,
       CbidCategory::kGraph},
      {CUPTI_DRIVER_TRACE_CBID_cuGraphConditionalHandleCreate /* 722 */,
       CbidCategory::kGraphNode},
  });
  return *kCbidCategoryMap;
}

absl::Span<const CUpti_driver_api_trace_cbid>
GetGraphNodeUpdateCallbackIds12030(int cuda_version) {
  if (cuda_version < 12030) {
    return {};
  }
  static constexpr CUpti_driver_api_trace_cbid kCbids[] = {
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams /* 714 */};
  return kCbids;
}

}  // namespace cuda_versions

}  // namespace profiler
}  // namespace xla
