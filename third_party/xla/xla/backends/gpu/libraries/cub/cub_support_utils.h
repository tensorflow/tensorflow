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

#ifndef XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SUPPORT_UTILS_H_
#define XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SUPPORT_UTILS_H_

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {
namespace gpu {

// CUB library calls.
// Reference: https://nvidia.github.io/cccl/unstable/cub/

// Custom call before scratch size is assigned by EstimateCubScratchSizePass.
inline constexpr absl::string_view
    kCubDeviceRadixSortUnassignedScratchSizeTarget =
        "xla.gpu.ext.cub_sort_unassigned_scratch_size";
inline constexpr absl::string_view
    kCubDeviceRadixSortKeysUnassignedScratchSizeTarget =
        "xla.gpu.ext.cub_sort_keys_unassigned_scratch_size";
inline constexpr absl::string_view
    kCubDeviceRadixSortPairsUnassignedScratchSizeTarget =
        "xla.gpu.ext.cub_sort_pairs_unassigned_scratch_size";

inline constexpr absl::string_view kCubDeviceRadixSortPairsTarget =
    "xla.gpu.ext.cub_sort_pairs";
inline constexpr absl::string_view kCubDeviceRadixSortKeysTarget =
    "xla.gpu.ext.cub_sort_keys";

bool IsCubDeviceRadixSortNoScratchSize(const HloInstruction& hlo);

inline constexpr absl::string_view kCubDeviceScanUnassignedScratchSizeTarget =
    "xla.gpu.ext.cub_scan_unassigned_scratch_size";

inline constexpr absl::string_view kCubDeviceScanTarget =
    "xla.gpu.ext.cub_scan";

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_LIBRARIES_CUB_CUB_SUPPORT_UTILS_H_
