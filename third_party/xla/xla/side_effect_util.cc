/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/side_effect_util.h"

#include <array>

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace xla {

const char kXlaHostTransferRendezvousNameAttr[] =
    "_xla_host_transfer_rendezvous";

const char kXlaHostTransferHandlerNameAttr[] =
    "_xla_host_transfer_handler_name";

const char kXlaHostTransferTfRendezvousHandlerName[] = "tf_rendezvous";

const char kXlaHostTransferPjRtRendezvousHandlerName[] = "pjrt_rendezvous";

const char kXlaComputeTypeAttr[] = "_xla_compute_type";

const char kXlaComputeTypeSparse[] = "sparse";

const char kXlaComputeTypeDense[] = "dense";

const char kXlaComputeTypeHost[] = "host";

const char kXlaComputeTypeSparseOffload[] = "sparseoffload";

const char kXlaMaxIdsPerPartitionAttr[] = "_xla_max_ids_per_partition";

const char kXlaMaxUniqueIdsPerPartitionAttr[] =
    "_xla_max_unique_ids_per_partition";

const char kXlaMaxValencyAttr[] = "_xla_max_valency";

const char kXlaShardingStrategyAttr[] = "_xla_sharding_strategy";

const char kXlaShardingStrategyMod[] = "mod";

const char kXlaShardingStrategyDiv[] = "div";

const char kXlaPadValueAttr[] = "_xla_pad_value";

const char kXlaQuantizationHighValueAttr[] = "_xla_quantization_high_value";

const char kXlaQuantizationLowValueAttr[] = "_xla_quantization_low_value";

const char kXlaQuantizationNumBucketsValueAttr[] =
    "_xla_quantization_num_buckets_value";

const char kXlaTableId[] = "_xla_table_id";

const char kXlaBufferPlacementAttr[] = "_xla_buffer_placement";

const char kXlaBufferPlacementParam[] = "arg";

const char kXlaStreamAnnotationAttr[] = "_xla_stream_annotation";

const char kXlaCollectiveStreamAnnotation[] = "collective";

const char kCollectiveCommunicationDomainAttr[] =
    "collective_communication_domain";

const char kXlaLocalityDomainStreamAnnotationPrefix[] = "locality_domain:";

const char kXlaCollectiveMatmulAttr[] = "_xla_collective_matmul";

const char kXlaCollectiveMatmulLhsAg[] = "lhs_ag";

const char kXlaCollectiveMatmulRhsAg[] = "rhs_ag";

const char kXlaCollectiveMatmulRs[] = "rs";

const char kXlaCollectiveMatmulNone[] = "none";

const char kXlaMultiRecvCountAttr[] = "_xla_multi_recv_count";

const char kXlaSchedulingGroupIdAttr[] = "_scheduling_group_id";

const char kXlaNoOpSchedulingGroup[] = "noop";

const char kXlaSchedulingGroupDeepPipelineAttr[] =
    "_scheduling_group_deep_pipeline";

const char kMustFuseAttr[] = "MUST_FUSE";

const char kFuseLimitAttr[] = "FUSE_LIMIT";

const char kMaximalFuseAttr[] = "MAXIMAL_FUSE";

const char kBufferingLevelAttr[] = "buffering_level";

const char kOutputWindowBoundsAttr[] = "output_window_bounds";

const char kKernelWindowBoundsAttr[] = "kernel_window_bounds";

const char kScopedVmemLimitKibAttr[] = "scoped_vmem_limit_kib";

const char kIntegerAttr[] = "integer";

const char kXlaCseSafeZeroOperandAttr[] = "_xla_cse_safe_zero_operand";

const char kXlaTpuNativeBf16Attr[] = "_xla_tpu_native_bf16";

const char kCollectiveGroupKeyAttr[] = "collective_group_key";

const char kCollectiveGroupMarkerAttr[] = "_collectives_group";

const char kCombinerKeyAttr[] = "combiner_key";

const char kNumSlotVariables[] = "_num_slot_variables";

const char kNumHyperparameters[] = "_num_hyperparameters";

const char kLogTag[] = "_xla_log_tag";

const char kXlaTableNameAttr[] = "_xla_table_name";

const char kXlaVocabSizeAttr[] = "_xla_vocab_size";
const char kXlaFeatureWidthAttr[] = "_xla_feature_width";
const char kXlaSampleCountAttr[] = "_xla_sample_count";

const char kIsPipelineableAttr[] = "is_pipelineable";

const char kXlaLoopUnrollAttr[] = "_xla_loop_unroll_strategy";

const char kSpmdGeneratedAttr[] = "is_spmd_generated";

absl::Span<const absl::string_view> AllowedWindowConfigFrontendAttributes() {
  static const std::array<absl::string_view, 3> kAllowed = {
      kBufferingLevelAttr, kOutputWindowBoundsAttr, kKernelWindowBoundsAttr};
  return kAllowed;
}

absl::Span<const absl::string_view> AllowedIntegerConfigFrontendAttributes() {
  static const std::array<absl::string_view, 1> kAllowed = {kIntegerAttr};
  return kAllowed;
}

const absl::flat_hash_set<absl::string_view>& AllowedCallFrontendAttributes() {
  static const absl::NoDestructor<absl::flat_hash_set<absl::string_view>>
      kAllowed([] {
        absl::flat_hash_set<absl::string_view> attrs = {
            kMustFuseAttr, kScopedVmemLimitKibAttr, kXlaTpuNativeBf16Attr};
        const absl::Span<const absl::string_view> window_attrs =
            AllowedWindowConfigFrontendAttributes();
        attrs.insert(window_attrs.begin(), window_attrs.end());
        const absl::Span<const absl::string_view> integer_attrs =
            AllowedIntegerConfigFrontendAttributes();
        attrs.insert(integer_attrs.begin(), integer_attrs.end());
        return attrs;
      }());
  return *kAllowed;
}

}  // namespace xla
