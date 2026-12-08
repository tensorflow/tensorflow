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

#ifndef XLA_SIDE_EFFECT_UTIL_H_
#define XLA_SIDE_EFFECT_UTIL_H_

#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace xla {

// XLA frontend attribute name which specifies the rendezvous name.
extern const char kXlaHostTransferRendezvousNameAttr[];

// XLA frontend attribute name which specifies the name of host side handler
// associates with this transfer.
extern const char kXlaHostTransferHandlerNameAttr[];

// XLA frontend attribute value of the name of TensorFlow Rendezvous Host
// Command Handler.
extern const char kXlaHostTransferTfRendezvousHandlerName[];

// XLA frontend attribute value of the name of PjRt Rendezvous Host
// Transfer Handler.
extern const char kXlaHostTransferPjRtRendezvousHandlerName[];

// XLA frontend attribute name which specifies the type of computation.
extern const char kXlaComputeTypeAttr[];

// XLA frontend attribute values for kXlaComputeTypeAttr
extern const char kXlaComputeTypeSparse[];
extern const char kXlaComputeTypeDense[];
extern const char kXlaComputeTypeHost[];
extern const char kXlaComputeTypeSparseOffload[];

// XLA frontend attribute name for the maximum number of ids expected per
// partition *before* an input batch is partitioned.
extern const char kXlaMaxIdsPerPartitionAttr[];

// XLA frontend attribute name for the maximum number of unique ids expected per
// partition *after* an input batch is partitioned.
extern const char kXlaMaxUniqueIdsPerPartitionAttr[];

// XLA frontend attribute name for the maximum valency of a sample. Currently
// only used for the custom combiner coarse-grain op.
extern const char kXlaMaxValencyAttr[];

// XLA frontend attribute for how to assign ids to partitions.
extern const char kXlaShardingStrategyAttr[];

// XLA frontend attribute values for kXlaShardingStrategyAttr.
extern const char kXlaShardingStrategyMod[];
extern const char kXlaShardingStrategyDiv[];

// XLA frontend attribute for pad value.
extern const char kXlaPadValueAttr[];

// XLA frontend attributes for simulated quantization.
extern const char kXlaQuantizationHighValueAttr[];
extern const char kXlaQuantizationLowValueAttr[];
extern const char kXlaQuantizationNumBucketsValueAttr[];

// XLA frontend attribute for table id.
extern const char kXlaTableId[];

// XLA frontend attribute for buffer placement.
extern const char kXlaBufferPlacementAttr[];
extern const char kXlaBufferPlacementParam[];

// XLA frontend attribute for stream annotation.
extern const char kXlaStreamAnnotationAttr[];
extern const char kXlaCollectiveStreamAnnotation[];
extern const char kXlaLocalityDomainStreamAnnotationPrefix[];

// XLA frontend attribute for selecting a collective communication domain.
extern const char kCollectiveCommunicationDomainAttr[];

// XLA frontend attribute for collective matmul control.
extern const char kXlaCollectiveMatmulAttr[];

// XLA frontend attribute values for kXlaCollectiveMatmulAttr
extern const char kXlaCollectiveMatmulLhsAg[];
extern const char kXlaCollectiveMatmulRhsAg[];
extern const char kXlaCollectiveMatmulRs[];
extern const char kXlaCollectiveMatmulNone[];

// XLA frontend attribute for specifying the number of sends this recv should
// match.
extern const char kXlaMultiRecvCountAttr[];

// XLA frontend attribute for specifying the scheduling group id annotations.
extern const char kXlaSchedulingGroupIdAttr[];
// XLA frontend attribute value for a group that will not actually be scheduled.
extern const char kXlaNoOpSchedulingGroup[];
// XLA frontend attribute that puts the scheduling group of an instruction in
// deep pipelining mode (value "true"). Data-dependent members of such a group
// (e.g. a collective and the computation consuming its result) may be merged
// into a single deep-pipelined operation by the backend, so the group may
// contain data dependencies. The mode applies to the whole group as soon as
// one member carries it.
extern const char kXlaSchedulingGroupDeepPipelineAttr[];

// XLA frontend attributes for specifying fusion directives.
// MUST_FUSE: all ops labeled so should form as single fusion,
// MAXIMAL_FUSE: all ops labeled should be in a fusion, but can be split among
// multiple fusions, else, the compiler will return errors.
// TODO(b/366060148): Currently, the JAX framework has not finalized on the
// frontend attribute name for MUST_FUSE and MAXIMAL_FUSE. Update this code
// once the name is finalized and any additional attributes related to fusion
// are added.
extern const char kMustFuseAttr[];
extern const char kMaximalFuseAttr[];
extern const char kFuseLimitAttr[];
extern const char kBufferingLevelAttr[];
extern const char kOutputWindowBoundsAttr[];
extern const char kKernelWindowBoundsAttr[];
extern const char kScopedVmemLimitKibAttr[];
extern const char kIntegerAttr[];
extern const char kXlaCseSafeZeroOperandAttr[];

// XLA:TPU frontend attribute that opts a fusion into native packed bf16
// emission whatever the global bf16 emission mode. It applies to the whole
// fusion: one fused instruction carrying it with value "true" opts in every
// bf16 op that XLA fuses with it. On a call it propagates to the callee.
extern const char kXlaTpuNativeBf16Attr[];

// Returns the allowlist of frontend attribute names that configure window
// bounds or buffering.
absl::Span<const absl::string_view> AllowedWindowConfigFrontendAttributes();

// Returns the allowlist of frontend attribute names that configure integer
// execution.
absl::Span<const absl::string_view> AllowedIntegerConfigFrontendAttributes();

// Returns the allowlist of fusion and backend configuration frontend attribute
// names propagated from call instructions to their callees.
const absl::flat_hash_set<absl::string_view>& AllowedCallFrontendAttributes();

// Frontend attribute asking XLA to launch and schedule independent collectives
// with the same nonempty value as one group. Groups may mix operation types;
// for example, they can prefetch the next layer's weights together.
//
// The key constrains only transformations that combine distinct collective
// operations. For example, combining collectives from separate FSDP layers
// would couple their scheduling and extend buffer lifetimes. Thus a keyed
// collective must not be combined with an unannotated collective or one
// carrying a different key.
//
// It does not freeze a collective: XLA may CSE, replace, decompose, split, or
// move it. CSE may eliminate equivalent collectives across keys. A rewrite that
// reduces communication in a serial chain may retain its sole or common key,
// or clear conflicting keys. Other rewrites forward the key.
//
// Grouping is a best-effort performance hint. Moved members may land in
// different computations and no longer group. Frontends must use a module-wide
// unique key per logical group to avoid collisions after such moves.
extern const char kCollectiveGroupKeyAttr[];

// Internal marker on an outlined call or async-start operation whose called
// computation contains collective operations that must be launched together.
// During compilation, XLA outlines collectives with the same nonempty
// kCollectiveGroupKeyAttr value into such calls.
extern const char kCollectiveGroupMarkerAttr[];

// Frontend attribute key that partitions ordinary same-type collective
// combining.
//
// Unlike kCollectiveGroupKeyAttr, it does not request a runtime launch group;
// it only controls which otherwise-compatible collectives a combiner may merge.
//
// For example, otherwise-compatible all-reduces with the same key can be
// combined into one tuple-shaped all-reduce that operates on multiple buffers.
// Combining composes with collective grouping: a combined all-gather and a
// combined all-reduce can then share one collective group.
extern const char kCombinerKeyAttr[];

extern const char kNumSlotVariables[];
extern const char kNumHyperparameters[];

// XLA frontend attribute for specifying the tag of a log instruction.
extern const char kLogTag[];

// XLA frontend attribute for specifying the table name for SparseDenseMatmulOp.
extern const char kXlaTableNameAttr[];

extern const char kXlaVocabSizeAttr[];
extern const char kXlaFeatureWidthAttr[];
extern const char kXlaSampleCountAttr[];

// Frontend attribute key marking collectives selected for explicit pipelining.
extern const char kIsPipelineableAttr[];

// Frontend attribute key used to control loop unrolling.
extern const char kXlaLoopUnrollAttr[];

// Frontend attribute key marking collectives generated by the SPMD partitioner.
// Set to "true" on collectives created during SPMD partitioning (e.g.,
// all-reduces from reduce_sum across sharded axes). Backend-specific passes
// can convert this to backend config (e.g., GpuBackendConfig).
extern const char kSpmdGeneratedAttr[];

}  // namespace xla

#endif  // XLA_SIDE_EFFECT_UTIL_H_
