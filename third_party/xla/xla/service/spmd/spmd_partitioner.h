/* Copyright 2020 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_SPMD_SPMD_PARTITIONER_H_
#define XLA_SERVICE_SPMD_SPMD_PARTITIONER_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/node_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/literal.h"
#include "xla/service/call_graph.h"
#include "xla/service/custom_call_sharding_helper.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {

// Enum representing the partitioning methods for gather and scatter.
enum class GatherScatterPartitioningMethod {
  kExplicitBatch,
  kIndexParallel,
  kOperandPassthrough,
  kTrivialSlicedOperand,
  kIndexPassthrough,
};

struct SpmdPartitionerOptions {
  // Always exchange halo on LHS for all convolutions. If false, backprop filter
  // convolution exchanges halo on RHS.
  bool conv_halo_exchange_always_on_lhs = true;

  // The number of instructions to be reported for the highest memory profile
  // instructions.
  int64_t report_instruction_count = 5;

  // The minimum size in MiB of an einsum operand to be considered using
  // windowed implementation in an HLO loop.
  int64_t threshold_for_windowed_einsum_mib = 256;

  // Whether unroll windowed einsum loop by degree of two.
  bool unroll_windowed_einsum = false;

  // Whether doing bidirectional collective permute in windowed einsum loop.
  bool bidirectional_windowed_einsum = false;

  // Whether the entry computations' signature could change after partitioning.
  bool allow_module_signature_change = true;

  // Whether the entry computations' layout signature could change after
  // partitioning.
  bool allow_module_layout_signature_change = false;

  // If true, keep and reuse the all-gather results at the cost of memory
  // pressure. If false, insert all-gather repeatedly to increase memory
  // efficiency. Then ScheduleAwareCollectiveOpsCSE can be used to remove
  // adjacent duplicates.
  bool cache_all_gather = true;

  // When making a compromise between windowed einsum speed and memory usage
  // prefer the former if true.
  bool choose_faster_windowed_einsum_over_mem = false;

  // Whether to skip checking the numbers and shardings of windowed einsum's
  // users.
  bool skip_checking_windowed_einsum_users = false;

  // Enables windowed einsum for operand all-gather.
  bool enable_windowed_einsum_for_all_gather = true;
  // Enables windowed einsum for result reduce-scatter.
  bool enable_windowed_einsum_for_reduce_scatter = true;

  // Enables a narrow dynamic-slice lowering that broadcasts a single slice
  // from its sharded owner instead of all-gathering the full operand first.
  // Controlled via xla_spmd_enable_dynamic_slice_collective_broadcast.
  bool enable_dynamic_slice_collective_broadcast = false;

  // Maximum number of partitions for the dynamic-slice collective-broadcast
  // lowering. The lowering creates one branch with a full replica group per
  // partition, so this limit bounds quadratic HLO growth.
  int64_t max_dynamic_slice_collective_broadcast_partitions = 32;

  // Whether disable rewrite for dots that share the same
  // operand as an already rewritten windowed einsum loop.
  bool disable_ag_rewrite_for_multiple_consumers = false;

  // Enables partially windowed einsums with more than one sharded operand
  // dimension as seen in simultaneous data and tensor parallelism.
  bool partial_windowed_einsum = false;

  // Partitioning method to prioritize for gather operations.
  std::vector<GatherScatterPartitioningMethod>
      preferred_gather_partition_methods = {
          GatherScatterPartitioningMethod::kExplicitBatch,
          GatherScatterPartitioningMethod::kIndexParallel};

  // Partitioning method to prioritize for scatter operations.
  std::vector<GatherScatterPartitioningMethod>
      preferred_scatter_partition_methods = {
          GatherScatterPartitioningMethod::kExplicitBatch,
          GatherScatterPartitioningMethod::kIndexParallel};

  // The minimum size to enable windowed einsum in total bytes.
  // This combines sizes in bytes of both operands.
  // When it's set, it will override threshold_for_windowed_einsum_mib.
  std::optional<int64_t> total_bytes_windowed_einsum_threshold = std::nullopt;

  // The maximum number of iterations for windowed einsum.
  int64_t max_windowed_einsum_iteration = 32;

  // If true, the partitioner resolves conflicts for instructions. If false, the
  // instructions have compatible sharding across all operands and results.
  bool need_resolve_conflicts = true;
};

SpmdPartitionerOptions SpmdPartitionerOptionsFromHloPassOptions(
    const HloPassOptions& options);

// Class to wrap the computation builder to capture information during SPMD
// transformation.
class SpmdBuilder : public HloComputation::Builder {
 public:
  SpmdBuilder(absl::string_view name, HloInstruction* hlo)
      : HloComputation::Builder(name) {
    visiting_hlo_ = hlo;
  }

  HloInstruction* AddInstruction(
      std::unique_ptr<HloInstruction> instruction) override;

  const std::vector<HloInstruction*>& derived_instructions(
      HloInstruction* hlo) {
    return instructions_.at(hlo);
  }

  void set_visiting_hlo(HloInstruction* hlo) {
    visiting_hlo_ = hlo;
    instructions_[hlo];
  }

  const HloInstruction* visiting_hlo() const { return visiting_hlo_; }

  // Wrapper of queries to broadcast_dims_.
  std::optional<const absl::flat_hash_set<int64_t>*> BroadcastDimsForCreatedHlo(
      const HloInstruction* hlo) {
    auto it = broadcast_dims_.find(hlo);
    if (it == broadcast_dims_.end()) {
      return std::nullopt;
    }
    return &it->second;
  }

 private:
  // Sets the broadcast dims for the newly added/created hlo.
  void SetBroadcastDimsForAddedHlo(const HloInstruction& hlo);

  void SetBroadcastDimsForReshape(const HloInstruction& hlo);

  void SetBroadcastDimsForTranspose(const HloInstruction& hlo);

  void SetBroadcastDimsForPad(const HloInstruction& hlo);

  void SetBroadcastDimsForSlice(const HloInstruction& hlo);

  void SetBroadcastDimsForElementwise(const HloInstruction& hlo);
  // Currently visiting instruction.
  HloInstruction* visiting_hlo_;

  // Map from the currently visiting (old) instruction to new instructions
  // created during SPMD partitioning.
  HloInstructionMapInternal<std::vector<HloInstruction*>> instructions_;

  // Maps from each created instruction to a set of dimensions that are from
  // broadcasts or elementwise ops over broadcasts. This means elements along
  // these dimensions have the same value.
  absl::flat_hash_map<const HloInstruction*, absl::flat_hash_set<int64_t>>
      broadcast_dims_;
};

// A set of functions that create the cross-partition collective ops.
struct SPMDCollectiveOpsCreator {
  // Function used to create a partition ID HLO.
  std::function<HloInstruction*(SpmdBuilder*)> create_partition_id;

  // Function used to create a cross-partition all-reduce HLO.
  std::function<HloInstruction*(
      SpmdBuilder*, HloInstruction* operand, HloComputation* reduction,
      const CollectiveDeviceListBase& partition_subgroups, int64_t channel_id)>
      create_all_reduce;

  // Function used to create a cross-partition collective-permute HLO.
  std::function<HloInstruction*(
      SpmdBuilder*, HloInstruction* operand,
      std::vector<std::pair<int64_t, int64_t>>& src_dst_pairs,
      int64_t next_channel_id)>
      create_collective_permute;

  // Function used to create a cross-partition all-to-all HLO.
  std::function<HloInstruction*(
      SpmdBuilder*, absl::Span<HloInstruction* const> operands,
      const CollectiveDeviceListBase& partition_subgroups, int64_t channel_id,
      std::optional<int64_t> split_dimension)>
      create_all_to_all;

  // Function used to create a cross-partition all-gather HLO. This is optional:
  // if it is nullptr, the partitioner will use all-reduce instead.
  std::function<HloInstruction*(
      SpmdBuilder*, HloInstruction* operand, const Shape& ag_shape,
      const CollectiveDeviceListBase& partition_subgroups, int64_t channel_id,
      int64_t all_gather_dimension)>
      create_all_gather;

  ~SPMDCollectiveOpsCreator();
  SPMDCollectiveOpsCreator& operator=(const SPMDCollectiveOpsCreator&);
};

// Create a default SPMDCollectiveOpsCreator.
SPMDCollectiveOpsCreator GetDefaultCollectiveOpsCreator(int64_t num_partitions,
                                                        int64_t num_replicas);

// Logger to report memory usage during SPMD partitioning.
class SpmdLogger {
 public:
  SpmdLogger(int64_t report_instruction_count, bool disabled)
      : report_instruction_count_(report_instruction_count),
        disabled_(disabled) {}
  static std::string ReportBeforePartition(const HloModule& module,
                                           int64_t report_instruction_count);
  static std::string ReportAfterPartition(const HloModule& module,
                                          int64_t report_instruction_count);

  // Registers the logging for the groups of instructions created to transform
  // the given hlo.
  void RegisterLogEntry(HloInstruction* hlo,
                        const std::vector<HloInstruction*>& group);

  std::string MakeReport();

 private:
  template <typename F>
  static std::string ReportMemoryUsage(const HloModule& module, const F& filter,
                                       int64_t report_instruction_count);

  // A vector of logging messages (one for each original HLO instruction), where
  // the first integer of the pair represents the size of the HBM used.
  std::vector<std::pair<int64_t, std::string>> entries_;

  int64_t report_instruction_count_;

  // Note that we allow creating a *disabled* logger when logging is not
  // enabled, in which case it is supposed to avoid doing any potentially
  // expensive work. The logger is still created in this case and passed to the
  // users to help avoid changing current call sites.
  const bool disabled_;
};

class SpmdPartitioningVisitor;

class SpmdPartitioner : public HloModulePass {
 public:
  SpmdPartitioner(int64_t num_partitions, int64_t num_replicas,
                  SpmdPartitionerOptions options);
  SpmdPartitioner(int64_t num_partitions, int64_t num_replicas,
                  SpmdPartitionerOptions options,
                  SPMDCollectiveOpsCreator collective_ops_creator)
      : num_partitions_(num_partitions),
        num_replicas_(num_replicas),
        options_(std::move(options)),
        collective_ops_creator_(std::move(collective_ops_creator)) {}
  absl::string_view name() const override { return "spmd-partitioning"; }

  // Transforms the given computation with SPMD instructions, replacing it with
  // a new computation.
  absl::StatusOr<bool> PartitionComputation(HloComputation* computation,
                                            const HloSharding& root_sharding,
                                            int64_t* next_channel_id,
                                            SpmdLogger* logger,
                                            const CallGraph& call_graph);

  // Creates all-gather(s) based on HloSharding. Can be overridden to customize.
  // The default uses a single all-gather even if there are multiple sharded
  // dimensions, and adds potential reshapes and transposes to achieve that.
  // If it returns false, the partitioner will fall back to all-reduce.
  // `selected_dims` specifies the dimensions along which the all-gather happens
  // in the tiled sharding, which allows potentially creating a subgroup
  // all-gather.
  virtual HloInstruction* AllGatherShards(
      SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
      int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
      const SPMDCollectiveOpsCreator& collectives_creator);

  // Creates all-reduce(s) across devices along selected_dims in sharding. Can
  // be overridden to customize.
  virtual HloInstruction* AllReduceAlongShardingDims(
      SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
      int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
      const SPMDCollectiveOpsCreator& collectives_creator,
      HloComputation* reduction);

  const SpmdPartitionerOptions& options() { return options_; }

  virtual std::unique_ptr<SpmdPartitioningVisitor> CreateVisitor(
      HloComputation* computation, int64_t num_partitions, int64_t num_replicas,
      const SPMDCollectiveOpsCreator& collective_ops_creator,
      int64_t* next_channel_id, SpmdLogger* logger,
      SpmdPartitionerOptions options, const CallGraph& call_graph);

  // Estimate the memory cost for an op, override this for target-specific
  // op buffer implementation.
  virtual int64_t MemoryCostInBytes(HloInstruction* hlo);

  // Estimate the communication cost for a collective op, override this for
  // target-specific collective implementation.
  virtual int64_t CommunicationCostInBytes(HloInstruction* hlo);

  const absl::flat_hash_set<absl::string_view>& execution_threads() const {
    return execution_threads_;
  }

  // Update module's parameter and output sharding information, based on the
  // sharding information of the module's parameters and outputs.
  static void RecordInputsOutputsSharding(HloModule* module);

  int64_t num_partitions() const { return num_partitions_; }
  int64_t num_replicas() const { return num_replicas_; }
  bool enable_rgv3() const { return enable_rgv3_; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

  // This is the internal implementation for AllGatherShards(), returns a pair
  // of hlo instructions whose first element is the result of the all-gather
  // shard(which might not be the all-gather itself and it could go through
  // some other formatting instructions), and the second element is the
  // all-gather being generated or nullptr is no all-gather is generated.
  std::pair<HloInstruction*, HloInstruction*> AllGatherShardsInternal(
      SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
      int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
      const SPMDCollectiveOpsCreator& collectives_creator, bool per_dim_ag);

  HloInstruction* AllReduceAlongShardingDimsInternal(
      SpmdBuilder* b, HloInstruction* operand, const HloSharding& sharding,
      int64_t* next_channel_id, absl::Span<const int64_t> selected_dims,
      const SPMDCollectiveOpsCreator& collectives_creator,
      HloComputation* reduction, bool per_dim_ar);

  // Verifies that the sharding of instructions in the module are valid, and
  // also fill in missing sharding information.
  virtual absl::Status PreprocessSharding(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Replaces unreduced sharding type with replicated type to decouple unreduced
  // with other sharding types.
  absl::Status ConvertUnreducedSharding(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Returns if the given side-effecting instruction is allowed to have
  // replicated sharding.
  virtual bool CanSideEffectingHaveReplicatedSharding(
      const HloInstruction* hlo) {
    if (hlo->opcode() == HloOpcode::kCustomCall) {
      if (auto* partitioner =
              GetCustomCallPartitioner(hlo->custom_call_target())) {
        return partitioner->CanSideEffectingHaveReplicatedSharding();
      }
    }
    return hlo->opcode() == HloOpcode::kInfeed ||
           hlo->opcode() == HloOpcode::kOutfeed ||
           hlo->opcode() == HloOpcode::kRngGetAndUpdateState;
  }

  // Preprocesses the graph to simplify some communication patterns. E.g., merge
  // pad->slice into a single pad with potentially negative padding to avoid
  // multiple halo exchanges.
  absl::Status PreprocessHlos(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Preprocesses the graph to ensure computations called in control-flow
  // contexts (call, call-like custom-call, while, conditional) are specialized
  // by caller opcode, argument shardings, and result sharding, with callee
  // parameter shardings matching caller arguments.
  absl::StatusOr<bool> PreprocessCallSites(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  void set_execution_threads(
      const absl::flat_hash_set<absl::string_view>& execution_threads) {
    execution_threads_ = execution_threads;
  }

  const int64_t num_partitions_;
  const int64_t num_replicas_;

  SpmdPartitionerOptions options_;
  SPMDCollectiveOpsCreator collective_ops_creator_;
  absl::flat_hash_set<absl::string_view> execution_threads_;
  bool enable_rgv3_ = true;
};

// Class describes partition state of the data represented by an HLO created
// during SPMD partitioning pass.
//
// Data on some devices may include padding region, if the base (full) shape
// could not be evenly partitioned.
class PartitionedHlo {
 public:
  // Return value for ReshardAsWindowedInput which describes the resharded HLO,
  // the window for the user on the shard, and if necessary, the dynamic slice
  // offsets to be applied to the output of the op being sharded.
  struct WindowedInputShardReturnValue {
    HloInstruction* sharded_input;
    Window shard_window;
    std::optional<std::vector<HloInstruction*>> dynamic_slice_index_on_output;
  };
  // A cache for resharding each partitioned HLO.
  struct ReshardCache {
    struct WindowReshardCacheEntry {
      HloSharding sharding;
      Window window;
      const HloInstruction* pad_value;
      bool mask_invalid_region;
      bool force_mask_in_compact;
      absl::flat_hash_map<std::string, std::string> frontend_attributes;
      WindowedInputShardReturnValue result;
    };
    struct PreSliceKey {
      std::vector<int64_t> starts;
      std::vector<int64_t> limits;
      std::vector<int64_t> strides;

      bool operator==(const PreSliceKey& other) const = default;

      template <typename H>
      friend H AbslHashValue(H h, const PreSliceKey& key) {
        return H::combine(std::move(h), key.starts, key.limits, key.strides);
      }
    };
    struct PerHloCache {
      absl::flat_hash_map<HloSharding, PartitionedHlo> reshard_cache;
      std::vector<WindowReshardCacheEntry> window_reshard_cache;
      absl::flat_hash_map<PreSliceKey, HloInstruction*> pre_slice_cache;
    };
    // Use absl::node_hash_map for pointer stability.
    absl::node_hash_map<HloInstruction*, PerHloCache> per_hlo_cache;
    // Caches for nested partitioning of grouped sharding. Each string key
    // represents a unique way of grouping devices.
    absl::flat_hash_map<std::string, std::unique_ptr<ReshardCache>>
        groupd_caches;
    // Cached in-group partition IDs emitted in a given SpmdBuilder for a given
    // outer partition_id instruction.
    absl::flat_hash_map<std::pair<const SpmdBuilder*, const HloInstruction*>,
                        HloInstruction*>
        in_group_partition_id_cache;
  };
  struct PartitioningState {
    PartitioningState();
    ~PartitioningState();
    PartitioningState(const PartitioningState&);
    PartitioningState(PartitioningState&&) noexcept;
    PartitioningState& operator=(const PartitioningState&);
    PartitioningState& operator=(PartitioningState&&) noexcept;

    SpmdBuilder* b;
    HloModule* module;
    int64_t num_replicas;
    HloInstruction* partition_id;
    SPMDCollectiveOpsCreator collective_ops_creator;
    int64_t* next_channel_id;
    ReshardCache* reshard_cache;
    SpmdPartitioner* partitioner;
  };
  PartitionedHlo(HloInstruction* hlo, Shape base_shape,
                 PartitioningState state);
  ~PartitionedHlo();
  PartitionedHlo(PartitionedHlo&& other) noexcept;
  PartitionedHlo(const PartitionedHlo& other);
  PartitionedHlo& operator=(PartitionedHlo&& other) noexcept;
  PartitionedHlo& operator=(const PartitionedHlo& other);

  PartitionedHlo CloneWithNewHlo(HloInstruction* hlo) const;

  // Reshards the current SPMD instruction to a new sharding with optional
  // specified pad value used during resharding. Could only modify the reshard
  // cache.
  PartitionedHlo Reshard(const HloSharding& target,
                         std::optional<Literal> pad_value = std::nullopt) const;

  // Pads the garbage area of the output with the provided value. Normally,
  // unevenly partitioned dimensions are padded on the right, but this function
  // allows specifying left-padded dimensions, which can be used during the
  // handling of kReverse, etc.
  PartitionedHlo PadWithValue(
      HloInstruction* pad_value,
      absl::Span<const int64_t> left_padded_dims = {},
      absl::Span<const int64_t> skipped_dims = {}) const;

  // Same as PadWithValue but does not create a new PartitionedHlo.
  HloInstruction* PadWithValueHlo(
      HloInstruction* pad_value,
      absl::Span<const int64_t> left_padded_dims = {},
      absl::Span<const int64_t> skipped_dims = {}) const;

  // Same as PadWithValue with zero as the pad value.
  PartitionedHlo PadWithZero(absl::Span<const int64_t> left_padded_dims = {},
                             absl::Span<const int64_t> skipped_dims = {}) const;

  // PadWithZero consider all dimensions except the skipped dimensions.
  // PadWithZeroOnSpecifiedDims considers only the specified dimensions.
  PartitionedHlo PadWithZeroOnSpecifiedDims(
      absl::Span<const int64_t> dims,
      absl::Span<const int64_t> left_padded_dims = {}) const;

  // Returns the SPMD instruction.
  HloInstruction* hlo() const { return hlo_; }

  // Returns the sharding of the SPMD instruction.
  const HloSharding& sharding() const { return hlo_->sharding(); }

  // Converts the sharding to V2 if it is a NamedSharding leaf.
  void set_sharding_may_convert_to_v2() const {
    if (hlo_->has_sharding() && hlo_->sharding().UseNamedShardingLeaf()) {
      hlo_->set_sharding(HloSharding::V3ToV2Sharding(hlo_->sharding()));
    }
  }

  void set_sharding(const HloSharding& sharding) {
    hlo_->set_sharding(sharding);
  }

  // Returns the rank of the SPMD instruction.
  const int64_t num_dimensions() const {
    return base_shape_.dimensions().size();
  }

  int64_t NewChannel() const { return (*state_.next_channel_id)++; }

  bool enable_rgv3() const { return state_.partitioner->enable_rgv3(); }

  // Reshards the HLO to a usable partitioned input for a windowed user. Could
  // only modify the reshard cache.
  std::optional<WindowedInputShardReturnValue> ReshardAsWindowedInput(
      const Window& window, const HloSharding& raw_target,
      HloInstruction* pad_value, bool mask_invalid_region = true,
      bool force_mask_in_compact = false);

  void AddReshardCache(const HloSharding& sharding, const PartitionedHlo& phlo);

  // Helper function to replicate the data on all devices. Could only modify
  // the reshard cache.
  PartitionedHlo Replicate() const;

  // Helper function to replicate the data for partitions along the given dims.
  HloInstruction* ReplicatePartial(absl::Span<const int64_t> dims) const;

  const Shape& base_shape() const { return base_shape_; }
  void set_base_shape(const Shape& base_shape) { base_shape_ = base_shape; }

  const PartitioningState& state() const { return state_; }
  void set_state(PartitioningState state) { state_ = std::move(state); }

 private:
  // Same as Reshard except that it does not explicitly modify the reshard
  // cache, although it would indirectly modify by calling Replicate().
  PartitionedHlo ReshardNoCache(const HloSharding& target,
                                std::optional<Literal> pad_value = std::nullopt,
                                bool allow_full_replication = true) const;

  // Helper function to broadcast data from a single device to all devices.
  PartitionedHlo Broadcast() const;

  // Try to perform complicated reshard handling by splitting a big reshard into
  // multiple reshards using that can be handled directly.
  std::optional<PartitionedHlo> TryComplexReshardHandling(
      const HloSharding& target,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Helper function to reshard the tensor using AllToAll (instead of the
  // default of Replicate followed by Slice).
  PartitionedHlo ReshardWithAllToAll(
      const HloSharding& target,
      absl::Span<const std::pair<int64_t, int64_t>> source_target_dims,
      bool try_multiple_source_target_dims = true,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Called by ReshardWithAllToAll if try_multiple_source_target_dims is true.
  // Try to handle multiple source and target dims in a single AllToAll.
  PartitionedHlo TryMultipleSourceTargetDims(
      const HloSharding& target,
      absl::Span<const std::pair<int64_t, int64_t>> source_target_dims,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Helper function to reshard the tensor using CollectivePermute.
  PartitionedHlo ReshardWithCollectivePermute(const HloSharding& target) const;

  // Helper function to reshard to partial replicate using AllGather.
  std::optional<PartitionedHlo> ReshardToPartialReplicateWithAllGather(
      const HloSharding& target,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Helper function to reshard from partial replicate using DynamicSlice.
  std::optional<PartitionedHlo> ReshardFromPartialReplicateWithDynamicSlice(
      const HloSharding& target,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Helper function to reshard from partial replicate using AllToAll.
  std::optional<PartitionedHlo> ReshardPartialReplicateWithAllToAll(
      const HloSharding& target,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // Helper function to reshard when manual subgroup status differs between
  // source and target.
  std::optional<PartitionedHlo> TryReshardWithManualSubgroup(
      const HloSharding& target,
      const std::optional<Literal>& pad_value = std::nullopt) const;

  // SPMD instruction.
  HloInstruction* hlo_;

  // The original shape of the data before SPMD transformation is applied.
  Shape base_shape_;

  PartitioningState state_;
};

// Combines two identically sharded PartitionedHlo instructions describing the
// operand and scale tensors in OCP microscaling (MX) formats used in
// block-scaled dots. See
// https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf.
class PartitionedHloMX {
 public:
  class ShapesMX {
   public:
    ShapesMX(const Shape& operand_shape, const Shape& scale_shape)
        : shapes_(operand_shape, scale_shape) {};

    absl::Span<const int64_t> dimensions() const {
      return shapes_.first.dimensions();
    }

    operator Shape() const { return shapes_.first; }

    operator std::pair<Shape, Shape>() const { return shapes_; }

   private:
    std::pair<Shape, Shape> shapes_;
  };

  PartitionedHloMX(const PartitionedHlo& operand, const PartitionedHlo& scale)
      : operand_(operand.hlo(), operand.base_shape(), operand.state()),
        scale_(scale.hlo(), scale.base_shape(), scale.state()) {
    CHECK_EQ(operand.sharding(), scale.sharding())
        << "Operand and scale must be identically sharded.";
  };

  PartitionedHlo operand() const { return operand_; }

  PartitionedHlo scale() const { return scale_; }

  const HloSharding& sharding() const { return operand_.sharding(); }

  void set_sharding_may_convert_to_v2() const {
    operand_.set_sharding_may_convert_to_v2();
    scale_.set_sharding_may_convert_to_v2();
  }

  void set_sharding(const HloSharding& sharding) {
    operand_.set_sharding(sharding);
    scale_.set_sharding(sharding);
  }

  const ShapesMX base_shape() const {
    return ShapesMX(operand_.base_shape(), scale_.base_shape());
  }

  const PartitionedHlo::PartitioningState& state() const {
    return operand_.state();
  }

  // Returns the operand instruction.
  HloInstruction* hlo() const { return operand_.hlo(); }

  PartitionedHloMX Replicate() const {
    return PartitionedHloMX(operand_.Replicate(), scale_.Replicate());
  }

  PartitionedHloMX Reshard(const HloSharding& target) const {
    return PartitionedHloMX(operand_.Reshard(target), scale_.Reshard(target));
  }

  PartitionedHloMX PadWithZero(
      absl::Span<const int64_t> left_padded_dims = {},
      absl::Span<const int64_t> skipped_dims = {}) const {
    return PartitionedHloMX(
        operand_.PadWithZero(left_padded_dims, skipped_dims),
        scale_.PadWithZero(left_padded_dims, skipped_dims));
  }

  PartitionedHloMX PadWithZeroOnSpecifiedDims(
      absl::Span<const int64_t> dims,
      absl::Span<const int64_t> left_padded_dims = {}) const {
    return PartitionedHloMX(
        operand_.PadWithZeroOnSpecifiedDims(dims, left_padded_dims),
        scale_.PadWithZeroOnSpecifiedDims(dims, left_padded_dims));
  }

 private:
  PartitionedHlo operand_;
  PartitionedHlo scale_;
};

class SpmdPartitioningVisitor : public DfsHloVisitorWithDefault {
 public:
  SpmdPartitioningVisitor(
      HloComputation* computation, int64_t num_partitions, int64_t num_replicas,
      const SPMDCollectiveOpsCreator& collective_ops_creator,
      int64_t* next_channel_id, SpmdLogger* logger,
      SpmdPartitionerOptions options, SpmdPartitioner* partitioner,
      const CallGraph& call_graph);

  SpmdPartitioningVisitor(const SpmdPartitioningVisitor& src);

  absl::Status DefaultAction(HloInstruction* hlo) override;

  // go/keep-sorted start
  absl::Status HandleAllReduce(HloInstruction* hlo) override;
  absl::Status HandleBitcastConvert(HloInstruction* hlo) override;
  absl::Status HandleBroadcast(HloInstruction* hlo) override;
  absl::Status HandleCall(HloInstruction* hlo) override;
  absl::Status HandleCholesky(HloInstruction* hlo) override;
  absl::Status HandleCollectivePermute(HloInstruction* hlo) override;
  absl::Status HandleConcatenate(HloInstruction* hlo) override;
  absl::Status HandleConditional(HloInstruction* hlo) override;
  absl::Status HandleConstant(HloInstruction* hlo) override;
  absl::Status HandleConvolution(HloInstruction* hlo) override;
  absl::Status HandleCustomCall(HloInstruction* hlo) override;
  absl::Status HandleDot(HloInstruction* hlo) override;
  absl::Status HandleDynamicSlice(HloInstruction* hlo) override;
  absl::Status HandleDynamicUpdateSlice(HloInstruction* hlo) override;
  absl::Status HandleFft(HloInstruction* hlo) override;
  absl::Status HandleGather(HloInstruction* hlo) override;
  absl::Status HandleGetTupleElement(HloInstruction* hlo) override;
  absl::Status HandleInfeed(HloInstruction* hlo) override;
  absl::Status HandleIota(HloInstruction* hlo) override;
  absl::Status HandleOptimizationBarrier(HloInstruction* hlo) override;
  absl::Status HandleOutfeed(HloInstruction* hlo) override;
  absl::Status HandlePad(HloInstruction* hlo) override;
  absl::Status HandleParameter(HloInstruction* hlo) override;
  absl::Status HandlePartitionId(HloInstruction* hlo) override;
  absl::Status HandleRaggedDot(HloInstruction* hlo) override;
  absl::Status HandleReduce(HloInstruction* hlo) override;
  absl::Status HandleReduceWindow(HloInstruction* hlo) override;
  absl::Status HandleReshape(HloInstruction* hlo) override;
  absl::Status HandleReverse(HloInstruction* hlo) override;
  absl::Status HandleRng(HloInstruction* hlo) override;
  absl::Status HandleRngGetAndUpdateState(HloInstruction* hlo) override;
  absl::Status HandleScan(HloInstruction* hlo) override;
  absl::Status HandleScatter(HloInstruction* hlo) override;
  absl::Status HandleSelectAndScatter(HloInstruction* hlo) override;
  absl::Status HandleShuffle(HloInstruction* hlo) override;
  absl::Status HandleSlice(HloInstruction* hlo) override;
  absl::Status HandleSort(HloInstruction* hlo) override;
  absl::Status HandleTranspose(HloInstruction* hlo) override;
  absl::Status HandleTriangularSolve(HloInstruction* hlo) override;
  absl::Status HandleTuple(HloInstruction* hlo) override;
  absl::Status HandleWhile(HloInstruction* hlo) override;
  // go/keep-sorted end

  // Implementation of dot partitioning given DotGeneralDimsMapping.
  template <typename CreateShardedFunctor>
  absl::Status HandleDotHelper(
      HloInstruction* hlo,
      const dot_as_convolution_util::DotConvolutionDimsInfo& dims_mapping,
      CreateShardedFunctor& create_sharded_dot);

  // Common handle for elementwise HLOs.
  absl::Status HandleElementwise(HloInstruction* hlo);

  // All dimensions in the hlo are element-wise except that we replicate
  // `dims_to_replicate`.
  absl::Status HandleElementwiseWithDimsToReplicate(
      HloInstruction* hlo, absl::Span<const int64_t> dims_to_replicate);

  // Common handle for HLOs that runs on a single device.
  absl::Status HandleSingleDevice(const HloInstruction* hlo);

  virtual std::unique_ptr<SpmdPartitioningVisitor> Clone() const;

  // Returns the PartitionedHlo that corresponds to the original hlo.
  PartitionedHlo& GetPartitionedHlo(const HloInstruction* hlo) {
    CHECK(partitioned_instructions_.contains(hlo));
    return partitioned_instructions_.find(hlo)->second;
  }

  // Sets the PartitionedHlo for the original hlo.
  void SetPartitionedHlo(const HloInstruction* hlo,
                         PartitionedHlo&& partitioned_hlo);

  // Convenient wrapper that creates PartitionedHlo from `new_hlo`.
  void SetPartitionedHlo(const HloInstruction* hlo, HloInstruction* new_hlo);

  // Convenient wrapper that creates PartitionedHlo from the result of the func
  // and maps it to the given original hlo.
  void SetPartitionedHlo(const HloInstruction* hlo,
                         absl::FunctionRef<HloInstruction*()> func) {
    return SetPartitionedHlo(hlo, func());
  }

  int64_t NewChannel() { return (*next_channel_id_)++; }

  PartitionedHlo::PartitioningState MakePartitioningState();

  SpmdBuilder* builder() { return &b_; }

  // Partitions a wrap of `left_amount` + `right_amount` elements along `dim`
  // (see HandleCustomCallSPMDInternal_Wrap) of an array of `pre_wrap_shape`
  // laid out by `element_sharding`. `local_input` is the shard of that array
  // (or of `pre_wrap_shape` padded along `dim` to `padded_input_size` when set)
  // and the shard of the wrapped array (or of the wrapped array padded along
  // `dim` to `padded_output_size` when set) is returned.
  absl::StatusOr<HloInstruction*> EmitWrapOnLocalShard(
      HloInstruction* local_input, const Shape& pre_wrap_shape,
      const HloSharding& element_sharding, int64_t dim, int64_t left_amount,
      int64_t right_amount,
      std::optional<int64_t> padded_input_size = std::nullopt,
      std::optional<int64_t> padded_output_size = std::nullopt);

  virtual absl::StatusOr<bool> DoPartition(HloComputation* computation,
                                           const HloSharding& root_sharding);

  virtual double GetComputationTimeInMilliSec(HloInstruction* hlo) {
    return 0.0;
  }

  virtual double GetCommunicationTimeInMilliSec(
      int64_t bytes, const CollectiveDeviceListBase& collective_device_list) {
    return 0.0;
  }

  virtual int GetCommunicationMultiplier(
      const CollectiveDeviceListBase& collective_device_list) {
    return 1;
  }

  std::unique_ptr<CollectiveDeviceListBase> CreateReplicaGroups(
      std::vector<std::vector<int64_t>>& groups);

  std::unique_ptr<CollectiveDeviceListBase> CreateReplicaGroups(
      const hlo_sharding_util::DeviceGroupTileAssignment& groups);

  const CallGraph& call_graph() { return call_graph_; }
  int64_t num_partitions() const { return num_partitions_; }
  int64_t num_replicas() const { return num_replicas_; }
  SpmdLogger* logger() { return logger_; }
  const SpmdLogger* logger() const { return logger_; }
  const SpmdPartitionerOptions& options() const { return options_; }
  SpmdPartitioner* partitioner() { return partitioner_; }
  const SpmdPartitioner* partitioner() const { return partitioner_; }
  SPMDCollectiveOpsCreator& collective_ops_creator() {
    return collective_ops_creator_;
  }
  const SPMDCollectiveOpsCreator& collective_ops_creator() const {
    return collective_ops_creator_;
  }
  HloModule* module() { return module_; }
  const HloModule* module() const { return module_; }
  void set_module(HloModule* module) { module_ = module; }

  // Information about a loop created for windowed dot-general. Used when
  // DoCodeMotionForWindowedDotGeneralLoops() executes after the visitor
  // finishes traversing the graph.
  struct WindowedDotGeneralLoop {
    HloInstruction* while_loop;
    int64_t windowed_operand;
    bool windowed_in_contracting_dims;
    bool windowed_in_batch_dims;
    bool operands_sharded_at_contracting_dims;
    int64_t num_partitions;
    std::shared_ptr<CollectiveDeviceListBase> loop_replica_groups;
  };

 protected:
  absl::Status Preprocess(HloInstruction* hlo) override;
  absl::Status Postprocess(HloInstruction* hlo) override;

  // Partitions an associative scan whose sharding tiles the scan dimension
  // with a distributed parallel prefix: shard-local scans, an all-gather of
  // the carry-sized shard totals, and a local combine of each shard's
  // exclusive prefix. Returns false (without partitioning) when the scan
  // does not fit this scheme; the caller then falls back to moving the
  // sharding off the scan dimension.
  absl::StatusOr<bool> TryPartitionScanAlongScanDimension(
      HloInstruction* hlo, const HloSharding& output_sharding);

  // Performs code motion for windowed dot-general loops in
  // windowed_dot_general_loops_. Invoked after the visitor finishes traversing
  // the graph.
  absl::Status DoCodeMotionForWindowedDotGeneralLoops();

  bool changed_;
  HloModule* module_;
  int64_t num_partitions_;
  int64_t num_replicas_;

  SPMDCollectiveOpsCreator collective_ops_creator_;

  // Tracks the next channel id to use for cross-partition all-reduce.
  int64_t* next_channel_id_;
  SpmdBuilder b_;

  std::vector<WindowedDotGeneralLoop> windowed_dot_general_loops_;

  HloInstruction* partition_id_;

 private:
  absl::StatusOr<bool> TryDynamicSliceWithCollectiveBroadcast(
      HloInstruction* hlo);

  // Returns the sharding that replaces the sharding of `inst` while an
  // instruction with `opcode` is partitioned. The manual leaves of the
  // sharding become single device leaves. Returns nullptr when the sharding is
  // kept as it is.
  std::shared_ptr<const HloSharding> ManualToOneDeviceSharding(
      HloOpcode opcode, const HloInstruction* inst);

  PartitionedHlo::ReshardCache reshard_cache_;

  // Mapping from the instruction in the original computation to the new SPMD
  // partitioned instruction.
  ConstHloInstructionMap<PartitionedHlo> partitioned_instructions_;

  // The one device replacements of tuple shardings, keyed by the original
  // sharding object. A null value records that the tuple has no manual leaf.
  // Postprocess puts the original object back after every visit, so a tuple
  // that feeds many manual users is converted only once. The key keeps the
  // original object alive, so its address cannot be reused by another
  // sharding.
  absl::flat_hash_map<std::shared_ptr<const HloSharding>,
                      std::shared_ptr<const HloSharding>>
      manual_to_one_device_shardings_;

  HloInstruction* visiting_hlo_;
  SpmdLogger* logger_;
  const SpmdPartitionerOptions options_;
  SpmdPartitioner* partitioner_;
  std::vector<std::shared_ptr<const HloSharding>>
      visiting_hlo_operand_shardings_;
  std::shared_ptr<const HloSharding> visiting_hlo_sharding_;
  std::optional<int64_t> visiting_num_partitions_;
  std::optional<SPMDCollectiveOpsCreator> visiting_collective_ops_creator_;
  std::optional<HloInstruction*> visiting_partition_id_;
  std::vector<PartitionedHlo::PartitioningState> visiting_state_;
  std::optional<hlo_sharding_util::DeviceGroupTileAssignment> device_groups_;
  const CallGraph& call_graph_;

  // Dispatches DUS handler to one of the three implementations based on
  // analysis.

  // Method 1. Replicate the slice dimensions for all involved
  // tensors.
  absl::Status HandleDUSDefault(HloInstruction* hlo,
                                const HloInstruction* input_tensor,
                                const HloInstruction* update_tensor,
                                std::vector<HloInstruction*>& new_indices,
                                std::vector<int64_t> slice_dims);
  // Method 2. Keep the sharding for input and output since the update is fully
  // contained in a single partition.
  absl::Status HandleDUSSinglePartitionUpdate(
      HloInstruction* hlo, const HloInstruction* input_tensor,
      const HloInstruction* update_tensor,
      std::vector<HloInstruction*>& new_indices,
      std::vector<int64_t> slice_dims,
      std::vector<int64_t> partitioned_slice_dims);
  // Method 3: All partitioned slice dimensions have compile-time constant
  // indices.
  // Partitions a concatenate along a partitioned dimension without
  // replicating that dimension: the largest operand is padded into its place
  // in the result, and each remaining operand is written in at its constant
  // offset the way a dynamic-update-slice with constant indices is, so data
  // only moves between neighbouring shards. Returns false, having done
  // nothing, when the concatenate does not fit the shapes this handles. Only
  // used with xla_enable_enzyme_comms_opt.
  absl::StatusOr<bool> TryHandleConcatenateWithConstantOffsets(
      HloInstruction* hlo);

  absl::Status HandleDUSAllPartitionedSliceDimsHaveConstantIndices(
      HloInstruction* hlo, const HloInstruction* input_tensor,
      const HloInstruction* update_tensor);

  // Writes `piece_update_tensor` into `current_input` at `piece_dus_starts`.
  // `current_input` is the partitioned `hlo->shape()`, or, if `region_shape`
  // is given, a region of it with that (unpartitioned) shape, which the
  // starts are then relative to. If `pending_unaries` is non-empty, each
  // elementwise unary op in it (stored outermost first and applied innermost
  // first) is applied to the update before writing it into `current_input`.
  absl::StatusOr<HloInstruction*> ProcessUpdatePiece(
      HloInstruction* hlo, const HloInstruction* input_tensor,
      const HloInstruction* piece_update_tensor,
      std::vector<int64_t> piece_dus_starts, HloInstruction* current_input,
      const Shape* region_shape = nullptr,
      absl::Span<const HloInstruction* const> pending_unaries = {});

  // Builds `piece_update_tensor`, written at `piece_dus_starts` into a target
  // of `target_shape` partitioned like `hlo`, on the shards that it is written
  // to. This applies to an update that is narrow: along at least one
  // partitioned dimension it lies within one shard of the target. Only what
  // the update reads from other shards is then moved, with collective-permutes.
  // Returns the update (with `pending_unaries` applied; stored outermost first
  // and applied innermost first) padded to the shard shape of the target, or
  // nullptr if the update is not narrow or is not computed from ops that this
  // handles.
  absl::StatusOr<HloInstruction*> TryLocalizeNarrowBoundaryUpdate(
      const HloInstruction* hlo, const HloInstruction* piece_update_tensor,
      const std::vector<int64_t>& piece_dus_starts, const Shape& target_shape,
      HloInstruction* zero_elem_op,
      absl::Span<const HloInstruction* const> pending_unaries = {});

  absl::StatusOr<HloInstruction*> ProcessUpdatePieceExtractOperand(
      HloInstruction* hlo, const HloInstruction* input_tensor,
      const HloInstruction* piece_update_tensor,
      std::vector<int64_t> piece_dus_starts, HloInstruction* current_input,
      HloInstruction* zeroElemOp,
      absl::Span<const HloInstruction* const> pending_unaries = {});

  // For an update that is a chain of single-use elementwise ops over slices
  // (and scalar broadcasts), builds the chain at the shard shape of the
  // target directly from the slices' operands, as
  // ProcessUpdatePieceExtractOperand does for a single slice: a slice at the
  // update's own window then costs no communication at all, and the rows
  // outside the window are computed and masked away. Returns nullptr when a
  // leaf cannot be expanded; `any_comm_free` reports whether some slice was
  // expanded without communication.
  absl::StatusOr<HloInstruction*> ExpandElementwiseUpdate(
      HloInstruction* hlo, const HloInstruction* input_tensor,
      const HloInstruction* update,
      const std::vector<int64_t>& piece_dus_starts,
      HloInstruction* current_input, HloInstruction* zeroElemOp,
      const absl::flat_hash_set<const HloInstruction*>& chain,
      absl::flat_hash_map<const HloInstruction*, HloInstruction*>& memo,
      bool* any_comm_free);

  // Whether expanding `slice` to the target of `hlo` at `piece_dus_starts`
  // moves no data between shards (it is aligned with the window on every
  // partitioned dimension).
  bool IsSliceExpansionCommunicationFree(
      const HloInstruction* hlo, const HloInstruction* leaf,
      const std::vector<int64_t>& piece_dus_starts) const;

  // Handler for operations with no conflicts.
  // go/keep-sorted start
  absl::Status HandleDotWithoutConflicts(HloInstruction* hlo);
  absl::Status HandleGatherWithoutConflicts(HloInstruction* hlo);
  absl::Status HandleScatterWithoutConflicts(HloInstruction* hlo);
  // go/keep-sorted end

  // Handlers for specific custom call targets.
  // go/keep-sorted start
  // multi_pad(x, p, dim, amt) = (pad(x, p, dim, lhs=amt, rhs=0),  ...,
  //                              pad(x, p, dim, lhs=0,   rhs=amt))
  absl::Status HandleCustomCallSPMDInternal_MultiPad(HloInstruction* hlo);
  // multi_rotate(x, dim, L, R) = (rotate_left(x, L), ..., rotate_left(x, -R))
  absl::Status HandleCustomCallSPMDInternal_MultiRotate(HloInstruction* hlo);
  // mult_slice(x[idxs...], dim, amt) = (x[idxs...], ..., x[idx+amt...])
  absl::Status HandleCustomCallSPMDInternal_MultiSlice(HloInstruction* hlo);
  absl::Status HandleCustomCallSPMDInternal_RotateRight(HloInstruction* hlo);
  // wrap(x, L, R) = (x[-L:], x, x[0:R])
  absl::Status HandleCustomCallSPMDInternal_Wrap(HloInstruction* hlo);
  absl::Status HandleCustomCallTopK(HloInstruction* hlo);
  // go/keep-sorted end

  absl::StatusOr<std::pair<HloInstruction*, HloInstruction*>>
  ConstructHaloExchangeSuperShard(const HloInstruction* input_operand,
                                  int64_t dim, int64_t left_amount,
                                  int64_t right_amount, bool handle_last_shard,
                                  int64_t max_start_index,
                                  int64_t post_halo_shard_size,
                                  HloInstruction* pad_value = nullptr,
                                  bool first_shard_uses_pad_value = false);

  // Overload for `local_input`, the shard of an array of `pre_wrap_shape` (or
  // padded along `dim` to `padded_input_size` when set) laid out by
  // `element_sharding`, which need not be a partitioned instruction.
  absl::StatusOr<std::pair<HloInstruction*, HloInstruction*>>
  ConstructHaloExchangeSuperShard(
      HloInstruction* local_input, const Shape& pre_wrap_shape,
      HloSharding element_sharding, int64_t dim, int64_t left_amount,
      int64_t right_amount, bool handle_last_shard, int64_t max_start_index,
      int64_t post_halo_shard_size, HloInstruction* pad_value = nullptr,
      bool first_shard_uses_pad_value = false,
      std::optional<int64_t> padded_input_size = std::nullopt);
};

}  // namespace spmd
}  // namespace xla
#endif  // XLA_SERVICE_SPMD_SPMD_PARTITIONER_H_
