/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/analytical_latency_estimator.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/collectives/async_collective_annotator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"
#include "xla/backends/gpu/hlo/transforms/pgle_accuracy_checker.h"
#include "xla/backends/gpu/hlo/transforms/scheduling_instruction_annotator.h"
#include "xla/backends/gpu/hlo/utils/flag_utils.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/collectives/async_collective_creator.h"
#include "xla/hlo/transforms/collectives/p2p_schedule_preparation.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"
#include "xla/hlo/transforms/hlo_scheduling/profile_guided_latency_estimator.h"
#include "xla/hlo/transforms/legalize_scheduling_annotations.h"
#include "xla/hlo/transforms/scheduler_memory_fencing.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout.h"
#include "xla/service/buffer_value.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_profiling_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"

namespace xla {
namespace gpu {

using tensorflow::profiler::ProfiledInstructionsProto;

namespace {

absl::StatusOr<bool> UsesMultipleCollectiveDomains(const HloModule& module) {
  std::optional<CollectiveCommunicationDomain> first_domain;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (!SupportsCollectiveCommunicationDomain(*instruction)) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(CollectiveCommunicationDomain domain,
                       GetCollectiveCommunicationDomain(*instruction));
      if (first_domain.has_value() && *first_domain != domain) {
        return true;
      }
      first_domain = domain;
    }
  }
  return false;
}

bool ShouldScheduleAsEarlyAsPossible(const HloInstruction& instr) {
  switch (instr.opcode()) {
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kAsyncStart:
      return !IsGPUSyncCollective(instr);
    case HloOpcode::kCustomCall:
      return static_cast<const HloCustomCallInstruction&>(instr)
                 .custom_call_schedule() ==
             CustomCallSchedule::SCHEDULE_EARLIEST;
    default:
      return false;
  }
}

bool ShouldScheduleSuccessor(const HloInstruction& sussessor,
                             const HloPredicate& is_scheduled) {
  return ShouldScheduleAsEarlyAsPossible(sussessor) &&
         absl::c_all_of(sussessor.operands(), is_scheduled) &&
         absl::c_all_of(sussessor.control_predecessors(), is_scheduled);
}

bool ShouldScheduleAsLateAsPossible(const HloInstruction& instr) {
  switch (instr.opcode()) {
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kAsyncDone:
      return ShouldScheduleAsEarlyAsPossible(*instr.operand(0));
    case HloOpcode::kCustomCall:
      return static_cast<const HloCustomCallInstruction&>(instr)
                 .custom_call_schedule() == CustomCallSchedule::SCHEDULE_LATEST;
    default:
      return false;
  }
}

bool ShouldSchedulePredecessor(const HloInstruction& predecessor,
                               const HloPredicate& is_scheduled) {
  return ShouldScheduleAsLateAsPossible(predecessor) &&
         absl::c_all_of(predecessor.users(), is_scheduled) &&
         absl::c_all_of(predecessor.control_successors(), is_scheduled);
}

// Schedules certain ops as early or late as possible. This supports a
// custom-call use case, where a logical operation is lowered into two HLOs
// (e.g., PerformX and PerformXDone). We utilize this mechanism to either hide
// host latencies between the pair of the custom-calls or more accurately
// identify the def-use relationship of the two calls (typically PerformX is
// scheduled right after all of its producers have been scheduled and
// PerformXDone is scheduled right before its first consumer.)
HloInstructionSequence PostprocessorToScheduleAsEarlyOrLateAsPossible(
    const HloInstructionSequence& input) {
  std::vector<HloInstruction*> earliest_scheduled;
  {
    absl::flat_hash_set<HloInstruction*> scheduled;
    auto is_scheduled = [&](const HloInstruction* instr) -> bool {
      return scheduled.contains(instr);
    };
    auto add_to_schedule = [&](HloInstruction* instr) {
      earliest_scheduled.push_back(instr);
      scheduled.insert(instr);
    };

    for (HloInstruction* instr : input.instructions()) {
      if (is_scheduled(instr)) continue;

      add_to_schedule(instr);

      // Schedule any successor that should be scheduled as early as possible if
      // all of its producers and control_predecessors have been scheduled.
      for (HloInstruction* user : instr->users()) {
        if (is_scheduled(user)) continue;

        if (ShouldScheduleSuccessor(*user, is_scheduled)) {
          add_to_schedule(user);
        }
      }
      for (HloInstruction* successor : instr->control_successors()) {
        if (is_scheduled(successor)) continue;

        if (ShouldScheduleSuccessor(*successor, is_scheduled)) {
          add_to_schedule(successor);
        }
      }
    }
  }

  std::deque<HloInstruction*> latest_scheduled;
  {
    absl::flat_hash_set<HloInstruction*> scheduled;
    auto is_scheduled = [&](const HloInstruction* instr) -> bool {
      return scheduled.contains(instr);
    };
    auto add_to_schedule = [&](HloInstruction* instr) {
      latest_scheduled.push_front(instr);
      scheduled.insert(instr);
    };
    for (auto it = earliest_scheduled.rbegin(); it != earliest_scheduled.rend();
         it++) {
      if (is_scheduled(*it)) continue;

      add_to_schedule(*it);

      // Schedule any predecessor that should be scheduled as late as possible
      // if all of its users and control_successors have been scheduled.
      for (HloInstruction* operand : (*it)->operands()) {
        if (is_scheduled(operand)) continue;

        if (ShouldSchedulePredecessor(*operand, is_scheduled)) {
          add_to_schedule(operand);
        }
      }
      for (HloInstruction* predecessor : (*it)->control_predecessors()) {
        if (is_scheduled(predecessor)) continue;

        if (ShouldSchedulePredecessor(*predecessor, is_scheduled)) {
          add_to_schedule(predecessor);
        }
      }
    }
  }

  HloInstructionSequence result;
  absl::c_for_each(latest_scheduled,
                   [&](HloInstruction* i) { result.push_back(i); });

  // Schedule post-processing can't introduce new instructions.
  CHECK(input.instructions().size() == result.size())
      << "schedule as early or late post-processing changed schedule size from "
      << input.instructions().size() << " to " << result.size();

  return result;
}

// Post process to move start/done for synchronous collectives next to each
// other.
HloInstructionSequence PostprocessorToScheduleSyncCollectives(
    const HloInstructionSequence& input) {
  HloInstructionSequence result;

  // Returns true if `inst` is a synchronous version of async collective start
  // operation (marked with `is_sync` attribute).
  auto is_sync_start = [](const HloInstruction* instr) {
    return hlo_query::IsAsyncCollectiveStartOp(instr,
                                               /*include_send_recv=*/true) &&
           IsGPUSyncCollective(*instr);
  };

  for (HloInstruction* instr : input.instructions()) {
    // Skip synchronous start instruction as it will be scheduled later when
    // we'll process corresponding done instruction.
    if (is_sync_start(instr)) continue;

    // Find a start instruction corresponding to done and schedule it right
    // before a done if it's a synchronous version.
    if (hlo_query::IsAsyncCollectiveDoneOp(instr, true)) {
      HloInstruction* start = instr->mutable_operand(0);
      if (is_sync_start(start)) result.push_back(start);
    }

    result.push_back(instr);
  }

  // Schedule post-processing can't introduce new instructions.
  CHECK(input.instructions().size() == result.size())
      << "sync collectives post-processing changed schedule size from "
      << input.instructions().size() << " to " << result.size();

  return result;
}

}  // namespace

// Returns the costs in `profile` that apply to the module whose fingerprint
// before scheduling is `fingerprint`, named by instruction name alone.
//
// A profile can hold the costs of several modules, so the profiler prefixes
// each instruction name with the fingerprint of its module
// (FingerprintedCostName). Such a cost applies only to the module with that
// fingerprint. A cost without a fingerprint, for example from a hand-written
// profile or from a module that the profiler could not find a fingerprint for,
// applies to any module.
ProfiledInstructionsProto FilterWithFingerprint(
    const ProfiledInstructionsProto& profile, absl::string_view fingerprint) {
  ProfiledInstructionsProto result;
  bool merge_remat_clones = false;
  for (const auto& cost : profile.costs()) {
    std::string new_cost_name = cost.name();
    if (auto split = SplitFingerprintedCostName(cost.name())) {
      if (split->fingerprint != fingerprint) {
        // The cost of an instruction of another module.
        continue;
      }
      new_cost_name = split->op_name;
    }

    // Check if we see instructions that have ".rematX" suffix. These are clones
    // of original instructions created by HLO rematerialization pass. We will
    // average the costs of the remat clones and the original instruction and
    // use that as the new cost of the original one.
    merge_remat_clones |= absl::StrContains(new_cost_name, ".remat");
    auto* new_cost = result.add_costs();
    new_cost->set_cost_us(cost.cost_us());
    new_cost->set_name(new_cost_name);
    if (cost.has_platform_specific_info()) {
      *new_cost->mutable_platform_specific_info() =
          cost.platform_specific_info();
    }
  }

  if (!merge_remat_clones) {
    return result;
  }

  auto strip_remat_suffix = [](absl::string_view name) -> absl::string_view {
    absl::string_view suffix = ".remat";
    size_t index = name.rfind(suffix);
    if (index == std::string::npos) {
      return name;
    }
    auto after_suffix = name.substr(index + suffix.size());
    // Everything after ".remat" should be a digit or empty. If yes, strip the
    // .rematN suffix.
    int64_t numeric_suffix;
    if (after_suffix.empty() ||
        absl::SimpleAtoi(after_suffix, &numeric_suffix)) {
      return name.substr(0, index);
    }
    return name;
  };

  struct Data {
    double accumulated_cost = 0.0;
    int64_t count = 0;
    // The first platform-specific info of the instruction or its clones, which
    // launch the same kernels.
    const google::protobuf::Any* platform_specific_info = nullptr;
  };
  absl::flat_hash_map<absl::string_view, Data> costs;
  for (const auto& cost : result.costs()) {
    Data& data = costs[strip_remat_suffix(cost.name())];
    data.accumulated_cost += cost.cost_us();
    data.count++;
    if (cost.has_platform_specific_info() &&
        data.platform_specific_info == nullptr) {
      data.platform_specific_info = &cost.platform_specific_info();
    }
  }

  tensorflow::profiler::ProfiledInstructionsProto merged_result;
  for (const auto& [name, data] : costs) {
    auto* new_cost = merged_result.add_costs();
    double average = data.accumulated_cost / data.count;
    new_cost->set_cost_us(average);
    new_cost->set_name(name);
    if (data.platform_specific_info != nullptr) {
      *new_cost->mutable_platform_specific_info() =
          *data.platform_specific_info;
    }
  }

  return merged_result;
}

namespace {

// Keep GpuInstructionKernelsProto linked so TextFormat can parse expanded
// `google.protobuf.Any` payloads in PGLE textprotos.
void EnsurePgleAnyDescriptorsRegistered() {
  static_cast<void>(profiler::GpuInstructionKernelsProto::descriptor());
}

std::optional<ProfiledInstructionsProto> ProfileFromConfig(
    const HloModuleConfig& config) {
  if (config.fdo_profile().empty()) {
    return std::nullopt;
  }
  ProfiledInstructionsProto profile;
  absl::string_view from_config = config.fdo_profile();
  LOG(INFO) << "Attempting to parse as a binary proto.";
  if (profile.ParseFromString(from_config)) {
    LOG(INFO) << "Using PGLE profile from fdo_profile (binary)";
    return profile;
  }
  LOG(INFO) << "Not a binary proto, attempt to parse it as a text proto.";
  profile.Clear();
  EnsurePgleAnyDescriptorsRegistered();
  if (tsl::protobuf::TextFormat::ParseFromString(
          std::string(from_config),  // NOLINT copybara XLA Linux ARM64 breaks
                                     // without this explicit conversion.
          &profile)) {
    LOG(INFO) << "Using PGLE profile from fdo_profile (text)";
    return profile;
  }
  LOG(ERROR) << "Unable to parse fdo_profile: not a valid text or binary "
                "ProfiledInstructionsProto";
  return std::nullopt;
}

std::optional<ProfiledInstructionsProto> ProfileFromPath(
    const HloModuleConfig& config, const std::string& path,
    const bool as_text) {
  tsl::Env* env = tsl::Env::Default();
  if (env->FileExists(path).ok()) {
    ProfiledInstructionsProto profile;
    if (as_text) {
      EnsurePgleAnyDescriptorsRegistered();
    }
    absl::Status s = as_text ? tsl::ReadTextProto(env, path, &profile)
                             : tsl::ReadBinaryProto(env, path, &profile);
    if (s.ok()) {
      LOG(INFO) << "Using PGLE profile from " << path;
      return profile;
    }
    LOG(ERROR) << "Tried but failed to parse PGLE proto from "
               << (as_text ? "text" : "binary") << " file '" << path
               << "'. Error message: " << s.message();
  } else {
    LOG(ERROR) << "PGLE profile file does not exist: " << path;
  }
  return std::nullopt;
}

std::optional<ProfiledInstructionsProto> ReadProfileFromSources(
    const HloModuleConfig& config, absl::string_view fingerprint) {
  if (auto profile = ProfileFromConfig(config); profile) {
    return profile;
  }

  const std::string& path =
      config.debug_options().xla_gpu_pgle_profile_file_or_directory_path();
  if (path.empty()) {
    return std::nullopt;
  }

  ProfiledInstructionsProto profile;
  tsl::Env* env = tsl::Env::Default();

  // If its a directory, use fingerprint to look for the profile for this
  // specific module.
  if (env->IsDirectory(path).ok()) {
    std::string file_name = absl::StrCat(path, "/", fingerprint);
    if (auto profile = ProfileFromPath(config, file_name + ".pbtxt", true);
        profile) {
      return profile;
    }
    if (auto profile = ProfileFromPath(config, file_name + ".pb", false);
        profile) {
      return profile;
    }
  }

  // Trie path as a file inferring the file type based on the extension.
  auto extension = tsl::io::Extension(path);
  if (extension == "pbtxt") {
    return ProfileFromPath(config, path, true);
  } else if (extension == "pb") {
    return ProfileFromPath(config, path, false);
  }
  return std::nullopt;
}

std::optional<ProfiledInstructionsProto> ReadPGLEProfile(
    const HloModuleConfig& config, absl::string_view fingerprint) {
  auto profile = ReadProfileFromSources(config, fingerprint);
  if (profile.has_value()) {
    return FilterWithFingerprint(profile.value(), fingerprint);
  }
  return std::nullopt;
}

bool HasValidPGLEProfile(const HloModule& module,
                         absl::string_view fingerprint) {
  return ReadPGLEProfile(module.config(), fingerprint).has_value();
}

// Runs P2P schedule preparation prior any scheduling.
absl::Status RunP2PSchedulePreparation(HloModule* module) {
  if (!module->config().debug_options().xla_gpu_enable_pipelined_p2p()) {
    return absl::OkStatus();
  }
  HloPassPipeline prepare_pipeline("p2p-schedule-preparation");
  prepare_pipeline.AddPass<P2PSchedulePreparation>();
  return prepare_pipeline.Run(module).status();
}

// Which estimators of the latency estimator chain produced each of the cost
// estimates that the scheduler used, for recording their provenance
// (OpMetadata.scheduler_cost_source) alongside them. Only collected when
// xla_gpu_collect_cost_model_stats is set; see SchedulerCostSourceRecorder.
struct SchedulerCostSources {
  // The deduplicated names of the estimators that contributed to an answer
  using Sources = absl::InlinedVector<absl::string_view, 1>;

  // What an estimator is asked: the latency between two instructions, or the
  // cost of an instruction.
  struct Query {
    const HloInstruction* from;
    const HloInstruction* to;  // nullptr if the query was for `from`'s cost

    bool operator==(const Query&) const = default;
    template <typename H>
    friend H AbslHashValue(H h, const Query& query) {
      return H::combine(std::move(h), query.from, query.to);
    }
  };
  // An estimator's answer to a query, and its sources.
  struct Answer {
    // The query answered. This is used to differentiate between the case when
    // an estimator simply defers the decision to another one (=> deferred-to
    // estimator is considered to be the source), and the case when an
    // estimator gathers inputs from other estimators and uses that to derive a
    // cost (=> all used estimators are considered to be sources).
    Query query;
    LatencyEstimator::TimeCost value;
    Sources sources;
  };

  absl::string_view SourceOf(Query query) const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    auto it = answers.find(query);
    return it == answers.end() ? outermost : it->second;
  }

  // The kName of the outermost estimator of the chain.
  absl::string_view outermost;
  // The number of queries being answered: the scheduler's, and those that
  // estimators delegate while answering it.
  int depth = 0;
  // The answers to delegated queries, in the order they were given. A query
  // being answered owns those after the ones there were when it began, and
  // removes them once it has its own answer.
  std::vector<Answer> delegated;
  // The sources of the answers given to the scheduler, joined by '+'.
  absl::flat_hash_map<Query, std::string> answers;
};

// Returns the sources of the answer that the estimator `source` gave to
// `query`, having delegated the queries that `delegated` answer.
SchedulerCostSources::Sources SourcesOf(
    const SchedulerCostSources::Query& query, absl::string_view source,
    absl::Span<const SchedulerCostSources::Answer> delegated) {
  if (delegated.size() == 1 && delegated.front().query == query) {
    // The outer estimator forwarded one, identical, query to an inner
    // estimator. Attribute the estimate to the inner estimator.
    return delegated.front().sources;
  }
  // The estimator produced the answer, possibly by combining others: those
  // that are zero contribute nothing.
  SchedulerCostSources::Sources sources = {source};
  for (const SchedulerCostSources::Answer& answer : delegated) {
    if (answer.value == 0) {
      continue;
    }
    for (absl::string_view answer_source : answer.sources) {
      if (!absl::c_linear_search(sources, answer_source)) {
        sources.push_back(answer_source);
      }
    }
  }
  return sources;
}

// Wraps an estimator of the chain, including the outermost one, and records
// the provenance of the answers it gives (see SourcesOf).
class SchedulerCostSourceRecorder : public LatencyEstimator {
 public:
  SchedulerCostSourceRecorder(std::unique_ptr<LatencyEstimator> estimator,
                              absl::string_view source,
                              std::shared_ptr<SchedulerCostSources> sources)
      // Estimators that delegate to this one classify async ops with it.
      : LatencyEstimator(
            [wrapped = estimator.get()](const HloInstruction& hlo) {
              return wrapped->GetCanonicalAsyncOp(hlo);
            }),
        estimator_(std::move(estimator)),
        source_(source),
        sources_(std::move(sources)) {}

  TimeCost GetLatencyBetween(const HloGraphNode& from,
                             const HloGraphNode& target) const override {
    return Record({&from.GetInstr(), &target.GetInstr()},
                  [&] { return estimator_->GetLatencyBetween(from, target); });
  }
  TimeCost NodeCost(const HloInstruction* instr) const override {
    return Record({instr, nullptr},
                  [&] { return estimator_->NodeCost(instr); });
  }
  int CyclesPerMicrosecond() const override {
    return estimator_->CyclesPerMicrosecond();
  }

 private:
  // Save the provenance of `estimate()`, the estimated cost of `query`.
  template <typename Estimate>
  TimeCost Record(SchedulerCostSources::Query query, Estimate estimate) const {
    std::vector<SchedulerCostSources::Answer>& delegated = sources_->delegated;
    const size_t first = delegated.size();
    ++sources_->depth;
    const TimeCost value = estimate();
    --sources_->depth;
    // Use the new additions to `delegated` to assign a provenance to the cost
    // estimate.
    SchedulerCostSources::Sources sources = SourcesOf(
        query, source_, absl::MakeConstSpan(delegated).subspan(first));
    delegated.resize(first);
    if (sources_->depth > 0) {
      delegated.push_back({query, value, std::move(sources)});
    } else {
      sources_->answers.insert_or_assign(query, absl::StrJoin(sources, "+"));
    }
    return value;
  }

  std::unique_ptr<LatencyEstimator> estimator_;
  absl::string_view source_;
  std::shared_ptr<SchedulerCostSources> sources_;
};

struct SelectedLatencyEstimator {
  std::unique_ptr<LatencyEstimator> estimator;
  // False when the estimator or its PGLE fallback is `GpuLatencyEstimator`.
  bool has_microsecond_cost_model = false;
};

// Returns latency estimator, key abstraction used by LHS which returns how much
// each instruction takes. If we return a PGO based estimator then we will
// additionally add fail-fast/warn checks to the pipeline which act in the
// absence of instruction in the profile. See `PGLEAccuracyChecker` for details.
// If `cost_sources` is set, record the provenance of the latency estimates.
SelectedLatencyEstimator GetLatencyEstimator(
    const HloModule& module, int pointer_size,
    const se::DeviceDescription& gpu_device_info, absl::string_view fingerprint,
    const SchedulerConfig& config, mlir::MLIRContext* mlir_context,
    std::shared_ptr<SchedulerCostSources> cost_sources) {
  const DebugOptions& options = module.config().debug_options();

  // Wraps an estimator that another one is about to delegate to.
  auto wrapped =
      [&](std::unique_ptr<LatencyEstimator> estimator,
          absl::string_view source) -> std::unique_ptr<LatencyEstimator> {
    if (cost_sources == nullptr) {
      return estimator;
    }
    return std::make_unique<SchedulerCostSourceRecorder>(std::move(estimator),
                                                         source, cost_sources);
  };
  // Notes the estimator that is returned, i.e. the outermost of the chain.
  auto outermost = [&](std::unique_ptr<LatencyEstimator> estimator,
                       absl::string_view source,
                       bool has_microsecond_cost_model = false) {
    if (cost_sources != nullptr) {
      cost_sources->outermost = source;
    }
    return SelectedLatencyEstimator{std::move(estimator),
                                    has_microsecond_cost_model};
  };
  auto approximate = [&]() {
    return wrapped(std::make_unique<GpuLatencyEstimator>(pointer_size),
                   ApproximateLatencyEstimator::kName);
  };

  std::optional<tensorflow::profiler::ProfiledInstructionsProto> profile =
      ReadPGLEProfile(module.config(), fingerprint);

  if (profile.has_value()) {
    std::unique_ptr<LatencyEstimator> base_estimator;
    bool base_is_microsecond_calibrated = false;
    if (SolLatencyEstimator::IsSupportedForModule(module, gpu_device_info)) {
      // Default op profile, device warp size.
      auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
          GpuHloCostAnalysis::Options{
              ShapeSizeBytesFunction(pointer_size),
              /*per_second_rates=*/{},
              /*min_latencies_seconds=*/{},
              /*count_multiple_input_accesses=*/true,
          },
          HloOpProfiles::Singleton().GetDefaultProfile(),
          gpu_device_info.threads_per_warp());
      if (absl::Status status =
              module.entry_computation()->Accept(cost_analysis.get());
          status.ok()) {
        auto sol = SolLatencyEstimator::Create(
            config, approximate(), gpu_device_info,
            ShapeSizeBytesFunction(pointer_size), module.entry_computation(),
            std::move(cost_analysis));
        if (sol.ok()) {
          base_estimator = wrapped(std::move(*sol), SolLatencyEstimator::kName);
          base_is_microsecond_calibrated = true;
          VLOG(1) << "PGLE fallback: using SolLatencyEstimator";
        } else {
          base_estimator = approximate();
          VLOG(1) << "PGLE fallback: using GpuLatencyEstimator (T-shirt sizes),"
                  << " SolLatencyEstimator creation failed: " << sol.status();
        }
      }
    }
    if (base_estimator == nullptr) {
      base_estimator = approximate();
      VLOG(1) << "PGLE fallback: using GpuLatencyEstimator (T-shirt sizes)";
    }
    auto aggregator = std::make_unique<GPUProfileStatisticsAggregator>();
    auto pg_latency_estimator = std::make_unique<ProfileGuidedLatencyEstimator>(
        config, std::move(base_estimator), profile.value(),
        std::move(aggregator));
    LOG(INFO) << "Found profile for module " << module.name()
              << ", using profile guided latency estimator";
    VLOG(1) << "Profile:\n" << profile->DebugString();
    return outermost(std::move(pg_latency_estimator),
                     ProfileGuidedLatencyEstimator::kName,
                     base_is_microsecond_calibrated);
  }

  if (options.xla_gpu_enable_analytical_latency_estimator()) {
    VLOG(1) << "Using analytical latency estimator";
    return outermost(
        std::make_unique<AnalyticalLatencyEstimator>(
            config, approximate(), gpu_device_info,
            ShapeSizeBytesFunction(pointer_size), module.entry_computation()),
        AnalyticalLatencyEstimator::kName,
        /*has_microsecond_cost_model=*/true);
  }

  if (SolLatencyEstimator::IsSupportedForModule(module, gpu_device_info)) {
    VLOG(1) << "Using unified latency estimator";
    // Default op profile, device warp size.
    auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
        GpuHloCostAnalysis::Options{
            ShapeSizeBytesFunction(pointer_size),
            /*per_second_rates=*/{},
            /*min_latencies_seconds=*/{},
            /*count_multiple_input_accesses=*/true,
        },
        HloOpProfiles::Singleton().GetDefaultProfile(),
        gpu_device_info.threads_per_warp());
    if (absl::Status status =
            module.entry_computation()->Accept(cost_analysis.get());
        !status.ok()) {
      VLOG(1) << "Cannot construct unified latency estimator, falling back "
                 "to T-shirt sizes. Reason: "
              << status;
      return outermost(std::make_unique<GpuLatencyEstimator>(pointer_size),
                       ApproximateLatencyEstimator::kName);
    }
    auto sol_latency_estimator = SolLatencyEstimator::Create(
        config, approximate(), gpu_device_info,
        ShapeSizeBytesFunction(pointer_size), module.entry_computation(),
        std::move(cost_analysis));
    if (sol_latency_estimator.ok()) {
      return outermost(std::move(*sol_latency_estimator),
                       SolLatencyEstimator::kName,
                       /*has_microsecond_cost_model=*/true);
    }
    VLOG(1) << "Cannot construct unified latency estimator, falling back "
               "to T-shirt sizes. Reason: "
            << sol_latency_estimator.status();
    return outermost(std::make_unique<GpuLatencyEstimator>(pointer_size),
                     ApproximateLatencyEstimator::kName);
  }
  return outermost(std::make_unique<GpuLatencyEstimator>(pointer_size),
                   ApproximateLatencyEstimator::kName);
}

// Post-processing function recording, in the metadata of every instruction
// the latency hiding scheduler just scheduled, the cost estimate it used and
// the estimator(s) that produced it.
void RecordSchedulerCostEstimates(
    DefaultSchedulerCore::SchedulingState& sched_state,
    const SchedulerCostSources& sources) {
  const HloScheduleGraph& graph = *sched_state.sched_graph;
  const double cycles_per_us =
      sched_state.latency_estimator->CyclesPerMicrosecond();
  auto record = [&](HloInstruction* instr, double cost,
                    absl::string_view source) {
    if (cost == 0 && IsNopInstruction(instr->opcode(), *instr)) {
      return;  // Nothing worth recording.
    }
    OpMetadata metadata = instr->metadata();
    metadata.set_scheduler_cost_us(static_cast<float>(cost / cycles_per_us));
    metadata.set_scheduler_cost_source(source);
    instr->set_metadata(metadata);
  };
  // A start's node cost is overwritten by the cost of its pair when the done
  // is reached.
  for (HloInstruction* instr : sched_state.new_sequence_reversed) {
    const HloGraphNode& node = graph.GetNode(instr);
    record(instr, node.GetCost(), sources.SourceOf({instr, nullptr}));
    HloInstruction* start = FindStart(instr);
    if (start == nullptr) {
      continue;
    }
    for (const HloEdge& edge : node.GetPredecessors()) {
      if (&edge.Target().GetInstr() != start) {
        continue;
      }
      // The estimators put the latency of an async or send/recv pair on the
      // edge between its start and done. For a done whose start is in another
      // computation (e.g. in the previous iteration of a while loop),
      // FindStart() returns the done's operand instead, which forms neither.
      const LatencyEstimator& estimator = *sched_state.latency_estimator;
      if (!estimator.IsAsyncPair(edge.Target(), node) &&
          !estimator.IsP2pPair(edge.Target(), node)) {
        break;
      }
      // Some estimators instead put the cost of a pair that blocks compute in
      // the cost of its start, e.g. SOL for synchronous Triton collective
      // fusions: the pair's cost is the larger of the two.
      const HloGraphNode& start_node = edge.Target();
      const bool use_start_node_cost =
          start_node.GetCost() > ApproximateLatencyEstimator::kLowCost &&
          start_node.GetCost() > edge.OriginalLatency();
      const double cost =
          use_start_node_cost ? start_node.GetCost() : edge.OriginalLatency();
      const absl::string_view source = use_start_node_cost
                                           ? sources.SourceOf({start, nullptr})
                                           : sources.SourceOf({start, instr});
      record(instr, cost, source);
      record(start, cost, source);
      if (start->opcode() == HloOpcode::kAsyncStart) {
        record(start->async_wrapped_instruction(), cost, source);
      }
      break;
    }
  }
}

// Accuracy checker is only applied to PGO based latency estimators with
// strictness level set to WARN or ERROR.
bool NeedAccuracyChecker(const DebugOptions& options,
                         const LatencyEstimator& latency_estimator) {
  if (typeid(latency_estimator) !=
      typeid(const ProfileGuidedLatencyEstimator)) {
    return false;
  }
  DebugOptions::PGLEStrictnessLevel level =
      options.xla_gpu_pgle_accuracy_checker();
  return level == DebugOptions::PGLE_STRICTNESS_LEVEL_WARN ||
         level == DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR;
}

// For now, only allow cublas gemm custom calls, mosaic_gpu_v2 custom calls,
// and triton gemm fusions to be overlapped as the compute ops in the annotated
// scheduling groups.
LegalizeSchedulingAnnotations::Config SchedulingAnnotationsConfig() {
  LegalizeSchedulingAnnotations::Config annotation_config;
  annotation_config.keep_sync_annotation = [](const HloInstruction* hlo) {
    if (hlo == nullptr) {
      return false;
    }
    if (hlo->IsCustomCall("__cublas$gemm") ||
        hlo->IsCustomCall("mosaic_gpu_v2")) {
      return true;
    }
    if (hlo->opcode() == HloOpcode::kFusion) {
      // Ragged-dot XTile fusions carry the generic Triton fusion kind, but are
      // matmuls like the Triton GEMM fusions.
      return IsGpuFusionKind(*hlo, kTritonGemmFusionKind) ||
             IsRaggedDotTritonFusion(*hlo);
    }
    return false;
  };
  return annotation_config;
}

bool IsHostShape(const Shape& shape) {
  return shape.IsArray() && shape.has_layout() &&
         shape.layout().memory_space() == Layout::kHostMemorySpace;
}

bool IsDUSWithHost(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kDynamicUpdateSlice &&
         (IsHostShape(instr->operand(0)->shape()) ||
          IsHostShape(instr->shape()));
}

// Delays MoveToHostAsyncStart as late as possible
// to achieve better overlapping with computation.
// The only pattern we are seeing is async start of a fusion with a dynamic
// update slice:
// ```
// %async_start = async_start(%fusion), async_wrapped={%fusion}
// %dynamic_update_slice = dynamic_update_slice(%param, %update, %indices)
// %wrapped_dynamic-update-slice_computation {
//   %param_0.38286 = ... parameter(0)
//   %param_1.38949 = ... parameter(1)
//   %param_2.30408 = s32[] parameter(2)
//   %param_3.25973 = s32[] parameter(3)
//   %param_4.20600 = s32[] parameter(4)
//   %param_5.16397 = s32[] parameter(5)
//   %param_6.12209 = s32[] parameter(6)
//   ROOT %dynamic-update-slice.1 = dynamic-update-slice()
// }
// ```
// To add more patterns like non-fused when observed on real workloads.
std::optional<DefaultSchedulerCore::CandidateResult>
DelayMoveToHostAsyncStartCandidateCondition(
    DefaultSchedulerCore::ScheduleCandidate& a,
    DefaultSchedulerCore::ScheduleCandidate& b) {
  auto is_send_host_dus_fn =
      [=](DefaultSchedulerCore::ScheduleCandidate& a) -> bool {
    bool is_send_host_dus = false;
    if (a.node->GetOpcode() == HloOpcode::kAsyncStart) {
      if (a.node->GetInstr().async_wrapped_instruction()->opcode() ==
          HloOpcode::kFusion) {
        auto fused_instrs = a.node->GetInstr()
                                .async_wrapped_instruction()
                                ->fused_instructions();
        for (auto instr : fused_instrs) {
          if (IsDUSWithHost(instr)) {
            is_send_host_dus = true;
            break;
          }
        }
      }
    }
    return is_send_host_dus;
  };

  if (auto value = DefaultSchedulerCore::ChooseBestCandidate(
          !is_send_host_dus_fn(a), a, !is_send_host_dus_fn(b), b,
          "kDelayMoveToHostAsyncStart")) {
    return value;
  }
  return std::nullopt;
}

// Adds necessary passes to perform latency hiding estimations for the
// `pipeline`.
absl::Status RunLatencyHidingSchedulerPasses(
    HloModule* module, int pointer_size, absl::string_view fingerprint,
    uint64_t memory_limit, const se::DeviceDescription& gpu_device_info,
    mlir::MLIRContext* mlir_context, const GpuAliasInfo* alias_info) {
  tsl::profiler::TraceMe traceme("RunLatencyHidingSchedulerPasses");
  HloPassPipeline pipeline("latency-hiding-scheduler");
  const DebugOptions& options = module->config().debug_options();
  ABSL_ASSIGN_OR_RETURN(bool uses_multiple_collective_domains,
                   UsesMultipleCollectiveDomains(*module));

  pipeline.AddPass<LegalizeSchedulingAnnotations>(
      SchedulingAnnotationsConfig());

  SchedulerConfig config = MakeGPUSchedulerConfig(
      memory_limit,
      options.xla_gpu_experimental_parallel_collective_overlap_limit(),
      options.xla_gpu_experimental_parallel_scale_up_collective_overlap_limit(),
      options.xla_gpu_experimental_parallel_async_compute_limit());
  const bool enable_selective_memcpy_overlap =
      options.xla_gpu_experimental_enable_selective_memcpy_overlap();
  if (enable_selective_memcpy_overlap) {
    config.enable_selective_resources = true;
    config.max_hops_to_closest_selective_overlap = 1;
  }

  auto shape_size_in_bytes = ShapeSizeBytesFunction(pointer_size);

  std::shared_ptr<SchedulerCostSources> cost_sources;
  if (options.xla_gpu_collect_cost_model_stats()) {
    cost_sources = std::make_shared<SchedulerCostSources>();
  }
  auto [estimator, has_microsecond_cost_model] =
      GetLatencyEstimator(*module, pointer_size, gpu_device_info, fingerprint,
                          config, mlir_context, cost_sources);

  if (NeedAccuracyChecker(options, *estimator)) {
    pipeline.AddPass<PGLEAccuracyChecker>(
        dynamic_cast<ProfileGuidedLatencyEstimator&>(*estimator));
  }
  if (cost_sources != nullptr) {
    // Wrapped only now, as the accuracy checker identifies PGLE by its type.
    estimator = std::make_unique<SchedulerCostSourceRecorder>(
        std::move(estimator), cost_sources->outermost, cost_sources);
  }
  // It's more beneficial to prioritize compute over async start when we have
  // more async ops in parallel.
  bool prioritize_compute_over_async_start =
      (config.parallel_collective_overlap_limit > 1 ||
       config.parallel_scale_up_collective_overlap_limit > 1) &&
      options.xla_gpu_experimental_collective_start_as_early_as_possible();
  auto async_tracker = std::make_unique<GpuAsyncTracker>(config);

  std::shared_ptr<const SchedulingContext> scheduling_context =
      std::make_shared<const SchedulingContext>(
          module, std::move(estimator), std::move(async_tracker), alias_info,
          shape_size_in_bytes);

  DefaultSchedulerCore::TargetSchedulingRule lightweight_fusion_rule;
  if (has_microsecond_cost_model) {
    const bool collectives_in_command_buffer = absl::c_linear_search(
        options.xla_gpu_enable_command_buffer(), DebugOptions::COLLECTIVES);
    // Without collectives in command buffers, overlapping a fusion with an
    // async collective splits surrounding command buffers and incurs extra host
    // launch and sync overhead; require 3x launch overhead so only meaningful
    // overlap pays that cost.
    const absl::Duration min_overlap_cost =
        collectives_in_command_buffer
            ? GpuPerformanceModelBase::kNcclKernelLaunchOverhead
            : 3 * GpuPerformanceModelBase::kNcclKernelLaunchOverhead;
    lightweight_fusion_rule =
        CreateGpuLightweightIndependentFusionRule(*module, min_overlap_cost);
  }

  auto gpu_early_scheduling_rule =
      [&prioritize_compute_over_async_start, &config,
       lightweight_fusion_rule = std::move(lightweight_fusion_rule)](
          DefaultSchedulerCore::ScheduleCandidate& a,
          DefaultSchedulerCore::ScheduleCandidate& b)
      -> std::optional<DefaultSchedulerCore::CandidateResult> {
    // Its priority relative to memory pressure follows
    // force_delay_over_memory_pressure, and it always precedes generic
    // async-window heuristics.
    if (auto result = GpuD2DOverlapSchedulingRule(a, b)) {
      return result;
    }
    if (lightweight_fusion_rule != nullptr) {
      if (auto result = lightweight_fusion_rule(a, b)) {
        return result;
      }
    }

    if (config.aggressive_scheduling_policies &&
        prioritize_compute_over_async_start) {
      HloGraphNode* a_node = a.node;
      HloGraphNode* b_node = b.node;
      // If either one is an asyncDone, we proceed to the subsequent rules in
      // the base LHS.
      if (a_node->DoesOccupyAnyResource() || b_node->DoesOccupyAnyResource()) {
        return std::nullopt;
      }

      bool a_has_async_resource =
          a_node->DoesReleaseAnyResource() && !a.resource_constrained;
      bool b_has_async_resource =
          b_node->DoesReleaseAnyResource() && !b.resource_constrained;

      if (!a_has_async_resource && b_has_async_resource) {
        return DefaultSchedulerCore::CandidateResult{
            a, "kDelayAsyncStartForCompute"};
      }
      if (a_has_async_resource && !b_has_async_resource) {
        return DefaultSchedulerCore::CandidateResult{
            b, "kDelayAsyncStartForCompute"};
      }
      if (a_has_async_resource && b_has_async_resource) {
        // If 2 nodes are both async nodes, we prioritize the one
        // with more depth to free up more computes to overlap
        // with the one with less depth which can be launched
        // early
        if (a_node->GetDepth() > b_node->GetDepth()) {
          return DefaultSchedulerCore::CandidateResult{
              a, "kDelayAsyncStartForDepth"};
        }
        if (b_node->GetDepth() > a_node->GetDepth()) {
          return DefaultSchedulerCore::CandidateResult{
              b, "kDelayAsyncStartForDepth"};
        }
      }
    }

    if (!config.top_down_scheduling) {
      // Only do this for bottom-up scheduling, as top-down scheduling is not
      // supported yet.
      return DelayMoveToHostAsyncStartCandidateCondition(a, b);
    }
    return std::nullopt;
  };

  DefaultSchedulerCore::OverlapLimitRule overlap_limit_rule;
  if (options.xla_gpu_experimental_enable_collective_multi_streaming() ||
      uses_multiple_collective_domains) {
    // XLA:GPU uses an all-zero static device assignment as a sentinel for
    // compilation-only code paths when an HLO requires more logical devices
    // than are available. This is distinct from an uninitialized
    // DeviceAssignment, whose entries are -1. Treat the sentinel as the
    // zero-based IOTA assignment supported by XLA:GPU.
    auto device_assignment = std::make_shared<DeviceAssignment>(
        module->config().replica_count(), module->config().num_partitions());
    device_assignment->FillIota(0);
    if (module->config().has_static_device_assignment() &&
        !module->config().static_device_assignment().IsAll(0)) {
      *device_assignment = module->config().static_device_assignment();
    }
    overlap_limit_rule =
        [device_assignment](
            const DefaultSchedulerCore::SchedulingState& sched_state,
            const HloGraphNode* node) {
          return GpuScheduleCrossesOverlapLimit(sched_state, node,
                                                *device_assignment);
        };
  }

  DefaultSchedulerCore::PostProcessingFn post_processing_fn = nullptr;
  if (cost_sources != nullptr) {
    // Runs after the pre-LHS fingerprint has been taken, so the recorded
    // metadata cannot affect the PGLE profile lookup.
    post_processing_fn =
        [cost_sources = std::move(cost_sources)](
            DefaultSchedulerCore::SchedulingState& sched_state) {
          RecordSchedulerCostEstimates(sched_state, *cost_sources);
        };
  }
  auto scheduler_core = std::make_unique<DefaultSchedulerCore>(
      scheduling_context, config,
      /*target_scheduling_rule=*/nullptr,
      /*early_target_scheduling_rule=*/gpu_early_scheduling_rule,
      std::move(post_processing_fn),
      /*scheduling_instruction_crosses_overlap_limit=*/
      std::move(overlap_limit_rule));

  const int64_t configured_fencing_threshold_bytes =
      options.xla_gpu_experimental_scheduler_memory_fencing_threshold_bytes();
  if (std::optional<int64_t> fencing_threshold_bytes =
          GetSchedulerMemoryFencingThresholdBytes(
              configured_fencing_threshold_bytes, memory_limit)) {
    pipeline.AddPass<SchedulerMemoryFencing>(
        shape_size_in_bytes, *fencing_threshold_bytes,
        options.xla_gpu_experimental_scheduler_memory_fencing_slack_windows(),
        alias_info);
  }
  pipeline.AddPass<LatencyHidingScheduler>(scheduling_context,
                                           std::move(scheduler_core));
  pipeline.AddPass<SchedulingInstructionAnnotator>();

  return pipeline.Run(module).status();
}

absl::StatusOr<HloSchedule> ScheduleGpuModuleWithMemoryScheduler(
    HloModule* module, const GpuAliasInfo* alias_info, int64_t pointer_size,
    int64_t* peak_memory_bytes) {
  BufferValue::SizeFunction size_func =
      [pointer_size](const BufferValue& buffer) -> int64_t {
    const Shape& shape = buffer.shape();
    if (shape.has_layout() &&
        shape.layout().memory_space() == Layout::kHostMemorySpace) {
      return static_cast<int64_t>(0);
    }
    return ShapeUtil::ByteSizeOf(shape, pointer_size);
  };
  return ScheduleModule(module,
                        DefaultMemoryScheduler(alias_info, std::move(size_func),
                                               PostProcessSchedule),
                        /*execution_threads=*/
                        {HloInstruction::kMainExecutionThread,
                         HloInstruction::kParallelExecutionThread},
                        peak_memory_bytes);
}

}  // end namespace

bool IsLHSEnabled(const HloModule& module, absl::string_view fingerprint,
                  const se::DeviceDescription& gpu_device_info) {
  const auto& debug_options = module.config().debug_options();
  if (debug_options.has_xla_gpu_enable_latency_hiding_scheduler()) {
    // If explicitly configured (true or false), respect the user's setting.
    return debug_options.xla_gpu_enable_latency_hiding_scheduler();
  }

  if (IsPassEnabledAtOptimizationEffort<LatencyHidingScheduler>(module)) {
    // User specified opt level, we turn on the LHS.
    return true;
  }

  if (SolLatencyEstimator::IsSupportedForModule(module, gpu_device_info)) {
    // We also enable LHS when we satisfy requirements for enabling unified
    // latency estimator.
    return true;
  }
  if (HasValidPGLEProfile(module, fingerprint)) {
    VLOG(1) << "Profile data detected but "
               "`xla_gpu_enable_latency_hiding_scheduler` unset. To use it "
               "compiler will run Latency Hiding Scheduler anyway.";
    return true;
  }
  return false;
}

absl::Status RunAsyncCollectivesConversionPasses(HloModule* module) {
  HloPassPipeline pipeline("async-collective-conversion");

  // Convert all collectives to their async form, and then annotate the ones
  // that actually need to run asynchronously with a GPU specific backend
  // config.
  AsyncCollectiveCreator::CollectiveCreatorConfig config;
  config.convert_all_gather = HloPredicateTrue;
  config.convert_all_reduce = HloPredicateTrue;
  config.convert_all_to_all = HloPredicateTrue;
  config.convert_collective_broadcast = HloPredicateTrue;
  config.convert_collective_reduce =
      module->config()
              .debug_options()
              .xla_gpu_experimental_emit_collective_reduce()
          ? HloPredicateTrue
          : HloPredicateFalse;
  config.convert_collective_permute = HloPredicateTrue;
  config.convert_ragged_all_to_all = HloPredicateTrue;
  config.convert_reduce_scatter = HloPredicateTrue;
  config.convert_collective_fusion = [](const HloInstruction* instr) {
    return IsCollectiveFusion(*instr);
  };
  config.use_generic_async_start_done = true;
  pipeline.AddPass<AsyncCollectiveCreator>(std::move(config));

  absl::flat_hash_set<DebugOptions::CollectiveOpType> disabled_async_ops;
  for (auto collective_op_type :
       module->config().debug_options().xla_gpu_disable_async_collectives()) {
    if (collective_op_type == DebugOptions::ALLCOLLECTIVES) {
      for (int64_t i = DebugOptions::ALLREDUCE;
           i < DebugOptions::ALLCOLLECTIVES; i++) {
        disabled_async_ops.insert(
            static_cast<DebugOptions::CollectiveOpType>(i));
      }
      break;
    }
    disabled_async_ops.insert(
        static_cast<DebugOptions::CollectiveOpType>(collective_op_type));
  }
  auto convert_to_async = [&disabled_async_ops](const HloInstruction* inst) {
    switch (inst->opcode()) {
      case HloOpcode::kAllReduceStart:
        return !disabled_async_ops.contains(DebugOptions::ALLREDUCE);
      case HloOpcode::kCollectivePermuteStart:
        return !disabled_async_ops.contains(DebugOptions::COLLECTIVEPERMUTE);
      case HloOpcode::kAllGatherStart:
        return !disabled_async_ops.contains(DebugOptions::ALLGATHER);
      case HloOpcode::kAsyncStart: {
        auto async_inst = Cast<HloAsyncInstruction>(inst);
        switch (async_inst->async_wrapped_opcode()) {
          case HloOpcode::kCollectiveBroadcast:
            return !disabled_async_ops.contains(
                DebugOptions::COLLECTIVEBROADCAST);
          case HloOpcode::kCollectiveReduce:
            return !disabled_async_ops.contains(DebugOptions::ALLREDUCE);
          case HloOpcode::kReduceScatter:
            return !disabled_async_ops.contains(DebugOptions::REDUCESCATTER);
          case HloOpcode::kAllToAll:
            return !disabled_async_ops.contains(DebugOptions::ALLTOALL);
          case HloOpcode::kRaggedAllToAll:
            return !disabled_async_ops.contains(DebugOptions::RAGGEDALLTOALL);
          case HloOpcode::kAllReduce:
            return !disabled_async_ops.contains(DebugOptions::ALLREDUCE);
          case HloOpcode::kAllGather:
            return !disabled_async_ops.contains(DebugOptions::ALLGATHER);
          case HloOpcode::kCollectivePermute:
            return !disabled_async_ops.contains(
                DebugOptions::COLLECTIVEPERMUTE);
          default:
            return false;
        }
      }
      default:
        return false;
    }
  };
  pipeline.AddPass<AsyncCollectiveAnnotator>(convert_to_async);

  return pipeline.Run(module).status();
}

absl::StatusOr<ScheduleMetadata> ScheduleGpuModule(
    HloModule* module, int64_t pointer_size,
    const se::DeviceDescription& gpu_device_info,
    mlir::MLIRContext* mlir_context, const GpuAliasInfo* alias_info) {
  tsl::profiler::TraceMe traceme("ScheduleGpuModule");

  // Tag the module with its 128 bit fingerprint. The fingerprint should include
  // instruction name with ids.
  std::string fingerprint =
      TagWithFingerprint(module, HloModuleFingerprintStage::kBeforeScheduling);
  uint64_t memory_limit =
      GetSchedulerMemoryLimit(*module, gpu_device_info, pointer_size);

  // Module already has a schedule, do nothing.
  if (module->has_schedule()) {
    VLOG(1) << "Module already has a schedule, do nothing.";
    return ScheduleMetadata{memory_limit};
  }

  // Run the scheduler which minimizes peak memory usage.
  // We need to run it anyway because LHS relies on it.
  // See `xla::LatencyHidingScheduler::Run`.
  ABSL_RETURN_IF_ERROR(RunP2PSchedulePreparation(module));
  int64_t peak_memory_bytes;
  ABSL_ASSIGN_OR_RETURN(HloSchedule schedule,
                   ScheduleGpuModuleWithMemoryScheduler(
                       module, alias_info, pointer_size, &peak_memory_bytes));
  ABSL_RETURN_IF_ERROR(module->set_schedule(std::move(schedule)));

  bool enable_latency_hiding_scheduler =
      IsLHSEnabled(*module, fingerprint, gpu_device_info);

  // Run Latency Hiding Scheduler (LHS). It maximizes the compute-communication
  // overlap, potentially at the cost of memory usage.
  if (enable_latency_hiding_scheduler) {
    ABSL_RETURN_IF_ERROR(RunLatencyHidingSchedulerPasses(
        module, pointer_size, fingerprint, memory_limit, gpu_device_info,
        mlir_context, alias_info));
  }

  return ScheduleMetadata{memory_limit, peak_memory_bytes};
}

HloInstructionSequence PostProcessSchedule(
    const HloInstructionSequence& input) {
  HloInstructionSequence result = PostprocessorToScheduleSyncCollectives(input);
  return PostprocessorToScheduleAsEarlyOrLateAsPossible(result);
}

uint64_t GetSchedulerMemoryLimit(const HloModule& module,
                                 const se::DeviceDescription& gpu_device_info,
                                 int pointer_size) {
  // There is a "base" value which is either specified in HloModuleConfig
  // (this value should take into account the fact that we need to leave some
  // memory free for allocations that happen outside of XLA's allocator) or
  // obtained from GPU device info (we scale down this value to leave some
  // space for these outside XLA's allocator allocation).
  //
  // From that base value, subtract any input and output sizes (assuming they
  // are live throughout the execution) and then apply a slop factor.
  const uint64_t base_limit =
      module.config().device_memory_size() != 0
          ? module.config().device_memory_size()
          : gpu_device_info.device_memory_size() * 80 / 100;

  // Create size function that only counts device memory
  auto get_device_shape_size =
      gpu::ShapeSizeBytesFunction(pointer_size,
                                  /*memory_space=*/Layout::kDefaultMemorySpace);

  // Find the total size of inputs and outputs.
  uint64_t total_io_size = 0;
  for (HloInstruction* param :
       module.entry_computation()->parameter_instructions()) {
    ShapeUtil::ForEachSubshape(
        param->shape(),
        [&](const Shape& subshape, const ShapeIndex& /*index*/) {
          total_io_size += get_device_shape_size(subshape);
        });
  }
  ShapeUtil::ForEachSubshape(
      module.result_shape(),
      [&](const Shape& subshape, const ShapeIndex& /*index*/) {
        total_io_size += get_device_shape_size(subshape);
      });

  // If any inputs and outputs are aliased, do not double count them.
  module.input_output_alias_config().ForEachAlias(
      [&](const ShapeIndex& output_index,
          const HloInputOutputAliasConfig::Alias&) {
        const Shape& subshape =
            ShapeUtil::GetSubshape(module.result_shape(), output_index);
        total_io_size -= get_device_shape_size(subshape);
      });

  if (total_io_size > base_limit) {
    LOG(ERROR) << "The byte size of input/output arguments (" << total_io_size
               << ") exceeds the base limit (" << base_limit
               << "). This indicates an error in the calculation!";
    return 0;
  }

  return (base_limit - total_io_size) *
         module.config().debug_options().xla_gpu_memory_limit_slop_factor() /
         100;
}

SchedulerConfig MakeGPUSchedulerConfig(uint64_t memory_limit,
                                       int64_t overlap_limit,
                                       int64_t scale_up_overlap_limit,
                                       int64_t async_compute_limit) {
  SchedulerConfig config;
  config.all_reduce_overlap_limit = 1;
  config.collective_broadcast_overlap_limit = 1;
  config.collective_permute_overlap_limit = 1;
  config.use_real_cost_model = false;
  config.aggressive_scheduling_policies = true;
  config.schedule_send_recvs = true;
  config.memory_limit = memory_limit;
  config.parallel_collective_overlap_limit = overlap_limit;
  config.parallel_scale_up_collective_overlap_limit =
      scale_up_overlap_limit == 0 ? std::numeric_limits<int64_t>::max()
                                  : scale_up_overlap_limit;
  config.parallel_async_compute_limit = async_compute_limit;

  CHECK(config.collective_broadcast_overlap_limit <=
        config.parallel_collective_overlap_limit);
  CHECK(config.all_to_all_overlap_limit <=
        config.parallel_collective_overlap_limit);
  CHECK(config.all_gather_overlap_limit <=
        config.parallel_collective_overlap_limit);
  CHECK(config.all_reduce_overlap_limit <=
        config.parallel_collective_overlap_limit);
  CHECK(config.reduce_scatter_overlap_limit <=
        config.parallel_collective_overlap_limit);

  return config;
}

std::optional<int64_t> GetSchedulerMemoryFencingThresholdBytes(
    int64_t configured_threshold_bytes, uint64_t memory_limit) {
  if (configured_threshold_bytes < 0) {
    return std::nullopt;
  }

  const uint64_t threshold_bytes =
      configured_threshold_bytes == 0
          ? memory_limit / 100
          : static_cast<uint64_t>(configured_threshold_bytes);
  return static_cast<int64_t>(std::min(threshold_bytes, memory_limit));
}

}  // namespace gpu
}  // namespace xla
