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

#include "xla/backends/core/autotuner/config_runner.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/autotune_cache.pb.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/autotuner/codegen_orchestrator.h"
#include "xla/backends/core/autotuner/profiler.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/shaped_buffer.h"
#include "xla/tsl/util/proto/proto_utils.h"
#include "xla/util.h"

namespace xla {

absl::StatusOr<std::unique_ptr<ConfigRunner>> ConfigRunner::Create(
    std::unique_ptr<Profiler> profiler,
    ConfigRunner::CorrectnessCheckOptions options) {
  if (profiler == nullptr) {
    return absl::InvalidArgumentError(
        "ConfigRunner initialization failed. Profiler is null.");
  }
  return absl::WrapUnique(
      new ConfigRunner(std::move(profiler), std::move(options)));
}

absl::StatusOr<std::vector<ConfigRunner::ConfigProfile>>
ConfigRunner::ProfileAll(
    std::vector<ConfigRunner::ExecutableCandidate> candidates,
    const HloInstruction* instr,
    absl::Span<const autotuner::Backend> excluded_backends) {
  std::vector<ConfigRunner::ConfigProfile> config_results(candidates.size());

  absl::MutexLock lock(profiler_m_);

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<InputBuffers> input_buffers,
      profiler_->CreateInputBuffers(candidates[0].executable.get(), instr));

  const auto is_trusted =
      [](const ConfigRunner::ExecutableCandidate& candidate) {
        return !candidate.config.codegen_backend->CanProduceWrongResults();
      };

  std::vector<OutputCluster> clusters;
  std::vector<int> profile_order(candidates.size());
  std::iota(profile_order.begin(), profile_order.end(), 0);

  auto first_untrusted = profile_order.begin();
  if (options_.enable_correctness_check) {
    first_untrusted =
        std::stable_partition(profile_order.begin(), profile_order.end(),
                              [&](int i) { return is_trusted(candidates[i]); });

    VLOG(2) << "Validating outputs via clustering across " << candidates.size()
            << " config(s).";
  }

  for (auto it = profile_order.begin(); it != first_untrusted; ++it) {
    const int i = *it;
    config_results[i] =
        ProfileCandidate(std::move(candidates[i]), *input_buffers, clusters,
                         /*is_trusted_config=*/true,
                         /*allow_new_cluster=*/true);
    MaybeRecordValidatedCandidate(config_results[i], *input_buffers,
                                  excluded_backends, clusters,
                                  /*require_corroboration=*/false);
  }

  const bool has_trusted_reference = !clusters.empty();
  for (auto it = first_untrusted; it != profile_order.end(); ++it) {
    const int i = *it;
    config_results[i] =
        ProfileCandidate(std::move(candidates[i]), *input_buffers, clusters,
                         /*is_trusted_config=*/false,
                         /*allow_new_cluster=*/!has_trusted_reference);
    MaybeRecordValidatedCandidate(config_results[i], *input_buffers,
                                  excluded_backends, clusters,
                                  /*require_corroboration=*/
                                  !has_trusted_reference);
  }

  if (options_.enable_correctness_check) {
    DemoteNonWinningClusterConfigs(config_results, clusters);
    if (options_.crash_on_failure) {
      for (const ConfigProfile& r : config_results) {
        CHECK(!r.failure.has_value() ||
              (r.failure->kind != FailureKind::kRedzoneCheckFailed &&
               r.failure->kind != FailureKind::kWrongResults))
            << "crash_on_failure: " << r.failure->ToString();
      }
    }
  }
  candidates.clear();
  return config_results;
}

ConfigRunner::ConfigProfile ConfigRunner::ProfileCandidate(
    ConfigRunner::ExecutableCandidate candidate, InputBuffers& input_buffers,
    std::vector<OutputCluster>& clusters, bool is_trusted_config,
    bool allow_new_cluster) {
  // Destroy the executable through the profiler on every return path, so that
  // device-specific teardown (e.g. unloading device code) does not overlap with
  // measurements on other threads. This applies to the executable only: the
  // output buffer in `profile_result` is released through its allocator.
  absl::Cleanup destroy_executable = [profiler = profiler_.get(), &candidate] {
    profiler->DestroyExecutable(std::move(candidate.executable));
  };
  absl::StatusOr<ProfileResult> profile_result =
      profiler_->Profile(candidate.executable.get(), input_buffers);

  if (!profile_result.ok()) {
    if (options_.enable_correctness_check) {
      absl::Status redzone = profiler_->CheckInputBuffers(input_buffers);
      if (!redzone.ok()) {
        return ConfigProfile{
            /*config=*/std::move(candidate.config),
            /*failure=*/
            Failure{FailureKind::kRedzoneCheckFailed, redzone.ToString()},
        };
      }
    }
    FailureKind failure_kind =
        absl::StrContains(profile_result.status().message(), "Redzone")
            ? FailureKind::kRedzoneCheckFailed
            : FailureKind::kExecutionFailed;
    return ConfigProfile{
        /*config=*/std::move(candidate.config),
        /*failure=*/Failure{failure_kind, profile_result.status().ToString()},
    };
  }

  if (!options_.enable_correctness_check) {
    return ConfigProfile{/*config=*/std::move(candidate.config),
                         /*failure=*/std::nullopt,
                         /*duration=*/profile_result->duration,
                         /*scratch_bytes=*/profile_result->scratch_bytes};
  }

  absl::Status redzone = profiler_->CheckInputBuffers(input_buffers);
  if (!redzone.ok()) {
    return ConfigProfile{
        /*config=*/std::move(candidate.config),
        /*failure=*/
        Failure{FailureKind::kRedzoneCheckFailed, redzone.ToString()},
    };
  }

  CHECK(profile_result->output_buffer.has_value());
  std::string diff_report_with_first_cluster;
  int assigned_cluster = AssignToOutputCluster(
      clusters, profile_result->output_buffer.value(), is_trusted_config,
      allow_new_cluster, &diff_report_with_first_cluster);

  return ConfigProfile{/*config=*/std::move(candidate.config),
                       /*failure=*/std::nullopt,
                       /*duration=*/profile_result->duration,
                       /*scratch_bytes=*/profile_result->scratch_bytes,
                       /*cluster_index=*/assigned_cluster,
                       /*diff_report_with_first_cluster=*/
                       std::move(diff_report_with_first_cluster)};
}

void ConfigRunner::MaybeRecordValidatedCandidate(
    const ConfigProfile& result, const InputBuffers& input_buffers,
    absl::Span<const autotuner::Backend> excluded_backends,
    std::vector<OutputCluster>& clusters, bool require_corroboration) {
  if (result.failure.has_value()) {
    return;
  }
  // With correctness checks enabled, only candidates whose output matched a
  // reference cluster are eligible for selection.
  if (options_.enable_correctness_check && result.cluster_index < 0) {
    return;
  }
  const bool is_selectable =
      result.config.codegen_backend == nullptr ||
      !absl::c_linear_search(excluded_backends,
                             result.config.codegen_backend->backend());
  if (options_.enable_correctness_check && require_corroboration) {
    // Without a trusted reference, a new cluster may be formed by a single
    // wrong-output candidate that `DemoteNonWinningClusterConfigs` later
    // rejects. Only report members once at least two candidates agree.
    OutputCluster& cluster = clusters[result.cluster_index];
    if (cluster.count < 2) {
      if (is_selectable && !cluster.pending_selectable_duration.has_value()) {
        cluster.pending_selectable_duration = result.duration;
      }
      return;
    }
    if (cluster.pending_selectable_duration.has_value()) {
      profiler_->RecordValidatedCandidate(input_buffers,
                                          *cluster.pending_selectable_duration);
      cluster.pending_selectable_duration.reset();
    }
  }
  if (is_selectable) {
    profiler_->RecordValidatedCandidate(input_buffers, result.duration);
  }
}

int ConfigRunner::AssignToOutputCluster(
    std::vector<OutputCluster>& clusters, ScopedShapedBuffer& output,
    bool is_trusted_config, bool allow_new_cluster,
    std::string* diff_report_with_first_cluster) {
  for (int c = 0; c < clusters.size(); ++c) {
    absl::Status status = profiler_->CheckOutputBuffer(
        output, clusters[c].representative, options_.relative_tolerance);
    if (status.ok()) {
      clusters[c].count++;
      clusters[c].has_trusted_member |= is_trusted_config;
      return c;
    }
    if (c == 0 && diff_report_with_first_cluster != nullptr) {
      *diff_report_with_first_cluster = std::string(status.message());
    }
  }
  if (!allow_new_cluster) {
    return -1;
  }
  clusters.push_back(OutputCluster{std::move(output), /*count=*/1,
                                   /*has_trusted_member=*/is_trusted_config});
  return clusters.size() - 1;  // Return the index of the new cluster.
}

void ConfigRunner::DemoteNonWinningClusterConfigs(
    std::vector<ConfigProfile>& results,
    const std::vector<OutputCluster>& clusters) {
  if (clusters.empty()) {
    return;
  }
  const bool any_trusted = absl::c_any_of(
      clusters, [](const OutputCluster& c) { return c.has_trusted_member; });
  int winner = -1;
  for (int c = 0; c < clusters.size(); ++c) {
    if (any_trusted && !clusters[c].has_trusted_member) {
      continue;
    }
    if (winner < 0 || clusters[c].count > clusters[winner].count) {
      winner = c;
    }
  }
  if (winner < 0) {
    return;
  }
  VLOG(2) << "Output clustering formed " << clusters.size()
          << " cluster(s); selected cluster " << winner << " with "
          << clusters[winner].count
          << " member(s), trusted=" << clusters[winner].has_trusted_member;
  for (ConfigProfile& result : results) {
    if (!result.failure.has_value() && result.cluster_index != winner) {
      std::string message = absl::StrCat(
          "Output disagrees with winning cluster (member of "
          "cluster ",
          result.cluster_index, " of ", clusters.size(),
          "; winning cluster has ", clusters[winner].count,
          " member(s), trusted=", clusters[winner].has_trusted_member, ").");
      // Only append the diff report if cluster 0 (the reference cluster) won,
      // to avoid attaching a diff report against a non-winning cluster.
      if (winner == 0 && !result.diff_report_with_first_cluster.empty()) {
        absl::StrAppend(&message, "\n", result.diff_report_with_first_cluster);
      }
      result.failure = Failure{FailureKind::kWrongResults, std::move(message)};
      VLOG(3) << "Demoted config " << result.config.ToString() << " (cluster "
              << result.cluster_index << ").";
    }
  }
}

std::string ConfigRunner::Failure::ToString() const {
  absl::string_view kind_str;
  switch (kind) {
    case FailureKind::kCompilationFailed:
      kind_str = "COMPILATION FAILED";
      break;
    case FailureKind::kExecutionFailed:
      kind_str = "EXECUTION FAILED";
      break;
    case FailureKind::kRedzoneCheckFailed:
      kind_str = "REDZONE CHECK FAILED";
      break;
    case FailureKind::kWrongResults:
      kind_str = "WRONG RESULTS";
      break;
  }
  return absl::StrFormat("%s: %s", kind_str, message);
}

std::string ConfigRunner::ConfigProfile::ToString(bool verbose) const {
  std::string config_str =
      absl::StrFormat("%s : %s", config.codegen_backend->name(),
                      verbose ? config.backend_config->ShortDebugString() : "");
  if (failure.has_value()) {
    absl::StrAppend(&config_str, " ", failure->ToString());
  }
  return absl::StrFormat("{%s duration: %s, scratch_bytes: %d}", config_str,
                         absl::FormatDuration(duration), scratch_bytes);
}

AutotuneResult::FailureResult ConfigRunner::Failure::ToProto() const {
  AutotuneResult::FailureResult failure_proto;
  switch (kind) {
    case FailureKind::kCompilationFailed:
      failure_proto.set_kind(AutotuneResult::DISQUALIFIED);
      break;
    case FailureKind::kExecutionFailed:
      failure_proto.set_kind(AutotuneResult::DISQUALIFIED);
      break;
    case FailureKind::kRedzoneCheckFailed:
      failure_proto.set_kind(AutotuneResult::REDZONE_MODIFIED);
      break;
    case FailureKind::kWrongResults:
      failure_proto.set_kind(AutotuneResult::WRONG_RESULT);
      break;
  }
  failure_proto.set_msg(message);
  return failure_proto;
}

AutotuneResult ConfigRunner::ConfigProfile::ToProto() const {
  AutotuneResult result;
  if (config.backend_config->has_gemm()) {
    *result.mutable_gemm() = config.backend_config->gemm();
  } else if (config.backend_config->has_triton()) {
    *result.mutable_triton() = config.backend_config->triton();
  } else if (config.backend_config->has_algorithm()) {
    *result.mutable_algorithm() = config.backend_config->algorithm();
  } else {
    result.mutable_other()->set_name(config.codegen_backend->name());
    result.mutable_other()->mutable_config()->PackFrom(*config.backend_config);
  }
  if (failure.has_value()) {
    *result.mutable_failure() = failure->ToProto();
  }
  *result.mutable_run_time() = tsl::proto_utils::ToDurationProto(duration);
  result.set_scratch_bytes(scratch_bytes);
  return result;
}

namespace {

autotuner::Config ToConfigProto(const CodegenOrchestrator::Config& config) {
  autotuner::Config config_proto;
  config_proto.set_backend(config.codegen_backend->backend());
  if (config.backend_config != nullptr) {
    *config_proto.mutable_backend_config() = *config.backend_config;
  }
  return config_proto;
}

}  // namespace

autotuner::ConfigProfile ConfigRunner::ConfigProfile::ToConfigProfileProto()
    const {
  autotuner::ConfigProfile proto;
  *proto.mutable_config() = ToConfigProto(config);
  *proto.mutable_run_time() = tsl::proto_utils::ToDurationProto(duration);
  proto.set_scratch_bytes(scratch_bytes);
  return proto;
}

autotuner::FailedConfigs ConfigRunner::ConfigProfile::ToFailedConfigsProto()
    const {
  autotuner::FailedConfigs proto;
  *proto.mutable_config() = ToConfigProto(config);
  if (failure.has_value()) {
    switch (failure->kind) {
      case FailureKind::kCompilationFailed:
        proto.set_kind(autotuner::FailedConfigs::COMPILATION_FAILED);
        break;
      case FailureKind::kExecutionFailed:
        proto.set_kind(autotuner::FailedConfigs::EXECUTION_FAILED);
        break;
      case FailureKind::kRedzoneCheckFailed:
        proto.set_kind(autotuner::FailedConfigs::REDZONE_CHECK_FAILED);
        break;
      case FailureKind::kWrongResults:
        proto.set_kind(autotuner::FailedConfigs::WRONG_RESULTS);
        break;
    }
    proto.set_message(failure->message);
  }
  return proto;
}

}  // namespace xla
