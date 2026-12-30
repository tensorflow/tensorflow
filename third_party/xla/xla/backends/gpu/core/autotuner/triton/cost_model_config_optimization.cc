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

#include "xla/backends/gpu/core/autotuner/triton/cost_model_config_optimization.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

using ::xla::xtile::BlockLevelParameters;

namespace cost_model_config_optimization_detail {

// Helper struct for fields always used together.
struct EstimationContext {
  // Fusion that contains the dot.
  HloFusionInstruction* fusion = nullptr;
  HloDotInstruction* dot = nullptr;
  const se::DeviceDescription& device_description;
};

absl::StatusOr<absl::Duration> EstimateRunTimeWithConfig(
    const EstimationContext& context, const TritonGemmConfig& config,
    GpuPerformanceModelWithIndexingAnalysis& cost_model,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  // Save the old backend config to restore later.
  ABSL_ASSIGN_OR_RETURN(xla::xtile::Tile old_backend_config,
                   context.dot->backend_config<xla::xtile::Tile>());

  // Set the contracting dimension tile size.
  xla::xtile::Tile tile_config;
  tile_config.add_sizes(config.block_k);
  ABSL_RETURN_IF_ERROR(context.dot->set_backend_config(tile_config));

  std::optional<BlockLevelParameters> block_params;
  {
    ABSL_ASSIGN_OR_RETURN(
        SymbolicExprContextPool::BorrowedObject symbolic_expr_context,
        symbolic_expr_context_pool->GetOrCreate());
    ABSL_ASSIGN_OR_RETURN(block_params,
                     FindBlockLevelParameters(context.dot, config,
                                              symbolic_expr_context->get(),
                                              context.device_description));
  }

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(context.fusion);

  ABSL_ASSIGN_OR_RETURN(
      EstimateRunTimeData estimate,
      cost_model.EstimateRunTimeForTiledFusion(*fusion_adaptor, *block_params));

  // Restore the old backend config.
  ABSL_RETURN_IF_ERROR(context.dot->set_backend_config(old_backend_config));

  return estimate.exec_time;
}

absl::StatusOr<OrderedEstimatesAndConfigs> EstimateConfigs(
    const EstimationContext& context,
    absl::Span<const TritonGemmConfig> configs,
    bool enable_same_shape_multi_output_fusion,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  HloFusionAnalysisCache fusion_analysis_cache{context.device_description};
  GpuPerformanceModelWithIndexingAnalysis cost_model{
      &context.device_description, &fusion_analysis_cache,
      HloCostAnalysis::DefaultShapeSize, enable_same_shape_multi_output_fusion,
      symbolic_expr_context_pool};

  OrderedEstimatesAndConfigs estimates_and_confs;
  for (const TritonGemmConfig& config : configs) {
    absl::StatusOr<absl::Duration> estimate = EstimateRunTimeWithConfig(
        context, config, cost_model, symbolic_expr_context_pool);
    if (estimate.ok()) {
      VLOG(10) << "Estimated cost for config: " << config.ToString() << " is "
               << *estimate;
      estimates_and_confs.insert({*estimate, config});
    } else {
      VLOG(10) << "Failed to estimate cost for config: " << config.ToString()
               << " - " << estimate.status();
    }
  }
  return estimates_and_confs;
}

OrderedEstimatesAndConfigs GetTopEstimatedConfigs(
    const OrderedEstimatesAndConfigs& estimates_and_confs, int64_t n,
    const OrderedEstimatesAndConfigs* configs_to_skip,
    std::optional<int> max_same_mnk, bool only_faster_than_skip) {
  absl::flat_hash_set<TritonGemmConfig> exclude_set;
  absl::flat_hash_map<std::tuple<int, int, int>, int> mnk_counts;

  std::optional<absl::Duration> limit_time;

  if (configs_to_skip) {
    VLOG(5) << "Skipping " << configs_to_skip->size() << " provided configs.";
    for (const auto& pair : *configs_to_skip) {
      exclude_set.insert(pair.second);
      if (max_same_mnk.has_value()) {
        ++mnk_counts[{pair.second.block_m, pair.second.block_n,
                      pair.second.block_k}];
      }
    }
    if (only_faster_than_skip && !configs_to_skip->empty()) {
      limit_time = configs_to_skip->begin()->first;
      VLOG(5) << "Mixin configs must be faster than: " << *limit_time;
    }
  }

  OrderedEstimatesAndConfigs top_configs;
  for (const auto& pair : estimates_and_confs) {
    if (top_configs.size() >= n) {
      break;
    }
    if (exclude_set.contains(pair.second)) {
      continue;
    }
    if (limit_time.has_value() && pair.first >= *limit_time) {
      VLOG(5) << "Stopping config selection because subsequent configs are not "
                 "faster than the base set: "
              << pair.second.ToString() << " (" << pair.first
              << " >= " << *limit_time << ")";
      break;
    }
    if (max_same_mnk.has_value()) {
      std::tuple<int, int, int> mnk = {pair.second.block_m, pair.second.block_n,
                                       pair.second.block_k};
      if (mnk_counts[mnk] >= *max_same_mnk) {
        VLOG(5) << "Skipping config due to max_same_mnk limit: "
                << pair.second.ToString();
        continue;
      }
      ++mnk_counts[mnk];
    }
    VLOG(5) << "Top config #" << top_configs.size() << ": "
            << pair.second.ToString() << " with estimate: " << pair.first;
    top_configs.insert(pair);
  }
  return top_configs;
}

OrderedEstimatesAndConfigs FilterConfigsByRatioVsFastest(
    const OrderedEstimatesAndConfigs& configs, float filter_threshold) {
  if (configs.empty()) {
    VLOG(5) << "No configs to filter.";
    return configs;
  }

  absl::Duration fastest_time = configs.begin()->first;
  OrderedEstimatesAndConfigs filtered_configs;
  absl::Duration limit = fastest_time * (1.0 + filter_threshold);
  for (const auto& pair : configs) {
    if (pair.first > limit) {
      break;
    }
    filtered_configs.insert(pair);
  }

  VLOG(1) << "Minimum estimated time: " << fastest_time << ". Filtered down to "
          << filtered_configs.size() << " configs.";
  return filtered_configs;
}

std::string CostModelGemmTilingOptions::ToString() const {
  std::string s = "CostModelGemmTilingOptions {";
  if (top.has_value()) {
    absl::StrAppend(&s, " top: ", *top);
    absl::StrAppend(&s, " top_from_default: ", top_from_default);
  }
  if (mixin.has_value()) {
    absl::StrAppend(&s, " mixin: ", *mixin);
    if (mixin_max_same_mnk.has_value()) {
      absl::StrAppend(&s, " mixin_max_same_mnk: ", *mixin_max_same_mnk);
    }
    absl::StrAppend(&s, " mixin_only_faster: ", mixin_only_faster);
  }
  if (filter.has_value()) {
    absl::StrAppend(&s, " filter: ", *filter);
  }
  absl::StrAppend(&s, " }");
  return s;
}

absl::StatusOr<CostModelGemmTilingOptions> ParseCostModelGemmTilingOptions(
    const google::protobuf::Map<std::string, std::string>& options) {
  CostModelGemmTilingOptions parsed_options;
  for (const auto& [key, value] : tsl::SortedRange(options)) {
    if (key == "top") {
      int val = 0;
      if (absl::SimpleAtoi(value, &val)) {
        parsed_options.top = val;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Could not parse 'top' value: ", value));
      }
    } else if (key == "top_from_default") {
      int val = 0;
      if (absl::SimpleAtoi(value, &val)) {
        parsed_options.top_from_default = (val != 0);
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Could not parse 'top_from_default' value: ", value));
      }
    } else if (key == "mixin") {
      int val = 0;
      if (absl::SimpleAtoi(value, &val)) {
        parsed_options.mixin = val;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Could not parse 'mixin' value: ", value));
      }
    } else if (key == "mixin_max_same_mnk") {
      int val = 0;
      if (absl::SimpleAtoi(value, &val)) {
        parsed_options.mixin_max_same_mnk = val;
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Could not parse 'mixin_max_same_mnk' value: ", value));
      }
    } else if (key == "mixin_only_faster") {
      int val = 0;
      if (absl::SimpleAtoi(value, &val)) {
        parsed_options.mixin_only_faster = (val != 0);
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Could not parse 'mixin_only_faster' value: ", value));
      }
    } else if (key == "filter") {
      float val = 0.f;
      if (absl::SimpleAtof(value, &val)) {
        parsed_options.filter = val;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Could not parse 'filter' value: ", value));
      }
    }
  }
  return parsed_options;
}

// Bundles an extracted HloModule with its corresponding EstimationContext.
// The module must be kept alive for the lifetime of EstimationContext since
// the context holds non-owning pointers to instructions within the module.
struct ExtractedModuleAndContext {
  std::unique_ptr<HloModule> module;
  EstimationContext context;
};

// Extracts the fusion computation containing `dot` into a standalone HloModule
// and constructs an EstimationContext for cost model evaluation.
ExtractedModuleAndContext CreateEstimationContext(
    const HloDotInstruction* dot,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options) {
  CHECK(dot != nullptr && dot->IsFused())
      << "Dot instruction must be enclosed within a fusion computation";
  std::unique_ptr<HloModule> module =
      ExtractInstructionIntoNewModule(*dot->parent()->FusionInstruction());
  module->mutable_config().set_debug_options(debug_options);

  HloFusionInstruction* extracted_fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  HloDotInstruction* extracted_dot =
      Cast<HloDotInstruction>(hlo_query::FindInstruction(
          extracted_fusion->fused_instructions_computation(), HloOpcode::kDot));

  return {std::move(module), EstimationContext{extracted_fusion, extracted_dot,
                                               device_description}};
}

// Extracts a vector of TritonGemmConfig from the ordered estimates set.
// If `original_configs` is provided, any configs from `original_configs` that
// are not already present in the result will be appended at the end, preserving
// their original order.
std::vector<TritonGemmConfig> FillConfigListFromEstimates(
    const OrderedEstimatesAndConfigs& estimated_configs,
    absl::Span<const TritonGemmConfig> original_configs = {}) {
  std::vector<TritonGemmConfig> result;
  result.reserve(std::max(estimated_configs.size(), original_configs.size()));
  for (const auto& [estimated_runtime, config] : estimated_configs) {
    result.push_back(config);
  }
  if (!original_configs.empty()) {
    absl::flat_hash_set<TritonGemmConfig> result_set(result.begin(),
                                                     result.end());
    for (const TritonGemmConfig& config : original_configs) {
      if (result_set.insert(config).second) {
        result.push_back(config);
      }
    }
  }
  return result;
}

}  // namespace cost_model_config_optimization_detail

absl::StatusOr<std::vector<TritonGemmConfig>> OptimizeConfigsWithCostModel(
    const HloDotInstruction* dot,
    const std::vector<TritonGemmConfig>& all_configs,
    const std::vector<TritonGemmConfig>& optimized_configs,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  namespace detail = cost_model_config_optimization_detail;

  const bool enable_same_shape_multi_output_fusion =
      debug_options
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion();

  detail::ExtractedModuleAndContext extracted =
      detail::CreateEstimationContext(dot, device_description, debug_options);
  const detail::EstimationContext& context = extracted.context;

  ABSL_ASSIGN_OR_RETURN(
      detail::CostModelGemmTilingOptions options,
      detail::ParseCostModelGemmTilingOptions(
          debug_options.xla_gpu_experimental_cost_model_gemm_tiling_options()));

  VLOG(1) << "Performing Cost Model config optimizations with "
          << options.ToString();

  std::optional<absl::StatusOr<detail::OrderedEstimatesAndConfigs>>
      estimated_all_configs;

  auto get_estimated_all_configs =
      [&]() -> const absl::StatusOr<detail::OrderedEstimatesAndConfigs>& {
    if (!estimated_all_configs.has_value()) {
      estimated_all_configs = detail::EstimateConfigs(
          context, all_configs, enable_same_shape_multi_output_fusion,
          symbolic_expr_context_pool);
    }
    return *estimated_all_configs;
  };

  // If true, original optimized configs that could not be estimated are kept in
  // the results.
  // Steps that filter or replace the original set would set this flag to false.
  bool must_keep_original_configs = true;

  detail::OrderedEstimatesAndConfigs current_set;

  // Create the base set by either picking the top configs or estimating the
  // existing set.
  if (options.top.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        detail::OrderedEstimatesAndConfigs base_config_set,
        options.top_from_default
            ? EstimateConfigs(context, optimized_configs,
                              enable_same_shape_multi_output_fusion,
                              symbolic_expr_context_pool)
            : get_estimated_all_configs());

    VLOG(1) << "Cost Model: Selecting top " << *options.top << " configs from "
            << (options.top_from_default ? "default" : "exhaustive") << " set";

    current_set =
        detail::GetTopEstimatedConfigs(base_config_set, *options.top, nullptr);

    // We're overriding the original set, so we can drop original configs.
    must_keep_original_configs = false;
  } else {
    VLOG(1) << "Cost Model: Using default set";
    ABSL_ASSIGN_OR_RETURN(detail::OrderedEstimatesAndConfigs base_config_set,
                     EstimateConfigs(context, optimized_configs,
                                     enable_same_shape_multi_output_fusion,
                                     symbolic_expr_context_pool));
    current_set = std::move(base_config_set);
  }

  // Mixin step inserts best configs not already present in the current set.
  if (options.mixin.has_value()) {
    VLOG(1) << "Cost Model: Mixing in top " << *options.mixin << " configs";

    ABSL_ASSIGN_OR_RETURN(const detail::OrderedEstimatesAndConfigs& all,
                     get_estimated_all_configs());

    detail::OrderedEstimatesAndConfigs top_non_present =
        detail::GetTopEstimatedConfigs(all, *options.mixin, &current_set,
                                       options.mixin_max_same_mnk,
                                       options.mixin_only_faster);

    current_set.insert(top_non_present.begin(), top_non_present.end());
  }

  // Filter step removes slow configs based on threshold.
  if (options.filter.has_value()) {
    VLOG(1) << "Cost Model: Filtering with threshold " << *options.filter;
    current_set =
        detail::FilterConfigsByRatioVsFastest(current_set, *options.filter);

    // We're filtering the set, so we can drop the original configs.
    must_keep_original_configs = false;
  }

  if (!current_set.empty()) {
    VLOG(5) << "Fastest estimated config: "
            << current_set.begin()->second.ToString() << " with time "
            << current_set.begin()->first;
    VLOG(5) << "Slowest estimated config: "
            << current_set.rbegin()->second.ToString() << " with time "
            << current_set.rbegin()->first;
  }

  return detail::FillConfigListFromEstimates(
      current_set, must_keep_original_configs
                       ? optimized_configs
                       : absl::Span<const TritonGemmConfig>());
}

absl::StatusOr<absl::flat_hash_map<TritonGemmConfig, absl::Duration>>
EstimateConfigsWithCostModel(
    const HloDotInstruction* dot, absl::Span<const TritonGemmConfig> configs,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  namespace detail = cost_model_config_optimization_detail;

  detail::ExtractedModuleAndContext extracted =
      detail::CreateEstimationContext(dot, device_description, debug_options);

  ABSL_ASSIGN_OR_RETURN(
      detail::OrderedEstimatesAndConfigs estimated_configs,
      detail::EstimateConfigs(
          extracted.context, configs,
          debug_options
              .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
          symbolic_expr_context_pool));

  absl::flat_hash_map<TritonGemmConfig, absl::Duration> estimates_map;
  estimates_map.reserve(estimated_configs.size());
  for (const auto& [duration, config] : estimated_configs) {
    estimates_map.try_emplace(config, duration);
  }
  return estimates_map;
}

}  // namespace xla::gpu
