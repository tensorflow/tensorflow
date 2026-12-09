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

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/tools/gpu_cost_model_eval/config_estimates.pb.h"
#include "xla/tools/gpu_cost_model_eval/get_backend_estimates.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"
#include "tsl/platform/init_main.h"
#include "tsl/platform/protobuf.h"

namespace {

absl::Status Run(const std::string& hlo_path,
                 const std::string& autotune_log_path,
                 const std::string& output_path,
                 const xla::DebugOptions& debug_options) {
  ABSL_ASSIGN_OR_RETURN(xla::gpu::GpuTargetConfig target_config,
                   xla::gpu::GetTargetConfigFromFile(
                       debug_options.xla_gpu_target_config_filename()));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<xla::HloModule> module,
                   xla::LoadModuleFromFile(hlo_path));
  ABSL_ASSIGN_OR_RETURN(xla::autotuner::AllRawConfigProfiles profiles,
                   xla::gpu::LoadAutotuneProfiles(autotune_log_path));
  ABSL_ASSIGN_OR_RETURN(xla::gpu::ConfigEstimates estimates,
                   xla::gpu::GetBackendEstimates(*module, profiles,
                                                 target_config, debug_options));

  if (absl::EndsWith(output_path, ".pb")) {
    return tsl::WriteBinaryProto(tsl::Env::Default(), output_path, estimates);
  }
  if (!output_path.empty()) {
    return tsl::WriteTextProto(tsl::Env::Default(), output_path, estimates);
  }
  std::string output;
  if (!tsl::protobuf::TextFormat::PrintToString(estimates, &output)) {
    return absl::InternalError(
        "Failed to format ConfigEstimates as textproto.");
  }
  std::cout << output;
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string hlo_path;
  std::string autotune_log_path;
  std::string output_path;
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("hlo", &hlo_path,
                "Path to the HLO file (.hlo, .txt, .pb, .pbtxt, or .riegeli)."),
      tsl::Flag("autotune_log", &autotune_log_path,
                "Path to the autotuner log file (textproto)."),
      tsl::Flag("output", &output_path,
                "Optional path to write ConfigEstimates (.pb for binary,"
                " otherwise textproto; prints to stdout if empty)."),
  };
  xla::AppendDebugOptionsFlags(&flag_list);
  const bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);

  const std::string usage = absl::StrCat(
      "Runs config estimation offline on an HLO module and autotuner log and "
      "outputs a ConfigEstimates proto.\n"
      "Required flags: --hlo, --autotune_log, "
      "--xla_gpu_target_config_filename.\n\n",
      tsl::Flags::Usage(argv[0], flag_list));

  tsl::port::InitMain(usage.c_str(), &argc, &argv);

  const xla::DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  if (!parse_ok || argc != 1 || hlo_path.empty() || autotune_log_path.empty() ||
      debug_options.xla_gpu_target_config_filename().empty()) {
    std::cerr << usage;
    return 1;
  }

  if (absl::Status status =
          Run(hlo_path, autotune_log_path, output_path, debug_options);
      !status.ok()) {
    LOG(ERROR) << status;
    return 1;
  }
  return 0;
}
