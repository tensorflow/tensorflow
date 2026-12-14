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

#include "xla/tools/gpu_cost_model_eval/get_backend_estimates.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/backends/core/autotuner/autotune_fingerprint.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/tools/gpu_cost_model_eval/config_estimates.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/tsl/util/proto/proto_utils.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::tsl::proto_testing::Partially;

constexpr absl::string_view kGemmFusionHlo = R"hlo(
HloModule module

computation {
  p0 = bf16[1024,1024]{1,0} parameter(0)
  convert0 = f32[1024,1024]{1,0} convert(p0)
  p1 = bf16[1024,1024]{1,0} parameter(1)
  convert1 = f32[1024,1024]{1,0} convert(p1)
  ROOT dot = f32[1024,1024]{1,0} dot(convert0, convert1),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = bf16[1024,1024]{1,0} parameter(0)
  p1 = bf16[1024,1024]{1,0} parameter(1)
  ROOT fusion = f32[1024,1024]{1,0} fusion(p0, p1),
    kind=kCustom, calls=computation,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
}
)hlo";

bool IsRocm() {
  return PlatformUtil::CanonicalPlatformName("gpu").value_or("") == "rocm";
}

class GetBackendEstimatesTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(module_,
                         ParseAndReturnUnverifiedModule(kGemmFusionHlo));
    fp_ = AutotuneFingerprintToString(
        GetHloFingerprint(*module_->entry_computation()->root_instruction()));
    ASSERT_OK_AND_ASSIGN(
        stream_executor::GpuTargetConfigProto proto,
        GetGpuTargetConfig(IsRocm() ? GpuModel::MI300 : GpuModel::H100_SXM));
    ASSERT_OK_AND_ASSIGN(GpuTargetConfig target_config,
                         GpuTargetConfig::FromProto(proto));
    target_config_.emplace(std::move(target_config));
  }

  absl::StatusOr<ConfigEstimates> Estimate(
      absl::string_view profiles_pbtxt) const {
    auto profiles =
        ParseTextProtoOrDie<autotuner::AllRawConfigProfiles>(profiles_pbtxt);
    return GetBackendEstimates(*module_, profiles, *target_config_,
                               GetDebugOptionsFromFlags());
  }

  std::unique_ptr<HloModule> module_;
  std::string fp_;
  std::optional<GpuTargetConfig> target_config_;
};

TEST_F(GetBackendEstimatesTest, EstimatesGemmConfigsFromAutotuneLog) {
  const bool is_rocm = IsRocm();
  const std::string fission_backend =
      is_rocm ? "HIPBLASLT_FISSION" : "CUBLASLT_FISSION";

  const std::string profiles_pbtxt = absl::StrFormat(
      R"pb(
        instruction_profiles {
          hlo_fingerprint: "%s"
          config_profiles {
            config {
              backend: TRITON
              backend_config {
                triton {
                  block_m: 64
                  block_n: 64
                  block_k: 32
                  num_stages: 1
                  num_warps: 4
                  num_ctas: 1
                }
              }
            }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config {
                triton {
                  block_m: 128
                  block_n: 256
                  block_k: 64
                  num_stages: 3
                  num_warps: 8
                  num_ctas: 1
                }
              }
            }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config {
                triton {
                  block_m: 4096
                  block_n: 4096
                  block_k: 32
                  num_stages: 1
                  num_warps: 4
                  num_ctas: 1
                }
              }
            }
          }
          config_profiles {
            config {
              backend: %s
              backend_config { gemm { algorithm: 0 } }
            }
          }
          config_profiles { config { backend: NATIVE_EMITTER } }
        }
        instruction_profiles {
          hlo_fingerprint: "fedcba9876543210fedcba9876543210"
          config_profiles { config { backend: TRITON } }
        })pb",
      fp_, fission_backend);

  ASSERT_OK_AND_ASSIGN(ConfigEstimates estimates, Estimate(profiles_pbtxt));

  ASSERT_EQ(estimates.instructions_size(), 1);
  const InstructionEstimates& instr_est = estimates.instructions(0);
  EXPECT_EQ(instr_est.hlo_fingerprint(), fp_);
  EXPECT_EQ(instr_est.instruction_name(), "fusion");
  ASSERT_EQ(instr_est.backends_size(), is_rocm ? 1 : 2);

  const BackendEstimates& triton_est = instr_est.backends(0);
  EXPECT_THAT(triton_est, Partially(EqualsProto(R"pb(
                backend: TRITON
                configs {
                  config {
                    triton {
                      block_m: 64
                      block_n: 64
                      block_k: 32
                      num_stages: 1
                      num_warps: 4
                      num_ctas: 1
                    }
                  }
                }
                configs {
                  config {
                    triton {
                      block_m: 128
                      block_n: 256
                      block_k: 64
                      num_stages: 3
                      num_warps: 8
                      num_ctas: 1
                    }
                  }
                  error_status: ERROR_STATUS_INFINITE
                }
                configs {
                  config {
                    triton {
                      block_m: 4096
                      block_n: 4096
                      block_k: 32
                      num_stages: 1
                      num_warps: 4
                      num_ctas: 1
                    }
                  }
                  error_status: ERROR_STATUS_UNSUPPORTED
                }
              )pb")));
  EXPECT_TRUE(triton_est.configs(0).has_run_time());
  EXPECT_GT(
      tsl::proto_utils::FromDurationProto(triton_est.configs(0).run_time()),
      absl::ZeroDuration());

  if (!is_rocm) {
    const BackendEstimates& fission_est = instr_est.backends(1);
    EXPECT_THAT(fission_est, Partially(EqualsProto(R"pb(
                  backend: CUBLASLT_FISSION
                  configs { config { gemm { algorithm: 0 } } }
                )pb")));
    EXPECT_TRUE(fission_est.configs(0).has_run_time());
  }
}

TEST_F(GetBackendEstimatesTest, RecordsFailedStatusWhenEstimateConfigsErrors) {
  EXPECT_THAT(Estimate(absl::StrFormat(
                  R"pb(
                    instruction_profiles {
                      hlo_fingerprint: "%s"
                      config_profiles {
                        config {
                          backend: TRITON
                          backend_config { gemm { algorithm: 0 } }
                        }
                      }
                    })pb",
                  fp_)),
              IsOkAndHolds(EqualsProto(absl::StrFormat(
                  R"pb(
                    instructions {
                      hlo_fingerprint: "%s"
                      instruction_name: "fusion"
                      backends {
                        backend: TRITON
                        configs {
                          config { gemm { algorithm: 0 } }
                          error_status: ERROR_STATUS_FAILED
                        }
                      }
                    })pb",
                  fp_))));
}

TEST_F(GetBackendEstimatesTest,
       OmitsMatchedInstructionWithNoSupportedBackends) {
  EXPECT_THAT(Estimate(absl::StrFormat(
                  R"pb(
                    instruction_profiles {
                      hlo_fingerprint: "%s"
                      config_profiles { config { backend: NATIVE_EMITTER } }
                      config_profiles { config { backend: CUSTOM_KERNEL } }
                    })pb",
                  fp_)),
              IsOkAndHolds(EqualsProto("")));
}

TEST(LoadAutotuneProfilesTest, MergesAppendedMessages) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string log_path =
      tsl::io::JoinPath(temp_dir.path(), "autotune_logs.txtpb");
  ASSERT_THAT(tsl::WriteStringToFile(tsl::Env::Default(), log_path, R"pb(
                device: "test_gpu"
                instruction_profiles {
                  hlo_fingerprint: "0123456789abcdef0123456789abcdef"
                }
                device: "test_gpu"
                instruction_profiles {
                  hlo_fingerprint: "fedcba9876543210fedcba9876543210"
                }
              )pb"),
              IsOk());

  EXPECT_THAT(LoadAutotuneProfiles(log_path), IsOkAndHolds(EqualsProto(R"pb(
                device: "test_gpu"
                instruction_profiles {
                  hlo_fingerprint: "0123456789abcdef0123456789abcdef"
                }
                instruction_profiles {
                  hlo_fingerprint: "fedcba9876543210fedcba9876543210"
                }
              )pb")));
}

}  // namespace
}  // namespace xla::gpu
