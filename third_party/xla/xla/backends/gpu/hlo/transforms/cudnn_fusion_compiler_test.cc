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

#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_compiler.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/primitive_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// Runs CuDnnFusionCompiler on the module's single cuDNN fusion and returns the
// serialized cuDNN graph as JSON.
absl::StatusOr<nlohmann::json> CompileAndGetCudnnGraph(
    se::StreamExecutor* executor, HloModule& module) {
  BinaryMap compilation_results;
  CuDnnFusionCompiler compiler(executor, executor->GetDeviceDescription(),
                               compilation_results);
  ABSL_RETURN_IF_ERROR(compiler.Run(&module).status());
  if (compilation_results.size() != 1) {
    return absl::InternalError("Expected exactly one compiled cuDNN graph.");
  }
  const std::string& data = compilation_results.begin()->second;
  return nlohmann::json::from_ubjson(data.begin(), data.end());
}

bool ContainsPointwiseNode(const nlohmann::json& graph,
                           absl::string_view mode) {
  for (const auto& node : graph["nodes"]) {
    if (node.value("mode", "") == mode) {
      return true;
    }
  }
  return false;
}

const nlohmann::json* FindTensorByName(const nlohmann::json& graph,
                                       absl::string_view name) {
  for (const auto& [key, tensor] : graph["tensors"].items()) {
    if (tensor.value("name", "") == name) {
      return &tensor;
    }
  }
  return nullptr;
}

void ExpectTensorLayout(const nlohmann::json& graph, absl::string_view name,
                        const std::vector<int64_t>& dims,
                        const std::vector<int64_t>& strides) {
  const nlohmann::json* tensor = FindTensorByName(graph, name);
  ASSERT_NE(tensor, nullptr) << "Tensor not found: " << name;
  EXPECT_EQ((*tensor)["dim"].get<std::vector<int64_t>>(), dims) << name;
  EXPECT_EQ((*tensor)["stride"].get<std::vector<int64_t>>(), strides) << name;
}

class CudnnFusionCompilerConstTest
    : public HloPjRtGpuTestBase,
      public ::testing::WithParamInterface<PrimitiveType> {
 protected:
  se::StreamExecutor* stream_executor() const {
    auto platform =
        se::PlatformManager::PlatformWithId(stream_executor_platform_id());
    CHECK_OK(platform);
    absl::StatusOr<se::StreamExecutor*> executor =
        (*platform)->ExecutorForDevice(0);
    CHECK_OK(executor);
    return *executor;
  }
};

TEST_P(CudnnFusionCompilerConstTest, MaximumWithZeroLowersToReluFwd) {
  PrimitiveType type = GetParam();
  std::string type_name = primitive_util::LowercasePrimitiveTypeName(type);

  std::string hlo_text = absl::Substitute(R"(
  fusion1 {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    conv = $0[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    zero = $0[] constant(0)
    zeros = $0[4,48,48,64] broadcast(zero), dimensions={}
    ROOT relu = $0[4,48,48,64] maximum(conv, zeros)
  }

  ENTRY e {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    ROOT _ = $0[4,48,48,64] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })",
                                          type_name);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  const bool expect_relu = primitive_util::IsFloatingPointType(type);
  EXPECT_EQ(ContainsPointwiseNode(graph, "RELU_FWD"), expect_relu);
  EXPECT_EQ(ContainsPointwiseNode(graph, "MAX"), !expect_relu);
}

TEST_P(CudnnFusionCompilerConstTest, MaximumWithNonZeroLowersToMax) {
  PrimitiveType type = GetParam();
  std::string type_name = primitive_util::LowercasePrimitiveTypeName(type);

  std::string hlo_text = absl::Substitute(R"(
  fusion1 {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    conv = $0[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    one = $0[] constant(1)
    ones = $0[4,48,48,64] broadcast(one), dimensions={}
    ROOT max = $0[4,48,48,64] maximum(conv, ones)
  }

  ENTRY e {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    ROOT _ = $0[4,48,48,64] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })",
                                          type_name);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "MAX"));
  EXPECT_FALSE(ContainsPointwiseNode(graph, "RELU_FWD"));
}

TEST_P(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountFromCudnnConvolutionFusionWithConst) {
  PrimitiveType type = GetParam();
  std::string type_name = primitive_util::LowercasePrimitiveTypeName(type);

  std::string hlo_text = absl::Substitute(R"(
  fusion1 {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    conv = $0[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    one = $0[] constant(1)
    ones = $0[4,48,48,64] broadcast(one), dimensions={}
    result = $0[4,48,48,64] add(conv, ones)
    zero = $0[] constant(0)
    zeros = $0[4,48,48,64] broadcast(zero), dimensions={}
    ROOT relu = $0[4,48,48,64] maximum(result, zeros)
  }

  ENTRY e {
    p0 = $0[4,48,48,64] parameter(0)
    p1 = $0[64,3,3,64] parameter(1)
    ROOT _ = $0[4,48,48,64] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })",
                                          type_name);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

INSTANTIATE_TEST_SUITE_P(
    CudnnFusionCompilerConstTestTypes, CudnnFusionCompilerConstTest,
    ::testing::Values(F16, BF16, F32, S8),
    [](const ::testing::TestParamInfo<PrimitiveType>& info) {
      return std::string(
          primitive_util::LowercasePrimitiveTypeName(info.param));
    });

class CudnnFusionCompilerWgradTest
    : public HloPjRtGpuTestBase,
      public ::testing::WithParamInterface<PrimitiveType> {
 protected:
  se::StreamExecutor* stream_executor() const {
    auto platform =
        se::PlatformManager::PlatformWithId(stream_executor_platform_id());
    CHECK_OK(platform);
    absl::StatusOr<se::StreamExecutor*> executor =
        (*platform)->ExecutorForDevice(0);
    CHECK_OK(executor);
    return *executor;
  }
};

TEST_P(CudnnFusionCompilerWgradTest,
       GetAvailablePlanCountFromCudnnConvolutionFusionWgrad) {
  PrimitiveType type = GetParam();
  std::string type_name = primitive_util::LowercasePrimitiveTypeName(type);

  std::string hlo_text = absl::Substitute(R"(
  fusion1 {
    p0 = $0[2,1,6,9] parameter(0)
    p1 = $0[2,2,5,8] parameter(1)
    ROOT conv_wgrad = $0[2,1,4,4] convolution(p0, p1),
      window={size=5x8 pad=1_1x1_1},
      dim_labels=fb01_io01->fb01,
      convolution_kind=wgrad
  }

  ENTRY e {
    p0 = $0[2,1,6,9] parameter(0)
    p1 = $0[2,2,5,8] parameter(1)
    ROOT _ = $0[2,1,4,4] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })",
                                          type_name);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

INSTANTIATE_TEST_SUITE_P(
    CudnnFusionCompilerWgradTestTypes, CudnnFusionCompilerWgradTest,
    ::testing::Values(F16, BF16, F32, F64),
    [](const ::testing::TestParamInfo<PrimitiveType>& info) {
      return std::string(
          primitive_util::LowercasePrimitiveTypeName(info.param));
    });

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountFrom0DConvolutionFusion) {
  std::string hlo_text = R"(
  fusion0d {
    p0 = f32[10,5] parameter(0)
    p1 = f32[7,5] parameter(1)
    ROOT conv = f32[10,7] convolution(p0, p1),
      window={},
      dim_labels=bf_oi->bf,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[10,5] parameter(0)
    p1 = f32[7,5] parameter(1)
    ROOT _ = f32[10,7] fusion(p0, p1), kind=kCustom, calls=fusion0d,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountFromConvolutionFusionWithBatchBroadcast) {
  std::string hlo_text = R"(
  fusion_batch_bcast {
    p0 = f32[2,16,16,32] parameter(0)
    p1 = f32[32,3,3,32] parameter(1)
    conv = f32[2,16,16,32] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    batch_vec = f32[2] parameter(2)
    bcast = f32[2,16,16,32] broadcast(batch_vec), dimensions={0}
    ROOT mul = f32[2,16,16,32] multiply(conv, bcast)
  }

  ENTRY e {
    p0 = f32[2,16,16,32] parameter(0)
    p1 = f32[32,3,3,32] parameter(1)
    p2 = f32[2] parameter(2)
    ROOT _ = f32[2,16,16,32] fusion(p0, p1, p2), kind=kCustom, calls=fusion_batch_bcast,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountFrom1DConvolutionFusionWithBatchBroadcast) {
  std::string hlo_text = R"(
  fusion_1d_bcast {
    p0 = f32[2,16,32] parameter(0)
    p1 = f32[32,3,32] parameter(1)
    conv = f32[2,16,32] convolution(p0, p1),
      window={size=3 pad=1_1},
      dim_labels=b0f_o0i->b0f,
      convolution_kind=fprop
    batch_vec = f32[2] parameter(2)
    bcast = f32[2,16,32] broadcast(batch_vec), dimensions={0}
    ROOT mul = f32[2,16,32] multiply(conv, bcast)
  }

  ENTRY e {
    p0 = f32[2,16,32] parameter(0)
    p1 = f32[32,3,32] parameter(1)
    p2 = f32[2] parameter(2)
    ROOT _ = f32[2,16,32] fusion(p0, p1, p2), kind=kCustom, calls=fusion_1d_bcast,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$$fusion",
        }
      }
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountFromConvolutionFusionWithAmax) {
  std::string hlo_text = R"(
  max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT c = f32[] maximum(a, b)
  }

  fusion_amax {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    abs = f32[4,48,48,64] abs(conv)
    init = f32[] constant(-inf)
    ROOT amax = f32[] reduce(abs, init), dimensions={0,1,2,3}, to_apply=max
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT _ = f32[] fusion(p0, p1), kind=kCustom, calls=fusion_amax,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$fusion",
        }
      }
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  ASSERT_OK_AND_ASSIGN(int plan_count,
                       CuDnnFusionCompiler::GetAvailablePlanCount(
                           stream_executor()->AsDnn(),
                           stream_executor()->GetDeviceDescription(), *fusion));
  EXPECT_GT(plan_count, 0);
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountRejectsNonAmaxReduce) {
  // cuDNN reductions are always emitted as AMAX; any other reducer must be
  // rejected instead of silently computing the wrong value.
  std::string hlo_text = R"(
  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT c = f32[] add(a, b)
  }

  fusion_sum {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    init = f32[] constant(0)
    ROOT sum = f32[] reduce(conv, init), dimensions={0,1,2,3}, to_apply=add
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT _ = f32[] fusion(p0, p1), kind=kCustom, calls=fusion_sum,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$fusion",
        }
      }
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  const HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  auto* fusion = Cast<HloFusionInstruction>(root);

  EXPECT_THAT(CuDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(),
                  stream_executor()->GetDeviceDescription(), *fusion),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanCountRejectsUnsetConvKind) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_o01i->b01f
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT _ = f32[4,48,48,64] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  EXPECT_THAT(CuDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(),
                  stream_executor()->GetDeviceDescription(), *fusion),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Conv kind is not set")));
}

TEST_F(CudnnFusionCompilerConstTest, ReusesGraphsFromCache) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f16[4,48,48,64] parameter(0)
    p1 = f16[64,3,3,64] parameter(1)
    conv = f16[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    zero = f16[] constant(0)
    zeros = f16[4,48,48,64] broadcast(zero), dimensions={}
    ROOT relu = f16[4,48,48,64] maximum(conv, zeros)
  }

  ENTRY e {
    p0 = f16[4,48,48,64] parameter(0)
    p1 = f16[64,3,3,64] parameter(1)
    ROOT _ = f16[4,48,48,64] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  CompiledCudnnGraphCache cache;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> first_module,
                       ParseAndReturnVerifiedModule(kHlo));
  BinaryMap first_results;
  ASSERT_OK(CuDnnFusionCompiler(stream_executor(),
                                stream_executor()->GetDeviceDescription(),
                                first_results, &cache)
                .Run(first_module.get())
                .status());

  // Without a stream executor and with deviceless compilation disabled, the
  // graph cannot be built, so it has to come from the cache.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> second_module,
                       ParseAndReturnVerifiedModule(kHlo));
  second_module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_cudnn_deviceless_compilation_mode(
          DebugOptions::CUDNN_DEVICELESS_COMPILATION_DISABLED);
  BinaryMap second_results;
  ASSERT_OK(CuDnnFusionCompiler(/*stream_exec=*/nullptr,
                                stream_executor()->GetDeviceDescription(),
                                second_results, &cache)
                .Run(second_module.get())
                .status());

  EXPECT_EQ(first_results, second_results);
  EXPECT_EQ(first_module->entry_computation()->ToString(),
            second_module->entry_computation()->ToString());
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanIdsCapsRuntimeCompiledPlansWhenFlagDisabled) {
  // F32 conv with scale + bias + residual + tanh epilogue requires cuDNN
  // runtime-compiled engines.
  constexpr absl::string_view kHlo = R"(
  fusion_runtime {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    scale = f32[64] parameter(2)
    bias = f32[64] parameter(3)
    residual = f32[4,48,48,64] parameter(4)
    conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    scale_b = f32[4,48,48,64] broadcast(scale), dimensions={3}
    bias_b = f32[4,48,48,64] broadcast(bias), dimensions={3}
    scaled = f32[4,48,48,64] multiply(conv, scale_b)
    biased = f32[4,48,48,64] add(scaled, bias_b)
    added = f32[4,48,48,64] add(biased, residual)
    ROOT act = f32[4,48,48,64] tanh(added)
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    p2 = f32[64] parameter(2)
    p3 = f32[64] parameter(3)
    p4 = f32[4,48,48,64] parameter(4)
    ROOT _ = f32[4,48,48,64] fusion(p0, p1, p2, p3, p4),
      kind=kCustom, calls=fusion_runtime,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  DebugOptions debug_options = hlo_module->config().debug_options();
  debug_options.set_xla_gpu_cudnn_gemm_max_plans(5);
  debug_options.set_xla_gpu_use_runtime_fusion(true);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> all_plan_ids,
      CuDnnFusionCompiler::GetAvailablePlanIds(
          stream_executor()->AsDnn(), stream_executor()->GetDeviceDescription(),
          *fusion, debug_options));
  ASSERT_GT(all_plan_ids.size(), 1);

  debug_options.set_xla_gpu_use_runtime_fusion(false);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> capped_plan_ids,
      CuDnnFusionCompiler::GetAvailablePlanIds(
          stream_executor()->AsDnn(), stream_executor()->GetDeviceDescription(),
          *fusion, debug_options));
  EXPECT_THAT(capped_plan_ids, ElementsAre(all_plan_ids.front()));
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanIdsDoesNotCapRuntimeCompiledPlansWithEngineFilters) {
  // Same runtime-compiled epilogue as above, but HIGHEST precision disables
  // TF32, which makes CudnnGraph::Prepare bar plans by numeric notes.
  constexpr absl::string_view kHlo = R"(
  fusion_runtime {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    scale = f32[64] parameter(2)
    bias = f32[64] parameter(3)
    residual = f32[4,48,48,64] parameter(4)
    conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      operand_precision={highest,highest},
      convolution_kind=fprop
    scale_b = f32[4,48,48,64] broadcast(scale), dimensions={3}
    bias_b = f32[4,48,48,64] broadcast(bias), dimensions={3}
    scaled = f32[4,48,48,64] multiply(conv, scale_b)
    biased = f32[4,48,48,64] add(scaled, bias_b)
    added = f32[4,48,48,64] add(biased, residual)
    ROOT act = f32[4,48,48,64] tanh(added)
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    p2 = f32[64] parameter(2)
    p3 = f32[64] parameter(3)
    p4 = f32[4,48,48,64] parameter(4)
    ROOT _ = f32[4,48,48,64] fusion(p0, p1, p2, p3, p4),
      kind=kCustom, calls=fusion_runtime,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  DebugOptions debug_options = hlo_module->config().debug_options();
  debug_options.set_xla_gpu_cudnn_gemm_max_plans(5);
  debug_options.set_xla_gpu_use_runtime_fusion(true);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> all_plan_ids,
      CuDnnFusionCompiler::GetAvailablePlanIds(
          stream_executor()->AsDnn(), stream_executor()->GetDeviceDescription(),
          *fusion, debug_options));

  debug_options.set_xla_gpu_use_runtime_fusion(false);
  EXPECT_THAT(
      CuDnnFusionCompiler::GetAvailablePlanIds(
          stream_executor()->AsDnn(), stream_executor()->GetDeviceDescription(),
          *fusion, debug_options),
      absl_testing::IsOkAndHolds(all_plan_ids));
}

TEST_F(CudnnFusionCompilerConstTest,
       GetAvailablePlanIdsKeepsMultiplePrecompiledPlansWhenFlagDisabled) {
  constexpr absl::string_view kHlo = R"(
  fusion_precompiled {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT conv = f32[4,48,48,64] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[4,48,48,64] parameter(0)
    p1 = f32[64,3,3,64] parameter(1)
    ROOT _ = f32[4,48,48,64] fusion(p0, p1),
      kind=kCustom, calls=fusion_precompiled,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  DebugOptions debug_options = hlo_module->config().debug_options();
  debug_options.set_xla_gpu_cudnn_gemm_max_plans(5);
  debug_options.set_xla_gpu_use_runtime_fusion(false);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> plan_ids,
      CuDnnFusionCompiler::GetAvailablePlanIds(
          stream_executor()->AsDnn(), stream_executor()->GetDeviceDescription(),
          *fusion, debug_options));
  EXPECT_GT(plan_ids.size(), 1);
}

TEST_F(CudnnFusionCompilerConstTest,
       PredToFloatConvertLowersToCmpNeqAndIdentity) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f32[32,32] parameter(0)
    p1 = pred[32,32] parameter(1)
    c = f32[32,32] convert(p1)
    ROOT d = f32[32,32] dot(p0, c),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY e {
    p0 = f32[32,32] parameter(0)
    p1 = pred[32,32] parameter(1)
    ROOT _ = f32[32,32] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "CMP_NEQ"));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "IDENTITY"));
}

TEST_F(CudnnFusionCompilerConstTest,
       FloatToPredConvertLowersToCmpNeqWithoutIdentity) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f32[32,32] parameter(0)
    p1 = f32[32,32] parameter(1)
    d = f32[32,32] dot(p0, p1),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
    ROOT c = pred[32,32] convert(d)
  }

  ENTRY e {
    p0 = f32[32,32] parameter(0)
    p1 = f32[32,32] parameter(1)
    ROOT _ = pred[32,32] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "CMP_NEQ"));
  EXPECT_FALSE(ContainsPointwiseNode(graph, "IDENTITY"));
}

TEST_F(CudnnFusionCompilerConstTest, Fp8ToPredConvertReturnsUnimplemented) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f32[32,32] parameter(0)
    p1 = f8e4m3fn[32,32] parameter(1)
    p = pred[32,32] convert(p1)
    c = f32[32,32] convert(p)
    ROOT d = f32[32,32] dot(p0, c),
      lhs_contracting_dims={1}, rhs_contracting_dims={0}
  }

  ENTRY e {
    p0 = f32[32,32] parameter(0)
    p1 = f8e4m3fn[32,32] parameter(1)
    ROOT _ = f32[32,32] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  EXPECT_THAT(CuDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(),
                  stream_executor()->GetDeviceDescription(), *fusion),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(CudnnFusionCompilerConstTest,
       CompilesConvolutionWithUnnormalizedDnumsAndLayouts) {
  constexpr absl::string_view kHlo = R"(
  fusion_unnormalized {
    p0 = f32[2,4,5,5]{1,3,2,0} parameter(0)
    p1 = f32[3,3,4,8]{2,1,0,3} parameter(1)
    p2 = f32[2,5,5,8]{3,2,1,0} parameter(2)
    conv = f32[2,5,5,8]{3,2,1,0} convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->b01f,
      convolution_kind=fprop
    ROOT add = f32[2,5,5,8]{3,2,1,0} add(conv, p2)
  }

  ENTRY e {
    p0 = f32[2,4,5,5]{1,3,2,0} parameter(0)
    p1 = f32[3,3,4,8]{2,1,0,3} parameter(1)
    p2 = f32[2,5,5,8]{3,2,1,0} parameter(2)
    ROOT _ = f32[2,5,5,8]{3,2,1,0} fusion(p0, p1, p2),
      kind=kCustom, calls=fusion_unnormalized,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  // Sizes and strides in cuDNN order: N, C, H, W (K, C, R, S for the kernel).
  ExpectTensorLayout(graph, "p0", {2, 4, 5, 5}, {100, 1, 20, 4});
  ExpectTensorLayout(graph, "p1", {8, 4, 3, 3}, {36, 1, 12, 4});
  ExpectTensorLayout(graph, "p2", {2, 8, 5, 5}, {200, 1, 40, 8});
  ExpectTensorLayout(graph, "add", {2, 8, 5, 5}, {200, 1, 40, 8});
}

TEST_F(CudnnFusionCompilerConstTest,
       CompilesConvolutionPrologueConvertsWithUnnormalizedDnums) {
  constexpr absl::string_view kHlo = R"(
  fusion_convert {
    p0 = f16[2,4,5,5]{1,3,2,0} parameter(0)
    p1 = f16[3,3,4,8]{2,1,0,3} parameter(1)
    c0 = f32[2,4,5,5]{1,3,2,0} convert(p0)
    c1 = f32[3,3,4,8]{2,1,0,3} convert(p1)
    conv = f32[2,5,5,8]{3,2,1,0} convolution(c0, c1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->b01f,
      convolution_kind=fprop
    ROOT out = f16[2,5,5,8]{3,2,1,0} convert(conv)
  }

  ENTRY e {
    p0 = f16[2,4,5,5]{1,3,2,0} parameter(0)
    p1 = f16[3,3,4,8]{2,1,0,3} parameter(1)
    ROOT _ = f16[2,5,5,8]{3,2,1,0} fusion(p0, p1),
      kind=kCustom, calls=fusion_convert,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  ExpectTensorLayout(graph, "p0", {2, 4, 5, 5}, {100, 1, 20, 4});
  ExpectTensorLayout(graph, "p1", {8, 4, 3, 3}, {36, 1, 12, 4});
}

TEST_F(CudnnFusionCompilerConstTest,
       RejectsSharedOperandWithDifferingDimNumbers) {
  constexpr absl::string_view kHlo = R"(
  fusion_shared {
    p0 = f32[2,4,4,4]{1,3,2,0} parameter(0)
    p1 = f32[3,3,4,4]{2,1,0,3} parameter(1)
    conv = f32[2,4,4,4]{3,2,1,0} convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->b01f,
      convolution_kind=fprop
    ROOT add = f32[2,4,4,4]{3,2,1,0} add(conv, p0)
  }

  ENTRY e {
    p0 = f32[2,4,4,4]{1,3,2,0} parameter(0)
    p1 = f32[3,3,4,4]{2,1,0,3} parameter(1)
    ROOT _ = f32[2,4,4,4]{3,2,1,0} fusion(p0, p1),
      kind=kCustom, calls=fusion_shared,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(CompileAndGetCudnnGraph(stream_executor(), *hlo_module),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unshared parameter")));
}

TEST_F(CudnnFusionCompilerConstTest,
       RejectsSameParameterAsBothConvOperandsWithDifferingDimNumbers) {
  constexpr absl::string_view kHlo = R"(
  fusion_same_param {
    p0 = f32[3,3,3,3]{1,3,2,0} parameter(0)
    ROOT conv = f32[3,3,3,3]{3,2,1,0} convolution(p0, p0),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_01io->b01f,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[3,3,3,3]{1,3,2,0} parameter(0)
    ROOT _ = f32[3,3,3,3]{3,2,1,0} fusion(p0),
      kind=kCustom, calls=fusion_same_param,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(CompileAndGetCudnnGraph(stream_executor(), *hlo_module),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("unshared parameter")));
}

class CudnnFusionCompilerNonGemmTest : public CudnnFusionCompilerConstTest {
 protected:
  void SetUp() override {
    if (device_description().dnn_version() < se::SemanticVersion(9, 26, 0) ||
        !device_description().cuda_compute_capability().IsAtLeastBlackwell()) {
      GTEST_SKIP() << "cuDNN non-GEMM fusion requires cuDNN 9.26+ on "
                      "Blackwell+ GPUs.";
    }
  }
};

TEST_F(CudnnFusionCompilerNonGemmTest,
       PredToFloatConvertLowersToCmpNeqAndIdentity) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = pred[5] parameter(0)
    ROOT c = f32[5] convert(p0)
  }

  ENTRY e {
    p0 = pred[5] parameter(0)
    ROOT _ = f32[5] fusion(p0), kind=kLoop, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "CMP_NEQ"));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "IDENTITY"));
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       FloatToPredConvertLowersToCmpNeqWithoutIdentity) {
  constexpr absl::string_view kHlo = R"(
  fusion1 {
    p0 = f32[5] parameter(0)
    ROOT c = pred[5] convert(p0)
  }

  ENTRY e {
    p0 = f32[5] parameter(0)
    ROOT _ = pred[5] fusion(p0), kind=kLoop, calls=fusion1,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  EXPECT_TRUE(ContainsPointwiseNode(graph, "CMP_NEQ"));
  EXPECT_FALSE(ContainsPointwiseNode(graph, "IDENTITY"));
}

std::vector<const nlohmann::json*> FindNodesByTag(const nlohmann::json& graph,
                                                  absl::string_view tag) {
  std::vector<const nlohmann::json*> result;
  for (const auto& node : graph["nodes"]) {
    if (node.value("tag", "") == tag) {
      result.push_back(&node);
    }
  }
  return result;
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       BitcastOnNonDefaultLayoutIntermediatePurePermutation) {
  constexpr absl::string_view kHlo = R"(
  fusion_bitcast {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    sum = f32[4,8]{0,1} add(p0, p1)
    bc = f32[8,4]{1,0} bitcast(sum)
    ROOT neg = f32[8,4]{1,0} negate(bc)
  }

  ENTRY e {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    ROOT _ = f32[8,4]{1,0} fusion(p0, p1), kind=kCustom, calls=fusion_bitcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  std::vector<const nlohmann::json*> transposes =
      FindNodesByTag(graph, "TRANSPOSE");
  ASSERT_EQ(transposes.size(), 1);
  EXPECT_THAT((*transposes[0])["permutation"].get<std::vector<int64_t>>(),
              ElementsAre(1, 0));
  EXPECT_TRUE(FindNodesByTag(graph, "RESHAPE").empty());

  const nlohmann::json* bc = FindTensorByName(graph, "bc");
  ASSERT_NE(bc, nullptr);
  EXPECT_THAT((*bc)["dim"].get<std::vector<int64_t>>(), ElementsAre(8, 4));
  EXPECT_THAT((*bc)["stride"].get<std::vector<int64_t>>(), ElementsAre(4, 1));
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       BitcastOnNonDefaultLayoutIntermediateWithReshape) {
  constexpr absl::string_view kHlo = R"(
  fusion_bitcast {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    sum = f32[4,8]{0,1} add(p0, p1)
    bc = f32[2,4,4]{2,1,0} bitcast(sum)
    ROOT neg = f32[2,4,4]{2,1,0} negate(bc)
  }

  ENTRY e {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    ROOT _ = f32[2,4,4]{2,1,0} fusion(p0, p1), kind=kCustom,
      calls=fusion_bitcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  std::vector<const nlohmann::json*> transposes =
      FindNodesByTag(graph, "TRANSPOSE");
  ASSERT_EQ(transposes.size(), 1);
  EXPECT_THAT((*transposes[0])["permutation"].get<std::vector<int64_t>>(),
              ElementsAre(1, 0));
  std::vector<const nlohmann::json*> reshapes =
      FindNodesByTag(graph, "RESHAPE");
  ASSERT_EQ(reshapes.size(), 1);
  EXPECT_EQ((*reshapes[0])["reshape_mode"], "LOGICAL");

  const nlohmann::json* in_phys = FindTensorByName(graph, "bc_in_phys");
  ASSERT_NE(in_phys, nullptr);
  EXPECT_THAT((*in_phys)["dim"].get<std::vector<int64_t>>(), ElementsAre(8, 4));
  EXPECT_THAT((*in_phys)["stride"].get<std::vector<int64_t>>(),
              ElementsAre(4, 1));

  const nlohmann::json* bc = FindTensorByName(graph, "bc");
  ASSERT_NE(bc, nullptr);
  EXPECT_THAT((*bc)["dim"].get<std::vector<int64_t>>(), ElementsAre(2, 4, 4));
  EXPECT_THAT((*bc)["stride"].get<std::vector<int64_t>>(),
              ElementsAre(16, 4, 1));
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       BitcastDefaultToNonDefaultLayoutIntermediate) {
  constexpr absl::string_view kHlo = R"(
  fusion_bitcast {
    p0 = f32[2,4,4]{2,1,0} parameter(0)
    p1 = f32[2,4,4]{2,1,0} parameter(1)
    sum = f32[2,4,4]{2,1,0} add(p0, p1)
    bc = f32[4,8]{0,1} bitcast(sum)
    ROOT neg = f32[4,8]{0,1} negate(bc)
  }

  ENTRY e {
    p0 = f32[2,4,4]{2,1,0} parameter(0)
    p1 = f32[2,4,4]{2,1,0} parameter(1)
    ROOT _ = f32[4,8]{0,1} fusion(p0, p1), kind=kCustom, calls=fusion_bitcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  std::vector<const nlohmann::json*> reshapes =
      FindNodesByTag(graph, "RESHAPE");
  ASSERT_EQ(reshapes.size(), 1);
  EXPECT_EQ((*reshapes[0])["reshape_mode"], "LOGICAL");
  std::vector<const nlohmann::json*> transposes =
      FindNodesByTag(graph, "TRANSPOSE");
  ASSERT_EQ(transposes.size(), 1);
  EXPECT_THAT((*transposes[0])["permutation"].get<std::vector<int64_t>>(),
              ElementsAre(1, 0));

  const nlohmann::json* out_phys = FindTensorByName(graph, "bc_out_phys");
  ASSERT_NE(out_phys, nullptr);
  EXPECT_THAT((*out_phys)["dim"].get<std::vector<int64_t>>(),
              ElementsAre(8, 4));
  EXPECT_THAT((*out_phys)["stride"].get<std::vector<int64_t>>(),
              ElementsAre(4, 1));

  const nlohmann::json* bc = FindTensorByName(graph, "bc");
  ASSERT_NE(bc, nullptr);
  EXPECT_THAT((*bc)["dim"].get<std::vector<int64_t>>(), ElementsAre(4, 8));
  EXPECT_THAT((*bc)["stride"].get<std::vector<int64_t>>(), ElementsAre(1, 4));
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       BitcastNonDefaultToNonDefaultLayoutIntermediate) {
  constexpr absl::string_view kHlo = R"(
  fusion_bitcast {
    p0 = f32[3,8]{0,1} parameter(0)
    p1 = f32[3,8]{0,1} parameter(1)
    sum = f32[3,8]{0,1} add(p0, p1)
    bc = f32[2,3,4]{1,0,2} bitcast(sum)
    ROOT neg = f32[2,3,4]{1,0,2} negate(bc)
  }

  ENTRY e {
    p0 = f32[3,8]{0,1} parameter(0)
    p1 = f32[3,8]{0,1} parameter(1)
    ROOT _ = f32[2,3,4]{1,0,2} fusion(p0, p1), kind=kCustom,
      calls=fusion_bitcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  std::vector<const nlohmann::json*> transposes =
      FindNodesByTag(graph, "TRANSPOSE");
  ASSERT_EQ(transposes.size(), 2);
  EXPECT_THAT((*transposes[0])["permutation"].get<std::vector<int64_t>>(),
              ElementsAre(1, 0));
  EXPECT_THAT((*transposes[1])["permutation"].get<std::vector<int64_t>>(),
              ElementsAre(1, 2, 0));
  ASSERT_EQ(FindNodesByTag(graph, "RESHAPE").size(), 1);

  const nlohmann::json* out_phys = FindTensorByName(graph, "bc_out_phys");
  ASSERT_NE(out_phys, nullptr);
  EXPECT_THAT((*out_phys)["dim"].get<std::vector<int64_t>>(),
              ElementsAre(4, 2, 3));
  EXPECT_THAT((*out_phys)["stride"].get<std::vector<int64_t>>(),
              ElementsAre(6, 3, 1));

  const nlohmann::json* bc = FindTensorByName(graph, "bc");
  ASSERT_NE(bc, nullptr);
  EXPECT_THAT((*bc)["dim"].get<std::vector<int64_t>>(), ElementsAre(2, 3, 4));
  EXPECT_THAT((*bc)["stride"].get<std::vector<int64_t>>(),
              ElementsAre(3, 1, 6));
}

TEST_F(CudnnFusionCompilerNonGemmTest,
       BitcastOnNonDefaultLayoutParameterWithMultipleUsers) {
  constexpr absl::string_view kHlo = R"(
  fusion_bitcast {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    sum = f32[4,8]{0,1} add(p0, p1)
    bc_sum = f32[8,4]{1,0} bitcast(sum)
    bc_p0 = f32[8,4]{1,0} bitcast(p0)
    ROOT prod = f32[8,4]{1,0} multiply(bc_p0, bc_sum)
  }

  ENTRY e {
    p0 = f32[4,8]{0,1} parameter(0)
    p1 = f32[4,8]{0,1} parameter(1)
    ROOT _ = f32[8,4]{1,0} fusion(p0, p1), kind=kCustom, calls=fusion_bitcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(nlohmann::json graph,
                       CompileAndGetCudnnGraph(stream_executor(), *hlo_module));
  // Parameter p0 must retain its original non-default layout since it is also
  // consumed by `sum`.
  const nlohmann::json* p0 = FindTensorByName(graph, "p0");
  ASSERT_NE(p0, nullptr);
  EXPECT_THAT((*p0)["dim"].get<std::vector<int64_t>>(), ElementsAre(4, 8));
  EXPECT_THAT((*p0)["stride"].get<std::vector<int64_t>>(), ElementsAre(1, 4));

  std::vector<const nlohmann::json*> transposes =
      FindNodesByTag(graph, "TRANSPOSE");
  EXPECT_EQ(transposes.size(), 2);
}
}  // namespace
}  // namespace gpu
}  // namespace xla
