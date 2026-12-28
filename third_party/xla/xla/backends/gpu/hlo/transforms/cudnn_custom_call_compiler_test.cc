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

#include "xla/backends/gpu/hlo/transforms/cudnn_custom_call_compiler.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

se::DeviceDescription MakeDeviceDescription() {
  se::DeviceDescription device_info;
  device_info.set_gpu_compute_capability(se::CudaComputeCapability::Hopper());
  device_info.set_dnn_version(se::SemanticVersion(9, 12, 0));
  return device_info;
}

class CuDnnCustomCallCompilerTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<bool> RunCompiler(HloModule* module) {
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_cudnn_deviceless_compilation_mode(
            DebugOptions::CUDNN_DEVICELESS_COMPILATION_ALWAYS);
    BinaryMap compilation_results;
    CuDnnCustomCallCompiler compiler(/*stream_exec=*/nullptr, device_info_,
                                     compilation_results);
    return compiler.Run(module);
  }

 private:
  se::DeviceDescription device_info_ = MakeDeviceDescription();
};

constexpr char kValidBwdConfig[] = R"({
  "cudnn_fmha_backend_config": {
    "fmha_scale": 1.0,
    "dropout_rate": 0.0,
    "intermediate_tensor_shape": {
      "element_type": "BF16",
      "dimensions": ["2", "6", "16", "16"],
      "layout": {"minor_to_major": ["3", "2", "1", "0"]},
      "is_dynamic_dimension": [false, false, false, false]
    },
    "bmm1_grad_gemm1_dot_dimension_numbers": {
      "lhs_contracting_dimensions": ["2"],
      "rhs_contracting_dimensions": ["2"],
      "lhs_batch_dimensions": ["0", "1"],
      "rhs_batch_dimensions": ["0", "1"]
    },
    "bmm1_grad_gemm2_dot_dimension_numbers": {
      "lhs_contracting_dimensions": ["3"],
      "rhs_contracting_dimensions": ["2"],
      "lhs_batch_dimensions": ["0", "1"],
      "rhs_batch_dimensions": ["0", "1"]
    },
    "bmm2_grad_gemm1_dot_dimension_numbers": {
      "lhs_contracting_dimensions": ["2"],
      "rhs_contracting_dimensions": ["2"],
      "lhs_batch_dimensions": ["0", "1"],
      "rhs_batch_dimensions": ["0", "1"]
    },
    "bmm2_grad_gemm2_dot_dimension_numbers": {
      "lhs_contracting_dimensions": ["3"],
      "rhs_contracting_dimensions": ["3"],
      "lhs_batch_dimensions": ["0", "1"],
      "rhs_batch_dimensions": ["0", "1"]
    },
    "mask_type": "NO_MASK",
    "max_seg_per_batch": 1
  }
})";

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaTwoOperandsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      a = f32[4,4]{1,0} parameter(0)
      b = f32[4,4]{1,0} parameter(1)
      ROOT fmha-bwd = (f32[4,4]{1,0}, f32[4,4]{1,0}, f32[4,4]{1,0}, u8[0]{0})
        custom-call(a, b),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_deterministic_ops(true);
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 6 operands")));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig config,
                       module->entry_computation()
                           ->root_instruction()
                           ->backend_config<GpuBackendConfig>());
  EXPECT_FALSE(config.cudnn_fmha_backend_config().force_deterministic());
}

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaFiveOperandsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 6 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaExcessOperandsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      extra = bf16[2,6,16,32]{3,2,1,0} parameter(6)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, extra),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 6 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaBiasMissingOperandReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 7 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaBiasDropoutMissingOperandReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxDropoutBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 7 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaPaddingMissingSeqlenReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"PADDING"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 8 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaPaddingCausalMissingSeqlenReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      s = s32[2]{0} parameter(6)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, s),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{
          "mask_type":"PADDING_CAUSAL"
        }}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 8 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaPackedSegmentsMissingOffsetsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      q_seqlen = s32[2]{0} parameter(6)
      kv_seqlen = s32[2]{0} parameter(7)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, q_seqlen, kv_seqlen),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{
          "mask_type":"NO_MASK",
          "max_seg_per_batch":2
        }}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 10 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaNonTupleOutputReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = bf16[2,6,16,32]{3,2,1,0}
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected tuple output shape")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaTruncatedOutputTupleReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 4 output tuple elements")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaEmptyOutputTupleReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = ()
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 4 output tuple elements")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaFiveElementTupleWithoutBiasReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, bf16[1,6,16,16]{3,2,1,0},
                       u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 4 output tuple elements")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaOversizedOutputTupleWithBiasReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      bias = bf16[1,6,16,16]{3,2,1,0} parameter(5)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(6)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, bf16[1,6,16,16]{3,2,1,0},
                       bf16[1,6,16,16]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, bias, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 4 or 5 output tuple elements")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModMissingOperandsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_bwd {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected at least 6 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModMissingExtraOperandReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_fwd {
      s = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT out = f32[] add(s, b)
    }
    score_mod_bwd {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      extra = f32[] parameter(4)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v, extra),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 7 operands")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModFwdMissingComputationReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_bwd {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v),
        custom_call_target="test_fwd_fmha"
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("score_mod computation")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModFwdZeroParametersReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_fwd {
      ROOT c = f32[] constant(0)
    }
    score_mod_bwd {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("at least 1 parameter")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModBwdZeroParametersReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_fwd {
      ROOT s = f32[] parameter(0)
    }
    score_mod_bwd {
      ROOT c = f32[] constant(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("between 1 and 2 parameters, got 0")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModBwdTooManyParametersReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    score_mod_fwd {
      s = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT out = f32[] add(s, b)
    }
    score_mod_bwd {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      p3 = f32[] parameter(3)
      a0 = f32[] add(p0, p1)
      a1 = f32[] add(p2, p3)
      ROOT out = f32[] add(a0, a1)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      extra = f32[] parameter(4)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v, extra),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, extra),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("between 1 and 3 parameters, got 4")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaMultipleCalledComputationsReturnsInvalid) {
  constexpr char kHlo[] = R"hlo(
    HloModule m
    c1 {
      ROOT x = f32[] parameter(0)
    }
    c2 {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = bf16[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={c1, c2},
        backend_config={"cudnn_fmha_backend_config":{"mask_type":"NO_MASK"}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected at most 1 called computation")));
}

// Positive controls use mismatched q/k dtypes so
// GetCudnnFlashAttentionBackwardOperationGraph returns immediately on CPU
// without invoking the cuDNN runtime.
TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaValidBasePassesValidation) {
  std::string hlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, kValidBwdConfig);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaValidBiasWithoutDbiasPassesValidation) {
  std::string hlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      bias = bf16[1,6,16,16]{3,2,1,0} parameter(5)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(6)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, bias, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, kValidBwdConfig);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaValidBiasWithDbiasPassesValidation) {
  std::string hlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      bias = bf16[1,6,16,16]{3,2,1,0} parameter(5)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(6)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, bf16[1,6,16,16]{3,2,1,0},
                       u8[0]{0})
        custom-call(q, k, v, p, do, bias, o),
        custom_call_target="__cudnn$fmhaScaleBiasSoftmaxBackward",
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, kValidBwdConfig);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaValidPaddingPassesValidation) {
  std::string config = kValidBwdConfig;
  config.replace(config.find("NO_MASK"), 7, "PADDING");
  std::string hlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      q_seqlen = s32[2]{0} parameter(6)
      kv_seqlen = s32[2]{0} parameter(7)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, q_seqlen, kv_seqlen),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaValidPackedSegmentsPassesValidation) {
  std::string config = kValidBwdConfig;
  config.replace(config.find("\"max_seg_per_batch\": 1"), 22,
                 "\"max_seg_per_batch\": 2");
  std::string hlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      p = f32[2,6,16]{2,1,0} parameter(3)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(4)
      o = bf16[2,6,16,32]{3,2,1,0} parameter(5)
      q_seqlen = s32[2]{0} parameter(6)
      kv_seqlen = s32[2]{0} parameter(7)
      q_offsets = s32[2]{0} parameter(8)
      kv_offsets = s32[2]{0} parameter(9)
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, q_seqlen, kv_seqlen, q_offsets,
                    kv_offsets),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, config);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest, BackwardFmhaValidScoreModPassesValidation) {
  std::string hlo = R"hlo(
    HloModule m
    score_mod_fwd {
      s = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT out = f32[] add(s, b)
    }
    score_mod_bwd {
      ROOT x = f32[] parameter(0)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      extra = f32[] parameter(4)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v, extra),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, extra),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, kValidBwdConfig);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

TEST_F(CuDnnCustomCallCompilerTest,
       BackwardFmhaScoreModBwdMaxParametersPassesValidation) {
  std::string hlo = R"hlo(
    HloModule m
    score_mod_fwd {
      s = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT out = f32[] add(s, b)
    }
    score_mod_bwd {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      a0 = f32[] add(p0, p1)
      ROOT out = f32[] add(a0, p2)
    }
    ENTRY main {
      q = bf16[2,6,16,32]{3,2,1,0} parameter(0)
      k = f32[2,6,16,32]{3,2,1,0} parameter(1)
      v = bf16[2,6,16,32]{3,2,1,0} parameter(2)
      do = bf16[2,6,16,32]{3,2,1,0} parameter(3)
      extra = f32[] parameter(4)
      fwd = (bf16[2,6,16,32]{3,2,1,0}, f32[2,6,16]{2,1,0}, u8[0]{0})
        custom-call(q, k, v, extra),
        custom_call_target="test_fwd_fmha",
        called_computations={score_mod_fwd}
      o = bf16[2,6,16,32]{3,2,1,0} get-tuple-element(fwd), index=0
      p = f32[2,6,16]{2,1,0} get-tuple-element(fwd), index=1
      ROOT fmha-bwd = (bf16[2,6,16,32]{3,2,1,0}, bf16[2,6,16,32]{3,2,1,0},
                       bf16[2,6,16,32]{3,2,1,0}, u8[0]{0})
        custom-call(q, k, v, p, do, o, extra),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd},
        backend_config=CONFIG
    }
  )hlo";
  hlo.replace(hlo.find("CONFIG"), 6, kValidBwdConfig);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(RunCompiler(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Input datatypes do not match.")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
