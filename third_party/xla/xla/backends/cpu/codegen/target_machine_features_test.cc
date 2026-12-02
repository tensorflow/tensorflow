/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/cpu/codegen/target_machine_features.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "llvm/Target/TargetMachine.h"
#include "xla/backends/cpu/codegen/target_machine_test_base.h"
#include "xla/codegen/device_spec.h"

namespace xla::cpu {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

struct Avx512Bf16Fp16TestSpec {
  std::string cpu_name;
  std::string features;
  bool has_avx512bf16;
  bool has_avx512fp16;
};

class Avx512Bf16Fp16Test
    : public TargetMachineTestBase,
      public ::testing::WithParamInterface<Avx512Bf16Fp16TestSpec> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<Avx512Bf16Fp16TestSpec>& info) {
    return info.param.cpu_name;
  }
};

TEST_P(Avx512Bf16Fp16Test, CheckAvailability) {
  Avx512Bf16Fp16TestSpec spec = GetParam();
  const char* triple_string = "x86_64-unknown-linux-gnu";
  std::unique_ptr<TargetMachineFeatures> features =
      CreateTargetMachineFeatures(triple_string, spec.cpu_name, spec.features);
  EXPECT_EQ(features->has_avx512bf16(), spec.has_avx512bf16);
  EXPECT_EQ(features->has_avx512fp16(), spec.has_avx512fp16);
}

std::vector<Avx512Bf16Fp16TestSpec> GetAvx512Bf16Fp16TestSpecs() {
  return std::vector<Avx512Bf16Fp16TestSpec>{
      Avx512Bf16Fp16TestSpec{"znver3", "+avx,+avx2", false, false},
      Avx512Bf16Fp16TestSpec{"sapphirerapids",
                             "+avx512vnni,+avx512bf16,+avx512fp16,+amx-bf16,"
                             "+amx-int8,+amx-tile,+amx-transpose",
                             true, true}};
}

INSTANTIATE_TEST_SUITE_P(Avx512Bf16Fp16Suite, Avx512Bf16Fp16Test,
                         ::testing::ValuesIn(GetAvx512Bf16Fp16TestSpecs()),
                         Avx512Bf16Fp16Test::Name);

struct AmxFp16Fp8TestSpec {
  std::string cpu_name;
  std::string features;
  bool has_amx_fp16;
  bool has_amx_fp8;
};

class AmxFp16Fp8Test
    : public TargetMachineTestBase,
      public ::testing::WithParamInterface<AmxFp16Fp8TestSpec> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<AmxFp16Fp8TestSpec>& info) {
    return info.param.cpu_name;
  }
};

TEST_P(AmxFp16Fp8Test, CheckAvailability) {
  AmxFp16Fp8TestSpec spec = GetParam();
  const char* triple_string = "x86_64-unknown-linux-gnu";
  std::unique_ptr<TargetMachineFeatures> features =
      CreateTargetMachineFeatures(triple_string, spec.cpu_name, spec.features);
  EXPECT_EQ(features->has_amx_fp16(), spec.has_amx_fp16);
  EXPECT_EQ(features->has_amx_fp8(), spec.has_amx_fp8);
}

std::vector<AmxFp16Fp8TestSpec> GetAmxFp16Fp8TestSpecs() {
  return std::vector<AmxFp16Fp8TestSpec>{
      // SPR-class: neither AMX_FP16 nor AMX_FP8.
      AmxFp16Fp8TestSpec{"sapphirerapids", "+amx-bf16,+amx-int8,+amx-tile",
                         false, false},
      // GNR-class: AMX_FP16 only -> emulation path for FP8.
      AmxFp16Fp8TestSpec{"graniterapids",
                         "+amx-bf16,+amx-int8,+amx-tile,+amx-fp16", true,
                         false},
      // DMR-class: native AMX_FP8 (and AMX_FP16).
      AmxFp16Fp8TestSpec{"diamondrapids",
                         "+amx-bf16,+amx-int8,+amx-tile,+amx-fp16,+amx-fp8",
                         true, true},
  };
}

INSTANTIATE_TEST_SUITE_P(AmxFp16Fp8Suite, AmxFp16Fp8Test,
                         ::testing::ValuesIn(GetAmxFp16Fp8TestSpecs()),
                         AmxFp16Fp8Test::Name);

using SubtargetFeaturesTest = TargetMachineTestBase;

TEST_F(SubtargetFeaturesTest, NullTargetMachineReturnsEmptyDefaults) {
  TargetMachineFeatures features(/*target_machine=*/nullptr);
  EXPECT_EQ(features.effective_vector_register_byte_size(0), 0);
  EXPECT_EQ(features.effective_vector_register_byte_size(256), 0);
  EXPECT_EQ(features.effective_vector_register_byte_size(512), 0);
  EXPECT_THAT(features.get_enabled_target_features(), IsEmpty());
  EXPECT_THAT(features.get_target_feature_string(), IsEmpty());
}

TEST_F(SubtargetFeaturesTest,
       EffectiveVectorRegisterByteSizeMatchesSubtargetAndPreferWidth) {
  constexpr absl::string_view kX86Triple = "x86_64-unknown-linux-gnu";
  constexpr absl::string_view kAArch64Triple = "aarch64-unknown-linux-gnu";
  constexpr absl::string_view kArmTriple = "armv7-unknown-linux-gnueabihf";

  // Intel AVX512 targets carrying TuningPrefer256Bit default to 32 bytes when
  // unset or capped at 256 bits, widen to 64 bytes at 512 (or when
  // -prefer-256-bit is passed), and narrow to 16 bytes at 128 bits.
  for (absl::string_view cpu : {"skylake-avx512", "sapphirerapids"}) {
    std::unique_ptr<TargetMachineFeatures> intel_avx512 =
        CreateTargetMachineFeatures(kX86Triple, cpu, "");
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(-1), 32) << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(0), 32) << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(64), 0) << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(128), 16)
        << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(256), 32)
        << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(512), 64)
        << cpu;
    EXPECT_EQ(intel_avx512->effective_vector_register_byte_size(1024), 64)
        << cpu;
  }
  EXPECT_EQ(CreateTargetMachineFeatures(kX86Triple, "sapphirerapids",
                                        "-prefer-256-bit")
                ->effective_vector_register_byte_size(0),
            64);
  EXPECT_EQ(CreateTargetMachineFeatures(kX86Triple, "znver3", "+prefer-128-bit")
                ->effective_vector_register_byte_size(0),
            16);

  // AMD Zen 4 defaults to 64 bytes and narrows when capped or with -avx512f.
  std::unique_ptr<TargetMachineFeatures> znver4 =
      CreateTargetMachineFeatures(kX86Triple, "znver4", "");
  EXPECT_EQ(znver4->effective_vector_register_byte_size(0), 64);
  EXPECT_EQ(znver4->effective_vector_register_byte_size(128), 16);
  EXPECT_EQ(znver4->effective_vector_register_byte_size(256), 32);
  EXPECT_EQ(znver4->effective_vector_register_byte_size(512), 64);
  EXPECT_EQ(CreateTargetMachineFeatures(kX86Triple, "znver4", "-avx512f")
                ->effective_vector_register_byte_size(0),
            32);

  // AVX2 and SSE2 targets never exceed their ISA width even with wider prefs.
  std::unique_ptr<TargetMachineFeatures> znver3 =
      CreateTargetMachineFeatures(kX86Triple, "znver3", "");
  EXPECT_EQ(znver3->effective_vector_register_byte_size(0), 32);
  EXPECT_EQ(znver3->effective_vector_register_byte_size(128), 16);
  EXPECT_EQ(znver3->effective_vector_register_byte_size(512), 32);

  std::unique_ptr<TargetMachineFeatures> sse =
      CreateTargetMachineFeatures(kX86Triple, "x86-64", "");
  EXPECT_EQ(sse->effective_vector_register_byte_size(0), 16);
  EXPECT_EQ(sse->effective_vector_register_byte_size(512), 16);

  // AArch64 and ARM NEON default to 16 bytes and clamp to narrower caps.
  std::unique_ptr<TargetMachineFeatures> neon =
      CreateTargetMachineFeatures(kAArch64Triple, "neoverse-v2", "");
  EXPECT_EQ(neon->effective_vector_register_byte_size(0), 16);
  EXPECT_EQ(neon->effective_vector_register_byte_size(256), 16);
  EXPECT_EQ(neon->effective_vector_register_byte_size(64), 8);
  EXPECT_EQ(neon->effective_vector_register_byte_size(4), 0);
  EXPECT_EQ(CreateTargetMachineFeatures(kArmTriple, "cortex-a9", "+neon")
                ->effective_vector_register_byte_size(0),
            16);
  EXPECT_EQ(CreateTargetMachineFeatures(kArmTriple, "cortex-a9", "-neon")
                ->effective_vector_register_byte_size(0),
            0);
}

TEST_F(SubtargetFeaturesTest, EnabledTargetFeaturesIncludeCpuImpliedFeatures) {
  constexpr absl::string_view kX86Triple = "x86_64-unknown-linux-gnu";
  constexpr absl::string_view kAArch64Triple = "aarch64-unknown-linux-gnu";

  std::unique_ptr<llvm::TargetMachine> znver3_tm =
      CreateTargetMachine(kX86Triple, "znver3", "");
  TargetMachineFeatures znver3(znver3_tm.get());
  EXPECT_THAT(znver3.get_target_feature_string(), IsEmpty());
  EXPECT_EQ(znver3.get_enabled_target_features(),
            GetEnabledTargetFeatures(*znver3_tm));
  EXPECT_THAT(znver3.get_enabled_target_features(), HasSubstr("+avx2"));
  EXPECT_THAT(znver3.get_enabled_target_features(), HasSubstr("+fma"));
  EXPECT_THAT(znver3.get_enabled_target_features(), Not(HasSubstr("+avx512f")));

  std::unique_ptr<TargetMachineFeatures> spr =
      CreateTargetMachineFeatures(kX86Triple, "sapphirerapids", "");
  EXPECT_THAT(spr->get_enabled_target_features(), HasSubstr("+avx512f"));
  EXPECT_THAT(spr->get_enabled_target_features(), HasSubstr("+avx512bf16"));
  EXPECT_THAT(
      CreateTargetMachineFeatures(kX86Triple, "sapphirerapids", "-avx512f")
          ->get_enabled_target_features(),
      Not(HasSubstr("+avx512f")));
  EXPECT_THAT(CreateTargetMachineFeatures(kAArch64Triple, "neoverse-v2", "")
                  ->get_enabled_target_features(),
              HasSubstr("+neon"));
}

TEST(CpuAtomicSupportNullTest, DefaultAndNullTargetMachineAreDisabled) {
  CpuDeviceSpec default_spec;
  EXPECT_EQ(default_spec.max_atomic_store_bit_width, 0);
  EXPECT_EQ(default_spec.max_atomic_rmw_bit_width, 0);

  TargetMachineFeatures null_features(/*target_machine=*/nullptr);
  EXPECT_EQ(null_features.cpu_device_spec().max_atomic_store_bit_width, 0);
  EXPECT_EQ(null_features.cpu_device_spec().max_atomic_rmw_bit_width, 0);
}

struct CpuAtomicTestSpec {
  std::string name;
  std::string triple;
  std::string cpu_name;
  std::string features;
  int64_t max_store_bits;
  int64_t max_rmw_bits;
};

class CpuAtomicSupportTest
    : public TargetMachineTestBase,
      public ::testing::WithParamInterface<CpuAtomicTestSpec> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<CpuAtomicTestSpec>& info) {
    return info.param.name;
  }
};

TEST_P(CpuAtomicSupportTest, DetectsNativeAtomicCapabilities) {
  const CpuAtomicTestSpec& spec = GetParam();
  std::unique_ptr<TargetMachineFeatures> features =
      CreateTargetMachineFeatures(spec.triple, spec.cpu_name, spec.features);
  ASSERT_NE(features->target_machine(), nullptr);
  CpuDeviceSpec cpu_spec = features->cpu_device_spec();
  EXPECT_EQ(cpu_spec.max_atomic_store_bit_width, spec.max_store_bits);
  EXPECT_EQ(cpu_spec.max_atomic_rmw_bit_width, spec.max_rmw_bits);
}

INSTANTIATE_TEST_SUITE_P(
    CpuAtomicSupportSuite, CpuAtomicSupportTest,
    ::testing::Values(
        CpuAtomicTestSpec{"X86_64Base", "x86_64-unknown-linux-gnu", "x86-64",
                          "", 64, 64},
        CpuAtomicTestSpec{"X86_64AvxWithoutCx16", "x86_64-unknown-linux-gnu",
                          "x86-64", "+avx,-cx16", 64, 64},
        CpuAtomicTestSpec{"X86_64Cx16Only", "x86_64-unknown-linux-gnu",
                          "x86-64", "+cx16", 64, 128},
        CpuAtomicTestSpec{"X86_64Cx16Avx", "x86_64-unknown-linux-gnu", "x86-64",
                          "+cx16,+avx", 128, 128},
        CpuAtomicTestSpec{"X86_64Cx16AvxSoftFloat", "x86_64-unknown-linux-gnu",
                          "x86-64", "+cx16,+avx,+soft-float", 64, 128},
        CpuAtomicTestSpec{"X86_64V2ImpliedCx16", "x86_64-unknown-linux-gnu",
                          "x86-64-v2", "", 64, 128},
        CpuAtomicTestSpec{"X86_64Haswell", "x86_64-unknown-linux-gnu",
                          "haswell", "", 128, 128},
        CpuAtomicTestSpec{"X86_64HaswellNoAvx", "x86_64-unknown-linux-gnu",
                          "haswell", "-avx", 64, 128},
        CpuAtomicTestSpec{"X86_64HaswellNoCx16", "x86_64-unknown-linux-gnu",
                          "haswell", "-cx16", 64, 64},
        CpuAtomicTestSpec{"X86_32Disabled", "i686-unknown-linux-gnu", "haswell",
                          "+cx16,+avx", 0, 0},
        CpuAtomicTestSpec{"AArch64Base", "aarch64-unknown-linux-gnu", "generic",
                          "", 64, 128},
        CpuAtomicTestSpec{"AArch64OutlineAtomics", "aarch64-unknown-linux-gnu",
                          "generic", "+outline-atomics", 64, 0},
        CpuAtomicTestSpec{"AArch64LseOutlineAtomics",
                          "aarch64-unknown-linux-gnu", "generic",
                          "+lse,+outline-atomics", 64, 128},
        CpuAtomicTestSpec{"AArch64Lse2OutlineAtomicsNoLse",
                          "aarch64-unknown-linux-gnu", "generic",
                          "+lse2,+outline-atomics", 128, 0},
        CpuAtomicTestSpec{"AArch64LseLse2OutlineAtomics",
                          "aarch64-unknown-linux-gnu", "generic",
                          "+lse,+lse2,+outline-atomics", 128, 128},
        CpuAtomicTestSpec{"AArch64NeoverseN1", "aarch64-unknown-linux-gnu",
                          "neoverse-n1", "", 64, 128},
        CpuAtomicTestSpec{"AArch64NeoverseN1NoLseOutlineAtomics",
                          "aarch64-unknown-linux-gnu", "neoverse-n1",
                          "-lse,+outline-atomics", 64, 0},
        CpuAtomicTestSpec{"AArch64NeoverseV2", "aarch64-unknown-linux-gnu",
                          "neoverse-v2", "", 128, 128},
        CpuAtomicTestSpec{"AArch64AppleM1", "arm64-apple-darwin", "apple-m1",
                          "", 128, 128},
        CpuAtomicTestSpec{"Arm32Disabled", "armv7-unknown-linux-gnueabihf",
                          "generic", "", 0, 0}),
    CpuAtomicSupportTest::Name);

}  // namespace
}  // namespace xla::cpu
