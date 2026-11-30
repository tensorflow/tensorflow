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

#include <gtest/gtest.h>
#include "xla/backends/cpu/codegen/target_machine_test_base.h"
#include "xla/codegen/device_spec.h"

namespace xla::cpu {
namespace {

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
